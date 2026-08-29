"""Support-adaptive candidate-side geographic backoff.

This module extends the audited prefix-only sequence model without changing
the historical input path.  All spatial variants instantiate the same
candidate-side parameters and differ only in immutable lookup/weight buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from SeRMS_fixed.model.causal_core import CausalNextPOIModel


class CandidateSpatialBackoff(nn.Module):
    """Matched candidate-side spatial residual for full-candidate ranking.

    Modes:

    * ``off`` computes support-adaptive candidate scores and multiplies the
      final residual by zero;
    * ``single`` uses only the finest configured cell;
    * ``mean`` uniformly averages all configured cells; and
    * ``backoff`` recursively trusts a child cell in proportion to its
      train-only target support, then scales the residual toward sparse POIs.

    No mode changes parameter shapes or construction order.  Target counts,
    cell counts, kappas, and candidate assignments are persistent buffers.
    """

    MODES = {"off", "single", "mean", "backoff"}

    def __init__(
        self,
        *,
        spatial_lookup: torch.Tensor,
        level_vocab_sizes: Sequence[int],
        poi_support: torch.Tensor,
        level_cell_support: Sequence[torch.Tensor],
        hidden_size: int,
        spatial_dim: int = 64,
        mode: str = "backoff",
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported candidate spatial mode: {mode}")
        lookup = torch.as_tensor(spatial_lookup, dtype=torch.long).clone()
        vocab_sizes = tuple(int(size) for size in level_vocab_sizes)
        if lookup.ndim != 2 or lookup.size(1) != len(vocab_sizes):
            raise ValueError(
                "spatial_lookup must have shape [num_pois, num_levels] "
                "and match level_vocab_sizes"
            )
        if len(vocab_sizes) < 2 or any(size < 1 for size in vocab_sizes):
            raise ValueError("At least two positive spatial vocabularies are required")

        normalized_cell_support = tuple(
            torch.as_tensor(values, dtype=torch.float64).reshape(-1).clone()
            for values in level_cell_support
        )
        if len(normalized_cell_support) != len(vocab_sizes):
            raise ValueError("level_cell_support must match the number of levels")
        for level, (vocab_size, support) in enumerate(
            zip(vocab_sizes, normalized_cell_support)
        ):
            ids = lookup[:, level]
            if support.numel() != vocab_size:
                raise ValueError(f"Cell support size mismatch at level {level}")
            if ids.numel() and (
                int(ids.min().item()) < 0 or int(ids.max().item()) >= vocab_size
            ):
                raise ValueError(f"Spatial lookup is out of range at level {level}")
            if torch.any(support < 0):
                raise ValueError(f"Negative cell support at level {level}")

        poi_support = torch.as_tensor(
            poi_support, dtype=torch.float64
        ).reshape(-1).clone()
        if poi_support.numel() != lookup.size(0):
            raise ValueError("poi_support must contain one value per POI")
        if torch.any(poi_support < 0):
            raise ValueError("poi_support cannot be negative")
        if int(hidden_size) < 1 or int(spatial_dim) < 1:
            raise ValueError("hidden_size and spatial_dim must be positive")

        self.mode = str(mode)
        self.level_vocab_sizes = vocab_sizes
        self.num_levels = len(vocab_sizes)
        self.num_pois = int(lookup.size(0))
        self.hidden_size = int(hidden_size)
        self.spatial_dim = int(spatial_dim)

        self.level_embeddings = nn.ModuleList(
            [nn.Embedding(size, self.spatial_dim) for size in vocab_sizes]
        )
        # Equivalent to <h, Projection(u)> while avoiding a [V, H] materialization.
        self.query_projection = nn.Linear(
            self.hidden_size, self.spatial_dim, bias=False
        )

        self.register_buffer("spatial_lookup", lookup, persistent=True)
        self.register_buffer("poi_support", poi_support, persistent=True)
        for level, support in enumerate(normalized_cell_support):
            self.register_buffer(
                f"cell_support_{level}", support, persistent=True
            )

        positive_poi = poi_support[poi_support > 0]
        if positive_poi.numel() == 0:
            raise ValueError("At least one POI must have positive train support")
        self.kappa_id = float(torch.median(positive_poi).item())
        if self.kappa_id <= 0:
            raise ValueError("kappa_id must be positive")

        kappas = []
        for support in normalized_cell_support:
            positive = support[support > 0]
            if positive.numel() == 0:
                raise ValueError("Every spatial level needs positive train support")
            kappas.append(float(torch.median(positive).item()))
        self.register_buffer(
            "level_kappas",
            torch.as_tensor(kappas, dtype=torch.float64),
            persistent=True,
        )

        level_weights, poi_scale = self._build_candidate_controls()
        self.register_buffer(
            "candidate_level_weights", level_weights, persistent=True
        )
        self.register_buffer("candidate_poi_scale", poi_scale, persistent=True)

    def _cell_support(self, level: int) -> torch.Tensor:
        return getattr(self, f"cell_support_{int(level)}")

    def _build_candidate_controls(self):
        dtype = torch.float64
        device = self.spatial_lookup.device
        if self.mode == "single":
            weights = torch.zeros(
                (self.num_pois, self.num_levels), dtype=dtype, device=device
            )
            weights[:, -1] = 1.0
            scale = torch.ones(self.num_pois, dtype=dtype, device=device)
        elif self.mode == "mean":
            weights = torch.full(
                (self.num_pois, self.num_levels),
                1.0 / self.num_levels,
                dtype=dtype,
                device=device,
            )
            scale = torch.ones(self.num_pois, dtype=dtype, device=device)
        else:
            # Start with the coarsest representation.  At each child level,
            # keep the child with support/(support+kappa) and pass the remaining
            # mass back to all already-constructed ancestors.
            weights = torch.ones(
                (self.num_pois, 1), dtype=dtype, device=device
            )
            for level in range(1, self.num_levels):
                ids = self.spatial_lookup[:, level]
                support = self._cell_support(level)[ids]
                kappa = self.level_kappas[level]
                alpha = support / (support + kappa)
                weights = torch.cat(
                    [weights * (1.0 - alpha).unsqueeze(1), alpha.unsqueeze(1)],
                    dim=1,
                )
            scale = self.kappa_id / (self.poi_support + self.kappa_id)

        if not torch.allclose(
            weights.sum(dim=1),
            torch.ones(self.num_pois, dtype=dtype, device=device),
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError("Candidate spatial weights do not sum to one")
        return weights, scale

    def candidate_vectors(self) -> torch.Tensor:
        level_vectors = torch.stack(
            [
                embedding(self.spatial_lookup[:, level])
                for level, embedding in enumerate(self.level_embeddings)
            ],
            dim=1,
        )
        weights = self.candidate_level_weights.to(level_vectors.dtype)
        pooled = (level_vectors * weights.unsqueeze(-1)).sum(dim=1)
        scale = self.candidate_poi_scale.to(level_vectors.dtype).unsqueeze(1)
        return pooled * scale

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 2 or hidden.size(1) != self.hidden_size:
            raise ValueError(
                f"hidden must have shape [queries, {self.hidden_size}]"
            )
        query = self.query_projection(hidden)
        candidates = self.candidate_vectors()
        residual = query @ candidates.transpose(0, 1)
        residual = residual / (self.spatial_dim ** 0.5)
        residual_scale = 0.0 if self.mode == "off" else 1.0
        return residual_scale * residual

    def audit_summary(self) -> Dict[str, object]:
        weights = self.candidate_level_weights.detach().cpu()
        scale = self.candidate_poi_scale.detach().cpu()
        return {
            "mode": self.mode,
            "num_pois": self.num_pois,
            "num_levels": self.num_levels,
            "level_vocab_sizes": list(self.level_vocab_sizes),
            "level_kappas": [float(value) for value in self.level_kappas.cpu()],
            "kappa_id": float(self.kappa_id),
            "level_weight_sum_max_abs_error": float(
                (weights.sum(dim=1) - 1.0).abs().max().item()
            ),
            "mean_level_weights": [
                float(value) for value in weights.mean(dim=0)
            ],
            "poi_scale": {
                "min": float(scale.min().item()),
                "median": float(scale.median().item()),
                "max": float(scale.max().item()),
                "mean": float(scale.mean().item()),
            },
        }


@dataclass(frozen=True)
class SupportBackoffSpec:
    backbone: str
    candidate_spatial_mode: str
    use_time: bool
    use_user: bool


class SupportBackoffNextPOIModel(CausalNextPOIModel):
    """Audited causal core plus a candidate-side geographic residual."""

    def __init__(
        self,
        *,
        spatial_lookup: torch.Tensor,
        spatial_vocab_sizes: Sequence[int],
        poi_support: torch.Tensor,
        level_cell_support: Sequence[torch.Tensor],
        candidate_spatial_mode: str,
        spatial_dim: int = 64,
        **kwargs,
    ):
        # The historical input path intentionally has no spatial branch.
        super().__init__(
            spatial_lookup=None,
            spatial_vocab_sizes=None,
            spatial_fusion="none",
            spatial_parameterization="fixed",
            **kwargs,
        )
        self.candidate_spatial_mode = str(candidate_spatial_mode)
        self.candidate_spatial = CandidateSpatialBackoff(
            spatial_lookup=spatial_lookup,
            level_vocab_sizes=spatial_vocab_sizes,
            poi_support=poi_support,
            level_cell_support=level_cell_support,
            hidden_size=self.hidden_size,
            spatial_dim=int(spatial_dim),
            mode=self.candidate_spatial_mode,
        )

    @property
    def support_spec(self) -> SupportBackoffSpec:
        return SupportBackoffSpec(
            backbone=self.backbone_name,
            candidate_spatial_mode=self.candidate_spatial_mode,
            use_time=self.use_time,
            use_user=self.use_user,
        )

    def forward(self, batch, mode: str = "train") -> Dict[str, torch.Tensor]:
        locations = batch.X_all_loc
        times = batch.X_all_tim
        device = locations.device
        lengths = torch.as_tensor(
            batch.X_lengths, dtype=torch.long, device=device
        )
        target_lengths = torch.as_tensor(
            batch.target_lengths, dtype=torch.long, device=device
        )

        sequence_hidden = self.encode_sequence(locations, times, lengths)
        target_hidden = self._target_suffix(
            sequence_hidden, lengths, target_lengths
        )

        classifier_hidden = target_hidden
        if self.user_embedding is not None:
            users = batch.X_users.long()
            user_hidden = self.user_embedding(users)
            repeated_users = torch.repeat_interleave(
                user_hidden, target_lengths, dim=0
            )
            classifier_hidden = torch.cat(
                [classifier_hidden, repeated_users], dim=-1
            )

        logits = self.classifier(classifier_hidden)
        logits = logits + self.candidate_spatial(target_hidden)
        outputs: Dict[str, torch.Tensor] = {"logits": logits}
        if mode == "train":
            outputs["loss"] = F.cross_entropy(
                logits, batch.Y_location.long()
            )
        return outputs

    def parameter_breakdown(self) -> Dict[str, int]:
        result = super().parameter_breakdown()
        result["candidate_spatial"] = sum(
            parameter.numel()
            for parameter in self.candidate_spatial.parameters()
        )
        result["total"] = sum(
            parameter.numel() for parameter in self.parameters()
        )
        result["trainable"] = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        return result
