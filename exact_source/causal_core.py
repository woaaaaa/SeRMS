"""Strictly autoregressive core models for controlled next-POI experiments.

This module is intentionally independent from the legacy four-module SeRMS
implementation.  It contains only the components needed to isolate:

1. recurrent vs. Transformer sequence architecture;
2. random vs. pretrained Transformer weights; and
3. POI-only vs. category-aware fusion; and
4. static catalog-only hierarchical spatial fusion.

Every sequence encoder in this file is prefix-only.  Category and spatial
fusion are position-wise, so information from positions after ``t`` cannot
affect the representation or prediction at ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM


class CausalGRUEncoder(nn.Module):
    """A unidirectional GRU baseline with the same input/output width."""

    def __init__(self, hidden_size: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=int(num_layers),
            batch_first=True,
            bidirectional=False,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(self.hidden_size)

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Padding is always on the right.  A unidirectional GRU therefore cannot
        # propagate padded/future positions into any valid prefix position.
        output, _ = self.gru(inputs_embeds)
        output = self.norm(output)
        return output * attention_mask.unsqueeze(-1).to(output.dtype)


class CausalPythiaEncoder(nn.Module):
    """GPT-NeoX/Pythia encoder that delegates causal-mask creation to HF.

    The legacy implementation called decoder layers directly with a four-
    dimensional boolean matrix.  That bypassed ``GPTNeoXModel.forward`` and its
    triangular mask preparation.  Here a standard two-dimensional padding mask
    is supplied to the complete model, which combines it with the causal mask.
    """

    def __init__(self, model_path: str, pretrained: bool = True):
        super().__init__()
        if pretrained:
            causal_lm = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
            )
        else:
            config = AutoConfig.from_pretrained(model_path, local_files_only=True)
            causal_lm = AutoModelForCausalLM.from_config(config)

        self.model = causal_lm.gpt_neox
        self.hidden_size = int(self.model.config.hidden_size)

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask.to(dtype=torch.long),
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state


class CategoryFusion(nn.Module):
    """Position-wise category fusion with shared category representations.

    ``add`` and ``gate`` use exactly the same category embedding, projection,
    normalization, and dropout.  The gated variant uses a parameter-free cosine
    reliability score, so the two alternatives have exactly the same number of
    parameters.
    """

    MODES = {"add", "gate"}

    def __init__(
        self,
        num_categories: int,
        hidden_size: int,
        category_dim: int = 64,
        mode: str = "add",
        dropout: float = 0.1,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported category fusion mode: {mode}")
        if int(num_categories) < 1:
            raise ValueError("num_categories must be positive")

        self.mode = mode
        self.num_categories = int(num_categories)
        self.hidden_size = int(hidden_size)
        self.embedding = nn.Embedding(self.num_categories, int(category_dim))
        self.projection = nn.Linear(int(category_dim), self.hidden_size, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(self.hidden_size)

    def forward(self, hidden: torch.Tensor, category_ids: torch.Tensor) -> torch.Tensor:
        category_ids = category_ids.long().clamp(0, self.num_categories - 1)
        category = self.dropout(self.projection(self.embedding(category_ids)))
        if self.mode == "gate":
            # Maps cosine similarity from [-1, 1] to a scalar reliability in
            # [0, 1].  Backbone/category representations still learn through
            # this operation, but no extra gate parameters confound add vs gate.
            similarity = F.cosine_similarity(hidden, category, dim=-1).unsqueeze(-1)
            weight = 0.5 * (similarity + 1.0)
            category = weight * category
        return self.norm(hidden + category)


class HierarchicalSpatialFusion(nn.Module):
    """Parameter-matched fusion over true geohash-prefix cell IDs.

    All modes instantiate and execute exactly the same embedding tables,
    query/projection layers, normalization and dropout.  They differ only in
    deterministic level weights and in the final fixed residual coefficient:

    * ``off`` computes the complete branch but multiplies its residual by zero;
    * ``single`` selects the finest configured level (precision 6);
    * ``mean`` gives all configured levels equal weight; and
    * ``attn`` learns input-conditioned weights over levels.

    The module receives *cell IDs for complete geohash prefixes*.  It must not
    be fed the legacy 12-element per-character base36 representation.
    """

    MODES = {"off", "single", "mean", "attn"}

    def __init__(
        self,
        *,
        level_vocab_sizes: Sequence[int],
        hidden_size: int,
        spatial_dim: int = 64,
        mode: str = "attn",
        dropout: float = 0.1,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported spatial fusion mode: {mode}")
        vocab_sizes = tuple(int(size) for size in level_vocab_sizes)
        if len(vocab_sizes) < 1 or any(size < 1 for size in vocab_sizes):
            raise ValueError("level_vocab_sizes must contain positive sizes")
        if int(hidden_size) < 1 or int(spatial_dim) < 1:
            raise ValueError("hidden_size and spatial_dim must be positive")

        self.mode = mode
        self.level_vocab_sizes = vocab_sizes
        self.num_levels = len(vocab_sizes)
        self.hidden_size = int(hidden_size)
        self.spatial_dim = int(spatial_dim)
        self.level_embeddings = nn.ModuleList(
            [nn.Embedding(size, self.spatial_dim) for size in vocab_sizes]
        )
        self.query = nn.Linear(self.hidden_size, self.spatial_dim, bias=False)
        self.projection = nn.Linear(self.spatial_dim, self.hidden_size, bias=False)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, hidden: torch.Tensor, cell_ids: torch.Tensor) -> torch.Tensor:
        if cell_ids.shape != hidden.shape[:2] + (self.num_levels,):
            raise ValueError(
                "cell_ids must have shape [batch, length, num_levels]; "
                f"got {tuple(cell_ids.shape)} for hidden {tuple(hidden.shape)}"
            )
        cell_ids = cell_ids.long()
        for level, vocab_size in enumerate(self.level_vocab_sizes):
            level_ids = cell_ids[..., level]
            if level_ids.numel() and (
                int(level_ids.min().item()) < 0
                or int(level_ids.max().item()) >= vocab_size
            ):
                raise ValueError(f"Spatial cell ID is out of range at level {level}")

        level_vectors = torch.stack(
            [
                embedding(cell_ids[..., level])
                for level, embedding in enumerate(self.level_embeddings)
            ],
            dim=-2,
        )

        # Compute the adaptive path in every mode.  This keeps the forward path
        # and stochastic-operation count matched even for fixed-weight controls.
        query = self.query(hidden).unsqueeze(-2)
        scores = (query * level_vectors).sum(dim=-1) / (self.spatial_dim ** 0.5)
        adaptive_weights = torch.softmax(scores, dim=-1)

        if self.mode in {"off", "attn"}:
            weights = adaptive_weights
        elif self.mode == "single":
            fixed_weights = torch.zeros_like(adaptive_weights)
            fixed_weights[..., -1] = 1.0
            # Retain a zero-gradient connection to the query path so AdamW sees
            # the same parameter set in every matched control.
            weights = fixed_weights + 0.0 * adaptive_weights
        else:  # mean
            fixed_weights = torch.full_like(adaptive_weights, 1.0 / self.num_levels)
            weights = fixed_weights + 0.0 * adaptive_weights

        pooled = (weights.unsqueeze(-1) * level_vectors).sum(dim=-2)
        spatial = self.dropout(self.norm(self.projection(pooled)))
        residual_scale = 0.0 if self.mode == "off" else 1.0
        return hidden + residual_scale * spatial


class FixedHierarchicalSpatialFusion(nn.Module):
    """Query-free, exactly matched fixed-weight spatial controls.

    This is the decisive v4 parameterization.  It contains only the parameters
    used by every arm: three prefix-cell embedding tables, one output
    projection, and one LayerNorm.  No attention query or other unused capacity
    is instantiated.  ``off``, ``single`` and ``mean`` therefore have identical
    parameters, construction RNG and stochastic forward operations.
    """

    MODES = {"off", "single", "mean"}

    def __init__(
        self,
        *,
        level_vocab_sizes: Sequence[int],
        hidden_size: int,
        spatial_dim: int = 64,
        mode: str = "mean",
        dropout: float = 0.1,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported fixed spatial fusion mode: {mode}")
        vocab_sizes = tuple(int(size) for size in level_vocab_sizes)
        if len(vocab_sizes) < 1 or any(size < 1 for size in vocab_sizes):
            raise ValueError("level_vocab_sizes must contain positive sizes")
        if int(hidden_size) < 1 or int(spatial_dim) < 1:
            raise ValueError("hidden_size and spatial_dim must be positive")

        self.mode = mode
        self.level_vocab_sizes = vocab_sizes
        self.num_levels = len(vocab_sizes)
        self.hidden_size = int(hidden_size)
        self.spatial_dim = int(spatial_dim)
        self.level_embeddings = nn.ModuleList(
            [nn.Embedding(size, self.spatial_dim) for size in vocab_sizes]
        )
        self.projection = nn.Linear(self.spatial_dim, self.hidden_size, bias=False)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, hidden: torch.Tensor, cell_ids: torch.Tensor) -> torch.Tensor:
        if cell_ids.shape != hidden.shape[:2] + (self.num_levels,):
            raise ValueError(
                "cell_ids must have shape [batch, length, num_levels]; "
                f"got {tuple(cell_ids.shape)} for hidden {tuple(hidden.shape)}"
            )
        cell_ids = cell_ids.long()
        for level, vocab_size in enumerate(self.level_vocab_sizes):
            level_ids = cell_ids[..., level]
            if level_ids.numel() and (
                int(level_ids.min().item()) < 0
                or int(level_ids.max().item()) >= vocab_size
            ):
                raise ValueError(f"Spatial cell ID is out of range at level {level}")

        level_vectors = torch.stack(
            [
                embedding(cell_ids[..., level])
                for level, embedding in enumerate(self.level_embeddings)
            ],
            dim=-2,
        )
        if self.mode == "single":
            weights = torch.zeros(
                self.num_levels,
                dtype=level_vectors.dtype,
                device=level_vectors.device,
            )
            weights[-1] = 1.0
        else:
            # G0 computes the same mean branch as G2/G4, then zeros only the
            # final residual.  Thus all module parameters receive zero tensors
            # rather than being omitted from the optimizer path.
            weights = torch.full(
                (self.num_levels,),
                1.0 / self.num_levels,
                dtype=level_vectors.dtype,
                device=level_vectors.device,
            )
        pooled = (level_vectors * weights.view(1, 1, -1, 1)).sum(dim=-2)
        spatial = self.dropout(self.norm(self.projection(pooled)))
        residual_scale = 0.0 if self.mode == "off" else 1.0
        return hidden + residual_scale * spatial


def shuffle_category_lookup(category_lookup: torch.Tensor, seed: int) -> torch.Tensor:
    """Shuffle POI-to-category assignments while preserving category counts.

    POI ID 0 is a real item in these datasets; padding is distinguished by the
    length mask rather than by reserving an ID.  This is not a mere relabeling
    of category IDs: category assignments are permuted across
    POIs, which destroys POI/category correspondence while retaining the exact
    marginal category-frequency multiset.
    """

    lookup = torch.as_tensor(category_lookup, dtype=torch.long).clone().cpu()
    if lookup.numel() <= 1:
        return lookup
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    permutation = torch.randperm(lookup.numel(), generator=generator)
    return lookup[permutation]


def shuffle_spatial_lookup(spatial_lookup: torch.Tensor, seed: int) -> torch.Tensor:
    """Jointly permute POI-to-prefix tuples while preserving their hierarchy.

    Permuting complete rows, rather than independently shuffling each level,
    preserves every per-level marginal and every valid parent/child tuple.  It
    destroys only the association between a POI ID and its true coordinates.
    """

    lookup = torch.as_tensor(spatial_lookup, dtype=torch.long).clone().cpu()
    if lookup.ndim != 2:
        raise ValueError("spatial_lookup must have shape [num_pois, num_levels]")
    if lookup.size(0) <= 1:
        return lookup
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    permutation = torch.randperm(lookup.size(0), generator=generator)
    return lookup[permutation]


@dataclass(frozen=True)
class CausalCoreSpec:
    backbone: str
    category_fusion: str
    spatial_fusion: str
    spatial_parameterization: str
    use_time: bool
    use_user: bool


class CausalNextPOIModel(nn.Module):
    """Minimal strictly autoregressive next-POI recommender."""

    BACKBONES = {"gru", "transformer", "pythia"}
    FUSIONS = {"none", "add", "gate"}
    SPATIAL_FUSIONS = {"none", "off", "single", "mean", "attn"}

    def __init__(
        self,
        *,
        loc_size: int,
        user_size: int,
        category_lookup: torch.Tensor,
        num_categories: int,
        backbone: str,
        model_path: Optional[str] = None,
        hidden_size: int = 512,
        user_dim: int = 64,
        category_dim: int = 64,
        category_fusion: str = "none",
        spatial_lookup: Optional[torch.Tensor] = None,
        spatial_vocab_sizes: Optional[Sequence[int]] = None,
        spatial_dim: int = 64,
        spatial_fusion: str = "none",
        spatial_parameterization: str = "attention",
        use_time: bool = False,
        use_user: bool = False,
        time_vocab_size: int = 48,
        dropout: float = 0.1,
    ):
        super().__init__()
        if backbone not in self.BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone}")
        if category_fusion not in self.FUSIONS:
            raise ValueError(f"Unsupported category fusion: {category_fusion}")
        if spatial_fusion not in self.SPATIAL_FUSIONS:
            raise ValueError(f"Unsupported spatial fusion: {spatial_fusion}")
        if spatial_parameterization not in {"attention", "fixed"}:
            raise ValueError(
                f"Unsupported spatial parameterization: {spatial_parameterization}"
            )
        if spatial_parameterization == "fixed" and spatial_fusion == "attn":
            raise ValueError("Fixed spatial parameterization cannot use attention mode")
        if backbone in {"transformer", "pythia"} and not model_path:
            raise ValueError("model_path is required for Transformer/Pythia backbones")

        self.loc_size = int(loc_size)
        self.user_size = int(user_size)
        self.backbone_name = backbone
        self.category_fusion_name = category_fusion
        self.spatial_fusion_name = spatial_fusion
        self.spatial_parameterization_name = spatial_parameterization
        self.use_time = bool(use_time)
        self.use_user = bool(use_user)

        category_lookup = torch.as_tensor(category_lookup, dtype=torch.long).reshape(-1)
        if category_lookup.numel() != self.loc_size:
            raise ValueError(
                f"category_lookup has {category_lookup.numel()} entries; expected {self.loc_size}"
            )
        if int(num_categories) < 1:
            raise ValueError("num_categories must be positive")
        if int(category_lookup.min()) < 0 or int(category_lookup.max()) >= int(num_categories):
            raise ValueError("category_lookup contains an out-of-range category ID")
        self.register_buffer("category_lookup", category_lookup, persistent=True)

        if spatial_fusion == "none":
            if spatial_lookup is not None or spatial_vocab_sizes is not None:
                raise ValueError(
                    "spatial_lookup/spatial_vocab_sizes require an active spatial fusion mode"
                )
            normalized_spatial_lookup = None
            normalized_spatial_vocab_sizes = None
        else:
            if spatial_lookup is None or spatial_vocab_sizes is None:
                raise ValueError(
                    "Active spatial fusion requires spatial_lookup and spatial_vocab_sizes"
                )
            normalized_spatial_lookup = torch.as_tensor(
                spatial_lookup, dtype=torch.long
            ).clone()
            normalized_spatial_vocab_sizes = tuple(
                int(size) for size in spatial_vocab_sizes
            )
            if normalized_spatial_lookup.ndim != 2:
                raise ValueError("spatial_lookup must have shape [loc_size, num_levels]")
            if normalized_spatial_lookup.size(0) != self.loc_size:
                raise ValueError("spatial_lookup row count must equal loc_size")
            if normalized_spatial_lookup.size(1) != len(normalized_spatial_vocab_sizes):
                raise ValueError(
                    "spatial_lookup level count must match spatial_vocab_sizes"
                )
            for level, vocab_size in enumerate(normalized_spatial_vocab_sizes):
                level_ids = normalized_spatial_lookup[:, level]
                if vocab_size < 1 or int(level_ids.min()) < 0 or int(level_ids.max()) >= vocab_size:
                    raise ValueError(f"Invalid spatial lookup at level {level}")
            self.register_buffer(
                "spatial_lookup", normalized_spatial_lookup, persistent=True
            )

        # Resolve the representation width without constructing the backbone.
        # A randomly initialized GPT-NeoX consumes a large number of RNG draws,
        # whereas loading pretrained Pythia weights does not.  Shared modules
        # must therefore be instantiated first; otherwise an A2/A3 comparison
        # would also change the initial POI embedding and prediction head.
        if backbone == "gru":
            self.hidden_size = int(hidden_size)
        else:
            backbone_config = AutoConfig.from_pretrained(
                str(model_path), local_files_only=True
            )
            self.hidden_size = int(backbone_config.hidden_size)

        # POI 0 is a valid item.  Padded positions are removed with valid_mask.
        self.poi_embedding = nn.Embedding(self.loc_size, self.hidden_size)
        self.time_embedding = (
            nn.Embedding(int(time_vocab_size), self.hidden_size)
            if self.use_time
            else None
        )
        self.input_norm = nn.LayerNorm(self.hidden_size)
        self.input_dropout = nn.Dropout(float(dropout))

        self.user_embedding = (
            nn.Embedding(self.user_size, int(user_dim))
            if self.use_user
            else None
        )
        self.output_norm = nn.LayerNorm(self.hidden_size)
        classifier_input = self.hidden_size + (int(user_dim) if self.use_user else 0)
        self.classifier = nn.Linear(classifier_input, self.loc_size)

        # Construct the backbone only after every shared input/output module.
        # With the same seed, random-GPT-NeoX and pretrained-Pythia variants now
        # have bitwise-identical non-backbone parameters at initialization.
        if backbone == "gru":
            self.encoder = CausalGRUEncoder(
                hidden_size=self.hidden_size,
                num_layers=2,
                dropout=dropout,
            )
        else:
            self.encoder = CausalPythiaEncoder(
                model_path=str(model_path),
                pretrained=(backbone == "pythia"),
            )

        # Instantiate optional category parameters after every shared component.
        # With the same seed, ID/add/gate runs therefore start from identical
        # encoder, POI-embedding and classifier parameters.
        self.category_fusion = (
            CategoryFusion(
                num_categories=int(num_categories),
                hidden_size=self.hidden_size,
                category_dim=int(category_dim),
                mode=category_fusion,
                dropout=dropout,
            )
            if category_fusion != "none"
            else None
        )

        # Every matched spatial control instantiates the exact same module.  The
        # mode changes no parameter shape or construction order.
        if spatial_fusion == "none":
            self.spatial_fusion = None
        elif spatial_parameterization == "fixed":
            self.spatial_fusion = FixedHierarchicalSpatialFusion(
                level_vocab_sizes=normalized_spatial_vocab_sizes,
                hidden_size=self.hidden_size,
                spatial_dim=int(spatial_dim),
                mode=spatial_fusion,
                dropout=dropout,
            )
        else:
            self.spatial_fusion = HierarchicalSpatialFusion(
                level_vocab_sizes=normalized_spatial_vocab_sizes,
                hidden_size=self.hidden_size,
                spatial_dim=int(spatial_dim),
                mode=spatial_fusion,
                dropout=dropout,
            )

    @property
    def spec(self) -> CausalCoreSpec:
        return CausalCoreSpec(
            backbone=self.backbone_name,
            category_fusion=self.category_fusion_name,
            spatial_fusion=self.spatial_fusion_name,
            spatial_parameterization=self.spatial_parameterization_name,
            use_time=self.use_time,
            use_user=self.use_user,
        )

    @staticmethod
    def _valid_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
        positions = torch.arange(max_length, device=lengths.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

    def encode_sequence(
        self,
        locations: torch.Tensor,
        times: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        valid_mask = self._valid_mask(lengths, locations.size(1))
        hidden = self.poi_embedding(locations)
        if self.time_embedding is not None:
            time_ids = times.long().clamp(0, self.time_embedding.num_embeddings - 1)
            hidden = hidden + self.time_embedding(time_ids)
        hidden = self.input_dropout(self.input_norm(hidden))
        if self.category_fusion is not None:
            category_ids = self.category_lookup[locations]
            hidden = self.category_fusion(hidden, category_ids)
        if self.spatial_fusion is not None:
            cell_ids = self.spatial_lookup[locations]
            hidden = self.spatial_fusion(hidden, cell_ids)

        # Fuse only static metadata available at each input position before the
        # causal backbone.  Earlier metadata can inform later predictions, while
        # the backbone mask prevents the reverse (future-to-past) direction.
        hidden = hidden * valid_mask.unsqueeze(-1).to(hidden.dtype)
        hidden = self.encoder(hidden, valid_mask)
        hidden = self.output_norm(hidden)
        return hidden * valid_mask.unsqueeze(-1).to(hidden.dtype)

    @staticmethod
    def _target_suffix(
        sequence_hidden: torch.Tensor,
        lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        pieces = []
        for row in range(sequence_hidden.size(0)):
            length = int(lengths[row].item())
            target_length = int(target_lengths[row].item())
            if target_length < 1 or target_length > length:
                raise ValueError(
                    f"Invalid target length {target_length} for sequence length {length}"
                )
            pieces.append(sequence_hidden[row, length - target_length:length])
        return torch.cat(pieces, dim=0)

    def forward(self, batch, mode: str = "train") -> Dict[str, torch.Tensor]:
        locations = batch.X_all_loc
        times = batch.X_all_tim
        device = locations.device
        lengths = torch.as_tensor(batch.X_lengths, dtype=torch.long, device=device)
        target_lengths = torch.as_tensor(batch.target_lengths, dtype=torch.long, device=device)

        sequence_hidden = self.encode_sequence(locations, times, lengths)
        target_hidden = self._target_suffix(sequence_hidden, lengths, target_lengths)

        if self.user_embedding is not None:
            users = batch.X_users.long()
            user_hidden = self.user_embedding(users)
            repeated_users = torch.repeat_interleave(user_hidden, target_lengths, dim=0)
            target_hidden = torch.cat([target_hidden, repeated_users], dim=-1)
        logits = self.classifier(target_hidden)

        outputs: Dict[str, torch.Tensor] = {"logits": logits}
        if mode == "train":
            outputs["loss"] = F.cross_entropy(logits, batch.Y_location.long())
        return outputs

    def parameter_breakdown(self) -> Dict[str, int]:
        groups = {
            "encoder": self.encoder,
            "poi_embedding": self.poi_embedding,
            "time_embedding": self.time_embedding,
            "category_fusion": self.category_fusion,
            "spatial_fusion": self.spatial_fusion,
            "user_embedding": self.user_embedding,
            "prediction_head": nn.ModuleList([self.output_norm, self.classifier]),
        }
        result: Dict[str, int] = {}
        for name, module in groups.items():
            result[name] = 0 if module is None else sum(p.numel() for p in module.parameters())
        result["total"] = sum(p.numel() for p in self.parameters())
        result["trainable"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return result
