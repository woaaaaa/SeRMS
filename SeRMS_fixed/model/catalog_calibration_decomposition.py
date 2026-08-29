"""Lightweight catalog-level calibration that decomposes SDSM and MLGE signals.

The model predicts coarse catalog attributes from the same causal query hidden
state used by the POI classifier. Attribute logits are mapped back to candidate
POIs through a fixed catalog lookup and added as a small calibration term. No
LLM, retrieval module, or additional sequence encoder is introduced.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class CatalogCalibrationDecomposition(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        catalog_lookup: torch.Tensor,
        vocabulary_sizes: Sequence[int],
        *,
        active_levels: Iterable[int],
        calibration_scale: float = 0.2,
    ):
        super().__init__()
        self.base = base
        self.loc_size = int(base.loc_size)
        self.hidden_size = int(base.hidden_size)
        self.calibration_scale = float(calibration_scale)
        self.active_levels = tuple(int(level) for level in active_levels)

        lookup = torch.as_tensor(catalog_lookup, dtype=torch.long)
        if lookup.ndim != 2 or lookup.size(0) != self.loc_size:
            raise ValueError("catalog_lookup must have shape [loc_size, levels]")
        if lookup.size(1) != len(vocabulary_sizes):
            raise ValueError("catalog lookup level count mismatch")
        for level, size in enumerate(vocabulary_sizes):
            if int(lookup[:, level].min()) < 0 or int(lookup[:, level].max()) >= int(size):
                raise ValueError(f"catalog lookup out of range at level {level}")
        if any(level < 0 or level >= lookup.size(1) for level in self.active_levels):
            raise ValueError("active level out of range")
        self.register_buffer("catalog_lookup", lookup, persistent=True)

        classifier_dim = self.hidden_size
        if self.base.user_embedding is not None:
            classifier_dim += int(self.base.user_embedding.embedding_dim)
        self.catalog_heads = nn.ModuleList([
            nn.Linear(classifier_dim, int(size)) for size in vocabulary_sizes
        ])
        # LayerNorm over each catalog vocabulary matches the recovered historical
        # candidate-calibration parameterization and prevents a large vocabulary
        # from dominating solely by logit scale.
        self.catalog_norms = nn.ModuleList([
            nn.LayerNorm(int(size)) for size in vocabulary_sizes
        ])

    def encode_sequence(self, locations, times, lengths):
        return self.base.encode_sequence(locations, times, lengths)

    def _classifier_hidden_and_base_logits(self, batch):
        locations = batch.X_all_loc
        times = batch.X_all_tim
        lengths = torch.as_tensor(batch.X_lengths, dtype=torch.long, device=locations.device)
        target_lengths = torch.as_tensor(batch.target_lengths, dtype=torch.long, device=locations.device)
        sequence_hidden = self.base.encode_sequence(locations, times, lengths)
        target_hidden = self.base._target_suffix(sequence_hidden, lengths, target_lengths)
        if self.base.user_embedding is not None:
            user_hidden = self.base.user_embedding(batch.X_users.long())
            repeated_users = torch.repeat_interleave(user_hidden, target_lengths, dim=0)
            classifier_hidden = torch.cat([target_hidden, repeated_users], dim=-1)
        else:
            classifier_hidden = target_hidden
        return classifier_hidden, self.base.classifier(classifier_hidden)

    def _candidate_calibration(self, classifier_hidden: torch.Tensor):
        level_logits = []
        candidate_terms = []
        for level, (head, norm) in enumerate(zip(self.catalog_heads, self.catalog_norms)):
            logits = norm(head(classifier_hidden))
            level_logits.append(logits)
            if level in self.active_levels:
                candidate_terms.append(logits[:, self.catalog_lookup[:, level]])
        if candidate_terms:
            candidate_score = torch.stack(candidate_terms, dim=0).mean(dim=0)
        else:
            candidate_score = torch.zeros(
                classifier_hidden.size(0),
                self.loc_size,
                device=classifier_hidden.device,
                dtype=classifier_hidden.dtype,
            )
        return candidate_score, level_logits

    def forward(self, batch, mode: str = "train"):
        classifier_hidden, base_logits = self._classifier_hidden_and_base_logits(batch)
        calibration, level_logits = self._candidate_calibration(classifier_hidden)
        logits = base_logits + self.calibration_scale * calibration
        outputs = {
            "logits": logits,
            "base_logits": base_logits,
            "catalog_calibration": calibration,
            "level_logits": level_logits,
        }
        if mode == "train":
            poi_ce = F.cross_entropy(logits, batch.Y_location.long())
            outputs["poi_ce"] = poi_ce
            outputs["loss"] = poi_ce
        return outputs

    def parameter_breakdown(self):
        result = dict(self.base.parameter_breakdown())
        extra = sum(p.numel() for module in list(self.catalog_heads) + list(self.catalog_norms) for p in module.parameters())
        result["catalog_calibration_extra"] = int(extra)
        result["total"] = sum(p.numel() for p in self.parameters())
        result["trainable"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return result
