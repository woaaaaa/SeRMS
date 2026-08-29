"""Shared-head Dynamic Intent Mixture Network for strict causal next-POI ranking.

This is a continuity-preserving refinement of the submitted DIN:
- keep K intent prototypes, intent-specific experts, dynamic routing,
  orthogonality, and expert-diversity regularization;
- replace K full-catalog classifiers with hidden-space intent residuals followed
  by the existing shared POI classifier;
- optionally regularize mean router utilization to mitigate expert collapse.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedHeadDINCore(nn.Module):
    def __init__(self, hidden_size: int, num_intents: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_intents = int(num_intents)
        self.intent_emb = nn.Parameter(torch.randn(self.num_intents, 64))
        nn.init.orthogonal_(self.intent_emb)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size + 64, 128),
                nn.ReLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(128, self.hidden_size),
            )
            for _ in range(self.num_intents)
        ])
        self.router = nn.Sequential(
            nn.Linear(self.hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_intents),
        )
        self.alpha_gate = nn.Sequential(
            nn.Linear(self.hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Start at the submitted intended fusion ratio 0.3 while allowing
        # prefix-local context adaptation.
        nn.init.zeros_(self.alpha_gate[-1].weight)
        nn.init.constant_(self.alpha_gate[-1].bias, float(torch.logit(torch.tensor(0.3))))
        self.norm = nn.LayerNorm(self.hidden_size)

    def forward(self, h: torch.Tensor):
        router_prob = F.softmax(self.router(h), dim=-1)
        expert_outputs = []
        for index in range(self.num_intents):
            intent = self.intent_emb[index].unsqueeze(0).expand(h.size(0), -1)
            expert_outputs.append(self.experts[index](torch.cat([h, intent], dim=-1)))
        stacked = torch.stack(expert_outputs, dim=1)  # [N, K, H]
        mixed = (router_prob.unsqueeze(-1) * stacked).sum(dim=1)
        alpha = torch.sigmoid(self.alpha_gate(h))
        fused = self.norm(h + alpha * mixed)

        q = F.normalize(self.intent_emb, dim=1)
        gram = q @ q.t()
        eye = torch.eye(self.num_intents, device=h.device)
        orthogonality = F.mse_loss(gram, eye)

        averages = [value.mean(dim=0) for value in expert_outputs]
        diversity = torch.tensor(0.0, device=h.device)
        pairs = 0
        for i in range(self.num_intents):
            for j in range(i + 1, self.num_intents):
                diversity = diversity + F.cosine_similarity(
                    averages[i].unsqueeze(0), averages[j].unsqueeze(0)
                ).abs().mean()
                pairs += 1
        if pairs:
            diversity = diversity / pairs

        mean_route = router_prob.mean(dim=0)
        target = torch.full_like(mean_route, 1.0 / self.num_intents)
        load_balance = self.num_intents * torch.sum((mean_route - target) ** 2)
        return fused, {
            "router_prob": router_prob,
            "alpha": alpha,
            "orthogonality": orthogonality,
            "diversity": diversity,
            "load_balance": load_balance,
        }


class SharedHeadCausalDIN(nn.Module):
    """GeoAR plus a shared-head intent mixture.

    All experimental arms instantiate the identical parameter graph. Disabled
    mode follows the exact GeoAR ranking path.
    """
    def __init__(
        self,
        base: nn.Module,
        *,
        active: bool,
        balance_weight: float,
        num_intents: int = 4,
        lambda_din: float = 0.1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.base = base
        self.active = bool(active)
        self.balance_weight = float(balance_weight)
        self.lambda_din = float(lambda_din)
        self.loc_size = int(base.loc_size)
        self.hidden_size = int(base.hidden_size)
        self.din = SharedHeadDINCore(
            hidden_size=self.hidden_size,
            num_intents=int(num_intents),
            dropout=float(dropout),
        )

    def encode_sequence(self, *args, **kwargs):
        return self.base.encode_sequence(*args, **kwargs)

    def _classify(self, batch, target_hidden: torch.Tensor, target_lengths: torch.Tensor):
        if self.base.user_embedding is not None:
            user_hidden = self.base.user_embedding(batch.X_users.long())
            repeated_users = torch.repeat_interleave(user_hidden, target_lengths, dim=0)
            classifier_hidden = torch.cat([target_hidden, repeated_users], dim=-1)
        else:
            classifier_hidden = target_hidden
        return self.base.classifier(classifier_hidden)

    def forward(self, batch, mode: str = "train"):
        locations = batch.X_all_loc
        times = batch.X_all_tim
        lengths = torch.as_tensor(batch.X_lengths, dtype=torch.long, device=locations.device)
        target_lengths = torch.as_tensor(batch.target_lengths, dtype=torch.long, device=locations.device)
        sequence_hidden = self.base.encode_sequence(locations, times, lengths)
        base_target_hidden = self.base._target_suffix(sequence_hidden, lengths, target_lengths)

        if self.active:
            target_hidden, diagnostics = self.din(base_target_hidden)
        else:
            target_hidden = base_target_hidden
            zero = torch.tensor(0.0, device=locations.device)
            diagnostics = {
                "router_prob": None,
                "alpha": torch.zeros((base_target_hidden.size(0), 1), device=locations.device),
                "orthogonality": zero,
                "diversity": zero,
                "load_balance": zero,
            }

        logits = self._classify(batch, target_hidden, target_lengths)
        out = {
            "logits": logits,
            "fusion_alpha": diagnostics["alpha"],
            "router_prob": diagnostics["router_prob"],
            "orthogonality": diagnostics["orthogonality"],
            "diversity": diagnostics["diversity"],
            "load_balance": diagnostics["load_balance"],
        }
        if mode == "train":
            ce = F.cross_entropy(logits, batch.Y_location.long())
            din_loss = diagnostics["orthogonality"] + diagnostics["diversity"]
            if self.active:
                din_loss = din_loss + self.balance_weight * diagnostics["load_balance"]
            else:
                din_loss = torch.tensor(0.0, device=logits.device)
            out["poi_ce"] = ce
            out["din_loss"] = din_loss
            out["loss"] = ce + (self.lambda_din * din_loss if self.active else 0.0)
        return out

    def parameter_breakdown(self):
        result = dict(self.base.parameter_breakdown())
        result["shared_head_din_extra"] = sum(p.numel() for p in self.din.parameters())
        result["total"] = sum(p.numel() for p in self.parameters())
        result["trainable"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return result
