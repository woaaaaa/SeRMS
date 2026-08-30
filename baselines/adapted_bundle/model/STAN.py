"""STAN — Spatial-Temporal Attention Network for Next POI.

Task-aligned batched implementation preserving multi-head self-attention and
history attention under the common next-POI interface.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class STAN(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3, n_heads=4):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.hidden = hidden
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.input_proj = nn.Linear(loc_emb + tim_emb, hidden)
        self.self_attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden * 2, hidden)
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.st_attn_q = nn.Linear(hidden, hidden)
        self.st_attn_k = nn.Linear(hidden, hidden)
        self.st_attn_v = nn.Linear(hidden, hidden)
        self.fc = nn.Linear(hidden + uid_emb, loc_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths_t = torch.tensor(batch.X_lengths, dtype=torch.long, device=locs.device)
        cur_lens_t = torch.tensor(batch.target_lengths, dtype=torch.long, device=locs.device)
        x = torch.cat([self.emb_loc(locs), self.emb_tim(tims % self.tim_size)], dim=-1)
        x = self.dropout(self.input_proj(x))
        lmax = x.size(1)
        padding_mask = torch.arange(lmax, device=locs.device).unsqueeze(0) >= lengths_t.unsqueeze(1)
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=padding_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        pos = torch.arange(lmax, device=locs.device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        hist_mask = (pos < hist_end) & (pos < lengths_t.unsqueeze(1))
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        q = self.st_attn_q(x[bi, ti])
        k = self.st_attn_k(x[bi])
        v = self.st_attn_v(x[bi])
        scores = torch.einsum('nh,nlh->nl', q, k) / math.sqrt(self.hidden)
        scores = scores.masked_fill(~hist_mask[bi], float('-inf'))
        any_h = hist_mask[bi].any(dim=1)
        attn = torch.zeros_like(scores)
        if any_h.any():
            attn[any_h] = F.softmax(scores[any_h], dim=1)
        ctx = torch.einsum('nl,nlh->nh', attn, v)
        uid_e = self.emb_uid(users)[bi]
        return self.fc(self.dropout(torch.cat([ctx, uid_e], dim=-1)))
