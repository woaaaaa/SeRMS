"""CACSR — Contrastive Pre-training with Adversarial Perturbations for Check-In
Sequence Representation Learning (AAAI'23, Gong et al.).

Task-aligned end-to-end reimplementation. The contrastive term is optimized
jointly with the supervised next-POI objective under the common interface.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CACSR(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3,
                 loc_noise_sigma=0.01, tim_noise_sigma=0.01,
                 tau=0.1, contrastive_weight=0.1):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.tau = tau
        self.c_weight = contrastive_weight
        self.loc_sigma = loc_noise_sigma
        self.tim_sigma = tim_noise_sigma
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.lstm = nn.LSTM(loc_emb + tim_emb, hidden, 2, batch_first=True,
                            bidirectional=False, dropout=dropout)
        h_dim = hidden + uid_emb
        self.projection = nn.Sequential(nn.Linear(h_dim, h_dim), nn.ReLU())
        self.dense = nn.Linear(h_dim, loc_size)
        self.dropout = nn.Dropout(dropout)
        self._last_c_loss = torch.tensor(0.0)

    def _encode(self, loc_e, tim_e, lengths_t, add_noise=False):
        if add_noise:
            loc_e = loc_e + self.loc_sigma * torch.randn_like(loc_e)
            tim_e = tim_e + self.tim_sigma * torch.randn_like(tim_e)
        x = self.dropout(torch.cat([loc_e, tim_e], dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return out

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths_t = torch.tensor(batch.X_lengths, dtype=torch.long, device=locs.device)
        cur_lens_t = torch.tensor(batch.target_lengths, dtype=torch.long, device=locs.device)
        tims_m = tims % self.tim_size
        loc_e = self.emb_loc(locs)
        tim_e = self.emb_tim(tims_m)
        user_e = self.emb_uid(users)
        out_anchor = self._encode(loc_e, tim_e, lengths_t, add_noise=False)
        lmax = out_anchor.size(1)
        user_seq = user_e.unsqueeze(1).expand(-1, lmax, -1)
        fused = torch.cat([out_anchor, user_seq], dim=-1)
        pos = torch.arange(lmax, device=locs.device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        anc_feat = self.dropout(fused[bi, ti])
        if self.training and self.c_weight > 0:
            out_pos = self._encode(loc_e, tim_e, lengths_t, add_noise=True)
            pos_feat = torch.cat([out_pos, user_seq], dim=-1)[bi, ti]
            anc_z = F.normalize(self.projection(anc_feat), dim=-1)
            pos_z = F.normalize(self.projection(pos_feat), dim=-1)
            logits_c = anc_z @ pos_z.t() / self.tau
            labels_c = torch.arange(anc_z.size(0), device=locs.device)
            self._last_c_loss = F.cross_entropy(logits_c, labels_c)
        else:
            self._last_c_loss = torch.tensor(0.0, device=locs.device)
        return self.dense(anc_feat)

    @property
    def contrastive_loss(self):
        return self._last_c_loss * self.c_weight
