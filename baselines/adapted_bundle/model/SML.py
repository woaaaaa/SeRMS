"""Self-supervised metric-learning adaptation for next-POI prediction.

Trajectory perturbations form positive pairs and a triplet-style metric loss
shapes the representation jointly with supervised POI prediction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SML(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3,
                 margin=0.5, contrastive_weight=0.1):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.margin = margin
        self.c_weight = contrastive_weight
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.lstm = nn.LSTM(loc_emb + tim_emb, hidden, 2, batch_first=True, dropout=dropout)
        H = hidden + uid_emb
        self.projection = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, hidden))
        self.dense = nn.Linear(H, loc_size)
        self.dropout = nn.Dropout(dropout)
        self._last_c_loss = torch.tensor(0.0)

    def _encode(self, locs, tims, lengths_t, add_noise=False):
        loc_e = self.emb_loc(locs)
        tim_e = self.emb_tim(tims)
        if add_noise:
            loc_e = loc_e + 0.01 * torch.randn_like(loc_e)
            tim_e = tim_e + 0.01 * torch.randn_like(tim_e)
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
        lengths = batch.X_lengths
        cur_lens = batch.target_lengths
        device = locs.device
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)
        tims_m = tims % self.tim_size
        out_anchor = self._encode(locs, tims_m, lengths_t, add_noise=False)
        Lmax = out_anchor.size(1)
        user_e = self.emb_uid(users)
        user_seq = user_e.unsqueeze(1).expand(-1, Lmax, -1)
        fused = torch.cat([out_anchor, user_seq], dim=-1)
        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        anc_feat = self.dropout(fused[bi, ti])

        if self.training and self.c_weight > 0:
            out_pos = self._encode(locs, tims_m, lengths_t, add_noise=True)
            pos_feat = torch.cat([out_pos, user_seq], dim=-1)[bi, ti]
            anc_z = self.projection(anc_feat)
            pos_z = self.projection(pos_feat)
            N = anc_z.size(0)
            if N > 1:
                dist_pos = F.pairwise_distance(anc_z, pos_z)
                neg_idx = torch.randperm(N, device=device)
                neg_z = anc_z[neg_idx]
                dist_neg = F.pairwise_distance(anc_z, neg_z)
                self._last_c_loss = F.relu(dist_pos - dist_neg + self.margin).mean()
            else:
                self._last_c_loss = torch.tensor(0.0, device=device)
        else:
            self._last_c_loss = torch.tensor(0.0, device=device)

        return self.dense(anc_feat)

    @property
    def contrastive_loss(self):
        return self._last_c_loss * self.c_weight
