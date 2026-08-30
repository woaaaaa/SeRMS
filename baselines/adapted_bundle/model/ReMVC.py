"""ReMVC — recurrent multi-view representation adaptation for next-POI ranking.

Spatial and temporal trajectory views are encoded separately, aligned with a
cross-view contrastive objective, and fused for supervised POI prediction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReMVC(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3, tau=0.05, contrastive_weight=0.1):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.tau = tau
        self.c_weight = contrastive_weight
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.lstm_spatial = nn.LSTM(loc_emb, hidden, 2, batch_first=True, dropout=dropout)
        self.lstm_temporal = nn.LSTM(tim_emb, hidden, 2, batch_first=True, dropout=dropout)
        self.proj_spatial = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
        self.proj_temporal = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
        self.fusion = nn.Linear(2 * hidden + uid_emb, hidden)
        self.dense = nn.Linear(hidden, loc_size)
        self.dropout = nn.Dropout(dropout)
        self._last_c_loss = torch.tensor(0.0)

    def _encode_view(self, emb, lstm, lengths_t):
        x = self.dropout(emb)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = lstm(packed)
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
        loc_e = self.emb_loc(locs)
        tim_e = self.emb_tim(tims % self.tim_size)
        out_spatial = self._encode_view(loc_e, self.lstm_spatial, lengths_t)
        out_temporal = self._encode_view(tim_e, self.lstm_temporal, lengths_t)
        Lmax = out_spatial.size(1)
        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        spatial_feat = out_spatial[bi, ti]
        temporal_feat = out_temporal[bi, ti]

        if self.training and self.c_weight > 0:
            spatial_z = F.normalize(self.proj_spatial(spatial_feat), dim=-1)
            temporal_z = F.normalize(self.proj_temporal(temporal_feat), dim=-1)
            logits_c = spatial_z @ temporal_z.t() / self.tau
            labels_c = torch.arange(spatial_z.size(0), device=device)
            self._last_c_loss = F.cross_entropy(logits_c, labels_c)
        else:
            self._last_c_loss = torch.tensor(0.0, device=device)

        uid_e = self.emb_uid(users)[bi]
        fused = torch.cat([spatial_feat, temporal_feat, uid_e], dim=-1)
        fused = self.dropout(torch.relu(self.fusion(fused)))
        return self.dense(fused)

    @property
    def contrastive_loss(self):
        return self._last_c_loss * self.c_weight
