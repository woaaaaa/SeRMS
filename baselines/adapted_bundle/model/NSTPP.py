"""NSTPP adaptation for discrete complete-catalog next-POI ranking.

The history encoder produces a conditional event representation. A discrete
candidate head supplies POI scores and a scalar intensity regularizer retains
the point-process training signal under the common ranking interface.
"""
import torch
import torch.nn as nn


class NSTPP(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3, intensity_weight=0.05):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.intensity_weight = intensity_weight
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.history_lstm = nn.LSTM(loc_emb + tim_emb, hidden, 2, batch_first=True, dropout=dropout)
        self.mark_head = nn.Linear(hidden + uid_emb, loc_size)
        self.intensity_head = nn.Linear(hidden + uid_emb, 1)
        self.dropout = nn.Dropout(dropout)
        self._last_aux_loss = torch.tensor(0.0)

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
        x = self.dropout(torch.cat([loc_e, tim_e], dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.history_lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        Lmax = out.size(1)
        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        h = out[bi, ti]
        uid_e = self.emb_uid(users)[bi]
        feat = self.dropout(torch.cat([h, uid_e], dim=-1))
        logits = self.mark_head(feat)
        log_intensity = self.intensity_head(feat).squeeze(-1)
        self._last_aux_loss = (log_intensity ** 2).mean() * self.intensity_weight
        return logits

    @property
    def contrastive_loss(self):
        return self._last_aux_loss
