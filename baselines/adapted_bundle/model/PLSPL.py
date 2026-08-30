"""PLSPL baseline — Personalized Long- and Short-term Preference Learning (TKDE'20).

Reimplementation on SeRMS batched data. Core ideas from the paper:
  1. Two LSTMs: one over (poi, time, user) for short-term POI preference,
     one over (category, time, user) for short-term category preference.
  2. Long-term preference: user embedding + bilinear transforms of poi/cat
     embeddings aggregated over the whole history.
  3. Personalized weights w_poi, w_cat, w_long per-user fuse the three views.

For the common interface, the first coarse Geohash token provides the region
proxy used by the category-preference branch. The personalized three-view
gating mechanism is retained.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PLSPL(nn.Module):
    def __init__(self, loc_size, tim_size, user_size, cat_size=36,
                 loc_emb=128, cat_emb=64, tim_emb=32, uid_emb=64,
                 hidden=256, dropout=0.3):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.cat_size = cat_size

        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_cat = nn.Embedding(cat_size, cat_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)

        in_poi = loc_emb + uid_emb + tim_emb
        in_cat = cat_emb + uid_emb + tim_emb
        self.lstm_poi = nn.LSTM(in_poi, hidden, 1, batch_first=True, dropout=0)
        self.lstm_cat = nn.LSTM(in_cat, hidden, 1, batch_first=True, dropout=0)
        self.fc_poi = nn.Linear(hidden, loc_size)
        self.fc_cat = nn.Linear(hidden, loc_size)
        self.fc_long = nn.Linear(uid_emb, loc_size)
        self.gate = nn.Embedding(user_size, 3)
        nn.init.zeros_(self.gate.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths = batch.X_lengths
        cur_lens = batch.target_lengths
        device = locs.device
        _, L = locs.shape

        if hasattr(batch, 'X_all_geohash'):
            gh = batch.X_all_geohash
            if gh.dim() == 3:
                cat = gh[:, :, 0].long() % self.cat_size
            else:
                cat = torch.zeros_like(locs)
        else:
            cat = torch.zeros_like(locs)

        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)
        user_vec = self.emb_uid(users).unsqueeze(1).expand(-1, L, -1)
        tim_vec = self.emb_tim(tims % self.tim_size)
        poi_vec = self.emb_loc(locs)
        cat_vec = self.emb_cat(cat)
        x_poi = self.dropout(torch.cat([poi_vec, user_vec, tim_vec], dim=-1))
        x_cat = self.dropout(torch.cat([cat_vec, user_vec, tim_vec], dim=-1))

        packed_poi = nn.utils.rnn.pack_padded_sequence(
            x_poi, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        packed_cat = nn.utils.rnn.pack_padded_sequence(
            x_cat, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out_p, _ = self.lstm_poi(packed_poi)
        out_p, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True)
        out_c, _ = self.lstm_cat(packed_cat)
        out_c, _ = nn.utils.rnn.pad_packed_sequence(out_c, batch_first=True)
        Lmax = out_p.size(1)

        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]

        logit_p = self.fc_poi(out_p[bi, ti])
        logit_c = self.fc_cat(out_c[bi, ti])
        logit_l = self.fc_long(self.emb_uid(users)[bi])
        gate = F.softmax(self.gate(users)[bi], dim=-1)
        return (gate[:, 0:1] * logit_p
                + gate[:, 1:2] * logit_c
                + gate[:, 2:3] * logit_l)
