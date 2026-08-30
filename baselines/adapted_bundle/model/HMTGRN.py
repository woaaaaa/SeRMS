"""HMT-GRN — Hierarchical Multi-Task Graph Recurrent Network (SIGIR'22).

Simplified reimplementation on SeRMS batched data, preserving the paper's
hierarchical multi-task idea: predict next-geohash at multiple resolutions as
auxiliary tasks, plus next-POI as main task.

Departures from the official repo for the common batched interface:
  - No GAT over spatial/temporal POI graphs.
  - Single LSTM over location and time embeddings.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HMTGRN(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=128, tim_emb=32, uid_emb=64,
                 hidden=256, dropout=0.3,
                 geohash_levels=(4, 6, 8, 10, 12),
                 geohash_vocab=36, aux_loss_weight=0.2):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.geohash_levels = geohash_levels
        self.geohash_vocab = geohash_vocab
        self.aux_loss_weight = aux_loss_weight
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.emb_geohash_levels = nn.ModuleList([
            nn.Embedding(geohash_vocab, loc_emb, padding_idx=0)
            for _ in geohash_levels
        ])
        self.rnn = nn.LSTM(loc_emb + tim_emb, hidden, 1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.aux_heads = nn.ModuleList([
            nn.Linear(hidden + loc_emb, geohash_vocab) for _ in geohash_levels
        ])
        self.fc_poi = nn.Linear(hidden + uid_emb, loc_size)

    def _aggregate_geohash_level(self, gh_codes, lvl_idx):
        lvl = min(lvl_idx, gh_codes.size(-1))
        return gh_codes[..., :lvl].sum(dim=-1).long() % self.geohash_vocab

    def forward(self, batch, return_aux=False):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths = batch.X_lengths
        cur_lens = batch.target_lengths
        device = locs.device
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)

        x = torch.cat([self.emb_loc(locs), self.emb_tim(tims % self.tim_size)], dim=-1)
        x = self.dropout(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        Lmax = out.size(1)

        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        gh = batch.X_all_geohash.long() if hasattr(batch, 'X_all_geohash') else None

        aux_logits = []
        aux_labels = []
        for k, lvl in enumerate(self.geohash_levels):
            if gh is None:
                continue
            bucket = self._aggregate_geohash_level(gh, lvl)
            gh_emb = self.emb_geohash_levels[k](bucket)
            feat = self.dropout(torch.cat([out[bi, ti], gh_emb[bi, ti]], dim=-1))
            aux_logits.append(self.aux_heads[k](feat))
            aux_labels.append(bucket[bi, ti])

        uid_e = self.emb_uid(users)[bi]
        logits = self.fc_poi(self.dropout(torch.cat([out[bi, ti], uid_e], dim=-1)))
        if return_aux:
            return logits, aux_logits, aux_labels
        return logits

    @staticmethod
    def aux_loss(logits_list, label_list, weight):
        if not logits_list:
            return torch.tensor(0.0)
        loss = sum(F.cross_entropy(l, y) for l, y in zip(logits_list, label_list))
        return weight * loss / len(logits_list)
