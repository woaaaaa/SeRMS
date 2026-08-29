"""LSTM baseline (vanilla single-layer RNN on loc+tim embeddings).

Most basic sequential baseline — no attention, no user bias, no history split.
Used as a lower bound for ablation tables.
"""
import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3, rnn_type='LSTM'):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)

        in_dim = loc_emb + tim_emb
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(in_dim, hidden, 1, batch_first=True)
        else:
            self.rnn = nn.GRU(in_dim, hidden, 1, batch_first=True)
        self.fc = nn.Linear(hidden + uid_emb, loc_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths = batch.X_lengths
        cur_lens = batch.target_lengths

        device = locs.device
        B, L = locs.shape
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)

        x = self.dropout(torch.cat([
            self.emb_loc(locs), self.emb_tim(tims % self.tim_size)
        ], dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        Lmax = out.size(1)

        # extract hidden states at current-session positions
        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        query_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = query_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        h = out[bi, ti]
        uid_e = self.emb_uid(users)[bi]
        feat = self.dropout(torch.cat([h, uid_e], dim=-1))
        return self.fc(feat)
