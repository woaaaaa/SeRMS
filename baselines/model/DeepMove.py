"""DeepMove (WWW'18) batch-version reimplementation.

Reference: Feng et al., "DeepMove: Predicting Human Mobility with Attentional
Recurrent Networks", WWW 2018. Original code: https://github.com/vonfeng/DeepMove

This file adapts the `TrajPreAttnAvgLongUser` variant (the one most commonly
cited as "DeepMove") to operate on batched, variable-length sequences produced
by SeRMS's `collate_session_based`. The key change from the original per-sample
code is that history/current splits are done per-sample inside a batched RNN
pass using `pack_padded_sequence`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepMove(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb_size=256, tim_emb_size=64, uid_emb_size=64,
                 hidden_size=256, rnn_type='GRU', attn_type='dot',
                 dropout=0.3):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.user_size = user_size
        self.hidden_size = hidden_size
        self.rnn_type = rnn_type
        self.attn_type = attn_type

        self.emb_loc = nn.Embedding(loc_size, loc_emb_size, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb_size)
        self.emb_uid = nn.Embedding(user_size, uid_emb_size)

        input_size = loc_emb_size + tim_emb_size
        if rnn_type == 'GRU':
            self.rnn = nn.GRU(input_size, hidden_size, 1, batch_first=True)
        elif rnn_type == 'LSTM':
            self.rnn = nn.LSTM(input_size, hidden_size, 1, batch_first=True)
        else:
            self.rnn = nn.RNN(input_size, hidden_size, 1, batch_first=True)

        # for attention between current state and historical-session representation
        if attn_type == 'general':
            self.attn_W = nn.Linear(hidden_size, hidden_size, bias=False)

        # project history (loc+tim emb) to hidden dim for attention keys/values
        self.fc_attn = nn.Linear(input_size, hidden_size)

        self.fc_final = nn.Linear(2 * hidden_size + uid_emb_size, loc_size)
        self.dropout = nn.Dropout(dropout)

    def _score(self, q, k):
        if self.attn_type == 'dot':
            return torch.matmul(q, k.transpose(-1, -2))
        elif self.attn_type == 'general':
            return torch.matmul(q, self.attn_W(k).transpose(-1, -2))
        raise ValueError(self.attn_type)

    def forward(self, batch):
        """Input: the SeRMS `session_Batch` object.

        Predicts the next-POI at each position of the current session (i.e. the
        last `target_lengths[i]` positions of sample i). Returns logits of shape
        [sum(target_lengths), loc_size] to match SeRMS's Y_location layout.
        """
        locs = batch.X_all_loc          # [B, L]
        tims = batch.X_all_tim          # [B, L]
        users = batch.X_users           # [B]
        lengths = batch.X_lengths       # list[int]
        cur_lens = batch.target_lengths # list[int]  (#checkins in current session)

        device = locs.device
        B, L = locs.shape
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)

        loc_e = self.emb_loc(locs)
        tim_e = self.emb_tim(tims % self.tim_size)
        x = self.dropout(torch.cat([loc_e, tim_e], dim=-1))   # [B, L, in]

        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        # out: [B, L_max, H]
        Lmax = out.size(1)

        hist_keys = torch.tanh(self.fc_attn(x[:, :Lmax, :]))  # [B, L_max, H]
        pos = torch.arange(Lmax, device=device).unsqueeze(0)  # [1, L_max]

        # history end for sample i = lengths[i] - cur_lens[i]
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)      # [B,1]

        # Collect (sample_idx, pos) pairs that correspond to current-session positions.
        # For sample i, these are positions [lengths[i]-cur_lens[i], lengths[i]).
        query_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))  # [B, L_max]

        q_idx = query_mask.nonzero(as_tuple=False)            # [N, 2] each row (b, t)
        bi = q_idx[:, 0]; ti = q_idx[:, 1]
        q = out[bi, ti]                                       # [N, H]

        # Attend over history: for each query (bi, ti), keys are positions 0..hist_end[bi]
        hist_mask = (pos < hist_end) & (pos < lengths_t.unsqueeze(1))  # [B, L_max]
        keys_per = hist_keys[bi]                              # [N, L_max, H]
        masks_per = hist_mask[bi]                             # [N, L_max]
        scores = self._score(q.unsqueeze(1), keys_per).squeeze(1)   # [N, L_max]
        scores = scores.masked_fill(~masks_per, float('-inf'))
        any_hist = masks_per.any(dim=1)
        attn = torch.zeros_like(scores)
        if any_hist.any():
            attn[any_hist] = F.softmax(scores[any_hist], dim=1)
        context = torch.bmm(attn.unsqueeze(1), keys_per).squeeze(1)  # [N, H]

        uid_e = self.emb_uid(users)[bi]                       # [N, du]
        feat = torch.cat([q, context, uid_e], dim=-1)
        feat = self.dropout(feat)
        logits = self.fc_final(feat)                          # [N, loc_size]
        return logits
