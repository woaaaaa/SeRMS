"""DSTPP adaptation for discrete complete-catalog next-POI ranking.

A denoising auxiliary task masks historical POIs and reconstructs them while
the shared sequence representation is trained for next-POI prediction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSTPP(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3,
                 mask_prob=0.15, denoise_weight=0.1):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.mask_prob = mask_prob
        self.denoise_weight = denoise_weight
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.encoder = nn.LSTM(loc_emb + tim_emb, hidden, 2, batch_first=True, dropout=dropout)
        self.denoiser_head = nn.Linear(hidden, loc_size)
        self.poi_head = nn.Linear(hidden + uid_emb, loc_size)
        self.dropout = nn.Dropout(dropout)
        self._last_aux_loss = torch.tensor(0.0)

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths = batch.X_lengths
        cur_lens = batch.target_lengths
        device = locs.device
        _, L = locs.shape
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)
        tims_m = tims % self.tim_size
        pos = torch.arange(L, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        valid_mask = pos < lengths_t.unsqueeze(1)

        if self.training and self.denoise_weight > 0:
            hist_mask = (pos < hist_end) & valid_mask
            mask_candidates = torch.bernoulli(
                torch.full_like(locs.float(), self.mask_prob)
            ).bool() & hist_mask
            corrupted_locs = torch.where(mask_candidates, torch.zeros_like(locs), locs)
        else:
            corrupted_locs = locs
            mask_candidates = None

        loc_e = self.emb_loc(corrupted_locs)
        tim_e = self.emb_tim(tims_m)
        x = self.dropout(torch.cat([loc_e, tim_e], dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.encoder(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        Lmax = out.size(1)

        if self.training and mask_candidates is not None:
            mask_at_lmax = mask_candidates[:, :Lmax]
            if mask_at_lmax.any():
                mb, mt = mask_at_lmax.nonzero(as_tuple=False).unbind(-1)
                denoise_logits = self.denoiser_head(out[mb, mt])
                denoise_targets = locs[mb, mt]
                self._last_aux_loss = (
                    F.cross_entropy(denoise_logits, denoise_targets) * self.denoise_weight
                )
            else:
                self._last_aux_loss = torch.tensor(0.0, device=device)
        else:
            self._last_aux_loss = torch.tensor(0.0, device=device)

        cur_at_lmax = cur_mask[:, :Lmax]
        idx = cur_at_lmax.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        h = out[bi, ti]
        uid_e = self.emb_uid(users)[bi]
        return self.poi_head(self.dropout(torch.cat([h, uid_e], dim=-1)))

    @property
    def contrastive_loss(self):
        return self._last_aux_loss
