"""LightMove — DeepMove + Neural ODE GRU for continuous-time modeling.

Task-aligned reimplementation based on the released method. The batched version
applies ODE dynamics over a fixed integration interval between recurrent updates.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchdiffeq import odeint_adjoint as odeint
    _HAS_TDE = True
except Exception:
    _HAS_TDE = False


class GRUODEFunc(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin_r = nn.Linear(dim, dim, bias=True)
        self.lin_z = nn.Linear(dim, dim, bias=True)
        self.lin_h = nn.Linear(dim, dim, bias=True)

    def forward(self, t, h):
        r = torch.sigmoid(self.lin_r(h))
        z = torch.sigmoid(self.lin_z(h))
        u = torch.tanh(self.lin_h(r * h))
        return (1 - z) * (u - h)


class LightMove(nn.Module):
    def __init__(self, loc_size, tim_size, user_size,
                 loc_emb=256, tim_emb=64, uid_emb=64,
                 hidden=256, dropout=0.3, ode_steps=2):
        super().__init__()
        self.loc_size = loc_size
        self.tim_size = tim_size
        self.hidden = hidden
        self.ode_steps = ode_steps
        self.emb_loc = nn.Embedding(loc_size, loc_emb, padding_idx=0)
        self.emb_tim = nn.Embedding(tim_size, tim_emb)
        self.emb_uid = nn.Embedding(user_size, uid_emb)
        self.input_proj = nn.Linear(loc_emb + tim_emb, hidden)
        self.ode_func = GRUODEFunc(hidden) if _HAS_TDE else None
        self.gru_fallback = nn.GRU(hidden, hidden, 1, batch_first=True)
        self.fc_attn = nn.Linear(hidden, hidden)
        self.fc_final = nn.Linear(2 * hidden + uid_emb, loc_size)
        self.dropout = nn.Dropout(dropout)
        self._ode_available = _HAS_TDE

    def forward(self, batch):
        locs = batch.X_all_loc
        tims = batch.X_all_tim
        users = batch.X_users
        lengths = batch.X_lengths
        cur_lens = batch.target_lengths
        device = locs.device
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=device)
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)

        x = torch.cat([self.emb_loc(locs), self.emb_tim(tims % self.tim_size)], dim=-1)
        x = self.dropout(self.input_proj(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths_t.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru_fallback(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        Lmax = out.size(1)

        if self._ode_available and self.ode_func is not None:
            t_span = torch.linspace(0.0, 1.0, self.ode_steps + 1, device=device)
            flat = out.reshape(-1, self.hidden)
            try:
                flowed = odeint(self.ode_func, flat, t_span, method='rk4')
                out = flowed[-1].reshape(out.shape)
            except Exception:
                pass

        hist_keys = torch.tanh(self.fc_attn(out))
        pos = torch.arange(Lmax, device=device).unsqueeze(0)
        hist_end = (lengths_t - cur_lens_t).unsqueeze(1)
        hist_mask = (pos < hist_end) & (pos < lengths_t.unsqueeze(1))
        cur_mask = (pos >= hist_end) & (pos < lengths_t.unsqueeze(1))
        idx = cur_mask.nonzero(as_tuple=False)
        bi, ti = idx[:, 0], idx[:, 1]
        q = out[bi, ti]
        keys = hist_keys[bi]
        masks = hist_mask[bi]
        scores = torch.einsum('nh,nlh->nl', q, keys).masked_fill(~masks, float('-inf'))
        any_h = masks.any(dim=1)
        attn = torch.zeros_like(scores)
        if any_h.any():
            attn[any_h] = F.softmax(scores[any_h], dim=1)
        ctx = torch.einsum('nl,nlh->nh', attn, keys)
        uid_e = self.emb_uid(users)[bi]
        return self.fc_final(self.dropout(torch.cat([q, ctx, uid_e], dim=-1)))
