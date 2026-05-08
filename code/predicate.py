from __future__ import annotations

import torch
from torch import Tensor


def cert(x: Tensor, L_cubic: Tensor) -> int:
    n_ctx = x.shape[0]
    q = int(x[-1].item())
    m = int(x.amax().item())
    pre = x[:-1]
    lt_m = pre < m
    c = int(lt_m.sum().item())
    if c == 0:
        return int(bool(L_cubic[q, m, m, 0].item() < 0))
    V_nq = set(int(v.item()) for v in pre[lt_m].unique())
    assert all(v < m for v in V_nq)
    for v in V_nq:
        Lv = L_cubic[q, m, v, c]
        assert not torch.isnan(Lv), (q, m, v, c)
        if not (Lv.item() < 0):
            return 0
    return 1


@torch.no_grad()
def cert_batch(x_batch: Tensor, L_cubic: Tensor) -> Tensor:
    """Vectorized predicate. Returns bool tensor of shape (B,)."""
    B, n_ctx = x_batch.shape
    q = x_batch[:, -1]
    pre = x_batch[:, :-1]
    m = x_batch.amax(dim=1)
    lt_m = pre < m.unsqueeze(1)
    c = lt_m.sum(dim=1)

    out = torch.empty(B, dtype=torch.bool, device=x_batch.device)

    mask0 = c == 0
    if mask0.any():
        idx0 = mask0.nonzero(as_tuple=True)[0]
        out[idx0] = L_cubic[q[idx0], m[idx0], m[idx0], 0] < 0

    mask_pos = ~mask0
    if mask_pos.any():
        idx = mask_pos.nonzero(as_tuple=True)[0]
        q_ = q[idx]
        m_ = m[idx]
        c_ = c[idx]
        pre_ = pre[idx]
        lt_m_ = lt_m[idx]
        v = torch.where(lt_m_, pre_, torch.zeros_like(pre_))
        q_b = q_.unsqueeze(1).expand_as(v)
        m_b = m_.unsqueeze(1).expand_as(v)
        c_b = c_.unsqueeze(1).expand_as(v)
        L_vals = L_cubic[q_b, m_b, v, c_b]
        if torch.isnan(L_vals).logical_and(lt_m_).any():
            raise AssertionError("predicate hit a NaN cell at v<m — invariant violated")
        L_vals = torch.where(lt_m_, L_vals, torch.full_like(L_vals, -1.0))
        out[idx] = (L_vals < 0).all(dim=1)

    return out
