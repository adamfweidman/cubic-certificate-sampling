from __future__ import annotations

import torch
from torch import Tensor

from bounds import hoeffding_lcb, hoeffding_ucb
from predicate import cert_batch  # noqa: F401  (used downstream)


@torch.no_grad()
def margin_value(x_batch: Tensor, L_cubic: Tensor) -> Tensor:
    """M(x). Sign flipped so M > 0 iff Cert(x) = 1.

    M(x) = -L_cubic[q, m, m, 0]                         if c == 0
         = -max_{v in V_nq(x)} L_cubic[q, m, v, c]      if c > 0
    """
    B, n_ctx = x_batch.shape
    q = x_batch[:, -1]
    pre = x_batch[:, :-1]
    m = x_batch.amax(dim=1)
    lt_m = pre < m.unsqueeze(1)
    c = lt_m.sum(dim=1)
    out = torch.empty(B, dtype=L_cubic.dtype)
    mask0 = c == 0
    if mask0.any():
        idx0 = mask0.nonzero(as_tuple=True)[0]
        out[idx0] = -L_cubic[q[idx0], m[idx0], m[idx0], 0]
    mask_pos = ~mask0
    if mask_pos.any():
        idx = mask_pos.nonzero(as_tuple=True)[0]
        q_, m_, c_ = q[idx], m[idx], c[idx]
        pre_ = pre[idx]
        lt_m_ = lt_m[idx]
        v = torch.where(lt_m_, pre_, torch.zeros_like(pre_))
        q_b = q_.unsqueeze(1).expand_as(v)
        m_b = m_.unsqueeze(1).expand_as(v)
        c_b = c_.unsqueeze(1).expand_as(v)
        L_vals = L_cubic[q_b, m_b, v, c_b]
        if torch.isnan(L_vals).logical_and(lt_m_).any():
            raise AssertionError("margin_value hit a NaN cell at v<m — invariant violated")
        very_neg = torch.full_like(L_vals, -float("inf"))
        L_vals = torch.where(lt_m_, L_vals, very_neg)
        worst = L_vals.amax(dim=1)
        out[idx] = -worst
    return out


def compute_B(L_cubic: Tensor) -> float:
    """|M(x)| <= max over reachable (q, m, v, c) of |L[q, m, v, c]|.

    Reachable cells per cubic.py contract:
      c == 0: q <= m, v == m         -> L[q, m, m, 0]
      c >= 1: q <= m, v < m, m >= 1  -> L[q, m, v, c]
      and additionally q != m implies c <= n_ctx - 2.
    Out-of-support cells are NaN; iterating only over reachable cells gives
    a tighter (and still valid) B than tensor-wide |L|.max().
    """
    V, _, _, n_ctx = L_cubic.shape
    L = L_cubic
    best = 0.0
    for m in range(V):
        for q in range(m + 1):
            v = L[q, m, m, 0]
            if not torch.isnan(v):
                best = max(best, float(v.abs().item()))
    for c in range(1, n_ctx):
        for m in range(1, V):
            for q in range(m + 1):
                if q != m and c > n_ctx - 2:
                    continue
                for v in range(m):
                    cell = L[q, m, v, c]
                    if not torch.isnan(cell):
                        best = max(best, float(cell.abs().item()))
    return float(best)


def cantelli_lcb(samples: Tensor, B: float, delta: float) -> float:
    """LCB on acc_cubic = Pr[M > 0] via Cantelli, M ∈ [-B, B]."""
    n = int(samples.numel())
    if n < 2:
        return float("nan")
    s = samples.double()
    mu_hat = float(s.mean().item())
    e2_hat = float((s * s).mean().item())
    mu_lo = hoeffding_lcb(mu_hat, n, delta / 2, lo=-B, hi=B)
    e2_hi = hoeffding_ucb(e2_hat, n, delta / 2, lo=0.0, hi=B * B)
    if mu_lo <= 0:
        return 0.0
    sigma2_hi = max(0.0, e2_hi - mu_lo * mu_lo)
    return float(mu_lo * mu_lo / (sigma2_hi + mu_lo * mu_lo))
