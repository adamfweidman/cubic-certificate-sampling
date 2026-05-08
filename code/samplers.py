from __future__ import annotations

import math

import torch
from torch import Tensor


def uniform(n: int, V: int, n_ctx: int, rng: torch.Generator) -> Tensor:
    return torch.randint(0, V, (n, n_ctx), generator=rng, dtype=torch.long)


def stratum_sizes(V: int, n_ctx: int) -> list[int]:
    """N_h for h = c stratification. sum_h N_h == V**n_ctx."""
    L = n_ctx - 1
    sizes: list[int] = []
    for c in range(n_ctx):
        N = 0
        for m in range(V):
            if c == 0:
                N += (m + 1)
            else:
                if m == 0 or c > L:
                    continue
                base = math.comb(L, c) * (m ** c)
                mult = (m + 1) if c < L else 1
                N += base * mult
        sizes.append(N)
    return sizes


def _stratum_m_weights(V: int, n_ctx: int, c: int) -> Tensor:
    L = n_ctx - 1
    w = torch.zeros(V, dtype=torch.double)
    for m in range(V):
        if c == 0:
            w[m] = m + 1
        else:
            if m == 0 or c > L:
                continue
            base = math.comb(L, c) * (m ** c)
            mult = (m + 1) if c < L else 1
            w[m] = base * mult
    return w


@torch.no_grad()
def sample_stratum_c(n: int, V: int, n_ctx: int, c: int, rng: torch.Generator) -> Tensor:
    """Vectorized uniform sampler over {x ∈ V^n_ctx : c(x) == c}."""
    if n == 0:
        return torch.empty(0, n_ctx, dtype=torch.long)
    L = n_ctx - 1
    w = _stratum_m_weights(V, n_ctx, c)
    if w.sum().item() == 0:
        raise ValueError(f"empty stratum c={c} in V={V}, n_ctx={n_ctx}")
    probs = w / w.sum()
    m = torch.multinomial(probs, n, replacement=True, generator=rng)

    if c == 0:
        u = torch.rand((n,), generator=rng, dtype=torch.double)
        q = (u * (m + 1).double()).long().clamp_max_(V - 1)
        nonquery = m.unsqueeze(1).expand(n, L).contiguous()
        out = torch.cat([nonquery, q.unsqueeze(1)], dim=1)
        return out

    # c >= 1
    m_safe = m.clamp_min(1)
    if c < L:
        u_qm = torch.rand((n,), generator=rng, dtype=torch.double)
        thresh = 1.0 / (m_safe + 1).double()
        q_eq_m = u_qm < thresh
    else:
        q_eq_m = torch.ones(n, dtype=torch.bool)
    u_q = torch.rand((n,), generator=rng, dtype=torch.double)
    q_lt = (u_q * m_safe.double()).long().clamp_max_(V - 1)
    q = torch.where(q_eq_m, m, q_lt)

    u_small = torch.rand((n, c), generator=rng, dtype=torch.double)
    small = (u_small * m_safe.unsqueeze(1).double()).long()
    rest = m.unsqueeze(1).expand(n, L - c)
    nonquery = torch.cat([small, rest], dim=1)
    perm = torch.argsort(torch.rand((n, L), generator=rng), dim=1)
    nonquery = torch.gather(nonquery, 1, perm)
    out = torch.cat([nonquery, q.unsqueeze(1)], dim=1)
    return out


@torch.no_grad()
def stratified_c(n_h_per_stratum: list[int], V: int, n_ctx: int, rng: torch.Generator) -> list[Tensor]:
    if len(n_h_per_stratum) != n_ctx:
        raise ValueError(f"need n_ctx={n_ctx} stratum sizes, got {len(n_h_per_stratum)}")
    return [sample_stratum_c(n_h, V, n_ctx, c, rng) for c, n_h in enumerate(n_h_per_stratum)]
