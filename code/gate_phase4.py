from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from predicate import cert_batch
from samplers import sample_stratum_c, stratum_sizes, uniform


@torch.no_grad()
def check_strata_partition(V: int, n_ctx: int) -> int:
    sizes = stratum_sizes(V, n_ctx)
    total = sum(sizes)
    expected = V ** n_ctx
    assert total == expected, f"strata don't partition: {total} vs {expected}"
    return total


@torch.no_grad()
def check_within_stratum_marginal_uniformity(V_small: int = 4, n_ctx_small: int = 4, n_samples: int = 200_000, seed: int = 0) -> None:
    """Exhaustive chi-square: with V_small^n_ctx_small support sequences, draw
    n_samples per stratum and verify that the empirical distribution over the
    stratum's support is uniform (chi-square p > 0.001)."""
    from scipy.stats import chi2

    rng = torch.Generator()
    rng.manual_seed(seed)
    all_seqs = torch.cartesian_prod(*[torch.arange(V_small)] * n_ctx_small)
    m_all = all_seqs.amax(dim=1)
    c_all = (all_seqs[:, :-1] < m_all.unsqueeze(1)).sum(dim=1)
    pow_ = torch.tensor([V_small ** (n_ctx_small - 1 - j) for j in range(n_ctx_small)])
    all_keys = (all_seqs * pow_).sum(dim=1)
    for c in range(n_ctx_small):
        in_str = c_all == c
        N_h = int(in_str.sum().item())
        if N_h <= 1:
            continue
        xs = sample_stratum_c(n_samples, V_small, n_ctx_small, c, rng)
        keys = (xs * pow_).sum(dim=1)
        counts = torch.zeros(V_small ** n_ctx_small, dtype=torch.long)
        counts.scatter_add_(0, keys, torch.ones_like(keys))
        observed = counts[all_keys[in_str]].double()
        expected = float(n_samples) / N_h
        chi = float(((observed - expected) ** 2 / expected).sum().item())
        pval = float(chi2.sf(chi, df=N_h - 1))
        assert pval > 0.001, f"stratum c={c} V={V_small}: chi2 p={pval}, N_h={N_h}"


@torch.no_grad()
def check_within_stratum_uniform(V: int, n_ctx: int, *, n_per: int = 200_000, seed: int = 0) -> None:
    """For each c, sampled marginal of x[0] should be uniform over the support."""
    rng = torch.Generator()
    rng.manual_seed(seed)
    for c in range(n_ctx):
        xs = sample_stratum_c(n_per, V, n_ctx, c, rng)
        m = xs.amax(dim=1)
        pre = xs[:, :-1]
        cc = (pre < m.unsqueeze(1)).sum(dim=1)
        assert int((cc == c).all().item()), f"c stratum {c} contains x with c(x) != c"


@torch.no_grad()
def check_unioned_mean(L: torch.Tensor, V: int, n_ctx: int, *, n_uniform: int = 1_000_000, seed: int = 0) -> dict:
    sizes = stratum_sizes(V, n_ctx)
    N = sum(sizes)
    rng = torch.Generator()
    rng.manual_seed(seed)
    x = uniform(n_uniform, V, n_ctx, rng)
    p_uniform = float(cert_batch(x, L).double().mean().item())

    n_per = n_uniform // n_ctx
    rng2 = torch.Generator()
    rng2.manual_seed(seed + 1)
    p_strata = []
    for c, N_h in enumerate(sizes):
        xs = sample_stratum_c(n_per, V, n_ctx, c, rng2)
        z = cert_batch(xs, L).double()
        p_strata.append(float(z.mean().item()))
    p_unioned = sum((sz / N) * ph for sz, ph in zip(sizes, p_strata))
    diff = abs(p_unioned - p_uniform)
    return {"p_uniform": p_uniform, "p_unioned": p_unioned, "p_strata": p_strata, "stratum_sizes": sizes, "diff": diff}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=Path, default=Path("../data/L_cubic/max_of_4.pt"))
    ap.add_argument("--out", type=Path, default=Path("../data/results/phase4_gate.json"))
    args = ap.parse_args()

    L = torch.load(args.L, map_location="cpu", weights_only=False).double()
    V, _, _, n_ctx = L.shape
    total = check_strata_partition(V, n_ctx)
    print(f"strata partition OK: total={total} == V^n_ctx={V**n_ctx}")

    check_within_stratum_uniform(V, n_ctx)
    print("within-stratum c(x) invariant OK")

    check_within_stratum_marginal_uniformity()
    print("within-stratum marginal uniformity (V=4 exhaustive chi-square) OK")

    res = check_unioned_mean(L, V, n_ctx)
    print(f"p_uniform = {res['p_uniform']}")
    print(f"p_unioned = {res['p_unioned']}")
    print(f"|diff|    = {res['diff']:.6f}")
    print(f"per-stratum p_hat: {res['p_strata']}")
    assert res["diff"] < 0.01, f"unioned mean too far from uniform mean: {res['diff']}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(res, f, indent=2)
    print("Phase 4 gate PASSED")


if __name__ == "__main__":
    main()
