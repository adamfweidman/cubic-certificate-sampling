from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from scipy.stats import binom, chi2

from bounds import empirical_bernstein_lcb, hoeffding_lcb
from predicate import cert_batch
from samplers import uniform


@torch.no_grad()
def chi2_per_position(n: int, V: int, n_ctx: int, seed: int = 0) -> list[float]:
    rng = torch.Generator()
    rng.manual_seed(seed)
    x = uniform(n, V, n_ctx, rng)
    pvals = []
    for j in range(n_ctx):
        counts = torch.bincount(x[:, j], minlength=V).double()
        expected = n / V
        chi = float(((counts - expected) ** 2 / expected).sum().item())
        pval = float(chi2.sf(chi, df=V - 1))
        pvals.append(pval)
    return pvals


@torch.no_grad()
def coverage_gate(L: torch.Tensor, V: int, n_ctx: int, acc_cubic: float, *, n_grid=(100, 1000, 10000), R: int = 200, delta: float = 0.01) -> dict:
    fails_h = []
    fails_eb = []
    p_hat_means = []
    for n in n_grid:
        fh = 0
        fe = 0
        means = []
        for r in range(R):
            rng = torch.Generator()
            rng.manual_seed(r)
            x = uniform(n, V, n_ctx, rng)
            z = cert_batch(x, L).double()
            p_hat = float(z.mean().item())
            means.append(p_hat)
            h = hoeffding_lcb(p_hat, n, delta)
            eb = empirical_bernstein_lcb(z, delta)
            if h > acc_cubic:
                fh += 1
            if eb > acc_cubic:
                fe += 1
        fails_h.append(fh)
        fails_eb.append(fe)
        p_hat_means.append(sum(means) / len(means))
    pvals_h = [float(binom.sf(F - 1, R, delta)) if F > 0 else 1.0 for F in fails_h]
    pvals_eb = [float(binom.sf(F - 1, R, delta)) if F > 0 else 1.0 for F in fails_eb]
    return {
        "n_grid": list(n_grid),
        "R": R,
        "delta": delta,
        "fails_hoeffding": fails_h,
        "fails_eb": fails_eb,
        "binom_pvals_hoeffding": pvals_h,
        "binom_pvals_eb": pvals_eb,
        "p_hat_means": p_hat_means,
        "acc_cubic": acc_cubic,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=Path, default=Path("../data/L_cubic/max_of_4.pt"))
    ap.add_argument("--truth", type=Path, default=Path("../data/results/acc_cubic_truth.json"))
    ap.add_argument("--out", type=Path, default=Path("../data/results/phase3_gate.json"))
    ap.add_argument("--R", type=int, default=200)
    args = ap.parse_args()

    L = torch.load(args.L, map_location="cpu", weights_only=False).double()
    V, _, _, n_ctx = L.shape
    with args.truth.open() as f:
        acc = float(json.load(f)["acc_cubic"])

    pvals = chi2_per_position(n=1_000_000, V=V, n_ctx=n_ctx, seed=0)
    print(f"chi2 per-position p-values (n=1e6): {pvals}")
    assert all(p > 0.001 for p in pvals), f"Phase 3 sampler gate FAIL: {pvals}"

    cov = coverage_gate(L, V, n_ctx, acc, R=args.R)
    print(json.dumps(cov, indent=2))
    for tag, fails, pv in (("Hoeffding", cov["fails_hoeffding"], cov["binom_pvals_hoeffding"]), ("EB", cov["fails_eb"], cov["binom_pvals_eb"])):
        for n, F, p in zip(cov["n_grid"], fails, pv):
            assert p > 0.001, f"Phase 3 coverage gate FAIL: {tag} at n={n}: {F}/{cov['R']} failures, binom p={p}"
    p_hat_means = cov["p_hat_means"]
    assert abs(p_hat_means[-1] - acc) < 0.05, f"p_hat at largest n={cov['n_grid'][-1]} = {p_hat_means[-1]}, far from acc_cubic={acc}"
    print("Phase 3 gates PASSED")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cov["chi2_pvals"] = pvals
    with args.out.open("w") as f:
        json.dump(cov, f, indent=2)


if __name__ == "__main__":
    main()
