from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from bounds import (
    StratumStat,
    empirical_bernstein_lcb,
    hoeffding_lcb,
    stratified_lcb,
)
from cantelli import cantelli_lcb, compute_B, margin_value
from predicate import cert_batch
from samplers import sample_stratum_c, stratum_sizes, uniform


N_GRID = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
DEFAULT_R = 20
DEFAULT_DELTA = 0.01
N_GRID_COVERAGE = [100, 1_000, 10_000]
DEFAULT_R_COVERAGE = 200


@torch.no_grad()
def _eval_uniform(L: torch.Tensor, n: int, V: int, n_ctx: int, rng: torch.Generator) -> tuple[float, torch.Tensor]:
    x = uniform(n, V, n_ctx, rng)
    z = cert_batch(x, L).double()
    return float(z.mean().item()), z


@torch.no_grad()
def run_uniform_methods(L: torch.Tensor, n: int, V: int, n_ctx: int, seed: int, delta: float, *, B: float | None = None) -> dict:
    rng = torch.Generator()
    rng.manual_seed(seed)
    p_hat, z = _eval_uniform(L, n, V, n_ctx, rng)
    h_lcb = hoeffding_lcb(p_hat, n, delta)
    eb_lcb = empirical_bernstein_lcb(z, delta)
    out = {"n": n, "seed": seed, "delta": delta, "p_hat": p_hat, "hoeffding": h_lcb, "eb": eb_lcb}
    if B is not None:
        rng2 = torch.Generator()
        rng2.manual_seed(seed)
        x = uniform(n, V, n_ctx, rng2)
        m = margin_value(x, L).double()
        out["cantelli"] = cantelli_lcb(m, B, delta)
    return out


@torch.no_grad()
def run_stratified(L: torch.Tensor, n: int, V: int, n_ctx: int, seed: int, delta: float, *, method: str = "eb") -> dict:
    rng = torch.Generator()
    rng.manual_seed(seed)
    sizes = stratum_sizes(V, n_ctx)
    H = len(sizes)
    n_per = max(2, n // H)
    strata: list[StratumStat] = []
    for c, N_h in enumerate(sizes):
        x_h = sample_stratum_c(n_per, V, n_ctx, c, rng)
        z_h = cert_batch(x_h, L).double()
        strata.append(StratumStat(samples=z_h, N_h=N_h))
    lcb = stratified_lcb(strata, delta, method=method)
    return {
        "n": n_per * H,
        "seed": seed,
        "delta": delta,
        "method": f"strat_equal_{method}",
        "lcb": lcb,
        "p_hats": [float(s.samples.mean().item()) for s in strata],
        "n_h": [int(s.samples.numel()) for s in strata],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=Path, default=Path("../data/L_cubic/max_of_4.pt"))
    ap.add_argument("--truth", type=Path, default=Path("../data/results/acc_cubic_truth.json"))
    ap.add_argument("--out", type=Path, default=Path("../data/results/main.json"))
    ap.add_argument("--label", type=str, default="well_trained")
    ap.add_argument("--R", type=int, default=DEFAULT_R)
    ap.add_argument("--delta", type=float, default=DEFAULT_DELTA)
    ap.add_argument("--include_cantelli", action="store_true")
    args = ap.parse_args()

    L = torch.load(args.L, map_location="cpu", weights_only=False).double()
    V, _, _, n_ctx = L.shape
    with args.truth.open() as f:
        truth = json.load(f)
    acc_cubic = float(truth["acc_cubic"])

    B = compute_B(L) if args.include_cantelli else None

    runs = {
        "label": args.label,
        "acc_cubic": acc_cubic,
        "delta": args.delta,
        "n_grid": N_GRID,
        "R": args.R,
        "V": int(V),
        "n_ctx": int(n_ctx),
        "stratum_sizes": stratum_sizes(int(V), int(n_ctx)),
        "uniform": [],
        "stratified": [],
    }
    for n in N_GRID:
        for r in range(args.R):
            uni = run_uniform_methods(L, n, V, n_ctx, seed=r, delta=args.delta, B=B)
            runs["uniform"].append(uni)
            strat = run_stratified(L, n, V, n_ctx, seed=r + 10_000, delta=args.delta, method="eb")
            runs["stratified"].append(strat)
        print(f"n={n} done")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(runs, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
