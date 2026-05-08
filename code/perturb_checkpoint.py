from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gbmi.exp_max_of_n.train import MAX_OF_4_CONFIG, train_or_load_model
from gbmi.exp_max_of_n.verification.cubic import verify_proof

from acc_brute import brute_accuracy


@torch.no_grad()
def perturb_inplace(model, sigma_rel: float, rng: torch.Generator) -> None:
    for p in model.parameters():
        scale = float(p.detach().abs().mean().item()) * sigma_rel
        if scale <= 0:
            continue
        noise = torch.randn(p.shape, generator=rng, dtype=p.dtype) * scale
        p.add_(noise)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--rng_seed", type=int, default=7)
    ap.add_argument("--target_lo", type=float, default=0.5)
    ap.add_argument("--target_hi", type=float, default=0.7)
    ap.add_argument("--sigma0", type=float, default=0.01)
    ap.add_argument("--sigma_max", type=float, default=4.0)
    ap.add_argument("--seed_known_lo_sigma", type=float, default=None, help="known sigma where acc>target_hi, seeds bisection")
    ap.add_argument("--seed_known_hi_sigma", type=float, default=None, help="known sigma where acc<target_lo, seeds bisection")
    ap.add_argument("--max_evals", type=int, default=20)
    ap.add_argument("--min_bracket_width", type=float, default=1e-3)
    ap.add_argument("--out_l", type=Path, default=Path("../data/L_cubic/max_of_4_perturbed.pt"))
    ap.add_argument("--out_truth", type=Path, default=Path("../data/results/acc_cubic_perturbed.json"))
    args = ap.parse_args()

    history = []
    lo_known = (args.seed_known_lo_sigma, None) if args.seed_known_lo_sigma is not None else None
    hi_known = (args.seed_known_hi_sigma, None) if args.seed_known_hi_sigma is not None else None
    if lo_known is not None and hi_known is not None:
        sigma = 0.5 * (lo_known[0] + hi_known[0])
    else:
        sigma = args.sigma0
    n_evals = 0
    while sigma <= args.sigma_max:
        n_evals += 1
        if n_evals > args.max_evals:
            raise RuntimeError(f"max_evals={args.max_evals} exceeded; history={history}")
        cfg = MAX_OF_4_CONFIG(args.seed)
        _, model = train_or_load_model(cfg, force="load", accelerator="cpu")
        model.cpu()
        rng = torch.Generator()
        rng.manual_seed(args.rng_seed)
        perturb_inplace(model, sigma_rel=sigma, rng=rng)
        out = verify_proof(model, proof_args={}, sanity_check=True, print_complexity=False, print_results=False)
        acc = float(out["accuracy_lower_bound"])
        history.append({"sigma": sigma, "acc_cubic": acc})
        print(f"sigma_rel={sigma:.4f} -> acc_cubic={acc:.4f}")
        if args.target_lo <= acc <= args.target_hi:
            args.out_l.parent.mkdir(parents=True, exist_ok=True)
            args.out_truth.parent.mkdir(parents=True, exist_ok=True)
            torch.save(out["largest_wrong_logit"].cpu(), args.out_l)
            with args.out_truth.open("w") as f:
                json.dump(
                    {
                        "acc_cubic": acc,
                        "correct_count": int(out["correct_count_lower_bound"]),
                        "total_sequences": int(out["total_sequences"]),
                        "sigma_rel": sigma,
                        "rng_seed": args.rng_seed,
                        "history": history,
                    },
                    f,
                    indent=2,
                )
            V = int(model.cfg.d_vocab)
            n_ctx = int(model.cfg.n_ctx)
            acc_brute = brute_accuracy(model, V, n_ctx)
            out_brute = Path("../data/results/acc_brute_perturbed.json")
            out_brute.parent.mkdir(parents=True, exist_ok=True)
            with out_brute.open("w") as f:
                json.dump({"acc_brute": acc_brute, "sigma_rel": sigma, "rng_seed": args.rng_seed}, f, indent=2)
            print(f"acc_brute_perturbed = {acc_brute}")
            print(f"Saved perturbed L_cubic to {args.out_l}")
            return
        if acc > args.target_hi:
            lo_known = (sigma, acc)
        elif acc < args.target_lo:
            hi_known = (sigma, acc)
        if lo_known is not None and hi_known is not None:
            if hi_known[0] - lo_known[0] < args.min_bracket_width:
                raise RuntimeError(
                    f"bracket too narrow without hitting target: lo={lo_known}, hi={hi_known}; history={history}"
                )
            sigma = 0.5 * (lo_known[0] + hi_known[0])
        else:
            sigma *= 1.5
    raise RuntimeError(f"Could not land acc_cubic in [{args.target_lo}, {args.target_hi}]; history={history}")


if __name__ == "__main__":
    main()
