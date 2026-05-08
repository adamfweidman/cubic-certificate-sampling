from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gbmi.exp_max_of_n.train import MAX_OF_4_CONFIG, train_or_load_model
from gbmi.exp_max_of_n.verification.cubic import verify_proof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out_l", type=Path, default=Path("../data/L_cubic/max_of_4.pt"))
    ap.add_argument("--out_truth", type=Path, default=Path("../data/results/acc_cubic_truth.json"))
    args = ap.parse_args()

    cfg = MAX_OF_4_CONFIG(args.seed)
    runtime, model = train_or_load_model(cfg, force="load", accelerator="cpu")
    model.cpu()
    out = verify_proof(model, proof_args={}, sanity_check=True, print_complexity=False, print_results=True)
    L = out["largest_wrong_logit"]
    acc = float(out["accuracy_lower_bound"])
    correct = int(out["correct_count_lower_bound"])
    total = int(out["total_sequences"])

    args.out_l.parent.mkdir(parents=True, exist_ok=True)
    args.out_truth.parent.mkdir(parents=True, exist_ok=True)
    torch.save(L.cpu(), args.out_l)
    with args.out_truth.open("w") as f:
        json.dump({"acc_cubic": acc, "correct_count": correct, "total_sequences": total, "seed": args.seed, "wandb_artifact": getattr(runtime, "wandb_id", None)}, f, indent=2)
    print(f"acc_cubic = {acc}; saved L_cubic to {args.out_l}")


if __name__ == "__main__":
    main()
