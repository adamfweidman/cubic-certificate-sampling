from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from predicate import cert_batch


@torch.no_grad()
def enumerate_all(L_cubic: torch.Tensor, n_ctx: int, V: int, batch_size: int = 1_048_576) -> int:
    total = V ** n_ctx
    correct = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        idx = torch.arange(start, end, dtype=torch.long)
        x = torch.empty(end - start, n_ctx, dtype=torch.long)
        for j in range(n_ctx):
            x[:, n_ctx - 1 - j] = idx % V
            idx = idx // V
        correct += int(cert_batch(x, L_cubic).sum().item())
    return correct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L_cubic", type=Path, default=Path("../data/L_cubic/max_of_4.pt"))
    ap.add_argument("--truth", type=Path, default=Path("../data/results/acc_cubic_truth.json"))
    ap.add_argument("--batch_size", type=int, default=1_048_576)
    ap.add_argument("--tol", type=float, default=1e-12)
    args = ap.parse_args()

    L_cubic = torch.load(args.L_cubic, map_location="cpu", weights_only=False).double()
    d_vocab_q, d_vocab_max, d_vocab_nonmax, n_ctx = L_cubic.shape
    assert d_vocab_q == d_vocab_max == d_vocab_nonmax, L_cubic.shape
    V = d_vocab_q

    correct = enumerate_all(L_cubic, n_ctx, V, args.batch_size)
    total = V ** n_ctx
    pred_acc = float(correct) / total

    with args.truth.open() as f:
        truth = json.load(f)
    truth_acc = float(truth["acc_cubic"])

    diff = abs(pred_acc - truth_acc)
    passed = diff < args.tol
    record = {
        "pred_acc": pred_acc,
        "truth_acc": truth_acc,
        "diff": diff,
        "tol": args.tol,
        "correct": correct,
        "total": total,
        "passed": passed,
        "L_cubic": str(args.L_cubic),
    }
    stem = args.L_cubic.stem
    out_json = Path(f"../data/results/phase2_gate__{stem}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as f:
        json.dump(record, f, indent=2)
    print(f"predicate acc = {pred_acc!r}")
    print(f"truth     acc = {truth_acc!r}")
    print(f"|diff|        = {diff!r}")
    assert passed, (
        f"Phase 2 GATE FAIL: |pred - truth| = {diff} > {args.tol}. "
        "Halt — debug predicate (do not relax tolerance)."
    )
    print(f"Phase 2 gate PASSED: diff < {args.tol}. Wrote {out_json}.")


if __name__ == "__main__":
    main()
