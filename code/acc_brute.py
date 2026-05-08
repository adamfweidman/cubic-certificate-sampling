from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gbmi.exp_max_of_n.train import MAX_OF_4_CONFIG, train_or_load_model


@torch.no_grad()
def brute_accuracy(model, V: int, n_ctx: int, batch_size: int = 65536) -> float:
    total = V ** n_ctx
    correct = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        idx = torch.arange(start, end, dtype=torch.long)
        x = torch.empty(end - start, n_ctx, dtype=torch.long)
        for j in range(n_ctx):
            x[:, n_ctx - 1 - j] = idx % V
            idx = idx // V
        logits = model(x)[:, -1, :]
        labels = x.amax(dim=1)
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
    return correct / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=Path, default=Path("../data/results/acc_brute.json"))
    args = ap.parse_args()
    cfg = MAX_OF_4_CONFIG(args.seed)
    _, model = train_or_load_model(cfg, force="load", accelerator="cpu")
    model.cpu().eval()
    V = int(model.cfg.d_vocab)
    n_ctx = int(model.cfg.n_ctx)
    acc = brute_accuracy(model, V, n_ctx)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump({"acc_brute": acc, "seed": args.seed}, f, indent=2)
    print(f"acc_brute = {acc}")


if __name__ == "__main__":
    main()
