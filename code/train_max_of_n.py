from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gbmi.exp_max_of_n.train import MAX_OF_4_CONFIG, train_or_load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=Path, default=Path("../data/checkpoints/max_of_4.pt"))
    ap.add_argument("--force", choices=["train", "load", "none"], default="train")
    args = ap.parse_args()

    force = None if args.force == "none" else args.force
    cfg = MAX_OF_4_CONFIG(args.seed)
    runtime, model = train_or_load_model(cfg, force=force)
    model.cpu()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "state_dict": model.state_dict(),
        "cfg": {
            "d_vocab": int(model.cfg.d_vocab),
            "d_model": int(model.cfg.d_model),
            "n_heads": int(model.cfg.n_heads),
            "n_layers": int(model.cfg.n_layers),
            "n_ctx": int(model.cfg.n_ctx),
            "attn_only": True,
            "use_log1p": True,
            "use_end_of_sequence": False,
            "normalization_type": None,
            "zero_biases": True,
        },
        "seed": args.seed,
    }
    torch.save(state, args.out)
    print(f"Saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
