from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    data = json.load(args.results.open())
    acc = float(data["acc_cubic"])
    delta = float(data["delta"])
    rows = data["uniform"]
    by_n: dict[int, list] = {}
    for r in rows:
        by_n.setdefault(r["n"], []).append(r)

    print(f"Ext 2 sanity on {args.results.name} (acc_cubic={acc:.4f}, delta={delta}):")
    for n in sorted(by_n):
        rs = by_n[n]
        cs = [r["cantelli"] for r in rs]
        hs = [r["hoeffding"] for r in rs]
        cant_le_hoef = sum(1 for c, h in zip(cs, hs) if c <= h + 1e-9)
        print(f"  n={n:>7}  Cantelli ≤ Hoef in {cant_le_hoef}/{len(cs)} reps (informational)")
        fails = sum(1 for c in cs if c > acc + 1e-9)
        pval = float(binom.sf(fails - 1, len(cs), delta)) if fails > 0 else 1.0
        if not (pval > 0.001):
            raise AssertionError(
                f"Cantelli coverage gate FAIL at n={n}: {fails}/{len(cs)} > acc_cubic, "
                f"binom one-sided p={pval} ≤ 0.001"
            )
        med_c = float(np.median(cs))
        med_h = float(np.median(hs))
        med_eb = float(np.median([r["eb"] for r in rs]))
        print(f"           Hoef={med_h:.4f}  EB={med_eb:.4f}  Cantelli={med_c:.4f}  fails(>acc)={fails}/{len(cs)}  binom_p={pval:.3g}")
    print("Ext 2 coverage: Cantelli LCB > acc_cubic at rate consistent with delta.")


if __name__ == "__main__":
    main()
