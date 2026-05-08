from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _agg(rows: list[dict], key: str, n_grid: list[int]) -> dict:
    return {n: np.array([r[key] for r in rows if r["n"] == n], dtype=float) for n in n_grid}


def _strat_at(results: dict) -> tuple[list[int], dict[int, np.ndarray]]:
    n_set = sorted({r["n"] for r in results["stratified"]}) if results["stratified"] else []
    agg = {n: np.array([r["lcb"] for r in results["stratified"] if r["n"] == n]) for n in n_set}
    return n_set, agg


def plot_budget_vs_bound(results: dict, out_path: Path, *, acc_brute: float | None = None) -> None:
    n_grid = results["n_grid"]
    acc = results["acc_cubic"]
    label = results["label"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    methods = [
        ("Hoeffding", "hoeffding", "o", "-"),
        ("Empirical-Bernstein", "eb", "s", "-"),
    ]
    method_meds: list[np.ndarray] = []
    for name, key, marker, ls in methods:
        agg = _agg(results["uniform"], key, n_grid)
        med = np.array([np.median(agg[n]) for n in n_grid])
        lo = np.array([np.quantile(agg[n], 0.25) for n in n_grid])
        hi = np.array([np.quantile(agg[n], 0.75) for n in n_grid])
        ax.plot(n_grid, med, label=name, marker=marker, linestyle=ls)
        ax.fill_between(n_grid, lo, hi, alpha=0.2)
        method_meds.append(med)
    n_set, sagg = _strat_at(results)
    if n_set:
        med = np.array([np.median(sagg[n]) for n in n_set])
        lo = np.array([np.quantile(sagg[n], 0.25) for n in n_set])
        hi = np.array([np.quantile(sagg[n], 0.75) for n in n_set])
        ax.plot(n_set, med, label="Stratified-EB (equal-alloc, by c)", marker="^", linestyle=":")
        ax.fill_between(n_set, lo, hi, alpha=0.15)
        method_meds.append(med)

    ax.axhline(acc, color="k", linestyle="--", linewidth=1.0, label=f"acc_cubic = {acc:.4f}")
    if acc_brute is not None and not math.isnan(acc_brute):
        ax.axhline(acc_brute, color="gray", linestyle=":", linewidth=1.0, label=f"acc_brute = {acc_brute:.4f}")
    ax.set_xscale("log")

    all_meds = np.concatenate([m for m in method_meds]) if method_meds else np.array([acc])
    y_min = float(min(all_meds.min(), acc) - 0.05)
    y_max = float(max(acc_brute if acc_brute is not None else acc, acc) + 0.02)
    ax.set_ylim(max(0.0, y_min), min(1.01, y_max))
    ax.set_xlabel("samples n (log scale)")
    ax.set_ylabel(f"certified LCB (δ={results['delta']})")
    ax.set_title(f"Budget vs certified LCB — {label}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_stratum(results: dict, out_path: Path, *, stratum_sizes: list[int] | None = None) -> None:
    n_strat = results["stratified"]
    if not n_strat:
        return
    n_max = max(r["n"] for r in n_strat)
    rows = [r for r in n_strat if r["n"] == n_max]
    p_hats = np.array([r["p_hats"] for r in rows])
    H = p_hats.shape[1]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for h in range(H):
        ax.boxplot(p_hats[:, h], positions=[h], widths=0.6)
    if stratum_sizes is not None and sum(stratum_sizes) > 0:
        N = sum(stratum_sizes)

        def _pct(p: float) -> str:
            if p <= 0:
                return "0%"
            if p >= 0.001:
                return f"{100 * p:.1f}%"
            return f"{100 * p:.3f}%"

        labels = [f"c={c}\n{_pct(stratum_sizes[c] / N)}" for c in range(H)]
    else:
        labels = [f"c={c}" for c in range(H)]
    ax.set_xticks(range(H))
    ax.set_xticklabels(labels)
    ax.set_xlabel("stratum (label = c value, weight = N_h / V^n_ctx)")
    ax.set_ylabel(r"$\hat{p}_h$ over R repeats")
    ax.set_title(f"Per-stratum pass rates — {results['label']} (n_total={n_max})")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_tightness_gap(results: dict, out_path: Path) -> None:
    n_grid = results["n_grid"]
    acc = results["acc_cubic"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, key, marker in [("Hoeffding", "hoeffding", "o"), ("Empirical-Bernstein", "eb", "s")]:
        agg = _agg(results["uniform"], key, n_grid)
        med = np.array([np.median(agg[n]) for n in n_grid])
        gap = np.maximum(acc - med, 1e-12)
        ax.plot(n_grid, gap, label=name, marker=marker)
    if results["uniform"] and "cantelli" in results["uniform"][0]:
        agg = _agg(results["uniform"], "cantelli", n_grid)
        med = np.array([np.median(agg[n]) for n in n_grid])
        gap = np.maximum(acc - med, 1e-12)
        ax.plot(n_grid, gap, label="Cantelli", marker="d", linestyle="--")
    n_set, sagg = _strat_at(results)
    if n_set:
        med = np.array([np.median(sagg[n]) for n in n_set])
        gap = np.maximum(acc - med, 1e-12)
        ax.plot(n_set, gap, label="Stratified-EB (equal-alloc)", marker="^", linestyle=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("samples n (log scale)")
    ax.set_ylabel(r"$acc_{cubic} - \text{LCB}$ (log scale)")
    ax.set_title(f"Tightness gap — {results['label']}")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cantelli_vs_indicator(results: dict, out_path: Path) -> None:
    if not results["uniform"] or "cantelli" not in results["uniform"][0]:
        return
    n_grid = results["n_grid"]
    acc = results["acc_cubic"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, key, marker, ls in [
        ("Hoeffding", "hoeffding", "o", "-"),
        ("Empirical-Bernstein", "eb", "s", "-"),
        ("Cantelli (Ext 2)", "cantelli", "d", "--"),
    ]:
        agg = _agg(results["uniform"], key, n_grid)
        med = np.array([np.median(agg[n]) for n in n_grid])
        lo = np.array([np.quantile(agg[n], 0.25) for n in n_grid])
        hi = np.array([np.quantile(agg[n], 0.75) for n in n_grid])
        ax.plot(n_grid, med, label=name, marker=marker, linestyle=ls)
        ax.fill_between(n_grid, lo, hi, alpha=0.15)
    ax.axhline(acc, color="k", linestyle="--", linewidth=1.0, label=f"acc_cubic = {acc:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("samples n (log scale)")
    ax.set_ylabel(f"certified LCB (δ={results['delta']})")
    ax.set_title(f"Cantelli vs indicator-based bounds — {results['label']}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_table1(results: dict, out_path: Path) -> None:
    n_grid = results["n_grid"]
    acc = results["acc_cubic"]
    rows = []
    for eps in [0.05, 0.01, 0.005]:
        row = {"eps": eps}
        for name, key in [("Hoeffding", "hoeffding"), ("EB", "eb")]:
            agg = _agg(results["uniform"], key, n_grid)
            med = {n: float(np.median(agg[n])) for n in n_grid}
            n_needed = next((n for n in n_grid if med[n] >= acc - eps), None)
            row[name] = str(n_needed) if n_needed else r"$>$ " + str(n_grid[-1])
        rows.append(row)
    with out_path.open("w") as f:
        f.write(r"\begin{tabular}{lrr}\toprule" + "\n")
        f.write(r"$\varepsilon$ & Hoeffding & EB \\\midrule" + "\n")
        for r in rows:
            f.write(f"{r['eps']} & {r['Hoeffding']} & {r['EB']} \\\\\n")
        f.write(r"\bottomrule\end{tabular}" + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=Path("../figures"))
    ap.add_argument("--label_suffix", type=str, default="")
    ap.add_argument("--acc_brute", type=float, default=float("nan"))
    args = ap.parse_args()

    with args.results.open() as f:
        results = json.load(f)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suf = ("_" + args.label_suffix) if args.label_suffix else ""

    sizes = results.get("stratum_sizes")
    if sizes is None and results.get("stratified") and results["stratified"][0].get("n_h"):
        from samplers import stratum_sizes as _ss
        H = len(results["stratified"][0]["n_h"])
        sizes = _ss(results.get("V", 64), results.get("n_ctx", H))

    acc_brute = None if math.isnan(args.acc_brute) else float(args.acc_brute)
    plot_budget_vs_bound(results, args.out_dir / f"plot1_budget_vs_bound{suf}.pdf", acc_brute=acc_brute)
    plot_per_stratum(results, args.out_dir / f"plot2_per_stratum{suf}.pdf", stratum_sizes=sizes)
    plot_tightness_gap(results, args.out_dir / f"plot3_tightness_gap{suf}.pdf")
    plot_cantelli_vs_indicator(results, args.out_dir / f"plot5_cantelli_vs_indicator{suf}.pdf")
    make_table1(results, args.out_dir / f"table1{suf}.tex")
    print("plots written")


if __name__ == "__main__":
    main()
