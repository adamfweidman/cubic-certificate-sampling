# Ext 1 / Ext 2 — code

## Estimand vs `gbmi/exp_max_of_n/verification/importance_sample_cubic.py`

`importance_sample_cubic.py` runs `run_model_cached(model, xs, ...)` on each
sampled sequence and accumulates `labels == logits.argmax(dim=-1)`, so its
`accuracy` field estimates the model's **actual** correctness rate
`Pr_x[model correct on x]`. Our certificate value
`acc_cubic = E_x[Cert(x)]` is computed against the precomputed `L_cubic`
oracle with no model forward pass. The two estimands coincide only when the
cubic bound is tight; on Max-of-4 it is not (well-trained checkpoint has
`acc_cubic ≈ 0.94` versus `acc_brute ≈ 0.997`), so importance-sample accuracy
is the wrong target for our LCBs.

## Pipeline (run from `code/` with `../.venv/bin/python`)

The repo is `pip install -e ../gbmi-repo/`'d into `../.venv` with
`numpy<2` and `transformers<5` pinned for `transformer_lens 2.9.1` compat.
If regenerating the paper checkpoint from scratch, authenticate with wandb
locally before running `train_or_load_model`. Do not commit credentials or
local auth files.

```bash
cd code/
source ../.venv/bin/activate

# Phase 1 — load paper Max-of-4 (seed 123) + verify_proof
python compute_l_cubic.py --seed 123
# → data/L_cubic/max_of_4.pt, data/results/acc_cubic_truth.json

# Phase 2 — predicate gate on canonical L_cubic
python verify_predicate.py
# → data/results/phase2_gate__max_of_4.json (must show passed=true, diff=0)

# Phase 3 — sampler + coverage gates
python gate_phase3.py
# → data/results/phase3_gate.json

# Phase 4 — stratified-by-c gate
python gate_phase4.py
# → data/results/phase4_gate.json

# Brute-force model accuracy (only valid for the well-trained model)
python acc_brute.py --seed 123
# → data/results/acc_brute.json

# Perturbed checkpoint (Gaussian σ_rel=0.4806 for acc_cubic ≈ 0.58)
# perturb_checkpoint.py also runs forward pass on the perturbed model and
# writes data/results/acc_brute_perturbed.json (≈0.84) for plot1 reference.
python perturb_checkpoint.py --seed_known_lo_sigma 0.3844 --seed_known_hi_sigma 0.5767
python verify_predicate.py --L_cubic ../data/L_cubic/max_of_4_perturbed.pt --truth ../data/results/acc_cubic_perturbed.json

# Phase 5 experiments + figures (R=20, n in {1e2..1e5}, δ=0.01)
python experiments.py --L ../data/L_cubic/max_of_4.pt           --truth ../data/results/acc_cubic_truth.json     --out ../data/results/main_well_trained.json --label well_trained --R 20 --include_cantelli
python experiments.py --L ../data/L_cubic/max_of_4_perturbed.pt --truth ../data/results/acc_cubic_perturbed.json --out ../data/results/main_perturbed.json   --label perturbed   --R 20 --include_cantelli

python plots.py --results ../data/results/main_well_trained.json --label_suffix well_trained \
    --acc_brute "$(python -c 'import json; print(json.load(open("../data/results/acc_brute.json"))["acc_brute"])')"
python plots.py --results ../data/results/main_perturbed.json --label_suffix perturbed \
    --acc_brute "$(python -c 'import json; print(json.load(open("../data/results/acc_brute_perturbed.json"))["acc_brute"])')"

# Ext 2 sanity (per checkpoint)
python gate_ext2.py --results ../data/results/main_well_trained.json
python gate_ext2.py --results ../data/results/main_perturbed.json
```

## Stratification framing

`bounds.stratified_lcb` and the `stratified` rows in `main_*.json` use
**equal-allocation `c`-stratified EB** — every stratum gets the same
`n_per = n_total / H` samples. We do not implement Neyman / pilot-main
allocation. With δ/H union over `H = n_ctx = 4` strata and the equal
allocation, this approach is dominated by unstratified EB on both
checkpoints we tested (well-trained: per-stratum rates are too
homogeneous; perturbed: the variance gain doesn't overcome the union and
the per-stratum sample fragmentation).
