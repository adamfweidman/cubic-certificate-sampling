# cubic-certificate-sampling

Sample-based high-probability lower bounds on the cubic certificate value for the Max-of-K transformer benchmark from Gross et al., **"Compact Proofs of Model Performance via Mechanistic Interpretability"** ([arXiv:2406.11779](https://arxiv.org/abs/2406.11779), NeurIPS 2024).

This repo holds the code and experimental outputs for two extensions to the paper's *cubic* proof tier:

- **Extension 1** averages the cubic-certified indicator $\mathrm{Cert}(x)$ across uniform random inputs, then turns the empirical mean into a one-sided lower confidence bound via Hoeffding, empirical Bernstein, and equal-allocation stratified-EB.
- **Extension 2** keeps the signed cubic margin $M(x)$ instead of collapsing to pass/fail, then applies Cantelli's inequality with sample-estimated moments.

Both extensions take the cubic margin oracle $L_{\mathrm{cubic}}(q,m,k,c)$ as a precomputed input and only randomize the second stage of the cubic proof (counting which inputs are certified).

## Layout

- `code/` — runnable Python pipeline: samplers, bound estimators, validation gates, plot generators. See [`code/README.md`](code/README.md) for end-to-end commands.
- `data/results/` — experiment output JSONs (LCBs, gate p-values, coverage checks) for both the well-trained and perturbed checkpoints. The full report's tables and plots are reproducible from these files.
- `figures/` — compiled PDF plots referenced in the report.

## Setup

The cubic margin oracle is computed against the paper's actual codebase, [`gbmi`](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability) (Gross et al.'s open-source repo). Clone it as a sibling and `pip install -e` it:

```bash
git clone https://github.com/JasonGross/guarantees-based-mechanistic-interpretability gbmi-repo
python -m venv .venv
.venv/bin/pip install -e ./gbmi-repo "numpy<2" "transformers<5"
```

Then run the pipeline as documented in [`code/README.md`](code/README.md).

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{gross2024compact,
  title={Compact Proofs of Model Performance via Mechanistic Interpretability},
  author={Gross, Jason and Agrawal, Rajashree and Kwa, Thomas and Ong, Euan and Yip, Chun Hei and Gibson, Alex and Noubir, Soufiane and Chan, Lawrence},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024}
}
```

## License

[MIT](LICENSE). Builds on [`gbmi`](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability) (MIT, © 2024 Jason Gross), which provides the upstream model-training and proof-verification code this work extends.

## Authors

Adam Weidman, Andy Han — final project for CS-GY 6763 *Algorithmic Machine Learning and Data Science*, Prof. Ainesh Bakshi, NYU Tandon (Spring 2026).
