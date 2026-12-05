# StreamIR

**When a rare target becomes common, a frozen relevance map starts helping the wrong region.**

StreamIR is a single-pass learner for imbalanced regression on numeric streams. A sliding window carries a kernel density of the target. A two-sample test on that marginal decides *when* the relevance function is recomputed. An adaptive-windowing monitor on mapped residuals decides *when* the base learner is refitted. Recency weighting is a **selectable** knob, not a default prescription.

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a>
  &nbsp;·&nbsp;
  <a href="#reproduce-the-tables"><strong>Reproduce the tables</strong></a>
  &nbsp;·&nbsp;
  <a href="#layout"><strong>Layout</strong></a>
  &nbsp;·&nbsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

## When rare becomes common

A relevance function fitted once keeps spending capacity on a band that later becomes ordinary. StreamIR treats rarity as a quantity to maintain.

<p align="center">
  <img src="docs/figures/fig_imbalance_drift.png" alt="Target density drifting across three windows, with a fixed relevance threshold cutting a different rare band each time" width="92%">
</p>

## Two monitors, one window

Residuals watch \(P(Y \mid X)\). Buffered targets watch \(P(Y)\). Only the imbalance signal refits \(\phi\). Retraining is a separate event: the target signal, the residual signal, or a scheduled interval can refit the base learner.

<p align="center">
  <img src="docs/figures/fig_framework.png" alt="StreamIR framework: residual monitor on the conditional law and target-buffer monitor on the marginal law" width="96%">
</p>

## Prequential SERA

Frozen-relevance oversampling stays near the non-adaptive reference. Windowed re-estimation recovers most of the gain. StreamIR is the last, unhatched bar in each cluster. ChebyOS-W and HistOS-W are windowed ports of published rarity rules, not the original incremental learners. HATR is a native Hoeffding adaptive tree with no relevance map.

<p align="center">
  <img src="docs/figures/fig_results.png" alt="Relative SERA by stream and method, and StreamIR detection delay under sudden and gradual drift" width="96%">
</p>

## Quick start

Python 3.10+ recommended.

```bash
pip install -r requirements.txt
python scripts/smoke_test.py
```

`river` is optional. It is required only for the HATR baseline.

## Reproduce the tables

Fair protocol (StreamIR, sliding-window oversamplers, Aminian ports, recency and window ablations):

```bash
python scripts/run_fair_protocol.py --datasets energy_efficiency --seeds 1 --drift_types sudden --methods streamir
```

Full driver:

```bash
python scripts/run_experiments.py --config configs/default.yaml
```

Outputs are written under `results/`. Runtime depends on CPU, seeds, and datasets.

```bash
python scripts/run_experiments.py --help
python scripts/run_fair_protocol.py --help
```

## Layout

```
src/streamir/      engine, relevance, window, drift detectors
src/baselines/     windowed ChebyOS-W / HistOS-W ports (same gradient-boosted schedule)
src/data/          loaders and drift injection
src/evaluation/    SERA, rare-region MSE, prequential error
scripts/           smoke test, experiment driver, fair-protocol runner
configs/           YAML example runs
docs/figures/      figures used in this README
```

## Implementation details

- ADWIN consumes the mapped residual \(|e|/(1+|e|)\), not the raw absolute error.
- ChebyOS-W and HistOS-W are **windowed gradient-boosted ports** of the published sampling rules, not bit-for-bit incremental River learners.
- HistOS-W oversamples by **repeating** rare-bin instances, not by interpolation.
- Recency can be left off. When it is enabled, it is armed once; on streams of at least 10,000 rows the weights expire after one window.

## Citation

If you use StreamIR, please cite the SAC 2027 paper:

```bibtex
@inproceedings{kang2027streamir,
  title     = {When Rare Becomes Common in Streaming Imbalanced Regression},
  author    = {Kang, Nathaniel and Hou, Yu and Teng, Dustin},
  booktitle = {Proceedings of the 42nd ACM/SIGAPP Symposium on Applied Computing (SAC '27)},
  series    = {SAC '27},
  year      = {2027},
  location  = {Gwangju, Republic of Korea},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3863959.3873212},
  isbn      = {979-8-4007-3136-5/2027/04}
}
```

## License

MIT. See `LICENSE`.
