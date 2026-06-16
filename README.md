# Vision- and Forecast-Informed Deep Reinforcement Learning for Selective Medical-Waste Collection Routing

This repository contains the code, processed datasets, results, logs, and figures for a
decision-support framework that couples (i) a CNN hazard classifier, (ii) a waste-generation
forecaster, and (iii) a multi-objective deep reinforcement learning router (VF-MODRL) for
selective hospital medical-waste collection.

## Repository structure

```
code/        Python implementation (data construction, vision, forecasting, routing, baselines)
dataset/     Processed tabular data and split manifests
  unified/        fused hazard-classification manifest and leak-free splits
  forecasting/    per-hospital daily waste-generation series and hospital profiles
results/     Metric tables and per-model results (CSV/JSON)
logs/        Training and experiment run logs
plots/       Confusion matrices, training curves, Pareto fronts, Grad-CAM, reliability diagrams
requirements.txt
```

## Pipeline

1. **Hazard classification (vision).** A multi-source medical-waste image set is fused into a
   WHO-aligned hazard taxonomy. Seven CNN backbones are benchmarked under stratified,
   near-duplicate-aware (embedding-grouped) cross-validation, with calibration and Grad-CAM.
   A calibrated ensemble produces a per-hospital infection-risk coefficient.
2. **Waste-generation forecasting.** Per-hospital daily generation is forecast (ARIMA, SVR,
   Random Forest, LSTM, GRU, seasonal-naive) and buffered by the validation error.
3. **Selective routing (VF-MODRL).** An attention encoder with a safety-masked autoregressive
   decoder, trained by policy gradient, jointly decides which hospitals to postpone and the
   vehicle routes under cost, infection-risk and emission objectives. Baselines: exact MILP,
   NSGA-II, SARSA, DQN, greedy and random.

## Reproducing

```
pip install -r requirements.txt
```

Vision dataset images are not redistributed here due to size; rebuild the fused set from the
public sources (Medical Waste 4.0; pharmaceutical/biomedical and garbage classification sets)
with `code/build_unified.py`, then `code/make_splits_embed.py`. Forecasting data is generated
by `code/make_forecasting_data.py`. Routing experiments are driven by the `run_*.py` scripts.

## Data sources

- Medical Waste 4.0 (CC BY 4.0)
- Pharmaceutical and Biomedical Waste classification set
- Garbage classification set

Each source is mapped to the unified hazard taxonomy by `code/build_unified.py`; the mapping and
provenance are recorded in `dataset/unified/manifest.csv`.
