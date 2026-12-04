# vessel-efficiency-ml

**Leakage-free machine-learning pipeline that predicts a ship's operational CO₂ efficiency grade (A to E) from its structural attributes, using EU MRV data**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20724336.svg)](https://doi.org/10.5281/zenodo.20724336)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org)

<p align="center">
  <img src="docs/gallery/fig01_confusion_matrix.png" width="520" alt="Confusion matrix of the gradient-boosting model on the held-out test set">
</p>

## What this is

Can a vessel's **operational efficiency grade (A to E)** be predicted from what is known about the ship, *without* using the CO₂ figures that define the grade? The CO₂ fields (`co2_per_distance_kg_nm`, `co2_total_t`) are deliberately excluded to avoid target leakage, which makes this a genuine classification problem and a useful screening tool for fleet decarbonisation.

The bundled `data/vessels_mrv.csv` holds 1,570 vessels with complete attributes; the pipeline scales to the full THETIS-MRV dataset without code changes.

## Results (1,570-vessel sample, 5 balanced classes)

| Model | 5-fold CV accuracy |
|---|---|
| Baseline (most frequent class) | 0.21 |
| Logistic regression | 0.40 |
| Random forest | 0.42 |
| Gradient boosting | **0.42** |

The best model roughly doubles the baseline. The confusion matrix shows it captures the A-to-E ordering (the extremes are predicted best, the middle grade C is hardest). Deadweight is by far the most predictive feature, followed by the technical-efficiency index (EEXI/EIV). Predicting the grade without the operational CO₂ is intentionally hard, so this is an honest, leakage-free result.

## Gallery

| Model comparison | Permutation importance |
|---|---|
| <img src="docs/gallery/fig02_model_comparison.png" width="420"> | <img src="docs/gallery/fig03_feature_importance.png" width="420"> |
| **Why DWT dominates: grade A vs E across ship size** | |
| <img src="docs/gallery/fig04_dwt_vs_intensity.png" width="420"> | |

## Method

- Feature engineering: parse the technical-efficiency index (EEXI/EIV value and type), group rare flags, drop identifiers and leakage columns.
- Pipeline: median/mode imputation, scaling, one-hot encoding (`handle_unknown='ignore'`).
- Models compared: baseline, logistic regression, random forest, gradient boosting.
- Evaluation: stratified 5-fold cross-validation, held-out test report, confusion matrix, permutation importance and a learning curve.

## Reproducing

```bash
pip install -r requirements.txt
python src/train.py                                   # full pipeline, metrics and importance
pytest                                                # unit tests for the feature engineering
jupyter notebook notebooks/vessel_efficiency_ml.ipynb # narrative analysis and learning curve
```

To use a larger dataset, replace `data/vessels_mrv.csv` (same columns: `ship_type`, `dwt`, `dwt_size_class`, `efficiency_grade`, `flag_registry`, `technical_efficiency`, plus the excluded CO₂ fields) and re-run.

## Repository map

| Path | Content |
|---|---|
| `src/features.py` | Feature engineering (leakage-free) |
| `src/train.py` | Pipeline, cross-validation, evaluation, importance |
| `notebooks/` | Narrative analysis and learning curve |
| `data/` | EU MRV sample (swap for the full dataset) |
| `tests/` | Unit tests |
| `docs/gallery/` | Figures used in this README |

## Related projects

- [shipping-methane-monitor](https://github.com/darlianecunha/shipping-methane-monitor) and [shipping-carbon-costs](https://github.com/darlianecunha/shipping-carbon-costs): other analyses of the EU MRV public files
- [Brazil_Vessel_Call_Intelligence](https://github.com/darlianecunha/Brazil_Vessel_Call_Intelligence): IMO-based fleet and port-call analytics for Brazil

## How to cite

Metadata in [`CITATION.cff`](CITATION.cff).

> Cunha, D. R. (2026). *vessel-efficiency-ml: predicting ships' CO₂ efficiency grades from EU MRV data* (Version 1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.20724336

## Author and licence

**Darliane Ribeiro Cunha, PhD**. [ribeirocunha.com](https://ribeirocunha.com) · [ORCID 0000-0003-2548-1237](https://orcid.org/0000-0003-2548-1237)

Code: [MIT](LICENSE). Data: EU MRV public data under its own terms.
