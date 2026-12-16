# Scientific methodology

## Research design

Question: can physically motivated concrete-composition descriptors improve supervised compressive-strength estimation for previously unseen exact formulations? This is a falsifiable tabular-regression study, not a first-principles simulation or PINN. Negative ablation results must be retained. No reduction to a random-row-only primary evaluation is approved.

## Data, units and group identity

The original UCI Concrete Compressive Strength dataset (I-Cheng Yeh; dataset citation year 1998, DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67)) contains 1,030 observations. Seven ingredients (cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate) are kg/m³ of mixture; curing age is days and target strength is MPa. The workbook SHA-256 is `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`. See [original source ledger](evidence/historical/reports/source_ledger.md) and [split manifest](evidence/historical/reports/split_manifest.json).

The formulation key uses all seven exact source numeric ingredient values, without rounding (negative zero normalized); age and target are excluded. There are 428 exact groups, including 182 repeated groups containing 784 rows. The preparation gate of at least 10 repeated groups and 30 rows in repeated groups is a pragmatic check, not a statistical guarantee. If it fails, stop and request a scope decision. Exact equality is not evidence of physical batch identity; near-identical formulations may still cross partitions.

## Experimental protocol

| Partition | Rows | Exact groups | Role |
|---|---:|---:|---|
| Fit | 605 | 256 | Grouped model selection and final fitting |
| Calibration | 242 | 86 | Interval calibration only |
| Holdout | 183 | 86 | Frozen final evaluation |

All groups are pairwise disjoint. The split membership was frozen before evaluation and reproduced exactly on 16 December 2026. All candidates use the same five GroupKFold development folds. Ridge scaling is inside its fitted pipeline. The mean baseline is diagnostic, not eligible for the selected nontrivial model. The selection rule is lowest mean fold MAE, then mean fold RMSE for ties. No tuning on calibration or holdout labels. The original model family/hyperparameters were not changed during portfolio cleanup. A future-run warning flags a nontrivial winner that does not beat the mean baseline without changing selection.

## Features and model comparison

Raw features: seven ingredients and age. Augmented features add:

- Binder mass = cement + slag + fly ash (kg/m³).
- Water/binder = water mass divided by binder mass (dimensionless).
- Aggregate/binder = (coarse + fine aggregate mass) divided by binder mass (dimensionless).

These descriptors summarize composition relationships; they are not physical laws or causal estimates. No target-dependent feature fitting. Nonnegative finite ingredient values, finite positive age and positive binder are required; invalid numeric types and arithmetic overflow are rejected at inference.

| Model | Raw CV MAE (MPa) | Augmented CV MAE (MPa) |
|---|---:|---:|
| Mean baseline | 14.096 | — |
| Ridge | 8.802 | 8.736 |
| Random Forest | 5.363 | 4.638 |
| CatBoost | 4.506 | 4.345 |

Selected CatBoost: 350 iterations, depth 5, learning rate 0.05, L2 leaf regularization 5, RMSE loss, seed 42. Random Forest: 220 trees, min leaf size 2, max_features 1.0, seed 42. Ridge: standardized inputs, alpha 10. These are bounded original settings, not the result of a broad optimization search.

The selected augmented model achieved 4.126 MPa row-weighted MAE, 5.587 MPa RMSE and R² 0.873 on the 183-row holdout. The raw-only same-family comparison gave 4.827 MPa MAE (14.5% reduction). The separate random-row reference fits 847 rows versus 605 and shares 99 exact groups across training/test. Its MAE of 3.151 MPa is confounded by training size, overlap and the different split; it is not evidence of a universal leakage penalty. [Development results](evidence/historical/reports/dev_metrics.json) and [holdout report](evidence/historical/reports/holdout_metrics.json) contain the full observed outcomes.

## Group-calibrated uncertainty

For each calibration group g compute s_g = max_i |y_i - f(x_i)| over that group's observed ages. Sort the n=86 scores and select rank ceil((n+1)(1-alpha)), with alpha=0.10 (rank 79). Use q=11.92331017691875 MPa as the constant half-width; report [prediction - q, prediction + q], without clipping. Insufficient calibration groups, malformed vectors, missing IDs and invalid widths are rejected.

Under exchangeability of calibration and future formulation groups (including comparable within-group measurement/age sampling), the finite-sample split-calibration procedure targets simultaneous coverage of the group's measured observations. It does not imply 90% accuracy for every input or guarantee coverage at every possible curing age. Observed row coverage: 175/183 (95.63%); all-ages group coverage: 79/86 (91.86%). Width: 23.8466203538375 MPa. The wide interval and possibly negative mathematical lower bound limit practical use. [Interval report](evidence/historical/reports/interval_report.json).

Applicability is a feature-wise fit-only min/max test across raw and engineered features; 23/183 (12.57%) holdout rows triggered warnings. It does not detect all multivariate shift, verify mixture feasibility or certify safety.

## Diagnostics and reproducibility

[Diagnostic summary](figures/historical/diagnostics.json) replays the original model without fitting or tuning. Mean signed error (prediction minus observation) is +0.405 MPa overall. Observed strengths below 20 MPa have +2.224 MPa mean error; strengths >=40 MPa have -1.266 MPa mean error and 6.016 MPa MAE. These are descriptive subsets of an already-viewed holdout, not new selection criteria. Permutation importance uses one grouped development validation fold; correlated descriptors can distort importance and no causal conclusion follows.

The November artifacts and December clean-clone reproduction are separate checksum-bound snapshots. The original model was replayed, and a fresh model was trained using the same data, split, settings and locked runtime. Metrics matched at recorded precision; model bytes differ. Neither repetition is an independent dataset or scientific peer review. Do not replace historical results, silently reopen holdout for tuning or label a later repeat as a new independent evaluation.
