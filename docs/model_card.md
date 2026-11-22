# PhysiML Studio — model card

**Evidence status (2026-11-22):** `LOCAL_EVIDENCE_PRESENT`, **not** `ENGINEERING_VERIFIED` or `PORTFOLIO_READY`. Figures below were produced on the owner's Ubuntu machine and supplied as terminal output. This document does **not** claim independent replication or publication approval.

## Intended use and exclusions

Illustrative research prediction of concrete compressive strength (MPa) from seven mixture ingredients (kg/m³) and curing age (days), with a broad empirical interval and descriptive training-domain warning. **Not** certified mix design, engineering safety, material specification, on-site quality acceptance, optimization guidance, or a replacement for laboratory tests. This is feature engineering informed by domain ratios, **not** a solved physical model or a PINN.

## Source and protocol

- UCI Concrete Compressive Strength, I.-C. Yeh (1998), DOI: 10.24432/C5PK67; UCI lists CC BY 4.0.
- Workbook SHA256 reported by the local run: `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`.
- 1,030 measurements; 428 exact numeric formulation groups; 182 repeated formulation groups containing 784 rows. Group identity hashes all seven ingredient values and **excludes curing age**. Exact numeric matches do **not** prove common production batch identity.
- Disjoint partitions: 605 fit rows (256 groups); 242 calibration rows (86 groups); 183 test rows (86 groups). No group overlap reported.
- Five-fold `GroupKFold` on fit rows chooses from mean, ridge, random forest and CatBoost, with raw vs. raw-plus-ratio features compared on the same folds. The best candidate was CatBoost with ratios.
- Ratios: binder = cement + slag + fly ash; water/binder; (coarse + fine aggregate)/binder. Zero binder, nonfinite or negative ingredient values, and age <= 0 are rejected.

## Measured results — local run, not independently audited

| Measure | Result |
| --- | ---: |
| Selected model's mean development-CV MAE | 4.345 MPa |
| Group-held-out MAE on **rows**, not group-macro average | **4.126 MPa** |
| Group-held-out RMSE | 5.587 MPa |
| Group-held-out R² | 0.873 |
| CatBoost raw-only holdout MAE | 4.827 MPa |
| CatBoost with ratios holdout MAE | 4.126 MPa |
| Random-row reference MAE (separate fit) | 3.151 MPa |
| Exact composition groups shared across random-reference train/test | 99 |
| Fit-domain warning share, holdout rows | 12.57% |

The selected-family augmentation lowered holdout MAE by 0.701 MPa (about 14.5%) on this **single frozen split**. This is an observed result, not a guarantee of benefit on other data. **The random-row reference fits on 847 rows, versus 605 rows for the grouped model, and shares 99 exact formulation groups between train and test.** Differences in training size and formulation overlap are confounded; the observed gap must not be attributed solely to leakage.

## Uncertainty and applicability

The model uses a fixed symmetric interval around the point estimate. It calibrates the 90%-nominal half-width from the finite-sample quantile of **maximum absolute residual per calibration formulation group**. There are 86 calibration groups. The observed half-width is **11.923 MPa** (total width 23.847 MPa). On 86 unseen test groups / 183 test observations, row coverage was **95.63%** and all-ages-within-group coverage was **91.86%**.

The fixed symmetric interval can extend below 0 MPa for a low point estimate;
that mathematical lower bound is **not** a physically meaningful negative strength.
The report's constant 23.847 MPa width refers to the original symmetric interval,
without changing/clipping that statistical method. Such coverage is descriptive of **this sample**; future group coverage relies on exchangeability of formulation groups, which can fail with changes in ingredient distribution, curing age, data collection or process. Input and engineered-feature min/max limits are learned from fit data only. The applicability flag is a descriptive warning, **not** a safety decision, and an in-range flag does not validate reliability.

## Deployment and evidence

The same `StrengthPredictor` powers the saved model, FastAPI `/predict` and Streamlit explorer. The owner's machine reported 23 passing tests, localhost TCP statuses 200 for health, 200 for valid prediction and 422 for zero binder. A Starlette/TestClient deprecation warning remained but did not fail tests.

Artifacts (not committed by default): `reports/source_ledger.*`, `reports/split_manifest.json`, `reports/dev_metrics.json`, `reports/holdout_metrics.json`, `reports/http_live.json` and `models/strength.joblib`. Loading untrusted `joblib` binaries is unsafe; load only trusted locally generated artifacts.

**Outstanding:** independent clean-clone and CI verification, scientific peer review, authentic Streamlit screenshots or recording, source-attribution and publication approval. Model metrics must not be silently altered after opening the holdout.
