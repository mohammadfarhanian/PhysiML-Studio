# Model card — PhysiML Studio

**Model version:** 0.1.0 · CatBoostRegressor, augmented features

**Evidence:** original owner-run experiment 22 November 2026; separate clean local clone reproduction 16 December 2026. See [methodology](methodology.md) and [verification](release_verification.md).

## Intended use

Illustrative regression research on concrete compressive strength using seven ingredient amounts (kg/m³), age (days) and engineered ratios. Output: point estimate in MPa, fixed symmetric group-calibrated interval and a fit-range warning. Not for certified concrete mix design, structural safety, material specification, site acceptance, mix optimization or replacing laboratory tests. No production service or engineering approval is claimed.

## Training and evaluation

Dataset: I-Cheng Yeh, UCI Concrete Compressive Strength (1998 dataset citation), [DOI](https://doi.org/10.24432/C5PK67), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original 1,030 rows/428 exact composition groups. Fit 605/256, calibration 242/86, holdout 183/86 (rows/groups). Exact composition excludes age; exact matches are not verified batch identity. Model selection used five group-disjoint fit folds only. No calibration/holdout selection. The baseline and raw/augmented comparisons are documented in the methodology.

| Measure | Historical / local reproduction |
|---|---:|
| Grouped development MAE | 4.345 MPa |
| Holdout MAE (row weighted) | 4.126 MPa |
| Holdout RMSE | 5.587 MPa |
| Holdout R² | 0.873 |
| Raw-only CatBoost holdout MAE | 4.827 MPa |
| 90% nominal interval half-width | 11.923 MPa |
| Row / all-ages group coverage | 95.63% / 91.86% |
| Fit-range warning share | 12.57% |

The 14.5% reduction in selected-family holdout MAE is specific to one split. The random-row reference (MAE 3.151 MPa) uses 847 fit rows and 99 overlapping exact formulations, compared with 605 fit rows and no exact-group overlap in the main experiment. It is not a controlled leakage estimate.

## Known limitations and failure modes

- Small observational dataset; no independent external test, laboratory validation or verified batch identities. Related compositions may cross groups.
- Higher-strength observations (>=40 MPa, n=64) have 6.016 MPa MAE and mean signed error -1.266 MPa. Lower-strength observations (<20 MPa, n=38) have mean error +2.224 MPa. These are descriptive historical holdout findings.
- Fixed interval width is 23.847 MPa; 8 of 183 holdout observations are uncovered. Nominal group coverage depends on exchangeable groups and comparable observation sampling; neither interval nor point estimate is guaranteed under shift. A negative lower endpoint is mathematical, not physical.
- Per-feature min/max applicability is not multivariate novelty detection or a safety rule. In-range is not approval; out-of-range estimates may be unreliable.
- Domain descriptors and permutation importance do not establish causal mechanisms.

## Serving and integrity

`StrengthPredictor` is shared by direct Python, FastAPI and Streamlit. Strict input validation rejects missing/extra fields, booleans, numeric strings, invalid ages, nonfinite quantities, negative ingredients and zero binder. The artifact loader checks expected SHA-256 before deserializing exactly those bytes and validates feature schema, metadata, bounds and finite estimator outputs. CatBoost roundtrip handling checks its fitted named schema when its restored feature-count attribute is zero. Only trust operator-controlled artifacts and manifests; a hash cannot make arbitrary Joblib/pickle safe. API readiness indicates loaded/validated model, not universal prediction success. `/predict` returns 422 for invalid input and 503 for serving failures.

The original model SHA-256 is `cf3220d869d7e19fb2e02daa8c37b09b0ff51f259b3ce5b426aecc877ab2a408`. The separately reproduced artifact has a different hash, `20e28552097c9e45c14c89089037a2e9ed7c6fbba52db39c5f3082af8d669b35`. Reports bind to the matching model and training/split manifests. Raw data and binaries remain local. See [historical manifest](evidence/historical/manifest.json) and [reproduction manifest](evidence/reproduction-d1/manifest.json).

## Review status

Local scientific replay, clean-clone reproduction, automated tests and authentic demo screenshots have been completed. Remote release checks are reported by the repository's actual GitHub Actions workflow, not inferred from local results. Independent scientific review, source-code rights and public-release authorization remain separate requirements.
