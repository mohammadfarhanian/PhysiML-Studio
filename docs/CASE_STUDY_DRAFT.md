# PhysiML Studio — Upwork case study draft

**Status:** local empirical results incorporated on 2026-11-22; independent review and publication approval **pending**. Not a completed client case study and not structural engineering advice.

## Problem

Concrete-strength datasets can contain more than one curing age for the same concrete ingredient composition. Randomly splitting individual rows can put the same formulation into both training and test data. A better-defined evaluation question is: *How well do models predict measurements for previously unseen exact ingredient formulations?*

## Work delivered

Audited the original UCI dataset with explicit units and source hashes. Formulation identity uses the seven ingredient amounts, excluding curing age, and fit/calibration/holdout partitions have no exact-group overlap. Compared mean, ridge, random forest and CatBoost on common five-fold grouped development splits. Added binder, water-to-binder and aggregate-to-binder descriptors, performed same-family raw-versus-ratio comparisons, and estimated a separate group-calibrated 90%-nominal residual interval. Built a research-only FastAPI endpoint and Streamlit explorer using a shared prediction implementation.

## Observed results on owner's Ubuntu machine

| Local metric | Measured outcome |
| --- | ---: |
| UCI observations / exact formulations | 1,030 / 428 |
| Frozen holdout | 183 observations in 86 previously unseen formulations |
| Selected model | CatBoost with engineered descriptors |
| Development CV MAE | 4.345 MPa |
| Frozen holdout MAE / RMSE / R² | **4.126 MPa / 5.587 MPa / 0.873** |
| CatBoost raw-only vs. augmented holdout MAE | 4.827 vs. 4.126 MPa |
| Interval half-width | 11.923 MPa |
| Observed 90%-nominal interval coverage (rows / all ages per group) | 95.63% / 91.86% |
| Rows flagged outside fit-domain bounds | 12.57% |
| Random-row reference MAE | 3.151 MPa |

The domain descriptors yielded approximately **14.5% lower selected-family MAE** on this frozen holdout. The separate random-row experiment contained **99 composition groups across both training and test sets** and had lower error, but a single reference split cannot establish a universal random-split bias.

## Demonstration

In a 90–120 second authentic recording: show the provenance and units; identify the 86 independent held-out formulations; show model comparison and 4.126 MPa holdout MAE; enter an example with kg/m³ and age in days; display the point estimate, empirical interval, training-domain warning; then demonstrate zero-binder refusal with HTTP 422. Finish with UCI credit and the research-only warning.

## Limitations and evidence quality

Exact equality of numeric compositions is **not** confirmed production batch identity. A model evaluated on the small observational UCI dataset cannot be claimed to generalize to arbitrary real-world mixtures. The roughly 23.85 MPa-wide interval may be too broad for practical engineering decisions; calibration assumes comparable, exchangeable groups and does not guarantee reliable coverage under shift. Applicability bounds are warnings only. Neither model nor interval is validated for real structural or material approval.

Source: I.-C. Yeh (1998), UCI Concrete Compressive Strength, DOI: [10.24432/C5PK67](https://doi.org/10.24432/C5PK67), CC BY 4.0 as listed by UCI. Holdout claims are derived from the owner's `reports/holdout_metrics.json` supplied in chat; attach authentic run artifacts and complete independent review **before** publication.
