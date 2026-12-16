# Case study — Composition-aware concrete strength estimation

**Portfolio research project, not a client engagement.**

## Problem

Repeated ingredient compositions at several curing ages can make ordinary row-random evaluation answer a different question from prediction on unseen formulations. PhysiML Studio tests whether physically motivated composition descriptors help under an exact-group-disjoint protocol.

## Implementation

- Audited the original UCI workbook and created reproducible, disjoint fit, calibration and holdout partitions.
- Compared mean, Ridge, Random Forest and CatBoost on identical grouped folds; added binder, water/binder and aggregate/binder descriptors without using held-out labels.
- Calibrated group-maximum residual intervals and derived descriptive applicability bounds from fit data.
- Implemented shared validation, checksum-verified model loading, API readiness and Streamlit exploration. Protected evidence from overwrites and bound reports to training artifacts.

## Outcomes

On 183 held-out observations from 86 exact formulation groups, the selected CatBoost achieved MAE 4.126 MPa, RMSE 5.587 MPa and R² 0.873. The raw-only selected-family comparison gave 4.827 MPa MAE (14.5% lower with descriptors on this split). The group-calibrated 90%-nominal interval had 91.86% observed all-ages group coverage and width 23.847 MPa. A separate clean clone reproduced the reported metrics with a different model binary and the same frozen partitions. No commercial benefit or external validity is inferred.

![Measured holdout predictions](figures/historical/01_observed_predicted.png)

## Demonstration

![Real Streamlit application](images/01_valid_prediction.png)

The app exposes a point estimate, uncertainty and applicability warning. The [out-of-range example](images/02_applicability_warning.png) uses an intentionally extreme 1,000-day age to show the warning, not to suggest a mix. [Model comparison](images/03_model_comparison.png) displays verified scientific reports.

## Evidence and limitations

The [methodology](methodology.md) explains the confounded random-row reference and calibration assumptions. The [model card](model_card.md) covers high-strength errors, interval limitations and research-only scope. The [release verification](release_verification.md) distinguishes local reproduction from CI and publication approval.

Data credit: Yeh, I. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Project-derived results and visualizations.
