# PhysiML Studio — pre-publication technical audit (2026-11-22)

**Verdict:** usable research demo and credible locally reported group-holdout performance; **not yet approved for Upwork publication**. This audit inspected the complete provided source bundle plus subsequent patches (not a live clone of the owner's laptop). It executed the available non-Streamlit test suite. The owner's model binary, original UCI ZIP, generated model metrics, lockfile and GitHub Actions results were **not** available in this review container; those remain owner/independent verification items.

## Results and methodological review

- Source logic: schema/units checked, exact formulation groups use seven ingredient amounts excluding age; fit, calibration and holdout are disjoint by group. Reported local dataset: 1,030 rows, 428 groups, with 86 groups in the final holdout.
- Model comparison: mean baseline, Ridge, random forest and CatBoost on the same development GroupKFold folds; ratios are computed from inputs and do not fit on held-out statistics. Ridge scaling is inside each fold. Selected CatBoost with ratios is supported by local development MAE (4.345 MPa).
- Locally reported final group-held-out MAE/RMSE/R²: **4.126 MPa / 5.587 MPa / 0.873** on 183 observations and 86 unseen exact formulations. This is **row-weighted** MAE; it is not a mean of group MAEs.
- Ratio ablation (locally reported): CatBoost raw-only MAE 4.827 versus augmented 4.126 MPa, or **14.5% lower MAE** on the **one** frozen holdout. No claim of consistent improvement across all train/test draws.
- Group-max absolute-residual calibration uses disjoint calibration formulations; locally observed group-all-ages coverage is 91.9% with a wide 23.85 MPa symmetric interval. The observed coverage is not guaranteed for out-of-distribution mixtures.

## Findings by severity

### P0: confirmed research-invalidating bugs

**None confirmed in source inspection or currently executed fixtures.** This is **not** equivalent to an independent original-data audit or a clean-clone reproduction.

### P1: portfolio/reproducibility issues addressed in this patch

1. **Evidence consistency gap (`scripts/accept.py`):** the old script could issue `LOCAL_EVIDENCE_PRESENT` when the required files existed and status codes matched, without proving reports matched the current data/model. The replacement validates source ZIP/workbook hashes, prepared CSV equality, group counts, holdout and calibration metadata, selected model, and both HTTP fixture predictions. It never reopens the holdout for scoring.
2. **UI checks not retained in CI:** the three dashboard scenarios had been run from an interactive terminal but were absent from `tests/`. Added `tests/test_streamlit.py` using a test-only synthetic dummy model; no dataset download or holdout access in CI.
3. **Dependency reproducibility:** CI previously used `uv sync --frozen`, which does not validate whether the lockfile needs an update. Now CI checks `uv lock --check` and installs with `uv sync --locked`. The owner must **commit the locally generated `uv.lock`** before CI can work.
4. **Random-vs-group test comparison is confounded:** the random-row reference uses **847 fit rows**, while the deployed grouped model uses **605 fit rows**. Additionally, 99 exact formulation groups overlap across the random reference train/test. The gap (MAE 3.151 vs 4.126) cannot be attributed solely to leakage. Wording in README/model card now states this explicitly. The primary holdout result is unaffected.

### P2: limitations and presentation cautions

- Low point estimates may produce **negative lower bounds** with the fixed symmetric interval. This is a statistical artifact, not negative physical strength; the UI and model card now explain it rather than silently altering calibrated predictions.
- The applicability flag uses **feature-by-feature fit-only min/max**, not a validated multivariate domain or engineering feasibility check. In-range does not imply safe/conventional concrete.
- A single group split and fixed small candidate search do **not** prove CatBoost's statistical superiority across other datasets or formulations. Avoid advertising a universal performance guarantee.
- The Starlette TestClient `httpx` deprecation warning does not block the functional checks, but should be revisited during dependency maintenance.

## Checks executed in review environment

- Original supplied tests: **23 passed**.
- After audit patch: **29 passed, 1 skipped**, because `streamlit` is absent in this review environment. The skipped module contains three offline UI tests; they must execute on the owner's Ubuntu where Streamlit is installed.
- Python compilation of the patched `src/`, `scripts/`, and `tests/` completed.
- Original UCI **metrics were not rerun**, and the frozen holdout result was not regenerated.

## Release blockers / next gates

1. Apply patch on owner's Ubuntu; run full pytest (expect **32** tests if Streamlit tests execute), in-process + live HTTP smoke and `scripts/accept.py`, then inspect the report. No model retraining or holdout rerun.
2. Execute `uv lock --check` and critical Ruff lint; keep `uv.lock` for the repository.
3. A clean clone on Ubuntu and genuine GitHub Actions run must pass; the workflow checks fixtures, not independent UCI accuracy.
4. Independently inspect the original XLS and real generated reports/model artifact, confirm license attribution, record authentic demo/screenshot and approve Upwork claims. If experiments change, record why and do not reuse the frozen test for selection.

**Publication status:** `LOCAL_EVIDENCE_PRESENT` pending the gates above. Do not claim `ENGINEERING_VERIFIED` or `PORTFOLIO_READY` merely from the test count.
