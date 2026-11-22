# PhysiML Studio

**Composition-aware concrete-strength prediction on unseen formulation groups**

> **Project status: owner-run UCI evaluation and local checks completed; independent
> review, clean-clone reproduction, CI and actual UI inspection remain pending.** This is a research demonstration, **not concrete-mix
> design software, structural certification, or a substitute for lab tests**.

## The research question

Can simple, physically motivated binder/aggregate ratios improve the prediction
of concrete compressive strength when validation excludes mixtures with the same
seven-ingredient composition (even when those observations were made at different
curing ages)? Does an ordinary random-row test overestimate performance for this
one dataset and experimental setup?

### What this project actually includes

- Original UCI workbook audit, SHA256, declared kg/m³ and age-in-days schema
- Exact formulation groups (**7 ingredient amounts, excluding age**) and
  fully disjoint fit/calibration/locked test sets
- A separately identified random-row reference; never used to select a model
- Five-fold formulation-group CV for a mean baseline, Ridge, random forest,
  and one bounded CatBoost model; same-fold raw versus engineered-ratio ablation
- Group-max absolute residual intervals with nominal 90% coverage assumption,
  measured holdout group/row coverage, fit-only applicability range warnings
- Small FastAPI `/predict` + `/health` and Streamlit explorer, shared predictor
- Tests for leakage, scientific units, invalid inputs, serialization and API parity

**Physics-aware here means descriptors and domain guards, NOT physics equations,
causal inference or physics-informed neural networks.**

## Observed results — owner's local UCI run, 22 November 2026

These values come from the owner's local output, **not an independently reproduced
or CI-certified experiment**. The evaluation was executed once on 86 held-out
exact formulation groups (183 observations); model selection used 256 fit groups,
with 86 different calibration groups. All partitions were group-disjoint.

| Measure | Local result |
| --- | ---: |
| Best development GroupKFold model | CatBoost + physically motivated descriptors |
| Development mean CV MAE | 4.345 MPa |
| Frozen group-held-out MAE, row-weighted | **4.126 MPa** |
| Frozen group-held-out RMSE | 5.587 MPa |
| Frozen group-held-out R² | 0.873 |
| CatBoost, raw features: frozen holdout MAE | 4.827 MPa |
| CatBoost, with ratios: frozen holdout MAE | 4.126 MPa |
| Empirical 90%-nominal interval width | 23.847 MPa |
| Actual row / all-ages-per-group interval coverage | 95.63% / 91.86% |
| Holdout rows triggering fit-domain warning | 12.57% |
| Random-row *reference* MAE | 3.151 MPa |

**Interpretation:** The descriptive ratio features improved the frozen
selected-family comparison by approximately 14.5% in MAE in this one split.
The random-row reference had 99 exact formulation groups overlapping its training
rows and was evaluated with a separate fitted model. **It also uses 847 training
rows versus 605 in the group-held-out model's fitting partition.** The observed
MAE difference is therefore confounded by training-set size as well as split
protocol: it is **not** a controlled causal estimate of leakage bias or proof
that ordinary splitting is always too optimistic. The intervals assume exchangeable formulation groups; neither the
nominal coverage nor the observed coverage applies to arbitrary new mixes.

For the full machine-readable evidence, see the locally generated
`reports/holdout_metrics.json`, `reports/dev_metrics.json`, and
`reports/interval_report.json`. The source workbook SHA256 reported by the
owner is `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`.
Real reports must be reviewed before they are copied into `docs/evidence/`.

## Data credit and units

I.-C. Yeh (1998), *Concrete Compressive Strength*, UCI Machine Learning
Repository, DOI [10.24432/C5PK67](https://doi.org/10.24432/C5PK67).
The [UCI source page](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
lists **CC BY 4.0**. Attribution to UCI and Yeh is required.

| Model input | Unit |
| --- | --- |
| Cement, slag, fly ash | kg/m³ of concrete mixture |
| Water, superplasticizer | kg/m³ of concrete mixture |
| Coarse and fine aggregate | kg/m³ of concrete mixture |
| Curing age | days |
| Target: concrete compressive strength | MPa |

Data is **downloaded from the original UCI ZIP** to `data/raw/`; this repository
intentionally does not redistribute the raw workbook, prepared rows or trained
`joblib` binary. Use trusted locally generated `joblib` files only.

## Quick start — Ubuntu

Install Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).
From the repository root, run the following. Network access is necessary for
packages and the public UCI dataset.

```bash
# FIRST RUN: creates uv.lock using the machine's reachable package index
uv lock
uv sync --locked
uv run pytest -q
uv run python scripts/feature_check.py

# M0: original UCI download and source/group audit
uv run python scripts/prepare.py
cat reports/group_audit.json
cat reports/split_manifest.json

# STOP AND REVIEW: repeated groups must exist; confirm exact formulation evaluation
# is meaningful BEFORE opening the locked holdout.

# M1 + M2: compare models and ratios; fit model on fit groups; calibrate on distinct groups
uv run python scripts/train.py
cat reports/dev_metrics.json
cat reports/interval_report.json

# M3: the pre-frozen, unvisited group-held-out test, ONCE after design is frozen
uv run python scripts/evaluate.py --split holdout
cat reports/holdout_metrics.json

# Tests + in-process HTTP smoke + real TCP HTTP smoke
uv run pytest -q
uv run python scripts/http_smoke.py
./scripts/verify_http.sh

# Local evidence ledger (does NOT certify release)
uv run python scripts/accept.py
```

The acceptance script also checks that the locally cached original UCI ZIP,
original workbook, prepared CSV, model selection, held-out report, calibrated
interval and HTTP outputs all refer to consistent evidence. It **does not**
retrain or re-evaluate the frozen holdout. If source data or reports were changed,
it fails instead of silently awarding a passing status.

The `tests/test_streamlit.py` suite exercises valid predictions, applicability
warnings and invalid-binder rejection with a synthetic test-only model. These
functional tests do **not** replace an authentic UI screenshot or independent
review. GitHub Actions runs these tests from a committed `uv.lock`.

**Important:** The initial source download may be blocked on some networks. If
so, manually download `concrete+compressive+strength.zip` from UCI and save it as
`data/raw/uci_concrete.zip`, then rerun `scripts/prepare.py`. Never replace the
source with silently re-rounded third-party CSV data.

`uv.lock` is generated on the owner's machine during first setup, and **must be
committed to Git** before CI can pass `uv sync --frozen`. After any change to
`pyproject.toml`, run `uv lock --check` (or `uv lock` if it needs updating). This implementation
bundle does not claim a lockfile produced from an unreachable package registry.

If the repeated-exact-formulation gate fails, the implementation explicitly
stops. The owner must approve any change in validation design in
`docs/decisions.md`; don't quietly use random test rows instead.

## Run the product locally

```bash
# Terminal 1: actual localhost HTTP
uv run uvicorn physiml.api:app --host 127.0.0.1 --port 8767
# GET http://127.0.0.1:8767/docs for interactive API docs

# Terminal 2: manual JSON request
curl -fsS http://127.0.0.1:8767/health
curl -sS -X POST -H 'Content-Type: application/json' \
    --data-binary @tests/fixtures/valid_mix.json \
    http://127.0.0.1:8767/predict

# Terminal 3: one-page research explorer
uv run streamlit run app.py
```

The example form and fixture are illustrative, **not recommendations for a real
concrete mix**. Valid inputs produce a point estimate, empirical symmetric
interval and train-domain warning; binder <= 0, negative ingredient amounts,
nonfinite values and age <= 0 are refused with HTTP 422.

## Experimental integrity

`prepare.py` writes `reports/source_ledger.md`, `reports/source_ledger.json`, `reports/data_audit.json`,
`reports/group_audit.json`, `reports/split_manifest.json`, and a SHA-checked
`data/prepared.csv`. The fit/calibration/test groups never overlap. Preparation
requires >=10 repeated formulations and >=30 rows among such groups as a
**pragmatic minimum evidence gate, not a theoretical statistical guarantee**.

`train.py` chooses model+features using grouped CV on **fit groups only**,
then calibrates using a distinct group partition. Calibration uses one
**maximum absolute residual per formulation**, then takes a finite-sample
90% quantile over independent groups. Intervals may be conservative; future
coverage depends on group exchangeability. They are **not valid for arbitrary
out-of-domain mixtures**. The fit-only min/max warning detects descriptive
feature shift but is not a safety condition.

`evaluate.py` opens the locked holdout only by explicit command and refuses to
overwrite an existing run without `--force`. A different random-row reference
uses a separate model and reports the exact formulation overlap count.
The result of any one particular split is not a universal generalization claim.

## Demo quality checklist

Launch `uv run streamlit run app.py` from the repository root with the locally
trained model present. Confirm: a valid mixture produces an MPa estimate,
interval and limitation; changing age beyond the training range displays a
warning; setting cement, slag and fly ash all to zero displays an invalid-input
message. Also confirm the grouped-development ablation table and measured
holdout evidence are presented accurately. Capture only **authentic** screenshots
from the running application (not synthetic or AI-generated screenshots).

## Review and Git publication

1. Execute the full local run, look for adverse metrics and inspect the
   Streamlit page. Do not alter metrics to make the portfolio look stronger.
2. Run genuine CI and independent fresh-clone reproduction. CI fixture tests
   **do not** certify real UCI results. Send `docs/REVIEW_CHECKLIST.md` and
   the actual reports to a reviewer.
3. Only **after review**, `uv run python scripts/snapshot_evidence.py` makes
   `docs/evidence/` with the real source/metric/HTTP reports suitable for Git.
   Review its contents and attribution before committing.
4. Commit the code, generated `uv.lock`, validated evidence and concise case
   study. Add real demo screenshots/video and publication approval before calling
   it `PORTFOLIO_READY`.

**Review statuses** are `NOT_STARTED`, `IMPLEMENTED`, `VERIFIED`, `QUALIFIED`,
`BLOCKED`, `DEFERRED_APPROVED`, or `N/A` with evidence/reason. See
`docs/scientific_charter.md`, `docs/model_card.md`, `docs/decisions.md` and
`docs/REVIEW_CHECKLIST.md`.

## File map

```text
src/physiml/            provenance, features, model CV, uncertainty, predictor, API
scripts/prepare.py      original-source audit and frozen group splits
scripts/train.py        fit-only group CV, calibration, saved model, ablation
scripts/evaluate.py     untouched holdout plus random reference (not for selection)
scripts/http_smoke.py   in-process FastAPI HTTP evidence
scripts/verify_http.sh  actual local TCP HTTP evidence
scripts/accept.py       evidence ledger, not release certification
scripts/snapshot_evidence.py   curated measured evidence for publication review
tests/                  synthetic protocol and API fixtures, never fake ML metrics
app.py                  Streamlit explorer with units, warnings and comparisons
docs/                   scientific charter, model card and independent checklist
```
