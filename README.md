# PhysiML Studio

**Composition-aware concrete strength prediction with group-disjoint evaluation, calibrated uncertainty, FastAPI and Streamlit.**

[![CI](https://github.com/mohammadfarhanian/PhysiML-Studio/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohammadfarhanian/PhysiML-Studio/actions/workflows/ci.yml)

PhysiML Studio investigates whether simple, physically motivated material descriptors improve concrete compressive-strength prediction on unseen exact ingredient formulations. It combines a controlled tabular ML comparison, uncertainty calibration and an interactive research explorer.

> Research demonstration only. Not a concrete mix design tool, physics simulator, structural-safety assessment or substitute for laboratory testing.

## Results at a glance

The original owner-run experiment (22 November 2026) and a separate clean local clone reproduction (16 December 2026) produced the same reported metrics on the same frozen holdout. The reproduced model binary is not byte-identical; this is not independent external validation.

| Measure | Observed result |
|---|---:|
| Dataset | 1,030 observations / 428 exact formulations |
| Frozen holdout | 183 observations / 86 unseen exact formulations |
| Selected model | CatBoost + domain descriptors |
| Grouped development MAE | 4.345 MPa |
| Frozen holdout MAE | **4.126 MPa** |
| Holdout RMSE / R² | 5.587 MPa / 0.873 |
| Raw-only CatBoost holdout MAE | 4.827 MPa |
| Relative holdout MAE reduction | 14.5% on this split |
| Nominal interval / observed row coverage | 90% / 95.63% |
| Observed all-ages group coverage | 91.86% |
| Mean interval width | 23.847 MPa |

![Observed versus predicted concrete strength on the frozen holdout](docs/figures/historical/01_observed_predicted.png)

### Why formulation-aware evaluation?

A composition can appear at several curing ages. Random row splitting can therefore share exact ingredient formulations between training and testing. This project groups rows by all seven original ingredient quantities, excluding age, then separates fitting, calibration and holdout groups. Exact numeric equality is not verified physical batch identity.

| Partition | Rows | Groups |
|---|---:|---:|
| Fit | 605 | 256 |
| Calibration | 242 | 86 |
| Holdout | 183 | 86 |

Five common GroupKFold splits compare a mean baseline and raw/augmented Ridge, Random Forest and CatBoost. The three added descriptors are binder mass, water-to-binder ratio and aggregate-to-binder ratio. Selection uses fit groups only; calibration and holdout do not guide model selection.

![Grouped development comparison](docs/figures/historical/03_grouped_development.png)

The separate random-row reference (3.151 MPa MAE) shares 99 exact formulations between training and test and fits 847 instead of 605 rows. Training size and overlap are confounded: the difference is **not** a controlled estimate of leakage bias.

## Uncertainty and application

Each calibration group contributes its maximum absolute residual. The finite-sample group quantile produces a fixed symmetric interval (half-width 11.923 MPa). Fit-only feature limits flag inputs outside observed ranges. Neither an in-range result nor an interval is a safety guarantee.

![All 183 holdout observations and calibrated intervals](docs/figures/historical/04_prediction_intervals.png)

The Streamlit explorer uses the same validated predictor as FastAPI. It reports strength in MPa, an empirical interval and applicability status. The example is illustrative, not a practical mix recommendation.

![Actual Streamlit prediction with the original model](docs/images/01_valid_prediction.png)

[Outside-range warning](docs/images/02_applicability_warning.png) · [Verified model comparison](docs/images/03_model_comparison.png) · [Residual diagnostics](docs/figures/historical/02_residuals.png) · [Permutation importance](docs/figures/historical/05_feature_importance.png)

## Architecture

```mermaid
flowchart TD
  A[UCI source ZIP and workbook audit] --> B[Exact formulation grouping and frozen split]
  B --> C[Fit: grouped CV and selected estimator]
  B --> D[Separate calibration groups]
  C --> D
  C --> E[Trusted model artifact and fit-only bounds]
  D --> E
  B --> F[Frozen holdout evaluation]
  E --> F
  F --> G[Checksummed reports and figures]
  H[FastAPI] --> I[Shared input contract]
  J[Streamlit] --> I
  I --> K[Validated predictor]
  E --> K
  K --> L[MPa estimate, interval and range flag]
  G --> J
```

## Run locally

Use a **fresh clone** with Python 3.13.16 and uv 0.13.4 (the verified reproduction environment). Package installation and initial data download require network access or a suitable local cache. The committed lockfile is used directly.

```bash
uv lock --check
uv sync --locked --python 3.13.16
uv run --locked python -m pytest -q
uv run --locked python scripts/feature_check.py
uv run --locked python scripts/prepare.py
uv run --locked python scripts/train.py
uv run --locked python scripts/evaluate.py --split holdout
uv run --locked python scripts/http_smoke.py
bash scripts/verify_http.sh
uv run --locked python scripts/accept.py
```

If the original download is blocked, obtain the source ZIP from UCI and place it at `data/raw/uci_concrete.zip` before preparation. Review the data/group audit before training. Do not silently substitute a third-party CSV. Generated evidence is protected against overwrites; use a separate clean clone for another experiment, not deletion or a force flag. A new run repeats the previously examined protocol, rather than creating a new independent test.

Start the services in separate terminals from the repository root:

```bash
uv run --locked uvicorn physiml.api:app --host 127.0.0.1 --port 8767
```

```bash
curl -fsS http://127.0.0.1:8767/ready
curl -fsS -X POST -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/valid_mix.json http://127.0.0.1:8767/predict
uv run --locked streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

API documentation: `http://127.0.0.1:8767/docs`. `/health` is liveness; `/ready` returns 503 when the verified model is unavailable. Invalid mixtures return 422 and serving failures return 503. Only load trusted locally generated Joblib artifacts; a checksum is not a deserialization sandbox.

## Evidence and quality

- 185 passing automated tests in the final local quality gate, including model integrity, input validation, uncertainty, API and Streamlit tests; one existing Starlette TestClient deprecation warning.
- Clean local clone reproduction with locked packages, exact prepared bytes and frozen split, fresh training, evaluation, ASGI and actual localhost TCP checks.
- Original scientific reports and distinct reproduction reports are retained with checksum manifests. CI tests fixtures and committed evidence, not fresh full UCI model training on every push.

```bash
uv run --locked ruff check src scripts tests app.py
uv run --locked ruff format --check src scripts tests app.py
uv run --locked python scripts/verify_historical.py
uv run --locked python scripts/verify_reproduction.py
uv run --locked python -m scripts.generate_figures --verify-only
uv run --locked python scripts/verify_demo_assets.py
```

[Methodology](docs/methodology.md) · [Model card](docs/model_card.md) · [Case study](docs/case_study.md) · [Verification and publication review](docs/release_verification.md) · [Historical evidence](docs/evidence/historical/manifest.json) · [Reproduction evidence](docs/evidence/reproduction-d1/manifest.json)

## Limitations and attribution

The study uses one small observational dataset and one frozen group split. Similar but nonidentical compositions can occur across groups. The model's errors are larger on the observed high-strength subset. A fixed interval can have a negative lower bound; group coverage depends on comparable, exchangeable groups. Feature importance is descriptive, not causal. No structural, commercial, production-deployment or external-validation claim is made.

Dataset: Yeh, I. (1998), *Concrete Compressive Strength* [Dataset], UCI Machine Learning Repository, [DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67). The [official UCI listing](https://archive.ics.uci.edu/dataset/165/concrete%20compressive%20strength) identifies the creator I-Cheng Yeh and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived descriptors, predictions, reports and plots were produced by this project. Ingredient amounts are kg/m³ of mixture, age is days, and strength is MPa. Raw workbook, prepared rows and model binaries are not distributed in Git. Dataset licensing does not grant a source-code license for this repository; third-party packages retain their respective licenses.
