# PhysiML Studio — revised 7-day implementation plan

**Project:** #10 — Physics-Aware Engineering Prediction and Uncertainty  
**Revision:** v3, 2026-11-21 — ModelRescue maturity handoff incorporated; scope and real-evidence gates added.
**Status:** PLAN / NOT_STARTED. No new tests, empirical metrics, CI, videos, or owner approvals are claimed in this V3 update.
**Time assumption:** 7 focused days, usually 7–9 hours/day **for this project**; original spec estimates 55–90 builder-hours.  
**Source:** `10_PHYSIML_PROJECT_SPEC.md` in team's detailed project ZIP.

**Quality reference:** `UPWORK_PROJECT_MATURITY_AND_SPEC_UPGRADE_HANDOFF(1).md` (ModelRescue 2026-11-21); project identity and technical content remain grounded in the original team spec and V2.

**Important:** V3 tightens the specification, not the implementation. Proposals, test commands and evidence paths below must be created and executed in the project chat.

## 1. Research question and a credible demo

**Research question:** Can simple material-composition ratios improve prediction of concrete compressive strength when evaluated on **unseen formulations**, not merely randomly selected rows from the same mixture family?

**Product:** A reproducible scientific regression comparison on the public [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength): source/units audit; grouped holdout; ridge, random forest and one CatBoost candidate; physical-ratio ablation; empirical uncertainty intervals; out-of-domain flags; small research prediction API and one Streamlit explorer.

**2-minute proof:** explain repeated formulations -> compare naive random split and group-held-out results (without generalizing from one draw) -> show feature ablation -> enter cement/water/aggregate/age with units -> show MPa estimate, empirical interval and applicability warning -> reject zero binder.

**Honesty/safety rules:**

- This is research support, **not** validated concrete mix design or structural strength certification.
- Dataset has 1,030 rows in the team's source spec; verify downloaded rows/column units instead of assuming. DOI 10.24432/C5PK67 and stated CC BY 4.0 license must be checked at download time.
- “Physics-aware” means **physically motivated descriptors and guarded domain constraints**, **not** solved physics equations, causal inference or a PINN. Never claim physical consistency beyond actual checks.
- Experimental strength labels are observed for the dataset's mixes and curing ages; predictions for new mixtures are extrapolation with possible failure.
- Repeated composition at different curing ages needs group-aware validation; user-entered units must match the source (kg/m³ ingredients, days curing, MPa output).
- Uncertainty coverage under formulation shift is not guaranteed by empirical/calibration methods; show observed coverage and caveats.

## 1A. MMD contract, full-scope differences and approval

**Buyer-facing promise (MMD):** Compare ordinary tabular regressors with transparently engineered concrete-mixture descriptors under a held-out formulation-group protocol, then serve an illustrative MPa estimate with empirical uncertainty and a simple applicability warning. It is **not** structural certification or laboratory confirmation.

**Three non-negotiable visible workflows:**
1. **Reproduce a scientific comparison:** Show the dataset/units, group key excluding age, random-reference vs group-held-out protocol, ridge/forest/CatBoost comparisons and same-fold raw-versus-ratio ablation.
2. **Evaluate limitations:** Show actual MAE/RMSE, held-out group counts, interval width/coverage and how applicability warnings are determined from training data; report negative results.
3. **Predict and reject:** Enter one realistic mixture with units and receive an MPa estimate/interval/warning; reject zero binder, nonfinite/negative ingredient inputs and invalid age via real API.

| Original blueprint / V2 feature | MMD decision for V3 | Deferred or qualification | Approval needed? |
|---|---|---|---|
| Source, formulation-group + random-reference protocol | **Required** | Exact repeats may be rare; do not pretend near-neighbor groups prove batch identity | No |
| Linear, forest and boosting comparisons | **Required**: mean + ridge + forest + one CatBoost candidate | Neural nets / deep optimization deferred | No |
| Raw and domain-descriptor ablation | **Required** on identical folds | No claims of first-principles physics or guaranteed gain | No |
| Empirical intervals & applicability | **Required** with actual coverage and training-only bounds | No safety-certified uncertainty under extrapolation | No |
| Scientific input form + prediction API | **Required** | Bulk, second external dataset, production engineering tools deferred | No |
| Domain flags / structural fitness | **Flag only**; no structural-use recommendation | If data constraints defeat grouped evaluation, stop and re-scope with owner | **Yes if primary evaluation must change** |

**Owner decision ledger:** record all scope exceptions in `docs/decisions.md`; no silent approval of weakened formulation evaluation. Engineering completion can precede authentic video, rights review and publication.

## 2. Simple scientific software design

```text
verified source -> data/units audit -> exact formulation grouping
                                         |
                           grouped split + random reference split
                                         |
                       raw/ratio features -> ridge/forest/CatBoost
                                         |
                   group-held-out metrics + uncertainty + AD warning
                                         |
                            saved model -> FastAPI + Streamlit
```

```text
physiml-studio/
  README.md  pyproject.toml  uv.lock  AGENTS.md
  src/physiml/
    data.py           # load, unit/schema checks, formulation keys, splits
    features.py       # pure guarded ratios: binder, water/binder, aggregates
    modeling.py       # training, ablation, group CV and comparisons
    uncertainty.py    # residual intervals and training-only AD limits
    predictor.py      # ONE StrengthPredictor: persisted artifact + predict()
    api.py            # input schema, /predict, /health
  app.py              # Streamlit unit-labeled composition form and results
  scripts/prepare.py  scripts/train.py  scripts/evaluate.py
  tests/test_units.py  tests/test_groups.py  tests/test_api.py
  reports/            # real split manifests, results and charts
  docs/scientific_charter.md  docs/model_card.md  docs/decisions.md
```

Plain functions for data and features. `StrengthPredictor` is the only necessary stateful object; it holds trained pipeline, feature spec, legal bounds and model version. **No** generic `MaterialFactory`, deep scientific-domain inheritance hierarchy, feature-store abstraction, model registry server, database, GPU training service or optimization backend. Use Python/pandas, scikit-learn, CatBoost, NumPy, FastAPI/Pydantic, Streamlit, pytest, Plotly. Optional Docker; keep no external infrastructure.

**API:** `POST /predict` with named fields and units implied by explicit field names; `GET /health` for artifact readiness. A second `POST /batch` only if demonstrated in the case study, not a default requirement. The Streamlit screen uses the saved model and same validation logic, not a second prediction implementation.

## 3. Experimental contract to freeze before coding

**Data:** Seven ingredient amounts (cement, blast-furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate) in kg/m³ plus age in days. Target: compressive strength in MPa. Verify exact column labels and physical ranges. Do not silently convert field units or infer the source describes any random concrete mix.

**Grouping:** exact composition group built from all seven ingredient values **excluding age**; be explicit about float precision and exact repeats. If nearly all groups are unique, say so: exact grouping still tests real duplicated formulations but gives limited additional protection; near-neighbor grouping is a *sensitivity analysis*, never falsely labeled known batch identity.

**Primary evaluation:** use a held-out set of unseen exact formulation groups; use `GroupKFold` on development groups where feasible. Freeze group manifest, group counts and metrics definition. Report a random-split reference experiment using the same dataset and approximately comparable train/test size, but don't use the random result to choose the group-held-out model.

**Models:** train-only mean, ridge, random forest, and one bounded CatBoost candidate. Focus on two feature choices: raw 8 variables vs raw variables **plus** guarded physical descriptors. No neural network needed for a one-week project.

**Descriptors:** binder mass = cement + slag + fly ash, water-to-binder ratio, aggregate-to-binder ratio, optionally age transform. Ratios with binder <= 0 are undefined: reject, don't silently replace with zero. Compare raw and augmented features on exactly the same development groups; quantify measured difference and show negative results if needed.

**Uncertainty:** simple split-calibrated absolute residual interval on development/calibration groups. Record coverage, width, group counts, method assumptions; don't call these guaranteed 95% intervals for arbitrary new formulations.

**Applicability domain (AD):** use training-only observed bounds for age/ingredient values and one transparent optional distance score; `warning` for out-of-training-domain requests, `no_prediction` for physically invalid data (negative mass, age <= 0, binder <= 0). The range flag is **not** a validated safety rule.

## 3A. Risk register and small safeguards

| Risk | Concrete failure input or condition | Required behavior / verification |
|---|---|---|
| Same formulation in training and holdout | Repeated 7-ingredient vector at different ages | Exact key **excludes age**; assert zero train/calibration/test group overlap |
| Undefined material ratios | Binder = 0; ingredient nonfinite, negative; age = 0 | Reject before feature calculation, not set ratio to 0 or NaN |
| Unit confusion | Mixture quantity in kg instead of kg/m³ or age in hours instead of days | Explicit field names and unit table; reject nonnumerics/invalid ranges; do not claim unit conversion from ambiguous data |
| Misleading uncertainty | Group shift causes poor empirical coverage | Report actual interval coverage/width; distinguish in-domain vs OOD; do not promise 95% on arbitrary mixes |
| Overstated scientific safety | Extreme mixture or strength prediction shown as certified design value | In-range warning policy/training-only limits; prominent **research-only** statement in UI/API/case study |

**Data contract:** UCI concrete dataset version/hash and units; seven kg/m³ ingredient features, age in days, strength in MPa; exact formulation-group manifest using all seven ingredient values (not age); feature engineering fitted on train only; untouched held-out groups.

## 4. Seven-day research and build schedule

### Day 1 — Define scientific claims and audit UCI source (~7–8 h)
- [ ] Obtain exact UCI source, license and schema; record URL, DOI, units, row count and checksum.
- [ ] Profile missing values, duplicate records, negative/outlandish ingredients, curing ages and target range.
- [ ] Create one-page scientific charter: question, hypothesis, permitted use, prohibited use and limitations.
- [ ] Write unit/schema tests for negative inputs, missing fields, nonfinite values, binder zero and age <= 0.
- [ ] Create only data audit code today; skip UI/API until scientific validity is established.

**Evidence:** source ledger, units table, counts, invalid-input tests and first commit.

### Day 2 — Formulation groups and reference baselines (~7–8 h)
- [ ] Build exact formulation keys from seven ingredient amounts **excluding age**; count unique and repeated groups.
- [ ] Freeze group train/development/test partition manifest. Assert no group overlaps.
- [ ] Freeze random-split *reference* protocol and explain why it may be overoptimistic.
- [ ] Train mean, ridge and random forest on legal development training only; group-aware CV where sample size permits.
- [ ] Check split reproducibility and report sample and group counts.

**Evidence:** split manifest, zero overlap test, baseline metrics on **development only**.

### Day 3 — Ratios and controlled ablation (~7–8 h)
- [ ] Implement binder, water/binder, aggregate/binder with explicit units, finite checks and no divide-by-zero.
- [ ] Test known hand-calculated compositions and bad inputs.
- [ ] Run `raw` vs `raw + ratios` ablation using identical group splits and same model family.
- [ ] Save the actual delta and note whether it helps, hurts or is indistinguishable.
- [ ] Avoid feature-engineering frameworks or dozens of speculative feature combinations.

**Evidence:** ratio definitions, tests and reproducible side-by-side results.

### Day 4 — Choose the smallest adequate model (~7–8 h)
- [ ] Train one CatBoost variant under the **same** group CV as ridge/forest.
- [ ] Select based on group development performance and interpretability, not final holdout.
- [ ] Save the chosen preprocessing+model artifact and metadata. Test serialize -> load -> score parity.
- [ ] Produce one feature interpretation chart, with correlated-input caveats.
- [ ] Document why any more complex model is not justified.

**Evidence:** model choice record, real development metrics and one explanation plot.

### Day 5 — Quantify uncertainty and refusal behavior (~7–9 h)
- [ ] Form calibration groups disjoint from fit and final test, or use honest group-aware residual calibration scheme.
- [ ] Estimate empirical interval; measure development coverage/width and limitations.
- [ ] Fit simple training-only AD bounds; decide `warning` vs `no_prediction` behavior.
- [ ] Test impossible/negative mix, zero binder, unsupported age and extreme ratio case.
- [ ] Explicitly record interval confidence level and what distribution shift invalidates it.

**Evidence:** interval and AD policy plus negative tests; no claim of certified strength.

### Day 6 — Research-facing API and one explorer (~8–9 h)
- [ ] Create `StrengthPredictor` wrapper around the same saved pipeline validated in experiments.
- [ ] Implement only `/predict` and `/health` with explicit units and invalid mix rejection.
- [ ] Single Streamlit page: ingredient/age inputs, predicted MPa with uncertainty and AD warning, plus one chart comparing split/feature ablation.
- [ ] Document exact user input assumptions; add Docker or copy/paste reproducible launch steps.
- [ ] Test CLI model and API output parity; remove unused module layers.

**Evidence:** real valid request, invalid request and genuine screenshot/demo.

### Day 7 — Locked group test and engineering review (~8–9 h)
- [ ] Open final untouched formulation-held-out groups once with frozen model and report MAE/RMSE/R² (where meaningful) and group counts.
- [ ] Report interval coverage/width, AD-flag frequency and raw-versus-ratio ablation from legal evaluation.
- [ ] Compare random reference to group-held-out findings without presenting one draw as universal proof.
- [ ] Fresh-clone reproduction: fetch source -> prepare -> train -> evaluate -> serve -> test.
- [ ] Write a concise scientific case-study/model-card draft and a 90–120 s real-demo script; video/publication follows at the four-project portfolio pass.
- [ ] Scientific audit: check units, no unsupported physical claims and no safety certification implication.

**Evidence:** measured results, clean setup, negative tests and figures; engineering gate fails if scientifically invalid.

## 4A. Four milestones mapped to the seven days

| Milestone / timing | Working slice | Exit evidence / gate |
|---|---|---|
| **M0 — Scientific contract (Days 1–2)** | Source/units audit, formulation keys and group-disjoint split | Dataset checksum, group count/overlap test, reference baselines; G0/G1 |
| **M1 — Controlled ML study (Days 3–4)** | Raw vs engineered ratios, same group folds, model comparison | Hand-calculated ratios, ablation table, artifact score parity; G2 |
| **M2 — Reliability & demo (Days 5–6)** | Empirical interval, train-only applicability, validated API and explorer | Group-calibration/negative tests, actual HTTP valid/422 and one real explorer output; G3/G4 |
| **M3 — Independent evidence (Day 7)** | Frozen group-held-out results, clean environment, CI where feasible, case study | MAE/RMSE/group counts, coverage/width, logs and explicit limitations; G5/G6 |

Do not add a neural net, multiple scientific frameworks or microservices to make it look complex.

## 5. Acceptance matrix: requirements → actual tests → evidence

All statuses start `NOT_STARTED`; they are planned checks until execution logs exist.

| ID | Requirement / claim | Acceptance check to implement/run | Evidence artifact | Status | Owner |
|---|---|---|---|---|---|
| P-01 | Public data provenance & units | Verify version/license/hash, ingredient units, row counts/duplicate groups | `reports/source_ledger.md`, `reports/data_audit.json` | NOT_STARTED | Builder |
| P-02 | Formulation-group holdout | `uv run pytest -q tests/test_groups.py`; group key omits age, no group in both train/test | `reports/split_manifest.json`, `reports/group_audit.json` | NOT_STARTED | Builder |
| P-03 | Valid ratios and input guards | `uv run pytest -q tests/test_features.py`; hand-computed binder & ratios, zero binder/nonfinite/age<=0 rejection | `reports/feature_checks.json` | NOT_STARTED | Builder |
| P-04 | Fair model/ablation comparison | `uv run python scripts/train.py`; same group folds & target for ridge/forest/CatBoost; raw vs augmented | `reports/dev_metrics.json`, `reports/ablation.csv` | NOT_STARTED | Builder |
| P-05 | Honest empirical intervals/AD | Separate calibration groups or documented grouped calibration; coverage/width and train-only range flag tests | `reports/interval_report.json`, `reports/applicability.json` | NOT_STARTED | Builder |
| P-06 | Loaded model & API correctness | `uv run pytest -q tests/test_api.py`; localhost `/health`, `/predict` with valid/invalid mix, serialize/score parity | `reports/http_smoke.json` | NOT_STARTED | Builder |
| P-07 | Scientific explorer/claims | One real Streamlit prediction, explicit units and non-certification caution; screenshots authentic | `reports/demo_checklist.md`, `docs/model_card.md` | NOT_STARTED | Builder + owner |
| P-08 | Frozen grouped test results | `uv run python scripts/evaluate.py --split holdout`; MAE, RMSE, group counts, interval coverage/width and AD flags | `reports/holdout_metrics.json`, `reports/ablation.csv` | NOT_STARTED | Builder |
| P-09 | Clean environment / CI evidence | `uv sync --frozen`, full pytest, fresh data→train→eval→serve; actual CI URL/log | `reports/acceptance.md`, CI log URL | NOT_STARTED | Builder + owner |
| P-10 | Owner acceptance and publication | Review scientific claims, scope choices, attribution, rights and actual video before public posting | `docs/decisions.md`, `reports/acceptance.md` | NOT_STARTED | Owner |

**Critical fixtures:** two rows with identical composition but different age must share group; mix with known binder calculation; zero binder/negative/nonfinite input refused; unsupported training-age flag; invalid JSON gives 4xx; same input through model object and API matches. No structural-use simulation or fictitious strength measurements.

**Runbook to make real by M3:**

```bash
uv sync --frozen
uv run pytest -q
uv run python scripts/train.py
uv run python scripts/evaluate.py --split holdout
uv run uvicorn physiml.api:app --host 127.0.0.1 --port 8767
# Separate terminal: use complete documented fixture
curl -fsS http://127.0.0.1:8767/health
curl -sS -o /tmp/physiml-response.json -w '%{http_code}\n' -X POST \
  -H 'Content-Type: application/json' --data-binary @tests/fixtures/valid_mix.json \
  http://127.0.0.1:8767/predict
```

Record original data provenance and group split; no metric is an achieved result until a frozen run produces it. A CI fixture-only run is useful but is **not** independent proof of scientific accuracy on the source data.

**Stop-ship:** train/test group overlap, ratios based on invalid binder, unit confusion, unreliable/undisclosed interval claim, structural-safety advice, unexecuted CI represented as green.

## 6. Reproducibility, independent review and release gates

**Runtime:** choose/pin a dependency set that actually works on the intended platform (not automatically ModelRescue versions); capture `uv.lock`, OS/Python/packages, UCI source hash, split/group manifest, seeds and code commit in `reports/acceptance.md`.

**One scientific+code review:** check exact ingredient units, group construction excluding age, overlap assertions, ratio mathematics, model/ablation comparison on identical folds, held-out calibration and limitations of OOD. P0 = group leakage, invalid units or structural safety implications; P1 = requested MMD workflow/uncertainty missing; P2 = optional plotting refinement. Diagnose targeted failures first and then run one full acceptance pass.

**Independent evidence:** re-run data→groups→train→evaluate→serve from clean checkout on owner Ubuntu or genuine GitHub Actions. Fixture-only CI is not proof of scientific results; preserve actual held-out model metrics and environment. Unit claims, interval coverage and OOD flags are empirical descriptions, not certified guarantees. Containers only if needed and actually tested.

**Gates:** G0 data/scope contract; G1 correct grouping, ratios and invalid input; G2 controlled grouped evaluation/interval integrity; G3 cold setup; G4 real endpoint and OOD refusal; G5 independent run artifact; G6 clear scientific case study / demo plan; G7 approvals, attribution and publication rights. Track `NOT_STARTED`, `IMPLEMENTED`, `VERIFIED`, `QUALIFIED`, `BLOCKED`, `DEFERRED_APPROVED` (with owner name/date), `N/A` with reason.

`ENGINEERING_VERIFIED` requires verified agreed MMD, with limits; `PORTFOLIO_READY` additionally needs rights, authentic recording/screenshot, approved claims and final links. No pressure to publish before all four engineering projects are ready.

## 7. Scientific case study and resume handoff

**Headline:** *Composition-aware concrete-strength prediction evaluated on unseen formulation groups.* Present actual group counts, group held-out MAE/RMSE, raw-vs-descriptor delta, interval coverage and warning policy. Cite UCI source accurately. Do not claim physically guaranteed strength, first-principles physics, or structural suitability.

**Resume placeholder:** “Evaluated [models] on [N] held-out concrete formulation groups, tested domain-informed water/binder and aggregate ratios, and served uncertainty-aware predictions through a unit-validated API with applicability warnings.” Use only actual recorded values.

## 8. New-chat handoff — PhysiML Studio after StockPilot

Upload this V3 plan and ModelRescue handoff. Start:

> Implement **PhysiML V3** according to its existing source research question and minimal architecture. Start by verifying the exact UCI source, ingredient units and formulation grouping excluding age. Confirm that a group-disjoint holdout is viable; if the data do not support it, stop and propose a documented owner-approved re-scope rather than silently switching to random split. Build in 4 evidence-based milestones, with targeted regression/ratio tests, fair same-fold ablation, empirical intervals and an actual HTTP refusal demo. Do not add a neural net, cloud stack or invented structural-safety assertions. Capture clean-install and independent proof; defer authentic portfolio video/rights until the joint final pass.
