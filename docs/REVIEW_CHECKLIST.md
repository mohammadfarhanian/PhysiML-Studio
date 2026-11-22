# Independent friend review checklist

Review the code and actual reports *after* the owner runs all local commands.
Any P0 blocks portfolio release.

## P0 — scientific validity

- [ ] Original XLS/ZIP checksum, DOI, license and ingredient units confirmed
- [ ] Group key built from all 7 composition fields, **never age**; no overlap
- [ ] Prepared CSV checksum and split manifest reproduce from clean checkout
- [ ] No holdout leakage into training, hyperparameter selection or calibration
- [ ] Zero binder, negative/nonfinite and nonpositive age truly rejected
- [ ] Clear research-only limitations, OOD warnings not safety validation

## P1 — product obligations

- [ ] Model selection compares mean/ridge/forest/CatBoost on the same group folds
- [ ] Raw vs augmented ablation records negative gains without editing results
- [ ] Group-max calibration uses separate groups; coverage + width measured on holdout
- [ ] API 200/422 and model loaded response parity; real local HTTP smoke
- [ ] Offline Streamlit AppTest regression tests pass with synthetic test-only model
- [ ] Streamlit explorer opens with the **real** local model and shows warnings correctly
- [ ] Acceptance verifies source/model/split/interval/HTTP consistency; stale reports rejected
- [ ] Full local CI/pytest, actual UCI run, fresh checkout + pinned lockfile

## P2 — release/presentation

- [ ] Concise README/demo walkthrough and 90–120s authentic demo recorded
- [ ] UCI attribution appears on repo, model card, demo and Upwork description
- [ ] Real metric numbers verified from reports; no overclaim of physics or 90% OOD guarantee
- [ ] GitHub URL, commit, CI run URL, owner scope approval are documented
