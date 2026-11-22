# Owner decisions, evidence status, and exceptions

- 2026-11-22: V3 agreed implementation scope remains the reference. No reduction to random-split-only evaluation was approved.
- 2026-11-22: Owner's local UCI preparation reported 1,030 rows, 428 exact numeric formulation groups, 182 repeated groups (784 rows), and zero formulation-group overlap among fit/calibration/holdout.
- 2026-11-22: Owner's **one-time** frozen group-held-out evaluation reported CatBoost with physically motivated descriptors, 4.126 MPa row-weighted MAE on 183 test observations from 86 previously unseen groups, and 91.86% all-ages-per-group interval coverage. Experimental source checksum is recorded in `docs/model_card.md`. Treat these as **local evidence**, not independent verification.
- 2026-11-22: After repair of the localhost HTTP verification and test import, the owner reported **23 passing tests** and actual localhost TCP statuses 200/200/422 for health/valid/invalid-binder requests. `reports/acceptance.md` correctly remains `LOCAL_EVIDENCE_PRESENT`.
- **Still blocked for portfolio publication:** manual Streamlit demo, independent clean-clone/CI verification, independent scientific and code review, genuine screenshots or recording, and explicit owner approval of rights, source attribution and public statements.
- Original source rows and model `joblib` binary remain out of Git by default. Locally observed metrics may be copied to `docs/evidence/` **only after review** using the evidence snapshot script.
- No authorization to publish structural-design claims, fabricated empirical metrics, unreviewed screenshots, or owner approvals that have not occurred.
- This is an evaluation of exact numeric formulation identity, **not** proof of common production batches or a guarantee of 90% uncertainty coverage under distribution shift.
