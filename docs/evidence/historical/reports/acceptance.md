# PhysiML Studio — local evidence ledger

- Verification run (UTC): 2026-11-22T14:31:53.454555+00:00
- Status: **LOCAL_EVIDENCE_PRESENT** (not ENGINEERING_VERIFIED / PORTFOLIO_READY)
- Evidence integrity: source ZIP/workbook, prepared CSV, split groups, model, 
  experiment reports and API fixture responses cross-checked
- OS: Linux-7.0.0-43-generic-x86_64-with-glibc2.43
- Python: 3.13.16
- Git commit: UNCOMMITTED
- Source workbook SHA256: `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`
- Independent holdout formulations: 86
- Row-weighted MAE on group-held-out rows: 4.1264 MPa
- Group all-ages interval coverage: 91.86%
- HTTP TCP smoke: ready=200, valid=200, binder-zero=422

## Runtime packages

- numpy: 2.5.5
- pandas: 2.3.3
- scikit-learn: 1.8.0
- catboost: 1.2.10
- fastapi: 0.165.0
- pydantic: 2.14.4

## Remaining explicit approvals

- [ ] Separate independent clean-clone and GitHub Actions verification
- [ ] Human inspection of group-identity scientific meaning and model/interval claims
- [ ] Owner approval of demo, source attribution, public claims and rights
- [ ] Authentic Streamlit screenshot/recording (automated functional tests are not visual review)
