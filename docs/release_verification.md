# Verification and publication review

## Recorded evidence

| Gate | Recorded result |
|---|---|
| Original source/model and evidence recovery | Original 21-file inventory unchanged after cleanup |
| Original scientific replay | Split, calibration, holdout and canonical API output matched |
| Clean local clone (16 December 2026, revision `1506d75`) | Locked Python 3.13.16 / uv 0.13.4; 181 tests; full training, evaluation, HTTP and receipt checks passed |
| Reproduction metrics | Historical holdout, ablation and random-reference results matched; different model binary |
| Final technical and figure gate | 185 automated tests passed; Ruff lint and formatting passed (43 Python files at figure stage); one existing Starlette TestClient deprecation warning |
| Historical and reproduction snapshots | 15 original reports and 19 reproduction reports with verified checksums |
| Scientific figures | Five generated from actual historical evidence or read-only model replay; visually inspected |
| Application demo | Three owner-supplied actual Streamlit screenshots, visually inspected |
| Final remote CI | See [actual workflow runs](https://github.com/mohammadfarhanian/PhysiML-Studio/actions/workflows/ci.yml); local passes alone do not establish remote success |

Historical report copies preserve original timestamps, environment metadata and earlier approval status. They are historical records, not current release assertions. The December reproduction snapshot is distinct and tied to the exact source revision used for that run. Original acceptance records predate the initial commit, so the recorded historical Git revision is `UNCOMMITTED`; the historical manifest explicitly distinguishes the later audited source revision. Original HTML feature-importance output remains in the owner's external backup; the measured CSV and regenerated plot are curated here. No historical metric was replaced.

## Publication scope

The [official UCI listing](https://archive.ics.uci.edu/dataset/165/concrete%20compressive%20strength) was checked on 16 December 2026: I-Cheng Yeh, 1998 citation year, DOI 10.24432/C5PK67, CC BY 4.0. Credit and a license link accompany the derived results; the repository does not redistribute raw source data, prepared rows or trained Joblib files. Third-party dependencies retain their own licenses; this project's source-code ownership and licensing are separate. No source-code license or visibility change is authorized by this verification.

The submitted screenshots show the running app and no obvious personal desktop details. Their exact capture commit was not logged; the screenshots show model version and matching historical checksum prefix. Original PNG bytes are retained. The first two omit the app title because of scrolling; the content is genuine. No video, deployment or engineering certification is claimed.

Before any public release, the owner must review repository history as well as current files for personal paths, credentials, rights and third-party material, confirm authority to publish the source code, and explicitly approve visibility/license decisions. Automated secret-pattern scanning is not a comprehensive rights or security audit. Independent scientific peer review remains outstanding. Docker and production operations are outside the demonstrated scope.

## Historical development notes

The original plan, draft case study, technical audit, decision ledger, review checklist and charter remain available in Git at `d541bc5c5a3cfff4089f66df6667a6a41434fce7`. Their relevant scientific constraints are consolidated into the current methodology/model card. The original Git history is not rewritten. Prior review statuses describe their own time, not the current release.

**Recommendation:** technically suitable for a private portfolio review once the final release commit passes CI. Public publication and engineering/production approval are not established by this report.
