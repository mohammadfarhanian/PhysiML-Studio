# Working rules for PhysiML Studio

- Preserve the exact formulation-group split and historical evidence. Never tune from holdout or calibration labels, substitute a random-row primary benchmark, or silently overwrite reports.
- Keep one shared predictor and inference contract; maintain research-only scope and actual measured evidence. Negative results must be retained.
- Verify trusted model bytes before deserialization. Never load arbitrary Joblib artifacts.
- Use the committed lockfile, Ruff and regression suite; keep raw data, binaries and temporary reports out of Git.
- Follow [methodology](docs/methodology.md) and [model card](docs/model_card.md). No structural certification, physics-simulator or generalization guarantees.
- Do not change visibility or source-code licensing without owner approval.
