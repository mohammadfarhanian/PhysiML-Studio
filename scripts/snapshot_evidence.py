"""Copy real local provenance/metrics into docs/evidence for a reviewed Git commit."""
from pathlib import Path
import shutil

REQUIRED = ("feature_checks.json", "source_ledger.md", "data_audit.json", "source_ledger.json", "group_audit.json", "split_manifest.json",
            "dev_metrics.json", "ablation.csv", "interval_report.json", "applicability.json",
            "holdout_metrics.json", "http_smoke.json", "http_live.json", "acceptance.md")


def main():
    missing = [name for name in REQUIRED if not (Path("reports") / name).is_file()]
    if missing:
        raise SystemExit("Cannot snapshot missing real-run reports: " + ", ".join(missing))
    dest = Path("docs/evidence")
    dest.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED:
        shutil.copy2(Path("reports") / name, dest / name)
    print("Evidence copied to docs/evidence/. Inspect and obtain reviewer approval BEFORE Git commit.")


if __name__ == "__main__":
    main()
