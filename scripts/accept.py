"""Cross-check local scientific evidence; never award portfolio publication approval.

This intentionally does NOT re-evaluate or optimize the frozen holdout.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from physiml.artifacts import (
    HISTORICAL_MANIFEST,
    RUN_MANIFEST,
    read_manifest,
    read_verified_bytes,
    verify_experiment_files,
)
from physiml.data import (
    assert_split_disjoint,
    formulation_keys,
    load_prepared,
    read_source,
    sha256,
)
from physiml.experiment import require_fresh_outputs
from physiml.predictor import StrengthPredictor
from physiml.receipts import BOUND_REPORTS, verified_local_report

REQUIRED = (
    "feature_checks.json",
    "source_ledger.md",
    "source_ledger.json",
    "data_audit.json",
    "group_audit.json",
    "split_manifest.json",
    "dev_metrics.json",
    "interval_report.json",
    "applicability.json",
    "holdout_metrics.json",
    "http_smoke.json",
    "http_live.json",
)


def check_same(label: str, actual, expected) -> None:
    if actual != expected:
        raise ValueError(f"Evidence mismatch: {label}: {actual!r} != {expected!r}")


def check_close(label: str, actual: float, expected: float) -> None:
    if not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-10, atol=1e-10):
        raise ValueError(f"Evidence mismatch: {label}: {actual!r} != {expected!r}")


def verify_metadata(
    manifest: dict,
    source_audit: dict,
    group_audit: dict,
    dev: dict,
    interval: dict,
    app: dict,
    hold: dict,
    payload: dict,
    actual_counts: dict[str, dict[str, int]],
) -> None:
    """Reject internally inconsistent, mixed-run or stale evidence metadata."""
    digest = manifest["source_workbook_sha256"]
    check_same("source workbook vs ledger", source_audit["workbook_sha256"], digest)
    check_same("source workbook vs model", payload["metadata"]["source_workbook_sha256"], digest)
    check_same("source workbook vs holdout", hold["source_workbook_sha256"], digest)
    check_same("actual groups/rows vs manifest", manifest["counts"], actual_counts)
    check_same(
        "group_audit exact-group count",
        group_audit["exact_formulation_groups"],
        sum(c["groups"] for c in actual_counts.values()),
    )
    check_same("group_audit overlap", group_audit["split_group_overlap"], 0)
    check_same("manifest overlap", manifest["group_overlap"], 0)

    selected = payload["metadata"]["chosen_model"]
    augmented = bool(payload["augmented"])
    check_same("model metadata feature mode", payload["metadata"]["chosen_augmented"], augmented)
    check_same("model vs CV selected family", dev["best"]["model"], selected)
    check_same("model vs CV selected feature mode", dev["best"]["augmented"], augmented)
    check_same("model vs holdout selected family", hold["selected_model"], selected)
    check_same("model vs holdout selected feature mode", hold["selected_augmented"], augmented)
    check_same("fit groups vs CV", dev["fit_groups"], actual_counts["fit"]["groups"])
    check_same("fit rows vs CV", dev["fit_rows"], actual_counts["fit"]["rows"])
    check_same(
        "fit groups vs model", payload["metadata"]["fit_groups"], actual_counts["fit"]["groups"]
    )
    check_same(
        "calibration groups vs model",
        payload["metadata"]["calibration_groups"],
        actual_counts["calibration"]["groups"],
    )

    observed = hold["group_holdout"]
    for part, value in (
        ("fit", "fit_groups"),
        ("calibration", "calibration_groups"),
        ("holdout", "test_groups"),
    ):
        check_same(f"holdout reported {value}", observed[value], actual_counts[part]["groups"])
    check_same("holdout reported rows", observed["test_rows"], actual_counts["holdout"]["rows"])
    check_same(
        "holdout interval rows", observed["interval"]["rows"], actual_counts["holdout"]["rows"]
    )
    check_same(
        "holdout interval groups",
        observed["interval"]["groups"],
        actual_counts["holdout"]["groups"],
    )
    check_same(
        "calibration interval groups",
        interval["calibration_groups"],
        actual_counts["calibration"]["groups"],
    )
    check_close("calibration quantile vs saved model", interval["quantile_mpa"], payload["q_mpa"])
    check_close(
        "holdout interval width",
        observed["interval"]["mean_interval_width_mpa"],
        2 * float(payload["q_mpa"]),
    )
    check_same(
        "training-domain bounds vs model",
        app["training_only_bounds"],
        {k: list(v) for k, v in payload["bounds"].items()},
    )
    selected_ablation = hold["selected_family_holdout_ablation"][
        "augmented" if augmented else "raw"
    ]
    for key in ("mae_mpa", "rmse_mpa", "r2"):
        check_close(
            f"holdout vs selected-family ablation {key}", observed[key], selected_ablation[key]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Create a new acceptance ledger; never overwrite",
    )
    args = parser.parse_args()
    root = Path.cwd()
    report = Path("reports")
    if args.write_report:
        require_fresh_outputs(root, ("reports/acceptance.md",))
    expected = verify_experiment_files(root)
    if not (root / RUN_MANIFEST).exists():
        historical = read_manifest(root / HISTORICAL_MANIFEST)
        read_verified_bytes(
            report / "feature_checks.json",
            historical["historical_report_sha256"]["feature_checks.json"],
        )

    missing = [name for name in REQUIRED if not (report / name).is_file()]
    if missing:
        raise SystemExit("Missing actual local evidence: " + ", ".join(missing))
    if not Path("data/raw/uci_concrete.zip").is_file():
        raise SystemExit("Missing original locally cached UCI ZIP; source cannot be audited")
    if not Path("models/strength.joblib").is_file():
        raise SystemExit("Missing locally generated model artifact")

    def read(name: str) -> dict:
        if name in BOUND_REPORTS:
            return json.loads(verified_local_report(root, name, expected))
        return json.loads((report / name).read_text(encoding="utf-8"))

    # All reads are from locally created project evidence, never untrusted downloads.
    manifest = read("split_manifest.json")
    source_audit = read("source_ledger.json")
    original_audit = read("data_audit.json")
    check_same("source ledger vs data audit", source_audit, original_audit)
    archive = Path("data/raw/uci_concrete.zip").read_bytes()
    check_same("original ZIP checksum", sha256(archive), source_audit["archive_sha256"])
    original, workbook = read_source(archive)
    check_same("original workbook checksum", sha256(workbook), manifest["source_workbook_sha256"])
    prepared = load_prepared()
    if not np.array_equal(original.to_numpy(dtype=float), prepared.to_numpy(dtype=float)):
        raise ValueError(
            "Evidence mismatch: prepared CSV no longer equals original workbook values"
        )
    assert_split_disjoint(prepared, manifest["indices"])
    counts = {
        part: {
            "rows": len(indices),
            "groups": int(formulation_keys(prepared.iloc[indices]).nunique()),
        }
        for part, indices in manifest["indices"].items()
    }
    predictor = StrengthPredictor.load(
        Path("models/strength.joblib"),
        expected_sha256=expected,
    )
    verify_metadata(
        manifest,
        source_audit,
        read("group_audit.json"),
        read("dev_metrics.json"),
        read("interval_report.json"),
        read("applicability.json"),
        read("holdout_metrics.json"),
        predictor.payload,
        counts,
    )

    # Assert smoke responses are for the CURRENT model and canonical fixture, not stale reports.
    mix = json.loads(Path("tests/fixtures/valid_mix.json").read_text())
    expected_prediction = predictor.predict(mix)
    http = read("http_smoke.json")
    tcp = read("http_live.json")
    check_same(
        "ASGI HTTP statuses",
        (http["health_status"], http["valid_status"], http["binder_zero_status"]),
        (200, 200, 422),
    )
    check_same(
        "real TCP HTTP statuses",
        (tcp["health_status"], tcp["valid_status"], tcp["invalid_binder_status"]),
        (200, 200, 422),
    )
    check_same(
        "ASGI predictor output vs current artifact", http["valid_response"], expected_prediction
    )
    check_same(
        "TCP predictor output vs current artifact", tcp["valid_response"], expected_prediction
    )
    if (
        http["health"].get("model_ready") is not True
        or tcp["health"].get("model_ready") is not True
    ):
        raise ValueError("Health evidence says model was not ready")

    commit = (
        subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], text=True, capture_output=True, check=False
        ).stdout.strip()
        or "UNCOMMITTED"
    )
    info = {
        p: md.version(p)
        for p in ("numpy", "pandas", "scikit-learn", "catboost", "fastapi", "pydantic")
    }
    hold = read("holdout_metrics.json")
    lines = [
        "# PhysiML Studio — local evidence ledger",
        "",
        f"- Verification run (UTC): {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
        "- Status: **LOCAL_EVIDENCE_PRESENT** (not ENGINEERING_VERIFIED / PORTFOLIO_READY)",
        "- Evidence integrity: source ZIP/workbook, prepared CSV, split groups, model, ",
        "  experiment reports and API fixture responses cross-checked",
        f"- OS: {platform.platform()}",
        f"- Python: {sys.version.split()[0]}",
        f"- Git commit: {commit}",
        f"- Source workbook SHA256: `{hold['source_workbook_sha256']}`",
        f"- Independent holdout formulations: {hold['group_holdout']['test_groups']}",
        f"- Row-weighted MAE on group-held-out rows: {hold['group_holdout']['mae_mpa']:.4f} MPa",
        f"- Group all-ages interval coverage: "
        f"{hold['group_holdout']['interval']['group_all_ages_coverage']:.2%}",
        "- HTTP TCP smoke: ready=200, valid=200, binder-zero=422",
        "",
        "## Runtime packages",
        "",
    ]
    lines.extend([f"- {key}: {val}" for key, val in info.items()])
    lines.extend(
        [
            "",
            "## Remaining explicit approvals",
            "",
            "- [ ] Separate independent clean-clone and GitHub Actions verification",
            "- [ ] Human inspection of group-identity scientific meaning and model/interval claims",
            "- [ ] Owner approval of demo, source attribution, public claims and rights",
            "- [ ] Authentic Streamlit screenshot/recording (automated functional tests are not visual review)",
            "",
        ]
    )
    if args.write_report:
        with (report / "acceptance.md").open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines))
        print(
            "Created reports/acceptance.md — cross-checked local evidence, not publication approval"
        )
    else:
        print("Local evidence cross-check: PASS (read-only; not publication approval)")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
