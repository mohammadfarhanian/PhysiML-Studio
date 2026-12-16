"""Download verified-source UCI data and freeze group-disjoint indices (no training)."""
from pathlib import Path
import hashlib

from physiml.data import (SEED, assert_split_disjoint, download_source, formulation_keys,
                          make_split, read_source, source_audit, store_json)


from physiml.experiment import (
    EVALUATION_OUTPUTS,
    PREPARATION_OUTPUTS,
    SERVING_OUTPUTS,
    TRAINING_OUTPUTS,
    require_fresh_outputs,
)


def main() -> None:
    root = Path.cwd()
    require_fresh_outputs(
        root,
        PREPARATION_OUTPUTS + TRAINING_OUTPUTS
        + EVALUATION_OUTPUTS + SERVING_OUTPUTS,
    )
    (root / "reports").mkdir(exist_ok=True)
    archive = download_source(root / "data/raw/uci_concrete.zip")
    frame, workbook = read_source(archive)
    audit = source_audit(frame, workbook, archive)
    group = formulation_keys(frame)
    split = make_split(frame, seed=SEED)
    assert_split_disjoint(frame, split)
    prepared = root / "data/prepared.csv"
    frame.to_csv(prepared, index=False, float_format="%.17g")
    split_report = {
        "seed": SEED, "source_workbook_sha256": audit["workbook_sha256"],
        "prepared_csv_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
        "group_definition": "Exact 7-ingredient source numeric values; age excluded; no rounding",
        "indices": split,
        "counts": {part: {"rows": len(indices), "groups": int(group.iloc[indices].nunique())}
                   for part, indices in split.items()},
        "group_overlap": 0,
    }
    ledger = root / "reports/source_ledger.md"
    ledger.write_text("# Original UCI concrete source ledger\n\n"
                      f"- Dataset: {audit['source']}\n"
                      f"- DOI: {audit['doi']}\n"
                      "- Attribution: I.-C. Yeh (1998), UCI Machine Learning Repository\n"
                      f"- License on official UCI page: {audit['license_as_listed_by_uci']}\n"
                      f"- Original archive SHA256: `{audit['archive_sha256']}`\n"
                      f"- Original XLS SHA256: `{audit['workbook_sha256']}`\n"
                      f"- Download time: {audit['downloaded_at_utc']}\n"
                      f"- Observed rows: {audit['rows']}\n"
                      "- Input units: 7 ingredients kg/m³ of mixture, curing age in days\n"
                      "- Target: compressive strength in MPa\n\n"
                      "License was checked against the UCI public listing in the project review; "
                      "recheck official terms before publication.\n")
    store_json(root / "reports/source_ledger.json", audit)
    store_json(root / "reports/data_audit.json", audit)
    store_json(root / "reports/split_manifest.json", split_report)
    store_json(root / "reports/group_audit.json", {
        "exact_formulation_groups": audit["exact_formulation_groups"],
        "repeated_formulation_groups": audit["repeated_formulation_groups"],
        "rows_in_repeated_formulations": audit["rows_in_repeated_formulations"],
        "split_group_overlap": 0,
    })
    print("Source rows:", audit["rows"], "exact groups:", group.nunique(),
          "repeated groups:", audit["repeated_formulation_groups"])
    print("Frozen split counts:", split_report["counts"])
    if audit["repeated_formulation_groups"] < 10 or audit["rows_in_repeated_formulations"] < 30:
        raise SystemExit("GROUP VIABILITY NOT CONFIRMED: too few repeated exact formulations "
                         "for the stated question. STOP and request owner-approved re-scope; "
                         "do not silently use random split.")
    print("Group repetition viability threshold passed; manual scientific review still required.")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
