"""Original UCI workbook provenance, exact formulation keys and frozen splits."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from physiml.features import INGREDIENTS, RAW_COLUMNS, TARGET, InputError, validate_inputs

DATASET_URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength"
DOI = "10.24432/C5PK67"
SEED = 42


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def download_source(path: Path, *, refresh: bool = False) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not refresh:
        return path.read_bytes()
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=45) as response:
            blob = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Cannot download UCI source. Save the UCI dataset ZIP from the official "
            f"URL to {path} and rerun prepare.py"
        ) from exc
    path.write_bytes(blob)
    return blob


def read_source(source: bytes) -> tuple[pd.DataFrame, bytes]:
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        matches = [n for n in archive.namelist() if Path(n).name.lower() == "concrete_data.xls"]
        if len(matches) != 1:
            raise ValueError("Expected exactly one Concrete_Data.xls workbook in UCI ZIP")
        workbook = archive.read(matches[0])
    original = pd.read_excel(io.BytesIO(workbook), engine="xlrd")
    if original.shape != (1030, 9):
        raise ValueError(f"Unexpected UCI workbook dimensions: {original.shape}")
    labels = [str(c).lower() for c in original.columns]
    expected = [
        "cement",
        "blast furnace slag",
        "fly ash",
        "water",
        "superplasticizer",
        "coarse aggregate",
        "fine aggregate",
        "age",
        "concrete compressive strength",
    ]
    for index, (actual, token) in enumerate(zip(labels, expected, strict=True)):
        if token not in actual:
            raise ValueError(f"Unexpected workbook column #{index + 1}: {actual}")
    original.columns = [*RAW_COLUMNS, TARGET]
    raw = validate_inputs(original)
    target = pd.to_numeric(original[TARGET], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Missing, nonfinite or nonpositive strength measurement")
    df = raw.copy()
    df[TARGET] = target
    return df, workbook


def formulation_keys(frame: pd.DataFrame) -> pd.Series:
    """Exact *source numeric value* identity of seven ingredients, excluding age."""
    comp = validate_inputs(frame).loc[:, list(INGREDIENTS)]
    keys = []
    for row in comp.itertuples(index=False, name=None):
        # Negative zeros normalize to +0 for numeric equality; avoid rounded keys.
        binary = b"".join(struct.pack("!d", 0.0 if x == 0 else float(x)) for x in row)
        keys.append(hashlib.sha256(binary).hexdigest()[:20])
    return pd.Series(keys, index=frame.index, name="formulation_group")


def make_split(frame: pd.DataFrame, seed: int = SEED) -> dict[str, list[int]]:
    group = formulation_keys(frame)
    if group.nunique() < 20:
        raise ValueError("Too few exact formulation groups for the agreed group-held-out protocol")
    indices = np.arange(len(frame))
    dev_cal_idx, holdout_idx = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=seed,
        ).split(indices, groups=group)
    )
    dev_rel, cal_rel = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=seed + 1,
        ).split(dev_cal_idx, groups=group.iloc[dev_cal_idx])
    )
    split = {
        "fit": sorted(map(int, dev_cal_idx[dev_rel])),
        "calibration": sorted(map(int, dev_cal_idx[cal_rel])),
        "holdout": sorted(map(int, holdout_idx)),
    }
    assert_split_disjoint(frame, split)
    return split


def assert_split_disjoint(frame: pd.DataFrame, split: dict[str, list[int]]) -> None:
    keys = formulation_keys(frame)
    expected = {"fit", "calibration", "holdout"}
    if not isinstance(split, dict) or set(split) != expected:
        raise ValueError("Split must contain fit, calibration, holdout")
    for name, part in split.items():
        if not isinstance(part, list) or not part:
            raise ValueError(f"Invalid or empty split partition: {name}")
        if any(type(v) is not int for v in part):
            raise ValueError(f"Non-integer split index: {name}")
    indices = [v for part in split.values() for v in part]
    if sorted(indices) != list(range(len(frame))):
        raise ValueError("Split indices must partition the full source without duplication")
    subsets = {name: set(keys.iloc[positions]) for name, positions in split.items()}
    for left, right in (("fit", "calibration"), ("fit", "holdout"), ("calibration", "holdout")):
        if subsets[left] & subsets[right]:
            raise ValueError(f"Formulation-group leakage: {left} and {right}")


def random_reference_split(
    n: int, test_fraction: float, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    return train_test_split(np.arange(n), test_size=test_fraction, random_state=seed)


def source_audit(frame: pd.DataFrame, workbook: bytes, archive: bytes) -> dict:
    group = formulation_keys(frame)
    counts = group.value_counts()
    repeated = counts[counts > 1]
    # Not a measure of data-source batch identity: only exact numeric formulation identity.
    return {
        "source": DATASET_PAGE,
        "doi": DOI,
        "license_as_listed_by_uci": "CC BY 4.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_sha256": sha256(archive),
        "workbook_sha256": sha256(workbook),
        "rows": len(frame),
        "columns": list(frame.columns),
        "units": {
            **dict.fromkeys(INGREDIENTS, "kg/m^3"),
            "age_days": "days",
            "strength_mpa": "MPa",
        },
        "missing_values": int(frame.isna().sum().sum()),
        "identical_full_rows": int(frame.duplicated().sum()),
        "exact_formulation_groups": int(group.nunique()),
        "repeated_formulation_groups": len(repeated),
        "rows_in_repeated_formulations": int(repeated.sum()),
        "age_range_days": [float(frame.age_days.min()), float(frame.age_days.max())],
        "strength_range_mpa": [float(frame.strength_mpa.min()), float(frame.strength_mpa.max())],
    }


def store_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def load_prepared(path: Path = Path("data/prepared.csv")) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared UCI data missing: {path}. Run uv run python scripts/prepare.py"
        )
    manifest_path = Path("reports/split_manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError("Frozen split manifest missing; run scripts/prepare.py")
    manifest = json.loads(manifest_path.read_text())
    prepared_bytes = path.read_bytes()
    if sha256(prepared_bytes) != manifest["prepared_csv_sha256"]:
        raise ValueError(
            "Prepared CSV differs from frozen source data; restore the matching experiment artifacts"
        )
    df = pd.read_csv(io.BytesIO(prepared_bytes), float_precision="round_trip")
    if list(df.columns) != [*RAW_COLUMNS, TARGET]:
        raise ValueError("Prepared table schema changed")
    validate_inputs(df)
    target = df[TARGET].to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target <= 0).any():
        raise InputError("Invalid target")
    return df
