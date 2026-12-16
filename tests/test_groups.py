import pandas as pd
import pytest
from test_features import VALID

from physiml.data import assert_split_disjoint, formulation_keys, make_split


def synthetic():
    # Synthetic fixtures ONLY for testing protocol, not evidence of measured performance.
    items = []
    for i in range(40):
        for age in (7, 28, 90):
            items.append({**VALID, "cement_kg_m3": 220.0 + i, "age_days": float(age)})
    return pd.DataFrame(items)


def test_age_is_not_part_of_exact_group_key():
    frame = pd.DataFrame([VALID, {**VALID, "age_days": 365.0}])
    keys = formulation_keys(frame)
    assert keys.iloc[0] == keys.iloc[1]


def test_reproducible_splits_and_no_group_overlap():
    df = synthetic()
    split = make_split(df)
    assert split == make_split(df)
    assert_split_disjoint(df, split)
    keys = formulation_keys(df)
    for group in keys.unique():
        assert sum(group in set(keys.iloc[idx]) for idx in split.values()) == 1


def test_detects_leakage():
    df = synthetic()
    split = make_split(df)
    a = split["fit"][0]
    other = df.index[formulation_keys(df) == formulation_keys(df).iloc[a]].tolist()
    idx = next(i for i in other if i != a)
    split["fit"].remove(idx)
    split["holdout"].append(idx)
    with pytest.raises(ValueError, match="leakage"):
        assert_split_disjoint(df, split)
