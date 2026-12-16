"""One-page Streamlit research demo; reuses artifact and predictor validation."""

import os
from pathlib import Path

import streamlit as st

from physiml.artifacts import expected_model_sha256
from physiml.features import InputError
from physiml.predictor import RESEARCH_ONLY, PredictionError, StrengthPredictor
from physiml.reporting import development_table, holdout_summary

st.set_page_config(page_title="PhysiML Studio", page_icon="🧱", layout="wide")
st.title("PhysiML Studio — concrete strength explorer")
st.warning(RESEARCH_ONLY)
st.caption(
    "Inputs: ingredients in kilograms per cubic metre of mixture (kg/m³); curing age in days. Output: MPa. This is not physics simulation."
)

try:
    model_path = Path(os.getenv("PHYSIML_MODEL_PATH", "models/strength.joblib"))
    checksum = expected_model_sha256(
        model_path,
        root=Path.cwd(),
        explicit=os.getenv("PHYSIML_MODEL_SHA256"),
    )
    predictor = StrengthPredictor.load(model_path, expected_sha256=checksum)
except (OSError, ValueError, EOFError):
    st.error("Verified model unavailable. Check the trusted local artifact and its manifest.")
    st.stop()

with st.form("mix"):
    columns = st.columns(2)
    defaults = [320.0, 0.0, 0.0, 180.0, 4.0, 1040.0, 780.0, 28.0]
    display = [
        "Cement",
        "Blast furnace slag",
        "Fly ash",
        "Water",
        "Superplasticizer",
        "Coarse aggregate",
        "Fine aggregate",
        "Curing age",
    ]
    keys = [
        "cement_kg_m3",
        "slag_kg_m3",
        "fly_ash_kg_m3",
        "water_kg_m3",
        "superplasticizer_kg_m3",
        "coarse_aggregate_kg_m3",
        "fine_aggregate_kg_m3",
        "age_days",
    ]
    data = {}
    for i, (name, key, default) in enumerate(zip(display, keys, defaults, strict=True)):
        data[key] = columns[i % 2].number_input(
            f"{name} ({'days' if key == 'age_days' else 'kg/m³'})",
            value=default,
            min_value=0.0,
            max_value=None,
            step=1.0,
            key=key,
        )
    submitted = st.form_submit_button("Estimate research strength")

if submitted:
    try:
        result = predictor.predict(data)
    except InputError as exc:
        st.error(f"Invalid mixture: {exc}")
    except PredictionError:
        st.error("Model inference unavailable. Check the trusted model.")
    else:
        st.metric("Estimated strength", f"{result['predicted_strength_mpa']:.2f} MPa")
        st.write(
            f"Empirical nominal 90% interval: **{result['interval_lower_mpa']:.2f}–{result['interval_upper_mpa']:.2f} MPa**"
        )
        if result["predicted_strength_mpa"] < 0:
            st.warning(
                "Negative point estimate is not physically meaningful; do not use it for engineering decisions."
            )
        if result["interval_lower_mpa"] < 0:
            st.caption(
                "This symmetric statistical interval extends below 0 MPa. Negative compressive "
                "strength is not physically meaningful; this is not a certified engineering range."
            )
        if result["applicability"] == "warning":
            st.warning(
                "Outside observed fit-data ranges: " + ", ".join(result["outside_training_bounds"])
            )
        else:
            st.info(
                "Within observed training-feature bounds; not a safety approval or reliability guarantee."
            )
        st.caption(
            "Group-max split-calibrated residual interval; coverage under formulation shift is not guaranteed."
        )

st.divider()
st.subheader("Model comparison and limitations")
st.caption(
    f"Model version: {predictor.payload['version']} | Verified artifact SHA-256: {checksum[:12]}…"
)
try:
    table = development_table(Path.cwd(), checksum)
except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
    st.warning("Development comparison unavailable: no verified matching report.")
else:
    st.caption(
        "GroupKFold development MAE; negative augmented-minus-raw delta means improvement. These are NOT holdout metrics."
    )
    st.dataframe(table, hide_index=True)

try:
    metric = holdout_summary(Path.cwd(), checksum, predictor.payload)
except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
    st.warning("Holdout results unavailable: no verified matching report.")
else:
    st.write(
        f"Frozen group holdout: MAE {metric['mae_mpa']:.2f} MPa, RMSE {metric['rmse_mpa']:.2f} MPa; "
        f"{metric['test_groups']} unseen formulation groups."
    )
    st.write(
        f"Observed row interval coverage: {metric['interval']['row_coverage']:.1%}; "
        f"group-all-ages coverage: {metric['interval']['group_all_ages_coverage']:.1%}."
    )

st.caption(
    "UCI: I.-C. Yeh, Concrete Compressive Strength, DOI: 10.24432/C5PK67 (CC BY 4.0). Correlated descriptors can distort feature attribution."
)
