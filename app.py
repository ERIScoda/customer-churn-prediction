from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("models/best_model.joblib")
SCHEMA_PATH = Path("models/feature_schema.json")
INFO_PATH = Path("models/model_info.json")

FIELD_GROUPS = {
    "Customer": ["Gender", "Senior Citizen", "Partner", "Dependents", "Tenure Months"],
    "Services": [
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Online Security",
        "Online Backup",
        "Device Protection",
        "Tech Support",
        "Streaming TV",
        "Streaming Movies",
    ],
    "Contract": ["Contract", "Paperless Billing", "Payment Method"],
    "Billing": ["Monthly Charges", "Total Charges", "CLTV"],
}


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not SCHEMA_PATH.exists():
        st.error("Model artifacts are missing. Run `python train.py` first.")
        st.stop()
    model = joblib.load(MODEL_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    model_info = json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}
    return model, schema, model_info


def risk_category(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def predict_label(probability: float, threshold: float) -> int:
    return int(probability >= threshold)


def render_field(
    column: str,
    schema: dict[str, object],
    numeric_columns: set[str],
) -> object:
    categories = schema["categories"]
    defaults = schema["defaults"]

    if column in numeric_columns:
        default_value = float(defaults.get(column, 0.0))
        min_value = 0.0 if default_value >= 0 else None
        return st.sidebar.number_input(column, value=default_value, min_value=min_value)

    options = categories.get(column, [])
    default = defaults.get(column, options[0] if options else "")
    index = options.index(default) if default in options else 0
    return st.sidebar.selectbox(column, options=options, index=index)


def build_input(schema: dict[str, object]) -> pd.DataFrame:
    numeric_columns = set(schema["numeric_columns"])
    available_columns = set(schema["columns"])
    row = {}

    st.sidebar.title("Customer Profile")
    grouped_columns = []
    for group_name, columns in FIELD_GROUPS.items():
        fields = [column for column in columns if column in available_columns]
        if not fields:
            continue
        st.sidebar.subheader(group_name)
        for column in fields:
            row[column] = render_field(column, schema, numeric_columns)
        grouped_columns.extend(fields)

    remaining_columns = [column for column in schema["columns"] if column not in grouped_columns]
    if remaining_columns:
        st.sidebar.subheader("Other Attributes")
        for column in remaining_columns:
            row[column] = render_field(column, schema, numeric_columns)

    return pd.DataFrame([row], columns=schema["columns"])


def top_prediction_factors(model, schema: dict[str, object], customer: pd.DataFrame) -> pd.DataFrame:
    base_probability = model.predict_proba(customer)[0, 1]
    defaults = schema["defaults"]
    impacts = []

    for column in schema["columns"]:
        baseline_customer = customer.copy()
        baseline_customer[column] = defaults.get(column, customer[column].iloc[0])
        baseline_probability = model.predict_proba(baseline_customer)[0, 1]
        impacts.append(
            {
                "Factor": column,
                "Current Value": customer[column].iloc[0],
                "Impact": base_probability - baseline_probability,
            }
        )

    return (
        pd.DataFrame(impacts)
        .assign(abs_impact=lambda df: df["Impact"].abs())
        .sort_values("abs_impact", ascending=False)
        .drop(columns="abs_impact")
        .head(8)
    )


def render_recommendation(category: str, probability: float) -> None:
    if category == "High":
        st.error(f"High churn risk: {probability:.1%}")
        st.write("Prioritize retention outreach, contract review, and service issue resolution.")
    elif category == "Medium":
        st.warning(f"Medium churn risk: {probability:.1%}")
        st.write("Monitor this account and consider targeted retention offers.")
    else:
        st.success(f"Low churn risk: {probability:.1%}")
        st.write("Maintain engagement and continue standard customer success follow-up.")


def main() -> None:
    st.set_page_config(page_title="Customer Churn Prediction Dashboard", layout="wide")
    model, schema, model_info = load_artifacts()

    st.title("Customer Churn Prediction Dashboard")
    st.caption("Telecom customer churn risk scoring with business-focused customer inputs.")

    customer = build_input(schema)
    threshold = float(model_info.get("decision_threshold", 0.5))
    probability = model.predict_proba(customer)[0, 1]
    prediction = predict_label(probability, threshold)
    category = risk_category(probability)
    metrics = model_info.get("test_metrics", {})

    score_col, metrics_col = st.columns([1.2, 1])
    with score_col:
        render_recommendation(category, probability)
        kpi_cols = st.columns(3)
        kpi_cols[0].metric("Prediction", "Churn" if prediction == 1 else "No Churn")
        kpi_cols[1].metric("Risk Category", category)
        kpi_cols[2].metric("Threshold", f"{threshold:.2f}")

    with metrics_col:
        st.subheader("Model Snapshot")
        snapshot_cols = st.columns(2)
        snapshot_cols[0].metric("Best Model", model_info.get("best_model", "Model"))
        snapshot_cols[1].metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        snapshot_cols[0].metric("Recall", f"{metrics.get('recall', 0):.3f}")
        snapshot_cols[1].metric("F1 Score", f"{metrics.get('f1', 0):.3f}")

    st.subheader("Top Factors Influencing This Prediction")
    factors = top_prediction_factors(model, schema, customer)
    display_factors = factors.copy()
    display_factors["Impact"] = display_factors["Impact"].map(lambda value: f"{value:+.2%}")
    st.dataframe(display_factors, use_container_width=True, hide_index=True)
    st.bar_chart(factors.set_index("Factor")["Impact"])

    st.subheader("Model Evaluation")
    plot_cols = st.columns(3)
    plot_paths = [
        ("outputs/confusion_matrix.png", "Confusion Matrix"),
        ("outputs/roc_curve.png", "ROC Curve"),
        ("outputs/feature_importance.png", "Feature Importance"),
    ]
    for column, (path, caption) in zip(plot_cols, plot_paths):
        if Path(path).exists():
            column.image(path, caption=caption)

    shap_global = Path("outputs/shap_global_importance.png")
    shap_local = Path("outputs/shap_local_explanation.png")
    if shap_global.exists() or shap_local.exists():
        st.subheader("SHAP Explainability")
        shap_cols = st.columns(2)
        if shap_global.exists():
            shap_cols[0].image(str(shap_global), caption="Global SHAP Importance")
        if shap_local.exists():
            shap_cols[1].image(str(shap_local), caption="Example Local SHAP Explanation")


if __name__ == "__main__":
    main()
