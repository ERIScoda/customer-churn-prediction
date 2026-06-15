from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42
TARGET_COLUMN = "Churn Label"
LEAKAGE_COLUMNS = ["CustomerID", "Churn Value", "Churn Score", "Churn Reason"]
ADMINISTRATIVE_COLUMNS = [
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
]
PRIMARY_DATA_PATH = Path("data/telco_churn.xlsx")
FALLBACK_DATA_PATH = Path("data/Telco_customer_churn.xlsx")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
DEFAULT_TEST_SIZE = 0.2
DEFAULT_VALIDATION_SIZE = 0.2


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    if data_path:
        requested_path = Path(data_path)
        if requested_path.exists():
            return requested_path
        raise FileNotFoundError(f"Dataset not found: {requested_path}")
    if PRIMARY_DATA_PATH.exists():
        return PRIMARY_DATA_PATH
    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH
    raise FileNotFoundError(
        f"Dataset not found. Expected {PRIMARY_DATA_PATH} or {FALLBACK_DATA_PATH}."
    )


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    data_path = resolve_data_path(path)
    return pd.read_excel(data_path)


def validate_dataset(df: pd.DataFrame, output_path: Path | None = None) -> dict[str, object]:
    missing_required = [column for column in [TARGET_COLUMN] if column not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    leakage_present = [column for column in LEAKAGE_COLUMNS if column in df.columns]
    duplicate_customer_ids = (
        int(df["CustomerID"].duplicated().sum()) if "CustomerID" in df.columns else None
    )
    target_distribution = (
        df[TARGET_COLUMN].astype(str).str.strip().value_counts(dropna=False).to_dict()
    )
    missing_rates = (
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .round(4)
        .to_dict()
    )

    report = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target_column": TARGET_COLUMN,
        "target_distribution": target_distribution,
        "leakage_columns_present_and_removed": leakage_present,
        "administrative_columns_present_and_removed": [
            column for column in ADMINISTRATIVE_COLUMNS if column in df.columns
        ],
        "duplicate_customer_ids": duplicate_customer_ids,
        "top_missing_value_rates": missing_rates,
    }
    if output_path:
        output_path.parent.mkdir(exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    df = df.copy()
    df = df.drop(columns=[col for col in LEAKAGE_COLUMNS if col in df.columns])
    df = df.drop(columns=[col for col in ADMINISTRATIVE_COLUMNS if col in df.columns])
    df = df.dropna(subset=[TARGET_COLUMN])

    y = (
        df[TARGET_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0})
    )
    valid_rows = y.notna()
    y = y.loc[valid_rows].astype(int)
    X = df.loc[valid_rows].drop(columns=[TARGET_COLUMN])

    for column in X.columns:
        if X[column].dtype == "object":
            converted = pd.to_numeric(X[column], errors="coerce")
            if converted.notna().mean() >= 0.9:
                X[column] = converted

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, numeric_features, categorical_features


def get_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def predict_with_threshold(y_proba: np.ndarray, threshold: float) -> np.ndarray:
    return (y_proba >= threshold).astype(int)


def find_best_threshold(
    y_true: pd.Series,
    y_proba: np.ndarray,
    metric: str = "f1",
) -> tuple[float, float]:
    thresholds = np.arange(0.1, 0.91, 0.01)
    best_threshold = 0.5
    best_score = -1.0

    for threshold in thresholds:
        y_pred = predict_with_threshold(y_proba, float(threshold))
        if metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        else:
            score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
    threshold_metric: str = "f1",
) -> tuple[str, Pipeline, pd.DataFrame, float]:
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train,
    )
    results = []
    best_name = ""
    best_estimator = None
    best_auc = -1.0
    best_threshold = 0.5

    for name, estimator in get_models(random_state).items():
        preprocessor, _, _ = build_preprocessor(X_fit)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_fit, y_fit)
        y_proba = pipeline.predict_proba(X_valid)[:, 1]
        threshold, threshold_score = find_best_threshold(y_valid, y_proba, threshold_metric)
        y_pred = predict_with_threshold(y_proba, threshold)
        metrics = calculate_metrics(y_valid, y_pred, y_proba)
        results.append(
            {
                "model": name,
                "selection_split": "validation",
                "threshold": threshold,
                f"threshold_{threshold_metric}": threshold_score,
                **metrics,
            }
        )

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = name
            best_estimator = clone(estimator)
            best_threshold = threshold

    if best_estimator is None:
        raise RuntimeError("No model was trained.")

    final_preprocessor, _, _ = build_preprocessor(X_train)
    final_model = Pipeline(
        steps=[
            ("preprocessor", final_preprocessor),
            ("model", best_estimator),
        ]
    )
    final_model.fit(X_train, y_train)

    return (
        best_name,
        final_model,
        pd.DataFrame(results).sort_values("roc_auc", ascending=False),
        best_threshold,
    )


def get_transformed_feature_names(model: Pipeline) -> list[str]:
    return model.named_steps["preprocessor"].get_feature_names_out().tolist()


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_roc_curve(y_true: pd.Series, y_proba: np.ndarray, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_feature_importance(model: Pipeline, path: Path, top_n: int = 20) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    feature_names = get_transformed_feature_names(model)

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_[0])
    else:
        raise ValueError("Best model does not expose feature importances or coefficients.")

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(9, 7))
    sns.barplot(data=importance_df, x="importance", y="feature", color="#2f6f9f")
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return importance_df


def create_shap_outputs(
    model: Pipeline,
    X_test: pd.DataFrame,
    global_path: Path,
    local_path: Path,
    top_n_background: int = 100,
) -> None:
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = get_transformed_feature_names(model)

    X_background = preprocessor.transform(X_test.head(top_n_background))
    X_sample = preprocessor.transform(X_test.head(100))
    estimator_name = estimator.__class__.__name__.lower()

    if "xgb" in estimator_name:
        background = shap.sample(X_background, min(25, X_background.shape[0]), random_state=RANDOM_STATE)
        explainer = shap.KernelExplainer(lambda data: estimator.predict_proba(data)[:, 1], background)
        X_sample = X_sample[:20]
        shap_values = explainer.shap_values(X_sample, nsamples=100)
    elif hasattr(estimator, "feature_importances_"):
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        explainer = shap.LinearExplainer(estimator, X_background)
        shap_values = explainer.shap_values(X_sample)

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(global_path, dpi=160, bbox_inches="tight")
    plt.close()

    first_values = shap_values[0]
    first_features = pd.Series(first_values, index=feature_names).sort_values(key=np.abs, ascending=False).head(10)
    colors = ["#c44536" if value > 0 else "#2f855a" for value in first_features.values]
    plt.figure(figsize=(9, 5))
    plt.barh(first_features.index[::-1], first_features.values[::-1], color=colors[::-1])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Example Local SHAP Explanation")
    plt.xlabel("SHAP value impact on churn prediction")
    plt.tight_layout()
    plt.savefig(local_path, dpi=160)
    plt.close()


def build_feature_schema(X: pd.DataFrame) -> dict[str, object]:
    schema: dict[str, object] = {
        "columns": X.columns.tolist(),
        "numeric_columns": X.select_dtypes(include=["number", "bool"]).columns.tolist(),
        "categorical_columns": [],
        "defaults": {},
        "categories": {},
    }
    numeric_columns = set(schema["numeric_columns"])
    for column in X.columns:
        if column in numeric_columns:
            schema["defaults"][column] = float(pd.to_numeric(X[column], errors="coerce").median())
        else:
            values = X[column].dropna().astype(str)
            schema["categorical_columns"].append(column)
            schema["defaults"][column] = values.mode().iloc[0] if not values.mode().empty else ""
            schema["categories"][column] = sorted(values.unique().tolist())
    return schema


def save_artifacts(
    model: Pipeline,
    best_name: str,
    metrics_df: pd.DataFrame,
    threshold: float,
    X: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    data_path: Path,
    config: dict[str, object],
    data_report: dict[str, object],
    run_shap: bool = True,
) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = predict_with_threshold(y_proba, threshold)
    final_metrics = calculate_metrics(y_test, y_pred, y_proba)

    joblib.dump(model, MODEL_DIR / "best_model.joblib")
    (MODEL_DIR / "feature_schema.json").write_text(
        json.dumps(build_feature_schema(X), indent=2),
        encoding="utf-8",
    )
    model_info = {
        "project": "Customer Churn Prediction Dashboard",
        "best_model": best_name,
        "decision_threshold": threshold,
        "selection_metric": "validation_roc_auc",
        "test_metrics": final_metrics,
        "data_path": str(data_path),
        "config": config,
        "data_quality_summary": data_report,
        "runtime": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (MODEL_DIR / "model_info.json").write_text(
        json.dumps(model_info, indent=2),
        encoding="utf-8",
    )

    metrics_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    metrics_df.to_json(OUTPUT_DIR / "model_comparison.json", orient="records", indent=2)
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png")
    plot_roc_curve(y_test, y_proba, OUTPUT_DIR / "roc_curve.png")
    feature_importance = plot_feature_importance(model, OUTPUT_DIR / "feature_importance.png")
    feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    if run_shap:
        create_shap_outputs(
            model,
            X_test,
            OUTPUT_DIR / "shap_global_importance.png",
            OUTPUT_DIR / "shap_local_explanation.png",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train customer churn prediction models.")
    parser.add_argument("--data-path", type=str, default=None, help="Path to the Excel dataset.")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--validation-size", type=float, default=DEFAULT_VALIDATION_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--threshold-metric",
        choices=["f1", "precision", "recall"],
        default="f1",
        help="Validation metric used to tune the classification threshold.",
    )
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP plot generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = resolve_data_path(args.data_path)
    df = load_dataset(data_path)
    data_report = validate_dataset(df, OUTPUT_DIR / "data_quality_report.json")
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    best_name, best_model, metrics_df, threshold = train_models(
        X_train,
        y_train,
        validation_size=args.validation_size,
        random_state=args.random_state,
        threshold_metric=args.threshold_metric,
    )
    config = {
        "test_size": args.test_size,
        "validation_size": args.validation_size,
        "random_state": args.random_state,
        "threshold_metric": args.threshold_metric,
        "shap_enabled": not args.skip_shap,
    }
    save_artifacts(
        best_model,
        best_name,
        metrics_df,
        threshold,
        X,
        X_test,
        y_test,
        data_path,
        config,
        data_report,
        run_shap=not args.skip_shap,
    )

    print("Training complete.")
    print(f"Best model: {best_name}")
    print(f"Decision threshold: {threshold:.2f}")
    print(metrics_df.to_string(index=False))
    print(f"Saved model to {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved plots and metrics to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
