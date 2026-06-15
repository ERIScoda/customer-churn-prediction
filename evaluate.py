from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from train import (
    MODEL_DIR,
    OUTPUT_DIR,
    calculate_metrics,
    create_shap_outputs,
    load_dataset,
    predict_with_threshold,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    prepare_features,
    split_data,
    validate_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the saved churn model.")
    parser.add_argument("--data-path", type=str, default=None, help="Path to the Excel dataset.")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP plot generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = MODEL_DIR / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("No saved model found. Run `python train.py` first.")

    model = joblib.load(model_path)
    model_info_path = MODEL_DIR / "model_info.json"
    model_info = (
        json.loads(model_info_path.read_text(encoding="utf-8"))
        if model_info_path.exists()
        else {}
    )
    threshold = float(model_info.get("decision_threshold", 0.5))

    df = load_dataset(args.data_path)
    validate_dataset(df, OUTPUT_DIR / "data_quality_report.json")
    X, y = prepare_features(df)
    _, X_test, _, y_test = split_data(X, y)

    OUTPUT_DIR.mkdir(exist_ok=True)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = predict_with_threshold(y_proba, threshold)
    metrics = calculate_metrics(y_test, y_pred, y_proba)

    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "evaluation_metrics.csv", index=False)
    (OUTPUT_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png")
    plot_roc_curve(y_test, y_proba, OUTPUT_DIR / "roc_curve.png")
    plot_feature_importance(model, OUTPUT_DIR / "feature_importance.png").to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )
    if not args.skip_shap:
        create_shap_outputs(
            model,
            X_test,
            OUTPUT_DIR / "shap_global_importance.png",
            OUTPUT_DIR / "shap_local_explanation.png",
        )

    print("Evaluation complete.")
    print(f"Decision threshold: {threshold:.2f}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
