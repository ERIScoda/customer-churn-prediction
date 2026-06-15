# Customer Churn Prediction Dashboard

A machine learning portfolio project that predicts Telco customer churn, compares multiple classifiers, saves production-style artifacts, explains model behavior, and serves predictions through a Streamlit dashboard.

## Problem Statement

Customer churn reduces recurring revenue and increases acquisition costs. This project predicts whether a customer is likely to churn and highlights the factors most associated with that prediction so retention teams can prioritize outreach.

## Dataset Overview

The project expects the Telco churn Excel workbook at `data/telco_churn.xlsx`. If that exact file is not present, the scripts also look for `data/Telco_customer_churn.xlsx`, which matches the workbook currently in this repository.

Target variable:

- `Churn Label`

Leakage columns removed before modeling:

- `CustomerID`
- `Churn Value`
- `Churn Score`
- `Churn Reason`

The raw dataset contains customer demographics, location, account details, subscribed services, charges, tenure, and churn outcome.

## Feature Selection Rationale

The training pipeline intentionally removes geographic and administrative fields that are not useful inputs for a business-facing churn scoring workflow:

- `Count`
- `Country`
- `State`
- `City`
- `Zip Code`
- `Lat Long`
- `Latitude`
- `Longitude`

These columns either identify dataset bookkeeping, broad geography, or location coordinates. They can make the model and dashboard feel less realistic for front-line telecom users because a retention specialist usually acts on service mix, tenure, contract, billing, and customer relationship attributes rather than latitude, longitude, or ZIP-level fields. Removing them keeps the model easier to explain, reduces noise, and makes the Streamlit app feel like a practical decision-support tool.

## Senior Review Improvements Implemented

The repository was upgraded around the five areas that most improve professionalism, robustness, and portfolio value:

1. Data validation and quality reporting
   - Validates required columns before training.
   - Reports row/column counts, target distribution, leakage columns removed, duplicate customer IDs, and top missing-value rates.
   - Saves the report to `outputs/data_quality_report.json`.

2. Validation-based model selection
   - Keeps the test set for final evaluation.
   - Uses a stratified validation split inside training to compare Logistic Regression, Random Forest, and XGBoost.
   - Selects the best model by validation ROC-AUC.

3. Tuned decision threshold
   - Optimizes the classification threshold on the validation split.
   - Saves the selected threshold in `models/model_info.json`.
   - Uses the same threshold in `evaluate.py` and the Streamlit dashboard.

4. Reproducible command-line workflow
   - `train.py` supports configurable dataset path, test size, validation size, random seed, threshold metric, and optional SHAP skipping.
   - `evaluate.py` supports configurable dataset path and optional SHAP skipping.
   - Model metadata records runtime versions and training configuration.

5. Portfolio-grade artifacts and documentation
   - Saves a model card-style `models/model_info.json`.
   - Saves model comparison, evaluation metrics, plots, feature schema, and SHAP explanations.
   - Documents methodology, commands, artifacts, and current results.

## Methodology

1. Load the Excel dataset.
2. Validate schema and write a data quality report.
3. Remove target leakage columns and non-actionable administrative/geographic columns.
4. Convert the target into a binary label.
5. Handle missing values with median imputation for numeric features and most-frequent imputation for categorical features.
6. Encode categorical variables with one-hot encoding.
7. Scale numeric variables.
8. Create stratified train, validation, and test splits.
9. Train and compare:
   - Logistic Regression
   - Random Forest
   - XGBoost
10. Select the best model by validation ROC-AUC.
11. Tune the decision threshold on validation data.
12. Evaluate once on the held-out test set.
13. Save model, metrics, plots, schema, metadata, and SHAP explanations.

## Evaluation Metrics

The model comparison and final evaluation use:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Project Structure

```text
Customer-Churn-Prediction/
|-- app.py
|-- train.py
|-- evaluate.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- Telco_customer_churn.xlsx
|-- models/
|   |-- best_model.joblib
|   |-- feature_schema.json
|   `-- model_info.json
`-- outputs/
    |-- data_quality_report.json
    |-- model_comparison.csv
    |-- evaluation_metrics.csv
    |-- confusion_matrix.png
    |-- roc_curve.png
    |-- feature_importance.png
    |-- shap_global_importance.png
    `-- shap_local_explanation.png
```

## Setup Instructions

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Train all models and generate artifacts:

```bash
python train.py
```

Optional training arguments:

```bash
python train.py --data-path data/Telco_customer_churn.xlsx --test-size 0.2 --validation-size 0.2 --random-state 42 --threshold-metric f1
```

Skip SHAP for a faster smoke test:

```bash
python train.py --skip-shap
```

Re-run evaluation for the saved best model:

```bash
python evaluate.py
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

## Dashboard

The Streamlit app loads the saved model and feature schema, then presents a simplified business-facing input flow grouped into:

- Customer profile
- Services
- Contract
- Billing

It predicts churn probability, applies the tuned classification threshold, displays a low/medium/high risk category, shows the strongest customer-level factors influencing the prediction, and displays model evaluation artifacts.

## Current Results

On the current dataset and split, the latest full training run selected XGBoost with a tuned decision threshold of `0.34` and final test metrics of approximately:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7715 |
| Precision | 0.5539 |
| Recall | 0.7139 |
| F1 Score | 0.6238 |
| ROC-AUC | 0.8505 |

Run `python train.py` to regenerate results locally. The best model name, tuned threshold, data quality summary, runtime metadata, and final test metrics are written to `models/model_info.json`.
