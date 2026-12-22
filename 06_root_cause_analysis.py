import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

folder = Path(
    r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended\Datasetr"
)

models_folder = folder.parent / "Models"
results_folder = folder.parent / "Results"

models_folder.mkdir(exist_ok=True)
results_folder.mkdir(exist_ok=True)

files = {
    "ChillerPlant.csv": 0,
    "ChillerPlant_chiller_fouling_065.csv": 1,
    "ChillerPlant_coolingtower_fouling_065.csv": 2
}

class_names = [
    "Normal",
    "Chiller Fouling",
    "Cooling Tower Fouling"
]

# Operational parameters
features = [
    "OA_TEMP",
    "OA_TEMP_WB",
    "CWL_SEC_LOAD",
    "CWL_SEC_DP",
    "CWL_SEC_DPSPT",
    "CWL_SEC_CW_FLOW",
    "CWL_SEC_RW_TEMP",
    "CWL_SEC_SW_TEMP",
    "CDWL_CW_FLOW",
    "CDWL_RW_TEMP",
    "CDWL_SW_TEMP",
    "CWL_PRI_CW_FLOW",
    "CWL_PRI_RW_TEMP",
    "CWL_PRI_SW_TEMP",
    "TWV_CTRL"
]

for i in range(1, 4):

    features.extend([
        f"CHL_CD_FLOW_{i}",
        f"CHL_COMP_SPD_CTRL_{i}",
        f"CHL_CW_FLOW_{i}",
        f"CHL_SWCD_TEMP_{i}",
        f"CHL_RW_TEMP_{i}",
        f"CHL_RWCD_TEMP_{i}",
        f"CHL_SW_TEMP_{i}",
        f"CHL_STA_{i}",
        f"CT_FAN_SPD_{i}",
        f"CT_FAN_SPD_CTRL_{i}",
        f"CT_FLOW_{i}",
        f"CT_RW_TEMP_{i}",
        f"CT_SW_TEMP_{i}",
        f"CT_STA_{i}"
    ])

for i in range(1, 3):

    features.extend([
        f"CWL_SEC_PM_SPD_{i}",
        f"CWL_SEC_PM_STA_{i}"
    ])

train_parts = []
test_parts = []

print("Loading datasets...")

for filename, label in files.items():

    print("Loading:", filename)

    df = pd.read_csv(
        folder / filename,
        usecols=["Datetime"] + features
    )

    df["Datetime"] = pd.to_datetime(df["Datetime"])

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # Scenario label
    df["Fault"] = label

    # Keep same test periods as Step 5
    test_mask = (
        df["Datetime"].dt.day.between(15, 21)
        & (df["Datetime"].dt.month % 2 == 0)
    )

    # Exclude calibration periods from training
    train_mask = ~df["Datetime"].dt.day.between(15, 21)

    train_parts.append(df[train_mask].copy())
    test_parts.append(df[test_mask].copy())

train = pd.concat(train_parts, ignore_index=True)
test = pd.concat(test_parts, ignore_index=True)

del train_parts, test_parts

X_train = train[features]
y_train = train["Fault"]

X_test = test[features]
y_test = test["Fault"]

print("\nTotal features:", len(features))
print("Training rows:", len(train))
print("Testing rows:", len(test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTraining XGBoost Classifier...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42,
    n_jobs=4
)

model.fit(X_train, y_train)

predicted = model.predict(X_test)
probabilities = model.predict_proba(X_test)

print("\nCLASSIFICATION RESULTS")

print("Accuracy:",
      round(accuracy_score(y_test, predicted) * 100, 3),
      "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predicted,
    labels=[0, 1, 2],
    target_names=class_names,
    zero_division=0
))

cm = confusion_matrix(
    y_test,
    predicted,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(9, 7))
display.plot(ax=ax, cmap="Blues", colorbar=False)

plt.title("Fault Classification Confusion Matrix")
plt.tight_layout()

plt.savefig(
    results_folder / "fault_confusion_matrix.png",
    dpi=200
)

plt.close()

joblib.dump(
    model,
    models_folder / "fault_classifier.joblib"
)

joblib.dump(
    features,
    models_folder / "fault_features.joblib"
)

# Save classification results
result = test[["Datetime", "Fault"]].copy()

result["Actual_Class"] = [
    class_names[i] for i in y_test
]

result["Predicted_Class"] = [
    class_names[i] for i in predicted
]

result["Model_Confidence"] = probabilities.max(axis=1)

result.to_csv(
    results_folder / "fault_classification_results.csv",
    index=False
)

# SHAP analysis
print("\nStarting SHAP analysis...")

# Sample test data to reduce computation time
sample = X_test.sample(
    n=min(3000, len(X_test)),
    random_state=42
)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

# Handle different SHAP output formats
if isinstance(shap_values, list):
    shap_values = np.stack(shap_values, axis=-1)

shap_values = np.asarray(shap_values)

if shap_values.shape != (
    len(sample), len(features), len(class_names)
):
    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}"
    )

all_importance = []

for class_id in [1, 2]:

    fault_name = class_names[class_id]

    importance = np.abs(
        shap_values[:, :, class_id]
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": features,
        "SHAP_Importance": importance
    }).sort_values(
        "SHAP_Importance",
        ascending=False
    )

    importance_df["Fault"] = fault_name

    all_importance.append(importance_df)

    print("\n" + "=" * 60)
    print("FAULT:", fault_name)
    print("TOP 10 INFLUENTIAL FACTORS")
    print(importance_df.head(10).to_string(index=False))

    shap.summary_plot(
        shap_values[:, :, class_id],
        sample,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.title(f"SHAP Factors - {fault_name}")
    plt.tight_layout()

    plt.savefig(
        results_folder /
        f"SHAP_{fault_name.replace(' ', '_')}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

pd.concat(
    all_importance,
    ignore_index=True
).to_csv(
    results_folder / "root_cause_feature_importance.csv",
    index=False
)

print("\nRoot-cause analysis completed.")
print("All results saved in:", results_folder)