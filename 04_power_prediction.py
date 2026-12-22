import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

folder = Path(
    r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended\Datasetr"
)

models_folder = folder.parent / "Models"
results_folder = folder.parent / "Results"

models_folder.mkdir(exist_ok=True)
results_folder.mkdir(exist_ok=True)

power_cols = [
    f"{prefix}_{i}"
    for prefix, count in [
        ("CHL_POW", 3),
        ("CT_POW", 3),
        ("CDWL_PM_POW", 3),
        ("CWL_PRI_PM_POW", 3),
        ("CWL_SEC_PM_POW", 2)
    ]
    for i in range(1, count + 1)
]

required_cols = [
    "Datetime",
    "OA_TEMP",
    "OA_TEMP_WB",
    "CWL_SEC_LOAD"
] + power_cols

print("Loading normal dataset...")

df = pd.read_csv(
    folder / "ChillerPlant.csv",
    usecols=required_cols
)

df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime")

print("Original rows:", len(df))

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

df["Hour"] = df["Datetime"].dt.hour
df["DayOfYear"] = df["Datetime"].dt.dayofyear

df["Hour_Sin"] = np.sin(
    2 * np.pi * df["Hour"] / 24
)

df["Hour_Cos"] = np.cos(
    2 * np.pi * df["Hour"] / 24
)

df["Day_Sin"] = np.sin(
    2 * np.pi * df["DayOfYear"] / 365
)

df["Day_Cos"] = np.cos(
    2 * np.pi * df["DayOfYear"] / 365
)

features = [
    "OA_TEMP",
    "OA_TEMP_WB",
    "CWL_SEC_LOAD",
    "Hour_Sin",
    "Hour_Cos",
    "Day_Sin",
    "Day_Cos"
]

df["Total_Power"] = df[power_cols].sum(axis=1)

# Hold out one complete week per month for testing
test_mask = df["Datetime"].dt.day.between(15, 21)

train = df[~test_mask].copy()
test = df[test_mask].copy()

X_train = train[features]
X_test = test[features]

print("\nTraining rows:", len(train))
print("Testing rows:", len(test))

predictions = test[
    ["Datetime", "Total_Power"]
].copy()

metrics = []

for index, machine in enumerate(power_cols, 1):

    print(f"\n[{index}/14] Training {machine}")

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=4
    )

    model.fit(
        X_train,
        train[machine]
    )

    predicted = np.maximum(
        model.predict(X_test), 0
    )

    predictions[f"{machine}_Actual"] = (
        test[machine].values
    )

    predictions[f"{machine}_Predicted"] = predicted

    mae = mean_absolute_error(
        test[machine], predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            test[machine], predicted
        )
    )

    r2 = r2_score(
        test[machine], predicted
    )

    metrics.append({
        "Machine": machine,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    joblib.dump(
        model,
        models_folder / f"{machine}.joblib"
    )

predicted_cols = [
    f"{machine}_Predicted"
    for machine in power_cols
]

predictions["Predicted_Total_Power"] = (
    predictions[predicted_cols].sum(axis=1)
)

actual = predictions["Total_Power"]
predicted = predictions["Predicted_Total_Power"]

print("\nTOTAL PLANT PERFORMANCE")

print("MAE:",
      mean_absolute_error(actual, predicted))

print("RMSE:",
      np.sqrt(mean_squared_error(actual, predicted)))

print("R2:",
      r2_score(actual, predicted))

# Simple baseline for comparison
baseline = LinearRegression()

baseline.fit(
    X_train,
    train["Total_Power"]
)

baseline_pred = np.maximum(
    baseline.predict(X_test), 0
)

print("\nLINEAR REGRESSION BASELINE")

print("MAE:",
      mean_absolute_error(actual, baseline_pred))

print("RMSE:",
      np.sqrt(mean_squared_error(actual, baseline_pred)))

print("R2:",
      r2_score(actual, baseline_pred))

pd.DataFrame(metrics).to_csv(
    results_folder / "model_metrics.csv",
    index=False
)

predictions.to_csv(
    results_folder / "normal_predictions.csv",
    index=False
)

joblib.dump(
    features,
    models_folder / "features.joblib"
)

print("\nAll 14 models saved successfully.")
print("Results saved in:", results_folder)