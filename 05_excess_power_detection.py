import pandas as pd
import numpy as np
import joblib
from pathlib import Path

folder = Path(
    r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended\Datasetr"
)

models_folder = folder.parent / "Models"
results_folder = folder.parent / "Results"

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

features = joblib.load(
    models_folder / "features.joblib"
)

models = {
    machine: joblib.load(
        models_folder / f"{machine}.joblib"
    )
    for machine in power_cols
}

normal = pd.read_csv(
    results_folder / "normal_predictions.csv"
)

normal["Datetime"] = pd.to_datetime(normal["Datetime"])

# Separate calibration and evaluation months
calibration = normal[
    normal["Datetime"].dt.month % 2 == 1
].copy()

evaluation = normal[
    normal["Datetime"].dt.month % 2 == 0
].copy()

thresholds = {}

for machine in power_cols:

    residual = (
        calibration[f"{machine}_Actual"]
        - calibration[f"{machine}_Predicted"]
    )

    thresholds[machine] = max(
        residual.quantile(0.99), 0
    )

total_residual = (
    calibration["Total_Power"]
    - calibration["Predicted_Total_Power"]
)

plant_threshold = max(
    total_residual.quantile(0.99), 0
)

print("PLANT ANOMALY THRESHOLD:",
      round(plant_threshold, 4))

print("\nMACHINE ANOMALY THRESHOLDS")

for machine, threshold in thresholds.items():
    print(machine, round(threshold, 4))

normal_residual = (
    evaluation["Total_Power"]
    - evaluation["Predicted_Total_Power"]
)

print("\nNormal evaluation false alarm %:",
      round(
          (normal_residual > plant_threshold).mean() * 100,
          3
      ))

files = [
    "ChillerPlant_chiller_fouling_065.csv",
    "ChillerPlant_coolingtower_fouling_065.csv"
]

summary = []

for filename in files:

    print("\n" + "=" * 65)
    print("SCENARIO:", filename)

    df = pd.read_csv(
        folder / filename,
        usecols=[
            "Datetime",
            "OA_TEMP",
            "OA_TEMP_WB",
            "CWL_SEC_LOAD"
        ] + power_cols
    )

    df["Datetime"] = pd.to_datetime(df["Datetime"])

    # Use only held-out evaluation weeks
    df = df[
        df["Datetime"].dt.day.between(15, 21)
        & (df["Datetime"].dt.month % 2 == 0)
    ].copy()

    df["Hour"] = df["Datetime"].dt.hour
    df["DayOfYear"] = df["Datetime"].dt.day_of_year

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

    X = df[features]

    result = df[[
        "Datetime",
        "CWL_SEC_LOAD",
        "OA_TEMP",
        "OA_TEMP_WB"
    ]].copy()

    machine_summary = []

    for machine in power_cols:

        predicted = np.maximum(
            models[machine].predict(X), 0
        )

        actual = df[machine].values
        residual = actual - predicted

        result[f"{machine}_Actual"] = actual
        result[f"{machine}_Predicted"] = predicted
        result[f"{machine}_Residual"] = residual

        result[f"{machine}_Anomaly"] = (
            residual > thresholds[machine]
        ).astype(int)

        machine_summary.append({
            "Machine": machine,
            "Actual_Mean": actual.mean(),
            "Predicted_Mean": predicted.mean(),
            "Mean_Residual": residual.mean(),
            "Anomaly_Pct": (
                residual > thresholds[machine]
            ).mean() * 100
        })

    result["Actual_Total_Power"] = result[
        [f"{m}_Actual" for m in power_cols]
    ].sum(axis=1)

    result["Predicted_Total_Power"] = result[
        [f"{m}_Predicted" for m in power_cols]
    ].sum(axis=1)

    result["Total_Residual"] = (
        result["Actual_Total_Power"]
        - result["Predicted_Total_Power"]
    )

    result["Plant_Anomaly"] = (
        result["Total_Residual"] > plant_threshold
    ).astype(int)

    actual_mean = result["Actual_Total_Power"].mean()
    predicted_mean = result["Predicted_Total_Power"].mean()

    print("Evaluation rows:", len(result))
    print("Actual Mean Power:", round(actual_mean, 3))
    print("Predicted Mean Power:", round(predicted_mean, 3))

    print("Mean Power Residual:",
          round(actual_mean - predicted_mean, 3))

    print("Power Difference %:",
          round(
              (actual_mean - predicted_mean)
              / predicted_mean * 100, 3
          ))

    print("Plant Anomaly %:",
          round(result["Plant_Anomaly"].mean() * 100, 3))

    machine_df = pd.DataFrame(machine_summary)

    machine_df = machine_df.sort_values(
        "Mean_Residual", ascending=False
    )

    print("\nMACHINE-WISE RESULTS")
    print(machine_df.round(3).to_string(index=False))

    scenario = Path(filename).stem

    result.to_csv(
        results_folder / f"{scenario}_predictions.csv",
        index=False
    )

    machine_df.to_csv(
        results_folder / f"{scenario}_machine_summary.csv",
        index=False
    )

    summary.append({
        "Scenario": scenario,
        "Actual_Mean_Power": actual_mean,
        "Predicted_Mean_Power": predicted_mean,
        "Mean_Residual": actual_mean - predicted_mean,
        "Anomaly_Pct":
            result["Plant_Anomaly"].mean() * 100
    })

pd.DataFrame(summary).to_csv(
    results_folder / "excess_power_summary.csv",
    index=False
)

print("\nAll results saved successfully.")