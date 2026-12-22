import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(
    r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended"
)

results = base / "Results"
graphs = base / "Graphs"
graphs.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_graph(name):
    plt.tight_layout()
    plt.savefig(graphs / name, dpi=300,
                bbox_inches="tight")
    plt.close()
    print("Saved:", name)


# GRAPH 1: Normal actual vs predicted over time

normal = pd.read_csv(
    results / "normal_predictions.csv"
)

normal["Datetime"] = pd.to_datetime(
    normal["Datetime"]
)

sample = normal[
    normal["Datetime"].dt.month.eq(7)
    & normal["Datetime"].dt.day.eq(15)
].sort_values("Datetime")

plt.figure(figsize=(14, 5))

plt.plot(
    sample["Datetime"],
    sample["Total_Power"],
    label="Actual Power",
    color="#2563EB"
)

plt.plot(
    sample["Datetime"],
    sample["Predicted_Total_Power"],
    label="Predicted Power",
    color="#F97316",
    linestyle="--"
)

plt.title("Normal Plant: Actual vs Predicted Power")
plt.xlabel("Time")
plt.ylabel("Power (dataset units)")
plt.legend()
plt.grid(alpha=0.2)
plt.xticks(rotation=30)

save_graph("01_normal_actual_vs_predicted.png")


# GRAPH 2: Prediction scatter plot

plt.figure(figsize=(7, 7))

plt.scatter(
    normal["Total_Power"],
    normal["Predicted_Total_Power"],
    alpha=0.15,
    s=5,
    color="#2563EB"
)

limit = max(
    normal["Total_Power"].max(),
    normal["Predicted_Total_Power"].max()
)

plt.plot(
    [0, limit],
    [0, limit],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Power")
plt.ylabel("Predicted Power")
plt.title("XGBoost Prediction Performance")
plt.legend()
plt.axis("equal")
plt.grid(alpha=0.2)

save_graph("02_prediction_accuracy.png")


# Fault scenario files

scenarios = {
    "Chiller Fouling":
        "ChillerPlant_chiller_fouling_065",

    "Cooling Tower Fouling":
        "ChillerPlant_coolingtower_fouling_065"
}

machine_names = {
    "CHL_POW": "Chiller",
    "CT_POW": "Cooling Tower",
    "CDWL_PM_POW": "Condenser Pump",
    "CWL_PRI_PM_POW": "Primary Pump",
    "CWL_SEC_PM_POW": "Secondary Pump"
}


def readable_name(machine):
    prefix, number = machine.rsplit("_", 1)
    return machine_names.get(prefix, prefix) + " " + number


for title, filename in scenarios.items():

    df = pd.read_csv(
        results / f"{filename}_predictions.csv"
    )

    df["Datetime"] = pd.to_datetime(df["Datetime"])

    summary = pd.read_csv(
        results / f"{filename}_machine_summary.csv"
    )

    summary["Machine_Name"] = (
        summary["Machine"].apply(readable_name)
    )

    # GRAPH 3 and 4: Faulty plant time series

    sample = df[
        df["Datetime"].dt.month.eq(8)
        & df["Datetime"].dt.day.eq(15)
    ].sort_values("Datetime")

    plt.figure(figsize=(14, 5))

    plt.plot(
        sample["Datetime"],
        sample["Actual_Total_Power"],
        label="Actual Power",
        color="#DC2626"
    )

    plt.plot(
        sample["Datetime"],
        sample["Predicted_Total_Power"],
        label="Expected Power",
        color="#2563EB",
        linestyle="--"
    )

    plt.fill_between(
        sample["Datetime"],
        sample["Actual_Total_Power"],
        sample["Predicted_Total_Power"],
        where=(
            sample["Actual_Total_Power"]
            > sample["Predicted_Total_Power"]
        ),
        color="#DC2626",
        alpha=0.15,
        label="Positive Power Residual"
    )

    plt.title(f"{title}: Actual vs Expected Power")
    plt.xlabel("Time")
    plt.ylabel("Power (dataset units)")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.xticks(rotation=30)

    save_graph(f"{filename}_timeseries.png")


    # Machine-wise actual vs predicted

    x = np.arange(len(summary))
    width = 0.38

    plt.figure(figsize=(15, 6))

    plt.bar(
        x - width / 2,
        summary["Predicted_Mean"],
        width,
        label="Predicted Power",
        color="#2563EB"
    )

    plt.bar(
        x + width / 2,
        summary["Actual_Mean"],
        width,
        label="Actual Power",
        color="#F97316"
    )

    plt.xticks(
        x,
        summary["Machine_Name"],
        rotation=45,
        ha="right"
    )

    plt.title(f"{title}: Machine-wise Power Consumption")
    plt.ylabel("Mean Power (dataset units)")
    plt.legend()
    plt.grid(axis="y", alpha=0.2)

    save_graph(f"{filename}_machine_comparison.png")


    # Machine-wise positive and negative residuals

    summary = summary.sort_values("Mean_Residual")

    colors = [
        "#DC2626" if value > 0 else "#16A34A"
        for value in summary["Mean_Residual"]
    ]

    plt.figure(figsize=(10, 7))

    plt.barh(
        summary["Machine_Name"],
        summary["Mean_Residual"],
        color=colors
    )

    plt.axvline(0, color="black", linewidth=1)

    plt.title(f"{title}: Machine-wise Power Residual")
    plt.xlabel("Actual - Predicted Power")
    plt.grid(axis="x", alpha=0.2)

    save_graph(f"{filename}_power_residual.png")


# GRAPH: Model comparison

metrics = ["MAE", "RMSE"]
linear = [37.9927, 45.9586]
xgboost = [18.2316, 30.8710]

x = np.arange(len(metrics))

plt.figure(figsize=(8, 5))

plt.bar(
    x - 0.18, linear, 0.36,
    label="Linear Regression",
    color="#94A3B8"
)

plt.bar(
    x + 0.18, xgboost, 0.36,
    label="XGBoost",
    color="#2563EB"
)

plt.xticks(x, metrics)
plt.ylabel("Prediction Error")
plt.title("Model Performance Comparison")
plt.legend()

save_graph("09_model_comparison.png")


# GRAPH: Comparable cooling conditions

x = np.arange(2)

plt.figure(figsize=(9, 5))

plt.bar(
    x - 0.18,
    [235.257, 176.527],
    0.36,
    label="Normal",
    color="#2563EB"
)

plt.bar(
    x + 0.18,
    [274.771, 180.327],
    0.36,
    label="Faulty",
    color="#DC2626"
)

plt.xticks(
    x,
    ["Chiller Fouling", "Cooling Tower Fouling"]
)

plt.ylabel("Mean Power (dataset units)")
plt.title("Power Under Comparable Cooling Conditions")
plt.legend()

save_graph("10_comparable_cooling_conditions.png")

print("\nAll graphs generated successfully.")
print("Location:", graphs)