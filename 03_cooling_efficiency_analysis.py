import pandas as pd
import numpy as np
from pathlib import Path

folder = Path(
    r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended\Datasetr"
)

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

cols = [
    "Datetime",
    "CWL_SEC_LOAD",
    "OA_TEMP",
    "OA_TEMP_WB"
] + power_cols

files = [
    "ChillerPlant.csv",
    "ChillerPlant_bypass_leakage_025.csv",
    "ChillerPlant_chiller_fouling_065.csv",
    "ChillerPlant_coolingtower_fouling_065.csv"
]


def load_data(filename):

    df = pd.read_csv(
        folder / filename,
        usecols=cols
    )

    df["Datetime"] = pd.to_datetime(df["Datetime"])

    df["Total_Power"] = df[power_cols].sum(axis=1)

    return df[[
        "Datetime",
        "CWL_SEC_LOAD",
        "OA_TEMP",
        "OA_TEMP_WB",
        "Total_Power"
    ]]


normal = load_data(files[0])

for filename in files:

    df = normal if filename == files[0] else load_data(filename)

    print("\n" + "=" * 65)
    print("SCENARIO:", filename)

    print("\nCooling Load Statistics:")
    print(df["CWL_SEC_LOAD"].describe().round(3))

    print("\nZero Cooling Load Rows:",
          (df["CWL_SEC_LOAD"] == 0).sum())

    print("Negative Cooling Load Rows:",
          (df["CWL_SEC_LOAD"] < 0).sum())

    print("Mean Total Power:",
          round(df["Total_Power"].mean(), 3))

    print("Total Recorded Cooling Load:",
          round(df["CWL_SEC_LOAD"].sum(), 3))

    print("Total Recorded Power:",
          round(df["Total_Power"].sum(), 3))

    active = df[df["CWL_SEC_LOAD"] > 0]

    if active["Total_Power"].sum() > 0:

        ratio = (
            active["CWL_SEC_LOAD"].sum()
            / active["Total_Power"].sum()
        )

        print("Cooling-to-Power Ratio:",
              round(ratio, 4))

    if filename == files[0]:
        continue

    merged = normal.merge(
        df,
        on="Datetime",
        suffixes=("_normal", "_fault"),
        validate="one_to_one"
    )

    merged["Load_Diff_Pct"] = (
        (
            merged["CWL_SEC_LOAD_fault"]
            - merged["CWL_SEC_LOAD_normal"]
        ).abs()
        / merged["CWL_SEC_LOAD_normal"].replace(0, np.nan)
    ) * 100

    comparable = merged[
        (merged["CWL_SEC_LOAD_normal"] > 0)
        & (merged["CWL_SEC_LOAD_fault"] > 0)
        & (merged["Load_Diff_Pct"] <= 5)
        & (
            (merged["OA_TEMP_normal"]
             - merged["OA_TEMP_fault"]).abs() <= 0.5
        )
        & (
            (merged["OA_TEMP_WB_normal"]
             - merged["OA_TEMP_WB_fault"]).abs() <= 0.5
        )
    ]

    print("\nCOMPARABLE OPERATING CONDITIONS")

    print("Matched Rows:", len(merged))
    print("Comparable Rows:", len(comparable))

    print("Comparable Percentage:",
          round(len(comparable) / len(merged) * 100, 3))

    if not comparable.empty:

        expected = comparable["Total_Power_normal"].mean()
        actual = comparable["Total_Power_fault"].mean()

        print("Normal Mean Power:", round(expected, 3))
        print("Faulty Mean Power:", round(actual, 3))
        print("Power Difference:", round(actual - expected, 3))

        if expected > 0:
            print("Power Change %:",
                  round((actual - expected) / expected * 100, 3))