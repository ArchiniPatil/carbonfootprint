import pandas as pd
from pathlib import Path

folder = Path(
    r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended\Datasetr"
)

groups = {
    "Chillers": [
        f"CHL_POW_{i}" for i in range(1, 4)
    ],
    "Cooling Towers": [
        f"CT_POW_{i}" for i in range(1, 4)
    ],
    "Condenser Pumps": [
        f"CDWL_PM_POW_{i}" for i in range(1, 4)
    ],
    "Primary Pumps": [
        f"CWL_PRI_PM_POW_{i}" for i in range(1, 4)
    ],
    "Secondary Pumps": [
        f"CWL_SEC_PM_POW_{i}" for i in range(1, 3)
    ]
}

power_cols = [
    col for cols in groups.values() for col in cols
]

required_cols = [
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
    print("\nReading:", filename)

    df = pd.read_csv(
        folder / filename,
        usecols=required_cols
    )

    df["Datetime"] = pd.to_datetime(
        df["Datetime"], errors="coerce"
    )

    print("Rows:", len(df))
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate timestamps:",
          df["Datetime"].duplicated().sum())

    print("Start:", df["Datetime"].min())
    print("End:", df["Datetime"].max())

    print("Most common time intervals:")
    print(df["Datetime"].diff().value_counts().head(3))

    for name, cols in groups.items():
        df[name] = df[cols].sum(
            axis=1, min_count=len(cols)
        )

    df["Total_Power"] = df[power_cols].sum(
        axis=1, min_count=len(power_cols)
    )

    return df


normal = load_data(files[0])

print("\nNORMAL DATASET SUMMARY")
print(normal[list(groups) + ["Total_Power"]]
      .describe().round(3))

print("\nIndividual Machine Maximum Power")
print(normal[power_cols].max().round(3))

print("\nZero Cooling Load Rows:",
      (normal["CWL_SEC_LOAD"] == 0).sum())

for filename in files[1:]:

    faulty = load_data(filename)

    merged = normal.merge(
        faulty,
        on="Datetime",
        suffixes=("_normal", "_fault"),
        validate="one_to_one"
    )

    print("\n" + "=" * 60)
    print("FAULT:", filename)
    print("Matched timestamps:", len(merged))

    if merged.empty:
        continue

    results = []

    for name in list(groups) + ["Total_Power"]:

        expected = merged[f"{name}_normal"].mean()
        actual = merged[f"{name}_fault"].mean()

        difference = actual - expected

        percentage = (
            difference / expected * 100
            if abs(expected) > 1e-9 else float("nan")
        )

        results.append({
            "Equipment": name,
            "Normal Mean": expected,
            "Faulty Mean": actual,
            "Difference": difference,
            "Change %": percentage
        })

    print(pd.DataFrame(results)
          .round(3).to_string(index=False))

    print("\nOperating Condition Differences:")

    for col in ["CWL_SEC_LOAD", "OA_TEMP", "OA_TEMP_WB"]:
        diff = (
            merged[f"{col}_fault"]
            - merged[f"{col}_normal"]
        ).abs()

        print(col, "Mean absolute difference:",
              round(diff.mean(), 4))

    del faulty, merged