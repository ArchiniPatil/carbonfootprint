import pandas as pd
from pathlib import Path

folder = Path(r"C:\Users\adity\Desktop\sem 5\EDI\carbonfoot_extended\Datasetr")

files = sorted(folder.glob("*.csv"))

print("Total CSV files:", len(files))

for file in files:
    print(file.name)

df = pd.read_csv(folder / "ChillerPlant.csv", nrows=10000)

print("\nTotal Columns:", len(df.columns))

print("\nColumn Names:")
for i, col in enumerate(df.columns, 1):
    print(i, col)

print("\nFirst 5 Rows:")
print(df.head().to_string())

print("\nData Types:")
print(df.dtypes.to_string())

print("\nMissing Values in Sample:")
print(df.isnull().sum().to_string())

print("\nNumerical Summary:")
print(df.describe().T.to_string())