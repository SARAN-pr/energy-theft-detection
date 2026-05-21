import pandas as pd
import os

print("=" * 50)
print("  Phase 3 — Data Loader")
print("=" * 50)

# ── Load clean CSV (same data that's in Hive/HDFS) ─
print("\n[1] Loading clean meter data...")
csv_path = os.path.expanduser(
    "~/energy_theft_detection/data/clean_csv/tangedco_clean.csv"
)
df = pd.read_csv(csv_path)
print(f"    ✓ Data loaded successfully!")
print(f"    Total rows    : {len(df)}")
print(f"    Total columns : {len(df.columns)}")

# ── Show first 5 rows ─────────────────────────────
print("\n[2] First 5 rows of data:")
print(df.head())

# ── Show column types ─────────────────────────────
print("\n[3] Column details:")
print(df.dtypes)

# ── Basic stats ───────────────────────────────────
print("\n[4] Basic statistics:")
print(df[["units_consumed_kwh", "billing_amount_inr"]].describe().round(2))

# ── Zone breakdown ────────────────────────────────
print("\n[5] Records per zone:")
print(df["zone_id"].value_counts())

# ── Save for ML use ───────────────────────────────
print("\n[6] Saving data for ML model...")
out_path = os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/hive_data.csv"
)
df.to_csv(out_path, index=False)
print(f"    ✓ Saved to {out_path}")

print("\n" + "=" * 50)
print("  DATA LOAD COMPLETE — Ready for ML!")
print("=" * 50)
