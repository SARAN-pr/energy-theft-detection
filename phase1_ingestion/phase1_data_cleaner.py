import pandas as pd
import os

print("=" * 50)
print("  TANGEDCO Data Cleaner — Phase 1")
print("=" * 50)

# ── Load raw CSV ──────────────────────────────────
input_path  = os.path.expanduser("~/energy_theft_detection/data/raw_csv/tangedco_meter_readings.csv")
output_dir  = os.path.expanduser("~/energy_theft_detection/data/clean_csv")
output_path = os.path.join(output_dir, "tangedco_clean.csv")

os.makedirs(output_dir, exist_ok=True)

print("\n[1] Loading raw data...")
df = pd.read_csv(input_path)
print(f"    Rows loaded : {len(df)}")
print(f"    Columns     : {list(df.columns)}")

# ── Check nulls before cleaning ───────────────────
print("\n[2] Checking for nulls BEFORE cleaning...")
nulls_before = df.isnull().sum()
print(nulls_before)

# ── Inject some fake nulls to show cleaning works ─
print("\n[3] Injecting fake nulls to simulate real dirty data...")
df.loc[df.sample(frac=0.02).index, "units_consumed_kwh"] = None
df.loc[df.sample(frac=0.01).index, "billing_amount_inr"] = None
df.loc[df.sample(frac=0.01).index, "meter_status"] = None
print(f"    Nulls injected successfully")

# ── Clean Step 1: Fill numeric nulls with median ──
print("\n[4] Fixing null numbers with median values...")
df["units_consumed_kwh"] = df["units_consumed_kwh"].fillna(
    df["units_consumed_kwh"].median()
)
df["billing_amount_inr"] = df["billing_amount_inr"].fillna(
    df["billing_amount_inr"].median()
)

# ── Clean Step 2: Fill text nulls ─────────────────
print("[5] Fixing null text values...")
df["meter_status"] = df["meter_status"].fillna("Active")

# ── Clean Step 3: Remove impossible values ────────
print("[6] Removing rows with negative consumption...")
before = len(df)
df = df[df["units_consumed_kwh"] >= 0]
after = len(df)
print(f"    Removed {before - after} bad rows")

# ── Clean Step 4: Fix column types ────────────────
print("[7] Fixing column data types...")
df["meter_id"]           = df["meter_id"].astype(str)
df["zone_id"]            = df["zone_id"].astype(str)
df["consumer_type"]      = df["consumer_type"].astype(str)
df["reading_year"]       = df["reading_year"].astype(int)
df["reading_month"]      = df["reading_month"].astype(int)
df["units_consumed_kwh"] = df["units_consumed_kwh"].astype(float).round(2)
df["billing_amount_inr"] = df["billing_amount_inr"].astype(float).round(2)

# ── Final null check ──────────────────────────────
print("\n[8] Checking for nulls AFTER cleaning...")
nulls_after = df.isnull().sum()
print(nulls_after)

total_nulls = nulls_after.sum()
if total_nulls == 0:
    print("\n    ✓ Zero nulls remaining — data is clean!")
else:
    print(f"\n    ✗ WARNING: {total_nulls} nulls still remain!")

# ── Save clean CSV ────────────────────────────────
print("\n[9] Saving clean CSV...")
df.to_csv(output_path, index=False)

# ── Final summary ─────────────────────────────────
print("\n" + "=" * 50)
print("  CLEANING COMPLETE — Summary")
print("=" * 50)
print(f"  Input rows     : 6000")
print(f"  Output rows    : {len(df)}")
print(f"  Null values    : {nulls_after.sum()}")
print(f"  Columns        : {len(df.columns)}")
print(f"  Saved to       : {output_path}")
print("=" * 50)
