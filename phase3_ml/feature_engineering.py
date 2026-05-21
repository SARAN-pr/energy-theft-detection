import pandas as pd
import numpy as np
import os

print("=" * 50)
print("  Phase 3 — Feature Engineering")
print("=" * 50)

# ── Load data ─────────────────────────────────────
print("\n[1] Loading meter data...")
df = pd.read_csv(os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/hive_data.csv"
))
print(f"    Rows loaded : {len(df)}")

# ── Feature 1: Average consumption per meter ──────
print("\n[2] Calculating average consumption per meter...")
meter_avg = df.groupby("meter_id")["units_consumed_kwh"].mean()
df["meter_avg_consumption"] = df["meter_id"].map(meter_avg)

# ── Feature 2: Consumption drop % ────────────────
print("[3] Calculating consumption drop percentage...")
df["consumption_drop_pct"] = round(
    (df["meter_avg_consumption"] - df["units_consumed_kwh"])
    / (df["meter_avg_consumption"] + 1) * 100, 2
)

# ── Feature 3: Billing ratio ──────────────────────
print("[4] Calculating billing ratio...")
df["billing_ratio"] = round(
    df["billing_amount_inr"] /
    (df["units_consumed_kwh"] + 1), 2
)

# ── Feature 4: Consumption variance per meter ─────
print("[5] Calculating consumption variance...")
meter_std = df.groupby("meter_id")["units_consumed_kwh"].std()
df["consumption_variance"] = df["meter_id"].map(meter_std).fillna(0)

# ── Feature 5: Is low consumption flag ───────────
print("[6] Flagging low consumption months...")
df["is_low_consumption"] = (df["units_consumed_kwh"] < 50).astype(int)

# ── Feature 6: Monthly consumption rank ──────────
print("[7] Calculating monthly rank per meter...")
df["monthly_rank"] = df.groupby("meter_id")["units_consumed_kwh"].rank(pct=True)

# ── Show results ──────────────────────────────────
print("\n[8] Sample of engineered features:")
print(df[[
    "meter_id",
    "units_consumed_kwh",
    "meter_avg_consumption",
    "consumption_drop_pct",
    "billing_ratio",
    "is_low_consumption"
]].head(10).to_string())

# ── Check suspicious meters ───────────────────────
print("\n[9] Top 10 most suspicious meters by drop %:")
suspicious = df[df["consumption_drop_pct"] > 50].groupby("meter_id").agg(
    suspicious_months=("consumption_drop_pct", "count"),
    avg_drop_pct=("consumption_drop_pct", "mean"),
    zone=("zone_id", "first")
).sort_values("suspicious_months", ascending=False).head(10)
print(suspicious.round(2))

# ── Save featured data ────────────────────────────
print("\n[10] Saving featured data...")
out_path = os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/featured_data.csv"
)
df.to_csv(out_path, index=False)
print(f"     ✓ Saved to {out_path}")

print("\n" + "=" * 50)
print("  FEATURES READY — Summary")
print("=" * 50)
print(f"  Total rows         : {len(df)}")
print(f"  Total features     : {len(df.columns)}")
print(f"  New features added : 6")
print(f"  Suspicious flags   : {df['is_low_consumption'].sum()}")
print("=" * 50)
