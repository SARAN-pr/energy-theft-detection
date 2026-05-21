import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

print("=" * 50)
print("  Phase 3 — Isolation Forest Training")
print("=" * 50)

# ── Load featured data ────────────────────────────
print("\n[1] Loading featured data...")
df = pd.read_csv(os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/featured_data.csv"
))
print(f"    Rows loaded : {len(df)}")

# ── Pick features for the AI ──────────────────────
print("\n[2] Selecting features for the model...")
feature_cols = [
    "units_consumed_kwh",
    "billing_amount_inr",
    "meter_avg_consumption",
    "consumption_drop_pct",
    "billing_ratio",
    "consumption_variance",
    "is_low_consumption",
    "monthly_rank"
]
X = df[feature_cols].fillna(0)
print(f"    Features selected : {feature_cols}")

# ── Scale the features ────────────────────────────
print("\n[3] Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("    ✓ Scaling done!")

# ── Train Isolation Forest ────────────────────────
print("\n[4] Training Isolation Forest model...")
print("    This may take 30-60 seconds...")
model = IsolationForest(
    n_estimators=200,
    contamination=0.12,
    max_samples="auto",
    random_state=42
)
model.fit(X_scaled)
print("    ✓ Model trained successfully!")

# ── Generate anomaly scores ───────────────────────
print("\n[5] Generating anomaly scores...")
df["raw_score"] = model.decision_function(X_scaled)
df["prediction"] = model.predict(X_scaled)

# Convert to 0-100% theft probability
min_score = df["raw_score"].min()
max_score = df["raw_score"].max()
df["theft_probability"] = round(
    (1 - (df["raw_score"] - min_score) /
     (max_score - min_score)) * 100, 2
)

# Flag high risk meters
df["risk_level"] = pd.cut(
    df["theft_probability"],
    bins=[0, 40, 65, 100],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

# ── Show results ──────────────────────────────────
print("\n[6] Risk level breakdown:")
print(df["risk_level"].value_counts().to_string())

print("\n[7] Top 15 most suspicious meters:")
top_suspicious = df.groupby("meter_id").agg(
    zone=("zone_id", "first"),
    avg_theft_prob=("theft_probability", "mean"),
    high_risk_months=("risk_level",
                      lambda x: (x == "High Risk").sum()),
    avg_consumption=("units_consumed_kwh", "mean")
).sort_values("avg_theft_prob", ascending=False).head(15)
print(top_suspicious.round(2).to_string())

# ── Save model ────────────────────────────────────
print("\n[8] Saving trained model...")
model_dir = os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/saved_model"
)
os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(model_dir, "isolation_forest.pkl")
scaler_path = os.path.join(model_dir, "scaler.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
print(f"    ✓ Model saved  → {model_path}")
print(f"    ✓ Scaler saved → {scaler_path}")

# ── Save results ──────────────────────────────────
print("\n[9] Saving scored results...")
results_dir = os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/results"
)
os.makedirs(results_dir, exist_ok=True)
results_path = os.path.join(results_dir, "theft_flags.csv")
df.to_csv(results_path, index=False)
print(f"    ✓ Results saved → {results_path}")

# ── Final summary ─────────────────────────────────
high_risk = (df["risk_level"] == "High Risk").sum()
medium_risk = (df["risk_level"] == "Medium Risk").sum()
low_risk = (df["risk_level"] == "Low Risk").sum()

print("\n" + "=" * 50)
print("  MODEL TRAINING COMPLETE — Summary")
print("=" * 50)
print(f"  Total records    : {len(df)}")
print(f"  High risk rows   : {high_risk}")
print(f"  Medium risk rows : {medium_risk}")
print(f"  Low risk rows    : {low_risk}")
print(f"  Model saved at   : {model_path}")
print(f"  Results saved at : {results_path}")
print("=" * 50)
