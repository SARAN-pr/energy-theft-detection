import pandas as pd
import numpy as np
import os

print("=" * 50)
print("  Phase 3 — Model Evaluation")
print("=" * 50)

# ── Load results ──────────────────────────────────
print("\n[1] Loading model results...")
results_path = os.path.expanduser(
    "~/energy_theft_detection/phase3_ml/results/theft_flags.csv"
)
df = pd.read_csv(results_path)
print(f"    Rows loaded : {len(df)}")

# ── Compare AI flags vs ground truth ─────────────
print("\n[2] Comparing AI predictions vs ground truth...")
df["ai_flagged"] = (df["risk_level"] == "High Risk").astype(int)
df["actual_theft"] = df["is_theft"].astype(int)

# ── Confusion matrix manually ─────────────────────
TP = len(df[(df["ai_flagged"] == 1) & (df["actual_theft"] == 1)])
TN = len(df[(df["ai_flagged"] == 0) & (df["actual_theft"] == 0)])
FP = len(df[(df["ai_flagged"] == 1) & (df["actual_theft"] == 0)])
FN = len(df[(df["ai_flagged"] == 0) & (df["actual_theft"] == 1)])

print(f"\n    Confusion Matrix:")
print(f"    ┌─────────────────────────────┐")
print(f"    │ True Positives  (TP): {TP:5d} │  ← Correctly caught thieves")
print(f"    │ True Negatives  (TN): {TN:5d} │  ← Correctly cleared normal")
print(f"    │ False Positives (FP): {FP:5d} │  ← Normal flagged by mistake")
print(f"    │ False Negatives (FN): {FN:5d} │  ← Thieves AI missed")
print(f"    └─────────────────────────────┘")

# ── Precision, Recall, Accuracy ──────────────────
precision = round(TP / (TP + FP) * 100, 2) if (TP + FP) > 0 else 0
recall    = round(TP / (TP + FN) * 100, 2) if (TP + FN) > 0 else 0
accuracy  = round((TP + TN) / len(df) * 100, 2)
f1        = round(2 * precision * recall / (precision + recall), 2) if (precision + recall) > 0 else 0

print(f"\n[3] Model Performance Scores:")
print(f"    Accuracy  : {accuracy}%  ← overall correct predictions")
print(f"    Precision : {precision}%  ← of flagged meters, how many truly stole")
print(f"    Recall    : {recall}%  ← of all thieves, how many we caught")
print(f"    F1 Score  : {f1}%  ← balance of precision and recall")

# ── Zone wise accuracy ────────────────────────────
print(f"\n[4] Zone wise theft detection:")
zone_summary = df.groupby("zone_id").agg(
    actual_thefts=("actual_theft", "sum"),
    ai_flagged=("ai_flagged", "sum"),
    total_records=("meter_id", "count")
).reset_index()
zone_summary["detection_rate"] = round(
    zone_summary["ai_flagged"] /
    zone_summary["actual_thefts"] * 100, 1
)
print(zone_summary.to_string(index=False))

# ── Top 10 highest risk meters ────────────────────
print(f"\n[5] Top 10 highest risk meters:")
top10 = df.groupby("meter_id").agg(
    zone=("zone_id", "first"),
    avg_prob=("theft_probability", "mean"),
    actual_theft=("actual_theft", "max")
).sort_values("avg_prob", ascending=False).head(10)
top10["correctly_caught"] = top10["actual_theft"].map(
    {1: "YES ✓", 0: "FALSE ALARM"}
)
print(top10[["zone", "avg_prob",
             "correctly_caught"]].round(2).to_string())

# ── Final verdict ─────────────────────────────────
print("\n" + "=" * 50)
print("  EVALUATION COMPLETE — Final Verdict")
print("=" * 50)
if accuracy >= 80:
    print(f"  Model performance : GOOD ✓")
elif accuracy >= 65:
    print(f"  Model performance : ACCEPTABLE")
else:
    print(f"  Model performance : NEEDS TUNING")
print(f"  Accuracy          : {accuracy}%")
print(f"  Precision         : {precision}%")
print(f"  Recall            : {recall}%")
print(f"  Thieves caught    : {TP} out of {TP+FN}")
print(f"  False alarms      : {FP}")
print("=" * 50)
