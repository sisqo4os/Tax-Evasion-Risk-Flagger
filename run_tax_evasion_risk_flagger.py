#!/usr/bin/env python3
# =========================================================
# Model  113: Tax Evasion Risk Flagger
# Domain : Finance & Crypto
# File   : tax_evasion_risk_flagger.onnx
# Output : tax_evasion_score
# =========================================================
# Flags individual tax returns with elevated evasion risk signals for audit prioritisation.
#
# Input features (shape [1, 5]):
#   [0] income_expense_ratio           — Unusual expense-to-income ratio 0–1
#   [1] offshore_assets                — Offshore asset declarations 0 or 1
#   [2] cash_income_fraction           — Cash income as fraction of total
#   [3] discrepancy_norm               — Year-on-year income discrepancy / 50%
#   [4] high_risk_industry             — Operates in cash-heavy industry 0 or 1
#
# Score < 0.5 → LOW AUDIT RISK ✅
# Score ≥ 0.5 → HIGH AUDIT RISK 🚨
#
# Run : py run_tax_evasion_risk_flagger.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tax_evasion_risk_flagger.onnx")

print(f"\nLoading tax_evasion_risk_flagger.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH AUDIT RISK 🚨" if score >= 0.5 else "LOW AUDIT RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Tax Evasion Risk Flagger — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Salaried employee", "values": [0.1, 0.0, 0.0, 0.1, 0.0], "expected": "LOW RISK"},
    {"label": "Cash business offshore assets", "values": [0.8, 1.0, 0.9, 0.8, 1.0], "expected": "HIGH RISK"},
    {"label": "Self-employed borderline", "values": [0.5, 0.0, 0.4, 0.5, 0.5], "expected": "HIGH RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: income_expense_ratio, offshore_assets, cash_income_fraction, discrepancy_norm, high_risk_industry\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
