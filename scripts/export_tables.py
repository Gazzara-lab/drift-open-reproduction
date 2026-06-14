#!/usr/bin/env python3
"""
export_tables.py - Produce the two convenience artifacts referenced in the README
from the canonical per-instance evaluation files:

  results/per_instance_predictions.csv   (one row per TELBench instance)
  results/aggregate_metrics.json         (overall macro/micro metrics, both settings)

These are derived strictly from results/bare_2507_1000_eval.json and
results/drift_2507_1000_eval.json - no external data required.

Usage:
    python scripts/export_tables.py
"""
import csv
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    bare = load(os.path.join(RES, "bare_2507_1000_eval.json"))
    drift = load(os.path.join(RES, "drift_2507_1000_eval.json"))
    bare_items = {it["case_id"]: it for it in bare["items"]}
    drift_items = {it["case_id"]: it for it in drift["items"]}
    ids = sorted(set(bare_items) & set(drift_items))

    # ---- per_instance_predictions.csv ----
    csv_path = os.path.join(RES, "per_instance_predictions.csv")
    cols = ["case_id", "gold_count",
            "bare_precision", "bare_recall", "bare_f1", "bare_pred_count",
            "drift_precision", "drift_recall", "drift_f1", "drift_pred_count",
            "delta_f1"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for cid in ids:
            b, d = bare_items[cid], drift_items[cid]
            wr.writerow([
                cid, b.get("gold_count"),
                round(b["precision"], 6), round(b["recall"], 6), round(b["f1"], 6), b["pred_count"],
                round(d["precision"], 6), round(d["recall"], 6), round(d["f1"], 6), d["pred_count"],
                round(d["f1"] - b["f1"], 6),
            ])
    print(f"wrote {csv_path} ({len(ids)} rows)")

    # ---- aggregate_metrics.json ----
    def agg(raw):
        return {k: raw[k] for k in (
            "case_count", "macro_precision", "macro_recall", "macro_f1",
            "micro_precision", "micro_recall", "micro_f1", "first_error_accuracy")}

    out = {
        "model": "Qwen3-235B-a22b-2507 (via OpenRouter)",
        "benchmark": "TELBench (n=1000)",
        "bare": agg(bare),
        "drift": agg(drift),
        "gaps_pp": {
            "macro_f1": round((drift["macro_f1"] - bare["macro_f1"]) * 100, 2),
            "macro_precision": round((drift["macro_precision"] - bare["macro_precision"]) * 100, 2),
            "macro_recall": round((drift["macro_recall"] - bare["macro_recall"]) * 100, 2),
            "micro_f1": round((drift["micro_f1"] - bare["micro_f1"]) * 100, 2),
            "first_error_accuracy": round((drift["first_error_accuracy"] - bare["first_error_accuracy"]) * 100, 2),
        },
        "original_gpt54_reference": {
            "source": "Wang et al. 2026, arXiv:2606.02060, Table 2 (GPT-5.4 auditor, Overall)",
            "bare_macro_f1": 0.3393,
            "drift_macro_f1": 0.5248,
            "f1_gap": 0.1855,
            "fea_drift": 0.2080,
        },
    }
    json_path = os.path.join(RES, "aggregate_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
