#!/usr/bin/env python3
"""
verify_numbers.py - Self-contained verification of the headline statistics
reported in "Reproducing DRIFT with Open-Source Models".

It recomputes every overall number directly from the per-instance evaluation
files in results/ for BOTH open-source auditor models, and checks them against
the published values:
  - Qwen3-235B-a22b-2507  (1st reproduction)
  - DeepSeek-V3-0324      (2nd reproduction)

It also prints the original paper's GPT-5.4 row for cross-model comparison.

This script requires NO external data: TELBench is not needed to reproduce the
overall figures. The subgroup breakdowns depend on TELBench metadata and are
re-verified by recompute_stats.py once TELBench is downloaded (see reproduction.md).

Usage:
    python scripts/verify_numbers.py

Exit code 0 = all checks passed (both models); 1 = at least one mismatch.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")

# Per-model published values being verified, each with its per-instance eval files.
# Qwen values are from results/statistics_data.json; DeepSeek values from
# results/statistics_data_deepseek.json (both recomputed from the raw eval JSONs).
MODELS = {
    "Qwen3-235B-a22b-2507 (1st reproduction)": {
        "bare": "bare_2507_1000_eval.json",
        "drift": "drift_2507_1000_eval.json",
        "expected": {
            "n": 1000,
            "bare_macro_f1": 0.2003,
            "drift_macro_f1": 0.4991,
            "gap": 0.2989,
            "wilcoxon_W": 18277.5,
            "wilcoxon_p_twosided": 3.81e-87,
            "bootstrap_ci_low": 0.2756,
            "bootstrap_ci_high": 0.3225,
            "cohens_d": 0.7995,
            "wins_drift": 617,
            "wins_bare": 94,
            "ties": 289,
            "bare_zero_pred": 498,
            "drift_zero_pred": 5,
        },
    },
    "DeepSeek-V3-0324 (2nd reproduction)": {
        "bare": "bare_deepseekv3_1000_eval.json",
        "drift": "drift_deepseekv3_1000_eval.json",
        "expected": {
            "n": 1000,
            "bare_macro_f1": 0.2583,
            "drift_macro_f1": 0.4897,
            "gap": 0.2314,
            "wilcoxon_W": 25962.0,
            "wilcoxon_p_twosided": 2.89e-68,
            "bootstrap_ci_low": 0.2092,
            "bootstrap_ci_high": 0.2531,
            "cohens_d": 0.6548,
            "wins_drift": 558,
            "wins_bare": 119,
            "ties": 323,
            "bare_zero_pred": 211,
            "drift_zero_pred": 4,
        },
    },
}

# Original paper (Wang et al., 2026), Table 2, GPT-5.4 auditor row.
# Independently confirmed against arXiv:2606.02060 (see paper_comparison/original_values_checked.md).
ORIGINAL_GPT54 = {
    "bare_overall_f1": 0.3393,
    "drift_overall_f1": 0.5248,
    "f1_gap": 0.1855,
    "fea_drift": 0.2080,
}


def load_items(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data, {it["case_id"]: it for it in data["items"]}


def verify_model(label, cfg):
    exp = cfg["expected"]
    bare_raw, bare = load_items(os.path.join(RES, cfg["bare"]))
    drift_raw, drift = load_items(os.path.join(RES, cfg["drift"]))

    ids = sorted(set(bare) & set(drift))
    bare_f1 = np.array([bare[i]["f1"] for i in ids])
    drift_f1 = np.array([drift[i]["f1"] for i in ids])
    deltas = drift_f1 - bare_f1

    checks = []

    def add(name, got, exp_v, ok):
        checks.append((name, got, exp_v, ok))

    def num(name, got, exp_v, tol=5e-4):
        add(name, got, exp_v, abs(got - exp_v) <= tol)

    add("n (paired instances)", len(ids), exp["n"], len(ids) == exp["n"])

    bm, dm = float(bare_f1.mean()), float(drift_f1.mean())
    num("BARE macro F1", bm, exp["bare_macro_f1"])
    num("DRIFT macro F1", dm, exp["drift_macro_f1"])
    num("BARE macro F1 == json aggregate", bm, bare_raw["macro_f1"], 1e-6)
    num("DRIFT macro F1 == json aggregate", dm, drift_raw["macro_f1"], 1e-6)
    num("F1 gap (DRIFT - BARE)", dm - bm, exp["gap"])

    w = stats.wilcoxon(drift_f1, bare_f1, alternative="two-sided")
    add("Wilcoxon W", float(w.statistic), exp["wilcoxon_W"],
        abs(float(w.statistic) - exp["wilcoxon_W"]) <= 0.6)
    lp_got, lp_exp = math.log10(w.pvalue), math.log10(exp["wilcoxon_p_twosided"])
    add("Wilcoxon log10(p two-sided)", round(lp_got, 2), round(lp_exp, 2),
        abs(lp_got - lp_exp) <= 1.0)

    np.random.seed(42)
    boot = np.array([np.random.choice(deltas, size=len(deltas), replace=True).mean()
                     for _ in range(10000)])
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    num("bootstrap CI low (seed=42)", lo, exp["bootstrap_ci_low"], 2e-3)
    num("bootstrap CI high (seed=42)", hi, exp["bootstrap_ci_high"], 2e-3)

    d = float(deltas.mean() / deltas.std(ddof=1))
    num("Cohen's d (paired)", d, exp["cohens_d"])

    add("DRIFT wins", int((deltas > 0).sum()), exp["wins_drift"],
        int((deltas > 0).sum()) == exp["wins_drift"])
    add("BARE wins", int((deltas < 0).sum()), exp["wins_bare"],
        int((deltas < 0).sum()) == exp["wins_bare"])
    add("Ties", int((deltas == 0).sum()), exp["ties"],
        int((deltas == 0).sum()) == exp["ties"])

    bz = sum(1 for i in ids if bare[i]["pred_count"] == 0)
    dz = sum(1 for i in ids if drift[i]["pred_count"] == 0)
    add("BARE zero-prediction count", bz, exp["bare_zero_pred"], bz == exp["bare_zero_pred"])
    add("DRIFT zero-prediction count", dz, exp["drift_zero_pred"], dz == exp["drift_zero_pred"])

    print("=" * 80)
    print(f"MODEL: {label}")
    print(f"  files: results/{cfg['bare']} , results/{cfg['drift']}")
    print("=" * 80)
    print(f"{'check':42s} {'recomputed':>13s} {'expected':>13s}  result")
    print("-" * 80)
    all_ok = True
    for name, got, exp_v, ok in checks:
        all_ok = all_ok and ok
        gs = f"{got:.4f}" if isinstance(got, float) else str(got)
        es = f"{exp_v:.4f}" if isinstance(exp_v, float) else str(exp_v)
        print(f"{name:42s} {gs:>13s} {es:>13s}  {'PASS' if ok else 'FAIL'}")
    print(f"  cross-model vs GPT-5.4 (paper Table 2): "
          f"bare {ORIGINAL_GPT54['bare_overall_f1']:.4f} / drift {ORIGINAL_GPT54['drift_overall_f1']:.4f}"
          f"   |   this model: bare {bm:.4f} / drift {dm:.4f}")
    print("-" * 80)
    return all_ok


def main():
    overall_ok = True
    for label, cfg in MODELS.items():
        overall_ok = verify_model(label, cfg) and overall_ok
        print()
    print("=" * 80)
    print("RESULT:", "ALL CHECKS PASSED (both models)" if overall_ok else "SOME CHECKS FAILED")
    print("(Original GPT-5.4 row independently confirmed; see paper_comparison/original_values_checked.md)")
    print("=" * 80)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
