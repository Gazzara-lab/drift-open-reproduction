#!/usr/bin/env python3
"""
verify_numbers.py - Self-contained verification of the headline statistics
reported in "Reproducing DRIFT with Open-Source Models".

It recomputes every overall number (paper Table 1 and the statistics section)
directly from the two per-instance evaluation files in results/ and checks them
against:
  (a) the aggregate metrics embedded in each *_eval.json, and
  (b) the published values in results/statistics_data.json.

This script requires NO external data: TELBench is not needed to reproduce the
overall figures. The subgroup breakdowns depend on TELBench metadata and are
re-verified by recompute_stats.py once TELBench is downloaded (see reproduction.md).

Usage:
    python scripts/verify_numbers.py

Exit code 0 = all checks passed; 1 = at least one mismatch.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")

# Published values being verified (from results/statistics_data.json and the paper).
EXPECTED = {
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


def main():
    bare_raw, bare = load_items(os.path.join(RES, "bare_2507_1000_eval.json"))
    drift_raw, drift = load_items(os.path.join(RES, "drift_2507_1000_eval.json"))

    ids = sorted(set(bare) & set(drift))
    bare_f1 = np.array([bare[i]["f1"] for i in ids])
    drift_f1 = np.array([drift[i]["f1"] for i in ids])
    deltas = drift_f1 - bare_f1

    checks = []

    def add(name, got, exp, ok):
        checks.append((name, got, exp, ok))

    def num(name, got, exp, tol=5e-4):
        add(name, got, exp, abs(got - exp) <= tol)

    add("n (paired instances)", len(ids), EXPECTED["n"], len(ids) == EXPECTED["n"])

    bm, dm = float(bare_f1.mean()), float(drift_f1.mean())
    num("BARE macro F1", bm, EXPECTED["bare_macro_f1"])
    num("DRIFT macro F1", dm, EXPECTED["drift_macro_f1"])
    num("BARE macro F1 == json aggregate", bm, bare_raw["macro_f1"], 1e-6)
    num("DRIFT macro F1 == json aggregate", dm, drift_raw["macro_f1"], 1e-6)
    num("F1 gap (DRIFT - BARE)", dm - bm, EXPECTED["gap"])

    w = stats.wilcoxon(drift_f1, bare_f1, alternative="two-sided")
    add("Wilcoxon W", float(w.statistic), EXPECTED["wilcoxon_W"],
        abs(float(w.statistic) - EXPECTED["wilcoxon_W"]) <= 0.6)
    lp_got, lp_exp = math.log10(w.pvalue), math.log10(EXPECTED["wilcoxon_p_twosided"])
    add("Wilcoxon log10(p two-sided)", round(lp_got, 2), round(lp_exp, 2),
        abs(lp_got - lp_exp) <= 1.0)

    np.random.seed(42)
    boot = np.array([np.random.choice(deltas, size=len(deltas), replace=True).mean()
                     for _ in range(10000)])
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    num("bootstrap CI low (seed=42)", lo, EXPECTED["bootstrap_ci_low"], 2e-3)
    num("bootstrap CI high (seed=42)", hi, EXPECTED["bootstrap_ci_high"], 2e-3)

    d = float(deltas.mean() / deltas.std(ddof=1))
    num("Cohen's d (paired)", d, EXPECTED["cohens_d"])

    add("DRIFT wins", int((deltas > 0).sum()), EXPECTED["wins_drift"],
        int((deltas > 0).sum()) == EXPECTED["wins_drift"])
    add("BARE wins", int((deltas < 0).sum()), EXPECTED["wins_bare"],
        int((deltas < 0).sum()) == EXPECTED["wins_bare"])
    add("Ties", int((deltas == 0).sum()), EXPECTED["ties"],
        int((deltas == 0).sum()) == EXPECTED["ties"])

    bz = sum(1 for i in ids if bare[i]["pred_count"] == 0)
    dz = sum(1 for i in ids if drift[i]["pred_count"] == 0)
    add("BARE zero-prediction count", bz, EXPECTED["bare_zero_pred"], bz == EXPECTED["bare_zero_pred"])
    add("DRIFT zero-prediction count", dz, EXPECTED["drift_zero_pred"], dz == EXPECTED["drift_zero_pred"])

    print("=" * 80)
    print("HEADLINE VERIFICATION - recomputed from results/*_eval.json (no external data)")
    print("=" * 80)
    print(f"{'check':42s} {'recomputed':>13s} {'expected':>13s}  result")
    print("-" * 80)
    all_ok = True
    for name, got, exp, ok in checks:
        all_ok = all_ok and ok
        gs = f"{got:.4f}" if isinstance(got, float) else str(got)
        es = f"{exp:.4f}" if isinstance(exp, float) else str(exp)
        print(f"{name:42s} {gs:>13s} {es:>13s}  {'PASS' if ok else 'FAIL'}")
    print("-" * 80)

    print("\nCross-model comparison vs original (Wang et al., 2026; Table 2, GPT-5.4 auditor row):")
    print(f"  original bare  F1 = {ORIGINAL_GPT54['bare_overall_f1']:.4f}   this work bare  F1 = {bm:.4f}")
    print(f"  original DRIFT F1 = {ORIGINAL_GPT54['drift_overall_f1']:.4f}   this work DRIFT F1 = {dm:.4f}")
    print(f"  original F1 gap   = {ORIGINAL_GPT54['f1_gap']:.4f}   this work F1 gap   = {dm - bm:.4f}")
    print("  (original values independently confirmed; see paper_comparison/original_values_checked.md)")
    print("=" * 80)
    print("RESULT:", "ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
