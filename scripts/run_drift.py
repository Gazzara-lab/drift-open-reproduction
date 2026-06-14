#!/usr/bin/env python3
"""
run_drift.py - Thin, honest wrapper that reproduces our two evaluation runs.

IMPORTANT: This wrapper does NOT reimplement DRIFT. The evaluation engine is the
official, unmodified DRIFT v0.1.0 package (NJU-LINK/DRIFT, commit
1280b373b5af1954bf0577bf6d58b38e1bce341e). Our only change is substituting the
auditor model: where the original uses GPT-5.4 via the OpenAI Responses API, we
point the same pipeline at Qwen3-235B-a22b-2507 through OpenRouter's
OpenAI-compatible endpoint.

What this script does:
  1. Reads configs/qwen3_235b_openrouter.yaml.
  2. Exports the OpenAI-compatible environment so the upstream DRIFT client talks
     to OpenRouter (base URL + API key + model).
  3. Invokes the upstream commands declared in the config, once per setting
     (bare, drift).

Prerequisites (see reproduction.md):
  - Upstream DRIFT installed at the pinned commit:  pip install -e .  inside a
    checkout of NJU-LINK/DRIFT at 1280b373b5af.
  - TELBench downloaded and decrypted (HuggingFace: NJU-LINK/TELBench).
  - OPENROUTER_API_KEY set in the environment.

The exact upstream CLI flags live in the config (commands:) so this file makes no
hidden assumptions; confirm them against the DRIFT v0.1.0 README before running.

Usage:
    python scripts/run_drift.py --setting bare
    python scripts/run_drift.py --setting drift
    python scripts/run_drift.py --setting all
"""
import argparse
import os
import shlex
import subprocess
import sys

try:
    import yaml
except ImportError:
    sys.exit("pyyaml is required: pip install pyyaml")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(BASE, "configs", "qwen3_235b_openrouter.yaml")


def build_env(cfg):
    env = os.environ.copy()
    key_var = cfg["provider"].get("api_key_env", "OPENROUTER_API_KEY")
    api_key = os.environ.get(key_var)
    if not api_key:
        sys.exit(f"Environment variable {key_var} is not set.")
    # The upstream DRIFT client is OpenAI-compatible; point it at OpenRouter.
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_BASE_URL"] = cfg["provider"]["base_url"]
    env["DRIFT_MODEL"] = cfg["model"]["name"]
    return env


def run_setting(cfg, setting, env):
    cmd = cfg["commands"].get(setting)
    if not cmd:
        sys.exit(f"No command defined for setting '{setting}' in {CONFIG}")
    print(f"\n=== running setting: {setting} ===")
    print(f"$ {cmd}\n")
    return subprocess.call(shlex.split(cmd), cwd=BASE, env=env)


def main():
    ap = argparse.ArgumentParser(description="Reproduce DRIFT/bare evaluation via OpenRouter.")
    ap.add_argument("--setting", choices=["bare", "drift", "all"], default="all")
    args = ap.parse_args()

    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env = build_env(cfg)

    settings = ["bare", "drift"] if args.setting == "all" else [args.setting]
    rc = 0
    for s in settings:
        rc = run_setting(cfg, s, env) or rc
    sys.exit(rc)


if __name__ == "__main__":
    main()
