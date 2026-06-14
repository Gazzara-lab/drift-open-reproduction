# Reproducing DRIFT with Open-Source Models

An **independent reproduction** of the DRIFT span-level error-localization framework
(Wang et al., 2026 — *"Where Do Deep-Research Agents Go Wrong?"*,
[arXiv:2606.02060](https://arxiv.org/abs/2606.02060)) on the **full TELBench benchmark
(n = 1,000)**, replacing the proprietary GPT-5.4 auditor with the open-source
**Qwen3-235B-a22b-2507** (abbreviated *Qwen3-2507* in some tables) via OpenRouter. Total inference cost: **~$3.70**.

> This is an unaffiliated reproduction study. It is **not** a success/marketing claim
> about DRIFT; it is a verifiable, low-cost reproduction package. Every headline number
> can be recomputed from the data in this repo with one command (see below).

---

## TL;DR

> **"bare" baseline** = the same model reading the full trajectory and predicting error
> spans in a *single* call, without DRIFT's structured 3-stage pipeline. Both conditions
> receive identical input; they differ only in whether the reasoning is decomposed.

- The treatment effect **reproduces directionally and is larger** with the open-source
  model: macro-F1 gap **+29.9pp** (DRIFT 49.9% vs bare 20.0%) versus the original's
  **+18.6pp** (GPT-5.4: 52.5% vs 33.9%).
- The larger gap is **not** "DRIFT works better" — it is mechanistic: the weaker bare
  baseline **collapses to empty predictions on 49.8% of instances**, which DRIFT's
  structured pipeline almost eliminates (0.5%). Both absolute conditions remain **below**
  GPT-5.4.
- Robust: Wilcoxon signed-rank *p* = 3.81×10⁻⁸⁷, bootstrap 95% CI [27.6, 32.3]pp,
  Cohen's *d* = 0.7995 (medium, at the 0.8 large-effect boundary), consistent across every subgroup tested.
- Single open-source model family (**N = 1**) — see Limitations.

## Verify it in ~30 seconds (no external data needed)

```bash
pip install -r requirements.txt
python scripts/verify_numbers.py
```

This recomputes every overall statistic directly from `results/*_eval.json` and checks
it against the published values **and** against the original paper's GPT-5.4 row. It needs
no API key and no dataset download.

## Headline results

| Metric | Bare | DRIFT | Gap |
|---|---|---|---|
| Macro F1 | 20.0% | 49.9% | **+29.9pp** |
| Macro Precision | 28.6% | 59.5% | +30.9pp |
| Macro Recall | 17.7% | 51.8% | +34.1pp |
| Micro F1 | 25.5% | 47.9% | +22.4pp |
| First-Error Accuracy | 9.9% | 20.9% | +11.0pp |
| Empty-prediction rate | 49.8% | 0.5% | −49.3pp |

**Cross-model comparison** (original GPT-5.4 row independently confirmed against the
arXiv PDF — see [`paper_comparison/original_values_checked.md`](paper_comparison/original_values_checked.md)):

| Setting | Original (GPT-5.4) | This work (Qwen3-2507) | Δ |
|---|---|---|---|
| Bare macro F1 | 33.9% | 20.0% | −13.9pp |
| DRIFT macro F1 | 52.5% | 49.9% | −2.6pp |
| DRIFT − Bare F1 gap | +18.6pp | **+29.9pp** | +11.3pp |
| FEA (DRIFT) | 20.8% | 20.9% | ≈0 |

_FEA = First-Error Accuracy (fraction of instances whose first gold error span is correctly identified). Only the auditor model changes vs. the original; DRIFT's default sampling is unmodified: temperature 0.1, max_tokens 4096, top_p = provider default (see [`configs/qwen3_235b_openrouter.yaml`](configs/qwen3_235b_openrouter.yaml))._

## Repository layout

```
paper/                 LaTeX source + compiled PDF (TMLR format) + figures
results/               per-instance eval JSONs, statistics, derived CSV/JSON, figures
scripts/               verify_numbers.py, recompute_stats.py, generate_figures.py,
                       export_tables.py, run_drift.py (wrapper around upstream drift-eval)
configs/               qwen3_235b_openrouter.yaml (the single model substitution)
paper_comparison/      independent check of the original paper's reported values
reproduction.md        full step-by-step reproduction guide
verification_report.md independent adversarial verification of this package
cost_report.md         token usage and cost breakdown
```

## How this reproduction was produced

This study was executed end-to-end (data handling, evaluation orchestration, statistics,
figures, and draft) by an **autonomous agent pipeline I built and operate** (an orchestrator
with Claude Code as executor). I then **independently verified the output**:
all 65 reported statistics were recomputed from the raw per-instance data, the original
paper's comparison values were confirmed against its PDF, and the bibliography was checked
entry by entry. The verification is reproducible by anyone via `scripts/verify_numbers.py`
and documented in [`verification_report.md`](verification_report.md). The point of this
repo is the **verifiable reproduction**, not the tooling — but the tooling is disclosed
for transparency.

## Reproducing from scratch

See [`reproduction.md`](reproduction.md). In short: install upstream DRIFT v0.1.0
(`NJU-LINK/DRIFT` @ `1280b373b5af`), download TELBench from HuggingFace, set
`OPENROUTER_API_KEY`, then `python scripts/run_drift.py --setting all` followed by
`python scripts/recompute_stats.py`.

## Limitations

- **N = 1 open-source model family.** Tested only Qwen3-235B-a22b-2507. The
  "architecture-driven benefit" reading would be strengthened by additional models
  (e.g., Llama-3.x, DeepSeek-V3).
- **Model substitution, not exact replication.** The original uses GPT-5.4; we cannot
  access it, so this measures whether the finding *generalizes* to a weaker open model —
  a related but distinct question. Both conditions underperform GPT-5.4 in absolute terms.
- **API-mediated inference.** Qwen3 is accessed via OpenRouter, which may apply routing;
  self-hosted inference would give stronger reproducibility guarantees.

## Relation to original work and data

- **DRIFT framework:** [NJU-LINK/DRIFT](https://github.com/NJU-LINK/DRIFT) (v0.1.0,
  commit `1280b373b5af`), used unmodified. Not redistributed here.
- **TELBench dataset:** [NJU-LINK/TELBench](https://huggingface.co/datasets/NJU-LINK/TELBench)
  (encrypted; passphrase published by the authors). Not redistributed here — only our own
  predictions and metrics are included.
- We thank the NJU-LINK team for open-sourcing DRIFT and TELBench.

## Citation & license

See [`CITATION.cff`](CITATION.cff). Code is MIT-licensed; paper text and figures are
CC-BY-4.0 (see [`LICENSE`](LICENSE)).
