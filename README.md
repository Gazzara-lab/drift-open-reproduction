# Reproducing DRIFT with Open-Source Models

An **independent reproduction** of the DRIFT span-level error-localization framework
(Wang et al., 2026 — *"Where Do Deep-Research Agents Go Wrong?"*,
[arXiv:2606.02060](https://arxiv.org/abs/2606.02060)) on the **full TELBench benchmark
(n = 1,000)**, replacing the proprietary GPT-5.4 auditor with **two open-source models**:
**Qwen3-235B-a22b-2507** and **DeepSeek-V3-0324**, both via OpenRouter. Total inference
cost: **~$3.70** (Qwen) **+ ~$2–4** (DeepSeek).

> This is an unaffiliated reproduction study. It is **not** a success/marketing claim
> about DRIFT; it is a verifiable, low-cost reproduction package. Every headline number
> for **both** models can be recomputed from the data in this repo with one command (see below).

---

## TL;DR

> **"bare" baseline** = the same model reading the full trajectory and predicting error
> spans in a *single* call, without DRIFT's structured 3-stage pipeline. Both conditions
> receive identical input; they differ only in whether the reasoning is decomposed.

- **The treatment effect reproduces on both open models** (macro-F1 gap): Qwen3-2507
  **+29.9pp** (49.9% vs 20.0%) and DeepSeek-V3 **+23.1pp** (49.0% vs 25.8%) — both larger
  than the original GPT-5.4 **+18.6pp** (52.5% vs 33.9%).
- The larger gap is **not** simply "DRIFT works better" — it is partly mechanistic: the
  weaker `bare` baseline **collapses to empty predictions** on open models (Qwen **49.8%**
  of instances, DeepSeek **21.1%**), which DRIFT's structured pipeline almost eliminates
  (≤0.5%). So part of the headline gap on open models reflects `bare` returning *nothing*,
  not only worse localization. Both absolute conditions remain **below** GPT-5.4.
- DeepSeek's `bare` collapse is **milder** than Qwen's, so its gap is **less inflated** —
  a more honest data point under the same mechanism.
- Robust on both: Qwen Wilcoxon *p* = 3.81×10⁻⁸⁷ (95% CI [27.6, 32.3]pp, Cohen's *d* = 0.80);
  DeepSeek Wilcoxon *p* = 2.89×10⁻⁶⁸ (95% CI [20.9, 25.3]pp, Cohen's *d* = 0.65).

## Verify it in ~30 seconds (no external data needed)

```bash
pip install -r requirements.txt
python scripts/verify_numbers.py
```

This recomputes every overall statistic for **both models** directly from
`results/*_eval.json` and checks them against the published values **and** against the
original paper's GPT-5.4 row. It needs no API key and no dataset download.

## Headline results

**Qwen3-235B-a22b-2507** (1st reproduction):

| Metric | Bare | DRIFT | Gap |
|---|---|---|---|
| Macro F1 | 20.0% | 49.9% | **+29.9pp** |
| Macro Precision | 28.6% | 59.5% | +30.9pp |
| Macro Recall | 17.7% | 51.8% | +34.1pp |
| Micro F1 | 25.5% | 47.9% | +22.4pp |
| First-Error Accuracy | 9.9% | 20.9% | +11.0pp |
| Empty-prediction rate | 49.8% | 0.5% | −49.3pp |

**DeepSeek-V3-0324** (2nd reproduction):

| Metric | Bare | DRIFT | Gap |
|---|---|---|---|
| Macro F1 | 25.8% | 49.0% | **+23.1pp** |
| Macro Precision | 38.9% | 58.1% | +19.2pp |
| Macro Recall | 21.7% | 51.7% | +30.0pp |
| Micro F1 | 27.9% | 47.3% | +19.4pp |
| First-Error Accuracy | 13.8% | 20.0% | +6.2pp |
| Empty-prediction rate | 21.1% | 0.4% | −20.7pp |

**Cross-model comparison** (original GPT-5.4 row independently confirmed against the
arXiv PDF — see [`paper_comparison/original_values_checked.md`](paper_comparison/original_values_checked.md)):

| Setting | Original (GPT-5.4) | Qwen3-2507 | DeepSeek-V3 |
|---|---|---|---|
| Bare macro F1 | 33.9% | 20.0% | 25.8% |
| DRIFT macro F1 | 52.5% | 49.9% | 49.0% |
| DRIFT − Bare F1 gap | +18.6pp | **+29.9pp** | **+23.1pp** |
| FEA (DRIFT) | 20.8% | 20.9% | 20.0% |

_FEA = First-Error Accuracy (fraction of instances whose first gold error span is correctly
identified). Only the auditor model changes vs. the original; DRIFT's default sampling is
unmodified: temperature 0.1, max_tokens 4096, top_p = provider default (see [`configs/`](configs/))._

## Repository layout

```
paper/                 LaTeX source + compiled PDF (TMLR format) + figures (Qwen study)
results/               per-instance eval JSONs (both models), statistics, derived CSV/JSON, figures
scripts/               verify_numbers.py (both models), recompute_stats.py, generate_figures.py,
                       export_tables.py, run_drift.py (wrapper around upstream drift-eval)
configs/               qwen3_235b_openrouter.yaml, deepseek_v3_openrouter.yaml (the model substitutions)
paper_comparison/      independent check of the original paper's reported values
reproduction.md        full step-by-step reproduction guide
verification_report.md independent adversarial verification of this package
cost_report.md         token usage and cost breakdown (both models)
```

Per-model result files:
- **Qwen3-2507:** `results/{bare,drift}_2507_1000_eval.json`, `results/statistics_data.json`, `results/STATISTICS.md`
- **DeepSeek-V3:** `results/{bare,drift}_deepseekv3_1000_eval.json`, `results/statistics_data_deepseek.json`

## How this reproduction was produced

This study was executed end-to-end (data handling, evaluation orchestration, statistics,
figures, and draft) by an **autonomous agent pipeline I built and operate** (an orchestrator
with Claude Code as executor). I then **independently verified the output**: every reported
statistic was recomputed from the raw per-instance data for both models, the original paper's
comparison values were confirmed against its PDF, and the bibliography was checked entry by
entry. The verification is reproducible by anyone via `scripts/verify_numbers.py`. The point
of this repo is the **verifiable reproduction**, not the tooling — but the tooling is disclosed
for transparency.

## Reproducing from scratch

See [`reproduction.md`](reproduction.md). In short: install upstream DRIFT v0.1.0
(`NJU-LINK/DRIFT` @ `1280b373b5af`), download TELBench from HuggingFace, set
`OPENROUTER_API_KEY`, then run the official `drift-eval` for each setting and model
(exact commands in `configs/*.yaml`) followed by `python scripts/recompute_stats.py`.

## Limitations

- **N = 2 open-source models.** Tested Qwen3-235B-a22b-2507 and DeepSeek-V3-0324. Two points
  is still small for a strong "architecture-driven benefit" claim; more models (e.g.,
  Llama-3.x) would strengthen it further.
- **The bare→drift gap is partly a non-prediction artifact.** On open models a substantial
  share of the gap comes from `bare` returning empty predictions, which the structured
  pipeline prevents — not purely from better localization. We foreground this rather than
  read the gap as pure localization quality.
- **Model substitution, not exact replication.** The original uses GPT-5.4, which we cannot
  access; this measures whether the finding *generalizes* to weaker open models — a related
  but distinct question. Both conditions underperform GPT-5.4 in absolute terms.
- **API-mediated inference.** Models are accessed via OpenRouter, which may apply routing;
  self-hosted inference would give stronger reproducibility guarantees.

## Note on the paper

The LaTeX paper in [`paper/`](paper/) documents the **first** reproduction
(Qwen3-235B-a22b-2507). The **second** model (DeepSeek-V3-0324) is included here as a
repository extension — full per-instance results, reproducible overall statistics
([`results/statistics_data_deepseek.json`](results/statistics_data_deepseek.json)), and
verification ([`scripts/verify_numbers.py`](scripts/verify_numbers.py)) — and is summarized
above. The empty-prediction failure mode holds on DeepSeek as well, and is milder there.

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
