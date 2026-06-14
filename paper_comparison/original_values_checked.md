# Independent check of the original paper's reported values

**Original paper:** Wang et al., 2026, *"Where Do Deep-Research Agents Go Wrong?
Span-Level Error Localization in Agent Trajectories"*, arXiv:2606.02060 (v2).
**Checked:** 2026-06-13, against the arXiv HTML/PDF of Table 2.

The single most important external number in our reproduction is the **GPT-5.4 baseline**
we compare against. This file records that we read it directly from the source rather than
copying it from a secondary summary.

## The GPT-5.4 auditor row (Table 2, "Easy/hard split results")

Table 2 reports results per **auditor model** (DeepSeek-V3.2, GPT-5.4, Claude-Sonnet-4.6,
Gemini-2.5-Pro, …) across four frameworks (Bare, Codex, Claude Code, DRIFT), split into
Easy / Hard / Overall. The relevant cells for the **GPT-5.4** auditor:

| Setting | Split | P | R | F1 | FEA |
|---|---|---|---|---|---|
| Bare | Easy | 43.38 | 34.00 | 36.12 | 21.50 |
| Bare | Hard | 53.02 | 23.46 | 30.66 | 5.00 |
| Bare | **Overall** | — | — | **33.93** | 14.90 |
| DRIFT | Easy | 64.19 | 63.33 | 58.45 | 29.83 |
| DRIFT | Hard | 69.14 | 35.59 | 43.51 | 7.25 |
| DRIFT | **Overall** | — | — | **52.48** | **20.80** |

## What our paper cites, and whether it matches

| Quantity cited in our paper | Value | Source cell | Match |
|---|---|---|---|
| Bare overall macro F1 | 33.93% | Bare/Overall F1 | ✅ |
| DRIFT overall macro F1 | 52.48% | DRIFT/Overall F1 | ✅ |
| F1 gap | 18.55pp (≈18.6) | 52.48 − 33.93 | ✅ |
| Bare recall (easy split) | 34.0% | Bare/Easy R | ✅ |
| DRIFT recall (easy split) | 63.33% | DRIFT/Easy R | ✅ |
| FEA (DRIFT) | 20.8% | DRIFT/Overall FEA | ✅ |

All cited values match the source. The recall figures (34.0 / 63.33) are from the **Easy
split**, and our paper labels them as such — the original's Overall column tabulates only
F1 and FEA, so no overall recall is reported there.

## A note that prevented an error

A naïve read of "overall macro-averaged F1" across **all auditor models** in Table 2 gives
~22.5% (bare) / ~50.5% (DRIFT). That is the multi-model average, **not** the GPT-5.4 row.
Our reproduction compares against the **GPT-5.4 row specifically** (33.93 / 52.48), because
GPT-5.4 is the auditor the original headline uses and the closest comparison to our
single-auditor setup. Using the all-model average here would be an apples-to-oranges error;
we explicitly avoid it.
