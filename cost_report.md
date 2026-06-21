# Cost report

All inference was run through OpenRouter against **Qwen3-235B-a22b-2507** at approximately
**$0.09 / $0.10 per million input/output tokens**.

| Component | Tokens | API calls | Cost |
|---|---|---|---|
| Bare (n = 1,000) | 6,467,120 | 1,000 | ~$0.65 |
| DRIFT (n = 1,000) | 18,459,820 | 3,003 | ~$1.85 |
| **Core total** | **24,926,940** | **4,003** | **~$2.50** |
| Pilot (n = 50, base checkpoint) | 1,386,798 | 150 | ~$1.20 |
| **Grand total** | — | — | **~$3.70** |

- DRIFT issues ~3 calls per instance (3-stage pipeline; observed mean 3.003), bare issues 1.
- The pilot (n=50) used the base (non-2507) checkpoint with more calls per instance, so its per-instance cost is higher than the main run's.
- **Estimated equivalent with GPT-5.4** at $10–40 / M tokens: **> $200** for the core
  experiment — roughly two orders of magnitude more expensive.

The point of reporting this is practical: an independent researcher can reproduce a
full 1,000-instance agent-evaluation study, both conditions, for the price of a coffee.
This is the accessibility argument for open-source-model reproductions.

---

## Second model: DeepSeek-V3-0324

Run identically (same TELBench n = 1,000, same DRIFT v0.1.0, same sampling), substituting
only the auditor model. Token totals are from the run logs; the exact OpenRouter price for
DeepSeek-V3-0324 is routing-dependent, so only the approximate total is reported.

| Component | Tokens (approx) | API calls |
|---|---|---|
| Bare (n = 1,000) | ~5.77M | 1,000 |
| DRIFT (n = 1,000) | ~15.68M | ~3,003 |
| **Total** | **~21.45M** | **~4,003** |

**Approximate total inference cost: ~US$2–4** (OpenRouter, DeepSeek-V3-0324, at run time).

Same practical point as Qwen: a full 1,000-instance, two-condition agent-evaluation run on
a second open model costs a few dollars — versus an estimated **> $200** with GPT-5.4.
