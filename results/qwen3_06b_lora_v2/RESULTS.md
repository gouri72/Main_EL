# Qwen3-0.6B LoRA v2: results

## Paired validator evaluation

This is a first-pass paired comparison on 480 held-out prompts drawn from 40 task clusters. Both models received the same prompts and greedy generation settings. Outputs were evaluated by the project's rule-based leakage and level-compliance validator.

| Measure | Base Qwen3-0.6B | LoRA Qwen3-0.6B | Difference (LoRA − base) |
|---|---:|---:|---:|
| Validator acceptance | 93.13% (447/480) | 95.83% (460/480) | +2.71 pp |
| Level compliance | 97.50% (468/480) | 99.17% (476/480) | +1.67 pp |
| Leakage flagged | 4.58% (22/480) | 3.54% (17/480) | −1.04 pp |
| Mean generation latency | 1.690 s | 2.845 s | +1.155 s |

The task-cluster bootstrap 95% interval for the paired validator-acceptance difference is **+0.53 to +4.99 percentage points**. This interval concerns only acceptance by the implemented rule validator. It is not an estimate of factual accuracy, pedagogical quality, or learner outcomes.

## Breakdown

| Domain | n | Base acceptance | LoRA acceptance |
|---|---:|---:|---:|
| Coding | 199 | 96.98% | 98.99% |
| Science | 281 | 90.39% | 93.59% |

| Assistance level | n | Base acceptance | LoRA acceptance |
|---|---:|---:|---:|
| 1 | 125 | 97.60% | 97.60% |
| 2 | 150 | 90.67% | 98.00% |
| 3 | 148 | 89.19% | 90.54% |
| 4 | 57 | 100.00% | 100.00% |

See [`final_run_20261204/evaluation/summary.json`](final_run_20261204/evaluation/summary.json) and the recomputed copy under `evaluation/recomputed/`. Publication-ready charts are [`base_vs_lora_overall.png`](final_run_20261204/evaluation/figures/base_vs_lora_overall.png) and [`level_compliance_leakage.png`](final_run_20261204/evaluation/figures/level_compliance_leakage.png).

**Figure 1 caption.** First-pass rule-validator acceptance, compliance, and leakage-flag rates for base and LoRA Qwen3-0.6B on 480 paired held-out prompts. The chart reports rule outcomes only; acceptance does not imply factual correctness or usefulness. Source: `final_run_20261204/evaluation/figures/base_vs_lora_overall.png`.

**Figure 2 caption.** Validator compliance and leakage-flag rates by requested assistance level for base and LoRA outputs. Rates reflect automated checks and can miss semantic or operation-level errors. Source: `final_run_20261204/evaluation/figures/level_compliance_leakage.png`.

## Additional evidence

The gold-hidden science classification challenge yielded 11/23 correct for each model (47.83% each); paired difference 0, with cluster-bootstrap interval [0, 0]. The outputs are highly similar in their paired predictions, and this auxiliary classification is not a hint-quality evaluation. Coding code was generated but not executed in a secure Docker grader; correctness is unmeasured. The challenge used project tasks that may have been inspected during development, so it is not a pristine prospective benchmark.

The run's target hints were generated largely by the base Qwen model and then filtered and deduplicated. This is self-distillation, not independent expert supervision. No human ratings were conducted. No end-to-end learner-transfer experiment demonstrates that LoRA training improves transfer.

## Training and reproduction

Training used the pinned `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`, LoRA rank 4 / alpha 8 / dropout 0.10, and two configured epochs. The selected adapter matches checkpoint 250 by SHA-256; its model-weight SHA-256 is `398a13e7a89b631afe2c948762626e465b025fc7bc1d236bffd1cccd9fd8f34c`. The adapter and checkpoints remain in Google Drive and are not committed here.

The exact CPU recomputation command, audit command, split reconstruction details, and hash checks are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Archived generation settings and full metadata are preserved under [`final_run_20261204/`](final_run_20261204/).
