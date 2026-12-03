# P4 final independent evaluation: GPU run scored

**Status:** The gold-hidden GPU generation was completed in Colab and its evidence was received and rescored in the repository on 2026-12-03. The run covers 46 challenge prompts (23 coding and 23 science). It is a small, previously inspectable benchmark, not a pristine prospective test.

## What was verified

- The checkout was fast-forwarded to `main` at `52da90a`, which contains the independent-evaluation framework.
- The original adapter was found in the locally supplied archive `qwen3_06b_lora_v1-20261124T064231Z-1-001.zip`. The archive CRC check passed. All seven files in its `training/adapter/` directory match `evaluation/run_manifest.json`; the adapter weight SHA-256 is `0fec479a115870ba4756c8b451d52d0b8d9699b3917faca6d8068aedc4aa5d06`.
- The archived `checkpoint-200` contains the expected adapter/config, optimizer, RNG, scaler, scheduler, trainer state and training arguments. Its adapter weights have the same SHA-256 as the saved final adapter. Its trainer state records best checkpoint `checkpoint-200`, best development metric `0.06920789927244186`, at step 200. The run is pinned to `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- `verify_lora_artifacts.py` passed its CPU integrity checks against the extracted adapter and original 618-output evaluation. A subsequent Colab verification initially hit an incompatible preinstalled `torchao` package; after that package was removed, the evidence archive records successful generation from both the base and adapter models.

## Locked challenge integrity

`independent_benchmark.py --original-diagnostics` and `generate_independent.py --dry-run` regenerated/validated the challenge manifest:

| Check | Result |
|---|---:|
| Challenges | 46 |
| Coding / science | 23 / 23 |
| Task-group clusters | 41 |
| Challenge SHA-256 | `2aef2ede24a0ca921e468164ca4bf0ae27e77d433d3ad598c1fa7ea52aba0455` |
| Challenge IDs outside test split | 0 |
| Groups overlapping train/development | 0 |
| Prompt hash mismatches | 0 |
| Explicit gold-label headers in source task prompts | 0 |
| Reference-solution markers in generated prompts | 0 |
| Complete coding test suites embedded in prompts | 0 |

The coding prompts intentionally include one public assertion per task: 23 public assertion lines across 23 tasks, out of 69 total reference-test lines. Those examples are part of the task statements; the complete test suites remain withheld. The frozen task data and split were not edited. Structural P3 leakage audit passed with no errors or warnings.

## GPU inference and safe-code execution

The submitted `gpu_run_v1/run_manifest.json` confirms greedy, non-sampled generation with the pinned base revision and adapter hashes. All 46 prompts have both Base and LoRA outputs, and the repository scorer reproduced `independent_scores.json` exactly. The challenge SHA-256 in the GPU manifest and the regenerated local challenge both equal `2aef2ede24a0ca921e468164ca4bf0ae27e77d433d3ad598c1fa7ea52aba0455`. The ZIP CRC passed. The evidence archive SHA-256 is `59f24d8e125ef8f61c0d1d459bb9ce249fe05c9d38b6e19cc8d9c240cc510898`.

Science scoring: both models predicted `SUPPORT` on all 23 examples (one output differs only by trailing punctuation), yielding 11/23 correct for each. The challenge labels contain 11 `SUPPORT` and 12 `CONTRADICT`; therefore an always-`CONTRADICT` majority baseline scores 12/23 (52.17%), one item above both models (47.83%). The paired science accuracy difference and task-group bootstrap 95% interval are both 0 percentage points (`[0, 0]`). This reflects identical predicted labels and a small set; it is not evidence of equivalence or generalization. No meaningful science advantage from LoRA is observed.

All 23 coding prompts received outputs from both models. Static grading found 22 syntactically valid Python blocks for Base and 23 for LoRA. No generated code was executed. Coding functional correctness and test-pass rates remain **not measured**. Docker CLI 29.9.2 is present in the local workspace, but access to `/var/run/docker.sock` is denied; no secure runner results are claimed.

## Consolidated comparison (available evidence only)

| Metric | Base Qwen | LoRA Qwen | Interpretation |
|---|---:|---:|---|
| Original assisted-output rule-validator acceptance | 99.19% (613/618) | 99.51% (615/618) | Rule acceptance only; paired difference +0.32 pp, task-cluster 95% CI −0.73 to +1.27 pp |
| New gold-hidden science accuracy | 47.83% (11/23) | 47.83% (11/23) | Both predicted SUPPORT for all items; always-CONTRADICT baseline is 52.17% (12/23) |
| New science prediction coverage | 100% (23/23) | 100% (23/23) | Complete paired generation; not a pristine prospective test |
| Coding output coverage | 100% (23/23) | 100% (23/23) | Static parse: 22/23 Base and 23/23 LoRA; correctness not measured |
| Coding functional pass rate | Not measured | Not measured | Generated code was not executed |
| Explicit low-level science-label headers in original assisted outputs | 0/618 | 0/618 | Diagnostic over prior outputs, not independent accuracy |
| No keyword overlap at Levels 2–3 | 113/310 | 121/310 | Lexical screening proxy only; not semantic relevance |
| Original assisted-output mean latency | 1.53 s | 2.62 s | From the existing paired run; new benchmark latency not measured |

Original acceptance by assistance level (Base / LoRA) was L1 `100.00% / 100.00%` (`n=155`), L2 `97.42% / 98.06%` (`n=155`), L3 `100.00% / 100.00%` (`n=155`), and L4 `99.35% / 100.00%` (`n=153`). Across paired categories, 610 outputs passed for both models, five failed only for Base, three failed only for LoRA, and none failed for both. Base failures included a solution-like formula, a too-short hint, prompt echo, code disclosure, and a science answer-format failure; LoRA failures included two too-short hints and one code disclosure. These rule labels do not classify semantic correctness.

The independent science accuracy chart is [`independent_science_accuracy.svg`](../results/qwen3_06b_lora_v1/independent_v1/figures/independent_science_accuracy.svg), regenerated with `python assist/ft/plot_independent_scores.py`. Caption: *Gold-hidden science label accuracy on the 23-item selected challenge. Base and LoRA each predict SUPPORT for every prompt and score 11/23; the constant majority-label baseline (CONTRADICT) scores 12/23. Coding correctness is unmeasured and is not plotted.*

The original validator stress suite catches polarity-phrase leakage, prompt echo, malformed Level 1 format and malformed Python syntax. It misses the intentionally incorrect-advice and irrelevant-hint cases. A bare science label is rejected for being too short, but the label leak itself is not detected. These are fixed diagnostics, not estimates of validator sensitivity.

## Training and overfitting evidence

The committed run has 531 optimizer steps. Development loss reached `0.0692079` at step 200, then was `0.0724557` at the last scheduled evaluation (step 531), about 4.7% above the minimum. The saved adapter corresponds to the best development checkpoint at step 200; training loss was `0.0662575`. This is consistent with a modest late-run plateau or overfit signal, not evidence of severe overfitting or memorization. Disjoint task groups and a high validator score do not prove an absence of overfitting. The recorded curve is [`training_dev_loss.png`](../results/qwen3_06b_lora_v1/audit_v2/training_dev_loss.png).

## Reproduction and archived evidence

The original adapter remains in Drive at `/content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v1/training/adapter`. The original Colab generation has finished; rerunning it is unnecessary for these reported scores. The included raw predictions, manifests, challenge, and scorer output are under [`results/qwen3_06b_lora_v1/independent_v1/`](../results/qwen3_06b_lora_v1/independent_v1/). Recompute the score from the archived generations on CPU:

```bash
python assist/ft/independent_benchmark.py \
  --predictions results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1/predictions.jsonl
```

For a future rerun, use a fresh versioned output directory and the same locked challenge and adapter hashes. For functional coding evaluation, use the separately documented Docker opt-in only on a dedicated unprivileged host with an accessible, pre-pulled trusted image. Never run model-generated code directly on the project host.

## Remaining limits and status

- The current ~99% headline remains rule-validator acceptance, not general semantic accuracy.
- The science benchmark has only 23 examples and was selected from existing project tasks that may have been inspected previously or may overlap pretraining. Both systems collapsed to the same `SUPPORT` prediction, so this result offers no evidence of a fine-tuning benefit.
- The original test tasks may have been inspected previously and may overlap base-model pretraining; this is not a pristine prospective benchmark.
- No independent human hint ratings were conducted. No real learner outcome or transfer benefit from LoRA was measured.
- `data/scripts/freeze_manifest.py --verify` still reports the existing `hints.jsonl` and `build_config.yaml` hash mismatches. The P3 structural leakage audit passes; the P3 owner/team must reconcile the freeze baseline separately.
