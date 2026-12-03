# P4 final independent evaluation: GPU run pending

**Status:** CPU-side protocol and artifact preflight completed on 2026-12-03. The new gold-hidden evaluation has **not been scored** because this workspace has no accessible CUDA device. This report records the actual preflight evidence and the remaining execution requirement; it does not present unrun measurements as results.

## What was verified

- The checkout was fast-forwarded to `main` at `52da90a`, which contains the independent-evaluation framework.
- The original adapter was found in the locally supplied archive `qwen3_06b_lora_v1-20261124T064231Z-1-001.zip`. The archive CRC check passed. All seven files in its `training/adapter/` directory match `evaluation/run_manifest.json`; the adapter weight SHA-256 is `0fec479a115870ba4756c8b451d52d0b8d9699b3917faca6d8068aedc4aa5d06`.
- The archived `checkpoint-200` contains the expected adapter/config, optimizer, RNG, scaler, scheduler, trainer state and training arguments. Its adapter weights have the same SHA-256 as the saved final adapter. Its trainer state records best checkpoint `checkpoint-200`, best development metric `0.06920789927244186`, at step 200. The run is pinned to `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- `verify_lora_artifacts.py` passed its CPU integrity checks against the extracted adapter and original 618-output evaluation. It did not load the model because no CUDA smoke test was requested or possible.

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

## GPU and safe-code execution availability

This is not the team’s Colab runtime: `nvidia-smi` is unavailable, PyTorch is `2.11.0+cu130`, `torch.version.cuda` is `13.0`, and `torch.cuda.is_available()` is `False`. There is no mounted `/content/drive`, `/mnt/drive` or `/home/user/drive`. The adapter archive is available locally, but the independent generation script correctly refuses to run without CUDA. Therefore no new Base or LoRA predictions were generated, and no fresh science score, paired confidence interval, independent latency or coding functional score exists.

Docker CLI 29.9.2 is installed, but access to `/var/run/docker.sock` is denied for this account. Generated code was not executed. Coding functional correctness remains **not measured**.

## Consolidated comparison (available evidence only)

| Metric | Base Qwen | LoRA Qwen | Interpretation |
|---|---:|---:|---|
| Original assisted-output rule-validator acceptance | 99.19% (613/618) | 99.51% (615/618) | Rule acceptance only; paired difference +0.32 pp, task-cluster 95% CI −0.73 to +1.27 pp |
| New gold-hidden science accuracy | Not measured | Not measured | No independent predictions; denominator for this run is 0/23 per model |
| New science prediction coverage | Not measured | Not measured | GPU inference did not run |
| Coding functional pass rate / execution coverage | Not measured | Not measured | No predictions and no accessible isolated Docker daemon |
| Explicit low-level science-label headers in original assisted outputs | 0/618 | 0/618 | Diagnostic over prior outputs, not independent accuracy |
| No keyword overlap at Levels 2–3 | 113/310 | 121/310 | Lexical screening proxy only; not semantic relevance |
| Original assisted-output mean latency | 1.53 s | 2.62 s | From the existing paired run; new benchmark latency not measured |

Original acceptance by assistance level (Base / LoRA) was L1 `100.00% / 100.00%` (`n=155`), L2 `97.42% / 98.06%` (`n=155`), L3 `100.00% / 100.00%` (`n=155`), and L4 `99.35% / 100.00%` (`n=153`). Across paired categories, 610 outputs passed for both models, five failed only for Base, three failed only for LoRA, and none failed for both. Base failures included a solution-like formula, a too-short hint, prompt echo, code disclosure, and a science answer-format failure; LoRA failures included two too-short hints and one code disclosure. These rule labels do not classify semantic correctness.

The original validator stress suite catches polarity-phrase leakage, prompt echo, malformed Level 1 format and malformed Python syntax. It misses the intentionally incorrect-advice and irrelevant-hint cases. A bare science label is rejected for being too short, but the label leak itself is not detected. These are fixed diagnostics, not estimates of validator sensitivity.

## Training and overfitting evidence

The committed run has 531 optimizer steps. Development loss reached `0.0692079` at step 200, then was `0.0724557` at the last scheduled evaluation (step 531), about 4.7% above the minimum. The saved adapter corresponds to the best development checkpoint at step 200; training loss was `0.0662575`. This is consistent with a modest late-run plateau or overfit signal, not evidence of severe overfitting or memorization. Disjoint task groups and a high validator score do not prove an absence of overfitting. The recorded curve is [`training_dev_loss.png`](../results/qwen3_06b_lora_v1/audit_v2/training_dev_loss.png).

## Reproduction on the team GPU runtime

The adapter path recorded in the run manifest is `/content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v1/training/adapter`. From the repository root in the GPU runtime:

```bash
python assist/ft/independent_benchmark.py --original-diagnostics
python assist/ft/generate_independent.py \
  --adapter-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v1/training/adapter \
  --output-dir results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1
python assist/ft/independent_benchmark.py \
  --predictions results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1/predictions.jsonl
```

Only after genuine predictions exist should the gold-hidden science accuracy, coverage, paired difference and task-group bootstrap interval be reported. For functional coding evaluation, use the separately documented Docker opt-in only on a dedicated unprivileged host with an accessible, pre-pulled trusted image. Never run model-generated code directly on the project host.

## Remaining limits and status

- The current ~99% headline remains rule-validator acceptance, not general semantic accuracy.
- No fresh Base/LoRA gold-hidden GPU inference was possible in this workspace; the independent science comparison is pending that run.
- The original test tasks may have been inspected previously and may overlap base-model pretraining; this is not a pristine prospective benchmark.
- No independent human hint ratings were conducted. No real learner outcome or transfer benefit from LoRA was measured.
- `data/scripts/freeze_manifest.py --verify` still reports the existing `hints.jsonl` and `build_config.yaml` hash mismatches. The P3 structural leakage audit passes; the P3 owner/team must reconcile the freeze baseline separately.
