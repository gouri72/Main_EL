# P4 v2 LoRA pipeline: generation, safeguards, and Colab runbook

## Final v2 run status (archive received 4 Dec 2026)

The v2 training, paired first-pass evaluation, and independent challenge outputs are now available under [`results/qwen3_06b_lora_v2/final_run_20261204/`](results/qwen3_06b_lora_v2/final_run_20261204/). The archive's prepared data was reconstructed from its included cached generations; reconstructed split counts and prompt/test identities match the training and evaluation manifests. See [RESULTS.md](results/qwen3_06b_lora_v2/RESULTS.md), [ERROR_ANALYSIS.md](results/qwen3_06b_lora_v2/ERROR_ANALYSIS.md), and [REPRODUCIBILITY.md](results/qwen3_06b_lora_v2/REPRODUCIBILITY.md).

The validator accepted 93.13% of base outputs and 95.83% of LoRA outputs, a paired difference of +2.71 percentage points (task-cluster bootstrap 95% CI +0.53 to +4.99 pp); average generation latency was 1.69 s and 2.85 s. This is an improvement on the project's rule-based validator outcome only. It does not establish factual correctness, hint quality, or learning benefit. The training targets were largely filtered outputs from the base Qwen model (self-distillation). Independent human ratings were not conducted. The adapter remains in the team's Google Drive; model weights are not included in the repository.

The status below describes the earlier pre-run diagnostic and the original Colab runbook. It is retained as historical procedure, not as the current v2 outcome. For final evidence and current reproducibility results, use the documents linked above.

This pipeline is isolated from the v1 experiment. It does not edit `data/tasks.jsonl`, `data/solutions.jsonl`, `data/hints.jsonl`, the v1 config, or v1 results. The v2 configuration uses Qwen3-0.6B with a reduced LoRA rank, stronger regularization, deterministic evaluation, prompt version v8, boilerplate rejection, task-grounding checks, and target deduplication.

## CPU implementation and current diagnostic

The repository now contains `configs/qwen3_06b_lora_v2.yaml`, nested-parenthesis science abstract parsing, coding-prompt clustering, duplicate caps, split and audit support, training preflight gates, early stopping, checkpoint/code provenance, normalized text hashes, and output-diversity metrics.

The pulled repository now contains the P3-owned v2 manifest at `assist/ft/manifests/qwen3_06b_lora_v2_split.csv` and its summary beside it. It assigns 208/46/46 base tasks and 188/40/40 task groups to train/dev/test. Coding prompts are grouped by shared tested function name and 5-gram Jaccard similarity at `0.50`; nested-parenthesis science abstract parsing is used. The current P4 preparation code reproduces this manifest exactly. The frozen task and solution files were not changed.

A diagnostic preparation using the old frozen v1 hint bank is stored locally under the ignored `results/qwen3_06b_lora_v2/prepared/` directory. Do **not** train from it: v2 applies an identical-target cap of two per domain/level and removes duplicate targets across operations within a task/level, while the old bank also lacks sufficient coverage in some level cells. The v2 trainer’s data gate blocks this dataset. Regenerate a versioned v2 hint bank with the new prompts first.

The current diagnostic retained 880/175/190 examples for train/dev/test after filtering. Its preflight fails because Level 1 has only 2 coding and 1 science training targets with no dev examples, and science Level 3 has no train or dev examples. Those are properties of the old bank, not v2 model results. Do not lower the configured coverage gates to force training. If fresh v8 generation still fails a cell, add independently authored/teacher targets or document that this experiment cannot proceed with adequate coverage.

Option B is used because no stronger teacher was available in this run: Qwen3-0.6B generates new v8 targets, then the preparation script caps normalized duplicates at two per domain/level and removes identical outputs across operations for a task/level. This reduces repeated targets but remains self-distillation; it is not independent teacher supervision.

## Colab v2 runbook

Use the existing Colab notebook if convenient; no new training project is needed. Select a T4 GPU, mount Drive, and clone or pull the committed v2 code. Restart the Colab runtime after uninstalling incompatible `torchao` so PEFT does not load stale modules.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%cd /content/Main_EL
!git switch main
!git pull --ff-only origin main
!git rev-parse HEAD
!python data/scripts/freeze_manifest.py --verify
!nvidia-smi
!python -m pip install -r assist/ft/requirements-ft.txt
!python -m pip uninstall -y torchao
```

Restart the runtime, remount Drive, and return to the repository. Generate with the v8 prompt into a separate cache and hint bank. Keep the cache in Drive so a disconnected Colab can resume. Run the four shards one at a time; rerunning a shard resumes from cached prompt keys.

```bash
!python assist/generate_hints.py --backend qwen --retries 3 --batch-size 8 --shard 0/4 --cache /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/hints_cache_v2.jsonl --output assist/cache/hints_v2.jsonl
!python assist/generate_hints.py --backend qwen --retries 3 --batch-size 8 --shard 1/4 --cache /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/hints_cache_v2.jsonl --output assist/cache/hints_v2.jsonl
!python assist/generate_hints.py --backend qwen --retries 3 --batch-size 8 --shard 2/4 --cache /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/hints_cache_v2.jsonl --output assist/cache/hints_v2.jsonl
!python assist/generate_hints.py --backend qwen --retries 3 --batch-size 8 --shard 3/4 --cache /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/hints_cache_v2.jsonl --output assist/cache/hints_v2.jsonl
!python assist/generate_hints.py --backend cacheonly --retries 3 --cache /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/hints_cache_v2.jsonl --output assist/cache/hints_v2.jsonl
```

Inspect the final generation stats: if `missing_cache` is nonzero, finish the missing shards and rebuild the v2 hint bank before continuing. The final bank is `assist/cache/hints_v2.jsonl`; `data/hints.jsonl` remains frozen.

Prepare and audit the grouped v2 split. The prepared split CSV must match the committed v2 manifest exactly. The audit accepts explicit manifest, summary, hint-bank, and prepared-directory paths; it uses strict nested-parenthesis abstract parsing and checks cross-split coding similarity.

```bash
!python assist/ft/prepare_dataset.py --cluster-coding --coding-jaccard 0.50 --hints assist/cache/hints_v2.jsonl --output-dir results/qwen3_06b_lora_v2/prepared
!cmp results/qwen3_06b_lora_v2/prepared/split_manifest.csv assist/ft/manifests/qwen3_06b_lora_v2_split.csv
!python data/scripts/audit_p3_leakage.py --manifest assist/ft/manifests/qwen3_06b_lora_v2_split.csv --summary results/qwen3_06b_lora_v2/prepared/summary.json --hints assist/cache/hints_v2.jsonl --prepared-dir results/qwen3_06b_lora_v2/prepared --strict-abstracts
!python assist/ft/train_lora.py --config configs/qwen3_06b_lora_v2.yaml --dry-run
```

Do not train if the split comparison or audit fails, or if the v2 preflight reports insufficient per-domain/level examples or distinct targets. The preflight is specifically intended to block the old low-diversity bank.

Train to Drive so checkpoints survive a Colab disconnect. The configured settings are 2 epochs, learning rate `5e-5`, weight decay `0.05`, cosine scheduling, warmup `0.05`, early-stopping patience 2, LoRA rank 4/alpha 8/dropout 0.10, and checkpoint/evaluation intervals of 50 steps.

```bash
!python assist/ft/train_lora.py --config configs/qwen3_06b_lora_v2.yaml --output-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training
```

After training, run paired greedy evaluation to Drive. `summary.json` records unique-output rates by domain/level, operation differentiation, exact base/LoRA agreement, and training-target matches in addition to validator and latency metrics.

```bash
!python assist/ft/evaluate_lora.py --config configs/qwen3_06b_lora_v2.yaml --training-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training --output-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/evaluation
```

For the independent benchmark, the checked-in script uses positional subcommands rather than separate Python functions. These commands create the gold-hidden v2 challenge, generate Base/LoRA outputs, and score science labels:

```bash
!python assist/ft/independent_benchmark.py prepare --manifest assist/ft/manifests/qwen3_06b_lora_v2_split.csv --protocol independent_p4_v2 --output-dir results/qwen3_06b_lora_v2/independent_v2_official_split
!python assist/ft/generate_independent.py --challenge-dir results/qwen3_06b_lora_v2/independent_v2_official_split --adapter-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training/adapter --output-dir results/qwen3_06b_lora_v2/independent_v2_official_split/gpu_run_v2
!python assist/ft/independent_benchmark.py grade --manifest assist/ft/manifests/qwen3_06b_lora_v2_split.csv --protocol independent_p4_v2 --output-dir results/qwen3_06b_lora_v2/independent_v2_official_split --predictions results/qwen3_06b_lora_v2/independent_v2_official_split/gpu_run_v2/predictions.jsonl
```

Coding functional evaluation is a separate opt-in Docker run. Only run it on a dedicated, unprivileged host with a verified isolated Docker daemon and the trusted image already pulled. Never run model-generated code directly in the notebook or project checkout. If no suitable runner is available, report coding correctness as not measured.

```bash
!python assist/ft/docker_code_grader.py --challenge-dir results/qwen3_06b_lora_v2/independent_v2_official_split --manifest assist/ft/manifests/qwen3_06b_lora_v2_split.csv --predictions results/qwen3_06b_lora_v2/independent_v2_official_split/gpu_run_v2/predictions.jsonl --output results/qwen3_06b_lora_v2/independent_v2_official_split/coding_docker_scores.json --allow-untrusted-code-in-docker
```

## Post-run verification and figures

Copy the Drive evaluation files into the matching v2 result directory before CPU recomputation, plots, and audits. The training verifier checks adapter hashes, `training_code_sha256`, the committed trainer source, `best_model_checkpoint`, and whether the saved adapter weights match that checkpoint.

```bash
!python assist/ft/recompute_lora_summary.py --config configs/qwen3_06b_lora_v2.yaml --evaluation-dir results/qwen3_06b_lora_v2/evaluation --output-dir /tmp/qwen3_06b_lora_v2_recomputed --compare-summary results/qwen3_06b_lora_v2/evaluation/summary.json
!python assist/ft/verify_lora_artifacts.py --config configs/qwen3_06b_lora_v2.yaml --training-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training --evaluation-dir results/qwen3_06b_lora_v2/evaluation --load-adapter
!python assist/ft/audit_lora_leakage.py --config configs/qwen3_06b_lora_v2.yaml --training-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training --evaluation-dir results/qwen3_06b_lora_v2/evaluation --force
!python assist/ft/evaluate_lora_semantics.py --config configs/qwen3_06b_lora_v2.yaml --training-dir /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training --evaluation-dir results/qwen3_06b_lora_v2/evaluation --output-dir results/qwen3_06b_lora_v2/audit --force
!python assist/ft/plot_lora_eval.py --config configs/qwen3_06b_lora_v2.yaml --evaluation-dir results/qwen3_06b_lora_v2/evaluation
!python assist/ft/plot_training_loss.py --log /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training/training_log.json --metadata /content/drive/MyDrive/HumanFirst-Route/qwen3_06b_lora_v2/training/training_metadata.json --output-dir results/qwen3_06b_lora_v2/figures --force
!python -m pytest -q tests/
```

Report validator acceptance separately from semantic accuracy. Include diversity metrics and the gold-hidden science/coding results, explicitly mark Docker coding results as not measured if no secure runner was used, and do not claim human learning gains. All v2 Qwen targets remain self-generated; duplicate filtering reduces repetition but does not turn them into independent labels.
