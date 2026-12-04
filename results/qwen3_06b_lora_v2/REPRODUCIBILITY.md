# Qwen3-0.6B LoRA v2: reproducibility record

## Verification completed from the supplied archive

- Reconstructed `hints_v2.jsonl` from the archived generation cache and regenerated the prepared train/dev/test data using the committed v2 split manifest and preparation code.
- Prepared counts match training metadata: 2,043 train, 427 dev, 480 test examples; 188/40/40 task groups. The split has 208/46/46 base tasks.
- The paired-output file has 480 unique examples. IDs, order, task/group/domain/operation/level identity, prompts, and prompt hashes match the prepared test split and `run_manifest.json`; required base and LoRA fields are present.
- Evaluation configuration hash, pinned base-model revision, generation settings, and test ID/prompt hashes match the recorded config and run manifest.
- Recomputed the saved summary and comparison metrics directly from the raw paired outputs; the recomputed summary matches the archived summary exactly.
- Adapter files' hashes match the evaluation manifest. The adapter weights hash `398a13e7a89b631afe2c948762626e465b025fc7bc1d236bffd1cccd9fd8f34c` matches best checkpoint 250. The adapter is stored in Google Drive and is not included in the repository.
- Training code hash matches the archived metadata and current committed trainer. The v2 split manifest and P3 frozen-artifact manifest both pass the current audit; the frozen data artifacts were not changed.
- Independent challenge reconstruction, prediction coverage, and science scores match the archived manifests and output files.

Full machine-readable evidence and relevant hashes: [`final_run_20261204/REPRODUCIBILITY.json`](final_run_20261204/REPRODUCIBILITY.json) and [`final_run_20261204/audit/leakage_audit.json`](final_run_20261204/audit/leakage_audit.json).

## Commands used for CPU-side verification

Run from the repository root with Python 3 and the project dependencies installed:

```bash
python3 assist/ft/recompute_lora_summary.py \
  --config configs/qwen3_06b_lora_v2.yaml \
  --evaluation-dir results/qwen3_06b_lora_v2/final_run_20261204/evaluation \
  --prepared-dir results/qwen3_06b_lora_v2/final_run_20261204/prepared \
  --output-dir results/qwen3_06b_lora_v2/final_run_20261204/evaluation/recomputed \
  --compare-summary results/qwen3_06b_lora_v2/final_run_20261204/evaluation/summary.json

python3 assist/ft/audit_lora_leakage.py \
  --config configs/qwen3_06b_lora_v2.yaml \
  --prepared-dir results/qwen3_06b_lora_v2/final_run_20261204/prepared \
  --hints results/qwen3_06b_lora_v2/final_run_20261204/generation/hints_v2.jsonl \
  --evaluation-dir results/qwen3_06b_lora_v2/final_run_20261204/evaluation \
  --training-dir results/qwen3_06b_lora_v2/final_run_20261204/training \
  --report results/qwen3_06b_lora_v2/final_run_20261204/audit/leakage_audit.json

python3 assist/ft/plot_lora_eval.py \
  --config configs/qwen3_06b_lora_v2.yaml \
  --evaluation-dir results/qwen3_06b_lora_v2/final_run_20261204/evaluation

python3 -m pytest -q tests/
```

The audit completed with `PASS_WITH_LIMITATIONS`, zero errors, and `p3_frozen_artifact_manifest: VERIFIED`. The recomputation script accepts `--prepared-dir` for archived split locations and uses that directory for both test identity validation and train-target diversity metrics, while still checking the original YAML config hash against the run manifest. The plots are derived from the recorded comparison metrics. Hashes for the raw paired output, summary, hints bank, cache, adapter weights, and independent outputs are in `REPRODUCIBILITY.json`.

## Limits and outstanding checks

- A new CUDA adapter-load/generation smoke test was **not performed in this workspace**. The supplied archive contains completed T4 paired and independent generations and matching adapter/checkpoint hashes, but archived generations are not a fresh load test.
- Coding correctness on the independent challenge is not measured: model-generated code was not executed in a secure isolated Docker environment.
- Science classification on the auxiliary challenge was 11/23 for each model; this is a small, possibly development-exposed project-task set, not a pristine prospective benchmark.
- No independent human ratings were conducted. Rule-validator acceptance is not a measure of factual correctness or pedagogical usefulness.
- The LoRA run uses base-model-generated pseudo-targets and establishes no end-to-end learner transfer benefit.
