# Independent P4 evaluation protocol (v1) — gold-hidden, auditable, no invented accuracy

## Why this exists
The existing base-Qwen **99.19%** and LoRA **99.51%** numbers are
rule-validator acceptance rates. Training targets were filtered using the same
validator, most targets are base-model pseudo-labels, and Level 4 assisted
prompts intentionally include reference coding solutions or gold science labels.
Those numbers must never be renamed "model accuracy" or used as evidence that
LoRA improves human learning.

This new protocol adds tests distinct from the original assistance-generation task.
**It cannot retroactively convert original generated hints into independent
gold-hidden predictions.** Original artifacts, models, train/dev/test splits and
reported values remain untouched.

## 1. CPU: generate locked test-group challenge and diagnostics
Run from the repository root, after installing requirements:

    python assist/ft/independent_benchmark.py --original-diagnostics

The script uses the original committed P4 test split mapping and frozen task
definitions. It produces one challenge for each of **46 held-out base tasks**
(41 task-group clusters). Train and development group overlap is rejected.
Each prompt is SHA-256 recorded and explicitly omits reference solutions,
gold science labels, and hidden coding test suites.

Generated files are placed under the versioned, ignored
results/qwen3_06b_lora_v1/independent_v1/ directory. Existing files
with different bytes are never overwritten.

The original diagnostic JSON keeps validator-accepted counts, low-assistance
explicit label disclosures and a simple lexical hint-relevance screen separate.
Keyword overlap is a **weak screening heuristic**, NOT semantic relevance
accuracy, and low overlap is not proof that a hint is wrong.

## 2. GPU: generate genuinely new predictions (requires intervention)
Use a GPU computer that can load the pinned Qwen revision and has the
**existing team-owned LoRA adapter** (not committed to the repo):

    python assist/ft/generate_independent.py \
      --adapter-dir /path/to/existing/adapter \
      --output-dir results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1

Use --dry-run to verify the challenge without a GPU. The script refuses to
run without the adapter and CUDA, uses deterministic greedy decoding and
writes a model-revision/adapter-hash/challenge-hash manifest. It never reads
the old paired generation outputs or starts new LoRA training. Inference
generates separate base and LoRA predictions for the same gold-hidden prompts.

The coding statement contains the public example assertion by design;
the remaining gold tests are withheld. Science abstracts may contain enough
evidence to infer the label but no explicit gold label is added. This
**classification benchmark is a new task**; it must not be described as
original hint-generation accuracy. The test tasks may also have been
informally inspected earlier, so this is not a pristine prospective test set.

## 3. CPU: score gold-hidden science classifications

    python assist/ft/independent_benchmark.py \
      --predictions results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1/predictions.jsonl

The scorer accepts exactly one line of the form "Correct label: SUPPORT"
or "Correct label: CONTRADICT". Ambiguous/unparseable generated responses
are counted as incorrect for generated science predictions, and separately
reported as a coverage problem. It reports paired differences and task-group
bootstrap intervals. Missing model outputs produce **null**, never fake
0% or 100% accuracy. The scorer validates prediction IDs and prompt hashes.

## 4. Optional functional coding correctness with isolated execution

Do **not** execute generated Python inside your ordinary project Python
environment or on the host. On a deliberately isolated, disposable Docker
host, pre-pull a trusted Python 3.11 image and explicitly opt in:

    python assist/ft/docker_code_grader.py \
      --predictions results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1/predictions.jsonl \
      --allow-untrusted-code-in-docker

The runner invokes Docker with no network, no host bind mounts, read-only
filesystem, dropped capabilities, unprivileged user, memory/PID/CPU limits,
and a timeout. No image is pulled automatically by the grading step.
**Docker is not a formal security guarantee**: use a dedicated unprivileged
machine or VM, not a privileged Docker daemon with sensitive data.
A code response is evaluated against the committed reference assertions only
when an isolated runner actually executes it; inability to execute is
recorded as **unmeasured**, never treated as failure or success.
The assertions are limited tests, not proof of correctness on arbitrary inputs.

## 5. Interpretation and model-selection rules
- Preserve the original rule-validation metrics as separate descriptive findings.
- Treat new gold-hidden science label accuracy as its own task.
- Treat coding static AST checks as syntax, never functional correctness.
- Do not retune prompts, decode parameters, policies, split or validators
  against the same locked test set and then call it independent.
- Test-set tasks and public benchmark material might appear in base-model pretraining.
- Additional hint relevance cannot be validated reliably without external
  reference annotations; lexical screens and validator stress cases remain diagnostic.
- Report exact sample size, generated coverage, abstentions, failures and
  task-group uncertainty. Compare base vs LoRA with paired tasks.
- **No human evaluation** has been conducted, and no real-student benefit
  or increase in semantic accuracy is established by implementing these tools.
- GPU inference and Docker code execution are NOT run in normal GitHub Actions.
  CI only prepares the challenge, tests safeguards and checks original datasets.

## Automated checks
On every push and pull request, Linux/Windows CI:
- Regenerates P4's ignored prepared split from the frozen inputs.
- Validates the independent gold-hidden challenge plus original diagnostics.
- Runs synthetic tests for withheld labels, tamper rejection, abstentions,
  code non-execution and Docker sandbox command formation.
- Runs regression tests, P3 split audit, frozen SHA-256 verification and
  manuscript provenance checks.

**Completion status:** tools implemented; actual new independent prediction
scores pending GPU adapter access; coding functional scores pending both
generated predictions and a dedicated Docker execution environment.
