# HumanFirst-Route

**Operation-Aware Assistance Routing and Simulated Unaided Transfer Research**

> **Research Scope & Integrity Notice:** All learning and transfer metrics in this repository come from **simulated learner models** (`sim/base.py`, `sim/stress_test.py`) and **automated model evaluations** (`assist/validator.py`, `assist/ft/independent_benchmark.py`). No human-participant study or independent human hint rating was conducted, and no real-student educational benefit is claimed.

Quick links: [Manuscript Draft](paper/manuscript.md) · [Evidence Inventory](paper/evidence_inventory.md) · [P4 Independent Evaluation](paper/p4_final_independent_evaluation.md) · [Final Handoff](SUBMISSION_HANDOFF.md)

Workstream docs: [P1 RL](README_P1.md) · [P2 Learner Simulation](README_P2.md) · [P3 Dataset & Leakage](README_P3.md) · [P4 Hint Generation & LoRA](README_P4_FT.md)

---

## 1. Overview

Generative AI assistants frequently provide full answers immediately, boosting immediate task completion while risking lower independent reasoning and poorer later unaided performance. **HumanFirst-Route** studies an operation-aware assistance router that selects:
1. **Route:** `HUMAN_FIRST` (learner attempts unaided first; help provided only if needed and permitted) or `AI_FIRST` (assistance provided immediately).
2. **Assistance Level (`0–4`):** `0` none, `1` metacognitive cue, `2` conceptual hint, `3` partial scaffold, `4` full assistance—constrained by per-operation caps (`understand_plan <= 2`, `explain <= 2`, `debug_verify <= 3`, `execute <= 4`).

The RL policy selects discrete routing/level actions from an 8-feature observable state (without ever seeing hidden simulator mastery or dependence) and never generates text. Hint text is generated and cached offline using `Qwen/Qwen3-0.6B` and checked by a rule-based validator.

---

## 2. Repository Architecture

| Directory | Owner | Purpose |
|---|---|---|
| `data/` | P3 | Frozen 600-task corpus (`data/tasks.jsonl`: 300 base + 300 `*_T` transfer variants across coding/MBPP and science/SciFact), reference solutions (`data/solutions.jsonl`), hint bank (`data/hints.jsonl`, 4,060 entries), freeze manifest (`data/stats/p3_freeze_manifest.json`), and P3 audit/validation scripts (`data/scripts/`). |
| `sim/` | P2 | Learner simulator (`sim/base.py`, Families A/B/C and 8 learner profiles), observable knowledge estimator (`sim/knowledge.py`), cross-family evaluation (`sim/cross_family.py`), and behavioral distribution-shift stress tests (`sim/stress_test.py`). |
| `rl/` | P1 | Gym-like `HumanFirstEnv` (`rl/env.py`), configurable reward/ablation wrapper (`rl/configured_env.py`), tabular/linear/LinUCB policies with action masking & evaluation freeze guards (`rl/policy.py`), heuristic baselines (`rl/baselines.py`), and policy registry (`rl/registry.py`). |
| `assist/` | P4 | Prompt templates (`assist/prompts.py`), rule-based compliance/leakage validator (`assist/validator.py`, `assist/rules.yaml`), offline hint generator (`assist/generate_hints.py`), fallback templates (`assist/fallback.py`), and LoRA fine-tuning/evaluation/audit suite (`assist/ft/`). |
| `scripts/` | P1/P3 | Leakage-free unseen-task split builder (`scripts/build_unseen_task_split.py`) and dev-tuned generalization runner (`scripts/run_p1_generalization.py`). |
| `analysis/` | P1/P4 | Seed-level aggregation with paired `t`-tests and 95% CIs (`analysis/compare.py`), plus plotting scripts (`analysis/plots.py`). |
| `configs/` | All | Versioned YAML experiment configs (`configs/grid/`, `configs/generalization_v1/`, `configs/generalization_v2/`, `configs/stress_test_v1.yaml`, `configs/qwen3_06b_lora_v1.yaml`). |
| `results/` | All | Committed summaries, manifests, logs, stress tests, and `v1` LoRA outputs/independent evaluations. |
| `tests/` | All | Automated regression, integrity, freeze, leakage, and provenance tests (`pytest`). |
| `paper/` | All | Integrated manuscript (`paper/manuscript.md`), provenance checker (`paper/check_reported_results.py`), and P1–P4 audit reports. |

---

## 3. Setup & Environment

Python 3.10+ (tested on Python 3.13.7) is required.

```bash
# Core CPU dependencies (RL, simulator, data audits, plotting, tests)
pip install numpy pandas scipy matplotlib pyyaml pytest

# Optional: P4 LoRA training & GPU inference (Colab T4 / CUDA)
pip install -r assist/ft/requirements-ft.txt
```

> **Note on Windows line endings:** `data/stats/p3_freeze_manifest.json` records hashes matching CRLF checkouts for `data/hints.jsonl` and `data/build_config.yaml`, whereas `results/qwen3_06b_lora_v1/evaluation/run_manifest.json` recorded Linux LF hashes from Colab. Keep this in mind if running raw-byte SHA checks across OSes.

---

## 4. Verification & Integrity Checks

Run these read-only checks from the repository root (`Main_EL/`):

```bash
# 0. On a fresh clone, first regenerate the gitignored P4 prepared split (required by test_p4_lora_semantic_audit.py)
python assist/ft/prepare_dataset.py --output-dir results/qwen3_06b_lora_v1/prepared

# 1. Full test suite (matches GitHub Actions CI)
python -m pytest -q tests/

# 2. Verify manuscript numbers match committed summaries
python paper/check_reported_results.py

# 3. Verify the 6 frozen P3 data artifacts
python data/scripts/freeze_manifest.py --verify

# 4. Run P3 dataset quality & hint validator checks
python data/scripts/data_checks.py
python tests/test_validator.py

# 5. Audit the v2 leakage-hardened LoRA split manifest
python data/scripts/audit_p3_leakage.py --manifest assist/ft/manifests/qwen3_06b_lora_v2_split.csv --summary assist/ft/manifests/qwen3_06b_lora_v2_split_summary.json --strict-abstracts
```

---

## 5. Running Each Workstream

### P1 — RL Benchmark, Ablations, & Unseen-Task Generalization (`rl/`, `run_experiment.py`)
- **Main benchmark (`A_novice_v2`, 8 seeds, 1,000 train + 100 eval episodes):**
  ```bash
  python run_experiment.py configs/grid/A_novice_v2__tabular_q.yaml
  python analysis/compare.py --ref A_novice_v2__tabular_q "results/A_novice_v2__*" --k 100 --out results/summary_A_novice_v2.md
  ```
- **Unseen-task generalization (`generalization_v2`, coding-clustered split + normalized `rl/policy.py` features):**
  ```bash
  python scripts/build_unseen_task_split.py --cluster-coding --out configs/generalization_v2/task_split.json
  python scripts/run_p1_generalization.py --version generalization_v2
  ```
  *Note:* Historical `results/generalization_v1/` is preserved as read-only evidence from an earlier unnormalized `get_features()` implementation (see [paper/p1_generalization_audit.md](paper/p1_generalization_audit.md)).

### P2 — Cross-Family Robustness & Behavioral Stress Tests (`sim/`)
- **Cross-family leave-one-family-out evaluation (`A`, `B`, `C`):**
  ```bash
  python -m sim.cross_family
  ```
- **Distribution-shift stress test suite (`sim/stress_test.py`):**
  Uses canonical `rl.policy.LinearQPolicy` & `TabularQPolicy` (with `.freeze()`/`.unfreeze()`), `rl.baselines` (`RuleBasedPolicy`, `AlwaysNonePolicy`, `FixedHumanFirstPolicy`), and proper `t`-distribution degrees of freedom (`df = n - 1`, plus independent-seed CIs across the 8 training seeds). Outputs write to `results/person2_stress_test_v2/`:
  ```bash
  python -m sim.stress_test
  ```

### P3 — Dataset Validation, Split Hardening, & Leakage Audit (`data/`)
- Frozen corpus integrity is verified with `data/scripts/freeze_manifest.py --verify`.
- `assist/ft/prepare_dataset.py` provides `abstract_text_strict()` (handles paper titles with nested parentheses) and `--cluster-coding` (groups coding tasks sharing a function name or `>= 0.50` prompt 5-gram Jaccard so near-duplicates such as `code_077` and `code_085` stay in the same split).
- The `v2` leakage-hardened split manifest is committed at `assist/ft/manifests/qwen3_06b_lora_v2_split.csv`.

### P4 — Qwen3-0.6B Hint Generation, LoRA Fine-Tuning, & Independent Evaluation (`assist/`)
- **`v1` Findings & Caveats ([paper/p4_final_independent_evaluation.md](paper/p4_final_independent_evaluation.md)):**
  - On the original 618 assisted pairs, rule-validator acceptance was `99.19%` (Base) vs. `99.51%` (LoRA) (`+0.32 pp`, 95% CI `-0.73` to `+1.27 pp`). This reflects **rule compliance, answer-conditioned Level-4 prompts, and self-distillation**, not semantic accuracy.
  - On the **gold-hidden independent challenge** (`results/qwen3_06b_lora_v1/independent_v1/`), both Base and LoRA predicted `SUPPORT` on all 23 science claims, scoring **`47.83%` (`11/23`)** (below the `52.17%` `CONTRADICT` majority baseline), and coding functional pass rate remains unmeasured.
- **Recomputing `v1` independent scores on CPU:**
  ```bash
  python assist/ft/independent_benchmark.py --predictions results/qwen3_06b_lora_v1/independent_v1/gpu_run_v1/predictions.jsonl
  ```
- **Preparing a `v2` retraining run:** See `README_P4_FT.md` and use `--cluster-coding` in `assist/ft/prepare_dataset.py` with a fresh `v2` config, anti-boilerplate prompt/validator updates, non-self-distilled or deduplicated targets, cosine LR + early stopping, and Docker-isolated coding grading (`assist/ft/docker_code_grader.py`).

---

## 6. Key Known Limitations

1. **Simulator-bounded RL results:** P1 and P2 transfer metrics come from `sim/base.py` latent transition equations rather than real learners.
2. **Validator vs. semantic quality:** Passing `assist/validator.py` does not imply factual correctness, pedagogical quality, or working code.
3. **No human evaluation:** Neither P3's 40-task annotation protocol nor P4's hint ratings have independent human-rater results committed.
4. **External P4 weights:** `results/qwen3_06b_lora_v1/training/adapter/` is stored in external Google Drive (`run_manifest.json` records its file SHA-256 hashes).

---

## 7. Interactive Research Studio UI (Windows CPU)

The `ui/` application provides an interactive workbench built directly on the genuine Python research modules (`sim/`, `rl/`, `assist/`) and recorded `qwen3_06b_lora_v2` Colab artifacts without modifying any frozen data files:

- **Mode 1 — Verified Colab Replay (`Hint & LoRA Lab` & `Benchmarks`):** Replays recorded `final_run_20261204` shards (`4,060` hints across `0/4`–`3/4`), dataset split funnel (`2,950` retained examples), LoRA loss curve (`r=4, alpha=8`, best step `250`), `480` paired evaluations, `46` independent challenges (`NOT MEASURED` for ungraded coding), and `person2_cross_family` metrics.
- **Mode 2 — Interactive CPU Simulation (`3-Family Studio`):** Executes synchronized Family A, B, and C `ConfiguredEnv` + `KnowledgeEstimator` + policy rollouts side by side, plus the 4-task smoke fixture (`code_001, sci_001, code_002, code_150`) and single-question interactive role-play.
- **Mode 3 — Live LLM Generation:** Automatically disabled on CPU when local Qwen weights/adapters are absent; cached offline hints are used without substituting another LLM.

**Start the FastAPI backend (Terminal 1, Windows PowerShell):**
```powershell
cd C:\Users\Gouri\Cogni\Main_EL
ui\backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir ui/backend --host 127.0.0.1 --port 8011
```

**Start the Vite + React frontend (Terminal 2, Windows PowerShell):**
```powershell
cd C:\Users\Gouri\Cogni\Main_EL\ui\frontend
npm install
npm run dev -- --port 5173
```

Then open `http://localhost:5173` in your browser.
