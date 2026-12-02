# Person 1 Audit: RL Evaluation Integrity & Unseen-Task Generalization (`p1_generalization_v1`)

## 1. Independent Code & Evaluation Protocol Audit

### Confirmed Defects & Fixes
1. **Action-mask bypass in `LinearQPolicy` and `LinUCBPolicy` (`rl/policy.py`, `run_experiment.py`):**
   - *Defect:* `LinearQPolicy.get_action` and `LinUCBPolicy.get_action` did not accept `valid_actions`. `run_experiment.py` caught the resulting `TypeError` silently and executed linear policies without operation-level action masking, while `LinearQPolicy.update` maximized over illegal next-state actions.
   - *Fix:* Added `valid_actions` and `next_valid_actions` masking to `LinearQPolicy` and `LinUCBPolicy`, and removed the silent `TypeError` fallback in `run_experiment.py`.
2. **Inconsistent `next_valid_actions=None` handling (`rl/policy.py`):**
   - *Defect:* `TabularQPolicy.update` treated `next_valid_actions=None` as empty (`best_next_q = 0.0`), unlike `get_action` which treated `None` as all actions valid.
   - *Fix:* Standardized `_normalize_valid_actions` across both selection and Bellman target calculation.
3. **Missing evaluation freeze guard (`rl/policy.py`):**
   - *Defect:* Policies lacked an explicit freeze lock during evaluation, and `TabularQPolicy.get_action` mutated `defaultdict` entries on unseen states.
   - *Fix:* Added `.freeze()` / `.unfreeze()` guards raising `RuntimeError` if `update()` is called while frozen, and non-mutating `.get()` lookups during evaluation.
4. **Global state mutation on `operation_caps` ablation (`rl/configured_env.py`):**
   - *Defect:* Enabling `operation_caps` mutated the shared `OPERATION_LEVEL_CAPS` dictionary in place across subsequent runs in the same Python process.
   - *Fix:* Restored `OPERATION_LEVEL_CAPS` via a `try/finally` context per step in `ConfiguredEnv`.
5. **Evaluation rows omitted in `analysis/compare.py`:**
   - *Defect:* `per_seed()` filtered `E.episode >= E.episode.max() - k + 1` without filtering `phase == 'eval'`, computing summary metrics from the final training episodes (with active exploration) instead of frozen evaluation episodes.
   - *Fix:* Updated `analysis/compare.py` to default to `--phase eval` whenever `eval` rows are present.

### Verified Clean Invariants
- **No latent state leakage (`rl/env.py`, `rl/configured_env.py`):** Policy observations expose only the 8 observable session/estimator features (`[domain, op, domain_bin, op_bin, difficulty, attempts_bin, help_bin, frustration_bin]`), never simulator-only learner mastery, dependence, or raw `task_id`.
- **Reward fidelity (`rl/configured_env.py`):** Progress, takeover penalty, full-assist penalty (`level == 4`), and terminal transfer gain (`post_transfer - pre_transfer`) match YAML weights.
- **Deterministic paired seeding (`run_experiment.py`):** Per-episode RNG streams derive deterministically from `SeedSequence([seed, episode, is_training])`.

## 2. Disjoint Unseen-Task Generalization Split (`p1_generalization_v1`)
- **Dataset:** `data/tasks.jsonl` (600 total records: 300 base tasks + 300 paired `*_T` transfer tasks).
- **Leakage-Free Grouping:** Connected components over `(task_id, transfer_task_id, abstract_key(base), abstract_key(transfer))` stratified by domain (`coding` / `science`), ensuring no task ID, transfer sibling, or shared science passage crosses split boundaries.
- **Partition Counts:** Train = 176 base (352 total), Dev = 62 base (124 total), Held-Out Test = 62 base (124 total).
- **Split Manifest SHA-256:** `e5c715569f2186ec8cb183b6e1fc16b51397f5f74ad9fb4c4e61c9cbd1b528b8` (`configs/generalization_v1/task_split.json`).
- **Dev-Locked Hyperparameters:** `tabular_q` = `{'alpha': 0.1, 'gamma': 0.95, 'epsilon': 0.1}`, `linear_q` = `{'alpha': 0.01, 'gamma': 0.95, 'epsilon': 0.05}` (selected on `dev` seeds `[100, 101, 102]`, frozen before `test`).

## 3. Held-Out Unseen-Task Results (Mean ± 95% CI across 10 independent seeds `[0..9]`)

| Policy | Train Reward | Unseen Test Reward | Gen. Gap (Train - Test) | Immediate Success | Unaided Post-Transfer | Norm. Transfer Gain | Assistance Spent |
|---|---|---|---|---|---|---|---|
| `tabular_q` | 1.841 ± 0.096 | 1.910 ± 0.089 | -0.069 ± 0.144 | 0.345 ± 0.014 | 0.256 ± 0.005 | 0.006 ± 0.005 | 8.537 ± 0.496 |
| `linear_q` | 2.388 ± 0.225 | 2.479 ± 0.197 | -0.091 ± 0.123 | 0.432 ± 0.057 | 0.285 ± 0.018 | 0.046 ± 0.026 | 9.413 ± 2.344 |
| `rule_adaptive` | 1.940 ± 0.073 | 2.093 ± 0.085 | -0.154 ± 0.102 | 0.515 ± 0.011 | 0.266 ± 0.002 | 0.020 ± 0.002 | 15.755 ± 0.111 |
| `always_none` | 1.315 ± 0.072 | 1.322 ± 0.059 | -0.007 ± 0.116 | 0.160 ± 0.007 | 0.274 ± 0.003 | 0.031 ± 0.002 | 0.000 ± 0.000 |
| `fixed_human_first` | 1.382 ± 0.139 | 1.588 ± 0.078 | -0.206 ± 0.123 | 0.597 ± 0.010 | 0.152 ± 0.004 | -0.133 ± 0.004 | 18.685 ± 0.192 |

## 4. Paired Comparisons vs. `rule_adaptive` on Unseen Test Tasks

| Policy | Δ Unseen Reward (95% CI) | p-value | Δ Transfer Gain (95% CI) | p-value | Δ Assistance Spent (95% CI) |
|---|---|---|---|---|---|
| `tabular_q` | -0.184 ± 0.091 | 0.0014 | -0.013 ± 0.005 | 0.0002 | -7.218 ± 0.541 |
| `linear_q` | 0.385 ± 0.161 | 0.0004 | 0.026 ± 0.026 | 0.0492 | -6.342 ± 2.385 |
| `always_none` | -0.771 ± 0.110 | 0.0000 | 0.011 ± 0.004 | 0.0001 | -15.755 ± 0.111 |
| `fixed_human_first` | -0.505 ± 0.057 | 0.0000 | -0.153 ± 0.004 | 0.0000 | 2.930 ± 0.124 |

## 5. Diagnostic Figures & Reproducibility Artifacts
- `results/generalization_v1/fig1_train_vs_eval_learning_curves.png`
- `results/generalization_v1/fig2_policy_generalization_comparison.png`
- `results/generalization_v1/seed_summary.csv`, `results/generalization_v1/paired_comparisons.csv`, `results/generalization_v1/learning_curves.csv`

## 6. Limitations
1. **Simulator-bounded validity:** Post-transfer scores reflect `sim.base.Learner` transition equations (`Family A`, `novice` profile) rather than human learners.
2. **Within-distribution task generalization:** Disjoint task IDs and science abstracts prevent item memorization, but held-out tasks share the same 4 operation types and 2 domains.
3. **Coarse state representation:** The 8-feature discretized state omits fine-grained prompt semantics, which limits how far linear/tabular policies can outperform domain-informed heuristics.

## Integration provenance and feature-normalization caveat (2 December 2026)

The numerical tables and figures above are **recorded evidence from Person 1's original feature implementation**, which encoded state features without the earlier repository's per-feature normalization. During integration we restored the repository's pre-existing normalized `get_features()` behavior to retain compatibility with the established benchmark and regression tests. Therefore **the old P1 branch's recorded metrics have not been re-executed under the reconciled current code and must not be advertised as freshly reproduced**. Their source CSVs remain preserved as historical experimental artifacts, with seed-level arithmetic verifiable from those files. A freshly run, separately versioned benchmark using the reconciled implementation is required before publishing new performance claims or comparing its values directly with the older benchmark.

The disjoint train/dev/test task identities and recorded split remain available for that run. These results are simulated and do not measure student accuracy.
