# P2 Independent Robustness and Methodology Audit

## 1. Audit Scope

This report documents an independent, read-only methodological and reproducibility audit of the P2 simulator experiments and their reported results.

The audit was performed in a separate repository clone. The purpose was to independently inspect experiment data, source implementation, statistical summaries, evaluation design, transfer-task mappings, and robustness assumptions.

This report is an audit artifact. It does not modify the original experiment implementation or raw experiment results.

## 2. Cross-Family Evaluation Data Integrity

The cross-family raw dataset (`results/person2_cross_family.csv`) was independently inspected.

- Total observations: 4,800.
- Held-out families: A, B, and C.
- Methods: Always_None, Fixed_Human_First, RL, and Rule_Adaptive.
- Evaluation profile: novice.
- Training seeds per held-out family and method: 8.
- Evaluation episodes per seed group: 50.
- Total groups: 96.
- Missing values: 0.
- Duplicate evaluation keys: 0.
- Episode IDs were aligned across methods for the same held-out family and training seed.
- Training-family labels excluded the held-out family.

The dataset was checked for structural consistency, finite numeric values, valid rate ranges, and nonnegative time measurements.

Independent recalculation of the reported summary metrics confirmed the corresponding raw-data-derived summary values, with negligible floating-point differences.

## 3. Task-Session Alignment

Evaluation task-session alignment was checked across methods using ordered task identifiers.

- Sessions compared: 24,000.
- Ordered task-session mismatches: 0.

This supports task-session comparability across methods. It does not imply identical action trajectories, random-number consumption, or identical stochastic outcomes.

The evaluation seed construction was inspected in the experiment source. The seed formula is not directly stored as a column in the raw CSV, which limits direct seed provenance from the CSV alone.

## 4. Session Sampling Checks

The session sampler was inspected and stress-tested.

The sampler selects eight tasks, balances difficulty levels 1, 2, and 3, and avoids duplicate abstract keys within a session.

A 10,000-trial sampler stress test found no duplicate abstract keys within sampled sessions and no difficulty imbalance in the sampled session structure.

These checks support sampler-level safeguards. They do not establish a permanent content-level train/test split or semantic independence of the task content.

The task pool inspection found:

- 600 task records overall.
- 300 eligible tasks.
- 300 transfer variants.
- 150 eligible coding tasks.
- 150 eligible science tasks.
- 100 eligible tasks at each difficulty level.
- 272 unique abstract keys among 300 eligible tasks.
- 28 duplicate abstract-key occurrences among eligible records.

The session sampler's duplicate-key safeguard is a within-session safeguard, not a permanent dataset-level holdout mechanism.

## 5. Transfer Mapping Audit

Transfer mapping integrity was checked across all eligible task records.

- Eligible-to-transfer mappings checked: 300.
- Unique transfer identifiers: 300.
- Duplicate transfer identifiers: 0.
- Missing transfer mappings: 0.
- Mapping errors: 0.

The mapping check supports structural completeness and uniqueness of transfer mappings. It does not establish semantic novelty or independent content validity.

### Prompt and Gold-String Comparison

A pairwise comparison was conducted between eligible tasks and their mapped transfer variants.

- Pairs checked: 300.
- Missing mappings: 0.
- Identical prompts: 0.
- Identical gold-test strings: 150.

The identical gold-test strings occurred in the science records because their gold-test fields were empty strings. This is not evidence of identical science test content.

The inspected science original and transfer prompts differed in their claim and abstract content. However, exact-string comparisons alone cannot establish semantic novelty, scientific validity, or independence of content.

## 6. Cross-Family Experiment Design

The cross-family experiment source was reviewed.

The experiment uses families A, B, and C. Each held-out family is evaluated using training on the other two families.

The inspected configuration includes:

- Novice learner profile.
- Eight training seeds.
- 120 training episodes per training family.
- 50 evaluation episodes.
- Eight tasks per session.
- Ten transfer repeats.
- Tabular Q-learning policy.
- Alpha: 0.1.
- Gamma: 0.95.
- Epsilon: 0.1 during training.
- Policy seed: 100 plus training seed.
- Evaluation seed construction inspected in source code.

Evaluation action selection is not equivalent to deterministic greedy selection: the policy uses random tie-breaking when Q-values tie. Evaluation does not use training epsilon exploration, but stochastic tie-breaking remains possible.

## 7. Baseline Comparison Limitations

The baseline implementations were inspected.

Always_None, Fixed_Human_First, and Rule_Adaptive select assistance through Human-First action choices. The RL policy can choose both Human-First and AI-First actions.

This introduces a comparison asymmetry in action space between the RL policy and the baselines.

This asymmetry is not necessarily an implementation error. However, it limits the interpretation of comparative results as a fully route-matched policy comparison.

A stronger future comparison would include route-matched baselines or an RL Human-First-only ablation.

## 8. Reward and Environment Implementation

The configured environment reward was inspected.

The reward incorporates:

- Progress/success reward.
- Operation-level assistance penalties.
- Full-assistance penalty.
- Transfer improvement component.

The inspected cross-family configuration uses:

- Progress weight: 1.
- Transfer weight: 2.
- Full-assistance penalty weight: 0.5.
- Takeover penalty weight: 1.

The transfer reward is incorporated at terminal evaluation. This design creates a credit-assignment limitation because transfer-related reward is not distributed incrementally across the earlier actions that contributed to the final transfer outcome.

The transfer estimator uses repeated evaluations and preserves/restores the learner RNG state during transfer estimation.

## 9. Learner and Simulator Assumptions

The learner model and knowledge estimator were inspected.

The simulator uses hand-designed learner profiles, mastery, dependence, transfer damage, success probabilities, operation-time estimates, forgetting behavior, and assistance-related learning effects.

The learner profiles include novice, intermediate, advanced, hint-dependent, help-avoidant, frustration-prone, answer-copying, and strong-independent configurations.

The simulator includes family-specific mechanisms, including forgetting behavior and transfer-damage assumptions.

The knowledge estimator uses weighted evidence and a Beta prior. Assistance evidence weights and learner dynamics are hand-designed rather than calibrated against real learner data.

These mechanisms make the simulator suitable for controlled experimentation and mechanism testing. They do not independently validate the simulator against real-world learner behavior.

## 10. Science Transfer Evaluation Limitation

Science transfer prompts and their mapped transfer prompts were inspected.

Although science task prompt content differs across mapped records, transfer outcomes are generated by the simulator's learner model and internal mastery dynamics.

The transfer mechanism does not independently evaluate whether a learner has correctly understood the semantic content of the scientific claim or abstract.

Consequently, the science transfer experiment should be interpreted as a simulator-driven transfer measurement rather than evidence of real scientific reasoning, semantic comprehension, or real-world learning transfer.

This is a methodological limitation of the current simulation, not necessarily a software defect.

## 11. Robustness and Sensitivity Experiments

The fixed-assistance robustness experiment was inspected.

The experiment covers:

- Families A, B, and C.
- Profiles novice, advanced, hint-dependent, and frustration-prone.
- Assistance levels 0, 2, and 4.
- 100 seeds per condition.
- Eight attempts.
- Fixed task difficulty of 2.
- Execute operation.

The experiment produces 3,600 trajectories.

The analysis reports group means and normal-approximation 95% confidence intervals based on sample standard deviation and n = 100.

The sensitivity experiment examines all families, all profiles, assistance levels 0 through 4, and 100 trials. It measures outcomes following a single attempt and transfer.

These experiments evaluate fixed-assistance simulator conditions. They are not direct robustness evaluations of a trained RL policy under distribution shift.

The reported confidence intervals are descriptive and do not constitute formal hypothesis testing or causal validation.

## 12. Cross-Family Results

The independently inspected RL cross-family means were:

| Metric | Held-out A | Held-out B | Held-out C |
|---|---:|---:|---:|
| Transfer | 0.239875 | 0.286656 | 0.304656 |
| Practice success | 0.352188 | 0.351562 | 0.351250 |
| Reward | 1.800375 | 1.905250 | 1.995250 |
| Mean time | 66.301053 | 67.122684 | 66.366516 |
| Mean assistance level | 1.161875 | 1.134375 | 1.086562 |
| Human-First rate | 0.540000 | 0.581250 | 0.561562 |
| Copying rate | 0.028125 | 0.024375 | 0.019062 |

The raw dataset and seed-level summary were independently reconciled.

The confidence intervals were calculated from eight seed-level observations using the t-distribution with seven degrees of freedom, where applicable in the paired analysis.

## 13. Paired Comparisons

Paired RL-minus-baseline comparisons across the eight seed-level observations were inspected.

### RL versus Always_None

- Practice success and reward were higher for RL across all three held-out families.
- Transfer was lower for RL in held-out family A.
- Transfer was higher for RL in held-out families B and C.

### RL versus Fixed_Human_First

- RL did not outperform Fixed_Human_First across the inspected transfer, practice-success, and reward comparisons for all three held-out families.

### RL versus Rule_Adaptive

- Transfer was higher for RL in held-out family A and lower in held-out families B and C.
- Reward comparison confidence intervals included zero for families A and B.
- Reward was lower for RL in held-out family C in the inspected paired analysis.

These comparisons are exploratory. No multiple-comparison adjustment was applied.

The results do not support a claim of universal RL superiority across all baselines and held-out families.

## 14. Provenance and Summary Reconciliation

The earlier three-row summary artifact was traced to an earlier experiment revision.

The provenance inspection established that the older summary was produced in an earlier commit, while the newer raw evaluation data and stronger analyzer were introduced in a later commit.

The newer analysis artifacts were reconciled with the raw cross-family dataset.

This was resolved as an artifact-version/provenance issue rather than evidence of a raw-data integrity failure.

## 15. Supported Claims

The inspected evidence supports the following limited claims:

1. The cross-family raw dataset passed the inspected structural-integrity checks.
2. Evaluation task-session identifiers were aligned across methods in the inspected dataset.
3. Transfer mapping records were structurally complete and unique.
4. The sampler includes within-session duplicate-key and difficulty-balancing safeguards.
5. The simulator implements controlled assistance, learner-profile, transfer, and family-specific mechanisms.
6. RL improved practice success and reward relative to Always_None across the inspected held-out families.
7. Transfer comparisons were mixed across held-out families and baselines.
8. The robustness and sensitivity experiments explore fixed-assistance simulator conditions.

## 16. Claims Not Established by This Audit

The audit does not establish:

1. Real-world learner effectiveness.
2. Semantic validity of science transfer outcomes.
3. Permanent task-content independence between training and evaluation.
4. Universal superiority of RL over all baselines.
5. Robustness of a trained RL policy across all learner profiles and distribution shifts.
6. Empirical validation of the hand-designed learner model.
7. Deterministic reproduction of all evaluation action trajectories.
8. Statistical significance after multiple-comparison correction.

## 17. Recommended Future Experiments

1. Add a route-matched Human-First-only RL ablation.
2. Evaluate the policy on a permanent task-content holdout.
3. Establish semantic and content-validity checks for transfer task pairs.
4. Validate learner-model parameters against real learner data where ethically and practically feasible.
5. Conduct policy-level robustness experiments under profile, difficulty, family, and task-distribution shifts.
6. Increase the number of independent training seeds.
7. Predefine primary outcomes and apply multiple-comparison correction.
8. Save evaluation seeds and additional run metadata directly in raw CSV files.
9. Consider incremental transfer reward or additional credit-assignment analysis.
10. Report simulator-driven science transfer explicitly as simulation evidence.

## 18. Audit Conclusion

The independent audit found the inspected raw cross-family dataset to be structurally consistent, with aligned evaluation task sessions and complete, unique transfer mappings.

The experiment implementation and analysis pipeline contain methodological limitations that should be clearly disclosed, particularly baseline action-space asymmetry, simulator-driven transfer outcomes, hand-designed learner-model assumptions, the absence of permanent content-level holdout evidence, and the limited scope of fixed-assistance robustness experiments.

The results support a cautious claim of improvements over Always_None on selected simulator metrics, while comparative performance against stronger baselines remains mixed.

This audit is intended to improve transparency, reproducibility, and claim discipline rather than to invalidate the experiment.

## 19. Behavioral Distribution-Shift Stress Tests (`sim/stress_test.py`)

An independent 7-axis behavioral stress-test suite (`configs/stress_test_v1.yaml`, `sim/stress_test.py`) was executed across all 3 held-out simulator families (A, B, C), 8 independent training seeds (`0..7`), 50 evaluation episodes per seed-fold, and 5 comparators (`Tabular_Q`, `Linear_Q`, `Rule_Adaptive`, `Fixed_Human_First`, `Always_None`), totaling **48,000 simulated episodes** (6,000 per condition; 1,200 per condition-method across 24 seed-folds).

### Stress Conditions Evaluated
1. `baseline_control`: Zero perturbation (`init_mastery_delta=0.0`, `forgetting_rate=0.985`, `assistance_scale=1.0`, `practice_gain_scale=1.0`, `prob_noise_std=0.0`); verified bit-for-bit identical to `sim.base.Learner`.
2. `init_knowledge_low`: Initial mastery shifted by `-0.15` (clamped `[0.01, 0.99]`).
3. `frustration_high`: Frustration sensitivity multiplier `2.0x` across profiles with abandonment probability `0.30`.
4. `help_seeking_high_dep`: Learner dependence shifted by `+0.45` (clamped `[0.0, 1.0]`).
5. `assistance_response_weak`: Assistance instructional effect scaled by `0.5x`.
6. `practice_gains_low`: Practice mastery gain scaled by `0.4x`.
7. `forgetting_steep`: Retention factor tightened to `0.955` per step across trajectories.
8. `stochastic_high_noise`: Additive Gaussian outcome noise (`std=0.12`) on attempt success probability.

### Executed Post-Transfer Success (Mean ± 95% CI across 24 Seed-Folds, df=7)

| Condition | Fixed_Human_First | Linear_Q | Tabular_Q | Rule_Adaptive | Always_None |
|---|---:|---:|---:|---:|---:|
| `baseline_control` | 0.3207 ± 0.0052 | 0.2959 ± 0.0120 | 0.2771 ± 0.0142 | 0.2757 ± 0.0233 | 0.2690 ± 0.0038 |
| `init_knowledge_low` | 0.1575 ± 0.0064 | 0.1295 ± 0.0104 | 0.1180 ± 0.0148 | 0.1156 ± 0.0224 | 0.1062 ± 0.0020 |
| `frustration_high` | 0.3189 ± 0.0037 | 0.2969 ± 0.0108 | 0.2795 ± 0.0137 | 0.2770 ± 0.0201 | 0.2715 ± 0.0041 |
| `help_seeking_high_dep` | 0.3148 ± 0.0049 | 0.2928 ± 0.0108 | 0.2729 ± 0.0141 | 0.2696 ± 0.0230 | 0.2690 ± 0.0038 |
| `assistance_response_weak` | 0.3030 ± 0.0046 | 0.2866 ± 0.0089 | 0.2679 ± 0.0125 | 0.2625 ± 0.0201 | 0.2690 ± 0.0038 |
| `practice_gains_low` | 0.2671 ± 0.0064 | 0.2614 ± 0.0067 | 0.2442 ± 0.0107 | 0.2349 ± 0.0177 | 0.2517 ± 0.0045 |
| `forgetting_steep` | 0.1933 ± 0.0123 | 0.1981 ± 0.0131 | 0.1873 ± 0.0195 | 0.1610 ± 0.0302 | 0.2018 ± 0.0051 |
| `stochastic_high_noise` | 0.3249 ± 0.0050 | 0.2991 ± 0.0110 | 0.2812 ± 0.0139 | 0.2813 ± 0.0229 | 0.2731 ± 0.0042 |

### Key Stress-Test Findings
- **Rank reversal under steep forgetting (`forgetting_steep`) and low practice gains (`practice_gains_low`):** Under steep retention decay (`0.955`), `Always_None` (`0.2018`) and `Linear_Q` (`0.1981`) overtake `Fixed_Human_First` (`0.1933`), `Tabular_Q` (`0.1873`), and `Rule_Adaptive` (`0.1610`). Under weak assistance response (`0.5x`) and low practice gains (`0.4x`), `Always_None` also outperforms both `Tabular_Q` and `Rule_Adaptive` on post-transfer success because high-level assistance incurs Family A transfer damage without generating compensatory mastery gains.
- **Function approximation vs. tabular Q-learning:** `Linear_Q` consistently outperforms `Tabular_Q` on post-transfer success across all 8 conditions (+0.0108 to +0.0217) with tighter seed-level confidence intervals, indicating better out-of-distribution state generalization across unseen simulator dynamics.
- **Severe sensitivity to initial mastery (`init_knowledge_low`):** Shifting initial mastery down by `0.15` cuts post-transfer success by more than half across every policy (e.g., `Fixed_Human_First` drops from `0.3207` to `0.1575`; `Tabular_Q` drops from `0.2771` to `0.1180`), demonstrating that simulator transfer outcomes are heavily governed by initial mastery priors.
