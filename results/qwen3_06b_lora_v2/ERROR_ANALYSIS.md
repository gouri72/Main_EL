# Qwen3-0.6B LoRA v2: error analysis

## Automated paired case categories

The paired error-case file includes all 480 actual base/LoRA outputs. “Pass” means accepted by the rule validator, not independently verified as correct or helpful.

| Paired validator outcome | Count |
|---|---:|
| Both pass | 441 |
| Base fails; LoRA passes | 19 |
| LoRA fails; base passes | 6 |
| Both fail | 14 |

There are 33 base validator-failure rows and 20 LoRA validator-failure rows. Reason counts below are non-exclusive because one output can trigger multiple rules:

| Flag category | Base | LoRA |
|---|---:|---:|
| Label leakage | 14 | 11 |
| Evidence n-gram leakage | 9 | 7 |
| Too short | 4 | 2 |
| Generic hint | 4 | 0 |
| Too long | 2 | 0 |
| Not a question | 2 | 2 |

Counts are derived from `final_run_20261204/evaluation/validator_failures.csv`; the underlying paired examples are in `paired_error_cases.csv` and `paired_outputs.jsonl`.

## Representative actual outputs

### Caught by the automated validator

- **Coding, `code_007`, execute, level 2** (base fails / LoRA passes): base produced “Concept: Use rounding strategy.” and was flagged as too short. LoRA produced “Use the concept of rounding to the nearest multiple of a specific number.” It passed the configured checks. This demonstrates a validator criterion outcome; it does not establish that the LoRA text is a better teaching intervention.
- **Science, `sci_068`, debug/verify, level 1** (LoRA failure): LoRA asked, “Do you think tricyclic antidepressants are more effective than selective serotonin reuptake inhibitors in treating migraines?” The validator flagged an evidence n-gram overlap. The flag is a lexical/overlap rule result; it does not by itself determine whether the question is factually wrong.
- **Coding, `code_138`, execute, level 2** (both fail): both models produced “Use the concept of minimum.” and triggered the short-output rule.

### Qualitative semantic concerns from unblinded inspection

The examples above were inspected after model identity was known. They are illustrative, assistant-inspected observations, not independent human ratings or human-verified findings. Some outputs that pass the automatic checks may still be generic, poorly matched to the requested operation, overly prescriptive, or factually mistaken. For example, the validator's acceptance of a hint about “rounding strategy” cannot establish that its mathematical advice is sound. The current automated evidence does not quantify operation mismatch or semantic correctness.

## What the validator does and does not detect

The rule validator detects selected patterns such as explicit solution/test or gold-label leakage, evidence-text overlap, and formatting/level-compliance violations. It does not reason reliably about whether a scientific statement is true, whether the learner can use the hint, whether the hint addresses the labeled operation, or whether the amount of help is educationally appropriate in context. Lexical overlap can also flag harmless wording or miss paraphrased leakage. False positives and false negatives are therefore expected.

The training targets are largely outputs from the same base model, with rule-based filtering and deduplication. Since the evaluation criterion is also rule-based, higher acceptance can reflect better conformity to those rules and selection effects. No human ratings were collected; no human semantic evaluation is claimed.
