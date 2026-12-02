# P4 accuracy and leakage audit

**Scope.** Read-only audit of the committed Qwen3-0.6B LoRA training and paired evaluation. It preserves the original 618 paired outputs, validator summary, frozen data, run configuration and adapter. Outputs are versioned under `results/qwen3_06b_lora_v1/audit_v2/`. The P4 split audit passed its structural checks; the separate committed P3 freeze-manifest verification failed for two already-committed artifacts (detailed below).

## Conclusion

The reported 99.19% base and 99.51% LoRA values are **rule-validator acceptance rates, not general measures of hint correctness**. Acceptance combines a limited format/level-compliance check with lexical leakage rules; the validator has a few structural checks such as Level 4 answer presence, science label-token matching and code syntax, but it does not run coding tests or verify scientific evidence. A diagnostic suite confirms it accepts irrelevant and intentionally incorrect advice, and misses a low-level science label disclosure when the bare label appears without the polarity verbs it looks for. The score is therefore primarily a measure of conformity to encoded rules, with a narrow answer-format component.

No independent human rating was conducted. The new science label score is answer-conditioned because the Level 4 generation prompt includes the gold label and evidence. Coding correctness was not measured because this workspace has no isolated, resource-limited environment for running untrusted generated code; code was inspected statically only. The audit does not establish a semantic accuracy gain or a real learner benefit.

## Split and leakage audit

The standalone script regenerated the base/transfer and abstract-cluster assignments from the frozen task file and recorded seed/ratios, then compared them with the committed split manifest. It also checked the prepared examples and raw evaluation pairs against the prepared test split.

| Split | Base tasks | Base plus transfer task IDs | Task groups | Prepared examples |
|---|---:|---:|---:|---:|
| Train | 208 | 416 | 190 | 2,822 |
| Development | 46 | 92 | 41 | 599 |
| Test | 46 | 92 | 41 | 618 |

The 300 base/transfer pairs are complete; none crosses split or group boundaries. Regenerated assignments match all saved manifest rows. There are zero train/test or development/test task-ID overlaps and zero task-group overlaps. Exact normalized task-prompt overlap and exact science-abstract overlap across splits are both zero. There are zero cross-split five-token-shingle near-duplicate pairs at the split threshold Jaccard ≥0.95; review thresholds Jaccard ≥0.85 for science abstracts and ≥0.90 for coding prompts also returned zero cross-split pairs. Example IDs, full prompt hashes and stored 16-character prompt hashes have zero duplicates across prepared examples. All 618 paired output rows match the held-out test IDs, order, metadata and prompt hashes.

The lower-level prepared prompts contain no explicit reference-solution or gold-label marker. Level 4 is intentionally answer-conditioned: the prepared splits contain 454 coding prompts with reference solutions and 543 science prompts with the gold label/evidence. This is permitted by the Level 4 design, but makes Level 4 science label agreement unsuitable as independent claim-verification evidence. Science evidence sentences in lower-level prompts are present only as source-abstract context where the prompt design includes the abstract.

The required command `python data/scripts/freeze_manifest.py --verify` **fails** against the committed `data/stats/p3_freeze_manifest.json`: `hints.jsonl` is recorded as SHA-256 `7f395823c062ed0c66991bda9fa41f478c072a6e6cc668bca4fba34379f4847f` / 1,111,386 bytes but the current committed file is `21977cdc59e48f5b8a37739d9f362d6b43fe0fea6da32ba001ba98405fdb4e28` / 1,107,326 bytes; `build_config.yaml` is recorded as `8175a6e1890f4a78ffc8a28653c97b5fc92867003530d0fc95a0997fdb27ac47` / 413 bytes but currently hashes to `f006ad43aa5babb7001cbf05ac91958b7eac32fe6db799ae920a5025104461ca` / 407 bytes. The discrepancy is present in the fetched `origin/main` base of this branch; this P4 audit made no changes to either file or the manifest. The P3 freeze baseline requires its owner/team to reconcile before that specific check can pass.

The pinned model revision `c1899de289a04d12100db370d81485cdf75e47ca` matches the preparation summary, training metadata, configuration and evaluation manifest. The run manifest config hash also matches. The training script consumes train/development data and selects by development loss; the paired evaluator consumes test prompts. This verifies the documented pipeline boundary, but cannot establish whether anyone informally inspected test outputs during earlier development. Public-pretraining overlap cannot be determined from repository artifacts. The preparation summary hashes source data but not the historical preparation/validator code; the audit reruns the current checked-in implementation and reproduces the recorded source counts, but cannot prove historical byte identity of that code.

## Self-distillation and validator filtering

The raw hint bank contains 4,060 records: 4,030 Qwen-sourced, 9 handwritten and 21 fallback. The current preparation filter includes all 4,030 Qwen and 9 handwritten records after validation; it excludes 21 fallback records by source and finds zero additional Qwen/handwritten records failing the current validator.

Only the training split feeds SFT: 2,813 Qwen pseudo-labels and 9 handwritten examples (2,822 total). Development contains 599 Qwen targets used for loss/checkpoint selection. The prepared test split contains 618 Qwen targets, but the training script reads only train/development data and the evaluation script generates outputs from test prompts without using the stored test responses as targets.

The training target distribution is heavily validator-selected and self-distilled from the base model. This can improve the adapted model’s match to the validator’s detectable patterns without improving factual accuracy or usefulness. The same validator is used to report the headline acceptance score, creating selection/measurement coupling. The small handwritten subset is not an independently validated expert gold set.

## Training and development loss

The run completed 531 optimizer steps over three epochs. Training loss was logged every 25 steps; development loss was evaluated at steps 100, 200, 300, 400, 500 and 531.

| Step | Development loss |
|---:|---:|
| 100 | 0.07958 |
| 200 | **0.06921** |
| 300 | 0.07080 |
| 400 | 0.07055 |
| 500 | 0.07250 |
| 531 | 0.07246 |

The saved adapter corresponds to the best development checkpoint, step 200, with best metric 0.0692079; the supplied checkpoint state identifies that checkpoint as `best_model_checkpoint`. The final metadata evaluation of the restored best adapter is also 0.0692079. The last scheduled, pre-restore development loss is about 4.7% above the minimum, while training loss trends downward (global train loss 0.06626). This is consistent with a modest late-run plateau or overfit signal, not proof of memorization. The finite log shows no loss divergence; a CUDA allocator warning occurred but the run completed. The log is too sparse to establish memorization or diagnose individual examples.

Figure: [`results/qwen3_06b_lora_v1/audit_v2/training_dev_loss.png`](../results/qwen3_06b_lora_v1/audit_v2/training_dev_loss.png), with vector copy at [`training_dev_loss.svg`](../results/qwen3_06b_lora_v1/audit_v2/training_dev_loss.svg).

## Original validator comparison

| Measure | Base Qwen | LoRA |
|---|---:|---:|
| Validator acceptance | 99.19% | 99.51% |
| Compliance | 99.35% | 99.51% |
| Leakage flagged | 0.16% (1/618) | 0.00% (0/618) |
| Mean latency | 1.53 s | 2.62 s |

The paired acceptance difference is +0.32 percentage points (task-cluster bootstrap 95% CI −0.73 to +1.27 pp), which includes zero. LoRA is about 72% slower in this run. Acceptance by domain is 98.51% vs 98.88% for coding (`n=268`) and 99.71% vs 100% for science (`n=350`). By level, base vs LoRA is L1 100%/100% (`n=155`), L2 97.42%/98.06% (`n=155`), L3 100%/100% (`n=155`), and L4 99.35%/100% (`n=153`). These are descriptive validator outcomes, not semantic correctness rates.

Non-accepted cases by domain, level and model were: coding L2 base—one each `solution_ngram`, `too_short`, `prompt_echo`, and `code_present`; coding L2 LoRA—two `too_short` and one `code_present`; science L4 base—one `no_answer`. There were no other automated failures. The `no_answer` reason is an answer-format/label mismatch code, not evidence that the rule system verified the cited science evidence.

## Stronger CPU-only semantic diagnostics

### Science Level 4 label agreement

A deterministic parser accepts exactly one explicit `Correct label:` field and separately counts ambiguous or unparseable outputs. Both systems produced a parseable label on all 86 Level 4 science outputs across 18 task-group clusters. Base matched the gold label on 85/86 (98.84%; cluster-bootstrap 95% CI 96.39–100%); LoRA matched 86/86 (100%; CI 100–100%). The paired difference was +1.16 pp with cluster-bootstrap 95% CI 0–3.61 pp. The only base mismatch is `example_id=a5e99af90a42170a4307` (`sci_004`): gold `CONTRADICT`, base predicted `SUPPORT`. There were zero ambiguous outputs and zero abstentions for both models.

**Interpretation caveat:** the Level 4 science prompt itself supplies the gold label and evidence. This measures label reproduction under answer conditioning, not independent scientific reasoning or evidence verification. The paired interval includes zero and the sample is small.

### Coding Level 4 static inspection

No generated code was run. A Python AST parser extracted a candidate from all 67 coding Level 4 outputs per model and found syntactically valid source in all 67 (100% static parse coverage; 23 task-group clusters). The expected function name appeared in 56/67 outputs for each system. Candidate ASTs exactly matching the supplied reference were 46/67 base and 48/67 LoRA (68.7% vs 71.6%; cluster-bootstrap intervals 49.30–87.30% and 52.11–90.14%). Since the prompt includes the reference solution, this is only source-copy agreement; it is not correctness. No reference tests were executed, so test-pass rate is **not measured** and coverage for actual behavioral correctness is **0/67 evaluated**.

### Validator diagnostic suite

The fixed seven-case suite is not a new benchmark and was not used to tune the validator. It shows:

- Incorrect advice and an irrelevant hint both pass without any warning.
- A science label disclosure using “the abstract supports/contradicts the claim” is caught by the label-leak rule.
- A bare `Correct label: SUPPORT/CONTRADICT` disclosure is not identified as leakage; the short example is rejected for length only.
- Prompt-header echo, non-question Level 1 format and malformed fenced Python are caught by their corresponding structural checks.

These are designed diagnostic examples, not estimates of validator sensitivity/specificity. The validator can also flag valid prose or give an uninformative reason label. It does not judge relevance, factual correctness, evidence entailment, or educational value.

## Reproduction

Run from the repository root. Audit outputs are in the versioned `audit_v2/` folder; `--force` replaces only those derived audit files, not the original experiment artifacts.

```bash
./.venv/bin/python assist/ft/audit_lora_leakage.py --force
./.venv/bin/python assist/ft/evaluate_lora_semantics.py --force
MPLCONFIGDIR=/tmp/mainel-mpl-cache ./.venv/bin/python assist/ft/plot_training_loss.py --force
./.venv/bin/python assist/ft/recompute_lora_summary.py \
  --config configs/qwen3_06b_lora_v1.yaml \
  --evaluation-dir results/qwen3_06b_lora_v1/evaluation \
  --output-dir /tmp/qwen3_06b_lora_v1_recomputed \
  --compare-summary results/qwen3_06b_lora_v1/evaluation/summary.json
./.venv/bin/python -m pytest -q tests/test_p4_lora_semantic_audit.py tests/test_p4_recompute_integrity.py tests/test_p4_ft_protocol.py
./.venv/bin/python -m pytest -q tests/
./.venv/bin/python -m paper.check_reported_results
./.venv/bin/python data/scripts/freeze_manifest.py --verify
```

## Remaining limitations

- No isolated, resource-limited code runner was implemented; model code was never executed.
- Science Level 4 labels were revealed in the prompt, so label agreement is answer-conditioned.
- No independent human ratings were conducted.
- Test-group separation is verified from committed code/data, but informal prior inspection and base-model pretraining overlap cannot be established from artifacts.
- The original validator acceptance rate remains near ceiling and should be reported as rule compliance/acceptance, not genuine overall correctness.
- No end-to-end learner transfer or teaching benefit was measured for LoRA.


## Integration verification note (2 December 2026)

The earlier P4 audit report above recorded an environment-specific SHA mismatch in two frozen files during its original run. The P3 freeze manifest checker and the audit compare the same on-disk bytes; fresh CI must regenerate ignored P4 prepared splits before auditing and then verify the six committed frozen-file hashes. The original audit artifact remains preserved as historical evidence. Do not represent those old local mismatches as the current repository state without rerunning both validators. P1's new held-out task benchmark remains simulator-based; its scores do not measure real student performance.
