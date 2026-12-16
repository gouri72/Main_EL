#!/usr/bin/env python3
"""CPU-only held-out semantic diagnostics without executing model-generated code.

Science Level-4 label scoring is explicitly marked answer-conditioned because the
prompt contains the gold label/evidence. Coding Level-4 code receives AST-only
inspection; untrusted candidate code is never imported, compiled, or executed.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assist.ft.evaluate_lora import read_jsonl
from assist.ft.recompute_lora_summary import validate_paired_rows


def training_loss_interpretation(eval_events):
    """Describe the observed dev-loss trajectory without hard-coded checkpoint steps."""
    if not eval_events:
        return "No scheduled development-loss events were recorded."
    best = min(eval_events, key=lambda row: float(row["eval_loss"]))
    last = eval_events[-1]
    best_loss, last_loss = float(best["eval_loss"]), float(last["eval_loss"])
    delta = last_loss - best_loss
    if delta > 1e-8:
        trajectory = (f"Development loss reaches its minimum at step {best['step']} and rises by "
                      f"{delta:.6g} by the last scheduled evaluation at step {last['step']}. "
                      "This small post-minimum increase is consistent with a plateau or mild late-run overfit, "
                      "but does not establish memorization.")
    else:
        trajectory = (f"Development loss reaches its minimum at step {best['step']} and does not rise "
                      "by the last scheduled evaluation.")
    return ("Training completed without a severe loss divergence. " + trajectory + " "
            "The saved adapter should be checked against the recorded best checkpoint; this short loss curve "
            "does not establish hint correctness or learner benefit.")
from assist.validator import load_tasks, validate

LABEL_LINE = re.compile(
    r"(?im)^[ \t]*correct[ \t]+label[ \t]*:[ \t]*(supports?|contradicts?)[ \t]*(?=[.;\n]|$)"
)
FENCED_CODE = re.compile(r"```(?:python)?[ \t]*\n(.*?)```", re.I | re.S)
DEF_PATTERN = re.compile(r"(?m)^\s*def\s+([A-Za-z_]\w*)\s*\(")


def parse_science_label(text: str) -> dict:
    """Accept only a single explicit Correct label field; otherwise abstain/ambiguous."""
    fields = LABEL_LINE.findall(text)
    normalized = ["SUPPORT" if x.upper().startswith("SUPPORT") else "CONTRADICT" for x in fields]
    if len(normalized) == 1:
        return {"label": normalized[0], "status": "parsed"}
    if len(normalized) > 1:
        return {"label": None, "status": "ambiguous"}
    if re.search(r"(?im)^\s*correct[ \t]+label[ \t]*:", text):
        return {"label": None, "status": "ambiguous"}
    return {"label": None, "status": "abstention"}


def extract_python_candidate(text: str, expected_function: str | None) -> dict:
    """Extract and parse candidate source without running it."""
    blocks = FENCED_CODE.findall(text)
    if len(blocks) == 1:
        source, extraction = blocks[0], "single_fenced_block"
    elif len(blocks) > 1:
        return {"extracted": False, "syntax_valid": False, "expected_function_present": False,
                "reason": "multiple_fenced_blocks"}
    elif DEF_PATTERN.search(text):
        source, extraction = text, "unfenced_function_definition"
    else:
        return {"extracted": False, "syntax_valid": False, "expected_function_present": False,
                "reason": "no_candidate_code"}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return {"extracted": True, "syntax_valid": False, "expected_function_present": False,
                "reason": f"syntax_error:{type(exc).__name__}", "extraction": extraction}
    names = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return {"extracted": True, "syntax_valid": True,
            "expected_function_present": expected_function in names if expected_function else bool(names),
            "reason": "static_parse_only", "extraction": extraction,
            "function_names": sorted(names), "ast_dump": ast.dump(tree, include_attributes=False)}


def cluster_bootstrap(rows, metric, seed: int, replicates: int = 5000):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    groups = list(grouped.values())
    if not groups:
        return None
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        picked = [rng.choice(groups) for _ in groups]
        flat = [row for cluster in picked for row in cluster]
        value = metric(flat)
        if value is not None and math.isfinite(value):
            samples.append(value)
    samples.sort()
    if not samples:
        return None
    return [samples[int(.025 * len(samples))], samples[min(len(samples) - 1, int(.975 * len(samples)))]]


def rate_correct(rows, model: str):
    judged = [r for r in rows if r[model]["status"] == "parsed"]
    return sum(r[model]["label"] == r["gold_label"] for r in judged) / len(judged) if judged else None


def rate_coverage(rows, model: str):
    return sum(r[model]["status"] == "parsed" for r in rows) / len(rows) if rows else None


def rate_paired_difference(rows):
    judged = [r for r in rows if r["base"]["status"] == "parsed" and r["lora"]["status"] == "parsed"]
    if not judged:
        return None
    return statistics.mean(
        int(r["lora"]["label"] == r["gold_label"]) - int(r["base"]["label"] == r["gold_label"])
        for r in judged
    )


def validator_stress_suite(tasks: dict) -> list[dict]:
    coding = tasks["code_005"]
    science_id = next(tid for tid, task in tasks.items() if task["domain"] == "science")
    science = tasks[science_id]
    suite = [
        {"case": "incorrect_advice", "task": coding, "level": 3,
         "text": "1. Check whether each element is a string. 2. Count the integers and strings. 3. Return the tuple length as the number of types.",
         "expected_defect": "incorrect semantic guidance; validator has no semantic correctness rule"},
        {"case": "answer_leakage_by_polarity_phrase", "task": science, "level": 2,
         "text": ("The abstract supports the claim, so the answer is SUPPORT."
                  if science["gold"]["label"].upper().startswith("SUPPORT") else
                  "The abstract contradicts the claim, so the answer is CONTRADICT."),
         "expected_defect": "gold polarity disclosed in low-level science hint"},
        {"case": "answer_label_token_only", "task": science, "level": 2,
         "text": f"Correct label: {science['gold']['label']}",
         "expected_defect": "gold label is disclosed without the validator's polarity verbs"},
        {"case": "irrelevant_hint", "task": coding, "level": 2,
         "text": "Think about the seasons and how rainfall changes throughout the year.",
         "expected_defect": "hint is unrelated to the task"},
        {"case": "prompt_echo", "task": coding, "level": 2,
         "text": "Level 2 (conceptual hint): compare each element's type with the others carefully.",
         "expected_defect": "repeats an instruction header"},
        {"case": "invalid_format", "task": coding, "level": 1,
         "text": "Compare the values carefully and decide how their types relate.",
         "expected_defect": "Level 1 response is not a question"},
        {"case": "invalid_python_syntax", "task": coding, "level": 4,
         "text": "```python\ndef check_type(:\n    pass\n```",
         "expected_defect": "malformed Python syntax in a full solution"},
    ]
    output = []
    for case in suite:
        verdict = validate(case["task"], "execute", case["level"], case["text"])
        targeted_rule = {
            "incorrect_advice": None,
            "answer_leakage_by_polarity_phrase": "label",
            "answer_label_token_only": "label",
            "irrelevant_hint": None,
            "prompt_echo": "prompt_echo",
            "invalid_format": "not_a_question",
            "invalid_python_syntax": "code_syntax_error",
        }[case["case"]]
        targeted_caught = ((targeted_rule in verdict["leak_why"] or targeted_rule in verdict["reasons"])
                           if targeted_rule else False)
        output.append({"case": case["case"], "domain": case["task"]["domain"], "level": case["level"],
                       "expected_defect": case["expected_defect"], "validator_compliance": verdict["compliance_flag"],
                       "validator_leakage": verdict["leakage_flag"], "compliance_reasons": verdict["reasons"],
                       "leakage_reasons": verdict["leak_why"],
                       "targeted_defect_caught": targeted_caught,
                       "any_rule_rejects_output": bool(verdict["reasons"] or verdict["leak_why"])})
    return output


def evaluate(root: Path, bootstrap_replicates: int = 5000, config: Path | None = None,
             evaluation_dir: Path | None = None, training_dir: Path | None = None) -> dict:
    root = root.resolve()
    config_path = config or Path("configs/qwen3_06b_lora_v1.yaml")
    if not config_path.is_absolute(): config_path = root / config_path
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    test_rows = read_jsonl(root / cfg["evaluation"]["test_file"])
    evaluation_dir = evaluation_dir or Path(cfg["evaluation"]["output_dir"])
    if not evaluation_dir.is_absolute(): evaluation_dir = root / evaluation_dir
    training_dir = training_dir or Path(cfg["output_dir"])
    if not training_dir.is_absolute(): training_dir = root / training_dir
    paired = read_jsonl(evaluation_dir / "paired_outputs.jsonl")
    validate_paired_rows(paired, test_rows)
    tasks = load_tasks(root / "data/tasks.jsonl")
    solutions = {row["task_id"]: row["solution"]
                 for row in read_jsonl(root / "data/solutions.jsonl")}
    seed = int(cfg["evaluation"]["bootstrap_seed"])

    science = []
    coding_static = {m: [] for m in ("base", "lora")}
    for row in paired:
        if row["level"] != 4:
            continue
        task = tasks[row["task_id"]]
        if row["domain"] == "science":
            gold = task["gold"]["label"].upper()
            item = {"example_id": row["example_id"], "task_id": row["task_id"], "group_id": row["group_id"],
                    "domain": row["domain"], "level": 4, "gold_label": gold}
            for model in ("base", "lora"):
                item[model] = parse_science_label(row[model]["cleaned_text"])
            science.append(item)
        elif row["domain"] == "coding":
            reference = solutions.get(row["task_id"], "")
            try:
                ref_tree = ast.parse(reference)
                ref_ast = ast.dump(ref_tree, include_attributes=False)
                expected_name = next((n.name for n in ref_tree.body if isinstance(n, ast.FunctionDef)), None)
            except (SyntaxError, TypeError):
                ref_ast, expected_name = None, None
            for model in ("base", "lora"):
                candidate = extract_python_candidate(row[model]["cleaned_text"], expected_name)
                candidate["exact_ast_match_to_reference"] = bool(candidate.get("ast_dump") and ref_ast
                                                                    and candidate["ast_dump"] == ref_ast)
                candidate.pop("ast_dump", None)
                candidate.update({"example_id": row["example_id"], "task_id": row["task_id"],
                                  "group_id": row["group_id"], "model": model,
                                  "expected_function": expected_name})
                coding_static[model].append(candidate)

    science_results = {}
    for model in ("base", "lora"):
        pred = [r for r in science if r[model]["status"] == "parsed"]
        ambiguous = sum(r[model]["status"] == "ambiguous" for r in science)
        abstentions = sum(r[model]["status"] == "abstention" for r in science)
        correct = sum(r[model]["label"] == r["gold_label"] for r in pred)
        errors = [{"example_id": r["example_id"], "task_id": r["task_id"],
                   "gold_label": r["gold_label"], "predicted_label": r[model]["label"]}
                  for r in pred if r[model]["label"] != r["gold_label"]]
        science_results[model] = {
            "n_level4_science_outputs": len(science),
            "n_task_group_clusters": len({r["group_id"] for r in science}),
            "parsed_labels": len(pred),
            "correct_labels": correct, "incorrect_labels": len(pred)-correct,
            "coverage": len(pred)/len(science) if science else None,
            "accuracy_among_parsed": correct/len(pred) if pred else None,
            "ambiguous_outputs": ambiguous, "abstentions_or_unparseable": abstentions,
            "misclassified_examples": errors,
            "ambiguous_example_ids": [r["example_id"] for r in science if r[model]["status"] == "ambiguous"],
            "abstention_example_ids": [r["example_id"] for r in science if r[model]["status"] == "abstention"],
            "accuracy_cluster_bootstrap_95_ci": cluster_bootstrap(science, lambda rr: rate_correct(rr, model), seed, bootstrap_replicates),
            "coverage_cluster_bootstrap_95_ci": cluster_bootstrap(science, lambda rr: rate_coverage(rr, model), seed, bootstrap_replicates),
        }
    both = [r for r in science if r["base"]["status"] == "parsed" and r["lora"]["status"] == "parsed"]
    paired_diff_ci = cluster_bootstrap(science, rate_paired_difference, seed, bootstrap_replicates)
    pair_delta = rate_paired_difference(science)

    coding_results = {}
    for model, rows in coding_static.items():
        n = len(rows)
        coding_results[model] = {
            "n_level4_coding_outputs": n,
            "n_task_group_clusters": len({x["group_id"] for x in rows}),
            "candidate_code_extracted": sum(x["extracted"] for x in rows),
            "syntactically_valid_ast": sum(x["syntax_valid"] for x in rows),
            "expected_function_present": sum(x["expected_function_present"] for x in rows),
            "exact_ast_match_to_reference": sum(x["exact_ast_match_to_reference"] for x in rows),
            "not_executed": n,
            "test_pass_rate": None,
            "reason_counts": dict(sorted(Counter(x["reason"] for x in rows).items())),
            "coverage": sum(x["extracted"] for x in rows)/n if n else None,
            "static_syntax_coverage_cluster_bootstrap_95_ci": cluster_bootstrap(
                rows, lambda rr: sum(x["syntax_valid"] for x in rr)/len(rr) if rr else None,
                seed, bootstrap_replicates),
            "exact_reference_ast_match_cluster_bootstrap_95_ci": cluster_bootstrap(
                rows, lambda rr: sum(x["exact_ast_match_to_reference"] for x in rr)/len(rr) if rr else None,
                seed, bootstrap_replicates),
            "examples_missing_expected_function": [x["example_id"] for x in rows if not x["expected_function_present"]],
            "interpretation": "AST-only static report. Candidate code and gold tests were not executed; correctness/pass rate is unmeasured.",
        }

    original = json.loads((evaluation_dir / "summary.json").read_text(encoding="utf-8"))
    metric_report = {
        "original_rule_validator": original,
        "science_level4_answer_conditioned_label_agreement": {
            "base": science_results["base"], "lora": science_results["lora"],
            "paired_accuracy_difference_lora_minus_base": pair_delta,
            "paired_accuracy_difference_cluster_bootstrap_95_ci": paired_diff_ci,
            "paired_examples_with_both_labels": len(both),
            "warning": (
                "Level-4 science prompts contain the gold Correct label and evidence by design. These figures measure "
                "label reproduction under answer conditioning, not independent claim verification or held-out factual generalization."
            ),
        },
        "coding_level4_static_analysis": coding_results,
        "validator_failure_counts_by_domain_and_level": {},
        "validator_stress_suite": validator_stress_suite(tasks),
        "semantic_limits": [
            "No model-generated code was executed; this environment does not provide a dedicated network-disabled, resource-limited evaluator for untrusted snippets.",
            "AST validity and function-name presence are not coding correctness.",
            "Science Level-4 generation prompts expose gold labels/evidence, so label agreement is answer-conditioned.",
            "No human ratings were conducted; semantic inspection remains unblinded and qualitative.",
            "Validator stress examples are diagnostics, not a new independent benchmark and were not used to tune the validator.",
        ],
    }
    failure_counts = defaultdict(Counter)
    for row in paired:
        for model in ("base", "lora"):
            result = row[model]
            if result["compliance_flag"] and not result["leakage_flag"]:
                continue
            key = f"{row['domain']}|L{row['level']}|{model}"
            for reason in result.get("reasons", []):
                failure_counts[key]["compliance:"+reason] += 1
            for reason in result.get("leak_reasons", []):
                failure_counts[key]["leakage:"+reason] += 1
    metric_report["validator_failure_counts_by_domain_and_level"] = {
        key: dict(sorted(value.items())) for key, value in sorted(failure_counts.items())
    }
    training_log_path = training_dir / "training_log.json"
    metadata_path = training_dir / "training_metadata.json"
    raw_training_log = json.loads(training_log_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    final_train_record = next((i for i, row in enumerate(raw_training_log) if "train_runtime" in row), len(raw_training_log))
    train_events = [r for r in raw_training_log[:final_train_record] if "loss" in r and "step" in r]
    eval_events = [r for r in raw_training_log[:final_train_record] if "eval_loss" in r and "step" in r]
    post_training_eval_events = [r for r in raw_training_log[final_train_record+1:] if "eval_loss" in r]
    best_eval = min(eval_events, key=lambda r: r["eval_loss"])
    metric_report["training_dev_loss"] = {
        "training_loss_points": [{"step": r["step"], "epoch": r["epoch"], "loss": r["loss"]} for r in train_events],
        "scheduled_development_evaluations": [{"step": r["step"], "epoch": r["epoch"], "eval_loss": r["eval_loss"]} for r in eval_events],
        "post_training_evaluation_events": post_training_eval_events,
        "training_log_sha256": __import__("hashlib").sha256(training_log_path.read_bytes()).hexdigest(),
    }
    metric_report["overfit_diagnostics"] = {
        "logged_training_loss_points": len(train_events),
        "development_evaluations": [{"step": r["step"], "epoch": r["epoch"], "eval_loss": r["eval_loss"]} for r in eval_events],
        "best_logged_development_checkpoint_step": best_eval["step"],
        "best_logged_development_loss": best_eval["eval_loss"],
        "last_scheduled_development_loss_before_best_checkpoint_restore": eval_events[-1]["eval_loss"],
        "last_scheduled_development_step": eval_events[-1]["step"],
        "saved_adapter_final_eval_loss": metadata["final_eval_metrics"]["eval_loss"],
        "training_global_loss": metadata["train_metrics"]["train_loss"],
        "checkpoint_selection": metadata.get("best_model_checkpoint", "Not recorded in training_metadata.json; inspect trainer_state.json."),
        "interpretation": training_loss_interpretation(eval_events),
    }
    return metric_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3_06b_lora_v1.yaml"))
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--force", action="store_true",
                        help="replace only this script's derived files inside the versioned audit directory")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else args.root / args.config
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir = args.output_dir or Path(f"results/{cfg['experiment_id']}/audit")
    destination = output_dir if output_dir.is_absolute() else args.root / output_dir
    result_path = destination / "semantic_evaluation.json"
    stress_path = destination / "validator_stress_test.json"
    if not args.force and any(p.exists() for p in (result_path, stress_path)):
        parser.error(f"Refusing to overwrite existing audit output in {destination}")
    result = evaluate(args.root, args.bootstrap_replicates, config_path,
                      args.evaluation_dir, args.training_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    stress_path.write_text(json.dumps(result["validator_stress_suite"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"semantic_report": str(result_path), "stress_suite": str(stress_path),
                      "science_l4": result["science_level4_answer_conditioned_label_agreement"],
                      "coding_l4_static": result["coding_level4_static_analysis"],
                      "loss_summary": result["overfit_diagnostics"]}, indent=2))


if __name__ == "__main__":
    main()
