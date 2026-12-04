#!/usr/bin/env python3
"""Read-only leakage, target-selection and pinned-revision audit for the P4 LoRA run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assist.ft.evaluate_lora import read_jsonl, digest
from assist.ft.prepare_dataset import abstract_text, abstract_text_strict, make_splits, norm_text, shingles
from assist.prompts import build_user_prompt
from assist.validator import load_solutions, load_tasks, validate
from assist.ft.recompute_lora_summary import validate_paired_rows
from data.scripts.freeze_manifest import snapshot as p3_freeze_snapshot


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_near_duplicates(records, threshold):
    """Return all cross-split pairs above the Jaccard threshold."""
    found = []
    prepared = [(ident, split, value, shingles(value)) for ident, split, value in records]
    for (id_a, split_a, text_a, sh_a), (id_b, split_b, text_b, sh_b) in combinations(prepared, 2):
        if split_a == split_b or not sh_a or not sh_b:
            continue
        jaccard = len(sh_a & sh_b) / len(sh_a | sh_b)
        if jaccard >= threshold:
            found.append({"first": id_a, "second": id_b, "first_split": split_a,
                          "second_split": split_b, "jaccard": round(jaccard, 6)})
    return found


def audit(root: Path, config: Path | None = None, evaluation_dir: Path | None = None,
          training_dir: Path | None = None, hints_path: Path | None = None,
          prepared_dir: Path | None = None) -> dict:
    root = root.resolve()
    cfg_path = config or Path("configs/qwen3_06b_lora_v1.yaml")
    if not cfg_path.is_absolute(): cfg_path = root / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    prepared_dir = prepared_dir or Path(cfg["prepared_dir"])
    if not prepared_dir.is_absolute(): prepared_dir = root / prepared_dir
    summary_path = prepared_dir / "summary.json"
    prep_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tasks = load_tasks(root / "data/tasks.jsonl")
    solutions = load_solutions(root / "data/solutions.jsonl")
    get_abstract = abstract_text_strict if prep_summary.get("coding_similarity_clustering") else abstract_text
    manifest_path = root / cfg.get("split_manifest", "assist/ft/manifests/qwen3_06b_lora_v1_split.csv")
    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    manifest = {r["base_task_id"]: r for r in manifest_rows}
    base = {tid: t for tid, t in tasks.items() if not tid.endswith("_T")}
    split = {tid: row["split"] for tid, row in manifest.items()}
    group = {tid: row["group_id"] for tid, row in manifest.items()}

    # Recreate assignments from the current frozen task file and config, including
    # transfer IDs that are represented by the base-task row in the saved manifest.
    split_ratios = {k: float(v) for k, v in prep_summary["split_ratios_requested"].items()}
    _, regenerated_task_split, regenerated_task_group, _, _ = make_splits(
        tasks, int(prep_summary["seed"]), split_ratios,
        cluster_coding=bool(prep_summary.get("coding_similarity_clustering", False)))
    split_manifest_mismatches = []
    for tid, task in base.items():
        transfer = task.get("transfer_task_id")
        saved = manifest.get(tid)
        if (not saved or saved.get("split") != regenerated_task_split.get(tid)
                or saved.get("group_id") != regenerated_task_group.get(tid)
                or saved.get("transfer_task_id") != transfer):
            split_manifest_mismatches.append(tid)

    errors, warnings = [], []
    pairs_missing = []
    pair_split_mismatch = []
    pair_group_mismatch = []
    for tid, task in base.items():
        transfer = task.get("transfer_task_id")
        if transfer not in tasks or tid not in split:
            pairs_missing.append(tid)
            continue
        if regenerated_task_split.get(tid) != regenerated_task_split.get(transfer):
            pair_split_mismatch.append({"base": tid, "transfer": transfer})
        if regenerated_task_group.get(tid) != regenerated_task_group.get(transfer):
            pair_group_mismatch.append({"base": tid, "transfer": transfer})

    prepared_by_split = {
        s: read_jsonl(prepared_dir / f"{s}.jsonl")
        for s in ("train", "dev", "test")
    }
    split_counts, split_examples = {}, {}
    example_ids, prompt_hashes, full_hashes = defaultdict(list), defaultdict(list), defaultdict(list)
    for s, rows in prepared_by_split.items():
        ids = [r["example_id"] for r in rows]
        task_ids = {r["task_id"] for r in rows}
        split_examples[s] = {
            "examples": len(rows), "distinct_task_ids": len(task_ids),
            "distinct_group_ids": len({r["group_id"] for r in rows}),
            "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
            "operations": dict(sorted(Counter(r["op"] for r in rows).items())),
            "levels": {str(k): v for k, v in sorted(Counter(r["level"] for r in rows).items())},
            "target_sources": dict(sorted(Counter(r["source"] for r in rows).items())),
            "duplicate_example_ids": len(ids) - len(set(ids)),
        }
        split_counts[s] = {"base_tasks": sum(1 for tid, sp in split.items() if sp == s),
                           "task_groups": len({group[tid] for tid, sp in split.items() if sp == s}),
                           "base_and_transfer_task_ids": sum(1 for tid, t in base.items()
                                                              if split.get(tid) == s) * 2}
        for r in rows:
            example_ids[r["example_id"]].append(s)
            full_prompt_hash = hashlib.sha256((r["system"] + r["user"]).encode()).hexdigest()
            full_hashes[full_prompt_hash].append({"split": s, "example_id": r["example_id"]})
            prompt_hashes[digest(r["system"] + r["user"])].append({"split": s, "example_id": r["example_id"]})

    split_task_sets = {s: {r["task_id"] for r in rows} for s, rows in prepared_by_split.items()}
    split_group_sets = {s: {r["group_id"] for r in rows} for s, rows in prepared_by_split.items()}
    task_cross = {}
    group_cross = {}
    for a, b in combinations(("train", "dev", "test"), 2):
        task_cross[f"{a}:{b}"] = sorted(split_task_sets[a] & split_task_sets[b])
        group_cross[f"{a}:{b}"] = sorted(split_group_sets[a] & split_group_sets[b])

    abstract_records, prompt_records = [], []
    exact_prompt_groups = defaultdict(list)
    exact_abstract_groups = defaultdict(list)
    # Check both base and transfer task prompts. SFT currently contains base rows
    # only, but the grouping claim applies to every task record.
    for tid, task in tasks.items():
        sp = regenerated_task_split.get(tid)
        if sp not in ("train", "dev", "test"):
            continue
        normalized_prompt = norm_text(task["prompt"])
        exact_prompt_groups[normalized_prompt].append({"task_id": tid, "split": sp})
        prompt_records.append((tid, sp, normalized_prompt))
        if task["domain"] == "science":
            abstract = get_abstract(task)
            if abstract:
                exact_abstract_groups[abstract].append({"task_id": tid, "split": sp})
                abstract_records.append((tid, sp, abstract))

    cross_exact_prompts = [v for v in exact_prompt_groups.values()
                           if len({x["split"] for x in v}) > 1]
    cross_exact_abstracts = [v for v in exact_abstract_groups.values()
                             if len({x["split"] for x in v}) > 1]
    science_near_95 = pair_near_duplicates(abstract_records, .95)
    science_review_85 = pair_near_duplicates(abstract_records, .85)
    coding_prompts = [(tid, sp, text) for tid, sp, text in prompt_records if tasks[tid]["domain"] == "coding"]
    coding_review_90 = pair_near_duplicates(coding_prompts, .90)

    # Recount selection and rejection from the untouched source hint bank.
    raw_hint_path = hints_path or Path("data/hints.jsonl")
    if not raw_hint_path.is_absolute():
        raw_hint_path = root / raw_hint_path
    raw_hints = read_jsonl(raw_hint_path)
    source_counts = Counter()
    included = Counter()
    rejected_source = Counter()
    rejected_validator = Counter()
    included_by_domain_op_level_source = Counter()
    invalid_examples = []
    for hint in raw_hints:
        source = hint.get("source", "missing")
        source_counts[source] += 1
        tid = hint.get("task_id")
        if tid not in base:
            rejected_source[f"unknown_or_transfer:{source}"] += 1
            continue
        if source not in {"qwen", "handwritten"}:
            rejected_source[f"source_filter:{source}"] += 1
            continue
        verdict = validate(base[tid], hint["op"], int(hint["level"]), hint["text"], solutions.get(tid))
        if verdict["leakage_flag"] or not verdict["compliance_flag"]:
            causes = [*("compliance:" + x for x in verdict["reasons"]),
                      *("leakage:" + x for x in verdict["leak_why"])]
            for cause in causes:
                rejected_validator[f"{source}:{cause}"] += 1
            invalid_examples.append({"task_id": tid, "op": hint["op"], "level": hint["level"],
                                     "source": source, "causes": causes})
            continue
        sp = split.get(tid, "unassigned")
        included[source] += 1
        included_by_domain_op_level_source[(sp, base[tid]["domain"], hint["op"],
                                            int(hint["level"]), source)] += 1

    # Validate no gold reference is injected into lower-level prompts; L4 explicitly conditions on it.
    low_level_reference_exposure = []
    intended_l4_conditioning = Counter()
    for split_name, rows in prepared_by_split.items():
        for row in rows:
            task = base[row["task_id"]]
            solution = solutions.get(row["task_id"], "")
            user = row["user"]
            if row["level"] < 4:
                exposed = []
                if "Reference solution:" in user or (solution and solution.strip() in user):
                    exposed.append("reference_solution")
                if task["domain"] == "science" and re_search_gold_label(user, task["gold"]["label"]):
                    exposed.append("gold_label")
                if exposed:
                    low_level_reference_exposure.append({"example_id": row["example_id"], "fields": exposed})
            elif task["domain"] == "coding" and "Reference solution:" in user:
                intended_l4_conditioning["coding_reference_solution"] += 1
            elif task["domain"] == "science" and "Correct label:" in user:
                intended_l4_conditioning["science_gold_label_and_evidence"] += 1

    # Verify raw evaluation rows against test prompts, metadata and task identities.
    test_rows = prepared_by_split["test"]
    evaluation_dir = evaluation_dir or Path(cfg["evaluation"]["output_dir"])
    if not evaluation_dir.is_absolute(): evaluation_dir = root / evaluation_dir
    paired = read_jsonl(evaluation_dir / "paired_outputs.jsonl")
    validate_paired_rows(paired, test_rows)
    run_manifest = json.loads((evaluation_dir / "run_manifest.json").read_text(encoding="utf-8"))
    ids_hash = hashlib.sha256("\n".join(r["example_id"] for r in test_rows).encode()).hexdigest()
    prompts_hash = hashlib.sha256("\n".join(r["example_id"] + r["system"] + r["user"]
                                               for r in test_rows).encode()).hexdigest()
    run_test_hashes_match = (run_manifest.get("test_ids_sha256") == ids_hash
                             and run_manifest.get("test_prompts_sha256") == prompts_hash)
    generation_settings_match = run_manifest.get("generation") == cfg["evaluation"]["generation"]
    complete_model_fields = {"model", "raw_text", "cleaned_text", "latency_seconds", "leakage_flag",
                             "compliance_flag", "reasons", "leak_reasons"}
    raw_exposure = {
        "paired_count": len(paired), "test_count": len(test_rows),
        "exact_test_order_and_prompt_match": True,
        "rows_have_complete_model_result_fields": all(
            complete_model_fields.issubset(r.get(m, {})) and r[m].get("model") == m
            for r in paired for m in ("base", "lora")),
        "run_manifest_test_id_and_prompt_hashes_match": run_test_hashes_match,
        "run_manifest_generation_settings_match_config": generation_settings_match,
    }

    # Test task IDs/groups cannot overlap training or development data.
    train_test_task_overlap = sorted(split_task_sets["train"] & split_task_sets["test"])
    dev_test_task_overlap = sorted(split_task_sets["dev"] & split_task_sets["test"])
    train_test_group_overlap = sorted(split_group_sets["train"] & split_group_sets["test"])
    dev_test_group_overlap = sorted(split_group_sets["dev"] & split_group_sets["test"])

    training_dir = training_dir or Path(cfg["output_dir"])
    if not training_dir.is_absolute(): training_dir = root / training_dir
    metadata = json.loads((training_dir / "training_metadata.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((evaluation_dir / "run_manifest.json").read_text(encoding="utf-8"))
    revision_matches = {
        "prepared_summary_vs_config": prep_summary.get("base_model_revision") == cfg["base_model_revision"],
        "training_metadata_vs_config": metadata.get("base_model_revision") == cfg["base_model_revision"],
        "run_manifest_vs_config": run_manifest.get("base_model_revision") == cfg["base_model_revision"],
    }
    config_matches_run = run_manifest.get("config_sha256") == sha256_file(cfg_path)

    # Report, but do not rewrite, the independent P3 frozen-artifact manifest.
    freeze_manifest_path = root / "data/stats/p3_freeze_manifest.json"
    freeze_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    freeze_checks = {}
    normalized_freeze_files = p3_freeze_snapshot(root / "data")["files"]
    for rel, recorded in freeze_manifest.get("files", {}).items():
        actual = normalized_freeze_files.get(rel, {})
        freeze_checks[rel] = {"expected": recorded, "actual": actual,
                              "matches": recorded == actual}
    freeze_mismatches = [name for name, item in freeze_checks.items() if not item["matches"]]

    errors = []
    if pairs_missing: errors.append("base/transfer task pairs missing")
    if pair_split_mismatch: errors.append("base/transfer pairs cross splits")
    if pair_group_mismatch: errors.append("base/transfer pairs split into distinct groups")
    if split_manifest_mismatches: errors.append("saved split manifest differs from regenerated task assignments")
    if cross_exact_prompts: errors.append("exact task prompts cross splits")
    if cross_exact_abstracts: errors.append("exact science abstracts cross splits")
    if science_near_95: errors.append("science abstracts at or above split threshold cross splits")
    if any(v["duplicate_example_ids"] for v in split_examples.values()): errors.append("duplicate prepared example IDs")
    if any(len(v) > 1 for v in full_hashes.values()): errors.append("duplicate full prompt hashes")
    if any(len(v) > 1 for v in prompt_hashes.values()): errors.append("duplicate stored prompt hashes")
    if train_test_group_overlap or dev_test_group_overlap: errors.append("test task groups overlap train/dev")
    if low_level_reference_exposure: errors.append("gold references occur in lower-level prepared prompts")
    if not all(revision_matches.values()) or not config_matches_run: errors.append("model/config provenance mismatch")
    if not run_test_hashes_match: errors.append("run manifest test ID/prompt hashes mismatch")
    if not generation_settings_match: errors.append("run manifest generation settings mismatch")

    return {
        "audit_version": "p4_leakage_audit_v2" if cfg.get("experiment_id", "").endswith("_v2") else "p4_leakage_audit_v1",
        "source_files": {
            "tasks_sha256": sha256_file(root / "data/tasks.jsonl"),
            "solutions_sha256": sha256_file(root / "data/solutions.jsonl"),
            "hints_path": str(raw_hint_path),
            "hints_sha256": sha256_file(raw_hint_path),
            "config_sha256": sha256_file(cfg_path),
            "prepared_summary_sha256": sha256_file(summary_path),
            "p3_freeze_manifest_sha256": sha256_file(freeze_manifest_path),
            "split_code_sha256": sha256_file(root / "assist/ft/prepare_dataset.py"),
            "validator_code_sha256": sha256_file(root / "assist/validator.py"),
            "prompt_code_sha256": sha256_file(root / "assist/prompts.py"),
        },
        "split_counts": split_counts,
        "prepared_examples": split_examples,
        "overlap": {
            "base_transfer_pairs_total": len(base),
            "missing_pair_count": len(pairs_missing), "missing_pair_ids": pairs_missing,
            "base_transfer_split_mismatch_count": len(pair_split_mismatch),
            "base_transfer_group_mismatch_count": len(pair_group_mismatch),
            "manifest_vs_regenerated_assignment_mismatch_count": len(split_manifest_mismatches),
            "manifest_vs_regenerated_mismatch_task_ids": split_manifest_mismatches,
            "cross_split_task_id_counts": {k: len(v) for k, v in task_cross.items()},
            "cross_split_task_group_counts": {k: len(v) for k, v in group_cross.items()},
            "cross_split_exact_prompt_group_count": len(cross_exact_prompts),
            "cross_split_exact_science_abstract_group_count": len(cross_exact_abstracts),
            "cross_split_science_near_duplicate_pairs_jaccard_ge_0_95": science_near_95,
            "cross_split_science_review_pairs_jaccard_ge_0_85": science_review_85,
            "cross_split_coding_prompt_review_pairs_jaccard_ge_0_90": coding_review_90,
            "duplicate_example_ids_across_prepared_splits": sum(max(0, len(v) - 1) for v in example_ids.values()),
            "duplicate_full_prompt_hashes_across_examples": sum(max(0, len(v) - 1) for v in full_hashes.values()),
            "duplicate_16char_prompt_hashes_across_examples": sum(max(0, len(v) - 1) for v in prompt_hashes.values()),
            "train_test_task_overlap_count": len(train_test_task_overlap),
            "dev_test_task_overlap_count": len(dev_test_task_overlap),
            "train_test_group_overlap_count": len(train_test_group_overlap),
            "dev_test_group_overlap_count": len(dev_test_group_overlap),
        },
        "hint_target_filtering": {
            "raw_hint_count": len(raw_hints),
            "raw_source_counts": dict(sorted(source_counts.items())),
            "passed_current_validator_before_duplicate_filters": {
                "qwen": included["qwen"], "handwritten": included["handwritten"],
                "total": included["qwen"] + included["handwritten"],
            },
            "prepared_source_filter_counts": prep_summary.get("source_filter_counts", {}),
            "prepared_target_diversity": prep_summary.get("target_diversity", {}),
            "training_split_target_sources": split_examples["train"]["target_sources"],
            "development_split_target_sources": split_examples["dev"]["target_sources"],
            "test_split_target_sources_unused_in_sft": split_examples["test"]["target_sources"],
            "excluded_by_source": dict(sorted(rejected_source.items())),
            "excluded_by_validator_reason": dict(sorted(rejected_validator.items())),
            "invalid_examples": invalid_examples,
            "included_by_split_domain_operation_level_source": {
                "|".join(map(str, key)): count
                for key, count in sorted(included_by_domain_op_level_source.items())
            },
            "validator_selection_bias": (
                "SFT examples are filtered using the same rule validator later used for acceptance. "
                "This enriches training for the validator's own observable patterns and can raise validator acceptance "
                "without improving semantic correctness. The filtering metric is not an independent gold standard."
            ),
            "historical_code_provenance_limitation": (
                "The prepared summary hashes data inputs but does not record the prepare_dataset/validator source hashes "
                "from the original run. This audit reruns the current checked-in filtering code and reproduces the source counts; "
                "it cannot prove the historical validator implementation was byte-identical."
            ),
        },
        "prompt_answer_conditioning": {
            "lower_level_reference_exposures": low_level_reference_exposure,
            "intentional_level4_gold_conditioning_counts": dict(sorted(intended_l4_conditioning.items())),
            "interpretation": (
                "Level 4 prompts intentionally contain the coding reference solution or science gold label/evidence. "
                "Level 1-3 prompts are checked for the explicit reference-solution/gold-label markers. Science evidence "
                "sentences in the abstract are visible task context, not hidden labels."
            ),
        },
        "evaluation_holdout": {
            **raw_exposure,
            "test_groups_disjoint_from_train_and_dev": not train_test_group_overlap and not dev_test_group_overlap,
            "model_revision_matches": revision_matches,
            "evaluation_config_hash_matches_manifest": config_matches_run,
            "generation_settings_match_config": generation_settings_match,
            "training_code_selection": (
                "Trainer selects the best checkpoint by development eval_loss (load_best_model_at_end); "
                "training script reads train/dev only and paired evaluator reads test prompts. This establishes "
                "pipeline separation, but cannot establish whether people inspected the test set informally before this audit."
            ),
            "test_raw_output_integrity_checked": True,
        },
        "p3_frozen_artifact_manifest": {
            "status": "VERIFIED" if not freeze_mismatches else "MISMATCH",
            "checks": freeze_checks,
            "mismatched_files": freeze_mismatches,
            "note": "This audit reports the committed P3 manifest without rewriting frozen artifacts; text-file hashes and byte counts normalize CRLF to LF.",
        },
        "suspicious_examples": {
            "cross_split_science_near_duplicate_pairs_at_0_85": science_review_85,
            "cross_split_coding_prompt_review_pairs_at_0_90": coding_review_90,
        },
        "errors": errors,
        "limitations": [
            "Exact prompt/task checks do not detect all paraphrase or conceptual overlap.",
            "Five-token shingle Jaccard is a lexical heuristic, not a semantic duplicate detector.",
            "The pinned model revision does not reveal its pretraining exposure to public source tasks.",
            "Code cannot prove that test examples were never informally inspected during prior development.",
            "Validator-filtered pseudo-label targets are not independently verified gold labels.",
        ],
        "verdict": ("FAIL" if errors else
                    "PASS_WITH_P3_FREEZE_MANIFEST_MISMATCH" if freeze_mismatches else
                    "PASS_WITH_LIMITATIONS"),
    }


def re_search_gold_label(text: str, label: str) -> bool:
    import re
    return bool(re.search(r"(?im)^\s*correct\s+label\s*:\s*" + re.escape(label) + r"\b", text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3_06b_lora_v1.yaml"))
    parser.add_argument("--evaluation-dir", type=Path, help="override evaluation artifacts directory")
    parser.add_argument("--training-dir", type=Path, help="override training artifacts directory, e.g. Drive")
    parser.add_argument("--hints", type=Path, default=None,
                        help="hint bank to audit; pass the versioned generated bank for v2")
    parser.add_argument("--prepared-dir", type=Path, default=None,
                        help="override prepared split artifacts directory")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="replace only this derived audit JSON")
    args = parser.parse_args()
    cfg_path = args.config if args.config.is_absolute() else args.root / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    report = args.report or Path(f"results/{cfg['experiment_id']}/audit/leakage_audit.json")
    destination = report if report.is_absolute() else args.root / report
    if destination.exists() and not args.force:
        parser.error(f"Refusing to overwrite existing audit: {destination}")
    result = audit(args.root, cfg_path, args.evaluation_dir, args.training_dir, args.hints,
                   args.prepared_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(destination), "verdict": result["verdict"],
                      "errors": len(result["errors"]), "split_counts": result["split_counts"],
                      "p3_frozen_artifact_manifest": result["p3_frozen_artifact_manifest"]["status"],
                      "p3_manifest_mismatches": result["p3_frozen_artifact_manifest"]["mismatched_files"],
                      "overlap": result["overlap"], "hint_target_filtering": {
                          k: result["hint_target_filtering"][k] for k in
                          ("raw_hint_count", "raw_source_counts", "passed_current_validator_before_duplicate_filters",
                           "excluded_by_source", "excluded_by_validator_reason")}}, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
