#!/usr/bin/env python3
"""Read-only P3/P4 dataset split and answer-conditioning audit."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assist.ft.prepare_dataset import (
    abstract_text,
    abstract_text_strict,
    coding_function_name,
    norm_text,
    shingles,
)
from assist.prompts import build_user_prompt

SPLITS = ("train", "dev", "test")
MANIFEST = "assist/ft/manifests/qwen3_06b_lora_v1_split.csv"
SUMMARY = "assist/ft/manifests/qwen3_06b_lora_v1_split_summary.json"


def read_tasks(path):
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            key = item["task_id"]
            if key in records:
                raise ValueError(f"duplicate task ID {key} on line {n}")
            records[key] = item
    return records


def audit(tasks, manifest_rows, hints=None, summary=None, strict_abstracts=False):
    """No changes to frozen files. Return a deterministic structured report."""
    errors, warnings = [], []
    base = {k: t for k, t in tasks.items() if not k.endswith("_T")}
    manifest = {}
    groups = defaultdict(set)
    abs_fn = abstract_text_strict if strict_abstracts else abstract_text

    def issue(collection, code, **details):
        collection.append({"check": code, **details})

    for row in manifest_rows:
        tid = row["base_task_id"]
        if tid in manifest:
            issue(errors, "duplicate_manifest_task", task_id=tid)
            continue
        manifest[tid] = row
        split = row["split"]
        if split not in SPLITS:
            issue(errors, "invalid_split", task_id=tid, split=split)
        groups[row["group_id"]].add(split)
        if tid not in base:
            issue(errors, "manifest_unknown_base", task_id=tid)
            continue
        task = base[tid]
        transfer = task.get("transfer_task_id")
        if transfer not in tasks or row["transfer_task_id"] != transfer:
            issue(errors, "pair_missing_or_mismatched", task_id=tid)
        if row["domain"] != task["domain"]:
            issue(errors, "domain_mismatch", task_id=tid)
        if task["domain"] == "science":
            abstract = abs_fn(task)
            if not abstract:
                issue(warnings, "empty_science_abstract_parse", task_id=tid)
            digest = hashlib.sha256(abstract.encode()).hexdigest() if abstract else ""
            if row["science_abstract_sha256"] != digest:
                issue(errors, "science_abstract_fingerprint_mismatch", task_id=tid)

    for tid in sorted(set(base) - set(manifest)):
        issue(errors, "missing_manifest_base", task_id=tid)
    for group, splits in sorted(groups.items()):
        if len(splits) > 1:
            issue(errors, "cross_split_group", group_id=group, splits=sorted(splits))

    prompts, abstracts = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    sci, coding = [], []
    for tid, row in sorted(manifest.items()):
        if tid not in base or row["split"] not in SPLITS:
            continue
        task, split = base[tid], row["split"]
        for ident in (tid, task.get("transfer_task_id")):
            if ident in tasks:
                norm = norm_text(tasks[ident]["prompt"])
                if norm:
                    prompts[norm][split].add(ident)
        if task["domain"] == "science":
            norm = abs_fn(task)
            if norm:
                abstracts[norm][split].add(tid)
                sci.append((tid, split, norm))
        elif task["domain"] == "coding":
            coding.append((tid, split, norm_text(task["prompt"])))

    for mapping, label in ((prompts, "cross_split_exact_prompt"),
                           (abstracts, "cross_split_exact_science_abstract")):
        for text, bysplit in mapping.items():
            if len(bysplit) > 1:
                issue(errors, label, splits=sorted(bysplit),
                      ids=sorted(i for ids in bysplit.values() for i in ids),
                      fingerprint=hashlib.sha256(text.encode()).hexdigest()[:12])

    def similar(items, threshold, label, destination):
        data = [(ident, split, shingles(value)) for ident, split, value in items]
        for (a, sa, x), (b, sb, y) in combinations(data, 2):
            if sa == sb or not x or not y:
                continue
            jaccard = len(x & y) / len(x | y)
            if jaccard >= threshold:
                issue(destination, label, first=a, second=b,
                      splits=[sa, sb], jaccard=round(jaccard, 4))

    similar(sci, 0.95, "cross_split_science_near_identical", errors)
    similar(sci, 0.85, "science_similarity_review", warnings)
    similar(coding, 0.90, "coding_similarity_review", warnings)
    similar(coding, 0.50, "coding_moderate_similarity_review", warnings)

    fn_splits = defaultdict(lambda: defaultdict(list))
    for tid, row in sorted(manifest.items()):
        if tid in base and base[tid]["domain"] == "coding" and row["split"] in SPLITS:
            fn = coding_function_name(base[tid])
            if fn:
                fn_splits[fn][row["split"]].append(tid)
    for fn, bysplit in sorted(fn_splits.items()):
        if len(bysplit) > 1:
            issue(warnings, "cross_split_coding_function_name", function_name=fn,
                  splits=sorted(bysplit), ids=sorted(i for ids in bysplit.values() for i in ids))

    source_counts = Counter()
    per_split = Counter()
    if hints is not None:
        keys = set()
        for hint in hints:
            tid = hint["task_id"]
            key = (tid, hint["op"], hint["level"])
            if key in keys:
                issue(errors, "duplicate_hint_key", task_id=tid)
            keys.add(key)
            source = hint.get("source", "missing")
            source_counts[source] += 1
            if tid in manifest:
                per_split[(manifest[tid]["split"], source)] += 1
            if tid.endswith("_T"):
                issue(errors, "hint_on_transfer_variant", task_id=tid)
        if summary and "source_filter_counts" in summary and not summary.get("source_file_sha256"):
            for source, field in (("qwen", "included_qwen"),
                                  ("handwritten", "included_handwritten"),
                                  ("fallback", "excluded_source_fallback")):
                recorded = summary.get("source_filter_counts", {}).get(field)
                if recorded != source_counts[source]:
                    issue(warnings, "source_count_mismatch",
                          source=source, raw=source_counts[source], recorded=recorded)

    answer_conditioning = {"coding_level4": 0, "science_level4": 0}
    for tid, task in sorted(base.items()):
        if tid not in manifest:
            continue
        op = task["operations"][0]["op"]
        for level in (1, 2, 3, 4):
            prompt = build_user_prompt(task, op, level,
                                       solution="AUDIT_SOLUTION_SENTINEL")
            if level == 4:
                if task["domain"] == "coding" and "Reference solution:" in prompt:
                    answer_conditioning["coding_level4"] += 1
                if task["domain"] == "science" and "Correct label:" in prompt:
                    answer_conditioning["science_level4"] += 1
            elif ("Reference solution:" in prompt or
                  "AUDIT_SOLUTION_SENTINEL" in prompt or
                  "Correct label:" in prompt):
                issue(errors, "unexpected_gold_in_low_level_prompt",
                      task_id=tid, level=level)

    return {
        "schema_version": 1,
        "scope": "P3 frozen data and P4 committed task-group split; structural checks only",
        "counts": {
            "base_tasks": len(base), "total_tasks": len(tasks),
            "manifest_rows": len(manifest_rows),
            "base_by_split": dict(Counter(r["split"] for r in manifest.values())),
            "groups_by_split": {
                s: len({r["group_id"] for r in manifest.values() if r["split"] == s})
                for s in SPLITS},
            "hint_sources": dict(sorted(source_counts.items())),
            "hint_sources_by_split": {
                f"{s}:{source}": n
                for (s, source), n in sorted(per_split.items())},
        },
        "answer_conditioning": answer_conditioning,
        "errors": errors,
        "warnings": warnings,
        "limitations": [
            "Exact checks cannot identify all paraphrased or semantic duplicates.",
            "Near-duplicate shingle overlap is only a review heuristic.",
            "Model pretraining exposure and human-label correctness cannot be audited here.",
            "Level 4 prompts intentionally reveal reference solutions or gold science labels.",
            "Most training hints are validator-filtered base-model pseudo-labels.",
            "This audit does not measure model overfitting, semantic hint correctness or real learning.",
        ],
        "verdict": "FAIL" if errors else "PASS_WITH_WARNINGS" if warnings else "PASS",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--hints", default="data/hints.jsonl",
                    help="hint bank to audit; defaults to frozen P3 bank")
    ap.add_argument("--prepared-dir", default=None,
                    help="optional prepared v2 directory to cross-check against the split manifest")
    ap.add_argument("--strict-abstracts", action="store_true")
    ap.add_argument("--report", type=Path, help="New JSON output path, never overwritten")
    args = ap.parse_args()
    root = args.root.resolve()
    tasks = read_tasks(root / "data/tasks.jsonl")
    with (root / args.manifest).open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    with (root / args.hints).open(encoding="utf-8") as f:
        hints = [json.loads(line) for line in f if line.strip()]
    summary_path = root / args.summary
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    result = audit(tasks, manifest, hints, summary, strict_abstracts=args.strict_abstracts)
    if summary and summary.get("source_file_sha256"):
        hash_checks = {
            "tasks": root / "data/tasks.jsonl",
            "solutions": root / "data/solutions.jsonl",
            "hints": root / args.hints,
        }
        mismatches = []
        for name, path in hash_checks.items():
            raw = path.read_bytes()
            expected_sha = summary["source_file_sha256"].get(name)
            raw_sha = hashlib.sha256(raw).hexdigest()
            lf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
            if expected_sha not in {raw_sha, lf_sha}:
                mismatches.append(name)
        if mismatches:
            result["errors"].append({"check": "prepared_source_hash_mismatch", "files": mismatches})
    if args.prepared_dir:
        prepared = root / args.prepared_dir
        expected = {r["base_task_id"]: r for r in manifest}
        local_errors = []
        split_path = prepared / "split_manifest.csv"
        if not split_path.is_file():
            local_errors.append({"check": "prepared_split_manifest_missing", "path": str(split_path)})
        else:
            with split_path.open(encoding="utf-8-sig", newline="") as f:
                prepared_manifest = list(csv.DictReader(f))
            for row in prepared_manifest:
                expected_row = expected.get(row.get("base_task_id"))
                if expected_row is None or any(row.get(key) != expected_row.get(key)
                                               for key in ("split", "group_id", "domain", "transfer_task_id")):
                    local_errors.append({"check": "prepared_manifest_mismatch", "task_id": row.get("base_task_id")})
            if len(prepared_manifest) != len(expected):
                local_errors.append({"check": "prepared_manifest_row_count_mismatch",
                                     "expected": len(expected), "found": len(prepared_manifest)})
        prepared_counts = {}
        for split in SPLITS:
            split_file = prepared / f"{split}.jsonl"
            rows = ([json.loads(line) for line in split_file.open(encoding="utf-8") if line.strip()]
                    if split_file.is_file() else [])
            prepared_counts[split] = len(rows)
            for row in rows:
                task_row = expected.get(row.get("task_id"))
                if task_row is None or row.get("group_id") != task_row.get("group_id") or row.get("domain") != task_row.get("domain") or task_row.get("split") != split:
                    local_errors.append({"check": "prepared_example_manifest_mismatch",
                                         "task_id": row.get("task_id"), "split": split})
        result["prepared_examples"] = {"by_split": prepared_counts, "errors": local_errors}
        result["errors"].extend(local_errors)
        result["verdict"] = "FAIL" if result["errors"] else "PASS_WITH_WARNINGS" if result["warnings"] else "PASS"
    if args.report:
        destination = args.report.resolve()
        if destination.exists():
            ap.error(f"Refusing to overwrite: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
