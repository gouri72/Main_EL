"""Regression tests for P1, P2, and P3 remediation fixes prior to P4 retraining."""

import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assist.ft.prepare_dataset import (
    abstract_text_strict,
    coding_function_name,
    make_splits,
)
from assist.validator import load_tasks
from data.scripts.audit_p3_leakage import audit as audit_p3
from rl.registry import make_policy
from scripts.build_unseen_task_split import build_split
from sim.stress_test import aggregate_results


def test_root_obsolete_policy_removed_and_all_registry_policies_freeze():
    assert not (ROOT / "policy.py").exists()
    state = [0, 0, 1, 1, 2, 1, 0, 0]
    next_state = [0, 1, 1, 1, 2, 1, 1, 0]
    valid = [0, 1, 5, 6]
    for name in ("tabular_q", "linear_q", "linucb", "domain_specific", "performance_only"):
        pol = make_policy({"name": name}, seed=42)
        a = pol.get_action(state, valid_actions=valid, is_training=True)
        assert a in valid
        pol.update(state, a, 1.0, next_state, False, next_valid_actions=valid)
        pol.freeze()
        with pytest.raises(RuntimeError):
            pol.update(state, a, 1.0, next_state, False, next_valid_actions=valid)
        pol.unfreeze()


def test_abstract_text_strict_handles_nested_parentheses():
    tasks = load_tasks(ROOT / "data/tasks.jsonl")
    for tid, t in tasks.items():
        if t["domain"] == "science":
            assert abstract_text_strict(t), f"Empty strict abstract for {tid}"


def test_v2_splits_cluster_similar_coding_tasks_without_cross_split_leaks():
    tasks = load_tasks(ROOT / "data/tasks.jsonl")

    # P1 generalization_v2 split
    gen_v2 = json.loads((ROOT / "configs/generalization_v2/task_split.json").read_text(encoding="utf-8"))
    assert gen_v2["cluster_coding"] is True
    split_lookup = {}
    for sp in ("train", "dev", "test"):
        for tid in gen_v2[f"{sp}_base_ids"]:
            split_lookup[tid] = sp
    assert split_lookup["code_077"] == split_lookup["code_085"]

    # P3/P4 qwen3_06b_lora_v2_split.csv
    with (ROOT / "assist/ft/manifests/qwen3_06b_lora_v2_split.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        manifest_rows = list(csv.DictReader(f))
    report = audit_p3(tasks, manifest_rows, strict_abstracts=True)
    assert report["errors"] == []
    assert report["warnings"] == []
    lora_lookup = {r["base_task_id"]: r["split"] for r in manifest_rows}
    assert lora_lookup["code_077"] == lora_lookup["code_085"]

    # Also verify no two coding tasks sharing a function name cross splits
    fn_splits = {}
    for tid, sp in lora_lookup.items():
        if tasks[tid]["domain"] == "coding":
            fn = coding_function_name(tasks[tid])
            if fn:
                assert fn_splits.get(fn, sp) == sp
                fn_splits[fn] = sp

    # Verify build_split(cluster_coding=True) matches committed generalization_v2 split
    rebuilt = build_split(seed=2026, cluster_coding=True)
    assert rebuilt["sha256"] == gen_v2["sha256"]

    # Verify make_splits(..., cluster_coding=True) matches v2 manifest
    _, ts, tg, _, _ = make_splits(tasks, 42, {"train": 0.70, "dev": 0.15, "test": 0.15}, cluster_coding=True)
    for row in manifest_rows:
        assert ts[row["base_task_id"]] == row["split"]
        assert tg[row["base_task_id"]] == row["group_id"]


def test_stress_test_aggregate_uses_proper_degrees_of_freedom():
    # 3 families x 8 seeds = 24 seed-folds; CI over 24 folds uses df=23 (not df=7),
    # while independent seed CI averages over the 8 seeds first (df=7).
    raw_rows = []
    for fam in ("A", "B", "C"):
        for seed in range(8):
            val = 0.20 + 0.01 * seed + (0.05 if fam == "C" else 0.0)
            raw_rows.append({
                "condition": "baseline_control",
                "heldout_family": fam,
                "method": "Tabular_Q",
                "training_seed": seed,
                "transfer": val,
                "practice_success": 0.4,
                "reward": 2.0,
                "mean_level": 1.0,
                "human_first_rate": 0.6,
                "frustration_rate": 0.0,
                "abandonment_rate": 0.0,
                "copying_rate": 0.0,
                "mean_time": 50.0,
            })
    _, summary = aggregate_results(raw_rows)
    assert len(summary) == 1
    row = summary[0]
    assert row["n_seed_folds"] == 24
    assert row["n_independent_seeds"] == 8
    # Independent seed CI (df=7) differs from fold-level CI (df=23)
    assert "transfer_seed_ci95" in row
    assert row["transfer_ci95"] < row["transfer_seed_ci95"]
