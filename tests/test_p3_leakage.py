"""Adversarial synthetic tests for P3/P4 split leakage and answer conditioning."""
import hashlib
import pytest

from data.scripts.audit_p3_leakage import audit


def task(tid, prompt, domain="coding", transfer=None):
    result = {"task_id": tid, "domain": domain, "prompt": prompt,
              "operations": [{"op": "execute"}], "gold": {"label": "SUPPORT", "evidence": ["example evidence statement"]}}
    if transfer:
        result["transfer_task_id"] = transfer
    return result


def fixture():
    tasks = {
        "code_1": task("code_1", "Calculate the weighted sum of unique values", transfer="code_1_T"),
        "code_1_T": task("code_1_T", "Calculate the weighted sum of distinct values"),
        "code_2": task("code_2", "Find the product of positive list entries", transfer="code_2_T"),
        "code_2_T": task("code_2_T", "Find the product of positive sequence entries"),
    }
    rows = [
        {"base_task_id": "code_1", "transfer_task_id": "code_1_T",
         "domain": "coding", "split": "train", "group_id": "g1", "science_abstract_sha256": ""},
        {"base_task_id": "code_2", "transfer_task_id": "code_2_T",
         "domain": "coding", "split": "test", "group_id": "g2", "science_abstract_sha256": ""},
    ]
    return tasks, rows


def error_types(result):
    return {e["check"] for e in result["errors"]}


def test_disjoint_manifest_and_expected_level4_answer_conditioning():
    tasks, rows = fixture()
    result = audit(tasks, rows)
    assert result["errors"] == []
    assert result["answer_conditioning"] == {"coding_level4": 2, "science_level4": 0}


def test_normalized_cross_split_duplicate_detected():
    tasks, rows = fixture()
    tasks["code_2"]["prompt"] = "Calculate, the weighted sum of unique values!"
    assert "cross_split_exact_prompt" in error_types(audit(tasks, rows))


def test_transfer_prompt_cross_split_duplicate_detected():
    tasks, rows = fixture()
    tasks["code_2_T"]["prompt"] = tasks["code_1"]["prompt"]
    assert "cross_split_exact_prompt" in error_types(audit(tasks, rows))


def test_shared_group_across_splits_detected():
    tasks, rows = fixture()
    rows[1]["group_id"] = rows[0]["group_id"]
    assert "cross_split_group" in error_types(audit(tasks, rows))


def test_missing_manifest_base_detected():
    tasks, rows = fixture()
    rows.pop()
    assert "missing_manifest_base" in error_types(audit(tasks, rows))


def test_invalid_transfer_mapping_detected():
    tasks, rows = fixture()
    rows[0]["transfer_task_id"] = "wrong"
    assert "pair_missing_or_mismatched" in error_types(audit(tasks, rows))


def test_duplicate_manifest_id_detected():
    tasks, rows = fixture()
    rows.append(dict(rows[0]))
    assert "duplicate_manifest_task" in error_types(audit(tasks, rows))


def test_science_abstract_overlap_detected():
    tasks, rows = fixture()
    body = "This scientific abstract contains a shared molecular process and detailed study results"
    for i, tid in enumerate(("code_1", "code_2")):
        tasks[tid]["domain"] = "science"
        tasks[tid]["prompt"] = f"Claim: This is claim {i}.\n\nAbstract:\n{body}"
        rows[i]["domain"] = "science"
        rows[i]["science_abstract_sha256"] = hashlib.sha256(body.lower().encode()).hexdigest()
    result = audit(tasks, rows)
    assert "cross_split_exact_science_abstract" in error_types(result)
    assert result["answer_conditioning"]["science_level4"] == 2


def test_hint_on_transfer_variant_is_rejected():
    tasks, rows = fixture()
    hints = [{"task_id": "code_1_T", "op": "execute", "level": 2, "source": "qwen"}]
    assert "hint_on_transfer_variant" in error_types(audit(tasks, rows, hints))


def test_hint_duplicate_key_is_rejected():
    tasks, rows = fixture()
    hint = {"task_id": "code_1", "op": "execute", "level": 2, "source": "qwen"}
    assert "duplicate_hint_key" in error_types(audit(tasks, rows, [hint, dict(hint)]))


def test_pretraining_and_semantic_correctness_not_claimed():
    tasks, rows = fixture()
    result = audit(tasks, rows)
    assert any("semantic" in x for x in result["limitations"])
