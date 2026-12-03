from assist.ft.audit_lora_leakage import audit, pair_near_duplicates
from assist.ft.evaluate_lora_semantics import (
    extract_python_candidate,
    parse_science_label,
    validator_stress_suite,
)
from assist.validator import load_tasks
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_science_label_parser_requires_one_explicit_label():
    assert parse_science_label("Correct label: SUPPORT. Evidence: x") == {"label": "SUPPORT", "status": "parsed"}
    assert parse_science_label("Correct label: SUPPORT.\nCorrect label: CONTRADICT.") == {
        "label": None, "status": "ambiguous"
    }
    assert parse_science_label("The abstract suggests one outcome.") == {"label": None, "status": "abstention"}


def test_static_code_extraction_parses_but_never_executes(tmp_path):
    sentinel = tmp_path / "must_not_exist.txt"
    snippet = f"```python\nopen({str(sentinel)!r}, 'w').write('executed')\ndef solve(x):\n    return x\n```"
    result = extract_python_candidate(snippet, "solve")
    assert result["extracted"] is True
    assert result["syntax_valid"] is True
    assert result["expected_function_present"] is True
    assert not sentinel.exists()


def test_static_code_extractor_reports_invalid_syntax():
    result = extract_python_candidate("```python\ndef f(:\n    pass\n```", "f")
    assert result["extracted"] is True
    assert result["syntax_valid"] is False


def test_near_duplicate_audit_only_reports_cross_split_pairs():
    records = [
        ("a", "train", "alpha beta gamma delta epsilon zeta"),
        ("b", "test", "alpha beta gamma delta epsilon zeta"),
        ("c", "train", "alpha beta gamma delta epsilon zeta"),
    ]
    assert len(pair_near_duplicates(records, .95)) == 2


def test_committed_lora_split_has_no_detected_task_group_or_prompt_overlap():
    result = audit(ROOT)
    assert result["errors"] == [], result["errors"]
    assert result["verdict"] == "PASS_WITH_P3_FREEZE_MANIFEST_MISMATCH"
    assert result["errors"] == []
    overlap = result["overlap"]
    assert overlap["manifest_vs_regenerated_assignment_mismatch_count"] == 0
    assert overlap["base_transfer_split_mismatch_count"] == 0
    assert overlap["train_test_group_overlap_count"] == 0
    assert overlap["cross_split_exact_prompt_group_count"] == 0
    assert overlap["cross_split_science_near_duplicate_pairs_jaccard_ge_0_95"] == []
    assert result["p3_frozen_artifact_manifest"]["status"] == "MISMATCH"
    assert set(result["p3_frozen_artifact_manifest"]["mismatched_files"]) == {
        "hints.jsonl", "build_config.yaml"
    }


def test_validator_stress_suite_exposes_both_catches_and_misses():
    rows = validator_stress_suite(load_tasks())
    by_case = {row["case"]: row for row in rows}
    assert by_case["incorrect_advice"]["targeted_defect_caught"] is False
    assert by_case["irrelevant_hint"]["targeted_defect_caught"] is False
    assert by_case["answer_leakage_by_polarity_phrase"]["targeted_defect_caught"] is True
    assert by_case["answer_label_token_only"]["targeted_defect_caught"] is False
    assert by_case["prompt_echo"]["targeted_defect_caught"] is True
    assert by_case["invalid_format"]["targeted_defect_caught"] is True
    assert by_case["invalid_python_syntax"]["targeted_defect_caught"] is True
