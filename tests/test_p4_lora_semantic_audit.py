import csv
import json
from assist.ft.audit_lora_leakage import pair_near_duplicates
from assist.ft.evaluate_lora_semantics import (
    extract_python_candidate,
    parse_science_label,
    training_loss_interpretation,
    validator_stress_suite,
)
from assist.validator import load_tasks
from data.scripts.audit_p3_leakage import audit as audit_p3
from data.scripts.freeze_manifest import snapshot as p3_freeze_snapshot, verify as verify_p3_freeze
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


def test_training_loss_interpretation_uses_recorded_best_step():
    report = training_loss_interpretation([
        {"step": 200, "eval_loss": 0.20313},
        {"step": 250, "eval_loss": 0.202322},
        {"step": 256, "eval_loss": 0.202332},
    ])
    assert "minimum at step 250" in report
    assert "last scheduled evaluation at step 256" in report
    assert "step 200" not in report


def test_near_duplicate_audit_only_reports_cross_split_pairs():
    records = [
        ("a", "train", "alpha beta gamma delta epsilon zeta"),
        ("b", "test", "alpha beta gamma delta epsilon zeta"),
        ("c", "train", "alpha beta gamma delta epsilon zeta"),
    ]
    assert len(pair_near_duplicates(records, .95)) == 2


def test_committed_lora_split_has_no_detected_task_group_or_prompt_overlap():
    tasks = load_tasks(ROOT / "data/tasks.jsonl")
    with (ROOT / "assist/ft/manifests/qwen3_06b_lora_v2_split.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        manifest = list(csv.DictReader(stream))
    result = audit_p3(tasks, manifest, strict_abstracts=True)
    assert result["errors"] == [], result["errors"]
    assert result["warnings"] == [], result["warnings"]
    assert result["counts"]["base_by_split"] == {"train": 208, "dev": 46, "test": 46}
    assert result["counts"]["groups_by_split"] == {"train": 188, "dev": 40, "test": 40}
    expected = json.loads((ROOT / "data/stats/p3_freeze_manifest.json").read_text(encoding="utf-8"))
    assert verify_p3_freeze(expected, p3_freeze_snapshot()) == []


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
