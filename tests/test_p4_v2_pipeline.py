import json
import csv
from pathlib import Path

from assist.ft.evaluate_lora import normalized_file_sha256, summarize
from assist.ft.recompute_lora_summary import normalized_file_sha256 as recompute_file_sha256
from assist.ft.verify_lora_artifacts import normalized_file_sha256 as verify_file_sha256
from assist.ft.train_lora import training_data_preflight
from assist.ft.prepare_dataset import abstract_text_strict, make_splits, norm_text
from assist.validator import load_tasks, validate


def test_strict_abstract_parser_balances_nested_title_parentheses():
    task = {"domain": "science", "prompt": "Claim: example\n\nAbstract (Trial (phase II) title): [1] Data were collected."}
    assert abstract_text_strict(task) == norm_text("Data were collected.")


def test_v2_coding_clustering_groups_exact_similar_prompts():
    operations = [{"op": "understand_plan"}]
    tasks = {
        "code_a": {"task_id": "code_a", "domain": "coding", "prompt": "Write a function to count array values and return their frequencies.", "operations": operations},
        "code_b": {"task_id": "code_b", "domain": "coding", "prompt": "Write a function to count array values and return their frequencies.", "operations": operations},
        "code_c": {"task_id": "code_c", "domain": "coding", "prompt": "Find the longest path in a weighted graph.", "operations": operations},
    }
    _, _, groups, _, _ = make_splits(tasks, 42, {"train": .34, "dev": .33, "test": .33}, cluster_coding=True)
    assert groups["code_a"] == groups["code_b"]
    assert groups["code_a"] != groups["code_c"]


def test_v2_saved_split_manifest_matches_reconstruction():
    root = Path(__file__).resolve().parents[1]
    tasks = load_tasks(root / "data/tasks.jsonl")
    _, _, _, _, generated = make_splits(tasks, 42, {"train": .70, "dev": .15, "test": .15}, cluster_coding=True)
    with (root / "assist/ft/manifests/qwen3_06b_lora_v2_split.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert saved == generated
    summary = json.loads((root / "assist/ft/manifests/qwen3_06b_lora_v2_split_summary.json").read_text(encoding="utf-8"))
    assert summary["coding_jaccard"] == 0.50
    assert summary["split_group_counts"] == {"train": 188, "dev": 40, "test": 40}


def test_v2_validator_rejects_boilerplate_and_unGrounded_hint():
    task = {"domain": "science", "prompt": "Claim: ovarian reserve predicts fertility.", "gold": {"label": "SUPPORT", "evidence": []}}
    boilerplate = validate(task, "understand_plan", 1, "How could you check your answer?", None)
    assert "boilerplate_example" in boilerplate["reasons"]
    generic = validate(task, "execute", 2, "Look at the main outcome and decide what matters in this study.", None)
    assert "generic_hint" in generic["reasons"]
    grounded = validate(task, "execute", 2, "Compare ovarian reserve with the fertility outcome described in the claim.", None)
    assert "generic_hint" not in grounded["reasons"]


def test_normalized_file_sha256_treats_crlf_and_lf_as_same(tmp_path):
    lf, crlf = tmp_path / "config.yaml", tmp_path / "windows.yaml"
    lf.write_bytes(b"experiment: v2\nseed: 42\n")
    crlf.write_bytes(b"experiment: v2\r\nseed: 42\r\n")
    assert normalized_file_sha256(lf) == normalized_file_sha256(crlf)
    assert recompute_file_sha256(lf) == recompute_file_sha256(crlf)
    assert verify_file_sha256(lf) == verify_file_sha256(crlf)


def test_summary_reports_output_diversity_and_train_target_match(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "train.jsonl").write_text(json.dumps({"response": "Answer one."}) + "\n", encoding="utf-8")
    rows = []
    for op, base_text, lora_text in (
        ("execute", "Answer one.", "Answer one."),
        ("explain", "Answer one.", "A distinct response."),
    ):
        rows.append({"example_id": f"ex_{op}", "task_id": "task_1", "group_id": "group_1", "domain": "coding", "level": 2, "op": op,
                     "base": {"cleaned_text": base_text, "compliance_flag": True, "leakage_flag": False, "latency_seconds": 1.0, "reasons": [], "leak_reasons": []},
                     "lora": {"cleaned_text": lora_text, "compliance_flag": True, "leakage_flag": False, "latency_seconds": 1.2, "reasons": [], "leak_reasons": []}})
    out = tmp_path / "summary"
    summarize(rows, {"experiment_id": "qwen3_06b_lora_v2", "prepared_dir": str(prepared),
                     "evaluation": {"bootstrap_seed": 42, "bootstrap_replicates": 10}}, out)
    result = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert result["diversity"]["unique_output_rate_by_domain_level"]["coding_L2"] == {"base": .5, "lora": 1.0}
    assert result["diversity"]["within_task_op_differentiation_rate"]["base"]["rate"] == 0.0
    assert result["diversity"]["within_task_op_differentiation_rate"]["lora"]["rate"] == 1.0
    assert result["diversity"]["exact_base_lora_agreement_rate"] == .5
    assert result["diversity"]["verbatim_train_target_match_rate"]["base"]["rate"] == 1.0
    assert result["diversity"]["verbatim_train_target_match_rate"]["lora"]["rate"] == .5


def test_v2_training_preflight_blocks_missing_operation_levels():
    train = [{"domain": "coding", "level": 1, "response": "One unique cue."}]
    dev = []
    report, failures = training_data_preflight(train, dev, {
        "minimum_train_examples_per_domain_level": 1,
        "minimum_dev_examples_per_domain_level": 1,
        "minimum_unique_train_targets_per_domain_level": 1,
    })
    assert report["train_by_domain_level"]["coding_L1"] == 1
    assert "dev coding_L1=0" in failures
    assert len(failures) >= 1
