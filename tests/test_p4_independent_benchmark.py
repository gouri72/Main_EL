"""Independent P4 benchmark: leakage, nullability, correctness and provenance."""
import pytest
from assist.ft.independent_benchmark import (
    get_inputs, make_challenge, grade, parse_label, parse_candidate,
    original_diagnostics, sha256
)


def fixture():
    tasks = {
        "sci_1": {"task_id": "sci_1", "domain": "science",
                  "prompt": "Claim: Treatment changes pressure.\n\nAbstract: Treatment reduces blood pressure.",
                  "gold": {"label": "SUPPORT"}},
        "code_1": {"task_id": "code_1", "domain": "coding",
                   "prompt": "Write f(x) to double x.\nassert f(2) == 4",
                   "gold": {"tests": "assert f(2)==4\nassert f(3)==6"}},
    }
    manifest = [{"base_task_id": "sci_1", "split": "test", "group_id": "g1", "domain": "science"},
                {"base_task_id": "code_1", "split": "test", "group_id": "g2", "domain": "coding"}]
    return tasks, manifest


def test_challenge_hides_gold_and_solution():
    tasks, manifest = fixture()
    challenge = make_challenge(tasks, manifest)
    assert len(challenge) == 2
    by_domain = {r["domain"]: r for r in challenge}
    assert "Correct label: SUPPORT\n" not in by_domain["science"]["prompt"]
    assert "gold" not in by_domain["science"]
    assert "assert f(3)==6" not in by_domain["coding"]["prompt"]
    assert "Reference solution:" not in by_domain["coding"]["prompt"]


def test_shared_train_test_group_rejected():
    tasks, manifest = fixture()
    manifest.append({"base_task_id": "unknown", "split": "train", "group_id": "g1", "domain": "science"})
    with pytest.raises(ValueError, match="Invalid held-out"):
        make_challenge(tasks, manifest)


def test_missing_predictions_give_null_accuracy():
    tasks, manifest = fixture()
    report = grade(make_challenge(tasks, manifest), [], tasks)
    for dom in ("science", "coding"):
        for model in ("base", "lora"):
            assert report["summary"][dom][model]["accuracy"] is None
            assert report["summary"][dom][model]["coverage"] == 0


def test_science_scores_only_fresh_gold_hidden_predictions():
    tasks, manifest = fixture()
    challenge = make_challenge(tasks, manifest)
    row = next(r for r in challenge if r["domain"] == "science")
    report = grade(challenge, [{"challenge_id": row["challenge_id"],
                                "prompt_sha256": row["prompt_sha256"],
                                "base": "Correct label: SUPPORT",
                                "lora": "Correct label: CONTRADICT"}], tasks)
    assert report["summary"]["science"]["base"]["accuracy"] == 1.0
    assert report["summary"]["science"]["lora"]["accuracy"] == 0.0
    assert report["summary"]["coding"]["base"]["accuracy"] is None


def test_ambiguous_labels_not_credited():
    assert parse_label("Correct label: SUPPORT") == "SUPPORT"
    assert parse_label("Correct label: CONTRADICT") == "CONTRADICT"
    assert parse_label("Correct label: SUPPORT\nCorrect label: CONTRADICT") is None
    assert parse_label("SUPPORT") is None


def test_static_code_parsing_does_not_run_candidate(tmp_path):
    sentinel = tmp_path / "never_written"
    code = f"def f(x):\n    open({str(sentinel)!r}, 'w').write('bad')\n    return x"
    fence = chr(96) * 3
    assert parse_candidate(fence + "python\n" + code + "\n" + fence) is not None
    assert not sentinel.exists()
    assert parse_candidate(fence + "python\ndef f(:\n pass\n" + fence) is None


def test_invalid_predicted_ids_or_provenance_fail_closed():
    tasks, manifest = fixture()
    challenge = make_challenge(tasks, manifest)
    cid = challenge[0]["challenge_id"]
    with pytest.raises(ValueError, match="Unknown or repeated"):
        grade(challenge, [{"challenge_id": cid}, {"challenge_id": cid}], tasks)
    with pytest.raises(ValueError, match="Metadata mismatch"):
        grade(challenge, [{"challenge_id": cid, "prompt_sha256": "changed"}], tasks)


def test_original_outputs_not_independent_accuracy():
    row = {"example_id": "x", "level": 2,
           "task_input": "Sort the list",
           "base": {"compliance_flag": True, "leakage_flag": False, "cleaned_text": "Sort the list"},
           "lora": {"compliance_flag": False, "leakage_flag": False, "cleaned_text": "Irrelevant"}}
    report = original_diagnostics([row])
    assert report["not_independent_accuracy"] is True
    assert report["models"]["base"]["rule_pass_count"] == 1


def test_real_locked_manifest_has_46_tasks_in_41_groups():
    tasks, manifest = get_inputs()
    challenge = make_challenge(tasks, manifest)
    assert len(challenge) == 46
    assert len({r["group_id"] for r in challenge}) == 41
    for r in challenge:
        assert r["prompt_sha256"] == sha256(r["prompt"])
        assert "Reference solution:" not in r["prompt"]
