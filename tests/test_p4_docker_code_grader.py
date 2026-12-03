"""Docker correctness runner must never execute candidate code on the host."""
import json
import subprocess

from assist.ft.docker_code_grader import docker_args, evaluate, evaluate_source


def test_docker_isolation_flags():
    flags = docker_args()
    for token in ("--network", "none", "--read-only", "--cap-drop", "ALL",
                  "--pids-limit", "64", "--memory", "256m", "--cpus", "1",
                  "--pull", "never", "--user", "65534:65534"):
        assert token in flags
    assert "host" not in flags
    assert "--privileged" not in flags
    assert "-v" not in flags


def test_docker_runner_called_only_through_isolated_subprocess(monkeypatch):
    captured = {}
    def mock_run(args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"status": "tests_passed"}), stderr="")
    monkeypatch.setattr(subprocess, "run", mock_run)
    result = evaluate_source("def f(x): return x + 1", "assert f(1) == 2", "python:3.11-alpine")
    assert result["status"] == "tests_passed"
    assert captured["kwargs"]["input"].startswith("{")
    assert "--network" in captured["args"]
    assert captured["kwargs"]["timeout"] == 15


def test_docker_unavailable_is_not_incorrect_prediction(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(subprocess, "run", missing)
    result = evaluate_source("def f(x): return x", "assert f(1) == 1", "python:3.11-alpine")
    assert result["status"] == "docker_unavailable"


def test_missing_gpu_predictions_give_null_code_accuracy():
    challenge = [{"challenge_id": "c", "domain": "coding", "task_id": "code_1",
                  "prompt_sha256": "abc"}]
    tasks = {"code_1": {"gold": {"tests": "assert f(2)==4"}}}
    result = evaluate(challenge, [], tasks, "python:3.11-alpine")
    assert result["summary"]["base"]["test_pass_rate"] is None
    assert result["summary"]["base"]["n_generated_attempts_evaluated"] == 0
