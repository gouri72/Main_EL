#!/usr/bin/env python3
"""Optional coding correctness benchmark using a pre-pulled isolated Docker image.

Never executes AI-generated snippets on the host. Docker isolation is a
defense-in-depth boundary, NOT a formal guarantee of safety. Requires an
operator-controlled hardened Docker host, Docker installed, and an already
present Python image. No Docker step is required for ordinary CI.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assist.ft.independent_benchmark import (
    DEFAULT_DIR, get_inputs, read_jsonl, make_challenge, model_output,
    parse_candidate, put
)

WORKER = (
    "import json,sys,os,contextlib\n"
    "p=json.load(sys.stdin)\n"
    "scope={}\n"
    "try:\n"
    " with open(os.devnull,'w') as sink:\n"
    "  with contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):\n"
    "   exec(compile(p['code'],'candidate.py','exec'),scope,scope)\n"
    "   exec(compile(p['tests'],'gold_tests.py','exec'),scope,scope)\n"
    " print(json.dumps({'status':'tests_passed'}))\n"
    "except BaseException as e:\n"
    " print(json.dumps({'status':'tests_failed','error_type':type(e).__name__}))\n"
)


def docker_args(image="python:3.11-alpine"):
    """No bind mounts, network, capabilities, or host code execution."""
    return [
        "docker", "run", "--rm", "--interactive", "--pull", "never",
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "64",
        "--memory", "256m", "--cpus", "1", "--user", "65534:65534",
        "--tmpfs", "/tmp:rw,nosuid,noexec,size=8m",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        image, "python", "-I", "-B", "-c", WORKER,
    ]


def evaluate_source(source, tests, image, timeout=15):
    payload = json.dumps({"code": source, "tests": tests})
    try:
        response = subprocess.run(
            docker_args(image), input=payload, text=True,
            capture_output=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except FileNotFoundError:
        return {"status": "docker_unavailable"}
    if response.returncode:
        return {"status": "docker_error", "exit_status": response.returncode,
                "stderr_excerpt": response.stderr[-300:]}
    try:
        result = json.loads(response.stdout.strip())
    except json.JSONDecodeError:
        return {"status": "invalid_worker_output"}
    if result.get("status") not in ("tests_passed", "tests_failed"):
        return {"status": "invalid_worker_output"}
    return result


def evaluate(challenge, predictions, tasks, image, timeout=15, protocol="independent_p4_v1"):
    by_id = {}
    allowed = {row["challenge_id"]: row for row in challenge}
    for row in predictions:
        cid = row["challenge_id"]
        if cid not in allowed or cid in by_id:
            raise ValueError(f"Unknown/duplicate challenge ID {cid}")
        if "prompt_sha256" in row and row["prompt_sha256"] != allowed[cid]["prompt_sha256"]:
            raise ValueError(f"Prompt hash mismatch for {cid}")
        by_id[cid] = row
    details = []
    for row in challenge:
        if row["domain"] != "coding":
            continue
        cid = row["challenge_id"]
        gold_tests = tasks[row["task_id"]]["gold"]["tests"]
        rec = {"task_id": row["task_id"], "challenge_id": cid}
        for model in ("base", "lora"):
            text = model_output(by_id.get(cid, {}), model)
            if not text:
                result = {"status": "not_generated"}
            else:
                source = parse_candidate(text)
                result = (evaluate_source(source, gold_tests, image, timeout)
                          if source else {"status": "no_parseable_candidate"})
            rec[model] = result
        details.append(rec)
    summary = {}
    for model in ("base", "lora"):
        statuses = [r[model]["status"] for r in details]
        # Only an actual run can count toward correctness. Parsing failures in
        # generated responses are failures, but Docker infrastructure failure
        # is NOT evidence that model predictions are wrong.
        attempted = [x for x in statuses if x in ("tests_passed", "tests_failed", "no_parseable_candidate")]
        summary[model] = {
            "n_coding_challenges": len(details),
            "n_generated_attempts_evaluated": len(attempted),
            "n_tests_passed": statuses.count("tests_passed"),
            "n_tests_failed": statuses.count("tests_failed"),
            "n_invalid_candidate": statuses.count("no_parseable_candidate"),
            "n_infrastructure_or_timeout": sum(x in ("docker_error", "docker_unavailable",
                                                     "invalid_worker_output", "timeout") for x in statuses),
            "n_not_generated": statuses.count("not_generated"),
            "test_pass_rate": statuses.count("tests_passed")/len(attempted) if attempted else None,
            "coverage": len(attempted)/len(details) if details else None,
        }
    return {"protocol": protocol + "_coding", "isolation": docker_args(image)[:-4],
            "warning": "Three provided tests per task are limited functional checks, not general correctness. "
                       "Some public examples appear in task prompts. Docker is not a perfect sandbox. "
                       "Do not run on an untrusted or privileged Docker host.",
            "summary": summary, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--challenge-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--manifest", type=Path, default=Path("assist/ft/manifests/qwen3_06b_lora_v1_split.csv"))
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "coding_docker_scores.json")
    parser.add_argument("--image", default="python:3.11-alpine",
                        help="pre-pulled trusted local image; Docker is never allowed to pull")
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--allow-untrusted-code-in-docker", action="store_true",
                        help="required opt-in for executing model code in isolated Docker")
    args = parser.parse_args()
    if not args.allow_untrusted_code_in_docker:
        parser.error("No code run. Explicit --allow-untrusted-code-in-docker is required")
    if args.timeout < 1 or args.timeout > 60:
        parser.error("Timeout must be 1..60 seconds")
    protocol_manifest = json.loads((args.challenge_dir / "challenge_manifest.json").read_text(encoding="utf-8"))
    tasks, split_manifest = get_inputs(ROOT, args.manifest)
    challenge = make_challenge(tasks, split_manifest, protocol_manifest["version"])
    existing = read_jsonl(args.challenge_dir / "challenge.jsonl")
    if existing != challenge:
        raise SystemExit("Challenge differs from frozen committed task split")
    report = evaluate(challenge, read_jsonl(args.predictions), tasks, args.image, args.timeout,
                      protocol=protocol_manifest["version"])
    put(args.output, json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
