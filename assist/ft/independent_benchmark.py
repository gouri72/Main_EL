#!/usr/bin/env python3
"""Gold-hidden independent P4 challenge: separate task, locked groups, no fabricated scores.

Run prepare on CPU. Score only genuinely new predictions; never substitute
the original 618 answer-conditioned outputs for independent predictions.
"""
import argparse
import ast
import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "results/qwen3_06b_lora_v1/independent_v1"
LABEL = re.compile(r"(?i)^\s*Correct label:\s*(SUPPORT|CONTRADICT)\s*[.]?\s*$")
FENCE = chr(96) * 3
STOP = frozenset("with from have your would should about there which this that their when where while into because some could code task function write claim abstract python correct label solution return answer".split())


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Evidence file exists with different bytes: {path}")
        return
    path.write_text(text, encoding="utf-8", newline="\n")


def make_challenge(tasks, manifest, protocol="independent_p4_v1"):
    train_groups = {r["group_id"] for r in manifest if r["split"] in ("train", "dev")}
    seen = set()
    rows = []
    for item in sorted(manifest, key=lambda r: r["base_task_id"]):
        if item["split"] != "test":
            continue
        tid = item["base_task_id"]
        if tid in seen or item["group_id"] in train_groups or tid.endswith("_T"):
            raise ValueError(f"Invalid held-out identity {tid}")
        seen.add(tid)
        task = tasks[tid]
        if task["domain"] != item["domain"]:
            raise ValueError(f"Domain mismatch {tid}")
        statement = task["prompt"]
        if "Reference solution:" in statement or re.search(r"(?im)^\s*Correct label:\s*(SUPPORT|CONTRADICT)\b", statement):
            raise ValueError(f"Answer-bearing task statement {tid}")
        if task["domain"] == "science":
            suffix = ("Decide independently if the claim is supported or contradicted by the abstract. "
                      "Respond with exactly one line: Correct label: SUPPORT or Correct label: CONTRADICT.")
        elif task["domain"] == "coding":
            suffix = ("Independently write a complete Python function that solves the task. "
                      "Respond with a single fenced Python source block. The hidden full tests and reference solution "
                      "are not supplied.")
        else:
            raise ValueError(f"Unsupported domain {task['domain']}")
        prompt = statement + "\n\n" + suffix
        rows.append({"challenge_id": sha256(protocol + "|" + tid)[:20],
                     "task_id": tid, "group_id": item["group_id"],
                     "domain": item["domain"], "prompt": prompt,
                     "prompt_sha256": sha256(prompt)})
    return rows


def get_inputs(root=ROOT, manifest_path=None):
    tasks = {x["task_id"]: x for x in read_jsonl(root / "data/tasks.jsonl")}
    manifest_path = Path(manifest_path or "assist/ft/manifests/qwen3_06b_lora_v1_split.csv")
    if not manifest_path.is_absolute(): manifest_path = root / manifest_path
    with manifest_path.open(
            encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    splits = {key: {r["base_task_id"] for r in manifest if r["split"] == key}
              for key in ("train", "dev", "test")}
    if any(splits[a] & splits[b] for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))):
        raise ValueError("Cross-split base task overlap")
    return tasks, manifest


def parse_label(text):
    lines = text.strip().splitlines()
    match = LABEL.fullmatch(lines[0]) if len(lines) == 1 else None
    return match.group(1).upper() if match else None


def parse_candidate(text):
    pattern = re.escape(FENCE) + r"(?:python)?[ \t]*\n(.*?)" + re.escape(FENCE)
    blocks = re.findall(pattern, text, flags=re.I | re.S)
    if len(blocks) != 1:
        return None
    try:
        ast.parse(blocks[0])
    except (SyntaxError, ValueError):
        return None
    return blocks[0]


def model_output(pred, model):
    value = pred.get(model)
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("cleaned_text"), str):
        return value["cleaned_text"]
    return None


def cluster_ci(records, seed=42, n=2000):
    groups = defaultdict(list)
    for r in records:
        groups[r["group_id"]].append(r["difference"])
    if not groups:
        return None
    rng = random.Random(seed)
    clusters = list(groups.values())
    results = []
    for _ in range(n):
        sample = [v for _ in clusters for v in rng.choice(clusters)]
        results.append(statistics.mean(sample))
    results.sort()
    return [results[int(.025*(n-1))], results[int(.975*(n-1))]]


def grade(challenge, predictions, tasks, protocol="independent_p4_v1"):
    """Unprovided predictions have NULL accuracy, never a fabricated zero or 100%."""
    known = {r["challenge_id"]: r for r in challenge}
    received = {}
    for pred in predictions:
        cid = pred["challenge_id"]
        if cid not in known or cid in received:
            raise ValueError(f"Unknown or repeated challenge ID: {cid}")
        for key in ("task_id", "group_id", "domain", "prompt_sha256"):
            if key in pred and pred[key] != known[cid][key]:
                raise ValueError(f"Metadata mismatch {cid}:{key}")
        received[cid] = pred
    details = []
    for challenge_row in challenge:
        tid, cid = challenge_row["task_id"], challenge_row["challenge_id"]
        record = {"challenge_id": cid, "task_id": tid,
                  "group_id": challenge_row["group_id"], "domain": challenge_row["domain"]}
        for model in ("base", "lora"):
            output = model_output(received.get(cid, {}), model)
            if output is None or not output.strip():
                record[model] = {"status": "not_generated", "correct": None}
            elif record["domain"] == "science":
                parsed = parse_label(output)
                record[model] = {"status": "parsed" if parsed else "unparseable",
                                 "predicted_label": parsed,
                                 "correct": parsed == tasks[tid]["gold"]["label"].upper() if parsed else False}
            else:
                parsed = parse_candidate(output)
                record[model] = {"status": "syntax_valid_only" if parsed else "not_valid_python_block",
                                 "correct": None, "test_pass_rate": None,
                                 "warning": "No untrusted model code executed; syntax is not correctness"}
        details.append(record)
    summary = {}
    for domain in ("science", "coding"):
        subset = [r for r in details if r["domain"] == domain]
        summary[domain] = {}
        for model in ("base", "lora"):
            generated = [r for r in subset if r[model]["status"] != "not_generated"]
            judged = [r for r in generated if r[model]["correct"] is not None]
            summary[domain][model] = {
                "n": len(subset), "n_generated": len(generated), "n_judged": len(judged),
                "coverage": len(generated)/len(subset) if subset else None,
                "n_correct": sum(bool(r[model]["correct"]) for r in judged),
                "accuracy": (sum(bool(r[model]["correct"]) for r in judged)/len(judged)) if judged else None,
                "not_measured": len(subset)-len(judged),
            }
    paired = [r for r in details if r["domain"] == "science"
              and all(r[m]["correct"] is not None for m in ("base", "lora"))]
    for r in paired:
        r["difference"] = int(r["lora"]["correct"]) - int(r["base"]["correct"])
    return {"protocol": protocol,
            "warning": "Gold-hidden classification is a NEW task, not assistance quality. "
                       "Existing test tasks may have been inspected previously; not a pristine prospective benchmark. "
                       "Coding correctness is unmeasured without a secure isolated runner.",
            "summary": summary, "paired_science_n": len(paired),
            "paired_science_delta": statistics.mean(r["difference"] for r in paired) if paired else None,
            "paired_science_cluster_ci95": cluster_ci(paired),
            "details": details}


def keyword_proxy(prompt, answer):
    def terms(value):
        return {word for word in re.findall(r"[a-z]{4,}", value.lower()) if word not in STOP}
    return len(terms(prompt.split("\n\n", 1)[0]) & terms(answer))


def original_diagnostics(paired):
    models = {}
    for model in ("base", "lora"):
        models[model] = {
            "n": len(paired),
            "rule_pass_count": sum(bool(r[model]["compliance_flag"] and not r[model]["leakage_flag"]) for r in paired),
            "explicit_low_level_science_answer_headers": [
                r["example_id"] for r in paired
                if r["level"] < 4 and re.search(r"(?im)^\s*Correct label:\s*(SUPPORT|CONTRADICT)\b",
                                                r[model]["cleaned_text"])
            ],
            "lexical_diagnostic": {
                "n_levels_2_3": sum(r["level"] in (2, 3) for r in paired),
                "no_keyword_overlap": sum(keyword_proxy(r["task_input"], r[model]["cleaned_text"]) == 0
                                          for r in paired if r["level"] in (2, 3)),
            },
        }
    return {"data_source": "existing answer-conditioned assisted outputs",
            "not_independent_accuracy": True, "models": models,
            "warning": "Keyword overlap is only a relevance screening proxy, not semantic correctness. "
                       "Do not treat original validator acceptance as accuracy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("prepare", "grade"),
                        help="prepare the locked challenge, or grade saved predictions")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--predictions", type=Path, help="Separate gold-hidden model generations, if available")
    parser.add_argument("--original-diagnostics", action="store_true")
    parser.add_argument("--manifest", type=Path, default=Path("assist/ft/manifests/qwen3_06b_lora_v1_split.csv"))
    parser.add_argument("--protocol", default="independent_p4_v1")
    args = parser.parse_args()
    if args.command == "grade" and args.predictions is None:
        parser.error("grade requires --predictions")
    tasks, manifest = get_inputs(ROOT, args.manifest)
    challenge = make_challenge(tasks, manifest, args.protocol)
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in challenge)
    put(args.output_dir / "challenge.jsonl", content)
    manifest_out = {"version": args.protocol, "n_challenges": len(challenge),
                    "domains": dict(Counter(r["domain"] for r in challenge)),
                    "groups": len(set(r["group_id"] for r in challenge)),
                    "sha256": sha256(content),
                    "contains_gold_answers": False,
                    "accuracy_status": "not_measured_in_challenge_preparation"}
    put(args.output_dir / "challenge_manifest.json", json.dumps(manifest_out, indent=2) + "\n")
    if args.predictions:
        result = grade(challenge, read_jsonl(args.predictions), tasks, args.protocol)
        put(args.output_dir / "independent_scores.json", json.dumps(result, indent=2) + "\n")
    if args.original_diagnostics:
        paired = read_jsonl(ROOT / "results/qwen3_06b_lora_v1/evaluation/paired_outputs.jsonl")
        put(args.output_dir / "original_assisted_diagnostics.json",
            json.dumps(original_diagnostics(paired), indent=2) + "\n")
    print(json.dumps(manifest_out, indent=2))


if __name__ == "__main__":
    main()
