#!/usr/bin/env python3
"""Generate new gold-hidden predictions with the pinned base model and LoRA adapter.

GPU + original adapter files REQUIRED for real inference. This script never
reuses the original assisted outputs or reports a score without generation.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assist.ft.independent_benchmark import DEFAULT_DIR, read_jsonl, sha256
from assist.ft.evaluate_lora import file_digest


def validate_challenge(challenge, manifest):
    serialized = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in challenge)
    if sha256(serialized) != manifest["sha256"] or len(challenge) != manifest["n_challenges"]:
        raise ValueError("Challenge bytes or row count do not match their manifest")
    for row in challenge:
        if sha256(row["prompt"]) != row["prompt_sha256"]:
            raise ValueError("Prompt hash mismatch")
        if "Reference solution:" in row["prompt"]:
            raise ValueError("Gold reference solution exposed")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--challenge-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--adapter-dir", type=Path, help="Existing adapter on team Drive or local copy")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_DIR / "gpu_run_v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-examples", type=int, default=0,
                    help="Pilot only: 0 is all; truncated runs must not be reported as full accuracy")
    args = ap.parse_args()
    challenge = read_jsonl(args.challenge_dir / "challenge.jsonl")
    manifest = json.loads((args.challenge_dir / "challenge_manifest.json").read_text(encoding="utf-8"))
    validate_challenge(challenge, manifest)
    if args.max_examples:
        if args.max_examples < 1:
            ap.error("max-examples must be positive when supplied")
        challenge = challenge[:args.max_examples]
    if args.dry_run:
        print(json.dumps({"n": len(challenge), "manifest": manifest, "inference": "not_run"}, indent=2))
        return
    if args.adapter_dir is None or not args.adapter_dir.is_dir():
        ap.error("--adapter-dir must point to an existing adapter directory; no generation performed")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. No generation or accuracy claims were made.")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    version = manifest["version"]
    config_name = "qwen3_06b_lora_v2.yaml" if version.endswith("_v2") else "qwen3_06b_lora_v1.yaml"
    cfg = yaml.safe_load((ROOT / "configs" / config_name).read_text(encoding="utf-8"))
    model_id, revision = cfg["base_model"], cfg["base_model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base, str(args.adapter_dir))
    model.eval()
    adapter_hashes = {p.name: file_digest(p) for p in sorted(args.adapter_dir.iterdir()) if p.is_file()}
    prior = args.output_dir / "run_manifest.json"
    run_manifest = {"protocol": version,
                    "challenge_sha256": manifest["sha256"], "count": len(challenge),
                    "model_id": model_id, "revision": revision,
                    "adapter_file_sha256": adapter_hashes,
                    "decoding": "greedy", "sampling": False, "pilot": bool(args.max_examples)}
    if prior.exists() and json.loads(prior.read_text(encoding="utf-8")) != run_manifest:
        raise SystemExit("Run manifest differs: use a new versioned directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prior.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    output_file = args.output_dir / "predictions.jsonl"
    prior_rows = read_jsonl(output_file) if output_file.exists() else []
    allowed = {row["challenge_id"] for row in challenge}
    completed = {row["challenge_id"] for row in prior_rows}
    if len(completed) != len(prior_rows) or not completed.issubset(allowed):
        raise SystemExit("Invalid resume state: duplicate or unrecognized challenge IDs")
    for row in challenge:
        if row["challenge_id"] in completed:
            continue
        result = {"challenge_id": row["challenge_id"],
                  "task_id": row["task_id"], "group_id": row["group_id"],
                  "domain": row["domain"], "prompt_sha256": row["prompt_sha256"]}
        messages = [{"role": "system", "content": "You are an accurate assistant. Follow the user's task requirements."},
                    {"role": "user", "content": row["prompt"]}]
        prepared = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tokenizer(prepared, return_tensors="pt").to(next(model.parameters()).device)
        for name in ("base", "lora"):
            # Test with identical decoding, prompt and original pinned model revision.
            from contextlib import nullcontext
            adapter_scope = model.disable_adapter() if name == "base" else nullcontext()
            with adapter_scope, torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=32 if row["domain"] == "science" else 512,
                                     do_sample=False, pad_token_id=tokenizer.pad_token_id)
            answer = tokenizer.decode(out[0, inp["input_ids"].shape[1]:],
                                      skip_special_tokens=True).strip()
            result[name] = answer
        with output_file.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        completed.add(row["challenge_id"])
        print(f"gold-hidden predictions written: {len(completed)}/{len(challenge)}", flush=True)


if __name__ == "__main__":
    main()
