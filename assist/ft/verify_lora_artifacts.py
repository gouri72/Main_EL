#!/usr/bin/env python3
"""Verify the saved P4 run and optionally load the adapter for a tiny GPU smoke check."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assist.ft.evaluate_lora import read_jsonl


def normalized_file_sha256(path):
    """Normalize CRLF in textual configs/JSONL; hash adapter and other binary files byte-exactly."""
    path = Path(path)
    payload = path.read_bytes()
    if path.suffix.lower() in {".yaml", ".yml", ".json", ".jsonl", ".csv", ".txt"}:
        payload = payload.replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


sha256_file = normalized_file_sha256


def normalized_text_sha256(text):
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen3_06b_lora_v1.yaml")
    parser.add_argument("--training-dir", required=True)
    parser.add_argument("--evaluation-dir", required=True)
    parser.add_argument("--prepared-test", default=None,
                        help="override config test JSONL path for an archived run layout")
    parser.add_argument("--load-adapter", action="store_true", help="load base+adapter and run a four-token GPU smoke generation")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute(): config_path = ROOT / config_path
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training, evaluation = Path(args.training_dir), Path(args.evaluation_dir)
    adapter = training / "adapter"
    manifest_path, outputs_path = evaluation / "run_manifest.json", evaluation / "paired_outputs.jsonl"
    if not adapter.is_dir(): raise SystemExit(f"Adapter directory is missing: {adapter}")
    if not manifest_path.is_file() or not outputs_path.is_file():
        raise SystemExit("Evaluation run_manifest.json or paired_outputs.jsonl is missing.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("base_model") != cfg["base_model"] or manifest.get("base_model_revision") != cfg["base_model_revision"]:
        raise SystemExit("Evaluation manifest base model/revision differs from the selected config.")
    config_hash = normalized_file_sha256(config_path)
    if manifest.get("config_sha256") != config_hash:
        raise SystemExit("Evaluation manifest config hash differs from this config file.")
    recorded_hashes = manifest.get("adapter_files_sha256", {})
    current_hashes = {path.name: sha256_file(path) for path in sorted(adapter.iterdir()) if path.is_file()}
    if not current_hashes: raise SystemExit("Adapter directory contains no files.")
    if recorded_hashes and current_hashes != recorded_hashes:
        raise SystemExit("Adapter file hashes do not match the hashes recorded with evaluation.")
    training_metadata_path = training / "training_metadata.json"
    training_code_check = "not available"
    checkpoint_check = "not available"
    if training_metadata_path.is_file():
        metadata = json.loads(training_metadata_path.read_text(encoding="utf-8"))
        if cfg.get("experiment_id", "").endswith("_v2"):
            current_code_hash = hashlib.sha256((ROOT / "assist/ft/train_lora.py").read_bytes()).hexdigest()
            committed_code = subprocess.check_output(
                ["git", "show", "HEAD:assist/ft/train_lora.py"], cwd=ROOT)
            committed_code_hash = hashlib.sha256(committed_code).hexdigest()
            if metadata.get("training_code_sha256") != current_code_hash:
                raise SystemExit("Training metadata code hash does not match the current trainer file.")
            if current_code_hash != committed_code_hash or not metadata.get("training_code_matches_committed", False):
                raise SystemExit("The recorded training code was not the committed trainer version.")
            training_code_check = "matches current and committed trainer"
            best = metadata.get("best_model_checkpoint")
            if not best:
                raise SystemExit("v2 training metadata lacks best_model_checkpoint provenance.")
            best_name = Path(best).name
            best_dir = training / "checkpoints" / best_name
            state_path = best_dir / "trainer_state.json"
            if not state_path.is_file():
                raise SystemExit(f"Best checkpoint trainer_state.json is missing: {state_path}")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if Path(state.get("best_model_checkpoint", "")).name != best_name:
                raise SystemExit("Checkpoint state best_model_checkpoint does not match restored metadata checkpoint.")
            final_adapter = adapter / "adapter_model.safetensors"
            checkpoint_adapter = best_dir / "adapter_model.safetensors"
            if not final_adapter.is_file() or not checkpoint_adapter.is_file() or sha256_file(final_adapter) != sha256_file(checkpoint_adapter):
                raise SystemExit("Saved adapter does not match the recorded best-model checkpoint weights.")
            checkpoint_check = {"best_checkpoint": best_name, "step": state.get("global_step"),
                                "best_metric": state.get("best_metric"), "adapter_weights_match": True}
    elif cfg.get("experiment_id", "").endswith("_v2"):
        raise SystemExit("v2 training_metadata.json is missing; code provenance cannot be verified.")
    test_path = Path(args.prepared_test) if args.prepared_test else ROOT / cfg["evaluation"]["test_file"]
    if not test_path.is_absolute():
        test_path = ROOT / test_path
    test_rows = read_jsonl(test_path)
    rows = read_jsonl(outputs_path)
    ids = [row.get("example_id") for row in rows]
    expected_ids = [row["example_id"] for row in test_rows]
    if len(ids) != len(set(ids)) or ids != expected_ids:
        raise SystemExit(f"Raw paired output set is incomplete or mismatched: found {len(ids)}, expected {len(expected_ids)}.")
    expected_prompts_hash = normalized_text_sha256("\n".join(row["example_id"] + row["system"] + row["user"] for row in test_rows))
    if manifest.get("test_prompts_sha256") != expected_prompts_hash:
        raise SystemExit("Prepared test prompts do not match the evaluation manifest.")
    result = {"adapter_dir": str(adapter), "adapter_files": current_hashes,
              "base_model": cfg["base_model"], "base_model_revision": cfg["base_model_revision"],
              "evaluation_examples": len(rows), "config_sha256": config_hash,
              "training_code_hash_check": training_code_check,
              "best_checkpoint_check": checkpoint_check,
              "adapter_load_smoke_test": "not run"}
    if args.load_adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available(): raise SystemExit("CUDA GPU is not available for --load-adapter.")
        tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], revision=cfg["base_model_revision"])
        if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], revision=cfg["base_model_revision"],
                                                      torch_dtype=torch.float16, device_map="auto")
        model = PeftModel.from_pretrained(base, str(adapter))
        model.eval()
        example = test_rows[0]
        messages = [{"role": "system", "content": example["system"]}, {"role": "user", "content": example["user"]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        if generated.shape[1] <= inputs["input_ids"].shape[1]:
            raise SystemExit("Adapter loaded but smoke generation returned no new tokens.")
        result["adapter_load_smoke_test"] = "passed; generated four-token continuation"
        result["torch_version"] = torch.__version__
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
