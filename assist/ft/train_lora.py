#!/usr/bin/env python3
"""Train Qwen3-0.6B LoRA on prepared hint pseudo-labels (GPU required)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import inspect
import math
import random
import re
import subprocess
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_token_ids(encoded, field: str) -> list[int]:
    """Normalize tokenizer/chat-template outputs across Transformers releases."""
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise ValueError(f"{field} encoding has no input_ids field")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, str):
        raise TypeError(f"{field} returned text where token IDs were expected")
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError(f"{field} unexpectedly returned a batch of {len(encoded)}")
        encoded = encoded[0]
    try:
        return [int(value) for value in encoded]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field} contains nonnumeric token IDs: {encoded[:3]!r}") from exc


def training_data_preflight(train_rows, dev_rows, training_config):
    """Return per-cell support and fail closed for configured v2 anti-collapse minima."""
    def counts(rows):
        return Counter((row["domain"], int(row["level"])) for row in rows)
    train_counts = counts(train_rows)
    dev_counts = counts(dev_rows)
    unique_train_targets = {}
    for domain in ("coding", "science"):
        for level in (1, 2, 3, 4):
            cell = f"{domain}_L{level}"
            unique_train_targets[cell] = len({
                " ".join(re.findall(r"[a-z0-9]+", row["response"].casefold()))
                for row in train_rows if row["domain"] == domain and int(row["level"]) == level
            })
    cells = [f"{domain}_L{level}" for domain in ("coding", "science") for level in (1, 2, 3, 4)]
    report = {"train_by_domain_level": {cell: train_counts[(cell.split("_L")[0], int(cell.split("_L")[1]))] for cell in cells},
              "dev_by_domain_level": {cell: dev_counts[(cell.split("_L")[0], int(cell.split("_L")[1]))] for cell in cells},
              "unique_train_targets_by_domain_level": unique_train_targets}
    failures = []
    for cell in cells:
        domain, level_text = cell.split("_L")
        key = (domain, int(level_text))
        if train_counts[key] < int(training_config.get("minimum_train_examples_per_domain_level", 0)):
            failures.append(f"train {cell}={train_counts[key]}")
        if dev_counts[key] < int(training_config.get("minimum_dev_examples_per_domain_level", 0)):
            failures.append(f"dev {cell}={dev_counts[key]}")
        if unique_train_targets[cell] < int(training_config.get("minimum_unique_train_targets_per_domain_level", 0)):
            failures.append(f"unique train targets {cell}={unique_train_targets[cell]}")
    return report, failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/qwen3_06b_lora_v1.yaml")
    ap.add_argument("--dry-run", action="store_true", help="validate config/data without loading model weights")
    ap.add_argument("--resume-from-checkpoint", default=None)
    ap.add_argument("--output-dir", default=None, help="override config output path (use Drive for resumable Colab runs)")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    output_dir = args.output_dir or cfg["output_dir"]
    data_dir = ROOT / cfg["prepared_dir"]
    train_rows, dev_rows = read_jsonl(data_dir / "train.jsonl"), read_jsonl(data_dir / "dev.jsonl")
    support, support_failures = training_data_preflight(train_rows, dev_rows, cfg["training"])
    print(json.dumps({"experiment_id": cfg["experiment_id"], "train_examples": len(train_rows),
                      "dev_examples": len(dev_rows), "train_tasks": len({r['task_id'] for r in train_rows}),
                      "dev_tasks": len({r['task_id'] for r in dev_rows}),
                      "examples_by_domain_and_level": support,
                      "training_data_preflight": "PASS" if not support_failures else "FAIL: " + "; ".join(support_failures),
                      "config": cfg}, indent=2))
    if support_failures:
        raise SystemExit("Training blocked: insufficient per-domain/per-level examples: " + "; ".join(support_failures))
    if args.dry_run:
        return

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this on a Colab GPU; no training was started.")
    try:
        from packaging.version import Version
        torchao_version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        torchao_version = None
    if torchao_version and Version(torchao_version) <= Version("0.16.0"):
        raise SystemExit(
            f"Incompatible optional torchao {torchao_version} is preinstalled. "
            "This unquantized LoRA run does not need torchao; run `python -m pip uninstall -y torchao`, "
            "then restart this script."
        )
    import transformers
    import peft
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model

    seed = int(cfg["seed"])
    random.seed(seed); set_seed(seed)
    model_id = cfg["base_model"]
    revision = cfg["base_model_revision"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision,
        torch_dtype=torch.float16 if cfg["training"]["fp16"] else torch.bfloat16,
        device_map="auto")
    if cfg["training"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    class Hints(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.items = []
            self.counters = {"examples_seen": len(rows), "examples_kept": 0,
                             "skipped_empty_response": 0, "skipped_prefix_at_or_over_max_length": 0,
                             "truncated_response_examples": 0}
            for row in rows:
                messages = [{"role": "system", "content": row["system"]},
                            {"role": "user", "content": row["user"]}]
                prefix = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False)
                # Some Transformers/Qwen3 releases render the final assistant header slightly
                # differently when a completed assistant turn is present. Build the causal-LM
                # sequence explicitly: chat-formatted context + plain response + Qwen end token.
                prefix = normalize_token_ids(prefix, "chat prompt")
                response = normalize_token_ids(tok(row["response"], add_special_tokens=False), "assistant response")
                end_token = tok.convert_tokens_to_ids("<|im_end|>")
                if end_token is None or end_token == tok.unk_token_id:
                    end_token = tok.eos_token_id
                if end_token is None:
                    raise ValueError("Tokenizer has neither <|im_end|> nor eos_token_id")
                end_token = int(end_token)
                max_length = int(cfg["training"]["max_length"])
                if not response:
                    self.counters["skipped_empty_response"] += 1
                    continue
                if len(prefix) >= max_length:
                    self.counters["skipped_prefix_at_or_over_max_length"] += 1
                    continue
                full = prefix + list(response) + [end_token]
                if len(full) > max_length:
                    self.counters["truncated_response_examples"] += 1
                ids = full[:max_length]
                labels = [-100] * len(prefix) + ids[len(prefix):]
                labels = labels[:len(ids)]
                if any(label != -100 for label in labels):
                    self.items.append((ids, labels))
                    self.counters["examples_kept"] += 1
        def __len__(self): return len(self.items)
        def __getitem__(self, idx): return self.items[idx]

    class Collator:
        def __call__(self, items):
            width = max(len(ids) for ids, _ in items)
            ids, masks, labels = [], [], []
            for x, y in items:
                pad = width - len(x)
                ids.append(x + [tok.pad_token_id] * pad)
                masks.append([1] * len(x) + [0] * pad)
                labels.append(y + [-100] * pad)
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks),
                    "labels": torch.tensor(labels)}

    train_ds, dev_ds = Hints(train_rows), Hints(dev_rows)
    if not len(train_ds) or not len(dev_ds):
        raise SystemExit("Tokenization yielded an empty train or dev set")
    out = Path(output_dir)
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    tc = cfg["training"]
    training_kwargs = dict(
        output_dir=str(out / "checkpoints"), num_train_epochs=tc["epochs"],
        learning_rate=tc["learning_rate"], weight_decay=tc["weight_decay"],
        lr_scheduler_type=tc.get("lr_scheduler_type", "linear"),
        per_device_train_batch_size=tc["per_device_train_batch_size"],
        per_device_eval_batch_size=tc["per_device_eval_batch_size"],
        gradient_accumulation_steps=tc["gradient_accumulation_steps"],
        gradient_checkpointing=tc["gradient_checkpointing"], fp16=tc["fp16"], bf16=tc["bf16"],
        logging_steps=tc["logging_steps"], eval_strategy="steps", eval_steps=tc["eval_steps"],
        save_strategy="steps", save_steps=tc["save_steps"],
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=tc["save_total_limit"], report_to="none", seed=seed, data_seed=seed,
        remove_unused_columns=False)
    # Accept either spelling across supported Transformers releases.
    argument_names = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in argument_names:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
    # Newer Transformers releases may remove warmup_ratio; their warmup_steps accepts
    # a fractional ratio (<1), while older versions require the warmup_ratio argument.
    if "warmup_ratio" in argument_names:
        training_kwargs["warmup_ratio"] = tc["warmup_ratio"]
    else:
        # Newer Transformers versions removed warmup_ratio. warmup_steps is an
        # integer count, so convert the configured ratio using the prepared set
        # and effective per-device batch size instead of passing a fraction that
        # would be truncated to zero.
        optimizer_steps_per_epoch = math.ceil(
            len(train_ds) / (tc["per_device_train_batch_size"] * tc["gradient_accumulation_steps"])
        )
        total_steps = max(1, math.ceil(optimizer_steps_per_epoch * tc["epochs"]))
        training_kwargs["warmup_steps"] = math.ceil(total_steps * tc["warmup_ratio"])
    train_args = TrainingArguments(**training_kwargs)
    callbacks = []
    if tc.get("early_stopping_patience") is not None:
        from transformers import EarlyStoppingCallback
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=int(tc["early_stopping_patience"])))
    trainer = Trainer(model=model, args=train_args, train_dataset=train_ds, eval_dataset=dev_ds,
                      data_collator=Collator(), callbacks=callbacks)
    started = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(out / "adapter")
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_sha = None
    script_path = Path(__file__).resolve()
    script_bytes = script_path.read_bytes()
    training_code_sha256 = hashlib.sha256(script_bytes).hexdigest()
    try:
        committed_script = subprocess.check_output(
            ["git", "show", "HEAD:assist/ft/train_lora.py"], cwd=ROOT)
        committed_script_sha256 = hashlib.sha256(committed_script).hexdigest()
    except Exception:
        committed_script_sha256 = None
    metadata = {"experiment_id": cfg["experiment_id"], "base_model": model_id,
                "base_model_revision": revision, "seed": seed,
                "train_rows": len(train_ds), "dev_rows": len(dev_ds), "train_metrics": result.metrics,
                "tokenization_counts": {"train": train_ds.counters, "dev": dev_ds.counters},
                "final_eval_metrics": trainer.evaluate(), "wall_seconds": time.time() - started,
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
                "best_eval_loss": trainer.state.best_metric,
                "trainer_global_step": trainer.state.global_step,
                "cuda_device": torch.cuda.get_device_name(0), "checkpoint": str(out / "adapter"),
                "training_config": cfg["training"], "lora_config": cfg["lora"],
                "git_sha": git_sha, "training_code_sha256": training_code_sha256,
                "committed_training_code_sha256": committed_script_sha256,
                "training_code_matches_committed": training_code_sha256 == committed_script_sha256,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__, "peft_version": peft.__version__,
                "target_note": "Targets are filtered base-model pseudo-labels plus a small handwritten subset."}
    (out / "training_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    (out / "training_log.json").write_text(json.dumps(trainer.state.log_history, indent=2, default=str) + "\n")
    print(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
