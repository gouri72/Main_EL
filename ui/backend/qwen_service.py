"""Genuine Qwen/Qwen3-0.6B + qwen3_06b_lora_v2 adapter integration and outcome presentation helper.

Respects research-integrity rules strictly:
- Uses MODEL_ID = Qwen/Qwen3-0.6B, MODEL_REVISION = c1899de289a04d12100db370d81485cdf75e47ca.
- Uses assist/prompts.py (v8), assist/generate_hints.clean, assist/validator.validate, and assist/fallback.fallback_text.
- Reports the exact active backend honestly ('fine_tuned_qwen' | 'base_qwen' | 'recorded_hint_bank').
- Never fabricates simulated human data or substitutes unrelated cached hints for custom topics.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from assist.fallback import fallback_text
from assist.generate_hints import MODEL_ID, MODEL_REVISION, clean as clean_hint_text, tok_limit
from assist.prompts import PROMPT_VERSION, SYSTEM, build_user_prompt, feedback_text
from assist.validator import validate as validate_hint

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V2_ADAPTER_DIR = (
    REPO_ROOT / "results" / "qwen3_06b_lora_v2" / "final_run_20261204" / "training" / "adapter"
)
EXPERIMENT_ID = "qwen3_06b_lora_v2"

_MODEL_LOCK = threading.Lock()
_LOADED_RUNTIME: Optional[Dict[str, Any]] = None
_RUNTIME_LOAD_ATTEMPTED = False
_RUNTIME_LOAD_ERROR: Optional[str] = None


def _adapter_path() -> Optional[Path]:
    env_path = os.environ.get("QWEN_LORA_ADAPTER_PATH", "").strip()
    candidates = [Path(env_path)] if env_path else [DEFAULT_V2_ADAPTER_DIR]
    for p in candidates:
        if p.exists() and (p / "adapter_config.json").exists():
            return p
    return None


def _endpoint_url() -> Optional[str]:
    val = os.environ.get("QWEN_INFERENCE_ENDPOINT", "").strip()
    return val or None


def get_model_backend_status() -> Dict[str, Any]:
    """Return honest active Qwen backend status without triggering unwanted startup downloads."""
    endpoint = _endpoint_url()
    adapter = _adapter_path()
    endpoint_mode = os.environ.get("QWEN_ENDPOINT_BACKEND_TYPE", "fine_tuned_qwen").strip().lower()
    local_load_enabled = os.environ.get("QWEN_ENABLE_LOCAL_LOAD", "0").strip() in {"1", "true", "yes"}

    if endpoint:
        active = "base_qwen" if endpoint_mode == "base_qwen" else "fine_tuned_qwen"
        return {
            "active_backend": active,
            "label": "Base Qwen" if active == "base_qwen" else "Fine-tuned Qwen",
            "live_llm_available": True,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "experiment_id": EXPERIMENT_ID,
            "prompt_version": PROMPT_VERSION,
            "adapter_present": bool(adapter or active == "fine_tuned_qwen"),
            "adapter_path": str(adapter) if adapter else None,
            "endpoint_configured": True,
            "local_load_enabled": local_load_enabled,
            "load_error": None,
        }

    if adapter and local_load_enabled:
        return {
            "active_backend": "fine_tuned_qwen",
            "label": "Fine-tuned Qwen",
            "live_llm_available": True,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "experiment_id": EXPERIMENT_ID,
            "prompt_version": PROMPT_VERSION,
            "adapter_present": True,
            "adapter_path": str(adapter),
            "endpoint_configured": False,
            "local_load_enabled": True,
            "load_error": _RUNTIME_LOAD_ERROR,
        }

    if local_load_enabled:
        return {
            "active_backend": "base_qwen",
            "label": "Base Qwen",
            "live_llm_available": True,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "experiment_id": EXPERIMENT_ID,
            "prompt_version": PROMPT_VERSION,
            "adapter_present": bool(adapter),
            "adapter_path": str(adapter) if adapter else None,
            "endpoint_configured": False,
            "local_load_enabled": True,
            "load_error": _RUNTIME_LOAD_ERROR,
        }

    return {
        "active_backend": "recorded_hint_bank",
        "label": "Recorded hint bank",
        "live_llm_available": False,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "experiment_id": EXPERIMENT_ID,
        "prompt_version": PROMPT_VERSION,
        "adapter_present": bool(adapter),
        "adapter_path": str(adapter) if adapter else None,
        "endpoint_configured": False,
        "local_load_enabled": False,
        "load_error": _RUNTIME_LOAD_ERROR,
    }


def _call_remote_qwen(system: str, user: str, max_new_tokens: int, temperature: float) -> str:
    endpoint = _endpoint_url()
    if not endpoint:
        raise RuntimeError("QWEN_INFERENCE_ENDPOINT is not configured.")
    payload = json.dumps({
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "experiment_id": EXPERIMENT_ID,
        "prompt_version": PROMPT_VERSION,
        "system": system,
        "prompt": user,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(max(temperature, 0.01)),
        "top_p": 0.9,
        "enable_thinking": False,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("QWEN_INFERENCE_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    timeout = float(os.environ.get("QWEN_ENDPOINT_TIMEOUT", "25"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data.get("text") or data.get("generated_text")
    if not text and isinstance(data.get("choices"), list) and data["choices"]:
        ch = data["choices"][0]
        text = (ch.get("message") or {}).get("content") or ch.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Remote Qwen endpoint returned an empty response.")
    return text.strip()


def _ensure_local_qwen_loaded() -> Dict[str, Any]:
    global _LOADED_RUNTIME, _RUNTIME_LOAD_ATTEMPTED, _RUNTIME_LOAD_ERROR
    if _LOADED_RUNTIME is not None:
        return _LOADED_RUNTIME
    with _MODEL_LOCK:
        if _LOADED_RUNTIME is not None:
            return _LOADED_RUNTIME
        _RUNTIME_LOAD_ATTEMPTED = True
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            adapter = _adapter_path()
            tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                torch_dtype=torch.float32,
                device_map="cpu",
            )
            backend_kind = "base_qwen"
            if adapter is not None:
                try:
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(model, str(adapter))
                    backend_kind = "fine_tuned_qwen"
                except ImportError as exc:
                    _RUNTIME_LOAD_ERROR = f"peft unavailable for LoRA adapter; running Base Qwen ({exc})"
            model.eval()
            _LOADED_RUNTIME = {"torch": torch, "tok": tok, "model": model, "backend": backend_kind}
            return _LOADED_RUNTIME
        except Exception as exc:
            _RUNTIME_LOAD_ERROR = str(exc)
            raise


def _generate_raw_qwen(system: str, user: str, max_new_tokens: int, temperature: float, seed: int = 42) -> str:
    if _endpoint_url():
        return _call_remote_qwen(system, user, max_new_tokens=max_new_tokens, temperature=temperature)
    if os.environ.get("QWEN_ENABLE_LOCAL_LOAD", "0").strip() in {"1", "true", "yes"}:
        rt = _ensure_local_qwen_loaded()
        torch = rt["torch"]
        tok = rt["tok"]
        model = rt["model"]
        torch.manual_seed(seed)
        prompt_str = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok([prompt_str], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=max(float(temperature), 0.01),
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
            )
        n = ids.input_ids.shape[1]
        return tok.decode(out[0][n:], skip_special_tokens=True).strip()
    raise RuntimeError("No live Qwen inference backend is configured or enabled.")


def generate_validated_live_hint(
    task: Dict[str, Any],
    op: str,
    level: int,
    solution: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate and validate a hint using assist/prompts.py v8, retry feedback, and fallback."""
    status = get_model_backend_status()
    if not status["live_llm_available"]:
        raise RuntimeError("Live Qwen backend is disabled.")

    dom = task.get("domain", "coding")
    max_toks = tok_limit(level, dom) if level in {1, 2, 3, 4} else 80
    feedback = ""
    temps = [0.3, 0.6, 0.9]
    last_reasons: List[str] = []
    last_leak_why: List[str] = []

    for attempt_idx, temp in enumerate(temps):
        user_prompt = build_user_prompt(task, op, level, solution=solution, feedback=feedback)
        raw_text = _generate_raw_qwen(
            SYSTEM,
            user_prompt,
            max_new_tokens=max_toks,
            temperature=temp,
            seed=seed + attempt_idx,
        )
        cleaned = clean_hint_text(raw_text)
        compliance_ok, leak_flag, reasons, leak_why = validate_hint(task, op, level, cleaned, solution=solution)
        last_reasons = list(reasons)
        last_leak_why = list(leak_why)
        if compliance_ok and not leak_flag:
            return {
                "fetched": True,
                "task_id": task.get("task_id", "custom"),
                "op": op,
                "level": level,
                "source": status["active_backend"],
                "text": cleaned,
                "compliant": True,
                "compliance_flag": True,
                "leakage_flag": False,
                "reasons": [],
                "leak_why": [],
                "cached_latency_ms": 0,
            }
        feedback = feedback_text(reasons)

    # All 3 attempts failed validation -> deterministic validator fallback from assist/fallback.py
    fb_text = fallback_text(task, op, level)
    return {
        "fetched": True,
        "task_id": task.get("task_id", "custom"),
        "op": op,
        "level": level,
        "source": "fallback",
        "text": fb_text,
        "compliant": False,
        "compliance_flag": False,
        "leakage_flag": bool(last_leak_why),
        "reasons": last_reasons,
        "leak_why": last_leak_why,
        "cached_latency_ms": 0,
    }


def _extract_subject_phrase(task: Dict[str, Any]) -> str:
    """Pull a concise readable phrase from the task prompt without revealing solution code or verdict."""
    dom = task.get("domain", "coding")
    prompt = (task.get("prompt") or "").strip()
    if dom == "science":
        claim = prompt.split("\n\n", 1)[0].strip()
        claim = re.sub(r"^Claim:\s*", "", claim, flags=re.I)
        return claim[:130].rstrip(".")
    first_line = prompt.splitlines()[0] if prompt else "this coding problem"
    first_line = re.sub(r"^Write a(?: python)? function to\s+", "", first_line, flags=re.I)
    return first_line[:110].rstrip(".")


def verbalize_simulator_outcome(
    task: Dict[str, Any],
    op: str,
    level: int,
    outcome: Dict[str, Any],
    profile: str,
    family: str,
    solution: Optional[str] = None,
) -> Dict[str, Any]:
    """Presentation-layer translation of modeled simulator outcome into coherent student dialogue.

    Never alters `success`, `frustrated`, `abandoned`, or `copied` from sim/base.py.
    Explicitly tagged as simulated dialogue, not recorded human-participant data.
    """
    success = bool(outcome.get("success"))
    frustrated = bool(outcome.get("frustrated"))
    abandoned = bool(outcome.get("abandoned"))
    copied = bool(outcome.get("copied"))
    dom = task.get("domain", "coding")
    subj = _extract_subject_phrase(task)

    if abandoned:
        text = (
            f"Simulated Student ({profile}, Family {family}): I'm stuck and frustrated on \"{subj}\"—I can't finish this attempt right now."
        )
        return {"text": text, "dialogue_source": "simulator_outcome_presentation"}

    if dom == "coding":
        if not success:
            if level == 0:
                text = (
                    f"Simulated Student: For \"{subj}\", I started with a quick guess checking elements against each other, "
                    "but I missed the required constraint and my test cases fail."
                )
            elif level == 1:
                text = (
                    f"Simulated Student: I tried following that reflective question for \"{subj}\", "
                    "yet I'm still unsure how to organize the key step cleanly."
                )
            elif level == 2:
                text = (
                    f"Simulated Student: I understand the general idea behind {op.replace('_', ' ')} for \"{subj}\", "
                    "but I haven't translated it into working logic yet."
                )
            elif level == 3:
                text = (
                    f"Simulated Student: I followed the scaffold steps, "
                    "but I tripped on the remaining step and failed the check."
                )
            else:
                text = (
                    f"Simulated Student: Even after seeing the full worked example, I still struggled to complete the check cleanly."
                )
            if frustrated:
                text += " (Showing frustration after failing with minimal help.)"
        else:
            if copied or level == 4:
                text = (
                    f"Simulated Student: Using the complete solution provided, I can produce the working implementation for \"{subj}\"."
                )
            elif level == 0:
                text = (
                    f"Simulated Student: I worked out the full solution for \"{subj}\" on my own and passed the verification check."
                )
            elif level == 1:
                text = (
                    f"Simulated Student: That reflective cue helped me spot the key invariant for \"{subj}\", so I completed the step successfully."
                )
            elif level == 2:
                text = (
                    f"Simulated Student: Applying the conceptual hint for \"{subj}\", I structured the logic properly and solved it."
                )
            else:
                text = (
                    f"Simulated Student: I completed the missing piece in the step-by-step scaffold for \"{subj}\" and verified the result."
                )
    else:
        if not success:
            if level == 0:
                text = (
                    f"Simulated Student: Looking at \"{subj}\", I made an initial guess about the claim without pinning down the exact evidence relation yet."
                )
            elif level <= 2:
                text = (
                    f"Simulated Student: I tried examining the claim variables for \"{subj}\", "
                    "but I'm still uncertain which part of the abstract settles whether it holds."
                )
            else:
                text = (
                    f"Simulated Student: I checked the claim terms carefully, yet I misread the supporting evidence link."
                )
            if frustrated:
                text += " (Showing frustration after an unsuccessful low-help attempt.)"
        else:
            if copied or level == 4:
                text = (
                    f"Simulated Student: Following the full label and evidence explanation, I recorded the matching claim verdict."
                )
            elif level == 0:
                text = (
                    f"Simulated Student: I checked the abstract evidence against \"{subj}\" independently and reached the right verdict."
                )
            elif level <= 2:
                text = (
                    f"Simulated Student: Focusing on the key relationship you highlighted, I compared it with the abstract and verified the claim."
                )
            else:
                text = (
                    f"Simulated Student: Walking through the guided verification steps let me connect the abstract evidence to the claim."
                )

    return {"text": text, "dialogue_source": "simulator_outcome_presentation"}
