"""Explicit real CPU inference smoke test; never uses the recorded hint bank."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qwen_service import ensure_local_qwen_loaded, generate_validated_live_hint, get_model_backend_status
from assist.validator import load_tasks

if __name__ == "__main__":
    ensure_local_qwen_loaded()
    task = load_tasks()["code_001"]
    hint = generate_validated_live_hint(task, "execute", 2)
    print(json.dumps({"model": get_model_backend_status(), "hint": hint}, indent=2))
