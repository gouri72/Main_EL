"""Real CPU smoke test: verified LoRA, generated student answer, grader and hint."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qwen_service import (ensure_local_qwen_loaded, generate_validated_live_hint,
                          get_model_backend_status, generate_student_attempt,
                          grade_student_attempt, HintRejected)
from assist.validator import load_tasks


if __name__ == "__main__":
    start = time.monotonic()
    ensure_local_qwen_loaded()
    print(f"Model loaded in {time.monotonic() - start:.2f}s", flush=True)
    task = load_tasks()["code_001"]
    hint = generate_validated_live_hint(task, "execute", 2)
    print(json.dumps({"model": get_model_backend_status(), "hint": hint}, indent=2), flush=True)
    custom = {"task_id": "smoke_bubble_sort", "domain": "coding", "is_custom": True,
              "prompt": "Explain how bubble sort works.", "gold": {}}
    started = time.monotonic()
    attempt = generate_student_attempt(custom, "explain", 0, None, "advanced", "A", True)
    print(json.dumps({"student_attempt": attempt, "generation_seconds": round(time.monotonic() - started, 2)}, indent=2), flush=True)
    print(json.dumps({"student_grade": grade_student_attempt(custom, "explain", attempt)}, indent=2), flush=True)
    selection = {**custom, "task_id": "smoke_selection_sort", "prompt": "What is selection sort?"}
    bubble_answer = "Compare adjacent elements, swap out-of-order pairs, and repeat passes until sorted."
    selection_answer = "Repeatedly find the smallest element in the unsorted part and swap it with the first unsorted element."
    examples = [
        (custom, bubble_answer, True),
        (selection, bubble_answer, False),
        (selection, selection_answer, True),
        (custom, selection_answer, False),
        (custom, "Pick a random element and permanently delete it from the array.", False),
    ]
    for question, answer, expected in examples:
        try:
            grade = grade_student_attempt(question, "explain", answer)
        except HintRejected as exc:
            raise SystemExit(f"Grader smoke check inconclusive: {exc}")
        print(json.dumps({"question": question["prompt"], "answer": answer, "expected": expected, "grade": grade}, indent=2), flush=True)
        if grade["success"] != expected:
            raise SystemExit("Grader smoke check disagreed with the known example; do not present it as verified.")
