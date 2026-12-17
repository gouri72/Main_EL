"""CPU-only contract tests. Mock text exists only here; real inference uses smoke_local_qwen.py."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen_service as qwen
from tutor_engine import create_tutor_session, ask_question_in_session, step_tutor_next

TASK = {
    "task_id": "code_test", "domain": "coding", "difficulty": 3,
    "operations": [{"op": "execute"}],
    "prompt": "Write a Python function to implement counting sort.",
    "gold": {}, "transfer_task_id": "code_test_T",
}
VALID_L2 = "Use a counting array to store frequencies before reconstructing the sorted sequence."
VALID_L3 = "1. Find the maximum value. 2. Build an array of counting buckets. 3. Reconstruct the sequence from frequencies."
VALID_L4 = "```python\ndef counting_sort(xs):\n    return sorted(xs)\n```"


class LocalQwenTests(unittest.TestCase):
    def test_missing_weights_never_load_base(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"QWEN_LORA_ADAPTER_PATH": directory, "QWEN_ENABLE_LOCAL_LOAD": "1"}
        ), patch.object(qwen, "_LOADED_RUNTIME", None), patch.object(qwen, "_RUNTIME_LOAD_ERROR", None):
            self.assertFalse(qwen.get_model_backend_status()["live_llm_available"])
            with self.assertRaisesRegex(qwen.ModelUnavailable, "Missing adapter_config"):
                qwen.ensure_local_qwen_loaded()
            self.assertEqual(qwen.get_model_backend_status()["active_backend"], "unavailable")

    def test_manifest_checks_both_original_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            files = {"adapter_config.json": b"test config", "adapter_model.safetensors": b"test weights"}
            for name, content in files.items():
                (path / name).write_bytes(content)
            hashes = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
            manifest = path / "manifest.json"
            manifest.write_text(json.dumps({
                "experiment_id": qwen.EXPERIMENT_ID, "base_model": qwen.MODEL_ID,
                "base_model_revision": qwen.MODEL_REVISION, "adapter_files_sha256": hashes,
            }))
            with patch.object(qwen, "_MANIFEST", manifest):
                self.assertEqual(qwen.verify_adapter(path), hashes["adapter_model.safetensors"])
                (path / "adapter_model.safetensors").write_bytes(b"other weights")
                with self.assertRaisesRegex(qwen.ModelUnavailable, "SHA-256"):
                    qwen.verify_adapter(path)

    def test_real_validator_dictionary_and_retries(self):
        with patch.object(qwen, "ensure_local_qwen_loaded"), patch.object(
            qwen, "_generate_raw_qwen", side_effect=["", VALID_L2]
        ) as generate:
            hint = qwen.generate_validated_live_hint(TASK, "execute", 2)
        self.assertEqual(hint["text"], VALID_L2)
        self.assertEqual(hint["source"], "fine_tuned_qwen")
        self.assertEqual(hint["attempts"], 2)
        self.assertTrue(hint["compliance_flag"])
        self.assertFalse(hint["served_fallback"])
        self.assertEqual(generate.call_count, 2)

    def test_no_fallback_after_three_rejections_and_cap(self):
        with patch.object(qwen, "ensure_local_qwen_loaded"), patch.object(
            qwen, "_generate_raw_qwen", return_value=""
        ) as generate:
            with self.assertRaisesRegex(qwen.HintRejected, "three attempts"):
                qwen.generate_validated_live_hint(TASK, "execute", 2)
            self.assertEqual(generate.call_count, 3)
            with self.assertRaises(ValueError):
                qwen.generate_validated_live_hint(TASK, "explain", 4)
            self.assertEqual(generate.call_count, 3)

    def test_custom_science_never_invents_gold(self):
        task = {**TASK, "task_id": "custom_test", "domain": "science", "is_custom": True,
                "prompt": "What is photosynthesis?", "gold": {}, "transfer_task_id": None}
        with patch.object(qwen, "ensure_local_qwen_loaded"), patch.object(
            qwen, "_generate_raw_qwen", return_value="Photosynthesis uses light energy to convert carbon dioxide and water into sugars."
        ) as generate:
            hint = qwen.generate_validated_live_hint(task, "execute", 4)
        self.assertNotIn("Correct label:", generate.call_args.args[1])
        self.assertTrue(hint["custom_unverified"])
        self.assertFalse(hint["gold_conditioned"])

    def test_simulator_recovery_uses_live_generator_and_unaided_transfer(self):
        tasks = {}
        for n in range(8):
            tid = f"code_{n}"
            task = {**TASK, "task_id": tid, "difficulty": n % 3 + 1, "transfer_task_id": tid + "_T"}
            tasks[tid] = task
            tasks[tid + "_T"] = {**task, "task_id": tid + "_T", "transfer_task_id": None}
        task = tasks["code_2"]
        texts = {2: VALID_L2, 3: VALID_L3, 4: VALID_L4, 1: "How can counting buckets represent each input value?"}
        levels = []

        def lookup(t, op, lv):
            levels.append(lv)
            with patch.object(qwen, "_generate_raw_qwen", return_value=texts[lv]):
                return qwen.generate_validated_live_hint(t, op, lv)

        # Force failed attempts in this test only. Production invokes the real family behavior.
        for family in ("A", "B", "C"):
            levels.clear()
            with patch.object(qwen, "ensure_local_qwen_loaded"):
                sess = create_tutor_session(family, "novice", "rule_adaptive", 42, tasks, lookup, {},
                                             train_episodes=1, transfer_repeats=3)
                state = ask_question_in_session(sess, task["prompt"], task, "execute")
                with patch.object(sess["env"].learner, "attempt", return_value={
                    "success": False, "time": 30, "frustrated": False, "abandoned": False, "copied": False,
                }):
                    for _ in range(6):
                        if state["state"] != "AWAITING_SIMULATOR_STEP":
                            break
                        state = step_tutor_next(sess, state["active_event_id"])
                self.assertEqual(state["state"], "UNAIDED_TRANSFER")
                self.assertEqual(levels[-1], 4)
                self.assertEqual(levels, sorted(set(levels)))
                previous = list(levels)
                ev = state["active_event_id"]
                final = step_tutor_next(sess, ev)
                self.assertEqual(final["state"], "SESSION_COMPLETED")
                self.assertEqual(levels, previous)  # no model call at L0 transfer
                duplicate = step_tutor_next(sess, ev)
                self.assertEqual(final["active_event_id"], duplicate["active_event_id"])


if __name__ == "__main__":
    unittest.main()
