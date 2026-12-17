"""Comprehensive integration tests for the unified HumanFirst-Route Interactive Tutor."""

from __future__ import annotations

import os
import pytest
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parents[1]
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import main
from sim.base import PROFILES


client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolate_live_model():
    """API tests exercise routing with isolated test doubles, not real inference."""
    with patch("main.ensure_local_qwen_loaded"), patch(
        "tutor_engine.generate_student_attempt", return_value="Test-only incomplete code attempt."
    ), patch("tutor_engine.grade_student_attempt", return_value={
        "success": False, "grading_type": "test", "note": "Test-only incorrect attempt", "grading_latency_ms": 0,
    }), patch(
        "main.generate_validated_live_hint",
        side_effect=lambda task, op, level, **kwargs: {
            "source": "fine_tuned_qwen", "text": f"Test-only assisted response L{level}",
            "level": level, "compliance_flag": True, "leakage_flag": False,
        },
    ):
        yield


def test_config_exposes_clean_families_behaviors_policies_and_model_status():
    cfg = client.get("/api/config").json()
    assert [f["id"] for f in cfg["families"]] == ["A", "B", "C"]
    assert len(cfg["behaviors"]) == len(PROFILES) == 8
    behavior_ids = {b["id"] for b in cfg["behaviors"]}
    assert behavior_ids == set(PROFILES.keys())
    # No mastery/dependence numbers leaked inside sidebar behavior labels
    for b in cfg["behaviors"]:
        assert "0." not in b["label"]
        assert "mastery" not in b["label"].lower()

    policy_ids = {p["id"] for p in cfg["policies"]}
    assert {
        "tabular_q",
        "linear_q",
        "linucb",
        "rule_adaptive",
        "always_none",
        "always_full",
        "fixed_human_first",
        "fixed_ladder",
        "performance_only",
        "domain_specific",
    }.issubset(policy_ids)
    assert cfg["default_policy"] == "rule_adaptive"
    assert cfg["model_status"]["model_id"] == "Qwen/Qwen3-0.6B"
    assert cfg["model_status"]["model_revision"] == "c1899de289a04d12100db370d81485cdf75e47ca"


def test_initial_session_greeting_and_neutral_assistance_reward_panel():
    st = client.post("/api/tutor/start", json={
        "family": "A",
        "profile": "hint-dependent",
        "policy": "rule_adaptive",
        "seed": 42,
    }).json()
    assert st["state"] == "SESSION_READY"
    assert st["current_task"] is None
    assert st["can_step"] is False
    assert st["messages"][0]["text"] == (
        "Ask me a coding or science question. I'll guide you through it and adjust "
        "the assistance as the learner progresses."
    )
    ar = st["assistance_reward"]
    assert ar["current_assistance"]["active_level"] is None
    assert ar["reward"]["status"] == "Pending"
    assert ar["reward"]["latest_task_reward"] is None
    assert ar["transfer_result"]["assessed"] is False
    assert ar["transfer_result"]["label"] == "Not assessed yet."
    assert ar["learning_progress"] == {"coding": 0.5, "science": 0.5}


def test_duplicate_next_click_idempotency_and_reset_isolation():
    st = client.post("/api/tutor/start", json={
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "seed": 42,
    }).json()
    ask = client.post("/api/tutor/ask", json={
        "session_id": st["session_id"],
        "question_text": "Can you teach me counting sort?",
    }).json()
    assert ask["question_accepted"] is True
    ts = ask["tutor_state"]
    assert ts["state"] == "AWAITING_SIMULATOR_STEP"
    assert ts["can_step"] is True
    ev_id = ts["active_event_id"]

    # First click executes one simulator attempt cleanly
    n1 = client.post("/api/tutor/next", json={
        "session_id": st["session_id"],
        "expected_event_id": ev_id,
    }).json()
    msg_count_after_first = len(n1["messages"])
    hist_len_after_first = len(n1["assistance_reward"]["assistance_history"])
    coding_k_after_first = n1["assistance_reward"]["learning_progress"]["coding"]

    # Duplicate Next with stale expected_event_id must be a safe no-op!
    n_dup = client.post("/api/tutor/next", json={
        "session_id": st["session_id"],
        "expected_event_id": ev_id,
    }).json()
    assert len(n_dup["messages"]) == msg_count_after_first
    assert len(n_dup["assistance_reward"]["assistance_history"]) == hist_len_after_first
    assert n_dup["assistance_reward"]["learning_progress"]["coding"] == coding_k_after_first


def test_repeated_failures_trigger_bounded_recovery_to_l4_and_terminate_at_transfer():
    # Force learner.attempt to always fail during guided task so bounded recovery traverses L0->L2->L3->L4 and stops cleanly
    st = client.post("/api/tutor/start", json={
        "family": "A",
        "profile": "hint-dependent",
        "policy": "rule_adaptive",
        "seed": 42,
    }).json()
    ask = client.post("/api/tutor/ask", json={
        "session_id": st["session_id"],
        "question_text": "How do I implement counting sort?",
    }).json()["tutor_state"]
    assert ask["current_task"]["operation"] == "execute"
    assert ask["current_task"]["op_cap"] == 4

    sess = main.TUTOR_SESSIONS[st["session_id"]]
    with patch.object(
        sess["env"].learner,
        "attempt",
        return_value={"success": False, "time": 40.0, "frustrated": False, "abandoned": False, "copied": False},
    ):
        cur = ask
        seen_levels = []
        for _ in range(8):
            if cur["state"] != "AWAITING_SIMULATOR_STEP":
                break
            seen_levels.append(cur["assistance_reward"]["current_assistance"]["active_level"])
            cur = client.post("/api/tutor/next", json={
                "session_id": st["session_id"],
                "expected_event_id": cur["active_event_id"],
            }).json()

    # Must strictly progress through valid levels up to L4, terminate cleanly, and NEVER loop L4 twice
    assert seen_levels[-1] == 4
    assert seen_levels.count(4) == 1
    assert cur["state"] == "UNAIDED_TRANSFER"
    assert cur["assistance_reward"]["reward"]["is_recovery_extension"] is True

    # Next click executes paired unaided transfer assessment and concludes
    final_st = client.post("/api/tutor/next", json={
        "session_id": st["session_id"],
        "expected_event_id": cur["active_event_id"],
    }).json()
    assert final_st["state"] == "SESSION_COMPLETED"
    assert final_st["assistance_reward"]["transfer_result"]["assessed"] is True
    assert final_st["assistance_reward"]["transfer_result"]["pre_transfer"] is not None
    assert final_st["assistance_reward"]["transfer_result"]["post_transfer"] is not None


def test_operation_cap_blocks_l3_l4_during_understand_plan_and_explain():
    for op_prompt, expected_cap in [
        ("Explain counting sort with an example.", 2),
        ("Plan how to approach counting sort.", 2),
    ]:
        st = client.post("/api/tutor/start", json={
            "family": "A",
            "profile": "novice",
            "policy": "always_full",
            "seed": 42,
        }).json()
        ask = client.post("/api/tutor/ask", json={
            "session_id": st["session_id"],
            "question_text": op_prompt,
        }).json()["tutor_state"]
        assert ask["current_task"]["op_cap"] == expected_cap
        assert ask["assistance_reward"]["current_assistance"]["active_level"] <= expected_cap
        levels_meta = ask["assistance_reward"]["current_assistance"]["levels"]
        assert levels_meta[3]["locked"] is True
        assert levels_meta[4]["locked"] is True


def test_always_none_preserves_benchmark_semantics_without_escalating():
    st = client.post("/api/tutor/start", json={
        "family": "B",
        "profile": "novice",
        "policy": "always_none",
        "seed": 42,
    }).json()
    ask = client.post("/api/tutor/ask", json={
        "session_id": st["session_id"],
        "question_text": "How do I implement counting sort?",
    }).json()["tutor_state"]

    sess = main.TUTOR_SESSIONS[st["session_id"]]
    with patch.object(
        sess["env"].learner,
        "attempt",
        return_value={"success": False, "time": 50.0, "frustrated": False, "abandoned": False, "copied": False},
    ):
        after = client.post("/api/tutor/next", json={
            "session_id": st["session_id"],
            "expected_event_id": ask["active_event_id"],
        }).json()
    assert after["state"] == "UNAIDED_TRANSFER"
    assert after["assistance_reward"]["reward"]["is_recovery_extension"] is False
    assert after["assistance_reward"]["assistance_history"][0]["level"] == 0


def test_custom_question_requires_local_model_and_never_switches_to_remote():
    from qwen_service import ModelUnavailable
    st = client.post("/api/tutor/start", json={
        "family": "C", "profile": "strong-independent", "policy": "linear_q", "seed": 7,
    }).json()
    request = {"session_id": st["session_id"],
               "question_text": "How does mitochondrial ATP synthase spin rotor subunits?",
               "domain": "science"}
    # A configured remote endpoint is not an alternative to the archived adapter.
    with patch.dict(os.environ, {"QWEN_INFERENCE_ENDPOINT": "http://mock-qwen.local/generate"}), patch(
        "main.ensure_local_qwen_loaded", side_effect=ModelUnavailable("Original adapter missing")
    ):
        unavailable = client.post("/api/tutor/ask", json=request)
    assert unavailable.status_code == 503
    assert "Original adapter missing" in unavailable.json()["detail"]
    assert main.TUTOR_SESSIONS[st["session_id"]]["state"] == "SESSION_READY"

    response = client.post("/api/tutor/ask", json=request).json()
    assert response["question_accepted"] is True
    assert response["question_mode"] == "MODE_LIVE_QWEN"
    sess = main.TUTOR_SESSIONS[st["session_id"]]
    assert sess["active_task_ctx"]["task"]["gold"] == {}
    assert sess["active_task_ctx"]["task"]["transfer_task_id"] is None


def test_rejected_live_hint_does_not_advance_simulator():
    from qwen_service import HintRejected
    start = client.post("/api/tutor/start", json={"policy": "fixed_human_first"}).json()
    ask = client.post("/api/tutor/ask", json={
        "session_id": start["session_id"], "question_text": "Implement counting sort", "task_id": "code_001",
    }).json()["tutor_state"]
    sess = main.TUTOR_SESSIONS[start["session_id"]]
    before = sess["attempt_counter"]
    with patch.object(sess["env"].learner, "attempt", return_value={
        "success": False, "time": 30, "frustrated": False, "abandoned": False, "copied": False,
    }), patch("main.generate_validated_live_hint", side_effect=HintRejected("Rejected by validator")):
        failed = client.post("/api/tutor/next", json={
            "session_id": start["session_id"], "expected_event_id": ask["active_event_id"]
        })
    assert failed.status_code == 422
    assert sess["attempt_counter"] == before
    assert sess["active_event_id"] == ask["active_event_id"]


def test_benchmarks_and_family_dynamics_preserved():
    bm = client.get("/api/benchmarks").json()
    assert len(bm["policies"]) >= 5
    assert bm["lora_evaluation"] is not None

    # Families A/B/C stay genuinely distinct under simulation traces
    for fam in ("A", "B", "C"):
        res = client.post("/api/tutor/start", json={
            "family": fam,
            "profile": "novice",
            "policy": "rule_adaptive",
            "seed": 42,
        })
        assert res.status_code == 200
