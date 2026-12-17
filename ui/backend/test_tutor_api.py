"""Integration and RNG-equivalence tests for the HumanFirst-Route Interactive Tutor API."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parents[1]
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import main
from data.loader import draw_session
from rl.configured_env import ConfiguredEnv
from rl.registry import reward_for
import numpy as np


client = TestClient(main.app)


def test_health_and_scenarios_loaded():
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["tasks_loaded"] == 600
    assert h["execution_modes"]["live_llm_available"] is False

    sc = client.get("/api/tutor/scenarios").json()
    assert len(sc["scenarios"]) >= 24
    assert "rule_adaptive" in sc["recorded_benchmark_policies"]


def test_roleplay_human_first_wait_and_no_duplicate_step():
    # Start roleplay on Family A, novice, fixed_human_first (always HUMAN_FIRST then max cap)
    st = client.post("/api/tutor/start", json={
        "family": "A", "profile": "novice", "policy": "fixed_human_first",
        "mode": "roleplay", "seed": 42, "session_length": 4,
    }).json()
    assert st["state"] == "AWAITING_QUESTION"

    # Ask real dataset question
    ask = client.post("/api/tutor/ask", json={
        "session_id": st["session_id"],
        "question_text": "Can you help me implement counting sort?",
    }).json()
    assert ask["question_accepted"] is True
    assert ask["question_mode"] == "MODE_A_DATASET_REPLAY"
    ts = ask["tutor_state"]
    assert ts["state"] == "AWAITING_INDEPENDENT_ATTEMPT"
    assert ts["waiting_for_student_answer"] is False

    # First Next Step activates student answer composer and waits
    n1 = client.post("/api/tutor/next", json={"session_id": st["session_id"]}).json()
    assert n1["waiting_for_student_answer"] is True
    assert n1["next_step_disabled"] is True
    msg_count_before = len(n1["messages"])

    # Duplicate Next Step without answer must not advance state or duplicate messages
    n_dup = client.post("/api/tutor/next", json={"session_id": st["session_id"]}).json()
    assert n_dup["waiting_for_student_answer"] is True
    assert len(n_dup["messages"]) == msg_count_before

    # Submit failed independent attempt -> tutor delivers conditional hint
    n2 = client.post("/api/tutor/next", json={
        "session_id": st["session_id"],
        "student_answer": "I tried comparing pairs only.",
        "self_outcome": "failed",
    }).json()
    assert n2["state"] == "AWAITING_ASSISTED_ATTEMPT"
    assert n2["waiting_for_student_answer"] is False
    assert n2["snapshots"][n2["active_event_id"]]["decision"]["actual_level"] <= 4

    # Historical snapshot inspection stays consistent
    first_ev_id = n2["messages"][1]["event_id"]
    assert first_ev_id in n2["snapshots"]


def test_roleplay_human_first_independent_success_skips_hint():
    st = client.post("/api/tutor/start", json={
        "family": "A", "profile": "advanced", "policy": "fixed_human_first",
        "mode": "roleplay", "seed": 42, "session_length": 4, "task_id": "code_001", "operation": "execute",
    }).json()
    # Activate composer then mark solved
    client.post("/api/tutor/next", json={"session_id": st["session_id"]})
    done = client.post("/api/tutor/next", json={
        "session_id": st["session_id"],
        "student_answer": "def counting_sort(arr): ...",
        "self_outcome": "succeeded",
    }).json()
    assert done["state"] == "TASK_COMPLETED"
    snap = done["snapshots"][done["active_event_id"]]
    assert snap["decision"]["actual_level"] == 0
    assert snap["knowledge"]["coding_after"] > snap["knowledge"]["coding_before"]


def test_ai_first_and_operation_caps_enforced():
    # Explain operation caps Always Full at L2 (never L4)
    st = client.post("/api/tutor/start", json={
        "family": "A", "profile": "novice", "policy": "always_full",
        "mode": "auto", "seed": 42, "session_length": 4, "task_id": "sci_001", "operation": "explain",
    }).json()
    assert st["state"] == "AWAITING_ASSISTED_ATTEMPT"
    snap = st["snapshots"][st["active_event_id"]]
    assert snap["decision"]["route"] == "AI_FIRST"
    assert snap["decision"]["capped_level"] == 2
    assert snap["decision"]["actual_level"] == 2
    assert st["ladder_status"][3]["locked"] is True
    assert st["ladder_status"][4]["locked"] is True


def test_custom_question_rejected_honestly_when_live_llm_off():
    st = client.post("/api/tutor/start", json={
        "family": "A", "profile": "novice", "policy": "rule_adaptive",
        "mode": "roleplay", "seed": 42, "session_length": 4,
    }).json()
    res = client.post("/api/tutor/ask", json={
        "session_id": st["session_id"],
        "question_text": "How does mitochondrial ATP synthase spin rotor subunits?",
        "domain": "science",
    }).json()
    assert res["question_accepted"] is False
    assert res["question_mode"] == "MODE_B_CUSTOM_QUESTION"
    assert len(res["suggested_tasks"]) >= 1


def test_auto_simulator_rng_equivalence_with_configured_env():
    # Run Automated Tutor full 4-task session with always_none & compare directly to ConfiguredEnv
    st = client.post("/api/tutor/start", json={
        "family": "A", "profile": "novice", "policy": "always_none",
        "mode": "auto", "seed": 42, "session_length": 4,
    }).json()
    # Ask task 1 identically to draw_session(pool, np.random.default_rng(42), n=4)[0]
    rng = np.random.default_rng(42)
    seq = draw_session(main.BASE_POOL, rng, n=4)
    env = ConfiguredEnv(seq, reward=reward_for({"policy": {"name": "always_none"}}), transfer_repeats=20, profile="novice", family="A", seed=42, all_tasks=main.ALL_TASKS)
    env.reset()
    ref_rewards = []
    for _ in range(4):
        _, r, _, _ = env.step(0)
        ref_rewards.append(round(float(r), 4))

    client.post("/api/tutor/ask", json={"session_id": st["session_id"], "question_text": seq[0]["prompt"], "task_id": seq[0]["task_id"]})
    cur = client.get("/api/health").json()
    state_now = st["state"]
    sess_id = st["session_id"]
    while True:
        cur = client.post("/api/tutor/next", json={"session_id": sess_id}).json()
        if cur["state"] == "SESSION_COMPLETED":
            break
    assert round(cur["cumulative_reward"], 4) == round(sum(ref_rewards), 4)
    assert cur["post_transfer"] == round(float(env._evaluate_transfer()) * 100.0, 2)


def test_family_dynamics_and_benchmarks_endpoints():
    # Verify Family A suffers transfer damage under always_full while Family B does not
    st_a = client.post("/api/tutor/start", json={
        "family": "A", "profile": "novice", "policy": "always_full",
        "mode": "auto", "seed": 42, "session_length": 4, "task_id": "code_001", "operation": "execute", "compare_families": True,
    }).json()
    assert st_a["family_comparison"]["A"]["final_transfer_damage"] > 0.0
    assert st_a["family_comparison"]["B"]["final_transfer_damage"] == 0.0

    # Verify full benchmark payload + refresh
    bm = client.get("/api/benchmarks?refresh=true").json()
    assert len(bm["policies"]) == 7
    assert bm["hint_generation"]["final_sources"]["qwen"] == 3978
    assert bm["independent_gold_hidden"]["summary"]["science"]["lora"]["accuracy"] > 0.47
    assert len(bm["extended"]["cross_family_detailed"]) == 12
    assert len(bm["extended"]["experiment_logs"]) >= 10
