"""FastAPI wrapper exposing HumanFirst-Route simulator, RL router, cached hints, and benchmark summaries."""

from __future__ import annotations

import copy
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.compare import METRICS as COMPARE_METRICS, mean_ci, per_seed
from assist.validator import validate as validate_hint
from data.loader import draw_session, load_tasks, session_pool, transfer_of
from rl.baselines import AlwaysFullPolicy
from rl.configured_env import ConfiguredEnv, OP_PENALTY
from rl.registry import make_policy, reward_for
from sim.base import OPERATION_LEVEL_CAPS, PROFILES, VALID_OPERATIONS

PROFILE_DESCRIPTIONS: Dict[str, str] = {
    "novice": "Low initial mastery (25%) and low dependence (25%); builds skills from guided attempts.",
    "intermediate": "Balanced baseline mastery (50%) with moderate dependence (30%).",
    "advanced": "High baseline mastery (80%) and low dependence (10%); thrives unaided.",
    "hint-dependent": "Moderate mastery (45%) with high dependence (85%); vulnerable to over-scaffolding.",
    "help-avoidant": "Moderate mastery (50%) and low dependence (10%); resists unnecessary intervention.",
    "frustration-prone": "Lower mastery (40%) with risk of frustration and 15% abandonment on unaided failure.",
    "answer-copying": "Moderate mastery (45%) with very high dependence (90%); copies Level-4 solutions.",
    "strong-independent": "Very high mastery (85%) and minimal dependence (5%); strong independent transfer.",
}

FAMILY_DESCRIPTIONS: Dict[str, str] = {
    "A": "Over-Reliance Harm: Level 3-4 assistance erodes later unaided transfer; low-level wins build mastery.",
    "B": "Transfer-Neutral Telling: High assistance costs time without directly penalizing post-transfer probability.",
    "C": "Forgetting Dynamics: Mastery decays between attempts (0.985x) and recovers (+4.5% gap) with successful practice.",
}

POLICY_CATALOG: List[Dict[str, Any]] = [
    {"id": "linear_q", "name": "Linear Q-Learning", "kind": "RL", "description": "9-feature normalized linear Q-function generalizing across observable states."},
    {"id": "tabular_q", "name": "Tabular Q-Learning", "kind": "RL", "description": "Discrete 8-tuple state table with operation-capped action masking."},
    {"id": "linucb", "name": "LinUCB", "kind": "RL", "description": "Contextual upper-confidence bandit over normalized state features."},
    {"id": "domain_specific", "name": "Domain-Specific Q", "kind": "RL", "description": "Independent tabular Q-tables for coding and science."},
    {"id": "performance_only", "name": "Performance-Only RL", "kind": "Ablation", "description": "Tabular Q optimizing immediate progress only (no transfer or takeover terms)."},
    {"id": "rule_adaptive", "name": "Rule Adaptive", "kind": "Baseline", "description": "Heuristic escalation based on attempts, difficulty, frustration, and knowledge."},
    {"id": "always_full", "name": "Always Full (AI_FIRST)", "kind": "Baseline", "description": "Immediately grants Level 4 assistance (capped by operation)."},
    {"id": "fixed_human_first", "name": "Fixed Human-First", "kind": "Baseline", "description": "Requires unaided attempt first, then grants max capped assistance on failure."},
    {"id": "fixed_ladder", "name": "Fixed Ladder", "kind": "Baseline", "description": "Escalates assistance level progressively with attempt count under HUMAN_FIRST."},
    {"id": "always_none", "name": "Always None", "kind": "Baseline", "description": "Strictly unaided practice across all tasks and operations."},
]

LEARNABLE_POLICIES = {"linear_q", "tabular_q", "linucb", "domain_specific", "performance_only"}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


ALL_TASKS = load_tasks(REPO_ROOT / "data" / "tasks.jsonl")
BASE_POOL = session_pool(ALL_TASKS)

SOLUTIONS_BY_TASK: Dict[str, str] = {
    row["task_id"]: row["solution"]
    for row in _load_jsonl(REPO_ROOT / "data" / "solutions.jsonl")
}

HINTS_BY_KEY: Dict[tuple, Dict[str, Any]] = {}
for row in _load_jsonl(REPO_ROOT / "data" / "hints.jsonl"):
    HINTS_BY_KEY[(row["task_id"], row["op"], int(row["level"]))] = row

STATS_PATH = REPO_ROOT / "assist" / "cache" / "stats.json"
HINT_BANK_STATS: Dict[str, Any] = json.loads(STATS_PATH.read_text(encoding="utf-8")) if STATS_PATH.exists() else {}

POLICY_CACHE: Dict[tuple, Any] = {}
SESSIONS: Dict[str, Dict[str, Any]] = {}


def _policy_config(name: str) -> Dict[str, Any]:
    if name == "linear_q":
        return {"name": name, "alpha": 0.01, "gamma": 0.95, "epsilon": 0.1}
    if name in {"tabular_q", "domain_specific", "performance_only"}:
        return {"name": name, "alpha": 0.1, "gamma": 0.95, "epsilon": 0.1}
    if name == "linucb":
        return {"name": name, "alpha": 1.0}
    return {"name": name}


def _get_trained_policy(family: str, profile: str, policy_name: str, train_seed: int = 0) -> Any:
    cache_key = (family, profile, policy_name, train_seed)
    if cache_key in POLICY_CACHE:
        return copy.deepcopy(POLICY_CACHE[cache_key])

    cfg_policy = _policy_config(policy_name)
    pol = make_policy(cfg_policy, seed=train_seed)
    if policy_name in LEARNABLE_POLICIES:
        cfg_stub = {"policy": cfg_policy, "reward": {}}
        rw = reward_for(cfg_stub)
        rng = np.random.default_rng(train_seed)
        # Train for 1,000 episodes matching canonical benchmark protocol so live routing reflects converged behavior.
        n_warmup = 1000
        for ep in range(n_warmup):
            ep_tasks = draw_session(BASE_POOL, rng, n=8)
            env = ConfiguredEnv(
                ep_tasks,
                reward=rw,
                transfer_repeats=20,
                profile=profile,
                family=family,
                seed=ep,
                all_tasks=ALL_TASKS,
            )
            state = env.reset()
            done = False
            while not done:
                valid = env.get_valid_actions()
                action = pol.get_action(state, valid_actions=valid, is_training=True)
                next_state, reward, done, _ = env.step(action)
                valid_next = env.get_valid_actions() if not done else []
                try:
                    pol.update(state, action, reward, next_state, done, valid_next)
                except TypeError:
                    pol.update(state, action, reward, next_state, done)
                state = next_state
        if hasattr(pol, "freeze"):
            pol.freeze()

    POLICY_CACHE[cache_key] = pol
    return copy.deepcopy(pol)


def SeedSequence_int(seed: int, ep: int) -> int:
    seq = np.random.SeedSequence([seed, ep, 1])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def _extract_code_snippet(task: Dict[str, Any]) -> Optional[str]:
    if task["domain"] != "coding":
        return None
    sol = SOLUTIONS_BY_TASK.get(task["task_id"], "")
    sig_line = next((line.strip() for line in sol.splitlines() if line.strip().startswith("def ")), None)
    prompt = task.get("prompt", "")
    asserts = [line for line in prompt.splitlines() if "assert " in line]
    parts = []
    if sig_line:
        parts.append(f"{sig_line}\n    # learner attempting unaided solution...")
    if asserts:
        parts.extend(asserts[:2])
    return "\n".join(parts) if parts else None


def _build_hint_payload(task: Dict[str, Any], op: str, level: int) -> Dict[str, Any]:
    task_id = task["task_id"]
    if level <= 0:
        return {
            "fetched": False,
            "task_id": task_id,
            "op": op,
            "level": 0,
            "source": "unaided",
            "text": "No AI hint delivered (Level 0: learner solved or stopped unaided).",
            "compliant": True,
            "compliance_flag": True,
            "leakage_flag": False,
            "reasons": [],
            "leak_why": [],
            "cached_latency_ms": 0,
        }

    entry = HINTS_BY_KEY.get((task_id, op, level))
    if entry is None:
        return {
            "fetched": False,
            "task_id": task_id,
            "op": op,
            "level": level,
            "source": "missing",
            "text": f"No cached hint available for ({task_id}, {op}, L{level}).",
            "compliant": False,
            "compliance_flag": False,
            "leakage_flag": False,
            "reasons": ["missing_cache"],
            "leak_why": [],
            "cached_latency_ms": 0,
        }

    val = validate_hint(task, op, level, entry["text"], solution=SOLUTIONS_BY_TASK.get(task_id))
    return {
        "fetched": True,
        "task_id": task_id,
        "op": op,
        "level": int(entry["level"]),
        "source": entry.get("source", "qwen"),
        "text": entry["text"],
        "compliant": bool(entry.get("compliance_flag", val["compliance_flag"])),
        "compliance_flag": bool(entry.get("compliance_flag", val["compliance_flag"])),
        "leakage_flag": bool(entry.get("leakage_flag", val["leakage_flag"])),
        "reasons": val.get("reasons", []),
        "leak_why": val.get("leak_why", []),
        "cached_latency_ms": 0,
    }


def _snapshot_env(env: ConfiguredEnv) -> Dict[str, Any]:
    return {
        "current_task_idx": env.current_task_idx,
        "learner_rng_state": env.learner.rng.getstate(),
        "learner_mastery": env.learner._mastery,
        "learner_dependence": env.learner._dependence,
        "learner_transfer_damage": env.learner._transfer_damage,
        "learner_attempts": env.learner._attempts,
        "learner_last_time": env.learner._last_attempt_time,
        "estimator_domain": copy.deepcopy(env.estimator.domain_stats),
        "estimator_op": copy.deepcopy(env.estimator.operation_stats),
        "attempt_count": env.attempt_count,
        "learner_attempt_count": env.learner_attempt_count,
        "help_seeking_count": env.help_seeking_count,
        "frustration_count": env.frustration_count,
        "time_total": env.time_total,
        "copy_count": env.copy_count,
        "abandoned_count": env.abandoned_count,
        "pre_transfer": env.pre_transfer,
    }


def _clone_env_at_snapshot(session: Dict[str, Any], snap: Dict[str, Any]) -> ConfiguredEnv:
    env = ConfiguredEnv(
        session["tasks"],
        reward=reward_for({"policy": {"name": session["policy_name"]}}),
        transfer_repeats=20,
        profile=session["profile"],
        family=session["family"],
        seed=session["seed"],
        all_tasks=ALL_TASKS,
    )
    env.reset()
    env.current_task_idx = snap["current_task_idx"]
    env.learner.rng.setstate(snap["learner_rng_state"])
    env.learner._mastery = snap["learner_mastery"]
    env.learner._dependence = snap["learner_dependence"]
    env.learner._transfer_damage = snap["learner_transfer_damage"]
    env.learner._attempts = snap["learner_attempts"]
    env.learner._last_attempt_time = snap["learner_last_time"]
    env.estimator.domain_stats = copy.deepcopy(snap["estimator_domain"])
    env.estimator.operation_stats = copy.deepcopy(snap["estimator_op"])
    env.attempt_count = snap["attempt_count"]
    env.learner_attempt_count = snap["learner_attempt_count"]
    env.help_seeking_count = snap["help_seeking_count"]
    env.frustration_count = snap["frustration_count"]
    env.time_total = snap["time_total"]
    env.copy_count = snap["copy_count"]
    env.abandoned_count = snap["abandoned_count"]
    env.pre_transfer = snap["pre_transfer"]
    return env


def _execute_step_and_format(
    env: ConfiguredEnv,
    pol: Any,
    session_id: str,
    cumulative_reward_before: float,
    action_override: Optional[int] = None,
) -> Dict[str, Any]:
    task_idx = env.current_task_idx
    task = env.tasks[task_idx]
    op = env._get_current_operation(task)
    op_cap = env.operation_caps[op]
    obs_before = env._get_obs()
    valid_actions = env.get_valid_actions()

    policy_recommended_action = int(pol.get_action(obs_before, valid_actions=valid_actions, is_training=False))
    if action_override is not None:
        action_id = int(action_override)
    else:
        action_id = policy_recommended_action

    route_int = action_id // 5
    requested_level = action_id % 5
    capped_level = min(requested_level, op_cap)

    obs_after, reward, done, info = env.step(action_id)
    cumulative_reward = round(cumulative_reward_before + float(reward), 4)

    est = env.estimator.estimate(task["domain"], op)
    bins = env.estimator.knowledge_bins(task["domain"], op)
    post_transfer_est = env._evaluate_transfer() if not done else info.get("transfer_success")
    pre_transfer = float(env.pre_transfer or 0.0)
    transfer_gain_est = round(float((post_transfer_est or pre_transfer) - pre_transfer), 4)

    # Stage 1 unaided trace when HUMAN_FIRST is active
    if route_int == 0:
        unaided_attempted = True
        unaided_success = bool(info["independent_success"])
        hesitation_flag = not unaided_success
    else:
        unaided_attempted = False
        unaided_success = False
        hesitation_flag = False

    actual_level = int(info["actual_level"])
    hint_payload = _build_hint_payload(task, op, actual_level)
    hint_ladder = []
    for lvl in range(1, 5):
        item = _build_hint_payload(task, op, lvl)
        item["locked"] = lvl > op_cap
        hint_ladder.append(item)

    # Frustration percentage: climbs proportionally across the 8-task session when triggered
    frustration_pct = min(
        100.0,
        round((env.frustration_count / max(1, len(env.tasks))) * 100.0 + (15.0 if info["frustrated"] else 0.0), 1),
    )

    return {
        "session_id": session_id,
        "step": task_idx + 1,
        "total_steps": len(env.tasks),
        "done": bool(done),
        "task": {
            "id": task["task_id"],
            "domain": task["domain"],
            "op": op,
            "op_cap": op_cap,
            "op_penalty": OP_PENALTY[op],
            "difficulty": task.get("difficulty", 2),
            "prompt": task.get("prompt", ""),
            "code_snippet": _extract_code_snippet(task),
            "error_types": task.get("error_types", []),
            "transfer_task_id": task.get("transfer_task_id"),
        },
        "routing": {
            "action_id": action_id,
            "policy_recommended_action": policy_recommended_action,
            "route": "HUMAN_FIRST" if route_int == 0 else "AI_FIRST",
            "requested_level": requested_level,
            "capped_level": capped_level,
            "actual_level": actual_level,
            "was_capped": requested_level > op_cap,
            "allowed_levels": list(range(op_cap + 1)),
        },
        "stage_1_unaided": {
            "attempted": unaided_attempted,
            "success": unaided_success,
            "hesitation_flag": hesitation_flag,
        },
        "hint": hint_payload,
        "hint_ladder": hint_ladder,
        "state": {
            "mastery": round(float(env.learner._mastery) * 100.0, 1),
            "est_domain_knowledge": round(est["domain_knowledge"] * 100.0, 1),
            "est_op_knowledge": round(est["operation_knowledge"] * 100.0, 1),
            "knowledge_bins": bins,
            "transfer_damage": round(float(env.learner._transfer_damage) * 100.0, 1),
            "frustration": frustration_pct,
            "frustration_flag": bool(info["frustrated"]),
            "frustration_count": env.frustration_count,
            "reward": round(float(reward), 4),
            "cumulative_reward": cumulative_reward,
            "pre_transfer": round(pre_transfer * 100.0, 1),
            "post_transfer_est": round(float(post_transfer_est or pre_transfer) * 100.0, 1),
            "transfer_gain_est": round(transfer_gain_est * 100.0, 2),
            "immediate_success": bool(info["immediate_success"]),
            "attempts_made": int(info["attempts_made"]),
            "time_sec": float(info["time"]),
            "abandoned": bool(info["abandoned"]),
            "copied": bool(info["copied"]),
            "obs_before": obs_before,
            "obs_after": obs_after,
        },
    }


app = FastAPI(title="HumanFirst-Route Interactive Workbench API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartSimRequest(BaseModel):
    family: str = Field(default="A", pattern="^(A|B|C)$")
    profile: str = Field(default="novice")
    policy: str = Field(default="linear_q")
    seed: int = Field(default=42, ge=0, le=100000)
    domain: Optional[str] = Field(default="coding")


class StepSimRequest(BaseModel):
    session_id: str
    action_override: Optional[int] = Field(default=None, ge=0, le=9)


class CompareSimRequest(BaseModel):
    session_id: str
    step_index: Optional[int] = Field(default=None, ge=1, le=8)


class InteractiveAttemptRequest(BaseModel):
    session_id: str
    response_type: str = Field(..., pattern="^(clueless|fully_wrong|partially_correct|full_correct)$")
    force_ai_first: Optional[bool] = None


class InteractiveSessionActionRequest(BaseModel):
    session_id: str
    force_ai_first: Optional[bool] = None


DEMO_LEVEL_INFO = [
    {"step": 1, "level": 0, "name": "Try Alone", "short": "1/5 · Try Alone", "desc": "No AI hint yet — student attempts the problem independently first."},
    {"step": 2, "level": 1, "name": "Question Nudge", "short": "2/5 · Question Nudge", "desc": "AI asks one small guiding question without revealing any answer."},
    {"step": 3, "level": 2, "name": "Concept Idea", "short": "3/5 · Concept Idea", "desc": "AI explains the core idea behind the solution in plain words (still no code)."},
    {"step": 4, "level": 3, "name": "Step-by-Step Plan", "short": "4/5 · Step-by-Step Plan", "desc": "AI provides numbered steps to solve it without dumping full copy-paste code."},
    {"step": 5, "level": 4, "name": "Full Solution", "short": "5/5 · Full Solution", "desc": "5th & highest assistance level — full working code / answer revealed."},
]


def _build_demo_queue(session_tasks: List[Dict[str, Any]], draw_domain: Optional[str]) -> List[Dict[str, Any]]:
    """Build an ordered single-question queue anchored on clear execute-capable tasks."""
    preferred_ids = ["code_001", "code_002", "code_005"] if draw_domain != "science" else ["sci_001", "sci_002", "sci_003"]
    queue: List[Dict[str, Any]] = []
    seen = set()
    for tid in preferred_ids:
        if tid in ALL_TASKS:
            queue.append(ALL_TASKS[tid])
            seen.add(tid)
    for t in session_tasks:
        if t["task_id"] not in seen:
            queue.append(t)
            seen.add(t["task_id"])
    return queue


def _format_demo_state(session: Dict[str, Any]) -> Dict[str, Any]:
    demo = session["demo"]
    env: ConfiguredEnv = session["env"]
    task = demo["queue"][demo["q_idx"]]
    op = "execute" if any(o.get("op") == "execute" for o in task.get("operations", [])) else env._get_current_operation(task, 0)
    op_cap = env.operation_caps[op]
    lvl = demo["level"]
    lvl_meta = DEMO_LEVEL_INFO[lvl]
    route = "AI_FIRST" if demo["force_ai_first"] or session["policy_name"] == "always_full" else "HUMAN_FIRST"
    hint_payload = _build_hint_payload(task, op, lvl) if lvl > 0 else {
        "fetched": False,
        "task_id": task["task_id"],
        "op": op,
        "level": 0,
        "source": "unaided",
        "text": "Step 1 of 5 (Try Alone): No AI hint is shown yet. Let the learner try independently first—if they are Clueless, Wrong, or Partially Correct, the AI steps up to Step 2 of 5 (Question Nudge).",
        "compliant": True,
        "compliance_flag": True,
        "leakage_flag": False,
        "reasons": [],
        "leak_why": [],
        "cached_latency_ms": 0,
    }
    post_transfer_est = float(demo.get("post_transfer_est") or env.pre_transfer or 0.0)
    pre_transfer = float(env.pre_transfer or 0.0)
    transfer_gain = round((post_transfer_est - pre_transfer) * 100.0, 2)
    return {
        "question_number": demo["q_idx"] + 1,
        "total_questions": len(demo["queue"]),
        "task": {
            "id": task["task_id"],
            "domain": task["domain"],
            "op": op,
            "op_cap": op_cap,
            "difficulty": task.get("difficulty", 2),
            "prompt": task.get("prompt", ""),
            "code_snippet": _extract_code_snippet(task),
        },
        "route": route,
        "current_level": lvl,
        "current_step_of_5": lvl + 1,
        "level_info": lvl_meta,
        "all_levels": DEMO_LEVEL_INFO,
        "hint": hint_payload,
        "completed": demo["completed"],
        "solved": demo["solved"],
        "reached_max_level": demo["reached_max_level"],
        "can_advance": demo["completed"],
        "attempts": demo["attempts"],
        "state": {
            "mastery": round(float(env.learner._mastery) * 100.0, 1),
            "frustration": round(float(demo["frustration"]), 1),
            "transfer_damage": round(float(env.learner._transfer_damage) * 100.0, 1),
            "pre_transfer": round(pre_transfer * 100.0, 1),
            "post_transfer_est": round(post_transfer_est * 100.0, 1),
            "transfer_gain_est": transfer_gain,
            "abandoned": bool(demo["frustration"] >= 85.0 and not demo["solved"]),
            "copied": bool(lvl == 4 and demo["solved"]),
        },
    }


def _hint_ladder_for(task: Dict[str, Any], op: str, op_cap: int) -> List[Dict[str, Any]]:
    ladder: List[Dict[str, Any]] = []
    for lvl in range(1, 5):
        item = _build_hint_payload(task, op, lvl)
        item["locked"] = lvl > op_cap
        ladder.append(item)
    return ladder


def _inspect_current_task(env: ConfiguredEnv, pol: Any) -> Optional[Dict[str, Any]]:
    if env.current_task_idx >= len(env.tasks):
        return None
    task_idx = env.current_task_idx
    task = env.tasks[task_idx]
    op = env._get_current_operation(task)
    op_cap = env.operation_caps[op]
    obs = env._get_obs()
    valid_actions = env.get_valid_actions()
    rec_action = int(pol.get_action(obs, valid_actions=valid_actions, is_training=False))
    rec_route_int = rec_action // 5
    rec_req_lvl = rec_action % 5
    rec_cap_lvl = min(rec_req_lvl, op_cap)
    preloaded_hint = (
        _build_hint_payload(task, op, rec_cap_lvl)
        if rec_route_int == 1 and rec_cap_lvl > 0
        else None
    )
    return {
        "step": task_idx + 1,
        "total_steps": len(env.tasks),
        "task": {
            "id": task["task_id"],
            "domain": task["domain"],
            "op": op,
            "op_cap": op_cap,
            "op_penalty": OP_PENALTY[op],
            "difficulty": task.get("difficulty", 2),
            "prompt": task.get("prompt", ""),
            "code_snippet": _extract_code_snippet(task),
            "error_types": task.get("error_types", []),
            "transfer_task_id": task.get("transfer_task_id"),
        },
        "recommended": {
            "action_id": rec_action,
            "route": "HUMAN_FIRST" if rec_route_int == 0 else "AI_FIRST",
            "requested_level": rec_req_lvl,
            "capped_level": rec_cap_lvl,
            "was_capped": rec_req_lvl > op_cap,
        },
        "preloaded_hint": preloaded_hint,
        "hint_ladder": _hint_ladder_for(task, op, op_cap),
    }


def _apply_interactive_attempt(
    env: ConfiguredEnv, task: Dict[str, Any], op: str, level: int, success: bool
) -> Dict[str, Any]:
    """Run Learner state & KnowledgeEstimator transitions matching sim/base.py using presenter-chosen success."""
    learner = env.learner
    learner._attempts += 1
    if learner.family == "C" and learner._attempts > 1:
        learner._mastery *= 0.985

    time_taken = (
        55.0
        - 7.0 * level
        + (12.0 * learner._dependence if level == 0 else 0.0)
        + learner.rng.uniform(-4.0, 4.0)
    )
    time_taken = max(2.0, time_taken)

    if learner.family == "A" and level >= 3:
        learner._transfer_damage += 0.025 * (level - 2)
        if level == 4:
            learner._transfer_damage += 0.025 * learner._dependence

    if success:
        if learner.family == "C":
            learner._mastery += 0.045 * (1.0 - learner._mastery)
        elif level <= 2:
            learner._mastery += 0.025 * (1.0 - learner._mastery)

    learner._mastery = max(0.01, min(0.99, learner._mastery))

    frustrated = (
        learner.profile == "frustration-prone"
        and not success
        and level <= 1
    )
    abandoned = frustrated and learner.rng.random() < 0.15
    copied = bool(level == 4 and success)

    env.estimator.update(
        domain=task["domain"],
        operation=op,
        success=bool(success),
        level=int(level),
    )
    return {
        "success": bool(success),
        "time": round(time_taken, 2),
        "frustrated": bool(frustrated),
        "abandoned": bool(abandoned),
        "copied": copied,
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "tasks_loaded": len(ALL_TASKS), "hints_loaded": len(HINTS_BY_KEY)}


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    return {
        "families": [
            {"id": k, "name": f"Family {k}", "description": v}
            for k, v in FAMILY_DESCRIPTIONS.items()
        ],
        "profiles": [
            {
                "id": k,
                "name": k.replace("-", " ").title(),
                "mastery": v["mastery"],
                "dependence": v["dependence"],
                "description": PROFILE_DESCRIPTIONS.get(k, ""),
            }
            for k, v in PROFILES.items()
        ],
        "policies": POLICY_CATALOG,
        "operations": [
            {
                "id": op,
                "cap": OPERATION_LEVEL_CAPS[op],
                "penalty": OP_PENALTY[op],
            }
            for op in sorted(VALID_OPERATIONS)
        ],
        "hint_bank_stats": HINT_BANK_STATS,
    }


@app.post("/api/sim/start")
def start_sim(req: StartSimRequest) -> Dict[str, Any]:
    if req.profile not in PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown profile: {req.profile}")
    valid_policy_ids = {p["id"] for p in POLICY_CATALOG}
    if req.policy not in valid_policy_ids:
        raise HTTPException(status_code=400, detail=f"Unknown policy: {req.policy}")
    if req.domain not in (None, "coding", "science", "mixed"):
        raise HTTPException(status_code=400, detail="domain must be 'coding', 'science', or 'mixed'")
    draw_domain = None if req.domain in (None, "mixed") else req.domain

    rng = np.random.default_rng(np.random.SeedSequence([req.seed, 2026]))
    session_tasks = draw_session(BASE_POOL, rng, n=8, domain=draw_domain)
    env = ConfiguredEnv(
        session_tasks,
        reward=reward_for({"policy": {"name": req.policy}}),
        transfer_repeats=20,
        profile=req.profile,
        family=req.family,
        seed=req.seed,
        all_tasks=ALL_TASKS,
    )
    initial_obs = env.reset()
    pol = _get_trained_policy(req.family, req.profile, req.policy, train_seed=0)

    demo_queue = _build_demo_queue(session_tasks, draw_domain)
    start_ai_first = req.policy == "always_full"
    session_id = uuid.uuid4().hex[:12]
    SESSIONS[session_id] = {
        "session_id": session_id,
        "family": req.family,
        "profile": req.profile,
        "policy_name": req.policy,
        "seed": req.seed,
        "tasks": session_tasks,
        "env": env,
        "policy": pol,
        "cumulative_reward": 0.0,
        "step_snapshots": [],
        "steps": [],
        "pending_stage1": None,
        "demo": {
            "queue": demo_queue,
            "q_idx": 0,
            "level": 4 if start_ai_first else 0,
            "force_ai_first": start_ai_first,
            "frustration": 0.0,
            "attempts": [],
            "completed": False,
            "solved": False,
            "reached_max_level": start_ai_first,
            "post_transfer_est": env.pre_transfer,
        },
    }

    return {
        "session_id": session_id,
        "family": req.family,
        "profile": req.profile,
        "policy": req.policy,
        "domain": req.domain or "mixed",
        "seed": req.seed,
        "total_steps": len(session_tasks),
        "pre_transfer": round(float(env.pre_transfer or 0.0) * 100.0, 1),
        "initial_mastery": round(float(env.learner._mastery) * 100.0, 1),
        "initial_obs": initial_obs,
        "current_prompt_state": _inspect_current_task(env, pol),
        "demo_state": _format_demo_state(SESSIONS[session_id]),
        "tasks_preview": [
            {
                "step": i + 1,
                "task_id": t["task_id"],
                "domain": t["domain"],
                "difficulty": t["difficulty"],
                "op": env._get_current_operation(t, i),
                "op_cap": env.operation_caps[env._get_current_operation(t, i)],
            }
            for i, t in enumerate(session_tasks)
        ],
    }


@app.post("/api/sim/step")
def step_sim(req: StepSimRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Call /api/sim/start first.")

    env: ConfiguredEnv = session["env"]
    if env.current_task_idx >= len(env.tasks):
        raise HTTPException(status_code=400, detail="Session already finished (8/8). Reset to run again.")

    snap = _snapshot_env(env)
    cum_before = session["cumulative_reward"]
    result = _execute_step_and_format(
        env=env,
        pol=session["policy"],
        session_id=req.session_id,
        cumulative_reward_before=cum_before,
        action_override=req.action_override,
    )
    session["cumulative_reward"] = result["state"]["cumulative_reward"]
    session["step_snapshots"].append((snap, cum_before, result["routing"]["action_id"]))
    session["steps"].append(result)
    return result


def _finalize_interactive_step(
    session: Dict[str, Any],
    env: ConfiguredEnv,
    pol: Any,
    task_idx: int,
    task: Dict[str, Any],
    op: str,
    op_cap: int,
    obs_before: List[int],
    snap: Dict[str, Any],
    cum_before: float,
    action_id: int,
    rec_action: int,
    route_int: int,
    requested_level: int,
    capped_level: int,
    results: List[Dict[str, Any]],
    assistance_used: bool,
    independent_success: bool,
    stage_1_response_type: Optional[str],
    stage_2_response_type: Optional[str],
) -> Dict[str, Any]:
    final_result = results[-1]
    success = bool(final_result["success"])
    attempts_made = len(results)
    total_time = round(sum(r["time"] for r in results), 2)
    frustrated = any(r["frustrated"] for r in results)
    abandoned = any(r["abandoned"] for r in results)
    copied = any(r["copied"] for r in results)

    env.time_total += total_time
    env.copy_count += int(copied)
    env.abandoned_count += int(abandoned)
    env.attempt_count += 1
    env.learner_attempt_count += attempts_made
    if assistance_used:
        env.help_seeking_count += 1
    if frustrated:
        env.frustration_count += 1

    actual_level = capped_level if assistance_used else 0
    pen = 0.1 if env.uniform_penalty else OP_PENALTY[op]
    reward = env.w["progress"] * (1.0 if success else 0.0) - env.w["takeover"] * actual_level * pen
    if actual_level == 4:
        reward -= env.w["full_assist"]

    env.current_task_idx += 1
    done = env.current_task_idx >= len(env.tasks)

    post_transfer_est = env._evaluate_transfer()
    pre_transfer = float(env.pre_transfer or 0.0)
    if done and env.pre_transfer is not None and post_transfer_est is not None:
        reward += env.w["transfer"] * (post_transfer_est - pre_transfer)

    cumulative_reward = round(cum_before + float(reward), 4)
    obs_after = env._get_obs()
    est = env.estimator.estimate(task["domain"], op)
    bins = env.estimator.knowledge_bins(task["domain"], op)
    transfer_gain_est = round(float((post_transfer_est or pre_transfer) - pre_transfer), 4)

    frustration_pct = min(
        100.0,
        round((env.frustration_count / max(1, len(env.tasks))) * 100.0 + (15.0 if frustrated else 0.0), 1),
    )

    step_result = {
        "session_id": session["session_id"],
        "step": task_idx + 1,
        "total_steps": len(env.tasks),
        "done": bool(done),
        "task": {
            "id": task["task_id"],
            "domain": task["domain"],
            "op": op,
            "op_cap": op_cap,
            "op_penalty": OP_PENALTY[op],
            "difficulty": task.get("difficulty", 2),
            "prompt": task.get("prompt", ""),
            "code_snippet": _extract_code_snippet(task),
            "error_types": task.get("error_types", []),
            "transfer_task_id": task.get("transfer_task_id"),
        },
        "routing": {
            "action_id": action_id,
            "policy_recommended_action": rec_action,
            "route": "HUMAN_FIRST" if route_int == 0 else "AI_FIRST",
            "requested_level": requested_level,
            "capped_level": capped_level,
            "actual_level": actual_level,
            "was_capped": requested_level > op_cap,
            "allowed_levels": list(range(op_cap + 1)),
        },
        "stage_1_unaided": {
            "attempted": route_int == 0,
            "success": independent_success,
            "hesitation_flag": (route_int == 0) and (not independent_success),
            "response_type": stage_1_response_type,
        },
        "stage_2_response_type": stage_2_response_type,
        "hint": _build_hint_payload(task, op, actual_level),
        "hint_ladder": _hint_ladder_for(task, op, op_cap),
        "state": {
            "mastery": round(float(env.learner._mastery) * 100.0, 1),
            "est_domain_knowledge": round(est["domain_knowledge"] * 100.0, 1),
            "est_op_knowledge": round(est["operation_knowledge"] * 100.0, 1),
            "knowledge_bins": bins,
            "transfer_damage": round(float(env.learner._transfer_damage) * 100.0, 1),
            "frustration": frustration_pct,
            "frustration_flag": bool(frustrated),
            "frustration_count": env.frustration_count,
            "reward": round(float(reward), 4),
            "cumulative_reward": cumulative_reward,
            "pre_transfer": round(pre_transfer * 100.0, 1),
            "post_transfer_est": round(float(post_transfer_est or pre_transfer) * 100.0, 1),
            "transfer_gain_est": round(transfer_gain_est * 100.0, 2),
            "immediate_success": success,
            "attempts_made": attempts_made,
            "time_sec": total_time,
            "abandoned": bool(abandoned),
            "copied": bool(copied),
            "obs_before": obs_before,
            "obs_after": obs_after,
        },
    }
    session["cumulative_reward"] = cumulative_reward
    session["step_snapshots"].append((snap, cum_before, action_id))
    session["steps"].append(step_result)
    session["pending_stage1"] = None
    return {
        "stage_phase": "completed",
        "step_result": step_result,
        "next_prompt_state": _inspect_current_task(env, pol),
    }


@app.post("/api/sim/interactive/attempt")
def interactive_attempt(req: InteractiveAttemptRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Call /api/sim/start first.")

    demo = session["demo"]
    env: ConfiguredEnv = session["env"]
    task = demo["queue"][demo["q_idx"]]
    op = "execute" if any(o.get("op") == "execute" for o in task.get("operations", [])) else env._get_current_operation(task, 0)

    if req.force_ai_first is not None:
        demo["force_ai_first"] = req.force_ai_first

    if demo["completed"]:
        return _format_demo_state(session)

    current_lvl = demo["level"]
    success = req.response_type == "full_correct"
    _apply_interactive_attempt(env, task, op, level=current_lvl, success=success)
    demo["post_transfer_est"] = env._evaluate_transfer()

    # Interactive Frustration updates dynamically on EVERY attempt so demo behavior is clear
    extra = 8.0 if session["profile"] == "frustration-prone" else 0.0
    delta_map = {
        "clueless": 25.0 + extra,
        "fully_wrong": 18.0 + extra,
        "partially_correct": 9.0 + (extra * 0.5),
        "full_correct": -25.0,
    }
    demo["frustration"] = round(max(0.0, min(100.0, demo["frustration"] + delta_map[req.response_type])), 1)

    lvl_meta = DEMO_LEVEL_INFO[current_lvl]
    demo["attempts"].append({
        "attempt_no": len(demo["attempts"]) + 1,
        "level": current_lvl,
        "step_of_5": current_lvl + 1,
        "level_name": lvl_meta["name"],
        "response_type": req.response_type,
        "success": success,
        "frustration_after": demo["frustration"],
        "mastery_after": round(float(env.learner._mastery) * 100.0, 1),
    })

    if success:
        demo["completed"] = True
        demo["solved"] = True
    elif current_lvl < 4:
        # Escalate by +1 level on the EXACT SAME QUESTION (L0->L1->L2->L3->L4)
        demo["level"] = current_lvl + 1
        if demo["level"] == 4:
            demo["reached_max_level"] = True
    else:
        # Already at 5th level of assistance (L4 Full Solution): question can now advance
        demo["reached_max_level"] = True
        demo["completed"] = True
        demo["solved"] = False

    return _format_demo_state(session)


@app.post("/api/sim/interactive/next")
def interactive_next(req: InteractiveSessionActionRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    demo = session["demo"]
    if not demo["completed"]:
        raise HTTPException(
            status_code=400,
            detail="Question cannot change until user gives Full Correct OR reaches the 5th level of assistance.",
        )
    if req.force_ai_first is not None:
        demo["force_ai_first"] = req.force_ai_first
    use_ai_first = bool(demo["force_ai_first"] or session["policy_name"] == "always_full")
    demo["q_idx"] = (demo["q_idx"] + 1) % len(demo["queue"])
    demo["level"] = 4 if use_ai_first else 0
    demo["attempts"] = []
    demo["completed"] = False
    demo["solved"] = False
    demo["reached_max_level"] = use_ai_first
    return _format_demo_state(session)


@app.post("/api/sim/interactive/route")
def interactive_set_route(req: InteractiveSessionActionRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    demo = session["demo"]
    if req.force_ai_first is not None:
        demo["force_ai_first"] = req.force_ai_first
    if not demo["completed"] and not demo["attempts"]:
        demo["level"] = 4 if demo["force_ai_first"] else 0
        demo["reached_max_level"] = bool(demo["force_ai_first"])
    return _format_demo_state(session)


@app.post("/api/sim/compare")
def compare_sim(req: CompareSimRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if not session["steps"]:
        raise HTTPException(status_code=400, detail="Run at least 1 step before comparing.")

    idx = (req.step_index - 1) if req.step_index is not None else len(session["steps"]) - 1
    if idx < 0 or idx >= len(session["steps"]):
        raise HTTPException(status_code=400, detail="Invalid step_index for comparison.")

    snap, cum_before, recorded_action_id = session["step_snapshots"][idx]
    active_result = session["steps"][idx]

    # Counterfactual 1: AlwaysFullPolicy (AI_FIRST, Level 4 capped by operation)
    env_ai = _clone_env_at_snapshot(session, snap)
    ai_full_pol = AlwaysFullPolicy()
    ai_first_result = _execute_step_and_format(
        env=env_ai,
        pol=ai_full_pol,
        session_id=f"{req.session_id}_ai_compare",
        cumulative_reward_before=cum_before,
    )

    # Counterfactual 2: HUMAN_FIRST with same assistance cap (route=0)
    hf_action = recorded_action_id if (recorded_action_id // 5 == 0) else (recorded_action_id % 5)
    env_hf = _clone_env_at_snapshot(session, snap)
    human_first_result = _execute_step_and_format(
        env=env_hf,
        pol=session["policy"],
        session_id=f"{req.session_id}_hf_compare",
        cumulative_reward_before=cum_before,
        action_override=hf_action,
    )

    return {
        "session_id": req.session_id,
        "step": active_result["step"],
        "active_policy": session["policy_name"],
        "active_outcome": active_result,
        "human_first": human_first_result,
        "ai_first_full": ai_first_result,
        "delta": {
            "transfer_gain_pp": round(
                human_first_result["state"]["transfer_gain_est"] - ai_first_result["state"]["transfer_gain_est"], 2
            ),
            "transfer_damage_pp": round(
                ai_first_result["state"]["transfer_damage"] - human_first_result["state"]["transfer_damage"], 2
            ),
            "reward_diff": round(
                human_first_result["state"]["reward"] - ai_first_result["state"]["reward"], 4
            ),
        },
    }


def _collect_seed_benchmarks(pattern: str, k: int = 100) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for d in sorted(REPO_ROOT.glob(pattern)):
        if not (d / "episodes.csv").exists():
            continue
        df = per_seed(d, k=k, phase="eval")
        entry: Dict[str, Any] = {"experiment": d.name, "n_seeds": int(len(df))}
        for metric in COMPARE_METRICS:
            m, h = mean_ci(df[metric])
            entry[metric] = None if np.isnan(m) else round(float(m), 4)
            entry[f"{metric}_ci95"] = None if np.isnan(h) else round(float(h), 4)
        rows.append(entry)
    return rows


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    main_v2 = _collect_seed_benchmarks("results/A_novice_v2__*", k=100)
    policy_names = {
        "A_novice_v2__always_full": ("Always Full", "Baseline"),
        "A_novice_v2__always_none": ("Always None", "Baseline"),
        "A_novice_v2__fixed_human_first": ("Fixed Human-First", "Baseline"),
        "A_novice_v2__linear_q": ("Linear Q-Learning", "RL"),
        "A_novice_v2__linucb": ("LinUCB", "RL"),
        "A_novice_v2__rule_adaptive": ("Rule Adaptive", "Baseline"),
        "A_novice_v2__tabular_q": ("Tabular Q-Learning", "RL"),
        "A_novice_v2__loo_transfer": ("Ablation: No Transfer Reward", "Ablation"),
        "A_novice_v2__opblind_all": ("Ablation: Operation-Blind All", "Ablation"),
        "A_novice_v2__opblind_caps": ("Ablation: No Operation Caps", "Ablation"),
        "A_novice_v2__opblind_state": ("Ablation: Operation-Blind State", "Ablation"),
        "A_novice_v2__performance_only": ("Ablation: Performance-Only RL", "Ablation"),
    }
    for row in main_v2:
        label, category = policy_names.get(row["experiment"], (row["experiment"], "Other"))
        row["label"] = label
        row["category"] = category

    cross_family_path = REPO_ROOT / "results" / "person2_cross_family_summary.csv"
    cross_family = pd.read_csv(cross_family_path).to_dict(orient="records") if cross_family_path.exists() else []

    lora_summary_path = REPO_ROOT / "results" / "qwen3_06b_lora_v1" / "evaluation" / "summary.json"
    lora_summary = json.loads(lora_summary_path.read_text(encoding="utf-8")) if lora_summary_path.exists() else {}

    indep_path = REPO_ROOT / "results" / "qwen3_06b_lora_v1" / "independent_v1" / "independent_scores.json"
    indep_summary = json.loads(indep_path.read_text(encoding="utf-8")) if indep_path.exists() else {}

    return {
        "benchmark_name": "A_novice_v2 (8 seeds × 100 frozen evaluation episodes)",
        "policies": [r for r in main_v2 if r["category"] in {"RL", "Baseline"}],
        "ablations": [r for r in main_v2 if r["category"] == "Ablation" or r["experiment"] == "A_novice_v2__tabular_q"],
        "cross_family": cross_family,
        "lora_evaluation": lora_summary,
        "independent_gold_hidden": indep_summary,
        "hint_bank_stats": HINT_BANK_STATS,
    }
