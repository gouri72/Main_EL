"""Backend conversational AI tutor state machine strictly grounded in rl/ and sim/."""

from __future__ import annotations

import ast
import copy
import uuid
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from assist.fallback import fallback_text
from assist.prompts import OP_FOCUS, PROMPT_VERSION, RULES, build_user_prompt
from assist.validator import validate as validate_hint
from data.loader import draw_session, session_pool, transfer_of
from rl.configured_env import ConfiguredEnv, OP_PENALTY
from rl.registry import make_policy, reward_for
from sim.base import OPERATION_LEVEL_CAPS, PROFILES, VALID_OPERATIONS
from sim.knowledge import KnowledgeEstimator
from studio_engine import (
    STATE_LABELS,
    extract_knowledge_matrix,
    inspect_policy_decision,
    train_fresh_policy,
)

# Policies included in the main recorded A_novice_v2 benchmark vs additional implemented policies
RECORDED_BENCHMARK_POLICIES = {
    "linear_q",
    "tabular_q",
    "linucb",
    "rule_adaptive",
    "always_full",
    "always_none",
    "fixed_human_first",
}


# 24 authentic scenarios grounded in Colab v2 artifacts and repo tests/seeds
SCENARIO_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "sc_01_hf_success",
        "title": "1. Human-First Independent Success",
        "category": "Routing",
        "provenance": "behavioral_demo",
        "description": "Strong learner solves Stage 1 unaided; policy saves assistance (L0 delivered).",
        "family": "A",
        "profile": "advanced",
        "policy": "rule_adaptive",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_02_hf_fail_assist",
        "title": "2. Human-First Fail -> Conditional Assist",
        "category": "Routing",
        "provenance": "behavioral_demo",
        "description": "Novice fails unaided L0 on medium/hard task and receives conditional hint.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_03_ai_first_immediate",
        "title": "3. AI-First Immediate Assistance",
        "category": "Routing",
        "provenance": "behavioral_demo",
        "description": "Rule Adaptive triggers AI_FIRST L3 immediately on hard task with Low op knowledge.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "auto",
        "seed": 7,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_04_always_none",
        "title": "4. No-Assistance Routing (Always None)",
        "category": "Policy",
        "provenance": "colab_replay",
        "description": "HUMAN_FIRST L0 on every task; protects unaided transfer at lower immediate pass rate.",
        "family": "A",
        "profile": "novice",
        "policy": "always_none",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_05_always_full",
        "title": "5. Max Permitted Assistance (Always Full)",
        "category": "Policy",
        "provenance": "colab_replay",
        "description": "AI_FIRST targeted at L4 (capped by op); boosts practice pass rate but harms Family A transfer.",
        "family": "A",
        "profile": "novice",
        "policy": "always_full",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_06_high_knowledge",
        "title": "6. High-Knowledge Learner",
        "category": "Profiles",
        "provenance": "behavioral_demo",
        "description": "Strong-Independent learner (mastery 0.85, dependence 0.05) across 8 tasks.",
        "family": "A",
        "profile": "strong-independent",
        "policy": "linear_q",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_07_low_knowledge",
        "title": "7. Low-Knowledge Learner (Novice)",
        "category": "Profiles",
        "provenance": "colab_replay",
        "description": "Novice learner (mastery 0.25, dependence 0.25) under Linear Q-Learning.",
        "family": "A",
        "profile": "novice",
        "policy": "linear_q",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_08_hint_dependent",
        "title": "8. Hint-Dependent Learner",
        "category": "Profiles",
        "provenance": "behavioral_demo",
        "description": "Dependence=0.85 moderates hint boost (1 - 0.35*dep) and increases L4 transfer damage.",
        "family": "A",
        "profile": "hint-dependent",
        "policy": "tabular_q",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_09_frustration_prone",
        "title": "9. Frustration-Prone Learner",
        "category": "Profiles",
        "provenance": "behavioral_demo",
        "description": "Failing at L<=1 triggers observable frustration events fed into RL state obs[7].",
        "family": "A",
        "profile": "frustration-prone",
        "policy": "rule_adaptive",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_10_abandonment",
        "title": "10. Abandonment Event (Seed 2)",
        "category": "Behavioral Events",
        "provenance": "behavioral_demo",
        "description": "Verified seed=2 where frustration-prone learner abandons on Step 1 (no Stage 2 hint allowed).",
        "family": "A",
        "profile": "frustration-prone",
        "policy": "always_none",
        "mode": "auto",
        "seed": 2,
        "task_id": "sci_044",
        "operation": "understand_plan",
    },
    {
        "id": "sc_11_l4_copying",
        "title": "11. Level 4 Success Recorded as Copying",
        "category": "Behavioral Events",
        "provenance": "behavioral_demo",
        "description": "Delivering full solution (L4) sets copied=True on execute when learner relies on full answer.",
        "family": "A",
        "profile": "answer-copying",
        "policy": "always_full",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_12_op_cap_lock",
        "title": "12. Operation-Aware Cap (Explain Max L2)",
        "category": "Operation Caps",
        "provenance": "behavioral_demo",
        "description": "Always Full attempts L4 on Explain/Plan, but action masking hard-caps delivery at L2.",
        "family": "A",
        "profile": "novice",
        "policy": "always_full",
        "mode": "auto",
        "seed": 42,
        "task_id": "sci_001",
        "operation": "explain",
    },
    {
        "id": "sc_13_family_a_damage",
        "title": "13. Family A Transfer-Damage Accumulation",
        "category": "Simulator Families",
        "provenance": "colab_replay",
        "description": "Repeated L3/L4 hints degrade unaided transfer probability (-0.025*(L-2) per step).",
        "family": "A",
        "profile": "novice",
        "policy": "fixed_human_first",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_14_family_b_neutral",
        "title": "14. Family B No Direct Transfer Penalty",
        "category": "Simulator Families",
        "provenance": "behavioral_demo",
        "description": "Identical configuration under Family B avoids L3/L4 direct transfer_damage.",
        "family": "B",
        "profile": "novice",
        "policy": "fixed_human_first",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_15_family_c_forgetting",
        "title": "15. Family C Forgetting & Practice",
        "category": "Simulator Families",
        "provenance": "behavioral_demo",
        "description": "Mastery decays 0.985x before attempts >1 and grows +0.045*(1-m) on any success.",
        "family": "C",
        "profile": "novice",
        "policy": "linear_q",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_16_coding_task",
        "title": "16. Coding Task (Counting Sort · code_001)",
        "category": "Domains",
        "provenance": "behavioral_demo",
        "description": "Interactive role-play on MBPP Python counting sort with L0-L4 offline Qwen hints.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "roleplay",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_17_science_claim",
        "title": "17. Science Claim Verification (sci_001)",
        "category": "Domains",
        "provenance": "behavioral_demo",
        "description": "Interactive SciFact verification with label + evidence answer composer.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "roleplay",
        "seed": 42,
        "task_id": "sci_001",
        "operation": "debug_verify",
    },
    {
        "id": "sc_18_validator_accept",
        "title": "18. Validator Acceptance (Colab v2 Replay)",
        "category": "Hint Pipeline",
        "provenance": "colab_replay",
        "description": "Replays code_001 (execute L2) clean attempt-0 acceptance in Qwen v8 hint generation.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "replay",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
        "replay_level": 2,
    },
    {
        "id": "sc_19_validator_reject",
        "title": "19. Validator Rejection (solution_ngram)",
        "category": "Hint Pipeline",
        "provenance": "colab_replay",
        "description": "Actual Colab v2 attempt-0 rejection on code_006 (understand_plan L2) due to solution_ngram.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "replay",
        "seed": 42,
        "task_id": "code_006",
        "operation": "understand_plan",
        "replay_level": 2,
    },
    {
        "id": "sc_20_hint_regeneration",
        "title": "20. Retry Feedback & Regeneration",
        "category": "Hint Pipeline",
        "provenance": "colab_replay",
        "description": "Shows retry recovery where validator feedback fixed code_006 understand_plan L2 into accepted Qwen output.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "replay",
        "seed": 42,
        "task_id": "code_006",
        "operation": "understand_plan",
        "replay_level": 2,
    },
    {
        "id": "sc_21_template_fallback",
        "title": "21. Template Fallback (code_036 execute L2)",
        "category": "Hint Pipeline",
        "provenance": "colab_replay",
        "description": "Actual Colab v2 record where all 3 retries exhausted and assist/fallback.py supplied safe text.",
        "family": "A",
        "profile": "novice",
        "policy": "rule_adaptive",
        "mode": "replay",
        "seed": 42,
        "task_id": "code_036",
        "operation": "execute",
        "replay_level": 2,
    },
    {
        "id": "sc_22_unaided_transfer",
        "title": "22. Full Session -> Unaided Transfer Block",
        "category": "Transfer",
        "provenance": "behavioral_demo",
        "description": "4-task fixture finishing at TRANSFER_ASSESSMENT with 20 unaided paired repeats.",
        "family": "A",
        "profile": "novice",
        "policy": "linear_q",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
        "session_length": 4,
    },
    {
        "id": "sc_23_frozen_eval",
        "title": "23. Frozen Policy Evaluation (No Q-Updates)",
        "category": "Evaluation",
        "provenance": "colab_replay",
        "description": "Runs pre-trained LinUCB / Linear Q with weights & uncertainty bonus frozen.",
        "family": "A",
        "profile": "novice",
        "policy": "linucb",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
    },
    {
        "id": "sc_24_cross_family_demo",
        "title": "24. Cross-Family Comparison (A vs B vs C)",
        "category": "Transfer",
        "provenance": "colab_replay",
        "description": "Enables side-by-side comparison on the same tasks & profile across Families A, B, and C.",
        "family": "A",
        "profile": "novice",
        "policy": "linear_q",
        "mode": "auto",
        "seed": 42,
        "task_id": "code_001",
        "operation": "execute",
        "compare_families": True,
    },
]


ASSISTANCE_OPTIONS_META = [
    {"level": 0, "button_label": "L0: Try Independently", "short": "Try Independently"},
    {"level": 1, "button_label": "L1: Give Me a Clue", "short": "Give Me a Clue"},
    {"level": 2, "button_label": "L2: Explain the Concept", "short": "Explain the Concept"},
    {"level": 3, "button_label": "L3: Guide Me Step by Step", "short": "Guide Me Step by Step"},
    {"level": 4, "button_label": "L4: Show Complete Solution", "short": "Show Complete Solution"},
]

PROVENANCE_LABELS = {
    "qwen": "Recorded Qwen hint",
    "handwritten": "Handwritten hint",
    "fallback": "Fallback hint",
    "unaided": "Independent prompt (L0)",
    "missing": "Unavailable",
}


def build_assistance_options(
    op: str,
    op_cap: int,
    recommended_level: int,
) -> List[Dict[str, Any]]:
    op_nice = op.replace("_", "/")
    out = []
    for item in ASSISTANCE_OPTIONS_META:
        lv = item["level"]
        locked = lv > op_cap
        out.append({
            "level": lv,
            "button_label": item["button_label"],
            "short": item["short"],
            "enabled": not locked,
            "locked": locked,
            "recommended": (lv == recommended_level) and not locked,
            "lock_reason": f"Locked: '{op_nice}' caps assistance at L{op_cap}." if locked else None,
        })
    return out


def infer_operation_from_query(question_text: str, task_ops: List[str], default_op: str) -> str:
    q = question_text.lower()
    if any(w in q for w in ("explain", "why does", "conceptual", "meaning of")):
        return "explain" if "explain" in task_ops or True else default_op
    if any(w in q for w in ("debug", "verify", "bug", "error", "fix ", "test case")):
        return "debug_verify"
    if any(w in q for w in ("plan", "approach", "strategy", "understand")):
        return "understand_plan"
    if any(w in q for w in ("implement", "write a function", "write code", "solve", "code for")):
        return "execute"
    return default_op


def is_followup_guidance_query(question_text: str) -> bool:
    q = question_text.strip().lower()
    cues = (
        "more guidance",
        "more help",
        "another hint",
        "next hint",
        "more clue",
        "clue",
        "explain further",
        "step by step",
        "complete solution",
        "full solution",
        "show solution",
        "still confused",
        "still stuck",
        "don't understand",
        "do not understand",
        "help me more",
    )
    return len(q) <= 120 and any(c in q for c in cues)


def _make_snapshot(
    event_id: str,
    sess: Dict[str, Any],
    task: Dict[str, Any],
    op: str,
    obs_before: List[int],
    obs_after: List[int],
    valid_actions: List[int],
    action_id: int,
    policy_info: Dict[str, Any],
    requested_level: int,
    capped_level: int,
    actual_level: Optional[int],
    hint_obj: Dict[str, Any],
    km_before: Dict[str, Any],
    km_after: Dict[str, Any],
    mastery_before: float,
    tdmg_before: float,
    reward_parts: Dict[str, Any],
    attempt_info: Optional[Dict[str, Any]],
    transfer_info: Dict[str, Any],
    hint_pipeline_trace: Optional[Dict[str, Any]] = None,
    user_requested_level: Optional[int] = None,
    policy_recommended_level: Optional[int] = None,
) -> Dict[str, Any]:
    env: ConfiguredEnv = sess["env"]
    op_cap = env.operation_caps[op]
    masked_reasons = {
        str(a): f"L{a % 5} > {op} cap L{op_cap}"
        for a in range(10)
        if a not in valid_actions
    }
    rec_route = "HUMAN_FIRST" if (action_id // 5) == 0 else "AI_FIRST"
    rec_lvl = capped_level if policy_recommended_level is None else policy_recommended_level
    lvl_key = 0 if actual_level is None else int(actual_level)
    return {
        "event_id": event_id,
        "task_index": env.current_task_idx,
        "total_tasks": len(env.tasks),
        "task_id": task["task_id"],
        "domain": task["domain"],
        "operation": op,
        "difficulty": task.get("difficulty", 2),
        "decision": {
            "policy": sess["policy_name"],
            "is_recorded_benchmark_policy": sess["policy_name"] in RECORDED_BENCHMARK_POLICIES,
            "route": rec_route,
            "policy_recommended_route": rec_route,
            "policy_recommended_level": rec_lvl,
            "user_requested_level": user_requested_level,
            "action_id": action_id,
            "requested_level": requested_level,
            "capped_level": capped_level,
            "actual_level": actual_level,
            "op_cap": op_cap,
            "obs_before": list(obs_before),
            "obs_after": list(obs_after),
            "state_labels": STATE_LABELS,
            "valid_actions": list(valid_actions),
            "masked_reasons": masked_reasons,
            "policy_inspector": policy_info,
            "attempt": attempt_info,
        },
        "knowledge": {
            "before": km_before,
            "after": km_after,
            "coding_before": km_before["domain_estimates"]["coding"],
            "coding_after": km_after["domain_estimates"]["coding"],
            "science_before": km_before["domain_estimates"]["science"],
            "science_after": km_after["domain_estimates"]["science"],
            "level_weight_used": KnowledgeEstimator.LEVEL_WEIGHTS[str(lvl_key)]
            if hasattr(KnowledgeEstimator, "LEVEL_WEIGHTS") and str(lvl_key) in KnowledgeEstimator.LEVEL_WEIGHTS
            else KnowledgeEstimator.LEVEL_WEIGHTS.get(lvl_key, 1.0),
            "researcher_private": {
                "mastery_before_pct": round(mastery_before * 100.0, 2),
                "mastery_after_pct": round(float(env.learner._mastery) * 100.0, 2),
                "dependence_pct": round(float(env.learner._dependence) * 100.0, 1),
                "transfer_damage_before_pct": round(tdmg_before * 100.0, 2),
                "transfer_damage_after_pct": round(float(env.learner._transfer_damage) * 100.0, 2),
            },
        },
        "hint_pipeline": hint_pipeline_trace or {
            "task_id": task["task_id"],
            "operation": op,
            "level": lvl_key,
            "hint": hint_obj,
        },
        "reward": reward_parts,
        "transfer": transfer_info,
    }


def _evaluate_roleplay_submission(
    task: Dict[str, Any],
    user_answer: str,
    user_label: Optional[str],
    self_outcome: Optional[str],
) -> Dict[str, Any]:
    """Honestly evaluate or accept user-supplied role-play attempt outcome without fake grading."""
    if task["domain"] == "science":
        gold_label = (task.get("gold") or {}).get("label")
        if user_label and user_label in {"SUPPORT", "CONTRADICT"} and gold_label:
            matched = user_label.upper() == gold_label.upper()
            return {
                "success": matched,
                "grading_type": "label_check",
                "grading_note": f"Label check (interactive demo): submitted '{user_label}', dataset gold is '{gold_label}'. Reasoning text is not semantically graded.",
            }
        if self_outcome in {"succeeded", "failed"}:
            return {
                "success": self_outcome == "succeeded",
                "grading_type": "user_supplied",
                "grading_note": "Outcome self-reported by user (not auto-graded).",
            }
        return {
            "success": False,
            "grading_type": "user_supplied",
            "grading_note": "Marked uncertain / unsolved by user.",
        }

    # Coding domain: check Python AST syntax if code was typed; functional unit tests do not execute unsafely
    if self_outcome in {"succeeded", "failed"}:
        syntax_note = ""
        if user_answer.strip():
            try:
                ast.parse(user_answer)
                syntax_note = "Python syntax valid (AST parsed; functional tests not executed in UI). "
            except SyntaxError as exc:
                syntax_note = f"Python SyntaxError at line {exc.lineno}. "
        return {
            "success": self_outcome == "succeeded",
            "grading_type": "user_supplied",
            "grading_note": syntax_note + "Outcome self-reported for interactive role-play (not official benchmark accuracy).",
        }
    return {
        "success": False,
        "grading_type": "user_supplied",
        "grading_note": "No test runner executed; treated as incomplete attempt awaiting assistance.",
    }


def create_tutor_session(
    family: str,
    profile: str,
    policy_name: str,
    mode: str,
    seed: int,
    session_length: int,
    train_episodes: int,
    transfer_repeats: int,
    freeze_policy: bool,
    all_tasks: Dict[str, Any],
    hint_lookup: Callable[[Dict[str, Any], str, int], Dict[str, Any]],
    solutions_by_task: Dict[str, str],
    inspect_fn: Callable[[str, str, int], Dict[str, Any]],
    task_id: Optional[str] = None,
    operation: Optional[str] = None,
    replay_level: Optional[int] = None,
    compare_families: bool = False,
    domain_filter: Optional[str] = None,
) -> Dict[str, Any]:
    pool = session_pool(all_tasks, domain=domain_filter if domain_filter in {"coding", "science"} else None)
    rng = np.random.default_rng(seed)

    if task_id and task_id in all_tasks and not task_id.endswith("_T"):
        t_first = copy.deepcopy(all_tasks[task_id])
        if operation and operation in VALID_OPERATIONS:
            t_first["operations"] = [{"op": operation, "label_source": "selected"}]
        others = [t for t in pool if t["task_id"] != task_id]
        rest = draw_session(others, rng, n=max(0, session_length - 1))
        tasks_seq = [t_first] + rest
    else:
        tasks_seq = draw_session(pool, rng, n=session_length)

    pol = train_fresh_policy(
        family=family,
        profile=profile,
        policy_name=policy_name,
        all_tasks=all_tasks,
        train_episodes=train_episodes if freeze_policy else 0,
        seed=seed,
        pool=session_pool(all_tasks),
    )
    if not freeze_policy and hasattr(pol, "unfreeze"):
        pol.unfreeze()

    rw = reward_for({"policy": {"name": policy_name}, "reward": {}})
    env = ConfiguredEnv(
        tasks_seq,
        reward=rw,
        transfer_repeats=transfer_repeats,
        profile=profile,
        family=family,
        seed=seed,
        all_tasks=all_tasks,
    )
    obs0 = env.reset()
    pre_transfer = float(env.pre_transfer or 0.0)

    tutor_id = str(uuid.uuid4())[:10]
    messages: List[Dict[str, Any]] = []
    snapshots: Dict[str, Dict[str, Any]] = {}

    if mode == "replay":
        tid = task_id or tasks_seq[0]["task_id"]
        op = operation or env._get_current_operation(tasks_seq[0])
        lv = 2 if replay_level is None else int(replay_level)
        insp = inspect_fn(tid, op, lv)
        task_obj = all_tasks[tid]
        ev_id = "evt_replay_0"
        km0 = extract_knowledge_matrix(env.estimator)
        hint_obj = insp["final_hint"]
        messages.extend([
            {
                "id": "msg_r0",
                "event_id": ev_id,
                "role": "system",
                "title": "Historical Colab v2 Replay",
                "text": f"Replaying recorded Qwen/Qwen3-0.6B generation trace for {tid} ({op} · L{lv}).",
            },
            {
                "id": "msg_r1",
                "event_id": ev_id,
                "role": "student",
                "title": "Dataset Task Prompt",
                "text": task_obj.get("prompt", ""),
            },
            {
                "id": "msg_r2",
                "event_id": ev_id,
                "role": "assistant",
                "title": f"Recorded Tutor Output (L{lv} · source={hint_obj.get('source')})",
                "text": hint_obj.get("text", ""),
                "meta": {
                    "route": "COLAB_REPLAY",
                    "actual_level": lv,
                    "source": hint_obj.get("source"),
                    "compliant": hint_obj.get("compliant"),
                    "leakage_flag": hint_obj.get("leakage_flag"),
                },
            },
        ])
        snapshots[ev_id] = _make_snapshot(
            event_id=ev_id,
            sess={"env": env, "policy_name": policy_name},
            task=task_obj,
            op=op,
            obs_before=obs0,
            obs_after=obs0,
            valid_actions=env.get_valid_actions(),
            action_id=lv,
            policy_info={"policy": "colab_replay", "reason": "Historical Colab generation archive replay."},
            requested_level=lv,
            capped_level=min(lv, env.operation_caps[op]),
            actual_level=lv,
            hint_obj=hint_obj,
            km_before=km0,
            km_after=km0,
            mastery_before=float(env.learner._mastery),
            tdmg_before=float(env.learner._transfer_damage),
            reward_parts={"progress_term": 0.0, "takeover_term": 0.0, "full_assist_term": 0.0, "transfer_term": 0.0, "step_reward": 0.0, "cumulative_reward": 0.0},
            attempt_info=None,
            transfer_info={"pre_transfer": round(pre_transfer * 100.0, 2), "post_transfer": round(pre_transfer * 100.0, 2), "transfer_gain_pp": 0.0},
            hint_pipeline_trace=insp,
        )
        state = "SESSION_COMPLETED"
    else:
        messages.append({
            "id": "msg_welcome",
            "event_id": "evt_init",
            "role": "assistant",
            "title": "AI Tutor",
            "text": "Ask me a coding or science question. I'll help you at the level of guidance you need.",
        })
        snapshots["evt_init"] = {
            "event_id": "evt_init",
            "neutral": True,
            "task_index": 0,
            "total_tasks": len(tasks_seq),
            "task_id": None,
            "domain": None,
            "operation": None,
            "difficulty": None,
            "decision": None,
            "knowledge": {
                "before": extract_knowledge_matrix(env.estimator),
                "after": extract_knowledge_matrix(env.estimator),
                "coding_before": 0.5,
                "coding_after": 0.5,
                "science_before": 0.5,
                "science_after": 0.5,
                "level_weight_used": None,
                "researcher_private": {
                    "mastery_before_pct": round(float(env.learner._mastery) * 100.0, 2),
                    "mastery_after_pct": round(float(env.learner._mastery) * 100.0, 2),
                    "dependence_pct": round(float(env.learner._dependence) * 100.0, 1),
                    "transfer_damage_before_pct": round(float(env.learner._transfer_damage) * 100.0, 2),
                    "transfer_damage_after_pct": round(float(env.learner._transfer_damage) * 100.0, 2),
                },
            },
            "hint_pipeline": None,
            "reward": None,
            "transfer": {
                "pre_transfer": round(pre_transfer * 100.0, 2),
                "post_transfer": None,
                "transfer_gain_pp": 0.0,
            },
        }
        state = "AWAITING_QUESTION"

    sess_obj: Dict[str, Any] = {
        "id": tutor_id,
        "family": family,
        "profile": profile,
        "policy_name": policy_name,
        "mode": mode,
        "seed": seed,
        "session_length": len(tasks_seq),
        "train_episodes": train_episodes,
        "transfer_repeats": transfer_repeats,
        "freeze_policy": freeze_policy,
        "compare_families": compare_families,
        "env": env,
        "policy": pol,
        "tasks": tasks_seq,
        "state": state,
        "waiting_for_student_answer": False,
        "composer_prompt": "",
        "active_task_ctx": None,
        "pre_transfer": pre_transfer,
        "post_transfer": None,
        "cumulative_reward": 0.0,
        "assist_spent": 0,
        "delivered_levels": [],
        "messages": messages,
        "snapshots": snapshots,
        "active_event_id": messages[-1]["event_id"],
        "hint_lookup": hint_lookup,
        "inspect_fn": inspect_fn,
        "solutions_by_task": solutions_by_task,
        "all_tasks": all_tasks,
    }

    # Auto-launch first task immediately when session starts via scenario preset (except blank interactive wait)
    if task_id and mode != "replay":
        ask_question_in_session(sess_obj, all_tasks[task_id]["prompt"], matched_task=all_tasks[task_id], op_override=operation)

    return sess_obj


def ask_question_in_session(
    sess: Dict[str, Any],
    question_text: str,
    matched_task: Dict[str, Any],
    op_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Process a matched task question into ROUTE_SELECTED -> AWAITING_* state cleanly."""
    env: ConfiguredEnv = sess["env"]
    idx = env.current_task_idx
    if idx >= len(env.tasks):
        sess["state"] = "TRANSFER_ASSESSMENT"
        return format_tutor_state(sess)

    # Ensure current slot uses matched_task without altering transfer length or RNG
    task_copy = copy.deepcopy(matched_task)
    if op_override and op_override in VALID_OPERATIONS:
        task_copy["operations"] = [{"op": op_override, "label_source": "selected"}]
    env.tasks[idx] = task_copy

    op = env._get_current_operation(task_copy)
    op_cap = env.operation_caps[op]
    obs_before = env._get_obs()
    valid_actions = env.get_valid_actions()
    action_id = int(sess["policy"].get_action(obs_before, valid_actions=valid_actions, is_training=not sess["freeze_policy"]))
    pol_info = inspect_policy_decision(
        policy_name=sess["policy_name"],
        pol=sess["policy"],
        obs=obs_before,
        valid_actions=valid_actions,
        chosen_action=action_id,
        is_training=not sess["freeze_policy"],
    )

    route = action_id // 5  # 0 = HUMAN_FIRST, 1 = AI_FIRST
    requested_level = action_id % 5
    capped_level = min(requested_level, op_cap)
    km_before = extract_knowledge_matrix(env.estimator)
    mastery_before = float(env.learner._mastery)
    tdmg_before = float(env.learner._transfer_damage)

    ev_id = f"evt_q_{idx + 1}"
    sess["messages"].append({
        "id": f"msg_s_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "student",
        "title": f"Student · Task {idx + 1}/{len(env.tasks)} ({task_copy['task_id']})",
        "text": question_text,
        "meta": {"domain": task_copy["domain"], "operation": op, "difficulty": task_copy["difficulty"]},
    })

    if sess["mode"] == "roleplay":
        # Interactive conversational exploration mode: DO NOT force answer submission!
        rec_route = "HUMAN_FIRST" if route == 0 else "AI_FIRST"
        rec_level = capped_level
        options = build_assistance_options(op, op_cap, rec_level)
        sess["active_task_ctx"] = {
            "task": task_copy,
            "op": op,
            "op_cap": op_cap,
            "obs_before": obs_before,
            "valid_actions": valid_actions,
            "action_id": action_id,
            "policy_info": pol_info,
            "route": route,
            "requested_level": requested_level,
            "capped_level": capped_level,
            "km_start": km_before,
            "mastery_start": mastery_before,
            "tdmg_start": tdmg_before,
            "stage": 1,
            "stage1_res": None,
            "last_selected_level": None,
        }
        cap_note = (
            f" Note: Full assistance is unavailable during {op.replace('_', ' ')} (max Level {op_cap})."
            if op_cap < 4
            else ""
        )
        sess["messages"].append({
            "id": f"msg_a_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "assistant",
            "title": "AI Tutor",
            "text": f"How would you like to explore this problem?\nPolicy recommendation: {rec_route} · L{rec_level}.{cap_note}",
            "meta": {
                "route": rec_route,
                "policy_recommended_level": rec_level,
                "op": op,
                "op_cap": op_cap,
                "assistance_options": options,
            },
        })
        sess["state"] = "EXPLORING_QUESTION"
        sess["waiting_for_student_answer"] = False
        sess["composer_prompt"] = "Ask a follow-up question, pick a guidance level above, or submit an optional attempt."
        sess["snapshots"][ev_id] = _make_snapshot(
            event_id=ev_id,
            sess=sess,
            task=task_copy,
            op=op,
            obs_before=obs_before,
            obs_after=obs_before,
            valid_actions=valid_actions,
            action_id=action_id,
            policy_info=pol_info,
            requested_level=requested_level,
            capped_level=capped_level,
            actual_level=None,
            hint_obj=sess["hint_lookup"](task_copy, op, rec_level),
            km_before=km_before,
            km_after=km_before,
            mastery_before=mastery_before,
            tdmg_before=tdmg_before,
            reward_parts={
                "progress_term": 0.0,
                "takeover_term": 0.0,
                "full_assist_term": 0.0,
                "transfer_term": 0.0,
                "step_reward": 0.0,
                "cumulative_reward": round(sess["cumulative_reward"], 4),
            },
            attempt_info=None,
            transfer_info={
                "pre_transfer": round(sess["pre_transfer"] * 100.0, 2),
                "post_transfer": None,
                "transfer_gain_pp": 0.0,
            },
            hint_pipeline_trace=sess["inspect_fn"](task_copy["task_id"], op, rec_level),
            user_requested_level=None,
            policy_recommended_level=rec_level,
        )
    elif route == 0:
        # Automated simulator HUMAN_FIRST: request independent attempt L0 first, no hint delivered yet
        sess["active_task_ctx"] = {
            "task": task_copy,
            "op": op,
            "op_cap": op_cap,
            "obs_before": obs_before,
            "valid_actions": valid_actions,
            "action_id": action_id,
            "policy_info": pol_info,
            "route": 0,
            "requested_level": requested_level,
            "capped_level": capped_level,
            "km_start": km_before,
            "mastery_start": mastery_before,
            "tdmg_start": tdmg_before,
            "stage": 1,
            "stage1_res": None,
        }
        hint_0 = sess["hint_lookup"](task_copy, op, 0)
        cap_note = f" (Full assistance unavailable during {op.replace('_', ' ')}.)" if op_cap < 4 else ""
        sess["messages"].append({
            "id": f"msg_a_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "assistant",
            "title": "AI Tutor · Human-First Route",
            "text": f"Let's start with your own approach before using AI assistance.{cap_note}\nTask focus ({op.replace('_', ' ')}): try solving this step independently first.",
            "meta": {"route": "HUMAN_FIRST", "requested_level": requested_level, "actual_level": 0, "op_cap": op_cap},
        })
        sess["state"] = "AWAITING_INDEPENDENT_ATTEMPT"
        sess["waiting_for_student_answer"] = False
        sess["composer_prompt"] = "Click Next Step to submit an independent attempt (L0)."
        sess["snapshots"][ev_id] = _make_snapshot(
            event_id=ev_id,
            sess=sess,
            task=task_copy,
            op=op,
            obs_before=obs_before,
            obs_after=obs_before,
            valid_actions=valid_actions,
            action_id=action_id,
            policy_info=pol_info,
            requested_level=requested_level,
            capped_level=capped_level,
            actual_level=0,
            hint_obj=hint_0,
            km_before=km_before,
            km_after=km_before,
            mastery_before=mastery_before,
            tdmg_before=tdmg_before,
            reward_parts={"progress_term": 0.0, "takeover_term": 0.0, "full_assist_term": 0.0, "transfer_term": 0.0, "step_reward": 0.0, "cumulative_reward": round(sess["cumulative_reward"], 4)},
            attempt_info=None,
            transfer_info={"pre_transfer": round(sess["pre_transfer"] * 100.0, 2), "post_transfer": None, "transfer_gain_pp": 0.0},
            hint_pipeline_trace=sess["inspect_fn"](task_copy["task_id"], op, capped_level),
        )
    else:
        # AI_FIRST: immediately deliver capped_level assistance (if >0), then wait for single assisted attempt
        actual_lvl = capped_level
        hint_obj = sess["hint_lookup"](task_copy, op, actual_lvl)
        insp = sess["inspect_fn"](task_copy["task_id"], op, actual_lvl)
        sess["active_task_ctx"] = {
            "task": task_copy,
            "op": op,
            "op_cap": op_cap,
            "obs_before": obs_before,
            "valid_actions": valid_actions,
            "action_id": action_id,
            "policy_info": pol_info,
            "route": 1,
            "requested_level": requested_level,
            "capped_level": capped_level,
            "km_start": km_before,
            "mastery_start": mastery_before,
            "tdmg_start": tdmg_before,
            "stage": 2,
            "stage1_res": None,
            "delivered_hint": hint_obj,
        }
        level_words = {0: "Independent", 1: "Reflective cue", 2: "Conceptual hint", 3: "Partial scaffold", 4: "Full assistance"}
        cap_msg = f" (Requested L{requested_level}, capped to L{capped_level} for {op}.)" if requested_level > op_cap else ""
        sess["messages"].append({
            "id": f"msg_a_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "assistant",
            "title": f"AI Tutor · AI-First Route (L{actual_lvl} {level_words[actual_lvl]})",
            "text": f"{level_words[actual_lvl]} selected.{cap_msg}\n\n{hint_obj['text']}",
            "meta": {"route": "AI_FIRST", "requested_level": requested_level, "actual_level": actual_lvl, "source": hint_obj.get("source"), "op_cap": op_cap},
        })
        sess["state"] = "AWAITING_ASSISTED_ATTEMPT"
        sess["waiting_for_student_answer"] = False
        sess["composer_prompt"] = "Click Next Step to submit your attempt with this guidance."
        sess["snapshots"][ev_id] = _make_snapshot(
            event_id=ev_id,
            sess=sess,
            task=task_copy,
            op=op,
            obs_before=obs_before,
            obs_after=obs_before,
            valid_actions=valid_actions,
            action_id=action_id,
            policy_info=pol_info,
            requested_level=requested_level,
            capped_level=capped_level,
            actual_level=actual_lvl,
            hint_obj=hint_obj,
            km_before=km_before,
            km_after=km_before,
            mastery_before=mastery_before,
            tdmg_before=tdmg_before,
            reward_parts={"progress_term": 0.0, "takeover_term": 0.0, "full_assist_term": 0.0, "transfer_term": 0.0, "step_reward": 0.0, "cumulative_reward": round(sess["cumulative_reward"], 4)},
            attempt_info=None,
            transfer_info={"pre_transfer": round(sess["pre_transfer"] * 100.0, 2), "post_transfer": None, "transfer_gain_pp": 0.0},
            hint_pipeline_trace=insp,
        )

    sess["active_event_id"] = ev_id
    return format_tutor_state(sess)


def _finalize_task(sess: Dict[str, Any], ctx: Dict[str, Any], final_res: Dict[str, Any], second_res: Optional[Dict[str, Any]]) -> None:
    """Finish counters, reward, knowledge snapshot, and move task index cleanly matching rl/env.py."""
    env: ConfiguredEnv = sess["env"]
    task = ctx["task"]
    op = ctx["op"]
    route = ctx["route"]
    capped_level = ctx["capped_level"]
    results = [r for r in (ctx.get("stage1_res"), second_res) if r is not None]
    if not results:
        results = [final_res]

    assistance_used = (route == 0 and second_res is not None) or (route == 1 and capped_level > 0)
    actual_level = capped_level if assistance_used else 0
    success = bool(results[-1]["success"])
    total_time = round(sum(r["time"] for r in results), 2)
    frustrated = any(r["frustrated"] for r in results)
    abandoned = any(r["abandoned"] for r in results)
    copied = any(r["copied"] for r in results)

    env.time_total += total_time
    env.copy_count += int(copied)
    env.abandoned_count += int(abandoned)
    env.attempt_count += 1
    env.learner_attempt_count += len(results)
    if assistance_used:
        env.help_seeking_count += 1
    if frustrated:
        env.frustration_count += 1
    env.current_task_idx += 1
    done = env.current_task_idx >= len(env.tasks)

    op_pen = 0.1 if env.uniform_penalty else OP_PENALTY[op]
    prog_term = env.w["progress"] * (1.0 if success else 0.0)
    take_term = -env.w["takeover"] * actual_level * op_pen
    full_term = -env.w["full_assist"] if actual_level == 4 else 0.0
    post_t = env._evaluate_transfer() if done else None
    trans_term = env.w["transfer"] * (post_t - env.pre_transfer) if (done and env.pre_transfer is not None and post_t is not None) else 0.0
    step_reward = prog_term + take_term + full_term + trans_term

    obs_after = env._get_obs()
    if not sess["freeze_policy"] and hasattr(sess["policy"], "update"):
        vnext = env.get_valid_actions() if not done else []
        try:
            sess["policy"].update(ctx["obs_before"], ctx["action_id"], step_reward, obs_after, done, vnext)
        except TypeError:
            sess["policy"].update(ctx["obs_before"], ctx["action_id"], step_reward, obs_after, done)

    sess["cumulative_reward"] += float(step_reward)
    sess["assist_spent"] += actual_level
    sess["delivered_levels"].append(actual_level)
    km_after = extract_knowledge_matrix(env.estimator)
    hint_obj = ctx.get("delivered_hint") or sess["hint_lookup"](task, op, actual_level)

    ev_id = f"evt_done_{env.current_task_idx}"
    reward_parts = {
        "progress_term": round(prog_term, 4),
        "takeover_term": round(take_term, 4),
        "full_assist_term": round(full_term, 4),
        "transfer_term": round(trans_term, 4),
        "step_reward": round(step_reward, 4),
        "cumulative_reward": round(sess["cumulative_reward"], 4),
    }
    if post_t is not None:
        sess["post_transfer"] = post_t
    cur_t = post_t if post_t is not None else env._evaluate_transfer()
    transfer_info = {
        "pre_transfer": round(sess["pre_transfer"] * 100.0, 2),
        "post_transfer": round((cur_t or sess["pre_transfer"]) * 100.0, 2),
        "transfer_gain_pp": round(((cur_t or sess["pre_transfer"]) - sess["pre_transfer"]) * 100.0, 2),
    }

    c_before = ctx["km_start"]["domain_estimates"]["coding"]
    c_after = km_after["domain_estimates"]["coding"]
    s_before = ctx["km_start"]["domain_estimates"]["science"]
    s_after = km_after["domain_estimates"]["science"]

    sess["messages"].append({
        "id": f"msg_c_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "system",
        "title": f"Task {env.current_task_idx}/{len(env.tasks)} Completed",
        "text": (
            f"Outcome: {'Succeeded' if success else 'Unsuccessful'} · Actual Level: L{actual_level} · "
            f"Coding K: {c_before:.2f} -> {c_after:.2f} · Science K: {s_before:.2f} -> {s_after:.2f} · Reward: {step_reward:+.3f}"
        ),
        "meta": {"completed_task": True, "task_id": task["task_id"], "op": op, "actual_level": actual_level, "success": success},
    })

    sess["snapshots"][ev_id] = _make_snapshot(
        event_id=ev_id,
        sess=sess,
        task=task,
        op=op,
        obs_before=ctx["obs_before"],
        obs_after=obs_after,
        valid_actions=ctx["valid_actions"],
        action_id=ctx["action_id"],
        policy_info=ctx["policy_info"],
        requested_level=ctx["requested_level"],
        capped_level=ctx["capped_level"],
        actual_level=actual_level,
        hint_obj=hint_obj,
        km_before=ctx["km_start"],
        km_after=km_after,
        mastery_before=ctx["mastery_start"],
        tdmg_before=ctx["tdmg_start"],
        reward_parts=reward_parts,
        attempt_info={"results": results, "success": success, "time": total_time, "frustrated": frustrated, "abandoned": abandoned, "copied": copied},
        transfer_info=transfer_info,
        hint_pipeline_trace=sess["inspect_fn"](task["task_id"], op, actual_level),
    )
    sess["active_event_id"] = ev_id
    sess["waiting_for_student_answer"] = False
    sess["active_task_ctx"] = None
    sess["state"] = "TRANSFER_ASSESSMENT" if done else "TASK_COMPLETED"


def step_tutor_next(
    sess: Dict[str, Any],
    student_answer: Optional[str] = None,
    user_label: Optional[str] = None,
    self_outcome: Optional[str] = None,
) -> Dict[str, Any]:
    """Advance the conversational state machine by exactly one valid transition."""
    env: ConfiguredEnv = sess["env"]
    state = sess["state"]

    # Guard against duplicate Next Step clicks while awaiting manual user input in roleplay mode
    if sess["mode"] == "roleplay" and sess["waiting_for_student_answer"] and not (student_answer or user_label or self_outcome):
        return format_tutor_state(sess)

    if state in {"AWAITING_INDEPENDENT_ATTEMPT", "AWAITING_ASSISTED_ATTEMPT"}:
        ctx = sess["active_task_ctx"]
        if not ctx:
            return format_tutor_state(sess)
        task = ctx["task"]
        op = ctx["op"]
        is_stage1 = state == "AWAITING_INDEPENDENT_ATTEMPT"
        attempt_level = 0 if is_stage1 else ctx["capped_level"]

        # In roleplay mode, first click of Next Step unlocks the composer and asks for student's response
        if sess["mode"] == "roleplay" and not sess["waiting_for_student_answer"]:
            sess["waiting_for_student_answer"] = True
            sess["composer_prompt"] = (
                "Your turn — submit your independent approach."
                if is_stage1
                else f"Your turn — submit your solution after Level {attempt_level} guidance."
            )
            return format_tutor_state(sess)

        # Resolve outcome (genuine simulator RNG in auto mode vs role-play user input)
        if sess["mode"] == "auto":
            res = env.learner.attempt(task, op, attempt_level, hint=ctx.get("delivered_hint", {}).get("text") if attempt_level > 0 else None)
            env.estimator.update(domain=task["domain"], operation=op, success=bool(res["success"]), level=attempt_level)
            outcome_text = (
                f"Simulated learner attempted the task (L{attempt_level}).\n"
                f"Simulated outcome: {'successful' if res['success'] else 'unsuccessful'}"
                + (" (abandoned)" if res["abandoned"] else "")
                + (" (frustrated)" if res["frustrated"] else "")
                + (" (copied L4)" if res["copied"] else "")
                + f" · Time: {res['time']}s."
            )
            sess["messages"].append({
                "id": f"msg_sim_{len(sess['messages'])}",
                "event_id": sess["active_event_id"],
                "role": "system",
                "title": f"Simulated Learner Event (Family {sess['family']})",
                "text": outcome_text,
            })
        else:
            eval_r = _evaluate_roleplay_submission(task, student_answer or "", user_label, self_outcome)
            env.learner._attempts += 1
            if env.learner.family == "C" and env.learner._attempts > 1:
                env.learner._mastery *= 0.985
            if env.learner.family == "A" and attempt_level >= 3:
                env.learner._transfer_damage += 0.025 * (attempt_level - 2)
                if attempt_level == 4:
                    env.learner._transfer_damage += 0.025 * env.learner._dependence
            if eval_r["success"]:
                if env.learner.family == "C":
                    env.learner._mastery += 0.045 * (1.0 - env.learner._mastery)
                elif attempt_level <= 2:
                    env.learner._mastery += 0.025 * (1.0 - env.learner._mastery)
            env.learner._mastery = max(0.01, min(0.99, env.learner._mastery))
            env.estimator.update(domain=task["domain"], operation=op, success=bool(eval_r["success"]), level=attempt_level)
            res = {
                "success": bool(eval_r["success"]),
                "time": 35.0,
                "frustrated": False,
                "abandoned": False,
                "copied": bool(attempt_level == 4 and eval_r["success"]),
            }
            sess["messages"].append({
                "id": f"msg_u_{len(sess['messages'])}",
                "event_id": sess["active_event_id"],
                "role": "student",
                "title": f"Student Attempt (L{attempt_level})",
                "text": (student_answer or f"Claim verdict: {user_label or self_outcome}").strip(),
                "meta": {"grading_note": eval_r["grading_note"]},
            })
            sess["waiting_for_student_answer"] = False

        # Branching after outcome
        if is_stage1:
            ctx["stage1_res"] = res
            if res["success"] or res["abandoned"] or ctx["capped_level"] == 0:
                _finalize_task(sess, ctx, res, second_res=None)
            else:
                # Independent attempt failed -> conditional assistance delivered next!
                capped = ctx["capped_level"]
                hint_obj = sess["hint_lookup"](task, op, capped)
                insp = sess["inspect_fn"](task["task_id"], op, capped)
                ctx["delivered_hint"] = hint_obj
                ctx["stage"] = 2
                ev_id = f"evt_assist_{env.current_task_idx + 1}"
                sess["messages"].append({
                    "id": f"msg_h_{len(sess['messages'])}",
                    "event_id": ev_id,
                    "role": "assistant",
                    "title": f"AI Tutor · Conditional Guidance (L{capped})",
                    "text": f"Assistance requested by routing policy (Level {capped}).\n\n{hint_obj['text']}",
                    "meta": {"route": "HUMAN_FIRST", "actual_level": capped, "source": hint_obj.get("source"), "op_cap": ctx["op_cap"]},
                })
                sess["snapshots"][ev_id] = _make_snapshot(
                    event_id=ev_id,
                    sess=sess,
                    task=task,
                    op=op,
                    obs_before=ctx["obs_before"],
                    obs_after=env._get_obs(),
                    valid_actions=ctx["valid_actions"],
                    action_id=ctx["action_id"],
                    policy_info=ctx["policy_info"],
                    requested_level=ctx["requested_level"],
                    capped_level=capped,
                    actual_level=capped,
                    hint_obj=hint_obj,
                    km_before=ctx["km_start"],
                    km_after=extract_knowledge_matrix(env.estimator),
                    mastery_before=ctx["mastery_start"],
                    tdmg_before=ctx["tdmg_start"],
                    reward_parts={"progress_term": 0.0, "takeover_term": 0.0, "full_assist_term": 0.0, "transfer_term": 0.0, "step_reward": 0.0, "cumulative_reward": round(sess["cumulative_reward"], 4)},
                    attempt_info={"stage1": res},
                    transfer_info={"pre_transfer": round(sess["pre_transfer"] * 100.0, 2), "post_transfer": None, "transfer_gain_pp": 0.0},
                    hint_pipeline_trace=insp,
                )
                sess["active_event_id"] = ev_id
                sess["state"] = "AWAITING_ASSISTED_ATTEMPT"
                sess["composer_prompt"] = f"Click Next Step to try again with Level {capped} guidance."
        else:
            _finalize_task(sess, ctx, res, second_res=res if ctx["route"] == 0 else None)

        return format_tutor_state(sess)

    if state == "TASK_COMPLETED":
        # Automatically load next task in the session!
        idx = env.current_task_idx
        if idx < len(env.tasks):
            next_t = env.tasks[idx]
            return ask_question_in_session(sess, next_t.get("prompt", ""), matched_task=next_t)
        sess["state"] = "TRANSFER_ASSESSMENT"
        return format_tutor_state(sess)

    if state == "TRANSFER_ASSESSMENT":
        post_t = float(sess["post_transfer"] if sess["post_transfer"] is not None else (env._evaluate_transfer() or sess["pre_transfer"]))
        gain_pp = round((post_t - sess["pre_transfer"]) * 100.0, 2)
        ev_id = "evt_transfer_final"
        sess["messages"].append({
            "id": f"msg_tr_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "assistant",
            "title": "Unaided Transfer Assessment Complete",
            "text": (
                f"Unaided assessment across {len(env.transfer_tasks)} paired transfer variants ({sess['transfer_repeats']} repeats/task, zero hints):\n"
                f"• Pre-session Transfer: {round(sess['pre_transfer'] * 100.0, 1)}%\n"
                f"• Post-session Transfer: {round(post_t * 100.0, 1)}% ({'+' if gain_pp >= 0 else ''}{gain_pp} pp)\n"
                f"• Total Assistance Delivered: {sess['assist_spent']} levels across {env.attempt_count} tasks\n"
                f"• Total Episode Reward: {round(sess['cumulative_reward'], 3)}"
            ),
            "meta": {"pre_transfer": round(sess["pre_transfer"] * 100.0, 2), "post_transfer": round(post_t * 100.0, 2), "gain_pp": gain_pp},
        })
        last_snap = list(sess["snapshots"].values())[-1] if sess["snapshots"] else None
        km_now = extract_knowledge_matrix(env.estimator)
        sess["snapshots"][ev_id] = _make_snapshot(
            event_id=ev_id,
            sess=sess,
            task=env.tasks[-1],
            op=env._get_current_operation(env.tasks[-1], len(env.tasks) - 1),
            obs_before=last_snap["decision"]["obs_before"] if last_snap else env._get_obs(),
            obs_after=env._get_obs(),
            valid_actions=last_snap["decision"]["valid_actions"] if last_snap else [],
            action_id=last_snap["decision"]["action_id"] if last_snap else 0,
            policy_info=last_snap["decision"]["policy_inspector"] if last_snap else {"policy": sess["policy_name"], "reason": "Final transfer completed."},
            requested_level=0,
            capped_level=0,
            actual_level=0,
            hint_obj={"level": 0, "source": "unaided", "text": "Transfer tasks are always unaided."},
            km_before=km_now,
            km_after=km_now,
            mastery_before=float(env.learner._mastery),
            tdmg_before=float(env.learner._transfer_damage),
            reward_parts=last_snap["reward"] if last_snap else {"progress_term": 0.0, "takeover_term": 0.0, "full_assist_term": 0.0, "transfer_term": 0.0, "step_reward": 0.0, "cumulative_reward": round(sess["cumulative_reward"], 4)},
            attempt_info=None,
            transfer_info={"pre_transfer": round(sess["pre_transfer"] * 100.0, 2), "post_transfer": round(post_t * 100.0, 2), "transfer_gain_pp": gain_pp},
        )
        sess["active_event_id"] = ev_id
        sess["state"] = "SESSION_COMPLETED"
        return format_tutor_state(sess)

    return format_tutor_state(sess)


def choose_assistance_level(sess: Dict[str, Any], level: int) -> Dict[str, Any]:
    """Deliver user-requested permitted hint option without updating knowledge or faking an attempt."""
    ctx = sess.get("active_task_ctx")
    if not ctx:
        raise ValueError("No active question in this session. Ask a question first.")
    task = ctx["task"]
    op = ctx["op"]
    op_cap = ctx["op_cap"]
    if level < 0 or level > 4:
        raise ValueError("Assistance level must be between 0 and 4.")
    if level > op_cap:
        raise ValueError(f"Level {level} is locked: operation '{op}' allows at most Level {op_cap}.")

    env: ConfiguredEnv = sess["env"]
    hint_obj = sess["hint_lookup"](task, op, level)
    provenance_lbl = PROVENANCE_LABELS.get(hint_obj.get("source", "qwen"), "Recorded hint")
    opt_meta = next((o for o in ASSISTANCE_OPTIONS_META if o["level"] == level), ASSISTANCE_OPTIONS_META[0])
    ctx["last_selected_level"] = level

    ev_id = f"evt_opt_{len(sess['messages'])}"
    sess["messages"].append({
        "id": f"msg_u_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "student",
        "title": "Student",
        "text": f"Selected {opt_meta['button_label']}",
    })

    if level == 0:
        reply_text = (
            "Try solving this problem on your own first—no substantive hint is shown at Level 0. "
            "Whenever you want, you can ask a follow-up question, choose another level below, or open the optional answer box."
        )
    else:
        reply_text = hint_obj["text"]

    next_options = build_assistance_options(op, op_cap, ctx["capped_level"])
    sess["messages"].append({
        "id": f"msg_a_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "assistant",
        "title": f"AI Tutor · L{level} ({opt_meta['short']})",
        "text": reply_text,
        "meta": {
            "route": "HUMAN_FIRST" if ctx["route"] == 0 else "AI_FIRST",
            "policy_recommended_level": ctx["capped_level"],
            "user_requested_level": level,
            "actual_level": level,
            "source": hint_obj.get("source"),
            "provenance_label": provenance_lbl,
            "op": op,
            "op_cap": op_cap,
            "assistance_options": next_options,
        },
    })

    km_now = extract_knowledge_matrix(env.estimator)
    obs_now = env._get_obs()
    sess["snapshots"][ev_id] = _make_snapshot(
        event_id=ev_id,
        sess=sess,
        task=task,
        op=op,
        obs_before=ctx["obs_before"],
        obs_after=obs_now,
        valid_actions=ctx["valid_actions"],
        action_id=ctx["action_id"],
        policy_info=ctx["policy_info"],
        requested_level=ctx["requested_level"],
        capped_level=ctx["capped_level"],
        actual_level=level,
        hint_obj=hint_obj,
        km_before=km_now,
        km_after=km_now,  # Viewing a hint never increments knowledge automatically
        mastery_before=float(env.learner._mastery),
        tdmg_before=float(env.learner._transfer_damage),
        reward_parts={
            "progress_term": 0.0,
            "takeover_term": 0.0,
            "full_assist_term": 0.0,
            "transfer_term": 0.0,
            "step_reward": 0.0,
            "cumulative_reward": round(sess["cumulative_reward"], 4),
        },
        attempt_info=None,
        transfer_info={
            "pre_transfer": round(sess["pre_transfer"] * 100.0, 2),
            "post_transfer": None,
            "transfer_gain_pp": 0.0,
        },
        hint_pipeline_trace=sess["inspect_fn"](task["task_id"], op, level),
        user_requested_level=level,
        policy_recommended_level=ctx["capped_level"],
    )
    sess["active_event_id"] = ev_id
    return format_tutor_state(sess)


def handle_followup_in_session(sess: Dict[str, Any], question_text: str) -> Dict[str, Any]:
    """Handle conversational follow-up requests cleanly while preserving history."""
    ctx = sess.get("active_task_ctx")
    if not ctx:
        return format_tutor_state(sess)
    env: ConfiguredEnv = sess["env"]
    task = ctx["task"]
    op = ctx["op"]
    op_cap = ctx["op_cap"]
    last_lvl = ctx.get("last_selected_level")
    if last_lvl is None:
        suggested = ctx["capped_level"]
    else:
        suggested = min(op_cap, int(last_lvl) + 1)

    ev_id = f"evt_fup_{len(sess['messages'])}"
    sess["messages"].append({
        "id": f"msg_u_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "student",
        "title": "Student",
        "text": question_text.strip(),
    })

    if last_lvl is not None and int(last_lvl) >= op_cap:
        text = (
            f"We have already reached Level {op_cap}, the maximum assistance permitted during "
            f"{op.replace('_', ' ')}. You can review the permitted guidance above, ask a new question, or voluntarily submit an attempt."
        )
    else:
        opt_name = ASSISTANCE_OPTIONS_META[suggested]["short"]
        cap_msg = f" Higher levels above L{op_cap} remain locked for {op.replace('_', ' ')}." if op_cap < 4 else ""
        text = f"Sure — choose any permitted guidance level below (I suggest Level {suggested}: {opt_name} next).{cap_msg}"

    options = build_assistance_options(op, op_cap, suggested)
    sess["messages"].append({
        "id": f"msg_a_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "assistant",
        "title": "AI Tutor",
        "text": text,
        "meta": {
            "route": "HUMAN_FIRST" if ctx["route"] == 0 else "AI_FIRST",
            "policy_recommended_level": ctx["capped_level"],
            "user_requested_level": None,
            "op": op,
            "op_cap": op_cap,
            "assistance_options": options,
        },
    })
    km_now = extract_knowledge_matrix(env.estimator)
    sess["snapshots"][ev_id] = _make_snapshot(
        event_id=ev_id,
        sess=sess,
        task=task,
        op=op,
        obs_before=ctx["obs_before"],
        obs_after=env._get_obs(),
        valid_actions=ctx["valid_actions"],
        action_id=ctx["action_id"],
        policy_info=ctx["policy_info"],
        requested_level=ctx["requested_level"],
        capped_level=ctx["capped_level"],
        actual_level=ctx.get("last_selected_level"),
        hint_obj=sess["hint_lookup"](task, op, suggested),
        km_before=km_now,
        km_after=km_now,
        mastery_before=float(env.learner._mastery),
        tdmg_before=float(env.learner._transfer_damage),
        reward_parts={
            "progress_term": 0.0,
            "takeover_term": 0.0,
            "full_assist_term": 0.0,
            "transfer_term": 0.0,
            "step_reward": 0.0,
            "cumulative_reward": round(sess["cumulative_reward"], 4),
        },
        attempt_info=None,
        transfer_info={"pre_transfer": round(sess["pre_transfer"] * 100.0, 2), "post_transfer": None, "transfer_gain_pp": 0.0},
        user_requested_level=None,
        policy_recommended_level=ctx["capped_level"],
    )
    sess["active_event_id"] = ev_id
    return format_tutor_state(sess)


def submit_voluntary_attempt(
    sess: Dict[str, Any],
    student_answer: str = "",
    user_label: Optional[str] = None,
    self_outcome: Optional[str] = None,
) -> Dict[str, Any]:
    """Record a voluntary student attempt in roleplay exploration mode and update KnowledgeEstimator."""
    ctx = sess.get("active_task_ctx")
    if not ctx:
        raise ValueError("No active task to submit an answer for.")
    env: ConfiguredEnv = sess["env"]
    task = ctx["task"]
    op = ctx["op"]
    attempt_level = int(ctx["last_selected_level"]) if ctx.get("last_selected_level") is not None else 0

    eval_r = _evaluate_roleplay_submission(task, student_answer, user_label, self_outcome)
    env.learner._attempts += 1
    if env.learner.family == "C" and env.learner._attempts > 1:
        env.learner._mastery *= 0.985
    if env.learner.family == "A" and attempt_level >= 3:
        env.learner._transfer_damage += 0.025 * (attempt_level - 2)
        if attempt_level == 4:
            env.learner._transfer_damage += 0.025 * env.learner._dependence
    if eval_r["success"]:
        if env.learner.family == "C":
            env.learner._mastery += 0.045 * (1.0 - env.learner._mastery)
        elif attempt_level <= 2:
            env.learner._mastery += 0.025 * (1.0 - env.learner._mastery)
    env.learner._mastery = max(0.01, min(0.99, env.learner._mastery))
    env.estimator.update(domain=task["domain"], operation=op, success=bool(eval_r["success"]), level=attempt_level)

    res = {
        "success": bool(eval_r["success"]),
        "time": 35.0,
        "frustrated": False,
        "abandoned": False,
        "copied": bool(attempt_level == 4 and eval_r["success"]),
    }
    sess["messages"].append({
        "id": f"msg_u_{len(sess['messages'])}",
        "event_id": sess["active_event_id"],
        "role": "student",
        "title": f"Voluntary Attempt (L{attempt_level})",
        "text": (student_answer or f"Claim verdict: {user_label or self_outcome}").strip(),
        "meta": {"grading_note": eval_r["grading_note"]},
    })
    ctx["stage1_res"] = res
    ctx["capped_level"] = attempt_level
    ctx["delivered_hint"] = sess["hint_lookup"](task, op, attempt_level)
    _finalize_task(sess, ctx, res, second_res=res if attempt_level > 0 else None)
    return format_tutor_state(sess)


def format_tutor_state(sess: Dict[str, Any]) -> Dict[str, Any]:
    env: ConfiguredEnv = sess["env"]
    ctx = sess.get("active_task_ctx")
    km = extract_knowledge_matrix(env.estimator)
    is_neutral = sess["state"] == "AWAITING_QUESTION"

    cur_t = None if is_neutral else (ctx["task"] if ctx else env.tasks[min(env.current_task_idx, len(env.tasks) - 1)])
    active_op = (ctx["op"] if ctx else (env._get_current_operation(cur_t, min(env.current_task_idx, len(env.tasks) - 1)) if cur_t else None))
    op_cap = env.operation_caps[active_op] if active_op else None

    delivered_set = set(sess["delivered_levels"])
    current_lvl = None
    if ctx:
        if ctx.get("last_selected_level") is not None:
            current_lvl = ctx["last_selected_level"]
        elif sess["mode"] == "auto":
            current_lvl = 0 if sess["state"] == "AWAITING_INDEPENDENT_ATTEMPT" else ctx["capped_level"]

    ladder_status = []
    if not is_neutral and op_cap is not None:
        for lv in range(5):
            ladder_status.append({
                "level": lv,
                "label": ASSISTANCE_OPTIONS_META[lv]["short"],
                "locked": lv > op_cap,
                "active": current_lvl == lv,
                "completed": lv in delivered_set,
            })

    post_task_archive = None
    if sess["state"] in {"TASK_COMPLETED", "SESSION_COMPLETED"} and sess["messages"]:
        last_completed = next((m["meta"] for m in reversed(sess["messages"]) if m.get("meta", {}).get("completed_task")), None)
        if last_completed:
            t_comp = sess["all_tasks"].get(last_completed["task_id"])
            if t_comp:
                post_task_archive = [
                    sess["hint_lookup"](t_comp, last_completed["op"], lv)
                    for lv in range(5)
                ]

    next_btn_label = {
        "AWAITING_QUESTION": "Ask a Question",
        "EXPLORING_QUESTION": "Submit Optional Answer",
        "AWAITING_INDEPENDENT_ATTEMPT": "Attempt Answer" if sess["mode"] == "roleplay" else "Run Independent Attempt",
        "AWAITING_ASSISTED_ATTEMPT": "Try With Hint" if sess["mode"] == "roleplay" else "Run Assisted Attempt",
        "TASK_COMPLETED": f"Next Task ({env.current_task_idx + 1}/{len(env.tasks)})",
        "TRANSFER_ASSESSMENT": "Run Unaided Transfer",
        "SESSION_COMPLETED": "Session Completed",
    }.get(sess["state"], "Next Step")

    next_disabled = bool(
        sess["state"] in {"AWAITING_QUESTION", "SESSION_COMPLETED"}
        or (sess["mode"] == "roleplay" and sess["waiting_for_student_answer"])
    )

    return {
        "session_id": sess["id"],
        "state": sess["state"],
        "mode": sess["mode"],
        "family": sess["family"],
        "profile": sess["profile"],
        "policy": sess["policy_name"],
        "is_recorded_benchmark_policy": sess["policy_name"] in RECORDED_BENCHMARK_POLICIES,
        "seed": sess["seed"],
        "task_index": env.current_task_idx,
        "total_tasks": len(env.tasks),
        "current_task": (
            {
                "task_id": cur_t["task_id"],
                "domain": cur_t["domain"],
                "operation": active_op,
                "op_cap": op_cap,
                "difficulty": cur_t.get("difficulty", 2),
            }
            if cur_t and active_op and op_cap is not None
            else None
        ),
        "waiting_for_student_answer": sess["waiting_for_student_answer"],
        "composer_prompt": sess["composer_prompt"],
        "next_step_label": next_btn_label,
        "next_step_disabled": next_disabled,
        "ladder_status": ladder_status,
        "knowledge_summary": {
            "coding": round(km["domain_estimates"]["coding"], 3),
            "science": round(km["domain_estimates"]["science"], 3),
        },
        "pre_transfer": round(sess["pre_transfer"] * 100.0, 2),
        "post_transfer": round(sess["post_transfer"] * 100.0, 2) if sess["post_transfer"] is not None else None,
        "cumulative_reward": round(sess["cumulative_reward"], 4),
        "assist_spent": sess["assist_spent"],
        "messages": sess["messages"],
        "snapshots": sess["snapshots"],
        "active_event_id": sess["active_event_id"],
        "post_task_archive": post_task_archive,
    }
