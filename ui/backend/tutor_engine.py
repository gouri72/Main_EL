"""Unified conversational AI Tutor state machine grounded in sim/, rl/, and assist/.

Preserves exact benchmark behavior and frozen artifacts while providing a clean,
glitch-free multi-turn adaptive tutoring controller with bounded recovery.
"""

from __future__ import annotations

import copy
import uuid
import time
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from answer_rubrics import sort_definition_topic
from data.loader import draw_session, session_pool, transfer_of
from qwen_service import get_model_backend_status, generate_student_attempt, grade_student_attempt, HintRejected
from rl.configured_env import ConfiguredEnv, OP_PENALTY
from rl.registry import make_policy, reward_for
from sim.base import OPERATION_LEVEL_CAPS, PROFILES, VALID_OPERATIONS
from studio_engine import (
    extract_knowledge_matrix,
    inspect_policy_decision,
    train_fresh_policy,
)

# Frozen tutor policies are expensive to retrain on every UI reset.
# Cache only identical configurations; return independent copies.
_POLICY_CACHE = OrderedDict()
_POLICY_CACHE_LOCK = threading.Lock()


RECORDED_BENCHMARK_POLICIES = {
    "linear_q",
    "tabular_q",
    "linucb",
    "rule_adaptive",
    "always_full",
    "always_none",
    "fixed_human_first",
}

LEVEL_LABELS = {
    0: "Independent",
    1: "Reflective cue",
    2: "Conceptual hint",
    3: "Partial scaffold",
    4: "Complete solution",
}

BEHAVIOR_LABELS = {
    "novice": "Beginner learner",
    "intermediate": "Intermediate learner",
    "advanced": "Advanced learner",
    "hint-dependent": "Hint-dependent learner",
    "help-avoidant": "Help-avoidant learner",
    "frustration-prone": "Easily frustrated learner",
    "answer-copying": "Answer-copying learner",
    "strong-independent": "Strong independent learner",
}

PROVENANCE_LABELS = {
    "fine_tuned_qwen": "Fine-tuned Qwen (LoRA v2)",
    "base_qwen": "Base Qwen3-0.6B",
    "qwen": "Recorded hint bank (Qwen3-0.6B v2)",
    "handwritten": "Recorded hint bank (Handwritten)",
    "fallback": "Validated fallback hint",
    "unaided": "Independent attempt (L0)",
    "missing": "Unavailable",
}

INITIAL_GREETING = (
    "Ask me a coding or science question. I'll guide you through it and adjust "
    "the assistance as the learner progresses."
)


def infer_operation_from_query(question_text: str, task_ops: List[str], default_op: str) -> str:
    """Infer genuine learning operation requested by the student's prompt within valid task ops."""
    q = (question_text or "").lower()
    if any(w in q for w in ("debug", "fix", "error", "bug", "mistake", "broken")):
        if "debug_verify" in task_ops:
            return "debug_verify"
    if sort_definition_topic(q) or any(w in q for w in ("explain", "what is", "what are", "define", "describe", "why does", "how does", "intuition", "concept behind")):
        if "explain" in task_ops:
            return "explain"
    if any(w in q for w in ("plan", "approach", "outline", "understand")):
        if "understand_plan" in task_ops:
            return "understand_plan"
    if any(w in q for w in ("implement", "write", "solve", "teach me", "code", "build", "function", "sort", "verify", "check")):
        if "execute" in task_ops:
            return "execute"
        if "debug_verify" in task_ops:
            return "debug_verify"
    return default_op if default_op in VALID_OPERATIONS else (task_ops[0] if task_ops else "execute")


def _record_graded_attempt(learner, level, success, sampled=None, seconds=0.0):
    """UI-only observed-answer transition; retain benchmark family equations."""
    learner._attempts += 1
    if learner.family == "C" and learner._attempts > 1:
        learner._mastery *= 0.985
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
    simulated = sampled is not None
    frustrated = simulated and learner.profile == "frustration-prone" and not success and level <= 1
    abandoned = bool(frustrated and learner.rng.random() < 0.15)
    duration = sampled["time"] if simulated else max(0.0, seconds)
    learner._last_attempt_time = duration
    return {"success": bool(success), "time": duration, "frustrated": bool(frustrated),
            "abandoned": abandoned, "copied": bool(simulated and level == 4 and success)}


def _answer_and_grade(sess, task, op, level, hint, user_answer=None, sampled=None):
    """Grade natural input or a concrete Qwen-generated student attempt."""
    start = time.monotonic()
    if user_answer is None:
        seed = sess["seed"] + sess["attempt_counter"] * 97
        answer = generate_student_attempt(task, op, level, hint, sess["profile"], sess["family"],
                                          bool(sampled["success"]), seed=seed)
    else:
        answer = user_answer
    generation_ms = round((time.monotonic() - start) * 1000)
    grade = grade_student_attempt(task, op, answer, sess["solutions_by_task"].get(task["task_id"]))
    return answer, grade, generation_ms


def _initial_prompt_for_human_first(task: Dict[str, Any], op: str) -> str:
    """Task-grounded conversational prompt for HUMAN_FIRST Level 0 without leaking any solution."""
    dom = task.get("domain", "coding")
    prompt = (task.get("prompt") or "").strip()
    first_line = prompt.splitlines()[0] if prompt else "this task"
    if dom == "science":
        claim = prompt.split("\n\n", 1)[0].strip()
        if len(claim) > 180:
            claim = claim[:177] + "..."
        return (
            f"Let's begin with your own reasoning on {claim} "
            f"(focus: {op.replace('_', ' ')}). Before seeing any hints, what relationship or evidence would you check first?"
        )
    if len(first_line) > 140:
        first_line = first_line[:137] + "..."
    return (
        f"Let's start with your own approach to \"{first_line}\" "
        f"(focus: {op.replace('_', ' ')}). How would you set up the logic before requesting a hint?"
    )


def _reward_template(cumulative: float = 0.0, is_recovery_extension: bool = False) -> Dict[str, Any]:
    return {
        "status": "Pending",
        "latest_task_reward": None,
        "cumulative_reward": round(cumulative, 4),
        "progress_term": 0.0,
        "takeover_term": 0.0,
        "full_assist_term": 0.0,
        "transfer_term": 0.0,
        "is_recovery_extension": is_recovery_extension,
    }


def _make_ladder_view(op: Optional[str], op_cap: Optional[int], active_level: Optional[int], used_levels: List[int]) -> Dict[str, Any]:
    used_set = set(used_levels)
    levels = []
    for lv in range(5):
        locked = bool(op_cap is not None and lv > op_cap)
        levels.append({
            "level": lv,
            "label": LEVEL_LABELS[lv],
            "active": active_level == lv,
            "completed": lv in used_set,
            "locked": locked,
            "lock_reason": f"Capped at L{op_cap} during {op.replace('_', ' ')}" if (locked and op) else None,
        })
    return {
        "active_level": active_level,
        "active_label": LEVEL_LABELS[active_level] if active_level is not None else None,
        "delivered_levels": list(used_levels),
        "op": op,
        "op_cap": op_cap,
        "levels": levels,
    }


def create_tutor_session(
    family: str,
    profile: str,
    policy_name: str,
    seed: int,
    all_tasks: Dict[str, Dict[str, Any]],
    hint_lookup: Callable[[Dict[str, Any], str, int], Dict[str, Any]],
    solutions_by_task: Dict[str, str],
    train_episodes: int = 300,
    transfer_repeats: int = 20,
    freeze_policy: bool = True,
) -> Dict[str, Any]:
    """Initialize a unified conversational tutor session anchored in sim/, rl/, and assist/."""
    pool_rng = np.random.default_rng(np.random.SeedSequence([seed, 2026]))
    tasks_seq = draw_session(session_pool(all_tasks), pool_rng, n=8)

    def train():
        return train_fresh_policy(
            family=family, profile=profile, policy_name=policy_name,
            all_tasks=all_tasks, train_episodes=train_episodes if freeze_policy else 0,
            seed=seed, pool=session_pool(all_tasks),
        )
    if freeze_policy:
        # Include immutable dataset identity and all training parameters.
        cache_key = (id(all_tasks), family, profile, policy_name, train_episodes, seed)
        with _POLICY_CACHE_LOCK:
            entry = _POLICY_CACHE.get(cache_key)
            if entry is None or entry[0] is not all_tasks:
                entry = (all_tasks, train())
                _POLICY_CACHE[cache_key] = entry
                if len(_POLICY_CACHE) > 16:
                    _POLICY_CACHE.popitem(last=False)
            _POLICY_CACHE.move_to_end(cache_key)
            pol = copy.deepcopy(entry[1])
    else:
        pol = train()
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
    env.reset()

    tutor_id = str(uuid.uuid4())[:10]
    ev_id = "evt_init"
    messages = [
        {
            "id": "msg_welcome",
            "event_id": ev_id,
            "role": "assistant",
            "title": "AI Tutor",
            "text": INITIAL_GREETING,
            "meta": {"neutral": True},
        }
    ]

    return {
        "id": tutor_id,
        "family": family,
        "profile": profile,
        "behavior_label": BEHAVIOR_LABELS.get(profile, profile),
        "policy_name": policy_name,
        "seed": seed,
        "train_episodes": train_episodes,
        "transfer_repeats": transfer_repeats,
        "freeze_policy": freeze_policy,
        "env": env,
        "policy": pol,
        "tasks": tasks_seq,
        "state": "SESSION_READY",
        "active_task_ctx": None,
        "pending_transfer_ctx": None,
        "pre_transfer": float(env.pre_transfer or 0.0),
        "post_transfer": None,
        "transfer_assessed": False,
        "cumulative_reward": 0.0,
        "latest_reward": _reward_template(cumulative=0.0),
        "why_changed": ["Ask a coding or science question to begin."],
        "assistance_history": [],
        "tasks_completed_count": 0,
        "attempt_counter": 0,
        "assist_spent": 0,
        "messages": messages,
        "active_event_id": ev_id,
        "hint_lookup": hint_lookup,
        "solutions_by_task": solutions_by_task,
        "all_tasks": all_tasks,
    }


def _sync_transfer_tasks(env: ConfiguredEnv) -> None:
    """Keep env.transfer_tasks aligned with active tasks before evaluating paired transfer."""
    if env.all_tasks is None:
        return
    env.transfer_tasks = [
        transfer_of(env.all_tasks, t)
        for t in env.tasks
        if t.get("transfer_task_id") in env.all_tasks
    ]


def ask_question_in_session(
    sess: Dict[str, Any],
    question_text: str,
    matched_task: Dict[str, Any],
    op_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Process a natural student/evaluator question into an automatic policy routing turn."""
    env: ConfiguredEnv = sess["env"]
    # Start next practice slot cleanly (wrapping cleanly if user asks further questions after completion)
    if env.current_task_idx >= len(env.tasks):
        env.current_task_idx = 0
    idx = env.current_task_idx

    task_copy = copy.deepcopy(matched_task)
    if op_override and op_override in VALID_OPERATIONS:
        task_copy["operations"] = [{"op": op_override, "label_source": "inferred"}]
    env.tasks[idx] = task_copy
    pair = sess["all_tasks"].get(task_copy.get("transfer_task_id"))
    env.transfer_tasks = [pair] if pair else []
    env.pre_transfer = env._evaluate_transfer() if pair else None
    sess["pre_transfer"] = float(env.pre_transfer or 0.0)
    sess["post_transfer"] = None
    sess["transfer_assessed"] = False

    op = env._get_current_operation(task_copy)
    op_cap = env.operation_caps[op]
    obs_before = env._get_obs()
    valid_actions = env.get_valid_actions()
    action_id = int(
        sess["policy"].get_action(
            obs_before,
            valid_actions=valid_actions,
            is_training=not sess["freeze_policy"],
        )
    )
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
    task_num = sess["tasks_completed_count"] + 1

    ev_id = f"evt_task_{task_num}_start_{uuid.uuid4().hex[:6]}"
    sess["messages"].append({
        "id": f"msg_q_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "student",
        "title": "Evaluator",
        "text": question_text.strip(),
        "meta": {"domain": task_copy["domain"], "operation": op, "difficulty": task_copy["difficulty"]},
    })

    if not task_copy.get("is_custom") and question_text.strip() != task_copy["prompt"].strip():
        sess["messages"].append({
            "id": f"msg_task_{len(sess['messages'])}", "event_id": ev_id,
            "role": "assistant", "title": f"Dataset task · {task_copy['task_id']}",
            "text": task_copy["prompt"], "meta": {"neutral": True},
        })
    if task_copy.get("is_custom"):
        sess["messages"].append({
            "id": f"msg_custom_{len(sess['messages'])}", "event_id": ev_id,
            "role": "assistant", "title": "Custom practice",
            "text": "Live model assistance and automatic model-assisted grading. Custom questions have no recorded reference answer or paired transfer; grades are estimates, not verified factual accuracy.",
            "meta": {"neutral": True},
        })

    if route == 0:
        current_level = 0
        tutor_text = _initial_prompt_for_human_first(task_copy, op)
        tutor_title = "AI Tutor · Independent First"
        reason = "Policy selected Human-First routing: learner tries independently (L0) before hints."
        if op_cap < 4:
            reason += f" Operation '{op.replace('_', ' ')}' caps maximum assistance at L{op_cap}."
        delivered_hint = None
        hint_source = "unaided"
    else:
        current_level = capped_level
        hint_obj = sess["hint_lookup"](task_copy, op, current_level)
        delivered_hint = hint_obj
        hint_source = hint_obj.get("source", "qwen")
        tutor_title = f"AI Tutor · L{current_level} ({LEVEL_LABELS[current_level]})"
        tutor_text = hint_obj["text"] if current_level > 0 else _initial_prompt_for_human_first(task_copy, op)
        reason = f"Policy selected AI-First routing with Level {current_level} ({LEVEL_LABELS[current_level]})."
        if requested_level > op_cap:
            reason += f" Capped from L{requested_level} to L{op_cap} by '{op.replace('_', ' ')}' rules."

    sess["pending_transfer_ctx"] = None
    sess["active_task_ctx"] = {
        "task": task_copy,
        "task_num": task_num,
        "op": op,
        "op_cap": op_cap,
        "obs_before": obs_before,
        "valid_actions": valid_actions,
        "action_id": action_id,
        "policy_info": pol_info,
        "route": route,
        "requested_level": requested_level,
        "capped_level": capped_level,
        "current_level": current_level,
        "delivered_hint": delivered_hint,
        "hint_source": hint_source,
        "delivered_levels": [current_level],
        "attempt_results": [],
        "attempt_started": time.monotonic(),
        "escalation_count": 0,
        "max_escalation_budget": op_cap + 1,
        "recovery_used": False,
        "recovery_completed": False,
    }

    sess["messages"].append({
        "id": f"msg_t_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "assistant",
        "title": tutor_title,
        "text": tutor_text,
        "meta": {
            "level": current_level,
            "op": op,
            "op_cap": op_cap,
            "provenance": PROVENANCE_LABELS.get(hint_source, "Unavailable") + (
                " · custom / unverified" if hint_source == "fine_tuned_qwen" and task_copy.get("is_custom") else ""
            ),
            "generation_latency_ms": (delivered_hint or {}).get("generation_latency_ms"),
        },
    })

    sess["why_changed"] = [reason]
    sess["latest_reward"] = _reward_template(cumulative=sess["cumulative_reward"], is_recovery_extension=False)
    sess["active_event_id"] = ev_id
    sess["state"] = "AWAITING_SIMULATOR_STEP"
    return format_tutor_state(sess)


def _finalize_guided_task(
    sess: Dict[str, Any],
    ctx: Dict[str, Any],
    why_line: str,
) -> None:
    """Finalize attempts, compute reward faithfully, and stage paired unaided transfer if available."""
    env: ConfiguredEnv = sess["env"]
    task = ctx["task"]
    op = ctx["op"]
    results = ctx["attempt_results"]
    final_res = results[-1]
    success = bool(final_res["success"])
    actual_level = int(ctx["current_level"])

    total_time = round(sum(float(r["time"]) for r in results), 2)
    frustrated = any(bool(r["frustrated"]) for r in results)
    abandoned = any(bool(r["abandoned"]) for r in results)
    copied = any(bool(r["copied"]) for r in results)
    assistance_used = actual_level > 0

    env.time_total += total_time
    env.copy_count += int(copied)
    env.abandoned_count += int(abandoned)
    env.attempt_count += 1
    env.learner_attempt_count += len(results)
    if assistance_used:
        env.help_seeking_count += 1
    if frustrated:
        env.frustration_count += 1

    if env.current_task_idx < len(env.tasks):
        env.current_task_idx += 1

    # Standard benchmark reward weights from rl/configured_env.py on final delivered level
    op_pen = 0.1 if env.uniform_penalty else OP_PENALTY[op]
    prog_term = env.w["progress"] * (1.0 if success else 0.0)
    take_term = -env.w["takeover"] * actual_level * op_pen
    full_term = -env.w["full_assist"] if actual_level == 4 else 0.0
    step_reward = prog_term + take_term + full_term

    obs_after = env._get_obs()
    if not sess["freeze_policy"] and hasattr(sess["policy"], "update"):
        vnext = env.get_valid_actions() if env.current_task_idx < len(env.tasks) else []
        try:
            sess["policy"].update(ctx["obs_before"], ctx["action_id"], step_reward, obs_after, False, vnext)
        except TypeError:
            sess["policy"].update(ctx["obs_before"], ctx["action_id"], step_reward, obs_after, False)

    sess["cumulative_reward"] += float(step_reward)
    sess["assist_spent"] += actual_level
    sess["tasks_completed_count"] += 1

    sess["latest_reward"] = {
        "status": "Recovery Reward (Extended)" if ctx["recovery_used"] else "Finalized",
        "latest_task_reward": round(step_reward, 4),
        "cumulative_reward": round(sess["cumulative_reward"], 4),
        "progress_term": round(prog_term, 4),
        "takeover_term": round(take_term, 4),
        "full_assist_term": round(full_term, 4),
        "transfer_term": 0.0,
        "is_recovery_extension": bool(ctx["recovery_used"]),
    }
    sess["why_changed"] = [why_line]
    sess["active_task_ctx"] = None

    # Present paired transfer task if present in frozen dataset
    xtid = task.get("transfer_task_id")
    transfer_task = sess["all_tasks"].get(xtid) if xtid else None
    ev_id = f"evt_done_{ctx['task_num']}_{uuid.uuid4().hex[:6]}"
    if transfer_task:
        prompt_preview = (transfer_task.get("prompt") or "").strip()
        sess["pending_transfer_ctx"] = {
            "base_task": task,
            "transfer_task": transfer_task,
            "op": op,
            "task_num": ctx["task_num"],
            "completed_state_title": "Recovery Completed" if ctx["recovery_used"] else "Task Completed",
        }
        sess["messages"].append({
            "id": f"msg_tr_prompt_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "assistant",
            "title": f"AI Tutor · Paired Transfer Check ({transfer_task['task_id']})",
            "text": (
                f"Let's check whether the learner can apply this concept without assistance on a paired variant:\n\n"
                f"\"{prompt_preview}\"\n\n"
                f"No hints will be delivered for this unaided transfer attempt."
            ),
            "meta": {
                "transfer_task_id": transfer_task["task_id"],
                "unaided": True,
                "level": 0,
            },
        })
        sess["state"] = "UNAIDED_TRANSFER"
    else:
        sess["state"] = "RECOVERY_COMPLETED" if ctx["recovery_used"] else "TASK_COMPLETED"

    sess["active_event_id"] = ev_id


def _advance_guided_assistance(
    sess: Dict[str, Any],
    ctx: Dict[str, Any],
    res: Dict[str, Any],
) -> None:
    """Choose next valid permitted assistance level cleanly with bounded recovery and zero repeats."""
    env: ConfiguredEnv = sess["env"]
    task = ctx["task"]
    op = ctx["op"]
    op_cap = ctx["op_cap"]
    current_level = int(ctx["current_level"])

    # Always None baseline keeps L0 with zero escalation (benchmark fidelity)
    if sess["policy_name"] == "always_none":
        _finalize_guided_task(
            sess,
            ctx,
            "Independent attempt was unsuccessful. Policy 'Always None' withholds assistance (L0).",
        )
        return

    # If learner abandoned or we already executed an attempt at the maximum permitted cap (no looping at L2/L3/L4!)
    if res["abandoned"]:
        _finalize_guided_task(
            sess,
            ctx,
            "Learner abandoned after frustration — task concluded safely.",
        )
        return

    if current_level >= op_cap:
        cap_msg = (
            f"Assistance limited by operation cap (max L{op_cap} for {op.replace('_', ' ')}). "
            if op_cap < 4
            else "Complete solution (L4) was already attempted via bounded recovery. "
        )
        _finalize_guided_task(
            sess,
            ctx,
            cap_msg + "Concluding guided task cleanly.",
        )
        return

    # Re-query RL policy on updated observable history first
    obs_now = env._get_obs()
    valid_now = [a for a in env.get_valid_actions() if (a % 5) <= op_cap]
    pol_action = int(
        sess["policy"].get_action(
            obs_now,
            valid_actions=valid_now,
            is_training=not sess["freeze_policy"],
        )
    )
    pol_level = min(pol_action % 5, op_cap)

    # Decide next strictly higher permitted level, distinguishing policy vs bounded recovery
    intervention_source = "policy"
    if len(ctx["attempt_results"]) == 1 and current_level == 0 and ctx["capped_level"] > 0:
        next_level = min(op_cap, max(1, ctx["capped_level"]))
        reason = f"Independent attempt failed; policy selected Level {next_level} ({LEVEL_LABELS[next_level]})."
    elif pol_level > current_level:
        next_level = pol_level
        reason = f"Previous attempt failed; policy escalated to Level {next_level} ({LEVEL_LABELS[next_level]})."
    else:
        # Policy did not increase help -> bounded recovery intervention (strictly bounded, max = op_cap)
        if ctx["escalation_count"] >= ctx["max_escalation_budget"]:
            _finalize_guided_task(
                sess,
                ctx,
                "Bounded recovery budget reached — concluding guided task.",
            )
            return
        next_level = min(op_cap, current_level + 1)
        intervention_source = "recovery_controller"
        ctx["recovery_used"] = True
        if next_level == 4:
            reason = "Full assistance (L4) delivered through bounded recovery after repeated unsuccessful attempts."
        else:
            reason = f"Bounded recovery stepped up to Level {next_level} ({LEVEL_LABELS[next_level]}) after repeated unsuccessful attempts."

    # Personalize the live hint to the actual attempt; keep the original task for validation.
    hint_task = {**task, "learner_attempt": res.get("answer", "")}
    hint_obj = sess["hint_lookup"](hint_task, op, next_level)
    hint_source = hint_obj.get("source", "qwen")

    ctx["current_level"] = next_level
    ctx["delivered_hint"] = hint_obj
    ctx["hint_source"] = hint_source
    ctx["delivered_levels"].append(next_level)
    ctx["escalation_count"] += 1
    ctx["attempt_started"] = time.monotonic()

    ev_id = f"evt_assist_{ctx['task_num']}_L{next_level}_{uuid.uuid4().hex[:6]}"
    title_prefix = "AI Tutor · Bounded Recovery" if intervention_source == "recovery_controller" else "AI Tutor"
    sess["messages"].append({
        "id": f"msg_h_{len(sess['messages'])}",
        "event_id": ev_id,
        "role": "assistant",
        "title": f"{title_prefix} · L{next_level} ({LEVEL_LABELS[next_level]})",
        "text": hint_obj["text"],
        "meta": {
            "level": next_level,
            "intervention_source": intervention_source,
            "provenance": PROVENANCE_LABELS.get(hint_source, "Unavailable") + (
                " · custom / unverified" if hint_source == "fine_tuned_qwen" and task.get("is_custom") else ""
            ),
            "generation_latency_ms": hint_obj.get("generation_latency_ms"),
        },
    })
    sess["why_changed"] = [reason]
    sess["active_event_id"] = ev_id
    sess["state"] = "AWAITING_SIMULATOR_STEP"


def step_tutor_next(
    sess: Dict[str, Any],
    expected_event_id: Optional[str] = None,
    student_answer: Optional[str] = None,
    user_label: Optional[str] = None,
    self_outcome: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute exactly one valid simulator event or unaided transfer assessment."""
    # Idempotency guard: prevent double-click / duplicate dispatch
    if expected_event_id and expected_event_id != sess["active_event_id"]:
        return format_tutor_state(sess)

    env: ConfiguredEnv = sess["env"]
    state = sess["state"]

    if state == "AWAITING_SIMULATOR_STEP":
        ctx = sess.get("active_task_ctx")
        if not ctx:
            return format_tutor_state(sess)
        task = ctx["task"]
        op = ctx["op"]
        lvl = int(ctx["current_level"])
        hint_text = (ctx.get("delivered_hint") or {}).get("text") if lvl > 0 else None

        if self_outcome:
            raise HintRejected("Submit the answer text; correctness is determined automatically.")
        submitted = (student_answer or user_label or "").strip() or None
        sampled = None
        elapsed = time.monotonic() - ctx.get("attempt_started", time.monotonic())
        if submitted is None:
            # Preview modeled behavior without mutating mastery/damage.
            shadow = copy.deepcopy(env.learner)
            sampled = shadow.attempt(task, op, lvl, hint=hint_text)
        answer, grade, generation_ms = _answer_and_grade(sess, task, op, lvl, hint_text, submitted, sampled)
        if sampled is not None:
            env.learner.rng.setstate(shadow.rng.getstate())
        res = _record_graded_attempt(env.learner, lvl, grade["success"], sampled, elapsed)
        res["answer"] = answer
        res["grade"] = grade
        env.estimator.update(domain=task["domain"], operation=op, success=res["success"], level=lvl)
        sess["attempt_counter"] += 1
        flags = [name for key, name in (("frustrated", "Frustrated"), ("abandoned", "Abandoned"),
                                       ("copied", "Assisted L4")) if res[key]]
        sess["messages"].append({
            "id": f"msg_attempt_{len(sess['messages'])}",
            "event_id": sess["active_event_id"],
            "role": "student",
            "title": f"Simulated Student · {BEHAVIOR_LABELS.get(sess['profile'], sess['profile'])}" if sampled is not None else f"Evaluator Answer (L{lvl})",
            "text": answer,
            "meta": {"simulated": sampled is not None, "level": lvl, "success": res["success"],
                     "frustrated": res["frustrated"], "abandoned": res["abandoned"], "copied": res["copied"],
                     "flags": flags, "time_s": res["time"], "grade": grade,
                     "answer_generation_ms": generation_ms,
                     "dialogue_source": "fine_tuned_qwen_student" if sampled is not None else "evaluator_input"},
        })

        ctx["attempt_results"].append(res)
        sess["assistance_history"].append({
            "task_num": ctx["task_num"],
            "task_id": task["task_id"],
            "level": lvl,
            "success": bool(res["success"]),
            "label": f"Task {ctx['task_num']}: L{lvl} - {'Successful' if res['success'] else 'Unsuccessful'}",
        })

        if res["success"]:
            reason = (
                "Successful independent attempt — no assistance required."
                if lvl == 0
                else f"Attempt succeeded with Level {lvl} ({LEVEL_LABELS[lvl]})."
            )
            _finalize_guided_task(sess, ctx, reason)
        else:
            _advance_guided_assistance(sess, ctx, res)

        return format_tutor_state(sess)

    if state == "UNAIDED_TRANSFER":
        pt = sess.get("pending_transfer_ctx")
        if not pt:
            return format_tutor_state(sess)
        tr_task = pt["transfer_task"]
        # Grade a concrete unaided answer, separately from the modeled transfer estimate.
        if self_outcome:
            raise HintRejected("Submit the answer text; correctness is determined automatically.")
        submitted = (student_answer or user_label or "").strip() or None
        shadow = copy.deepcopy(env.learner)
        sampled = shadow.transfer(tr_task) if submitted is None else None
        answer, grade, generation_ms = _answer_and_grade(sess, tr_task, pt["op"], 0, None, submitted, sampled)
        if sampled is not None:
            env.learner.rng.setstate(shadow.rng.getstate())
        single_tr = {"success": grade["success"]}
        sess["attempt_counter"] += 1
        env.estimator.update(
            domain=tr_task["domain"],
            operation=pt["op"],
            success=bool(single_tr["success"]),
            level=0,
        )
        post_t = env._evaluate_transfer()
        if post_t is None:
            post_t = 1.0 if single_tr["success"] else 0.0
        sess["post_transfer"] = float(post_t)
        sess["transfer_assessed"] = True
        pre_t = float(sess["pre_transfer"])
        trans_term = env.w["transfer"] * (float(post_t) - pre_t)
        sess["cumulative_reward"] += float(trans_term)

        latest = dict(sess["latest_reward"])
        latest["transfer_term"] = round(trans_term, 4)
        latest["cumulative_reward"] = round(sess["cumulative_reward"], 4)
        if latest.get("latest_task_reward") is not None:
            latest["latest_task_reward"] = round(float(latest["latest_task_reward"]) + trans_term, 4)
        sess["latest_reward"] = latest

        ev_id = f"evt_transfer_done_{pt['task_num']}_{uuid.uuid4().hex[:6]}"
        sess["messages"].append({
            "id": f"msg_tr_sim_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "student",
            "title": "Simulated Student · Unaided Transfer" if sampled is not None else "Evaluator Answer · Unaided Transfer",
            "text": answer,
            "meta": {
                "simulated": sampled is not None,
                "unaided": True,
                "level": 0,
                "success": bool(single_tr["success"]),
                "grade": grade,
                "answer_generation_ms": generation_ms,
            },
        })
        gain_pp = round((float(post_t) - pre_t) * 100.0, 1)
        sess["messages"].append({
            "id": f"msg_tr_summary_{len(sess['messages'])}",
            "event_id": ev_id,
            "role": "assistant",
            "title": "AI Tutor · Unaided Transfer Result",
            "text": (
                f"Unaided transfer sample: {'Succeeded' if single_tr['success'] else 'Unsuccessful'}. "
                f"Modeled transfer estimate moved from {round(pre_t * 100.0, 1)}% to {round(float(post_t) * 100.0, 1)}% "
                f"({'+' if gain_pp >= 0 else ''}{gain_pp} pp). Ask another question whenever you'd like to continue."
            ),
            "meta": {"transfer_summary": True},
        })
        sess["assistance_history"].append({
            "task_num": pt["task_num"],
            "task_id": tr_task["task_id"],
            "level": 0,
            "success": bool(single_tr["success"]),
            "label": f"Transfer {pt['task_num']}: L0 (Unaided) - {'Successful' if single_tr['success'] else 'Unsuccessful'}",
        })
        sess["why_changed"] = ["Paired unaided transfer evaluated with zero assistance (L0)."]
        sess["pending_transfer_ctx"] = None
        sess["active_event_id"] = ev_id
        sess["state"] = "SESSION_COMPLETED"
        return format_tutor_state(sess)

    return format_tutor_state(sess)


def format_tutor_state(sess: Dict[str, Any]) -> Dict[str, Any]:
    """Return clean UI payload matching the 3-column Interactive Tutor & Assistance & Reward panel."""
    env: ConfiguredEnv = sess["env"]
    ctx = sess.get("active_task_ctx")
    pt = sess.get("pending_transfer_ctx")
    km = extract_knowledge_matrix(env.estimator)
    model_status = get_model_backend_status()

    if ctx:
        cur_task = {
            "task_id": ctx["task"]["task_id"],
            "domain": ctx["task"]["domain"],
            "operation": ctx["op"],
            "op_cap": ctx["op_cap"],
            "difficulty": ctx["task"].get("difficulty", 2),
        }
        ladder = _make_ladder_view(ctx["op"], ctx["op_cap"], ctx["current_level"], ctx["delivered_levels"])
    elif pt:
        tr = pt["transfer_task"]
        cur_task = {
            "task_id": tr["task_id"],
            "domain": tr["domain"],
            "operation": pt["op"],
            "op_cap": 0,
            "difficulty": tr.get("difficulty", 2),
        }
        ladder = _make_ladder_view(pt["op"], 0, 0, [])
    else:
        cur_task = None
        ladder = _make_ladder_view(None, None, None, [])

    if sess["transfer_assessed"] and sess["post_transfer"] is not None:
        pre_pct = round(sess["pre_transfer"] * 100.0, 1)
        post_pct = round(float(sess["post_transfer"]) * 100.0, 1)
        transfer_result = {
            "assessed": True,
            "label": f"{pre_pct}% -> {post_pct}%",
            "pre_transfer": pre_pct,
            "post_transfer": post_pct,
            "gain_pp": round(post_pct - pre_pct, 1),
        }
    else:
        transfer_result = {
            "assessed": False,
            "label": "Not assessed yet.",
            "pre_transfer": None,
            "post_transfer": None,
            "gain_pp": None,
        }

    can_step = sess["state"] in {"AWAITING_SIMULATOR_STEP", "UNAIDED_TRANSFER"}
    next_label = (
        "Next — Simulator Responds"
        if can_step
        else "Ask a question to begin"
    )

    return {
        "session_id": sess["id"],
        "state": sess["state"],
        "active_event_id": sess["active_event_id"],
        "family": sess["family"],
        "profile": sess["profile"],
        "behavior_label": sess["behavior_label"],
        "policy": sess["policy_name"],
        "current_task": cur_task,
        "can_step": can_step,
        "next_button_label": next_label,
        "model_status": model_status,
        "messages": sess["messages"],
        "assistance_reward": {
            "current_assistance": ladder,
            "why_changed": sess["why_changed"],
            "reward": sess["latest_reward"],
            "assistance_history": sess["assistance_history"],
            "learning_progress": {
                "coding": round(km["domain_estimates"]["coding"], 3),
                "science": round(km["domain_estimates"]["science"], 3),
            },
            "transfer_result": transfer_result,
        },
    }
