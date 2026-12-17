"""Three-family synchronized CPU simulation engine wrapping existing rl/ and sim/ modules."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from data.loader import draw_session, session_pool
from rl.configured_env import ConfiguredEnv, OP_PENALTY
from rl.policy import get_features
from rl.registry import DomainSpecificQ, make_policy, reward_for
from sim.base import OPERATION_LEVEL_CAPS, PROFILES, VALID_OPERATIONS
from sim.knowledge import KnowledgeEstimator

FAMILIES = ("A", "B", "C")
OPS_ORDER = ("understand_plan", "execute", "debug_verify", "explain")
DOMAINS_ORDER = ("coding", "science")

STATE_LABELS = [
    "domain",
    "operation",
    "domain_knowledge_bin",
    "operation_knowledge_bin",
    "difficulty",
    "attempts_bin",
    "help_seeking_bin",
    "frustration_bin",
]


def extract_knowledge_matrix(estimator: KnowledgeEstimator) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for op in OPS_ORDER:
        coding_est = estimator.estimate("coding", op)
        coding_bin = estimator.knowledge_bins("coding", op)["operation_knowledge_bin"]
        coding_stats = estimator.operation_stats[("coding", op)]

        sci_est = estimator.estimate("science", op)
        sci_bin = estimator.knowledge_bins("science", op)["operation_knowledge_bin"]
        sci_stats = estimator.operation_stats[("science", op)]

        rows.append({
            "op": op,
            "coding": {
                "value": coding_est["operation_knowledge"],
                "bin": coding_bin,
                "weighted_success": round(float(coding_stats["weighted_success"]), 4),
                "evidence": round(float(coding_stats["evidence"]), 4),
                "attempts": int(coding_stats["attempts"]),
            },
            "science": {
                "value": sci_est["operation_knowledge"],
                "bin": sci_bin,
                "weighted_success": round(float(sci_stats["weighted_success"]), 4),
                "evidence": round(float(sci_stats["evidence"]), 4),
                "attempts": int(sci_stats["attempts"]),
            },
        })

    coding_dom = estimator.estimate("coding", "execute")["domain_knowledge"]
    sci_dom = estimator.estimate("science", "execute")["domain_knowledge"]
    return {
        "matrix": rows,
        "domain_estimates": {
            "coding": coding_dom,
            "science": sci_dom,
        },
        "level_weights": KnowledgeEstimator.LEVEL_WEIGHTS,
    }


def _policy_config_for(name: str) -> Dict[str, Any]:
    if name == "linear_q":
        return {"name": name, "alpha": 0.01, "gamma": 0.95, "epsilon": 0.1}
    if name in {"tabular_q", "domain_specific", "performance_only"}:
        return {"name": name, "alpha": 0.1, "gamma": 0.95, "epsilon": 0.1}
    if name == "linucb":
        return {"name": name, "alpha": 1.0}
    return {"name": name}


def inspect_policy_decision(
    policy_name: str,
    pol: Any,
    obs: List[int],
    valid_actions: List[int],
    chosen_action: int,
    is_training: bool,
) -> Dict[str, Any]:
    details: Dict[str, Any] = {
        "policy": policy_name,
        "chosen_action": int(chosen_action),
        "chosen_route": "HUMAN_FIRST" if chosen_action < 5 else "AI_FIRST",
        "chosen_level": int(chosen_action % 5),
        "valid_actions": list(valid_actions),
        "frozen": bool(getattr(pol, "frozen", True)),
        "is_training": bool(is_training),
        "type": "fixed",
        "scores": [None] * 10,
        "reason": "",
    }

    if policy_name in {"tabular_q", "performance_only", "domain_specific"}:
        sub_pol = pol.pols[obs[0]] if isinstance(pol, DomainSpecificQ) else pol
        q_row = sub_pol.q_table.get(tuple(obs), np.zeros(10))
        details["type"] = "tabular_q"
        details["alpha"] = sub_pol.alpha
        details["gamma"] = sub_pol.gamma
        details["epsilon"] = sub_pol.epsilon
        details["scores"] = [round(float(q_row[a]), 4) if a in valid_actions else None for a in range(10)]
        details["reason"] = (
            f"Masked argmax over {len(valid_actions)} valid actions in state {tuple(obs)}; "
            + ("performance-only reward (no transfer/takeover terms)." if policy_name == "performance_only"
               else "tabular Q(s,a) lookup" + (" with frozen evaluation." if sub_pol.frozen else "."))
        )
    elif policy_name == "linear_q":
        feats = get_features(obs)
        raw_q = pol.weights @ feats
        details["type"] = "linear_q"
        details["features"] = [round(float(v), 4) for v in feats]
        details["scales"] = [1, 3, 2, 2, 3, 2, 3, 1]
        details["scores"] = [round(float(raw_q[a]), 4) if a in valid_actions else None for a in range(10)]
        details["chosen_weights"] = [round(float(v), 4) for v in pol.weights[chosen_action]]
        details["reason"] = (
            f"Linear projection w_a^T * x across 9 normalized features (highest masked score at action {chosen_action})."
        )
    elif policy_name == "linucb":
        feats = get_features(obs)
        exploit_scores = [None] * 10
        uncertainty_scores = [None] * 10
        total_scores = [None] * 10
        bonus_active = bool(is_training and not pol.frozen)
        for a in valid_actions:
            inv = np.linalg.solve(pol.A[a], np.eye(len(feats)))
            theta = inv @ pol.b[a]
            exp_val = float(theta @ feats)
            unc_val = float(pol.alpha * np.sqrt(max(0.0, feats @ inv @ feats)))
            exploit_scores[a] = round(exp_val, 4)
            uncertainty_scores[a] = round(unc_val, 4)
            total_scores[a] = round(exp_val + (unc_val if bonus_active else 0.0), 4)
        details["type"] = "linucb"
        details["alpha"] = pol.alpha
        details["bonus_applied"] = bonus_active
        details["exploit_scores"] = exploit_scores
        details["uncertainty_scores"] = uncertainty_scores
        details["scores"] = total_scores
        details["reason"] = (
            "Exploitation theta^T x ONLY (uncertainty bonus disabled during frozen evaluation)."
            if not bonus_active
            else f"Exploitation theta^T x + {pol.alpha}*sqrt(x^T A^-1 x) exploration bonus."
        )
    elif policy_name == "rule_adaptive":
        _, _, _, obin, diff, att, _, frs = obs
        if frs > 0 or att >= 2:
            rule_branch = "frustration > 0 or attempts_bin >= 2 -> AI_FIRST, L4"
        elif diff >= 2 and obin == 0:
            rule_branch = "difficulty >= 2 and op_bin == 0 -> AI_FIRST, L3"
        elif obin == 2:
            rule_branch = "op_bin == 2 (High) -> HUMAN_FIRST, L0"
        else:
            rule_branch = "Default intermediate -> HUMAN_FIRST, L2"
        details["type"] = "heuristic"
        details["reason"] = f"Rule Adaptive matched: {rule_branch} (clamped to valid actions)."
    elif policy_name == "always_full":
        details["reason"] = "Always Full targets AI_FIRST L4, masked down to max permitted operation cap."
    elif policy_name == "always_none":
        details["reason"] = "Always None selects HUMAN_FIRST L0 (zero AI assistance)."
    elif policy_name == "fixed_human_first":
        details["reason"] = "Fixed Human First enforces independent L0 attempt first, then max permitted cap if stuck."
    elif policy_name == "fixed_ladder":
        details["reason"] = f"Fixed Ladder sets HUMAN_FIRST level = min(attempts_bin={obs[5]}, 4), masked to cap."

    return details


def train_fresh_policy(
    family: str,
    profile: str,
    policy_name: str,
    all_tasks: Dict[str, Any],
    train_episodes: int,
    seed: int,
    pool: List[Dict[str, Any]],
) -> Any:
    cfg_policy = _policy_config_for(policy_name)
    pol = make_policy(cfg_policy, seed=seed)
    learnable = policy_name in {"linear_q", "tabular_q", "linucb", "domain_specific", "performance_only"}
    if learnable and train_episodes > 0:
        rw = reward_for({"policy": cfg_policy, "reward": {}})
        rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        for ep in range(train_episodes):
            ep_tasks = draw_session(pool, rng, n=8)
            ep_seed = int(np.random.SeedSequence([seed, ep, 1]).generate_state(1, dtype=np.uint32)[0])
            env = ConfiguredEnv(
                ep_tasks,
                reward=rw,
                transfer_repeats=10,
                profile=profile,
                family=family,
                seed=ep_seed,
                all_tasks=all_tasks,
            )
            obs = env.reset()
            done = False
            while not done:
                valid = env.get_valid_actions()
                act = pol.get_action(obs, valid_actions=valid, is_training=True)
                nobs, rew, done, _ = env.step(act)
                vnext = env.get_valid_actions() if not done else []
                try:
                    pol.update(obs, act, rew, nobs, done, vnext)
                except TypeError:
                    pol.update(obs, act, rew, nobs, done)
                obs = nobs
    if hasattr(pol, "freeze"):
        pol.freeze()
    return pol


def run_family_trace(
    family: str,
    profile: str,
    policy_name: str,
    tasks_seq: List[Dict[str, Any]],
    all_tasks: Dict[str, Any],
    seed: int,
    train_episodes: int,
    hint_lookup: Callable[[Dict[str, Any], str, int], Dict[str, Any]],
    transfer_repeats: int = 20,
    freeze_policy: bool = True,
    forced_op: Optional[str] = None,
    forced_difficulty: Optional[int] = None,
) -> Dict[str, Any]:
    if forced_op or forced_difficulty is not None:
        adjusted_seq: List[Dict[str, Any]] = []
        for idx_t, t in enumerate(tasks_seq):
            t_copy = copy.deepcopy(t)
            if idx_t == len(tasks_seq) - 1:
                if forced_op and forced_op in VALID_OPERATIONS:
                    t_copy["operations"] = [{"op": forced_op, "label_source": "student_question"}]
                if forced_difficulty in (1, 2, 3):
                    t_copy["difficulty"] = int(forced_difficulty)
            adjusted_seq.append(t_copy)
        tasks_seq = adjusted_seq

    pool = session_pool(all_tasks)
    pol = train_fresh_policy(
        family=family,
        profile=profile,
        policy_name=policy_name,
        all_tasks=all_tasks,
        train_episodes=train_episodes if freeze_policy else 0,
        seed=seed,
        pool=pool,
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
    obs = env.reset()
    pre_transfer = float(env.pre_transfer or 0.0)
    cumulative_reward = 0.0
    events: List[Dict[str, Any]] = []

    done = False
    while not done:
        idx = env.current_task_idx
        task = env.tasks[idx]
        op = env._get_current_operation(task)
        op_cap = env.operation_caps[op]
        diff = int(task.get("difficulty", 2))
        valid_actions = env.get_valid_actions()

        # Snapshot pre-step observable & researcher-only hidden variables
        km_before = extract_knowledge_matrix(env.estimator)
        mastery_before = float(env.learner._mastery)
        dep = float(env.learner._dependence)
        tdmg_before = float(env.learner._transfer_damage)
        attempts_before = int(env.learner._attempts)

        action_id = int(pol.get_action(obs, valid_actions=valid_actions, is_training=not freeze_policy))
        policy_info = inspect_policy_decision(
            policy_name=policy_name,
            pol=pol,
            obs=obs,
            valid_actions=valid_actions,
            chosen_action=action_id,
            is_training=not freeze_policy,
        )

        # Compute exact pre-attempt theoretical probabilities (mirrors sim/base.py equations for visualization)
        eff_mastery_stage1 = mastery_before * (0.985 if family == "C" and attempts_before >= 1 else 1.0)
        diff_pen = 0.10 * (diff - 1)
        route_int = action_id // 5
        req_lvl = action_id % 5
        capped_lvl = min(req_lvl, op_cap)

        prob_stage1 = max(0.03, min(0.97, eff_mastery_stage1 - diff_pen)) if route_int == 0 else None

        next_obs, step_reward, done, info = env.step(action_id)
        if not freeze_policy and hasattr(pol, "update"):
            vnext = env.get_valid_actions() if not done else []
            try:
                pol.update(obs, action_id, step_reward, next_obs, done, vnext)
            except TypeError:
                pol.update(obs, action_id, step_reward, next_obs, done)

        km_after = extract_knowledge_matrix(env.estimator)
        mastery_after = float(env.learner._mastery)
        tdmg_after = float(env.learner._transfer_damage)
        cumulative_reward += float(step_reward)

        actual_level = int(info["actual_level"])
        op_pen = 0.1 if env.uniform_penalty else OP_PENALTY[op]
        progress_term = env.w["progress"] * (1.0 if info["immediate_success"] else 0.0)
        takeover_term = -env.w["takeover"] * actual_level * op_pen
        full_term = -env.w["full_assist"] if actual_level == 4 else 0.0
        post_transfer_now = float(info["transfer_success"] if done else (env._evaluate_transfer() or pre_transfer))
        transfer_term = (
            env.w["transfer"] * (post_transfer_now - pre_transfer)
            if done and info.get("pre_transfer") is not None
            else 0.0
        )

        hint_obj = hint_lookup(task, op, actual_level)
        assist_eff_delivered = round(0.13 * actual_level * (1.0 - 0.35 * dep), 4)
        prob_assisted = max(0.03, min(0.97, eff_mastery_stage1 + assist_eff_delivered - diff_pen))

        masked_reasons = {}
        for a in range(10):
            r_lvl = a % 5
            if a not in valid_actions:
                masked_reasons[str(a)] = f"L{r_lvl} > {op} max cap L{op_cap}"

        events.append({
            "step": idx + 1,
            "total_steps": len(env.tasks),
            "family": family,
            "profile": profile,
            "task_id": task["task_id"],
            "transfer_task_id": task.get("transfer_task_id"),
            "domain": task["domain"],
            "op": op,
            "op_cap": op_cap,
            "difficulty": diff,
            "prompt": task.get("prompt", ""),
            "obs_before": list(obs),
            "obs_after": list(next_obs),
            "state_labels": STATE_LABELS,
            "valid_actions": valid_actions,
            "masked_reasons": masked_reasons,
            "selected_action": action_id,
            "route": "HUMAN_FIRST" if route_int == 0 else "AI_FIRST",
            "requested_level": req_lvl,
            "capped_level": capped_lvl,
            "actual_level": actual_level,
            "was_capped": req_lvl > op_cap,
            "policy_inspector": policy_info,
            "hint": hint_obj,
            "attempt": {
                "independent_attempt": bool(info["independent_attempt"]),
                "independent_success": bool(info["independent_success"]),
                "assistance_used": bool(info["assistance_used"]),
                "attempts_made": int(info["attempts_made"]),
                "immediate_success": bool(info["immediate_success"]),
                "time_sec": float(info["time"]),
                "frustrated": bool(info["frustrated"]),
                "abandoned": bool(info["abandoned"]),
                "copied": bool(info["copied"]),
                "prob_stage1_unaided": round(prob_stage1, 4) if prob_stage1 is not None else None,
                "assistance_effect": assist_eff_delivered,
                "difficulty_penalty": round(diff_pen, 4),
                "prob_assisted": round(prob_assisted, 4),
            },
            "knowledge_before": km_before,
            "knowledge_after": km_after,
            "reward": {
                "progress_term": round(progress_term, 4),
                "takeover_term": round(takeover_term, 4),
                "full_assist_term": round(full_term, 4),
                "transfer_term": round(transfer_term, 4),
                "op_penalty": op_pen,
                "step_reward": round(float(step_reward), 4),
                "cumulative_reward": round(cumulative_reward, 4),
            },
            "transfer": {
                "pre_transfer": round(pre_transfer * 100.0, 2),
                "current_transfer_est": round(post_transfer_now * 100.0, 2),
                "transfer_gain_pp": round((post_transfer_now - pre_transfer) * 100.0, 2),
                "repeats": transfer_repeats,
                "transfer_prob_formula": round(
                    max(0.03, min(0.97, mastery_after - (tdmg_after if family == "A" else 0.0))) * 100.0, 2
                ),
            },
            # Strictly isolated from RL policy — rendered only inside Researcher-Only Panel
            "researcher_private_state": {
                "initial_mastery": round(float(PROFILES[profile]["mastery"]) * 100.0, 2),
                "mastery_before": round(mastery_before * 100.0, 2),
                "current_mastery": round(mastery_after * 100.0, 2),
                "dependence": round(dep * 100.0, 2),
                "transfer_damage_before": round(tdmg_before * 100.0, 2),
                "transfer_damage": round(tdmg_after * 100.0, 2),
                "frustration_count": int(env.frustration_count),
                "copy_count": int(env.copy_count),
                "abandoned_count": int(env.abandoned_count),
                "help_seeking_count": int(env.help_seeking_count),
            },
        })
        obs = next_obs

    last = events[-1] if events else {}
    return {
        "family": family,
        "profile": profile,
        "policy": policy_name,
        "freeze_policy": freeze_policy,
        "train_episodes": train_episodes,
        "seed": seed,
        "summary": {
            "pre_transfer": round(pre_transfer * 100.0, 2),
            "post_transfer": last.get("transfer", {}).get("current_transfer_est", round(pre_transfer * 100.0, 2)),
            "transfer_gain_pp": last.get("transfer", {}).get("transfer_gain_pp", 0.0),
            "immediate_success_rate": round(
                100.0 * sum(1 for e in events if e["attempt"]["immediate_success"]) / max(1, len(events)), 2
            ),
            "first_attempt_rate": round(
                100.0 * sum(1 for e in events if e["attempt"]["independent_attempt"]) / max(1, len(events)), 2
            ),
            "assist_spent": sum(e["actual_level"] for e in events),
            "cumulative_reward": round(cumulative_reward, 4),
            "final_mastery": last.get("researcher_private_state", {}).get("current_mastery"),
            "final_transfer_damage": last.get("researcher_private_state", {}).get("transfer_damage", 0.0),
            "copy_count": sum(1 for e in events if e["attempt"]["copied"]),
            "frustration_count": sum(1 for e in events if e["attempt"]["frustrated"]),
            "abandoned_count": sum(1 for e in events if e["attempt"]["abandoned"]),
        },
        "events": events,
    }
