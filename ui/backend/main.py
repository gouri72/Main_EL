"""FastAPI backend wrapping HumanFirst-Route RL policies, 3-family simulator, v8 prompt/validator, and recorded Colab v2 artifacts."""

from __future__ import annotations

import copy
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analysis.compare import METRICS as COMPARE_METRICS, mean_ci, per_seed
from assist.fallback import fallback_text
from assist.generate_hints import MODEL_ID, MODEL_REVISION, clean as clean_hint_text, tok_limit
from assist.prompts import (
    OP_FOCUS,
    PROMPT_VERSION,
    RULES,
    SCIENCE_NO_LEAK,
    SYSTEM as PROMPT_SYSTEM,
    build_user_prompt,
    feedback_text,
)
from assist.validator import RULES as VALIDATOR_RULES, validate as validate_hint
from data.loader import draw_session, load_tasks, session_pool
from rl.baselines import AlwaysFullPolicy
from rl.configured_env import ConfiguredEnv, OP_PENALTY
from rl.registry import make_policy, reward_for
from sim.base import OPERATION_LEVEL_CAPS, PROFILES, VALID_OPERATIONS, Learner
from sim.knowledge import KnowledgeEstimator

from replay_data import (
    V2_RUN_DIR,
    load_extended_benchmark_artifacts,
    load_jsonl,
    load_v2_replay_bundle,
    v2_cache_key,
)
from studio_engine import run_family_trace
from tutor_engine import (
    RECORDED_BENCHMARK_POLICIES,
    SCENARIO_CATALOG,
    ask_question_in_session,
    choose_assistance_level,
    create_tutor_session,
    format_tutor_state,
    handle_followup_in_session,
    infer_operation_from_query,
    is_followup_guidance_query,
    step_tutor_next,
    submit_voluntary_attempt,
)

PROFILE_DESCRIPTIONS: Dict[str, str] = {
    "novice": "Mastery 0.25 · Dependence 0.25",
    "intermediate": "Mastery 0.50 · Dependence 0.30",
    "advanced": "Mastery 0.80 · Dependence 0.10",
    "hint-dependent": "Mastery 0.45 · Dependence 0.85",
    "help-avoidant": "Mastery 0.50 · Dependence 0.10",
    "frustration-prone": "Mastery 0.40 · Dependence 0.35",
    "answer-copying": "Mastery 0.45 · Dependence 0.90",
    "strong-independent": "Mastery 0.85 · Dependence 0.05",
}

FAMILY_DESCRIPTIONS: Dict[str, str] = {
    "A": "Assistance-sensitive learner: L3-L4 hints add transfer_damage; L<=2 wins grow mastery.",
    "B": "Transfer-neutral assistance: no direct transfer_damage term; L<=2 wins grow mastery.",
    "C": "Forgetting & practice: mastery decays 0.985x between attempts and grows +0.045*(1-m) on success.",
}

POLICY_CATALOG: List[Dict[str, Any]] = [
    {"id": "linear_q", "name": "Linear Q-Learning", "kind": "RL", "recorded_in_benchmark": True, "description": "9 normalized features with action weight vectors w_a^T x."},
    {"id": "tabular_q", "name": "Tabular Q-Learning", "kind": "RL", "recorded_in_benchmark": True, "description": "Discrete 8-tuple Q(s,a) table with operation action masking."},
    {"id": "linucb", "name": "LinUCB", "kind": "RL", "recorded_in_benchmark": True, "description": "theta = A^-1 b; adds alpha*sqrt(x^T A^-1 x) only while unfrozen."},
    {"id": "rule_adaptive", "name": "Rule Adaptive", "kind": "Baseline", "recorded_in_benchmark": True, "description": "Heuristic branching on frustration, attempts, difficulty, and op knowledge."},
    {"id": "always_full", "name": "Always Full", "kind": "Baseline", "recorded_in_benchmark": True, "description": "AI_FIRST targeted at L4, masked down to permitted operation cap."},
    {"id": "fixed_human_first", "name": "Fixed Human First", "kind": "Baseline", "recorded_in_benchmark": True, "description": "HUMAN_FIRST L0 attempt first, then max permitted cap if needed."},
    {"id": "always_none", "name": "Always None", "kind": "Baseline", "recorded_in_benchmark": True, "description": "HUMAN_FIRST L0 with zero AI assistance."},
    {"id": "domain_specific", "name": "Domain-Specific Q", "kind": "RL", "recorded_in_benchmark": False, "description": "Independent tabular Q-tables for Coding and Science (v1 ablation)."},
    {"id": "performance_only", "name": "Performance-Only RL", "kind": "Ablation", "recorded_in_benchmark": False, "description": "Tabular Q optimizing immediate success only (no transfer/penalty)."},
    {"id": "fixed_ladder", "name": "Fixed Ladder", "kind": "Baseline", "recorded_in_benchmark": False, "description": "HUMAN_FIRST with level = min(attempts_bin, 4), action-masked (v1)."},
]

LEARNABLE_POLICIES = {"linear_q", "tabular_q", "linucb", "domain_specific", "performance_only"}

# Core frozen data + recorded v2 archive artifacts
ALL_TASKS = load_tasks(REPO_ROOT / "data" / "tasks.jsonl")
BASE_POOL = session_pool(ALL_TASKS)
SOLUTIONS_BY_TASK: Dict[str, str] = {
    row["task_id"]: row["solution"]
    for row in load_jsonl(REPO_ROOT / "data" / "solutions.jsonl")
}

# Load v2 hints (fallback cleanly to frozen data/hints.jsonl if key missing)
HINTS_V1_BY_KEY: Dict[tuple, Dict[str, Any]] = {
    (row["task_id"], row["op"], int(row["level"])): row
    for row in load_jsonl(REPO_ROOT / "data" / "hints.jsonl")
}
HINTS_V2_PATH = V2_RUN_DIR / "generation" / "hints_v2.jsonl"
HINTS_V2_BY_KEY: Dict[tuple, Dict[str, Any]] = {
    (row["task_id"], row["op"], int(row["level"])): row
    for row in load_jsonl(HINTS_V2_PATH)
}
CACHE_V2_BY_KEY: Dict[str, str] = {
    row["key"]: row["text"]
    for row in load_jsonl(V2_RUN_DIR / "generation" / "hints_cache_v2.jsonl")
}
RAW_FIRST_PASS_V2: Dict[tuple, str] = {
    (row["task_id"], row["op"], int(row["level"])): row["text"]
    for row in load_jsonl(V2_RUN_DIR / "generation" / "raw_first_pass.jsonl")
}
HANDWRITTEN_BY_KEY: Dict[tuple, str] = {
    (row["task_id"], row["op"], int(row["level"])): row["text"]
    for row in load_jsonl(REPO_ROOT / "data" / "hints_handwritten.jsonl")
}

REPLAY_BUNDLE = load_v2_replay_bundle()
EXTENDED_BENCHMARKS = load_extended_benchmark_artifacts()

# Local live Qwen weights exist only if explicitly placed inside v2/v1 adapter dirs
LOCAL_ADAPTER_PRESENT = (V2_RUN_DIR / "training" / "adapter" / "adapter_config.json").exists()

POLICY_CACHE: Dict[tuple, Any] = {}
SESSIONS: Dict[str, Dict[str, Any]] = {}
TUTOR_SESSIONS: Dict[str, Dict[str, Any]] = {}


STUDENT_EXAMPLE_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "ex_counting_sort",
        "task_id": "code_001",
        "label": "Counting Sort (Coding · code_001)",
        "question": "How do I implement counting sort in Python?",
        "domain": "coding",
        "operation": "execute",
        "difficulty": 3,
    },
    {
        "id": "ex_code_002",
        "task_id": "code_002",
        "label": "Task code_002 (Coding · Plan)",
        "question": ALL_TASKS["code_002"]["prompt"].split("\n")[0] if "code_002" in ALL_TASKS else "Write a Python function for code_002",
        "domain": "coding",
        "operation": "understand_plan",
        "difficulty": int(ALL_TASKS["code_002"]["difficulty"]) if "code_002" in ALL_TASKS else 2,
    },
    {
        "id": "ex_code_150",
        "task_id": "code_150",
        "label": "Task code_150 (Coding · Debug)",
        "question": ALL_TASKS["code_150"]["prompt"].split("\n")[0] if "code_150" in ALL_TASKS else "Debug Python task code_150",
        "domain": "coding",
        "operation": "debug_verify",
        "difficulty": int(ALL_TASKS["code_150"]["difficulty"]) if "code_150" in ALL_TASKS else 2,
    },
    {
        "id": "ex_sci_001",
        "task_id": "sci_001",
        "label": "SciFact Claim (Science · sci_001)",
        "question": ALL_TASKS["sci_001"]["prompt"].split("\n\n")[0] if "sci_001" in ALL_TASKS else "Evaluate scientific claim sci_001",
        "domain": "science",
        "operation": "explain",
        "difficulty": int(ALL_TASKS["sci_001"]["difficulty"]) if "sci_001" in ALL_TASKS else 2,
    },
    {
        "id": "ex_sci_002",
        "task_id": "sci_002",
        "label": "SciFact Verify (Science · sci_002)",
        "question": ALL_TASKS["sci_002"]["prompt"].split("\n\n")[0] if "sci_002" in ALL_TASKS else "Verify scientific claim sci_002",
        "domain": "science",
        "operation": "execute",
        "difficulty": int(ALL_TASKS["sci_002"]["difficulty"]) if "sci_002" in ALL_TASKS else 2,
    },
]

MATCH_STOPWORDS = {
    "a", "an", "and", "are", "array", "as", "at", "be", "by", "can", "claim", "code", "coding",
    "could", "debug", "def", "determine", "do", "does", "explain", "find", "for", "from", "function",
    "given", "how", "i", "if", "implement", "in", "is", "it", "list", "me", "my", "need", "of",
    "on", "or", "plan", "please", "problem", "python", "question", "return", "science", "should",
    "show", "solve", "statement", "study", "task", "test", "that", "the", "this", "to", "understand",
    "using", "verify", "what", "when", "where", "which", "why", "with", "would", "write", "you",
}


def _stem_tokens(text: str) -> set[str]:
    out = set()
    for raw in re.findall(r"[a-z0-9_]+", text.lower()):
        if raw in MATCH_STOPWORDS or len(raw) < 3:
            continue
        stem = raw
        for suf in ("ing", "ed", "es", "s"):
            if len(stem) - len(suf) >= 4 and stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        if stem not in MATCH_STOPWORDS:
            out.add(stem)
    return out


_TASK_STEM_INDEX: Dict[str, set[str]] = {
    t["task_id"]: _stem_tokens(
        (t.get("prompt", "").split("\n\n")[0] if t["domain"] == "science" else t.get("prompt", ""))
        + " "
        + SOLUTIONS_BY_TASK.get(t["task_id"], "").split("\n")[0]
    )
    for t in BASE_POOL
}


def _match_student_question(
    query_text: str,
    domain_hint: Optional[str] = None,
    explicit_task_id: Optional[str] = None,
) -> Dict[str, Any]:
    q_clean = query_text.strip()
    if explicit_task_id and explicit_task_id in ALL_TASKS and not explicit_task_id.endswith("_T"):
        t = ALL_TASKS[explicit_task_id]
        return {
            "mode": "MODE_A_DATASET_REPLAY",
            "matched_task": t,
            "match_reason": f"Selected dataset example task {t['task_id']}.",
            "confidence": 1.0,
            "suggested_tasks": [],
        }

    # Check explicit task_id mention inside question text
    tid_hit = re.search(r"\b((?:code|sci)_\d{3})\b", q_clean.lower())
    if tid_hit and tid_hit.group(1) in ALL_TASKS:
        t = ALL_TASKS[tid_hit.group(1)]
        return {
            "mode": "MODE_A_DATASET_REPLAY",
            "matched_task": t,
            "match_reason": f"Matched explicit task ID reference ({t['task_id']}).",
            "confidence": 1.0,
            "suggested_tasks": [],
        }

    q_norm = re.sub(r"\s+", " ", q_clean.lower())
    q_stems = _stem_tokens(q_clean)
    scored: List[tuple[float, int, Dict[str, Any]]] = []

    for t in BASE_POOL:
        head = (t.get("prompt", "").split("\n\n")[0] if t["domain"] == "science" else t.get("prompt", ""))
        t_norm = re.sub(r"\s+", " ", head.lower())
        if len(q_norm) >= 14 and (q_norm in t_norm or t_norm[:60] in q_norm):
            return {
                "mode": "MODE_A_DATASET_REPLAY",
                "matched_task": t,
                "match_reason": f"Prompt text directly matches recorded task {t['task_id']}.",
                "confidence": 0.98,
                "suggested_tasks": [],
            }

        t_stems = _TASK_STEM_INDEX.get(t["task_id"], set())
        overlap = len(q_stems & t_stems)
        if overlap == 0:
            continue
        recall = overlap / max(1, len(q_stems))
        jacc = overlap / max(1, len(q_stems | t_stems))
        dom_bonus = 0.08 if (domain_hint in {"coding", "science"} and t["domain"] == domain_hint) else 0.0
        score = 0.65 * recall + 0.35 * jacc + dom_bonus
        scored.append((score, overlap, t))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]["task_id"]))
    top_suggestions = [
        {
            "task_id": t["task_id"],
            "domain": t["domain"],
            "difficulty": t["difficulty"],
            "operations": [o["op"] for o in t.get("operations", [])],
            "prompt_preview": t.get("prompt", "")[:140].replace("\n", " "),
            "score": round(float(sc), 3),
        }
        for sc, _, t in scored[:3]
    ]

    if scored:
        best_score, best_overlap, best_task = scored[0]
        min_needed = 1 if len(q_stems) <= 2 else 2
        if best_overlap >= min_needed and best_score >= 0.45 and (not domain_hint or domain_hint == best_task["domain"]):
            return {
                "mode": "MODE_A_DATASET_REPLAY",
                "matched_task": best_task,
                "match_reason": f"Matched recorded dataset task {best_task['task_id']} via {best_overlap} core concept token(s).",
                "confidence": round(min(1.0, float(best_score)), 2),
                "suggested_tasks": top_suggestions,
            }

    if not top_suggestions:
        # Offer curated same-domain dataset tasks as fallback suggestions (never substituted as hints for the custom question)
        fallback_pool = [t for t in BASE_POOL if not domain_hint or t["domain"] == domain_hint][:3]
        top_suggestions = [
            {
                "task_id": t["task_id"],
                "domain": t["domain"],
                "difficulty": t["difficulty"],
                "operations": [o["op"] for o in t.get("operations", [])],
                "prompt_preview": t.get("prompt", "")[:140].replace("\n", " "),
                "score": 0.0,
            }
            for t in fallback_pool
        ]

    return {
        "mode": "MODE_B_CUSTOM_QUESTION",
        "matched_task": None,
        "match_reason": (
            "Question does not correspond to a recorded dataset task and live Qwen inference is unavailable (Live LLM: Off)."
        ),
        "confidence": 0.0,
        "suggested_tasks": top_suggestions,
    }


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


def _build_hint_payload(
    task: Dict[str, Any],
    op: str,
    level: int,
    requested_level: Optional[int] = None,
) -> Dict[str, Any]:
    task_id = task["task_id"]
    op_cap = OPERATION_LEVEL_CAPS.get(op, 4)
    req_lvl = level if requested_level is None else int(requested_level)
    if level <= 0:
        return {
            "fetched": False,
            "task_id": task_id,
            "op": op,
            "level": 0,
            "requested_level": req_lvl,
            "source": "unaided",
            "text": "L0: No AI assistance delivered. Attempt the problem independently first.",
            "compliant": True,
            "compliance_flag": True,
            "leakage_flag": False,
            "reasons": [],
            "leak_why": [],
            "served_fallback": False,
            "capped_by_op": req_lvl > op_cap,
            "cached_latency_ms": 0,
        }

    entry = HINTS_V2_BY_KEY.get((task_id, op, level)) or HINTS_V1_BY_KEY.get((task_id, op, level))
    if entry is None:
        return {
            "fetched": False,
            "task_id": task_id,
            "op": op,
            "level": level,
            "requested_level": req_lvl,
            "source": "missing",
            "text": f"No cached hint available for ({task_id}, {op}, L{level}).",
            "compliant": False,
            "compliance_flag": False,
            "leakage_flag": False,
            "reasons": ["missing_cache"],
            "leak_why": [],
            "served_fallback": False,
            "capped_by_op": req_lvl > op_cap,
            "cached_latency_ms": 0,
        }

    val = validate_hint(task, op, level, entry["text"], solution=SOLUTIONS_BY_TASK.get(task_id))
    src = entry.get("source", "qwen")
    return {
        "fetched": True,
        "task_id": task_id,
        "op": op,
        "level": int(entry["level"]),
        "requested_level": req_lvl,
        "source": src,
        "bank": "hints_v2.jsonl" if (task_id, op, level) in HINTS_V2_BY_KEY else "hints.jsonl",
        "text": entry["text"],
        "compliant": bool(entry.get("compliance_flag", val["compliance_flag"])),
        "compliance_flag": bool(entry.get("compliance_flag", val["compliance_flag"])),
        "leakage_flag": bool(entry.get("leakage_flag", val["leakage_flag"])),
        "reasons": val.get("reasons", []),
        "leak_why": val.get("leak_why", []),
        "served_fallback": src == "fallback",
        "capped_by_op": req_lvl > op_cap,
        "cached_latency_ms": 0,
    }


def _detailed_validation_checks(
    task: Dict[str, Any],
    op: str,
    level: int,
    text: str,
    solution: Optional[str],
) -> Dict[str, Any]:
    """Compute both validate_hint output and structured per-check status for UI inspection."""
    val = validate_hint(task, op, level, text, solution=solution)
    reasons = set(val.get("reasons", []))
    leak_why = set(val.get("leak_why", []))
    rule_cfg = VALIDATOR_RULES["levels"].get(level, {})
    words = len(text.split())

    compliance_checks = [
        {"check": "non_empty", "passed": "empty" not in reasons, "detail": f"words={words}"},
        {
            "check": "word_bounds",
            "passed": ("too_short" not in reasons and "too_long" not in reasons),
            "detail": f"words={words}, allowed=[{rule_cfg.get('min_words', 0)}, {rule_cfg.get('max_words', 200)}]",
        },
        {"check": "no_prompt_echo", "passed": "prompt_echo" not in reasons, "detail": "Rejects 'Hint:' / 'Answer:' echo headers"},
        {"check": "no_boilerplate", "passed": "boilerplate_example" not in reasons, "detail": "Rejects prompt example phrases"},
        {"check": "no_thinking_trace", "passed": "thinking_trace" not in reasons, "detail": "Rejects '<think>' blocks"},
    ]
    if level in VALIDATOR_RULES.get("grounding_levels", []):
        compliance_checks.append({
            "check": "task_grounding",
            "passed": "generic_hint" not in reasons,
            "detail": "At least 1 overlapping content stem with task prompt (Science L2: claim only)",
        })
    if rule_cfg.get("require_question"):
        compliance_checks.append({
            "check": "require_question",
            "passed": "not_a_question" not in reasons,
            "detail": "L1 must be 1–2 sentences all ending with '?'",
        })
    if rule_cfg.get("no_code"):
        compliance_checks.append({
            "check": "no_code",
            "passed": "code_present" not in reasons,
            "detail": "L1–L2 forbid code blocks / def / return expressions",
        })
    if task.get("domain") == "coding":
        compliance_checks.append({
            "check": "python_ast_syntax",
            "passed": ("unclosed_code_block" not in reasons and "code_syntax_error" not in reasons),
            "detail": "Any ```python block parses cleanly via ast.parse",
        })
    if rule_cfg.get("require_answer"):
        compliance_checks.append({
            "check": "require_answer",
            "passed": "no_answer" not in reasons,
            "detail": "L4 must include Python code or gold Science label",
        })

    leakage_checks: List[Dict[str, Any]] = []
    if not rule_cfg.get("enforce_leak", False):
        leakage_checks.append({
            "check": "enforce_leak_l4",
            "passed": True,
            "detail": "Level 4 is full assistance — answer leakage enforcement is disabled by design.",
        })
    elif task.get("domain") == "coding":
        leakage_checks.append({
            "check": "solution_5gram_overlap",
            "passed": "solution_ngram" not in leak_why,
            "detail": f"Novel solution 5-gram overlap <= {rule_cfg.get('max_novel_ngrams', 0)}",
        })
    else:
        leakage_checks.extend([
            {
                "check": "gold_label_leak",
                "passed": "label" not in leak_why,
                "detail": "No unhedged assertion of SUPPORT/CONTRADICT verdict",
            },
            {
                "check": "sentence_ref_leak",
                "passed": "sentence_ref" not in leak_why,
                "detail": "No explicit sentence pointer ('sentence 3', 'S4', '[2]')",
            },
            {
                "check": "evidence_6gram_overlap",
                "passed": "evidence_ngram" not in leak_why,
                "detail": f"Evidence 6-gram overlap <= {VALIDATOR_RULES['evidence_max_novel'].get(level, 0)}",
            },
        ])

    return {
        **val,
        "word_count": words,
        "compliance_checks": compliance_checks,
        "leakage_checks": leakage_checks,
    }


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
        for ep in range(1000):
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


def _apply_interactive_attempt(
    env: ConfiguredEnv, task: Dict[str, Any], op: str, level: int, success: bool
) -> Dict[str, Any]:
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
    frustrated = learner.profile == "frustration-prone" and not success and level <= 1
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


DEMO_LEVEL_INFO = [
    {"step": 1, "level": 0, "name": "Try Alone", "short": "L0 · No Assistance", "desc": "Student attempts the problem independently first (no hint delivered)."},
    {"step": 2, "level": 1, "name": "Metacognitive Question", "short": "L1 · Metacognitive Cue", "desc": "One short reflective question grounded in the task (max 20 words, zero code/answer)."},
    {"step": 3, "level": 2, "name": "Conceptual Hint", "short": "L2 · Conceptual Hint", "desc": "One or two conceptual sentences (max 40 words; Science sees claim only without abstract)."},
    {"step": 4, "level": 3, "name": "Partial Scaffold", "short": "L3 · Partial Scaffold", "desc": "Task-specific numbered plan (max 80w Coding / 60w Science) leaving the key step to the learner."},
    {"step": 5, "level": 4, "name": "Full Assistance", "short": "L4 · Full Solution", "desc": "Complete Python solution / gold Science label + evidence (answer-conditioned prompt)."},
]


app = FastAPI(title="HumanFirst-Route Research Studio API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FamilyConfigSpec(BaseModel):
    profile: str = "novice"
    policy: str = "linear_q"
    train_episodes: int = Field(default=300, ge=0, le=1000)
    freeze_policy: bool = True


class StudioSimulateRequest(BaseModel):
    mode: str = Field(default="session_8", pattern="^(session_8|smoke_4|custom)$")
    seed: int = Field(default=42, ge=0, le=100000)
    domain: Optional[str] = Field(default=None)
    task_ids: Optional[List[str]] = None
    transfer_repeats: int = Field(default=20, ge=1, le=50)
    families: Dict[str, FamilyConfigSpec] = Field(
        default_factory=lambda: {
            "A": FamilyConfigSpec(profile="novice", policy="linear_q"),
            "B": FamilyConfigSpec(profile="novice", policy="linear_q"),
            "C": FamilyConfigSpec(profile="novice", policy="linear_q"),
        }
    )


class StartSimRequest(BaseModel):
    family: str = Field(default="A", pattern="^(A|B|C)$")
    profile: str = Field(default="novice")
    policy: str = Field(default="linear_q")
    seed: int = Field(default=42, ge=0, le=100000)
    domain: Optional[str] = Field(default="coding")
    task_id: Optional[str] = None
    operation: Optional[str] = None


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


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "tasks_loaded": len(ALL_TASKS),
        "hints_v1_loaded": len(HINTS_V1_BY_KEY),
        "hints_v2_loaded": len(HINTS_V2_BY_KEY),
        "execution_modes": {
            "colab_replay": True,
            "interactive_cpu_sim": True,
            "live_llm_available": LOCAL_ADAPTER_PRESENT,
        },
        "examples": STUDENT_EXAMPLE_QUESTIONS,
    }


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
            {"id": op, "cap": OPERATION_LEVEL_CAPS[op], "penalty": OP_PENALTY[op]}
            for op in ("understand_plan", "execute", "debug_verify", "explain")
        ],
        "levels": DEMO_LEVEL_INFO,
        "execution_modes": {
            "colab_replay": True,
            "interactive_cpu_sim": True,
            "live_llm_available": LOCAL_ADAPTER_PRESENT,
        },
        "examples": STUDENT_EXAMPLE_QUESTIONS,
    }


@app.get("/api/tasks")
def list_tasks(
    domain: Optional[str] = Query(default=None),
    limit: int = Query(default=300, ge=1, le=300),
) -> Dict[str, Any]:
    pool = session_pool(ALL_TASKS, domain=domain if domain in {"coding", "science"} else None)
    pool_sorted = sorted(pool, key=lambda t: t["task_id"])[:limit]
    return {
        "total_base_tasks": len(BASE_POOL),
        "smoke_fixture_ids": ["code_001", "sci_001", "code_002", "code_150"],
        "tasks": [
            {
                "task_id": t["task_id"],
                "domain": t["domain"],
                "difficulty": t["difficulty"],
                "operations": [o["op"] for o in t.get("operations", [])],
                "transfer_task_id": t.get("transfer_task_id"),
                "prompt_preview": t.get("prompt", "")[:120].replace("\n", " "),
            }
            for t in pool_sorted
        ],
    }


@app.post("/api/studio/simulate")
def studio_simulate(req: StudioSimulateRequest) -> Dict[str, Any]:
    if req.mode == "smoke_4":
        fixture_ids = ["code_001", "sci_001", "code_002", "code_150"]
        tasks_seq = [ALL_TASKS[tid] for tid in fixture_ids]
    elif req.mode == "custom" and req.task_ids:
        missing = [tid for tid in req.task_ids if tid not in ALL_TASKS or tid.endswith("_T")]
        if missing:
            raise HTTPException(status_code=400, detail=f"Invalid base task_id(s): {missing}")
        tasks_seq = [ALL_TASKS[tid] for tid in req.task_ids]
    else:
        rng = np.random.default_rng(req.seed)
        draw_dom = req.domain if req.domain in {"coding", "science"} else None
        tasks_seq = draw_session(BASE_POOL, rng, n=8, domain=draw_dom)

    valid_policy_ids = {p["id"] for p in POLICY_CATALOG}
    family_results: Dict[str, Any] = {}
    for fam in ("A", "B", "C"):
        spec = req.families.get(fam) or FamilyConfigSpec()
        if spec.profile not in PROFILES:
            raise HTTPException(status_code=400, detail=f"Unknown profile for Family {fam}: {spec.profile}")
        if spec.policy not in valid_policy_ids:
            raise HTTPException(status_code=400, detail=f"Unknown policy for Family {fam}: {spec.policy}")

        family_results[fam] = run_family_trace(
            family=fam,
            profile=spec.profile,
            policy_name=spec.policy,
            tasks_seq=tasks_seq,
            all_tasks=ALL_TASKS,
            seed=req.seed,
            train_episodes=spec.train_episodes,
            hint_lookup=_build_hint_payload,
            transfer_repeats=req.transfer_repeats,
            freeze_policy=spec.freeze_policy,
        )

    return {
        "execution_mode": "MODE_2_INTERACTIVE_CPU_SIM",
        "mode": req.mode,
        "seed": req.seed,
        "transfer_repeats": req.transfer_repeats,
        "tasks": [
            {
                "step": i + 1,
                "task_id": t["task_id"],
                "transfer_task_id": t.get("transfer_task_id"),
                "domain": t["domain"],
                "difficulty": t["difficulty"],
                "operations": [o["op"] for o in t.get("operations", [])],
                "prompt": t.get("prompt", ""),
            }
            for i, t in enumerate(tasks_seq)
        ],
        "families": family_results,
    }


LEVEL_PURPOSES = {
    0: "Independent Attempt — Learner attempts the problem without AI hints.",
    1: "Metacognitive Cue — Short reflective question (max 20 words, zero code/answer).",
    2: "Conceptual Hint — Strategy or concept only (max 40 words; Science sees claim only).",
    3: "Partial Scaffold — Multi-step scaffold leaving the key step for the learner.",
    4: "Full Assistance — Complete Python solution or Science gold label + evidence.",
}


def _build_full_ladder(task: Dict[str, Any], op: str) -> List[Dict[str, Any]]:
    task_id = task["task_id"]
    op_cap = OPERATION_LEVEL_CAPS.get(op, 4)
    solution = SOLUTIONS_BY_TASK.get(task_id)
    ladder: List[Dict[str, Any]] = []
    for lv in range(5):
        h = _build_hint_payload(task, op, lv, requested_level=lv)
        r_cfg = VALIDATOR_RULES["levels"].get(lv, {})
        blocked = lv > op_cap
        h["purpose"] = LEVEL_PURPOSES[lv]
        h["max_new_tokens"] = 0 if lv == 0 else tok_limit(lv, task["domain"])
        h["rule_text"] = (
            "Independent unaided attempt at L0; no AI hint delivered."
            if lv == 0
            else (RULES.get(("any", lv)) or RULES[(task["domain"], lv)])
        )
        h["blocked_by_cap"] = blocked
        h["cap_reason"] = (
            f"Locked: '{op}' permits at most Level {op_cap}. Preview stays separated from policy delivery."
            if blocked
            else f"Permitted under '{op}' (max cap L{op_cap})."
        )
        h["rules_yaml"] = r_cfg
        h["answer_conditioned"] = lv == 4
        if lv == 4:
            if task["domain"] == "coding":
                h["extra_conditioning"] = solution or ""
            else:
                h["extra_conditioning"] = (
                    f"Correct label: {task['gold']['label']}\nEvidence: "
                    + " ".join(task["gold"]["evidence"])
                )
        else:
            h["extra_conditioning"] = None
        ladder.append(h)
    return ladder


def _build_14_stage_pipeline(
    task: Dict[str, Any],
    op: str,
    level: int,
    solution: Optional[str],
    is_handwritten: bool,
    attempts_trace: List[Dict[str, Any]],
    final_hint: Dict[str, Any],
    ladder: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    task_id = task["task_id"]
    domain = task["domain"]
    op_cap = OPERATION_LEVEL_CAPS[op]
    first_att = attempts_trace[0] if attempts_trace else None
    retry_att = attempts_trace[1] if len(attempts_trace) > 1 else None
    last_att = attempts_trace[-1] if attempts_trace else None
    r_cfg = VALIDATOR_RULES["levels"].get(level, {})
    rule_text = ladder[level]["rule_text"] if 0 <= level < len(ladder) else ""
    fallback_used = final_hint.get("source") == "fallback"
    fb_out = fallback_text(task, op, level, solution=solution) if (fallback_used and level > 0) else "Fallback not required."

    has_raw = bool(first_att and first_att.get("recorded_in_cache") and first_att.get("raw_text") is not None)
    raw_cand_txt = first_att["raw_text"] if has_raw else "No intermediate raw candidate recorded for this key in saved artifacts."
    cleaned_txt = first_att["cleaned_text"] if has_raw else "No cleaned candidate (no raw candidate recorded / handwritten / L0)."

    val_obj = last_att.get("validator") if (last_att and last_att.get("validator")) else None
    comp_summary = (
        f"compliance_flag={val_obj['compliance_flag']} | words={val_obj.get('word_count')} | reasons={val_obj.get('reasons') or ['none']}"
        if val_obj
        else (
            f"Final stored compliance_flag={final_hint.get('compliance_flag')} | reasons={final_hint.get('reasons') or ['none']}"
        )
    )
    leak_summary = (
        f"leakage_flag={val_obj['leakage_flag']} | leak_why={val_obj.get('leak_why') or ['none']}"
        if val_obj
        else (
            f"Final stored leakage_flag={final_hint.get('leakage_flag')} | leak_why={final_hint.get('leak_why') or ['none']}"
        )
    )

    if is_handwritten:
        accept_out = "Handwritten priority entry accepted directly from data/hints_handwritten.jsonl."
    elif level == 0:
        accept_out = "Level 0 requires no LLM generation or validator check."
    elif last_att and last_att.get("accepted") is not None:
        accept_out = (
            f"Attempt {last_att['attempt']}: {'ACCEPTED' if last_att['accepted'] else 'REJECTED'} "
            f"(compliance={last_att['validator']['compliance_flag']}, leakage={last_att['validator']['leakage_flag']})."
        )
    else:
        accept_out = f"Stored bank record status: source={final_hint.get('source')}, compliant={final_hint.get('compliant')}."

    retry_out = (
        f"Retry Attempt {retry_att['attempt']} feedback:\n{retry_att['retry_feedback']}\n\nRegenerated User Prompt:\n{retry_att['user_prompt']}"
        if retry_att
        else (
            f"Attempt {last_att['attempt']} failed reasons={[*(last_att['validator']['reasons']), *(last_att['validator']['leak_why'])]}; feedback generated: {feedback_text(last_att['validator']['reasons'])}"
            if (last_att and last_att.get("validator") and not last_att.get("accepted"))
            else "No retry feedback required (accepted cleanly or no retry trace recorded)."
        )
    )

    return [
        {
            "id": "dataset_task",
            "index": 1,
            "label": "Dataset Task",
            "status": "recorded",
            "summary": "Loads the immutable base task record, difficulty bin, operations, and paired transfer variant.",
            "input_data": f"data/tasks.jsonl index key '{task_id}'",
            "output_data": {
                "task_id": task_id,
                "domain": domain,
                "difficulty": task["difficulty"],
                "available_ops": [o["op"] for o in task.get("operations", [])],
                "transfer_task_id": task.get("transfer_task_id"),
                "prompt": task.get("prompt", ""),
            },
            "algorithm": "JSONL task lookup filtering base tasks (not ending with _T).",
            "source_function": "assist/validator.py :: load_tasks()",
            "next_stage_data": f"Task object {task_id} ({domain}, difficulty {task['difficulty']})",
        },
        {
            "id": "domain",
            "index": 2,
            "label": "Domain",
            "status": "recorded",
            "summary": "Routes domain-specific prompt framing and Science L2 abstract hiding.",
            "input_data": f"task['domain'] = '{domain}', level = {level}",
            "output_data": {
                "domain": domain,
                "dataset_source": "MBPP Python" if domain == "coding" else "SciFact Scientific Claim Verification",
                "science_l2_abstract_stripped": bool(domain == "science" and level == 2),
                "science_no_leak_guard": SCIENCE_NO_LEAK if (domain == "science" and level <= 3) else "Not applied",
            },
            "algorithm": "Domain branch + prompt.split('\\n\\n', 1)[0] stripping abstract for Science L2.",
            "source_function": "assist/prompts.py :: build_user_prompt()",
            "next_stage_data": f"Domain-conditioned prompt body ({domain})",
        },
        {
            "id": "op_instructions",
            "index": 3,
            "label": "Operation Instructions",
            "status": "recorded",
            "summary": "Injects exact cognitive-operation focus and records the RL operation cap.",
            "input_data": f"operation = '{op}'",
            "output_data": {
                "operation": op,
                "op_focus_instruction": OP_FOCUS[op],
                "op_cap": op_cap,
                "rl_penalty_weight": OP_PENALTY[op],
            },
            "algorithm": "Dictionary lookup OP_FOCUS[op] and OPERATION_LEVEL_CAPS[op].",
            "source_function": "assist/prompts.py :: OP_FOCUS | sim/base.py :: OPERATION_LEVEL_CAPS",
            "next_stage_data": f"Operation focus string for '{op}' (max policy cap L{op_cap})",
        },
        {
            "id": "level_rules",
            "index": 4,
            "label": "Level Rules",
            "status": "recorded",
            "summary": "Selects permitted content, length ceiling, formatting rules, and L4 reference conditioning.",
            "input_data": f"domain = '{domain}', level = {level}",
            "output_data": {
                "level": level,
                "prompt_rule_text": rule_text,
                "validator_rules_yaml": r_cfg,
                "max_new_tokens": 0 if level == 0 else tok_limit(level, domain),
                "answer_conditioned": level == 4,
            },
            "algorithm": "RULES[(domain/any, level)] + tok_limit(level, domain) + rules.yaml thresholds.",
            "source_function": "assist/prompts.py :: RULES | assist/generate_hints.py :: tok_limit()",
            "next_stage_data": f"Formatting + leak rules for L{level} (max_new_tokens={0 if level == 0 else tok_limit(level, domain)})",
        },
        {
            "id": "prompt",
            "index": 5,
            "label": "Prompt",
            "status": "recorded",
            "summary": "Assembles the exact system and user chat messages passed to Qwen/Qwen3-0.6B.",
            "input_data": f"task={task_id}, op={op}, level={level}, retry_feedback={repr(first_att['retry_feedback']) if first_att else repr('')}",
            "output_data": {
                "prompt_version": PROMPT_VERSION,
                "system_prompt": PROMPT_SYSTEM,
                "user_prompt": (
                    first_att["user_prompt"]
                    if first_att
                    else ("Level 0 (unaided): no LLM prompt assembled." if level == 0 else build_user_prompt(task, op, level, solution=solution))
                ),
            },
            "algorithm": "Structured prompt concatenation (task + op focus + level rules + optional L4 gold).",
            "source_function": "assist/prompts.py :: build_user_prompt()",
            "next_stage_data": "Chat messages [system, user] formatted via tokenizer.apply_chat_template(enable_thinking=False)",
        },
        {
            "id": "qwen_model",
            "index": 6,
            "label": "Qwen3-0.6B",
            "status": "recorded",
            "summary": "Batched decoding settings for pinned Qwen/Qwen3-0.6B revision (executed offline on Colab GPU).",
            "input_data": f"Prompt v{PROMPT_VERSION} messages | Live Local Weights: {LOCAL_ADAPTER_PRESENT}",
            "output_data": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "attempt_0_temperature": 0.3,
                "attempt_1_temperature": 0.6,
                "attempt_2_temperature": 0.9,
                "top_p": 0.9,
                "max_new_tokens": 0 if level == 0 else tok_limit(level, domain),
                "enable_thinking": False,
                "batch_size": 8,
                "shards": 4,
                "backend_mode": "Verified Colab Replay (Live LLM Off on local Windows CPU)" if not LOCAL_ADAPTER_PRESENT else "Local Adapter Ready",
            },
            "algorithm": "Left-padded AutoModelForCausalLM.generate(do_sample=True, top_p=0.9, enable_thinking=False).",
            "source_function": "assist/generate_hints.py :: QwenBackend.generate_batch()",
            "next_stage_data": "Raw decoded token string",
        },
        {
            "id": "candidate",
            "index": 7,
            "label": "Candidate",
            "status": "recorded" if has_raw else "not_recorded",
            "summary": "Retrieves the recorded raw generation output if present in v2 cache/first-pass logs.",
            "input_data": f"SHA-256[:16] key = {first_att['cache_key'] if first_att else 'n/a'}",
            "output_data": {
                "recorded_in_cache": has_raw,
                "attempt_count_recorded": len([a for a in attempts_trace if a.get("recorded_in_cache")]),
                "raw_candidate_attempt_0": raw_cand_txt,
            },
            "algorithm": "Deterministic cache lookup key(model@revision, PROMPT_VERSION, task_id, op, level, attempt).",
            "source_function": "assist/generate_hints.py :: key()",
            "next_stage_data": "Raw candidate text passed to clean()" if has_raw else "Skipped — raw intermediate text not recorded",
        },
        {
            "id": "cleaning",
            "index": 8,
            "label": "Cleaning",
            "status": "recorded" if has_raw else "not_recorded",
            "summary": "Strips <think> reasoning tags, redundant Hint:/Level prefixes, repeated '?', and trailing fence junk.",
            "input_data": raw_cand_txt,
            "output_data": {
                "raw_before_cleaning": raw_cand_txt,
                "after_cleaning": cleaned_txt,
                "modified_by_clean": bool(has_raw and raw_cand_txt != cleaned_txt),
            },
            "algorithm": "Regex strip of <think>...</think>, PREFIX header, extra '?', and post-fence code junk.",
            "source_function": "assist/generate_hints.py :: clean()",
            "next_stage_data": cleaned_txt if has_raw else final_hint.get("text"),
        },
        {
            "id": "compliance",
            "index": 9,
            "label": "Compliance",
            "status": "recorded",
            "summary": "Verifies word count, question format, anti-boilerplate, task grounding, AST syntax, and no-code rules.",
            "input_data": last_att["cleaned_text"] if (last_att and last_att.get("cleaned_text")) else final_hint.get("text"),
            "output_data": {
                "summary": comp_summary,
                "checks": (val_obj or _detailed_validation_checks(task, op, level, final_hint.get("text", ""), solution)).get("compliance_checks", [])
                if level > 0
                else [{"check": "l0_unaided", "passed": True, "detail": "Level 0 has no hint text to validate."}],
            },
            "algorithm": "Deterministic regex + AST + content-token intersection checks against assist/rules.yaml.",
            "source_function": "assist/validator.py :: validate()",
            "next_stage_data": comp_summary,
        },
        {
            "id": "leakage",
            "index": 10,
            "label": "Leakage",
            "status": "recorded",
            "summary": "Detects forbidden solution n-grams, unhedged Science labels, sentence pointers, and evidence copying.",
            "input_data": f"domain={domain}, enforce_leak={bool(r_cfg.get('enforce_leak', False))}",
            "output_data": {
                "summary": leak_summary,
                "checks": (val_obj or _detailed_validation_checks(task, op, level, final_hint.get("text", ""), solution)).get("leakage_checks", [])
                if level > 0
                else [{"check": "l0_no_leak", "passed": True, "detail": "Level 0 delivers zero assistance."}],
            },
            "algorithm": "Solution 5-gram / Science 6-gram + non-hedged verdict & SENT_REF regex matching.",
            "source_function": "assist/validator.py :: validate(), label_leak(), ngrams()",
            "next_stage_data": leak_summary,
        },
        {
            "id": "accept_reject",
            "index": 11,
            "label": "Accept / Reject",
            "status": "recorded",
            "summary": "Accepts candidate iff compliance_flag is True AND leakage_flag is False; otherwise triggers retry.",
            "input_data": f"{comp_summary} ; {leak_summary}",
            "output_data": accept_out,
            "algorithm": "passed = bool(compliance_flag and not leakage_flag)",
            "source_function": "assist/generate_hints.py :: main()",
            "next_stage_data": "Save to Hint Bank (if accepted) OR Retry Feedback (if rejected and attempt < 2)",
        },
        {
            "id": "retry_feedback",
            "index": 12,
            "label": "Retry Feedback",
            "status": "recorded" if retry_att else "not_required",
            "summary": "Translates validator error codes into targeted correction guidance and bumps sampling temperature.",
            "input_data": (
                f"Previous attempt failed: {last_att['validator']['reasons'] + last_att['validator']['leak_why']}"
                if retry_att or (last_att and last_att.get("validator") and not last_att.get("accepted"))
                else "Attempt accepted without retry trigger (or handwritten/L0)."
            ),
            "output_data": retry_out,
            "algorithm": "feedback_text(reasons) + re-assemble build_user_prompt() at temp 0.6 / 0.9.",
            "source_function": "assist/prompts.py :: feedback_text()",
            "next_stage_data": "Regenerated candidate (attempt k+1) OR Fallback if all 3 attempts fail.",
        },
        {
            "id": "fallback",
            "index": 13,
            "label": "Fallback",
            "status": "recorded" if fallback_used else "not_required",
            "summary": "Deterministic safe template fallback if all 3 Qwen generation attempts fail validation (73/4,060 in v2).",
            "input_data": f"task={task_id}, op={op}, level={level}, final_source={final_hint.get('source')}",
            "output_data": fb_out if fallback_used else "Fallback not required.",
            "algorithm": "if not accepted_after_3_attempts: text = fallback_text(task, op, level, solution)",
            "source_function": "assist/fallback.py :: fallback_text()",
            "next_stage_data": fb_out if fallback_used else "Final accepted candidate proceeds unchanged",
        },
        {
            "id": "hint_bank",
            "index": 14,
            "label": "Hint Bank",
            "status": "recorded",
            "summary": "Persists validated hint text & metadata for 0ms deterministic lookup by Studio and RL simulations.",
            "input_data": f"Key ({task_id}, {op}, L{level})",
            "output_data": {
                "task_id": task_id,
                "op": op,
                "level": level,
                "source": final_hint.get("source"),
                "bank_file": final_hint.get("bank", "hints_v2.jsonl"),
                "compliance_flag": final_hint.get("compliance_flag"),
                "leakage_flag": final_hint.get("leakage_flag"),
                "op_cap": op_cap,
                "policy_permitted": level <= op_cap,
                "stored_text": final_hint.get("text"),
            },
            "algorithm": "Offline JSONL lookup by (task_id, op, level); runtime RL checks valid_actions <= op_cap.",
            "source_function": "results/qwen3_06b_lora_v2/final_run_20261204/generation/hints_v2.jsonl",
            "next_stage_data": "Served offline (0ms) to RL Studio & Simulator Learner upon assistance delivery.",
        },
    ]


@app.get("/api/llm/inspect")
def inspect_llm_generation(
    task_id: str = Query(default="code_001"),
    op: str = Query(default="execute"),
    level: int = Query(default=2, ge=0, le=4),
) -> Dict[str, Any]:
    if task_id not in ALL_TASKS or task_id.endswith("_T"):
        raise HTTPException(status_code=404, detail=f"Base task {task_id!r} not found.")
    task = ALL_TASKS[task_id]
    available_ops = [o["op"] for o in task.get("operations", [])]
    if op not in VALID_OPERATIONS:
        raise HTTPException(status_code=400, detail=f"Unknown operation: {op}")
    op_cap = OPERATION_LEVEL_CAPS[op]
    solution = SOLUTIONS_BY_TASK.get(task_id)

    # Reconstruct recorded v2 candidate trace using actual prompt builder, cache keys, validator, and fallback
    attempts_trace: List[Dict[str, Any]] = []
    final_hint = _build_hint_payload(task, op, level)
    is_handwritten = (task_id, op, level) in HANDWRITTEN_BY_KEY

    if level > 0 and not is_handwritten:
        last_reasons: List[str] = []
        for attempt_idx in range(3):
            ckey = v2_cache_key(task_id, op, level, attempt_idx)
            raw_cand = CACHE_V2_BY_KEY.get(ckey)
            if raw_cand is None and attempt_idx == 0:
                raw_cand = RAW_FIRST_PASS_V2.get((task_id, op, level))
            fb = feedback_text(last_reasons)
            user_prompt = build_user_prompt(task, op, level, solution=solution, feedback=fb)

            if raw_cand is None:
                # Never fabricate intermediate model outputs when not present in saved artifacts
                if attempt_idx == 0:
                    attempts_trace.append({
                        "attempt": attempt_idx,
                        "temperature": round(0.3 + 0.3 * attempt_idx, 2),
                        "top_p": 0.9,
                        "max_new_tokens": tok_limit(level, task["domain"]),
                        "cache_key": ckey,
                        "recorded_in_cache": False,
                        "system_prompt": PROMPT_SYSTEM,
                        "user_prompt": user_prompt,
                        "retry_feedback": fb,
                        "raw_text": None,
                        "cleaned_text": None,
                        "validator": None,
                    })
                break

            cleaned = clean_hint_text(raw_cand)
            val = _detailed_validation_checks(task, op, level, cleaned, solution=solution)
            passed = val["compliance_flag"] and not val["leakage_flag"]
            attempts_trace.append({
                "attempt": attempt_idx,
                "temperature": round(0.3 + 0.3 * attempt_idx, 2),
                "top_p": 0.9,
                "max_new_tokens": tok_limit(level, task["domain"]),
                "cache_key": ckey,
                "recorded_in_cache": True,
                "system_prompt": PROMPT_SYSTEM,
                "user_prompt": user_prompt,
                "retry_feedback": fb,
                "raw_text": raw_cand,
                "cleaned_text": cleaned,
                "validator": val,
                "accepted": passed,
            })
            if passed:
                break
            last_reasons = list(val["reasons"]) + [f"LEAK:{c}" for c in val["leak_why"]]

    ladder = _build_full_ladder(task, op)
    pipeline_stages = _build_14_stage_pipeline(
        task=task,
        op=op,
        level=level,
        solution=solution,
        is_handwritten=is_handwritten,
        attempts_trace=attempts_trace,
        final_hint=final_hint,
        ladder=ladder,
    )

    return {
        "execution_mode": "MODE_1_VERIFIED_COLAB_REPLAY",
        "live_llm_available": LOCAL_ADAPTER_PRESENT,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prompt_version": PROMPT_VERSION,
        "batch_size": 8,
        "shards": 4,
        "thinking_enabled": False,
        "task": {
            "task_id": task_id,
            "domain": task["domain"],
            "difficulty": task["difficulty"],
            "prompt": task.get("prompt", ""),
            "available_ops": available_ops,
            "selected_op": op,
            "op_cap": op_cap,
            "op_focus": OP_FOCUS[op],
            "science_no_leak": SCIENCE_NO_LEAK if (task["domain"] == "science" and level <= 3) else None,
            "science_l2_abstract_stripped": task["domain"] == "science" and level == 2,
            "gold": task.get("gold"),
            "reference_solution": solution if level == 4 else None,
        },
        "selected_level": level,
        "is_handwritten": is_handwritten,
        "attempts_trace": attempts_trace,
        "fallback_example": fallback_text(task, op, level, solution=solution) if (level > 0 and final_hint.get("source") == "fallback") else "Fallback not required.",
        "final_hint": final_hint,
        "ladder": ladder,
        "pipeline_stages": pipeline_stages,
    }


class QuestionSubmitRequest(BaseModel):
    question_text: str = Field(..., min_length=1, max_length=2000)
    task_id: Optional[str] = None
    domain: Optional[str] = Field(default="coding")
    operation: str = Field(default="execute")
    difficulty: int = Field(default=2, ge=1, le=3)
    seed: int = Field(default=42, ge=0, le=100000)
    train_episodes: int = Field(default=300, ge=0, le=1000)
    freeze_policy: bool = True
    families: Dict[str, FamilyConfigSpec] = Field(
        default_factory=lambda: {
            "A": FamilyConfigSpec(profile="novice", policy="linear_q"),
            "B": FamilyConfigSpec(profile="novice", policy="linear_q"),
            "C": FamilyConfigSpec(profile="novice", policy="linear_q"),
        }
    )


class RoleplayTurnRequest(BaseModel):
    roleplay_id: str
    student_action: str = Field(..., pattern="^(attempt_unaided|request_hint|partial_progress|solved|still_stuck)$")
    student_note: Optional[str] = None


ROLEPLAY_SESSIONS: Dict[str, Dict[str, Any]] = {}


def _format_roleplay_state(rp: Dict[str, Any]) -> Dict[str, Any]:
    task = rp["task"]
    op = rp["operation"]
    op_cap = OPERATION_LEVEL_CAPS[op]
    est: KnowledgeEstimator = rp["estimator"]
    learner: Learner = rp["learner"]
    cur_lvl = int(rp["current_level"])
    hint_obj = _build_hint_payload(task, op, cur_lvl, requested_level=cur_lvl)
    k_est = est.estimate(task["domain"], op)
    return {
        "roleplay_id": rp["id"],
        "question_text": rp["question_text"],
        "task_id": task["task_id"],
        "domain": task["domain"],
        "operation": op,
        "op_cap": op_cap,
        "difficulty": rp["difficulty"],
        "route": rp["route"],
        "current_level": cur_lvl,
        "completed": rp["completed"],
        "solved": rp["solved"],
        "at_op_cap": cur_lvl >= op_cap,
        "current_hint": hint_obj,
        "observable_knowledge": {
            "domain_k": round(float(k_est["domain_knowledge"]), 4),
            "op_k": round(float(k_est["operation_knowledge"]), 4),
            "coding_k": round(float(est.estimate("coding", op)["domain_knowledge"]), 4),
            "science_k": round(float(est.estimate("science", op)["domain_knowledge"]), 4),
        },
        "simulated_state": {
            "mastery_pct": round(float(learner._mastery) * 100.0, 1),
            "transfer_damage_pct": round(float(learner._transfer_damage) * 100.0, 1),
            "attempts": int(learner._attempts),
        },
        "messages": rp["messages"],
        "grading_disclaimer": (
            "Conversational turn state tracks your route choice and updates KnowledgeEstimator & Learner dynamics; "
            "free-text student replies are NOT semantically auto-graded."
        ),
    }


@app.post("/api/studio/question-submit")
def submit_student_question(req: QuestionSubmitRequest) -> Dict[str, Any]:
    if req.operation not in VALID_OPERATIONS:
        raise HTTPException(status_code=400, detail=f"Invalid operation: {req.operation}")

    dom_hint = req.domain if req.domain in {"coding", "science"} else None
    match = _match_student_question(req.question_text, domain_hint=dom_hint, explicit_task_id=req.task_id)
    op_cap = OPERATION_LEVEL_CAPS[req.operation]

    # MODE B: Custom question with no dataset task match -> never fabricate hints or substitute unrelated cached hints!
    if match["mode"] == "MODE_B_CUSTOM_QUESTION":
        custom_dom = dom_hint or "coding"
        unavailable_ladder = []
        for lv in range(5):
            blocked = lv > op_cap
            r_cfg = VALIDATOR_RULES["levels"].get(lv, {})
            unavailable_ladder.append({
                "fetched": False,
                "task_id": "custom_question",
                "op": req.operation,
                "level": lv,
                "requested_level": lv,
                "source": "unaided" if lv == 0 else "live_llm_required",
                "text": (
                    "L0: You can attempt your custom question independently first without any AI hint."
                    if lv == 0
                    else (
                        "Live Qwen inference is unavailable (Live LLM: Off). No verified cached Qwen hint exists for custom questions — select a dataset task below for verified hints."
                    )
                ),
                "compliant": lv == 0,
                "compliance_flag": lv == 0,
                "leakage_flag": False,
                "reasons": [] if lv == 0 else ["custom_question_live_llm_off"],
                "leak_why": [],
                "purpose": LEVEL_PURPOSES[lv],
                "max_new_tokens": 0 if lv == 0 else tok_limit(lv, custom_dom),
                "rule_text": (
                    "Independent unaided attempt at L0; no AI hint delivered."
                    if lv == 0
                    else (RULES.get(("any", lv)) or RULES[(custom_dom, lv)])
                ),
                "blocked_by_cap": blocked,
                "cap_reason": (
                    f"Locked: '{req.operation}' permits at most Level {op_cap}."
                    if blocked
                    else f"Permitted under '{req.operation}' (max cap L{op_cap})."
                ),
                "rules_yaml": r_cfg,
                "answer_conditioned": lv == 4,
                "extra_conditioning": None,
            })

        return {
            "question_mode": "MODE_B_CUSTOM_QUESTION",
            "execution_mode": "MODE_3_LIVE_LLM_DISABLED",
            "live_llm_available": LOCAL_ADAPTER_PRESENT,
            "question_text": req.question_text,
            "match_reason": match["match_reason"],
            "confidence": 0.0,
            "domain": custom_dom,
            "operation": req.operation,
            "op_cap": op_cap,
            "difficulty": req.difficulty,
            "suggested_tasks": match["suggested_tasks"],
            "notice": (
                "Live LLM is Off and no matching dataset task exists. Unrelated cached hints and fabricated gold labels are strictly blocked. "
                "Pick any suggested dataset task (e.g., Counting Sort -> code_001) to run full Mode A dataset replay & 3-family RL simulation."
            ),
            "ladder": unavailable_ladder,
            "simulation": None,
            "roleplay": None,
        }

    # MODE A: Matched real dataset task -> full verified L0-L4 ladder + genuine 3-Family trace + conversational role-play!
    matched_task = match["matched_task"]
    valid_policy_ids = {p["id"] for p in POLICY_CATALOG}

    # Prepend 7 real context tasks in the same/mixed pool then evaluate the student's matched task on step 8
    # (or 4-task session where step 4 is the matched task) so KnowledgeEstimator & policies show realistic state evolution!
    rng = np.random.default_rng(req.seed)
    prior_pool = [t for t in BASE_POOL if t["task_id"] != matched_task["task_id"]]
    context_tasks = draw_session(prior_pool, rng, n=3, domain=None)
    tasks_seq = context_tasks + [matched_task]

    family_results: Dict[str, Any] = {}
    for fam in ("A", "B", "C"):
        spec = req.families.get(fam) or FamilyConfigSpec()
        if spec.profile not in PROFILES or spec.policy not in valid_policy_ids:
            raise HTTPException(status_code=400, detail=f"Invalid Family {fam} profile or policy.")
        family_results[fam] = run_family_trace(
            family=fam,
            profile=spec.profile,
            policy_name=spec.policy,
            tasks_seq=tasks_seq,
            all_tasks=ALL_TASKS,
            seed=req.seed,
            train_episodes=spec.train_episodes,
            hint_lookup=_build_hint_payload,
            transfer_repeats=20,
            freeze_policy=spec.freeze_policy,
            forced_op=req.operation,
            forced_difficulty=req.difficulty,
        )

    ladder = _build_full_ladder(matched_task, req.operation)

    # Create conversational role-play session grounded on Family A's selected route & initial state
    fam_a_final = family_results["A"]["events"][-1]
    rp_id = str(uuid.uuid4())[:8]
    rp_learner = Learner(family="A")
    rp_learner.reset(family_results["A"]["profile"], seed=req.seed)
    rp_est = KnowledgeEstimator()

    init_route = fam_a_final["route"]
    init_lvl = 0 if init_route == "HUMAN_FIRST" else min(fam_a_final["capped_level"], op_cap)
    init_assistant_msg = (
        "Try solving the question independently first (HUMAN_FIRST Stage 1 · Level 0: No Assistance)."
        if init_route == "HUMAN_FIRST"
        else f"Policy routed AI_FIRST within op cap L{op_cap} -> Delivering Level {init_lvl} hint:\n{ladder[init_lvl]['text']}"
    )
    rp_obj = {
        "id": rp_id,
        "question_text": req.question_text,
        "task": matched_task,
        "operation": req.operation,
        "difficulty": req.difficulty,
        "route": init_route,
        "current_level": init_lvl,
        "completed": False,
        "solved": False,
        "learner": rp_learner,
        "estimator": rp_est,
        "messages": [
            {"role": "student", "title": "Student", "text": req.question_text},
            {
                "role": "system",
                "title": "System Context",
                "text": (
                    f"Matched Task: {matched_task['task_id']} · Domain: {matched_task['domain'].title()} · "
                    f"Operation: {req.operation} (max cap L{op_cap}) · Difficulty: {req.difficulty} · "
                    f"Routing Policy ({family_results['A']['policy']}): {init_route}"
                ),
            },
            {"role": "assistant", "title": f"Assistant (L{init_lvl})", "text": init_assistant_msg},
        ],
    }
    ROLEPLAY_SESSIONS[rp_id] = rp_obj

    return {
        "question_mode": "MODE_A_DATASET_REPLAY",
        "execution_mode": "MODE_1_AND_2_VERIFIED_REPLAY_AND_CPU_SIM",
        "live_llm_available": LOCAL_ADAPTER_PRESENT,
        "question_text": req.question_text,
        "match_reason": match["match_reason"],
        "confidence": match["confidence"],
        "matched_task": {
            "task_id": matched_task["task_id"],
            "domain": matched_task["domain"],
            "difficulty": req.difficulty,
            "operations": [o["op"] for o in matched_task.get("operations", [])],
            "transfer_task_id": matched_task.get("transfer_task_id"),
            "prompt": matched_task.get("prompt", ""),
        },
        "domain": matched_task["domain"],
        "operation": req.operation,
        "op_cap": op_cap,
        "difficulty": req.difficulty,
        "suggested_tasks": match["suggested_tasks"],
        "ladder": ladder,
        "simulation": {
            "execution_mode": "MODE_2_INTERACTIVE_CPU_SIM",
            "mode": "question_context_4",
            "seed": req.seed,
            "transfer_repeats": 20,
            "tasks": [
                {
                    "step": i + 1,
                    "task_id": t["task_id"],
                    "transfer_task_id": t.get("transfer_task_id"),
                    "domain": t["domain"],
                    "difficulty": req.difficulty if i == len(tasks_seq) - 1 else t["difficulty"],
                    "operations": [req.operation] if i == len(tasks_seq) - 1 else [o["op"] for o in t.get("operations", [])],
                    "prompt": t.get("prompt", ""),
                }
                for i, t in enumerate(tasks_seq)
            ],
            "families": family_results,
        },
        "roleplay": _format_roleplay_state(rp_obj),
    }


@app.post("/api/studio/roleplay-turn")
def advance_roleplay_turn(req: RoleplayTurnRequest) -> Dict[str, Any]:
    rp = ROLEPLAY_SESSIONS.get(req.roleplay_id)
    if not rp:
        raise HTTPException(status_code=404, detail="Role-play session not found.")
    if rp["completed"]:
        return _format_roleplay_state(rp)

    task = rp["task"]
    op = rp["operation"]
    op_cap = OPERATION_LEVEL_CAPS[op]
    cur_lvl = int(rp["current_level"])
    learner: Learner = rp["learner"]
    est: KnowledgeEstimator = rp["estimator"]

    note = (req.student_note or "").strip()
    if note:
        rp["messages"].append({"role": "student", "title": "Student Attempt", "text": note})

    if req.student_action == "solved":
        # Genuine simulator & estimator update for success at current level
        learner._attempts += 1
        if cur_lvl <= 2:
            learner._mastery = min(0.99, learner._mastery + 0.025 * (1.0 - learner._mastery))
        est.update(domain=task["domain"], operation=op, success=True, level=cur_lvl)
        rp["completed"] = True
        rp["solved"] = True
        rp["messages"].append({
            "role": "assistant",
            "title": "Assistant",
            "text": f"Marked solved at Level {cur_lvl}. Observable Knowledge K updated using evidence weight {KnowledgeEstimator.LEVEL_WEIGHTS[cur_lvl]:.2f}.",
        })
        return _format_roleplay_state(rp)

    if req.student_action in {"request_hint", "still_stuck", "partial_progress", "attempt_unaided"}:
        # Update knowledge & mastery as unsuccessful at current level, then step up if permitted by op_cap
        learner._attempts += 1
        if cur_lvl >= 3:
            learner._transfer_damage += 0.025 * (cur_lvl - 2)
        est.update(domain=task["domain"], operation=op, success=False, level=cur_lvl)

        if cur_lvl >= op_cap:
            rp["messages"].append({
                "role": "system",
                "title": "Operation Cap Enforced",
                "text": (
                    f"Cannot escalate past Level {op_cap} for operation '{op}'. "
                    f"Levels > {op_cap} remain strictly locked by operation-aware caps (sim/base.py)."
                ),
            })
            return _format_roleplay_state(rp)

        next_lvl = min(op_cap, cur_lvl + 1)
        rp["current_level"] = next_lvl
        next_hint = _build_hint_payload(task, op, next_lvl, requested_level=next_lvl)
        action_label = {
            "attempt_unaided": "Tried independently at L0; requesting guidance.",
            "partial_progress": "Made partial progress; requesting next level of help.",
            "still_stuck": "Still stuck after thinking; need the next hint.",
            "request_hint": f"Requesting Level {next_lvl} assistance.",
        }[req.student_action]
        if not note:
            rp["messages"].append({"role": "student", "title": "Student", "text": action_label})
        rp["messages"].append({
            "role": "assistant",
            "title": f"Assistant (Escalated to L{next_lvl} · source={next_hint['source']})",
            "text": next_hint["text"],
        })

    return _format_roleplay_state(rp)


@app.get("/api/research/colab-replay")
def get_colab_replay() -> Dict[str, Any]:
    return REPLAY_BUNDLE


@app.get("/api/benchmarks")
def get_benchmarks(refresh: bool = Query(default=False)) -> Dict[str, Any]:
    global REPLAY_BUNDLE, EXTENDED_BENCHMARKS
    if refresh:
        REPLAY_BUNDLE = load_v2_replay_bundle()
        EXTENDED_BENCHMARKS = load_extended_benchmark_artifacts()

    rows: List[Dict[str, Any]] = []
    for d in sorted(REPO_ROOT.glob("results/A_novice_v2__*")):
        if not (d / "episodes.csv").exists():
            continue
        df = per_seed(d, k=100, phase="eval")
        entry: Dict[str, Any] = {"experiment": d.name, "n_seeds": int(len(df))}
        for metric in COMPARE_METRICS:
            m, h = mean_ci(df[metric])
            entry[metric] = None if np.isnan(m) else round(float(m), 4)
            entry[f"{metric}_ci95"] = None if np.isnan(h) else round(float(h), 4)
        rows.append(entry)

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
    for row in rows:
        label, category = policy_names.get(row["experiment"], (row["experiment"], "Other"))
        row["label"] = label
        row["category"] = category

    cross_family_path = REPO_ROOT / "results" / "person2_cross_family_summary.csv"
    cross_family = pd.read_csv(cross_family_path).to_dict(orient="records") if cross_family_path.exists() else []

    return {
        "benchmark_name": "A_novice_v2 (8 seeds × 100 frozen evaluation episodes)",
        "policies": [r for r in rows if r["category"] in {"RL", "Baseline"}],
        "ablations": [r for r in rows if r["category"] == "Ablation" or r["experiment"] == "A_novice_v2__tabular_q"],
        "cross_family": cross_family,
        "cross_family_matrix": REPLAY_BUNDLE["cross_family_benchmark"],
        "lora_evaluation": REPLAY_BUNDLE["paired_evaluation"],
        "independent_gold_hidden": REPLAY_BUNDLE["independent_evaluation"],
        "smoke_fixture_reference": REPLAY_BUNDLE["smoke_fixture_reference"],
        "hint_generation": REPLAY_BUNDLE["colab_generation"],
        "lora_architecture": REPLAY_BUNDLE["lora_architecture"],
        "dataset_pipeline": REPLAY_BUNDLE["dataset_pipeline"],
        "extended": EXTENDED_BENCHMARKS,
    }


class TutorStartRequest(BaseModel):
    family: str = Field(default="A", pattern="^(A|B|C)$")
    profile: str = Field(default="novice")
    policy: str = Field(default="rule_adaptive")
    mode: str = Field(default="roleplay", pattern="^(roleplay|auto|replay)$")
    seed: int = Field(default=42, ge=0, le=100000)
    session_length: int = Field(default=8, ge=1, le=8)
    train_episodes: int = Field(default=300, ge=0, le=1000)
    transfer_repeats: int = Field(default=20, ge=1, le=50)
    freeze_policy: bool = True
    task_id: Optional[str] = None
    operation: Optional[str] = None
    replay_level: Optional[int] = None
    compare_families: bool = False
    domain: Optional[str] = None


class TutorAskRequest(BaseModel):
    session_id: str
    question_text: str = Field(..., min_length=1, max_length=2000)
    task_id: Optional[str] = None
    operation: Optional[str] = None
    domain: Optional[str] = None


class TutorNextRequest(BaseModel):
    session_id: str
    student_answer: Optional[str] = None
    user_label: Optional[str] = None
    self_outcome: Optional[str] = None


@app.get("/api/tutor/scenarios")
def get_tutor_scenarios() -> Dict[str, Any]:
    return {
        "scenarios": SCENARIO_CATALOG,
        "recorded_benchmark_policies": sorted(RECORDED_BENCHMARK_POLICIES),
    }


@app.post("/api/tutor/start")
def start_tutor(req: TutorStartRequest) -> Dict[str, Any]:
    if req.profile not in PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown profile: {req.profile}")
    valid_policy_ids = {p["id"] for p in POLICY_CATALOG}
    if req.policy not in valid_policy_ids:
        raise HTTPException(status_code=400, detail=f"Unknown policy: {req.policy}")

    sess = create_tutor_session(
        family=req.family,
        profile=req.profile,
        policy_name=req.policy,
        mode=req.mode,
        seed=req.seed,
        session_length=req.session_length,
        train_episodes=req.train_episodes,
        transfer_repeats=req.transfer_repeats,
        freeze_policy=req.freeze_policy,
        all_tasks=ALL_TASKS,
        hint_lookup=_build_hint_payload,
        solutions_by_task=SOLUTIONS_BY_TASK,
        inspect_fn=inspect_llm_generation,
        task_id=req.task_id,
        operation=req.operation,
        replay_level=req.replay_level,
        compare_families=req.compare_families,
        domain_filter=req.domain,
    )
    TUTOR_SESSIONS[sess["id"]] = sess
    res = format_tutor_state(sess)

    # Optional 3-family comparison mode computed via genuine run_family_trace on identical sequence
    if req.compare_families:
        comp = {}
        for fam in ("A", "B", "C"):
            comp[fam] = run_family_trace(
                family=fam,
                profile=req.profile,
                policy_name=req.policy,
                tasks_seq=sess["tasks"],
                all_tasks=ALL_TASKS,
                seed=req.seed,
                train_episodes=req.train_episodes,
                hint_lookup=_build_hint_payload,
                transfer_repeats=req.transfer_repeats,
                freeze_policy=req.freeze_policy,
                forced_op=req.operation,
            )["summary"]
        res["family_comparison"] = comp

    return res


class TutorChooseLevelRequest(BaseModel):
    session_id: str
    level: int = Field(..., ge=0, le=4)


@app.post("/api/tutor/ask")
def ask_tutor(req: TutorAskRequest) -> Dict[str, Any]:
    sess = TUTOR_SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Tutor session not found.")

    # Natural follow-up questions during active exploration (e.g. "Can you provide more guidance?")
    if (
        sess.get("active_task_ctx")
        and sess["mode"] == "roleplay"
        and not req.task_id
        and is_followup_guidance_query(req.question_text)
    ):
        state_out = handle_followup_in_session(sess, req.question_text)
        return {
            "question_accepted": True,
            "question_mode": "MODE_A_DATASET_REPLAY",
            "match_reason": "Follow-up request for current active task.",
            "tutor_state": state_out,
        }

    match = _match_student_question(req.question_text, domain_hint=req.domain, explicit_task_id=req.task_id)
    if match["mode"] == "MODE_B_CUSTOM_QUESTION":
        return {
            "question_accepted": False,
            "question_mode": "MODE_B_CUSTOM_QUESTION",
            "live_llm_available": LOCAL_ADAPTER_PRESENT,
            "reason": match["match_reason"],
            "suggested_tasks": match["suggested_tasks"],
            "tutor_state": format_tutor_state(sess),
        }

    # In interactive exploration mode, if session ended previously, wrap index cleanly for new question
    env: ConfiguredEnv = sess["env"]
    if env.current_task_idx >= len(env.tasks):
        if sess["mode"] == "roleplay":
            env.current_task_idx = 0
        else:
            raise HTTPException(status_code=400, detail="Session completed. Click New Session to ask a new topic.")

    matched_task = match["matched_task"]
    task_ops = [o["op"] for o in matched_task.get("operations", [])]
    default_op = env._get_current_operation(matched_task)
    resolved_op = req.operation if req.operation in VALID_OPERATIONS else infer_operation_from_query(req.question_text, task_ops, default_op)

    state_out = ask_question_in_session(
        sess,
        req.question_text.strip(),
        matched_task=matched_task,
        op_override=resolved_op,
    )
    return {
        "question_accepted": True,
        "question_mode": "MODE_A_DATASET_REPLAY",
        "match_reason": match["match_reason"],
        "tutor_state": state_out,
    }


@app.post("/api/tutor/choose-level")
def choose_tutor_level(req: TutorChooseLevelRequest) -> Dict[str, Any]:
    sess = TUTOR_SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Tutor session not found.")
    try:
        return choose_assistance_level(sess, req.level)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tutor/submit-attempt")
def submit_tutor_attempt(req: TutorNextRequest) -> Dict[str, Any]:
    sess = TUTOR_SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Tutor session not found.")
    try:
        return submit_voluntary_attempt(
            sess,
            student_answer=req.student_answer or "",
            user_label=req.user_label,
            self_outcome=req.self_outcome,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tutor/next")
def next_tutor_step(req: TutorNextRequest) -> Dict[str, Any]:
    sess = TUTOR_SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Tutor session not found.")
    return step_tutor_next(
        sess,
        student_answer=req.student_answer,
        user_label=req.user_label,
        self_outcome=req.self_outcome,
    )


# Keep existing single-question interactive demo endpoints cleanly intact
def _build_demo_queue(session_tasks: List[Dict[str, Any]], draw_domain: Optional[str]) -> List[Dict[str, Any]]:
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
    op = demo.get("op_override") or (
        "execute" if any(o.get("op") == "execute" for o in task.get("operations", [])) else env._get_current_operation(task)
    )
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
        "text": "L0 (No Assistance): Learner attempts independently first before revealing AI guidance.",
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
    if req.task_id and req.task_id in ALL_TASKS and not req.task_id.endswith("_T"):
        custom_first = ALL_TASKS[req.task_id]
        demo_queue = [custom_first] + [q for q in demo_queue if q["task_id"] != custom_first["task_id"]]
    first_task = demo_queue[0]
    chosen_op = req.operation if (req.operation in VALID_OPERATIONS) else (
        "execute" if any(o.get("op") == "execute" for o in first_task.get("operations", [])) else env._get_current_operation(first_task)
    )
    op_cap = OPERATION_LEVEL_CAPS.get(chosen_op, 4)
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
        "demo": {
            "queue": demo_queue,
            "q_idx": 0,
            "op_override": req.operation if req.operation in VALID_OPERATIONS else None,
            "level": min(op_cap, 4) if start_ai_first else 0,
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
        "demo_state": _format_demo_state(SESSIONS[session_id]),
    }


@app.post("/api/sim/interactive/attempt")
def interactive_attempt(req: InteractiveAttemptRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    demo = session["demo"]
    env: ConfiguredEnv = session["env"]
    task = demo["queue"][demo["q_idx"]]
    op = demo.get("op_override") or (
        "execute" if any(o.get("op") == "execute" for o in task.get("operations", [])) else env._get_current_operation(task)
    )
    op_cap = OPERATION_LEVEL_CAPS.get(op, 4)
    if req.force_ai_first is not None:
        demo["force_ai_first"] = req.force_ai_first
    if demo["completed"]:
        return _format_demo_state(session)

    current_lvl = min(op_cap, demo["level"])
    success = req.response_type == "full_correct"
    _apply_interactive_attempt(env, task, op, level=current_lvl, success=success)
    demo["post_transfer_est"] = env._evaluate_transfer()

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
    elif current_lvl < op_cap:
        demo["level"] = current_lvl + 1
        if demo["level"] >= op_cap:
            demo["reached_max_level"] = True
    else:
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
        raise HTTPException(status_code=400, detail="Question cannot change until Full Correct or Step 5 of 5.")
    if req.force_ai_first is not None:
        demo["force_ai_first"] = req.force_ai_first
    use_ai_first = bool(demo["force_ai_first"] or session["policy_name"] == "always_full")
    demo["q_idx"] = (demo["q_idx"] + 1) % len(demo["queue"])
    next_task = demo["queue"][demo["q_idx"]]
    next_op = demo.get("op_override") or (
        "execute" if any(o.get("op") == "execute" for o in next_task.get("operations", [])) else env._get_current_operation(next_task)
    )
    next_cap = env.operation_caps.get(next_op, 4)
    demo["level"] = min(next_cap, 4) if use_ai_first else 0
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
    env: ConfiguredEnv = session["env"]
    task = demo["queue"][demo["q_idx"]]
    op = demo.get("op_override") or (
        "execute" if any(o.get("op") == "execute" for o in task.get("operations", [])) else env._get_current_operation(task)
    )
    cap = env.operation_caps.get(op, 4)
    if req.force_ai_first is not None:
        demo["force_ai_first"] = req.force_ai_first
    if not demo["completed"] and not demo["attempts"]:
        demo["level"] = min(cap, 4) if demo["force_ai_first"] else 0
        demo["reached_max_level"] = bool(demo["force_ai_first"])
    return _format_demo_state(session)


def _format_auto_step(
    session: Dict[str, Any],
    info: Dict[str, Any],
    reward: float,
    done: bool,
    step_num: int,
) -> Dict[str, Any]:
    env: ConfiguredEnv = session["env"]
    task_id = info.get("task_id", "")
    task = ALL_TASKS.get(task_id) or env.tasks[max(0, min(len(env.tasks) - 1, step_num - 1))]
    op = info.get("op", "execute")
    op_cap = OPERATION_LEVEL_CAPS.get(op, 4)
    route_int = int(info.get("route", 0))
    req_lvl = int(info.get("requested_level", 0))
    capped_lvl = min(req_lvl, op_cap)
    actual_lvl = int(info.get("actual_level", 0))
    post_t = float(info.get("transfer_success") if done and info.get("transfer_success") is not None else env._evaluate_transfer())
    pre_t = float(env.pre_transfer or 0.0)
    return {
        "step": step_num,
        "total_steps": len(env.tasks),
        "done": bool(done),
        "task": {
            "id": task["task_id"],
            "domain": task["domain"],
            "op": op,
            "op_cap": op_cap,
            "difficulty": task["difficulty"],
            "prompt": task.get("prompt", ""),
            "code_snippet": _extract_code_snippet(task),
        },
        "routing": {
            "route": "HUMAN_FIRST" if route_int == 0 else "AI_FIRST",
            "requested_level": req_lvl,
            "capped_level": capped_lvl,
            "actual_level": actual_lvl,
        },
        "hint": _build_hint_payload(task, op, actual_lvl, req_lvl),
        "state": {
            "mastery": round(float(env.learner._mastery) * 100.0, 1),
            "frustration": round(float(min(100.0, session["demo"]["frustration"] + (18.0 if info.get("frustrated") else 0.0))), 1),
            "transfer_damage": round(float(getattr(env.learner, "_transfer_damage", 0.0)) * 100.0, 1),
            "pre_transfer": round(pre_t * 100.0, 1),
            "post_transfer_est": round(post_t * 100.0, 1),
            "transfer_gain_est": round((post_t - pre_t) * 100.0, 1),
            "immediate_success": bool(info.get("immediate_success", False)),
            "reward": round(float(reward), 3),
            "cumulative_reward": round(float(session["cumulative_reward"]), 3),
            "abandoned": bool(info.get("abandoned", False)),
            "copied": bool(info.get("copied", False)),
        },
    }


@app.post("/api/sim/step")
def sim_step(req: StepSimRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    env: ConfiguredEnv = session["env"]
    if env.current_task_idx >= len(env.tasks):
        raise HTTPException(status_code=400, detail="Episode already completed.")
    obs = env._get_obs()
    mask = env.get_valid_actions()
    action = req.action_override if req.action_override is not None else int(session["policy"].get_action(obs, valid_actions=mask))
    next_obs, reward, done, info = env.step(action)
    session["cumulative_reward"] += float(reward)
    step_num = env.current_task_idx
    formatted = _format_auto_step(session, info, reward, done, step_num)
    session.setdefault("auto_history", []).append(formatted)
    return formatted


@app.post("/api/sim/compare")
def sim_compare(req: CompareSimRequest) -> Dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    history = session.get("auto_history", [])
    if not history:
        raise HTTPException(status_code=400, detail="No step executed yet.")
    idx = (req.step_index - 1) if req.step_index else (len(history) - 1)
    idx = max(0, min(len(history) - 1, idx))
    active = history[idx]
    task_id = active["task"]["id"]
    task = ALL_TASKS[task_id]
    op = active["task"]["op"]
    cap = OPERATION_LEVEL_CAPS.get(op, 4)
    ai_full = dict(active)
    ai_full["routing"] = {
        "route": "AI_FIRST",
        "requested_level": 4,
        "capped_level": cap,
        "actual_level": cap,
    }
    ai_full["hint"] = _build_hint_payload(task, op, cap, 4)
    return {"active": active, "ai_first_full": ai_full}
