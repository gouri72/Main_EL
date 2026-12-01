import copy
from pathlib import Path

import numpy as np

from data.loader import load_tasks, session_pool
from rl.policy import TabularQPolicy
from sim.base import Learner, PROFILES
from sim.stress_test import (
    StressLearner,
    StressParams,
    load_stress_config,
    make_stress_env,
    run_stress_episode,
)


def _snapshot_policy_arrays(policy):
    snap = {}
    for attr, val in policy.__dict__.items():
        if isinstance(val, dict):
            snap[attr] = {k: np.array(v, copy=True) for k, v in val.items()}
        elif isinstance(val, np.ndarray):
            snap[attr] = np.array(val, copy=True)
    return snap


def test_zero_perturbation_matches_baseline_learner_exactly():
    """Baseline control stress condition must reproduce Learner trajectories bit-for-bit."""
    task = {"difficulty": 2}
    for family in ("A", "B", "C"):
        for profile in ("novice", "frustration-prone", "hint-dependent"):
            for seed in (0, 7, 42):
                base = Learner(family=family)
                base.reset(profile, seed=seed)

                stress = StressLearner(family=family, stress=StressParams())
                stress.reset(profile, seed=seed)

                for step in range(8):
                    level = step % 5
                    r_base = base.attempt(task=task, op="execute", level=level, hint=None)
                    r_stress = stress.attempt(task=task, op="execute", level=level, hint=None)
                    assert r_base == r_stress, f"Mismatch on {family}/{profile}/{seed}/step {step}"

                assert base.transfer(task) == stress.transfer(task)


def test_stress_parameters_preserve_valid_bounds():
    """All configured stress conditions keep internal state and probabilities within valid bounds."""
    _, conditions = load_stress_config(Path("configs/stress_test_v1.yaml"))
    assert len(conditions) == 8  # 1 baseline control + 7 behavioral perturbations

    task = {"difficulty": 3}
    for cond in conditions:
        for family in ("A", "B", "C"):
            for profile in PROFILES:
                learner = StressLearner(family=family, stress=cond)
                learner.reset(profile, seed=123)
                assert 0.01 <= learner._mastery <= 0.99
                assert 0.0 <= learner._dependence <= 1.0
                for lvl in (0, 2, 4):
                    out = learner.attempt(task=task, op="execute", level=lvl, hint=None)
                    assert isinstance(out["success"], bool)
                    assert out["time"] >= 2.0
                    assert 0.01 <= learner._mastery <= 0.99
                tr = learner.transfer(task)
                assert isinstance(tr["success"], bool)


def test_evaluation_does_not_mutate_frozen_policy():
    """Evaluation rollouts must not update learned Q-values."""
    cfg, conditions = load_stress_config(Path("configs/stress_test_v1.yaml"))
    all_tasks = load_tasks("data/tasks.jsonl")
    pool = session_pool(all_tasks)

    policy = TabularQPolicy(alpha=0.1, gamma=0.95, epsilon=0.1, seed=100)
    train_env = make_stress_env("A", 100, all_tasks, pool, cfg, StressParams())
    for ep in range(5):
        run_stress_episode(train_env, policy, pool, all_tasks, 1000 + ep, 8, training=True)

    before = _snapshot_policy_arrays(policy)
    assert before, "Expected learned policy arrays after training"

    eval_env = make_stress_env("C", 200, all_tasks, pool, cfg, conditions[1])
    for ep in range(5):
        run_stress_episode(eval_env, policy, pool, all_tasks, 5000 + ep, 8, training=False)

    after = _snapshot_policy_arrays(policy)
    assert set(before.keys()) == set(after.keys())
    for attr in before:
        if isinstance(before[attr], dict):
            for k, val in after[attr].items():
                if k in before[attr]:
                    assert np.array_equal(before[attr][k], val)
                else:
                    assert np.all(val == 0.0)
        else:
            assert np.array_equal(before[attr], after[attr])

