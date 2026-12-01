"""Regression tests for RL evaluation integrity, action masking, and unseen-task disjointness."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loader import load_tasks, session_pool, draw_session, abstract_key
from rl.policy import TabularQPolicy, LinearQPolicy, LinUCBPolicy
from rl.configured_env import ConfiguredEnv
from sim.base import OPERATION_LEVEL_CAPS
from analysis.compare import per_seed
from scripts.build_unseen_task_split import build_split


def test_all_rl_policies_respect_action_mask_and_freeze():
    rng = np.random.default_rng(123)
    state = [0, 0, 1, 1, 2, 1, 0, 0]
    next_state = [0, 1, 1, 1, 2, 1, 1, 0]
    valid_actions = [0, 1, 5, 6]  # levels 2,3,4 disallowed
    next_valid = [0, 5]

    for pol in [
        TabularQPolicy(seed=7),
        LinearQPolicy(seed=7),
        LinUCBPolicy(seed=7),
    ]:
        # Force large positive preferences on illegal actions to verify masking blocks them
        if hasattr(pol, "q_table"):
            pol.q_table[tuple(state)][:] = [0, 0, 100, 100, 100, 0, 0, 100, 100, 100]
            pol.q_table[tuple(next_state)][:] = [1, 0, 999, 999, 999, 2, 0, 999, 999, 999]
        elif hasattr(pol, "weights"):
            pol.weights[:, -1] = [0, 0, 100, 100, 100, 0, 0, 100, 100, 100]

        for _ in range(25):
            a = pol.get_action(state, valid_actions=valid_actions, is_training=True)
            assert a in valid_actions

        pol.update(state, 1, 1.0, next_state, False, next_valid_actions=next_valid)

        # Freeze policy and verify parameters cannot mutate
        pol.freeze()
        before = (
            copy.deepcopy(dict(pol.q_table))
            if hasattr(pol, "q_table")
            else copy.deepcopy(pol.weights)
            if hasattr(pol, "weights")
            else copy.deepcopy(pol.b)
        )
        for _ in range(25):
            a = pol.get_action(state, valid_actions=valid_actions, is_training=False)
            assert a in valid_actions
            # Unseen state query must not grow tabular q_table while frozen
            _ = pol.get_action([1, 3, 2, 2, 3, 2, 3, 1], valid_actions=valid_actions, is_training=False)

        with pytest.raises(RuntimeError):
            pol.update(state, 1, 1.0, next_state, False, next_valid_actions=next_valid)

        after = (
            dict(pol.q_table)
            if hasattr(pol, "q_table")
            else pol.weights
            if hasattr(pol, "weights")
            else pol.b
        )
        if hasattr(pol, "q_table"):
            assert set(before.keys()) == set(after.keys())
            for k in before:
                assert np.allclose(before[k], after[k])
        else:
            assert np.allclose(before, after)


def test_configured_env_isolates_caps_and_enforces_allowed_task_ids():
    all_tasks = load_tasks()
    pool = session_pool(all_tasks)
    orig_caps = dict(OPERATION_LEVEL_CAPS)

    env_ablated = ConfiguredEnv(
        pool[:4],
        reward={"ablate": ["operation_caps"]},
        allowed_task_ids={t["task_id"] for t in pool[:4]} | {t["transfer_task_id"] for t in pool[:4]},
        seed=11,
        all_tasks=all_tasks,
    )
    obs = env_ablated.reset()
    assert len(obs) == 8
    assert env_ablated.get_valid_actions() == list(range(10))
    env_ablated.step(9)
    # Global caps must remain untouched
    assert dict(OPERATION_LEVEL_CAPS) == orig_caps

    # Out-of-pool task must raise ValueError
    env_ablated.tasks = pool[4:8]
    with pytest.raises(ValueError):
        env_ablated.reset()


def test_observation_has_no_latent_learner_fields():
    all_tasks = load_tasks()
    pool = session_pool(all_tasks)
    env = ConfiguredEnv(pool[:4], seed=5, all_tasks=all_tasks)
    obs = env.reset()
    assert isinstance(obs, list) and len(obs) == 8
    assert all(isinstance(v, (int, float)) for v in obs)


def test_unseen_task_split_is_disjoint_and_abstract_safe():
    all_tasks = load_tasks()
    split = build_split(seed=2026)

    s_train = set(split["train_task_ids"])
    s_dev = set(split["dev_task_ids"])
    s_test = set(split["test_task_ids"])

    assert s_train.isdisjoint(s_dev)
    assert s_train.isdisjoint(s_test)
    assert s_dev.isdisjoint(s_test)

    # Verify science abstracts never cross between train, dev, and test
    abs_train = {abstract_key(all_tasks[tid]) for tid in s_train if all_tasks[tid]["domain"] == "science"}
    abs_dev = {abstract_key(all_tasks[tid]) for tid in s_dev if all_tasks[tid]["domain"] == "science"}
    abs_test = {abstract_key(all_tasks[tid]) for tid in s_test if all_tasks[tid]["domain"] == "science"}
    assert abs_train.isdisjoint(abs_dev)
    assert abs_train.isdisjoint(abs_test)
    assert abs_dev.isdisjoint(abs_test)


def test_compare_per_seed_filters_eval_phase(tmp_path):
    # Ensure train episodes (0..9) are not mixed into eval episodes (0..4)
    steps_rows = []
    eps_rows = []
    for ep in range(10):
        eps_rows.append({
            "seed": 0, "phase": "train", "episode": ep,
            "post_transfer": 0.1, "transfer_gain": 0.0, "assist_spent": 10,
            "full_assist_rate": 1.0, "first_attempt_rate": 0.0, "takeover_rate": 1.0,
        })
        steps_rows.append({"seed": 0, "phase": "train", "episode": ep, "success": False})
    for ep in range(5):
        eps_rows.append({
            "seed": 0, "phase": "eval", "episode": ep,
            "post_transfer": 0.9, "transfer_gain": 0.8, "assist_spent": 2,
            "full_assist_rate": 0.0, "first_attempt_rate": 1.0, "takeover_rate": 0.0,
        })
        steps_rows.append({"seed": 0, "phase": "eval", "episode": ep, "success": True})

    pd.DataFrame(eps_rows).to_csv(tmp_path / "episodes.csv", index=False)
    pd.DataFrame(steps_rows).to_csv(tmp_path / "steps.csv", index=False)

    df = per_seed(tmp_path, k=5, phase="eval")
    assert np.isclose(df.loc[0, "post_transfer"], 0.9)
    assert np.isclose(df.loc[0, "immediate_success"], 1.0)
