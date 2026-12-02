#!/usr/bin/env python3

import argparse
import hashlib
import inspect
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.loader import load_tasks, session_pool, draw_session

STEPS_COLS = [
    "exp_id", "config_hash", "policy", "sim_family", "profile",
    "seed", "phase", "episode", "task_idx", "action", "route", "level",
    "reward", "success", "domain", "op", "time", "frustrated",
    "abandoned", "copied"
]

EPS_COLS = [
    "exp_id", "config_hash", "policy", "sim_family", "profile",
    "seed", "phase", "episode", "total_reward", "pre_transfer",
    "post_transfer", "transfer_gain", "n_steps",
    "full_assist_rate", "mean_level", "first_attempt_rate",
    "assist_spent", "takeover_rate"
]


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Experiment YAML must contain a mapping")

    if not cfg.get("seeds"):
        raise ValueError("Experiment needs at least one random seed")

    if int(cfg.get("n_episodes", 0)) < 0:
        raise ValueError("n_episodes must be nonnegative")

    if int(cfg.get("n_eval_episodes", 50)) <= 0:
        raise ValueError("n_eval_episodes must be positive")

    body = json.dumps(cfg, sort_keys=True)
    cfg["_hash"] = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def resolve_pools(cfg, all_tasks):
    """Return (train_pool, eval_pool, train_allowed_ids, eval_allowed_ids)."""
    split_rel = cfg.get("data", {}).get("task_split")
    base_pool = session_pool(all_tasks)
    if not split_rel:
        return base_pool, base_pool, None, None

    split_path = ROOT / split_rel
    split = json.loads(split_path.read_text(encoding="utf-8"))
    eval_split = cfg.get("data", {}).get("eval_split", "test")
    if eval_split not in ("dev", "test"):
        raise ValueError(f"eval_split must be 'dev' or 'test', got {eval_split!r}")

    train_allowed = set(split["train_task_ids"])
    eval_allowed = set(split[f"{eval_split}_task_ids"])
    if not train_allowed.isdisjoint(eval_allowed):
        raise ValueError("Train and evaluation task pools overlap!")

    train_pool = [t for t in base_pool if t["task_id"] in train_allowed]
    eval_pool = [t for t in base_pool if t["task_id"] in eval_allowed]
    return train_pool, eval_pool, train_allowed, eval_allowed


def build(cfg, seed, all_tasks):
    from rl.configured_env import ConfiguredEnv
    from rl.registry import make_policy, reward_for

    train_pool, eval_pool, train_allowed, eval_allowed = resolve_pools(cfg, all_tasks)
    n_tasks = cfg["data"].get("session_tasks", 8)

    if len(train_pool) < n_tasks or len(eval_pool) < n_tasks:
        raise ValueError(f"Need {n_tasks} session tasks; train={len(train_pool)}, eval={len(eval_pool)}")

    env = ConfiguredEnv(
        train_pool[:n_tasks],
        reward=reward_for(cfg),
        discretize=cfg.get("state", {}).get("discretize", True),
        transfer_repeats=cfg.get("transfer_repeats", 20),
        drop=cfg.get("state", {}).get("drop", []),
        allowed_task_ids=train_allowed,
        profile=cfg["simulator"]["profile"],
        family=cfg["simulator"]["family"],
        seed=seed,
        all_tasks=all_tasks,
    )
    return env, make_policy(cfg["policy"], seed), train_pool, eval_pool, train_allowed, eval_allowed


def write_csv(path, cfg, cols, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# config_hash={cfg['_hash']} exp_id={cfg['exp_id']}\n")
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def update_policy(policy, state, action, reward, next_state, done, valid_next):
    """Fixed strategies have no update method; learnable policies do."""
    updater = getattr(policy, "update", None)
    if not callable(updater):
        return
    # Decide the supported call signature before invoking update(). Catching a
    # TypeError around the invocation itself hides genuine bugs inside policies.
    signature = inspect.signature(updater)
    args = (state, action, reward, next_state, done)
    try:
        signature.bind(*args, valid_next)
    except TypeError:
        # The original five-argument API is still supported when its actual
        # signature matches. Unexpected signatures fail without calling update.
        signature.bind(*args)
        updater(*args)
    else:
        updater(*args, valid_next)


def run_config(cfg, config_path=None):
    tasks = load_tasks(ROOT / cfg["data"]["tasks"])
    use_draw_session = bool(cfg.get("data", {}).get("use_draw_session", bool(cfg.get("data", {}).get("task_split"))))

    meta = {
        "exp_id": cfg["exp_id"],
        "config_hash": cfg["_hash"],
        "policy": cfg["policy"]["name"],
        "sim_family": cfg["simulator"]["family"],
        "profile": cfg["simulator"]["profile"],
    }

    steps = []
    eps = []

    for seed in cfg["seeds"]:
        set_seed(seed)
        env, pol, train_pool, eval_pool, train_allowed, eval_allowed = build(cfg, seed, tasks)

        n_tasks = cfg["data"].get("session_tasks", 8)
        n_train_eps = cfg["n_episodes"]
        n_eval_eps = cfg.get("n_eval_episodes", 50)

        def run_phase(phase_name, num_episodes, is_training, phase_pool, allowed_ids):
            if hasattr(pol, "unfreeze") and is_training:
                pol.unfreeze()
            if hasattr(pol, "freeze") and not is_training:
                pol.freeze()

            for ep in range(num_episodes):
                episode_seed = int(np.random.SeedSequence([int(seed), int(ep), int(is_training)]).generate_state(1)[0])
                rng = np.random.default_rng(episode_seed)
                if use_draw_session:
                    env_tasks = draw_session(phase_pool, rng, n=n_tasks)
                else:
                    env_tasks = rng.choice(phase_pool, size=n_tasks, replace=False).tolist()

                env.tasks = env_tasks
                env.all_tasks = tasks
                env.allowed_task_ids = allowed_ids
                env.seed = episode_seed
                state = env.reset()

                done = False
                total_reward = 0.0
                k = 0
                level_history = []
                full, first = 0, 0
                info = {}

                while not done:
                    valid_actions = env.get_valid_actions()
                    action = int(pol.get_action(state, valid_actions, is_training=is_training))
                    if action not in valid_actions:
                        raise RuntimeError(f"Policy {cfg['policy']['name']} chose illegal action {action} not in {valid_actions}")

                    next_state, reward, done, info = env.step(action)
                    next_valid_actions = env.get_valid_actions() if not done else []

                    if is_training and hasattr(pol, "update"):
                        update_policy(pol, state, action, reward, next_state, done, next_valid_actions)

                    task = env_tasks[k]
                    route = info.get("route", action // 5)
                    actual_level = info.get("actual_level", action % 5)

                    steps.append({
                        **meta, "seed": seed, "phase": phase_name, "episode": ep,
                        "task_idx": k, "action": action, "route": route,
                        "level": actual_level, "reward": round(reward, 4),
                        "success": info.get("immediate_success"),
                        "domain": task.get("domain"), "op": info.get("operation"),
                        "time": info.get("time"), "frustrated": info.get("frustrated"),
                        "abandoned": info.get("abandoned"), "copied": info.get("copied"),
                    })

                    level_history.append(actual_level)
                    full += actual_level == 4
                    first += route == 0
                    total_reward += reward
                    k += 1
                    state = next_state

                pre, post = info.get("pre_transfer"), info.get("transfer_success")
                gain = round((float(post) - float(pre)) / (1 - float(pre)), 4) if (pre is not None and post is not None and pre < 1) else None

                eps.append({
                    **meta, "seed": seed, "phase": phase_name, "episode": ep,
                    "total_reward": round(total_reward, 4), "pre_transfer": pre,
                    "post_transfer": post, "transfer_gain": gain, "n_steps": k,
                    "full_assist_rate": round(full / k, 4) if k > 0 else 0,
                    "mean_level": round(float(np.mean(level_history)), 4) if level_history else 0,
                    "first_attempt_rate": round(first / k, 4) if k > 0 else 0,
                    "assist_spent": int(sum(level_history)),
                    "takeover_rate": info.get("takeover_rate"),
                })

        run_phase("train", n_train_eps, is_training=True, phase_pool=train_pool, allowed_ids=train_allowed)
        run_phase("eval", n_eval_eps, is_training=False, phase_pool=eval_pool, allowed_ids=eval_allowed)

    out = ROOT / cfg["output_dir"] if cfg.get("output_dir") else ROOT / "results" / cfg["exp_id"]
    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "steps.csv", cfg, STEPS_COLS, steps)
    write_csv(out / "episodes.csv", cfg, EPS_COLS, eps)
    if config_path is not None:
        shutil.copy(config_path, out / "config.yaml")

    print(f"Wrote {len(steps)} step rows, {len(eps)} episode rows -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    run_config(cfg, config_path=args.config)


if __name__ == "__main__":
    main()
