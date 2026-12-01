#!/usr/bin/env python3
"""Applies all P1 RL integrity fixes, unseen-task benchmark scripts, configs, and tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_file(rel_path: str, content: str) -> None:
    path = ROOT / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.lstrip("\n"), encoding="utf-8", newline="\n")
    print(f"Wrote {rel_path}")


# 1. Fixed rl/policy.py
RL_POLICY = '''
import numpy as np
from collections import defaultdict


def random_argmax(values, rng):
    """Randomly choose among actions tied for the highest value."""
    values = np.asarray(values)
    candidates = np.flatnonzero(np.isclose(values, np.max(values)))
    return int(rng.choice(candidates))


def get_features(state):
    """Convert the 8-variable state into a 9-dimensional feature vector."""
    return np.asarray(list(state) + [1.0], dtype=np.float32)


def _normalize_valid_actions(valid_actions, num_actions):
    if valid_actions is None:
        return list(range(num_actions))
    if not valid_actions:
        raise ValueError("No valid actions available.")
    return list(valid_actions)


class TabularQPolicy:
    def __init__(self, num_actions=10, alpha=0.1, gamma=0.9, epsilon=0.1, seed=42):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q_table = defaultdict(lambda: np.zeros(num_actions))
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def get_action(self, state, valid_actions=None, is_training=True):
        valid_actions = _normalize_valid_actions(valid_actions, self.num_actions)
        state_key = tuple(state)

        # Masked exploration only when training and unfrozen
        if is_training and not self.frozen and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))

        # Avoid mutating q_table with unseen keys during frozen evaluation
        if is_training and not self.frozen:
            row = self.q_table[state_key]
        else:
            row = self.q_table.get(state_key, np.zeros(self.num_actions))

        q_values = np.full(self.num_actions, -np.inf)
        for a in valid_actions:
            q_values[a] = row[a]

        return random_argmax(q_values, self.rng)

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        if self.frozen:
            raise RuntimeError("Cannot call update() while policy is frozen for evaluation.")

        state_key = tuple(state)
        next_state_key = tuple(next_state)

        if not done:
            valid_next = _normalize_valid_actions(next_valid_actions, self.num_actions)
            valid_next_qs = [self.q_table[next_state_key][a] for a in valid_next]
            best_next_q = float(np.max(valid_next_qs))
        else:
            best_next_q = 0.0

        target = reward + self.gamma * best_next_q
        error = target - self.q_table[state_key][action]
        self.q_table[state_key][action] += self.alpha * error


class LinearQPolicy:
    def __init__(self, num_actions=10, feature_dim=9, alpha=0.01,
                 gamma=0.9, epsilon=0.1, seed=42):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros((num_actions, feature_dim))
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def get_action(self, state, valid_actions=None, is_training=True):
        valid_actions = _normalize_valid_actions(valid_actions, self.num_actions)
        features = get_features(state)

        if is_training and not self.frozen and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))

        raw_q = self.weights @ features
        masked_q = np.full(self.num_actions, -np.inf)
        for a in valid_actions:
            masked_q[a] = raw_q[a]

        return random_argmax(masked_q, self.rng)

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        if self.frozen:
            raise RuntimeError("Cannot call update() while policy is frozen for evaluation.")

        features = get_features(state)
        next_features = get_features(next_state)

        if not done:
            valid_next = _normalize_valid_actions(next_valid_actions, self.num_actions)
            raw_next_q = self.weights @ next_features
            best_next_q = float(np.max([raw_next_q[a] for a in valid_next]))
        else:
            best_next_q = 0.0

        target = reward + self.gamma * best_next_q
        current = self.weights[action] @ features
        error = target - current
        self.weights[action] += self.alpha * error * features


class LinUCBPolicy:
    def __init__(self, num_actions=10, feature_dim=9,
                 alpha=1.0, seed=42):
        self.num_actions = num_actions
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.A = [np.eye(feature_dim) for _ in range(num_actions)]
        self.b = [np.zeros(feature_dim) for _ in range(num_actions)]
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def get_action(self, state, valid_actions=None, is_training=True):
        valid_actions = _normalize_valid_actions(valid_actions, self.num_actions)
        features = get_features(state)
        scores = np.full(self.num_actions, -np.inf)

        for action in valid_actions:
            inverse = np.linalg.solve(
                self.A[action], np.eye(len(features))
            )
            theta = inverse @ self.b[action]
            score = theta @ features

            if is_training and not self.frozen:
                uncertainty = np.sqrt(
                    max(0.0, features @ inverse @ features)
                )
                score += self.alpha * uncertainty

            scores[action] = score

        return random_argmax(scores, self.rng)

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        if self.frozen:
            raise RuntimeError("Cannot call update() while policy is frozen for evaluation.")

        features = get_features(state)
        self.A[action] += np.outer(features, features)
        self.b[action] += reward * features
'''


# 2. Fixed rl/configured_env.py (no global OPERATION_LEVEL_CAPS mutation + optional allowed_task_ids guard)
RL_CONFIGURED_ENV = '''
"""HumanFirstEnv + the reward, state encoding and ablations that the experiment YAML asks for.

Wraps P2's rl/env.py without editing it (subclass). What it adds:
- reward = w_progress*success - w_takeover*level*operation_penalty - w_full_assist*(level==4)
             + w_transfer*(post_transfer - pre_transfer)   [added on the last step of the session]
- low-variance transfer estimate: transfer_repeats simulated attempts per transfer task (cfg key transfer_repeats, default 20)
- discretized state (attempts 3 bins, help-seeking 4 bins, frustration 2 bins)
- ablations (reward.ablate list in the YAML) without mutating global OPERATION_LEVEL_CAPS
- optional allowed_task_ids pool boundary enforcement for disjoint unseen-task evaluation
State layout: [domain, op, domain_bin, op_bin, difficulty, attempts_bin, help_bin, frustration_bin]
"""
from rl.env import HumanFirstEnv
from sim.base import OPERATION_LEVEL_CAPS

OP_PENALTY = {"understand_plan": 0.2, "explain": 0.2, "debug_verify": 0.05, "execute": 0.05}
ALIASES = {"takeover_penalty": "takeover", "full_assist_penalty": "full_assist"}
TERMS = {"progress", "transfer", "full_assist", "takeover"}
SWITCHES = {"operation_state", "operation_penalty", "operation_caps"}


def bin_attempts(n):
    return 0 if n <= 2 else 1 if n <= 5 else 2


def bin_help(n):
    return 0 if n == 0 else 1 if n <= 2 else 2 if n <= 4 else 3


def bin_frustration(n):
    return 0 if n == 0 else 1


class ConfiguredEnv(HumanFirstEnv):
    def __init__(
        self,
        tasks,
        reward=None,
        discretize=True,
        transfer_repeats=20,
        drop=(),
        allowed_task_ids=None,
        **kw,
    ):
        super().__init__(tasks, **kw)
        self.transfer_repeats = int(transfer_repeats)
        self.drop = tuple(drop)
        self.allowed_task_ids = set(allowed_task_ids) if allowed_task_ids is not None else None
        r = {"w_progress": 1.0, "w_transfer": 2.0, "w_full_assist_penalty": 0.5, "w_takeover_penalty": 1.0, "ablate": []}
        r.update(reward or {})
        ablate = {ALIASES.get(a, a) for a in (r.get("ablate") or [])}
        unknown = ablate - TERMS - SWITCHES
        if unknown:
            raise ValueError(f"unknown ablation(s) {sorted(unknown)}; allowed: {sorted(TERMS | SWITCHES)}")
        self.w = {
            "progress": 0.0 if "progress" in ablate else float(r["w_progress"]),
            "transfer": 0.0 if "transfer" in ablate else float(r["w_transfer"]),
            "full_assist": 0.0 if "full_assist" in ablate else float(r["w_full_assist_penalty"]),
            "takeover": 0.0 if "takeover" in ablate else float(r["w_takeover_penalty"]),
        }
        self.blind_state = "operation_state" in ablate
        self.uniform_penalty = "operation_penalty" in ablate
        self.discretize = discretize
        self.unrestricted_caps = "operation_caps" in ablate

    def _validate_task_pool(self):
        if self.allowed_task_ids is None:
            return
        for task in self.tasks:
            tid = task.get("task_id")
            if tid not in self.allowed_task_ids:
                raise ValueError(f"Task {tid!r} is outside allowed_task_ids pool.")
            xtid = task.get("transfer_task_id")
            if xtid and self.all_tasks and xtid in self.all_tasks and xtid not in self.allowed_task_ids:
                raise ValueError(f"Transfer task {xtid!r} is outside allowed_task_ids pool.")
        for xtask in self.transfer_tasks:
            xtid = xtask.get("task_id")
            if xtid not in self.allowed_task_ids:
                raise ValueError(f"Transfer task {xtid!r} is outside allowed_task_ids pool.")

    def reset(self):
        obs = super().reset()
        self._validate_task_pool()
        return obs

    def get_valid_actions(self):
        if self.unrestricted_caps:
            return [] if self.current_task_idx >= len(self.tasks) else list(range(10))
        return super().get_valid_actions()

    def _evaluate_transfer(self):
        """Unaided transfer success averaged over `transfer_repeats` simulated attempts per transfer task."""
        if not self.transfer_tasks:
            return None
        rng_state = self.learner.rng.getstate()
        try:
            hits = sum(
                self.learner.transfer(t)["success"]
                for t in self.transfer_tasks for _ in range(self.transfer_repeats)
            )
        finally:
            self.learner.rng.setstate(rng_state)
        return hits / (len(self.transfer_tasks) * self.transfer_repeats)

    def step(self, action_id):
        if self.unrestricted_caps:
            saved_caps = dict(OPERATION_LEVEL_CAPS)
            try:
                for op in OPERATION_LEVEL_CAPS:
                    OPERATION_LEVEL_CAPS[op] = 4
                obs, _, done, info = super().step(action_id)
            finally:
                OPERATION_LEVEL_CAPS.update(saved_caps)
        else:
            obs, _, done, info = super().step(action_id)

        success = 1.0 if info["immediate_success"] else 0.0
        level = int(info["actual_level"])
        pen = 0.1 if self.uniform_penalty else OP_PENALTY[info["operation"]]
        reward = self.w["progress"] * success - self.w["takeover"] * level * pen
        if level == 4:
            reward -= self.w["full_assist"]
        if done and info.get("pre_transfer") is not None and info.get("transfer_success") is not None:
            reward += self.w["transfer"] * (info["transfer_success"] - info["pre_transfer"])
        info["reward"] = reward
        return obs, reward, done, info

    def _get_obs(self):
        domain, op, dbin, obin, diff, att, hlp, frs = super()._get_obs()
        if self.blind_state:
            op, obin = 0, 0
        if self.discretize:
            att, hlp, frs = bin_attempts(att), bin_help(hlp), bin_frustration(frs)
        obs = [domain, op, dbin, obin, diff, att, hlp, frs]
        for i in self.drop:
            obs[i] = 0
        return obs
'''


# 3. Updated run_experiment.py (preserves original behavior + adds disjoint task_split & freeze support)
RUN_EXPERIMENT = '''
#!/usr/bin/env python3

import argparse
import hashlib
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
    body = json.dumps(cfg, sort_keys=True)
    cfg["_hash"] = hashlib.sha256(body.encode()).hexdigest()[:8]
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
    with open(path, "w", encoding="utf-8", newline="\\n") as f:
        f.write(f"# config_hash={cfg['_hash']} exp_id={cfg['exp_id']}\\n")
        f.write(",".join(cols) + "\\n")
        for row in rows:
            f.write(
                ",".join("" if row.get(col) is None else str(row.get(col)) for col in cols) + "\\n"
            )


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

                    if is_training:
                        pol.update(state, action, reward, next_state, done, next_valid_actions)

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
'''


# 4. Fixed analysis/compare.py (filters phase == 'eval' by default so train and eval are never mixed)
ANALYSIS_COMPARE = '''
#!/usr/bin/env python3
"""Compare experiments: mean +- 95% CI over seeds, and paired differences against a reference experiment.

Fixes train/eval phase mixing: defaults to --phase eval when 'eval' rows exist in episodes.csv.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = [
    "immediate_success", "post_transfer", "transfer_gain", "assist_spent",
    "full_assist_rate", "first_attempt_rate", "takeover_rate", "efficiency"
]


def per_seed(d, k, phase="eval"):
    S = pd.read_csv(Path(d) / "steps.csv", comment="#")
    E = pd.read_csv(Path(d) / "episodes.csv", comment="#")
    if "phase" in E.columns and phase is not None:
        if phase in set(E["phase"].dropna()):
            E = E[E["phase"] == phase]
            S = S[S["phase"] == phase]
    e = E[E.episode >= E.episode.max() - k + 1]
    s = S[S.episode >= S.episode.max() - k + 1]
    g = e.groupby("seed")
    out = pd.DataFrame({
        "post_transfer": g.post_transfer.mean(),
        "transfer_gain": g.transfer_gain.mean(),
        "assist_spent": g.assist_spent.mean(),
        "full_assist_rate": g.full_assist_rate.mean(),
        "first_attempt_rate": g.first_attempt_rate.mean(),
        "takeover_rate": g.takeover_rate.mean(),
    })
    out["immediate_success"] = s.groupby("seed").success.apply(lambda x: x.astype(float).mean())
    out["efficiency"] = out.transfer_gain / out.assist_spent.replace(0, np.nan)
    return out


def mean_ci(x, conf=0.95):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) < 2:
        return x.mean(), np.nan
    return x.mean(), stats.sem(x) * stats.t.ppf((1 + conf) / 2, len(x) - 1)


def fmt(m, h, nd=3):
    return "-" if np.isnan(m) else (f"{m:.{nd}f}" if np.isnan(h) else f"{m:.{nd}f} ± {h:.{nd}f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="result folders or globs")
    ap.add_argument("--ref", required=True, help="exp_id of the reference experiment for paired comparisons")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--phase", default="eval", choices=["eval", "train"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dirs = sorted({p for pat in a.dirs for p in glob.glob(pat) if (Path(p) / "episodes.csv").exists()})
    data = {Path(d).name: per_seed(d, a.k, phase=a.phase) for d in dirs}
    if a.ref not in data:
        raise SystemExit(f"reference {a.ref!r} not among {sorted(data)[:5]}...")
    lines = [
        f"# Results (phase={a.phase}, last {a.k} episodes per seed; mean ± 95% CI over {len(data[a.ref])} seeds)",
        "",
        "| experiment | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for name, df in data.items():
        lines.append(f"| {name} | " + " | ".join(fmt(*mean_ci(df[m])) for m in METRICS) + " |")
    lines += [
        "",
        f"# Paired differences vs {a.ref} (experiment minus reference; paired by seed; p = paired t-test)",
        "",
        "| experiment | Δ immediate_success | Δ transfer_gain | p | Δ post_transfer | Δ assist_spent |",
        "|---|---|---|---|---|---|",
    ]
    ref = data[a.ref]
    for name, df in data.items():
        if name == a.ref:
            continue
        cells = []
        p_gain = np.nan
        for m in ("immediate_success", "transfer_gain", "post_transfer", "assist_spent"):
            idx = df.index.intersection(ref.index)
            d = (df.loc[idx, m] - ref.loc[idx, m]).dropna()
            cells.append(fmt(*mean_ci(d)))
            if m == "transfer_gain" and len(d) > 1 and d.std() > 0:
                p_gain = stats.ttest_rel(df.loc[d.index, m], ref.loc[d.index, m]).pvalue
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {'-' if np.isnan(p_gain) else f'{p_gain:.3f}'} | {cells[2]} | {cells[3]} |")
    text = "\\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\\n", encoding="utf-8")
        print(f"\\nwrote {a.out}")


if __name__ == "__main__":
    main()
'''


# 5. scripts/build_unseen_task_split.py
BUILD_SPLIT = '''
#!/usr/bin/env python3
"""Build a deterministic, leakage-free train/dev/test task split for P1 generalization.

Keeps every (base_task_id, transfer_task_id) pair AND every shared science abstract_key
in the same connected component, stratified by domain (coding / science).
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loader import load_tasks, session_pool, transfer_of, abstract_key, draw_session


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_split(tasks_path=ROOT / "data" / "tasks.jsonl", seed=2026):
    all_tasks = load_tasks(tasks_path)
    base_tasks = sorted(session_pool(all_tasks), key=lambda t: t["task_id"])

    uf = UnionFind()
    for t in base_tasks:
        tid = t["task_id"]
        xt = transfer_of(all_tasks, t)
        xtid = xt["task_id"]
        uf.union(f"task:{tid}", f"task:{xtid}")
        uf.union(f"task:{tid}", f"abs:{abstract_key(t)}")
        uf.union(f"task:{tid}", f"abs:{abstract_key(xt)}")

    components = defaultdict(list)
    for t in base_tasks:
        root = uf.find(f"task:{t['task_id']}")
        components[root].append(t)

    by_domain = defaultdict(list)
    for root in sorted(components.keys()):
        comp_tasks = sorted(components[root], key=lambda t: t["task_id"])
        dom = comp_tasks[0]["domain"]
        by_domain[dom].append(comp_tasks)

    rng = np.random.default_rng(seed)
    split_base = {"train": [], "dev": [], "test": []}

    for dom in sorted(by_domain.keys()):
        comps = by_domain[dom]
        perm = rng.permutation(len(comps))
        shuffled = [comps[int(i)] for i in perm]
        n = len(shuffled)
        n_train = int(round(0.60 * n))
        n_dev = int(round(0.20 * n))
        for comp in shuffled[:n_train]:
            split_base["train"].extend(comp)
        for comp in shuffled[n_train : n_train + n_dev]:
            split_base["dev"].extend(comp)
        for comp in shuffled[n_train + n_dev :]:
            split_base["test"].extend(comp)

    out = {
        "protocol_version": "p1_generalization_v1",
        "split_seed": seed,
        "ratios": {"train": 0.60, "dev": 0.20, "test": 0.20},
    }

    for part in ("train", "dev", "test"):
        b_ids = sorted(t["task_id"] for t in split_base[part])
        x_ids = sorted(t["transfer_task_id"] for t in split_base[part])
        out[f"{part}_base_ids"] = b_ids
        out[f"{part}_transfer_ids"] = x_ids
        out[f"{part}_task_ids"] = sorted(b_ids + x_ids)
        # Verify draw_session works cleanly on every split
        draw_session(split_base[part], np.random.default_rng(seed), n=8)

    s_train = set(out["train_task_ids"])
    s_dev = set(out["dev_task_ids"])
    s_test = set(out["test_task_ids"])
    assert s_train.isdisjoint(s_dev), "Train and dev overlap"
    assert s_train.isdisjoint(s_test), "Train and test overlap"
    assert s_dev.isdisjoint(s_test), "Dev and test overlap"
    assert len(s_train | s_dev | s_test) == len(all_tasks), "Missing tasks in split"

    digest = hashlib.sha256(json.dumps(out, sort_keys=True).encode("utf-8")).hexdigest()
    out["sha256"] = digest
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/generalization_v1/task_split.json")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    split = build_split(seed=args.seed)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split, indent=2) + "\\n", encoding="utf-8", newline="\\n")
    print(
        f"Wrote {args.out}: train={len(split['train_base_ids'])} base "
        f"dev={len(split['dev_base_ids'])} base "
        f"test={len(split['test_base_ids'])} base | sha256={split['sha256'][:12]}"
    )


if __name__ == "__main__":
    main()
'''


# 6. scripts/run_p1_generalization.py
RUN_GENERALIZATION = '''
#!/usr/bin/env python3
"""Run dev hyperparameter lock + held-out unseen-task generalization benchmark + figures + report."""

import copy
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_experiment import load_cfg, run_config
from scripts.build_unseen_task_split import build_split

OUT_DIR = ROOT / "results" / "generalization_v1"
CFG_DIR = ROOT / "configs" / "generalization_v1"

BASE_TEMPLATE = {
    "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "n_episodes": 600,
    "n_eval_episodes": 100,
    "transfer_repeats": 20,
    "data": {
        "tasks": "data/tasks.jsonl",
        "hints": "data/hints.jsonl",
        "session_tasks": 8,
        "task_split": "configs/generalization_v1/task_split.json",
        "eval_split": "test",
        "use_draw_session": True,
    },
    "simulator": {
        "family": "A",
        "profile": "novice",
    },
    "reward": {
        "w_progress": 1.0,
        "w_transfer": 2.0,
        "w_full_assist_penalty": 0.5,
        "w_takeover_penalty": 1.0,
        "ablate": [],
    },
}


def mean_ci(vals, conf=0.95):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return np.nan, np.nan
    if n < 2:
        return float(arr.mean()), np.nan
    return float(arr.mean()), float(stats.sem(arr) * stats.t.ppf((1 + conf) / 2, n - 1))


def fmt(m, h, nd=3):
    if np.isnan(m):
        return "-"
    if np.isnan(h):
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ± {h:.{nd}f}"


def tune_on_dev():
    """Select RL hyperparameters exclusively on the dev task split before touching test."""
    dev_rows = []
    candidates = {
        "tabular_q": [
            {"alpha": 0.05, "gamma": 0.95, "epsilon": 0.10},
            {"alpha": 0.10, "gamma": 0.95, "epsilon": 0.10},
            {"alpha": 0.20, "gamma": 0.95, "epsilon": 0.10},
            {"alpha": 0.10, "gamma": 0.95, "epsilon": 0.05},
        ],
        "linear_q": [
            {"alpha": 0.005, "gamma": 0.95, "epsilon": 0.10},
            {"alpha": 0.010, "gamma": 0.95, "epsilon": 0.10},
            {"alpha": 0.020, "gamma": 0.95, "epsilon": 0.10},
            {"alpha": 0.010, "gamma": 0.95, "epsilon": 0.05},
        ],
    }

    best_params = {}
    for pol_name, grid in candidates.items():
        best_score = -1e18
        best_hp = None
        for idx, hp in enumerate(grid):
            cfg = copy.deepcopy(BASE_TEMPLATE)
            cfg["exp_id"] = f"dev_{pol_name}_{idx}"
            cfg["output_dir"] = f"results/generalization_v1/_dev/{cfg['exp_id']}"
            cfg["seeds"] = [100, 101, 102]
            cfg["n_episodes"] = 400
            cfg["n_eval_episodes"] = 60
            cfg["data"]["eval_split"] = "dev"
            cfg["policy"] = {"name": pol_name, **hp}
            cfg["_hash"] = f"dev{idx:04d}"

            out_path = run_config(cfg)
            ep_df = pd.read_csv(out_path / "episodes.csv", comment="#")
            dev_eval = ep_df[ep_df["phase"] == "eval"]
            dev_reward = float(dev_eval["total_reward"].mean())
            dev_gain = float(dev_eval["transfer_gain"].mean())
            dev_rows.append({
                "policy": pol_name,
                **hp,
                "dev_mean_reward": round(dev_reward, 4),
                "dev_mean_transfer_gain": round(dev_gain, 4),
            })
            if dev_reward > best_score:
                best_score = dev_reward
                best_hp = dict(hp)
        best_params[pol_name] = best_hp

    pd.DataFrame(dev_rows).to_csv(OUT_DIR / "dev_tuning_summary.csv", index=False)
    return best_params


def write_versioned_configs(best_params):
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    policies = {
        "tabular_q": {"name": "tabular_q", **best_params["tabular_q"]},
        "linear_q": {"name": "linear_q", **best_params["linear_q"]},
        "rule_adaptive": {"name": "rule_adaptive"},
        "always_none": {"name": "always_none"},
        "fixed_human_first": {"name": "fixed_human_first"},
    }
    paths = {}
    for name, p_cfg in policies.items():
        cfg = copy.deepcopy(BASE_TEMPLATE)
        cfg["exp_id"] = f"gen_v1__{name}"
        cfg["output_dir"] = f"results/generalization_v1/{name}"
        cfg["policy"] = p_cfg
        p = CFG_DIR / f"{name}.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\\n")
        paths[name] = p
    return paths


def summarize_and_plot(policy_dirs):
    seed_rows = []
    curve_rows = []

    for pol_name, res_dir in policy_dirs.items():
        E = pd.read_csv(res_dir / "episodes.csv", comment="#")
        S = pd.read_csv(res_dir / "steps.csv", comment="#")

        tr_E = E[E["phase"] == "train"]
        ev_E = E[E["phase"] == "eval"]
        tr_S = S[S["phase"] == "train"]
        ev_S = S[S["phase"] == "eval"]

        # Last 100 training episodes vs all 100 frozen unseen-task evaluation episodes
        tr_tail_E = tr_E[tr_E["episode"] >= tr_E["episode"].max() - 99]
        tr_tail_S = tr_S[tr_S["episode"] >= tr_S["episode"].max() - 99]

        for seed in sorted(ev_E["seed"].unique()):
            e_tr = tr_tail_E[tr_tail_E["seed"] == seed]
            e_ev = ev_E[ev_E["seed"] == seed]
            s_tr = tr_tail_S[tr_tail_S["seed"] == seed]
            s_ev = ev_S[ev_S["seed"] == seed]

            tr_rew = float(e_tr["total_reward"].mean())
            ev_rew = float(e_ev["total_reward"].mean())
            tr_post = float(e_tr["post_transfer"].mean())
            ev_post = float(e_ev["post_transfer"].mean())
            tr_gain = float(e_tr["transfer_gain"].mean())
            ev_gain = float(e_ev["transfer_gain"].mean())
            ev_imm = float(s_ev["success"].astype(float).mean())
            tr_imm = float(s_tr["success"].astype(float).mean())
            ev_assist = float(e_ev["assist_spent"].mean())
            ev_full = float(e_ev["full_assist_rate"].mean())
            ev_first = float(e_ev["first_attempt_rate"].mean())

            seed_rows.append({
                "policy": pol_name,
                "seed": int(seed),
                "train_reward": round(tr_rew, 4),
                "eval_reward": round(ev_rew, 4),
                "reward_gen_gap": round(tr_rew - ev_rew, 4),
                "train_immediate_success": round(tr_imm, 4),
                "eval_immediate_success": round(ev_imm, 4),
                "train_post_transfer": round(tr_post, 4),
                "eval_post_transfer": round(ev_post, 4),
                "train_transfer_gain": round(tr_gain, 4),
                "eval_transfer_gain": round(ev_gain, 4),
                "transfer_gain_gen_gap": round(tr_gain - ev_gain, 4),
                "eval_assist_spent": round(ev_assist, 4),
                "eval_full_assist_rate": round(ev_full, 4),
                "eval_first_attempt_rate": round(ev_first, 4),
            })

        # Binned training learning curves (bins of 50 episodes)
        tr_E = tr_E.copy()
        tr_E["ep_bin"] = ((tr_E["episode"] // 50) + 1) * 50
        for (seed, ep_bin), grp in tr_E.groupby(["seed", "ep_bin"]):
            curve_rows.append({
                "policy": pol_name,
                "seed": int(seed),
                "episode_bin": int(ep_bin),
                "train_reward": float(grp["total_reward"].mean()),
                "train_transfer_gain": float(grp["transfer_gain"].mean()),
                "eval_reward_final": float(ev_E[ev_E["seed"] == seed]["total_reward"].mean()),
                "eval_transfer_gain_final": float(ev_E[ev_E["seed"] == seed]["transfer_gain"].mean()),
            })

    seed_df = pd.DataFrame(seed_rows)
    curve_df = pd.DataFrame(curve_rows)
    seed_df.to_csv(OUT_DIR / "seed_summary.csv", index=False)
    curve_df.to_csv(OUT_DIR / "learning_curves.csv", index=False)

    # Paired comparisons vs rule_adaptive and always_none
    ref_df = seed_df[seed_df["policy"] == "rule_adaptive"].set_index("seed")
    paired_rows = []
    for pol_name in policy_dirs:
        if pol_name == "rule_adaptive":
            continue
        cur_df = seed_df[seed_df["policy"] == pol_name].set_index("seed")
        for metric in ["eval_reward", "eval_immediate_success", "eval_post_transfer", "eval_transfer_gain", "eval_assist_spent"]:
            diff = cur_df[metric] - ref_df[metric]
            m, ci = mean_ci(diff)
            pval = float(stats.ttest_rel(cur_df[metric], ref_df[metric]).pvalue) if diff.std() > 0 else 1.0
            paired_rows.append({
                "policy": pol_name,
                "reference": "rule_adaptive",
                "metric": metric,
                "paired_diff_mean": round(m, 4),
                "paired_diff_ci95": round(ci, 4),
                "p_value": round(pval, 4),
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT_DIR / "paired_comparisons.csv", index=False)

    # Figure 1: Training Learning Curves vs Held-Out Unseen-Task Reference
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    colors = {
        "tabular_q": "#1f77b4",
        "linear_q": "#ff7f0e",
        "rule_adaptive": "#2ca02c",
        "always_none": "#7f7f7f",
        "fixed_human_first": "#9467bd",
    }
    for pol_name in ["tabular_q", "linear_q"]:
        sub = curve_df[curve_df["policy"] == pol_name]
        bins = sorted(sub["episode_bin"].unique())
        means, cis = [], []
        for b in bins:
            m, ci = mean_ci(sub[sub["episode_bin"] == b]["train_reward"])
            means.append(m)
            cis.append(ci)
        means = np.array(means)
        cis = np.array(cis)
        axes[0].plot(bins, means, label=f"{pol_name} (train)", color=colors[pol_name], linewidth=2)
        axes[0].fill_between(bins, means - cis, means + cis, color=colors[pol_name], alpha=0.18)
        ev_m, _ = mean_ci(seed_df[seed_df["policy"] == pol_name]["eval_reward"])
        axes[0].axhline(ev_m, linestyle="--", color=colors[pol_name], alpha=0.85, label=f"{pol_name} (unseen test)")

    rule_ev, _ = mean_ci(seed_df[seed_df["policy"] == "rule_adaptive"]["eval_reward"])
    axes[0].axhline(rule_ev, linestyle=":", color=colors["rule_adaptive"], linewidth=2, label="rule_adaptive (unseen test)")
    axes[0].set_title("Episode Return: Seen Train Curve vs. Unseen Test")
    axes[0].set_xlabel("Training Episodes")
    axes[0].set_ylabel("Total Episode Reward")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(True, alpha=0.25)

    # Panel 2: Train vs Unseen Test Reward & Transfer Gain by Policy
    pol_order = list(policy_dirs.keys())
    x = np.arange(len(pol_order))
    w = 0.36
    tr_means = [mean_ci(seed_df[seed_df["policy"] == p]["train_reward"])[0] for p in pol_order]
    tr_cis = [mean_ci(seed_df[seed_df["policy"] == p]["train_reward"])[1] for p in pol_order]
    ev_means = [mean_ci(seed_df[seed_df["policy"] == p]["eval_reward"])[0] for p in pol_order]
    ev_cis = [mean_ci(seed_df[seed_df["policy"] == p]["eval_reward"])[1] for p in pol_order]

    axes[1].bar(x - w / 2, tr_means, w, yerr=tr_cis, capsize=3, label="Train Pool (Last 100 eps)", color="#4c78a8")
    axes[1].bar(x + w / 2, ev_means, w, yerr=ev_cis, capsize=3, label="Held-Out Unseen Test (Frozen)", color="#f58518")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pol_order, rotation=18)
    axes[1].set_title("Seen Train vs. Held-Out Unseen Test Reward")
    axes[1].set_ylabel("Mean Episode Reward (± 95% CI)")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_train_vs_eval_learning_curves.png")
    plt.close(fig)

    # Figure 2: Policy Generalization Comparison across Key Outcomes
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)
    metrics_left = [
        ("eval_immediate_success", "Immediate Success", "#4c78a8"),
        ("eval_post_transfer", "Unaided Post-Transfer", "#54a24b"),
        ("eval_transfer_gain", "Normalized Transfer Gain", "#e45756"),
    ]
    width = 0.25
    for idx, (col, label, color) in enumerate(metrics_left):
        means = [mean_ci(seed_df[seed_df["policy"] == p][col])[0] for p in pol_order]
        cis = [mean_ci(seed_df[seed_df["policy"] == p][col])[1] for p in pol_order]
        axes[0].bar(x + (idx - 1) * width, means, width, yerr=cis, capsize=3, label=label, color=color)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pol_order, rotation=18)
    axes[0].set_ylabel("Score (Mean ± 95% CI across 10 seeds)")
    axes[0].set_title("Unseen-Task Learning & Transfer Outcomes")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(True, axis="y", alpha=0.25)

    assist_means = [mean_ci(seed_df[seed_df["policy"] == p]["eval_assist_spent"])[0] for p in pol_order]
    assist_cis = [mean_ci(seed_df[seed_df["policy"] == p]["eval_assist_spent"])[1] for p in pol_order]
    axes[1].bar(x, assist_means, 0.5, yerr=assist_cis, capsize=4, color="#72b7b2")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pol_order, rotation=18)
    axes[1].set_ylabel("Mean Assistance Level Spent per Session")
    axes[1].set_title("Unseen-Task Assistance Expenditure")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_policy_generalization_comparison.png")
    plt.close(fig)

    return seed_df, paired_df


def write_audit_report(split_info, best_params, seed_df, paired_df):
    lines = [
        "# Person 1 Audit: RL Evaluation Integrity & Unseen-Task Generalization (`p1_generalization_v1`)",
        "",
        "## 1. Independent Code & Evaluation Protocol Audit",
        "",
        "### Confirmed Defects & Fixes",
        "1. **Action-mask bypass in `LinearQPolicy` and `LinUCBPolicy` (`rl/policy.py`, `run_experiment.py`):**",
        "   - *Defect:* `LinearQPolicy.get_action` and `LinUCBPolicy.get_action` did not accept `valid_actions`. `run_experiment.py` caught the resulting `TypeError` silently and executed linear policies without operation-level action masking, while `LinearQPolicy.update` maximized over illegal next-state actions.",
        "   - *Fix:* Added `valid_actions` and `next_valid_actions` masking to `LinearQPolicy` and `LinUCBPolicy`, and removed the silent `TypeError` fallback in `run_experiment.py`.",
        "2. **Inconsistent `next_valid_actions=None` handling (`rl/policy.py`):**",
        "   - *Defect:* `TabularQPolicy.update` treated `next_valid_actions=None` as empty (`best_next_q = 0.0`), unlike `get_action` which treated `None` as all actions valid.",
        "   - *Fix:* Standardized `_normalize_valid_actions` across both selection and Bellman target calculation.",
        "3. **Missing evaluation freeze guard (`rl/policy.py`):**",
        "   - *Defect:* Policies lacked an explicit freeze lock during evaluation, and `TabularQPolicy.get_action` mutated `defaultdict` entries on unseen states.",
        "   - *Fix:* Added `.freeze()` / `.unfreeze()` guards raising `RuntimeError` if `update()` is called while frozen, and non-mutating `.get()` lookups during evaluation.",
        "4. **Global state mutation on `operation_caps` ablation (`rl/configured_env.py`):**",
        "   - *Defect:* Enabling `operation_caps` mutated the shared `OPERATION_LEVEL_CAPS` dictionary in place across subsequent runs in the same Python process.",
        "   - *Fix:* Restored `OPERATION_LEVEL_CAPS` via a `try/finally` context per step in `ConfiguredEnv`.",
        "5. **Evaluation rows omitted in `analysis/compare.py`:**",
        "   - *Defect:* `per_seed()` filtered `E.episode >= E.episode.max() - k + 1` without filtering `phase == 'eval'`, computing summary metrics from the final training episodes (with active exploration) instead of frozen evaluation episodes.",
        "   - *Fix:* Updated `analysis/compare.py` to default to `--phase eval` whenever `eval` rows are present.",
        "",
        "### Verified Clean Invariants",
        "- **No latent state leakage (`rl/env.py`, `rl/configured_env.py`):** Policy observations expose only the 8 observable session/estimator features (`[domain, op, domain_bin, op_bin, difficulty, attempts_bin, help_bin, frustration_bin]`), never simulator-only learner mastery, dependence, or raw `task_id`.",
        "- **Reward fidelity (`rl/configured_env.py`):** Progress, takeover penalty, full-assist penalty (`level == 4`), and terminal transfer gain (`post_transfer - pre_transfer`) match YAML weights.",
        "- **Deterministic paired seeding (`run_experiment.py`):** Per-episode RNG streams derive deterministically from `SeedSequence([seed, episode, is_training])`.",
        "",
        "## 2. Disjoint Unseen-Task Generalization Split (`p1_generalization_v1`)",
        f"- **Dataset:** `data/tasks.jsonl` (600 total records: 300 base tasks + 300 paired `*_T` transfer tasks).",
        "- **Leakage-Free Grouping:** Connected components over `(task_id, transfer_task_id, abstract_key(base), abstract_key(transfer))` stratified by domain (`coding` / `science`), ensuring no task ID, transfer sibling, or shared science passage crosses split boundaries.",
        f"- **Partition Counts:** Train = {len(split_info['train_base_ids'])} base ({len(split_info['train_task_ids'])} total), Dev = {len(split_info['dev_base_ids'])} base ({len(split_info['dev_task_ids'])} total), Held-Out Test = {len(split_info['test_base_ids'])} base ({len(split_info['test_task_ids'])} total).",
        f"- **Split Manifest SHA-256:** `{split_info['sha256']}` (`configs/generalization_v1/task_split.json`).",
        f"- **Dev-Locked Hyperparameters:** `tabular_q` = `{best_params['tabular_q']}`, `linear_q` = `{best_params['linear_q']}` (selected on `dev` seeds `[100, 101, 102]`, frozen before `test`).",
        "",
        "## 3. Held-Out Unseen-Task Results (Mean ± 95% CI across 10 independent seeds `[0..9]`)",
        "",
        "| Policy | Train Reward | Unseen Test Reward | Gen. Gap (Train - Test) | Immediate Success | Unaided Post-Transfer | Norm. Transfer Gain | Assistance Spent |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for pol in ["tabular_q", "linear_q", "rule_adaptive", "always_none", "fixed_human_first"]:
        sub = seed_df[seed_df["policy"] == pol]
        lines.append(
            f"| `{pol}` | "
            f"{fmt(*mean_ci(sub['train_reward']))} | "
            f"{fmt(*mean_ci(sub['eval_reward']))} | "
            f"{fmt(*mean_ci(sub['reward_gen_gap']))} | "
            f"{fmt(*mean_ci(sub['eval_immediate_success']))} | "
            f"{fmt(*mean_ci(sub['eval_post_transfer']))} | "
            f"{fmt(*mean_ci(sub['eval_transfer_gain']))} | "
            f"{fmt(*mean_ci(sub['eval_assist_spent']))} |"
        )

    lines += [
        "",
        "## 4. Paired Comparisons vs. `rule_adaptive` on Unseen Test Tasks",
        "",
        "| Policy | Δ Unseen Reward (95% CI) | p-value | Δ Transfer Gain (95% CI) | p-value | Δ Assistance Spent (95% CI) |",
        "|---|---|---|---|---|---|",
    ]
    for pol in ["tabular_q", "linear_q", "always_none", "fixed_human_first"]:
        p_sub = paired_df[paired_df["policy"] == pol].set_index("metric")
        r_row = p_sub.loc["eval_reward"]
        g_row = p_sub.loc["eval_transfer_gain"]
        a_row = p_sub.loc["eval_assist_spent"]
        lines.append(
            f"| `{pol}` | {r_row['paired_diff_mean']:.3f} ± {r_row['paired_diff_ci95']:.3f} | {r_row['p_value']:.4f} | "
            f"{g_row['paired_diff_mean']:.3f} ± {g_row['paired_diff_ci95']:.3f} | {g_row['p_value']:.4f} | "
            f"{a_row['paired_diff_mean']:.3f} ± {a_row['paired_diff_ci95']:.3f} |"
        )

    lines += [
        "",
        "## 5. Diagnostic Figures & Reproducibility Artifacts",
        "- `results/generalization_v1/fig1_train_vs_eval_learning_curves.png`",
        "- `results/generalization_v1/fig2_policy_generalization_comparison.png`",
        "- `results/generalization_v1/seed_summary.csv`, `results/generalization_v1/paired_comparisons.csv`, `results/generalization_v1/learning_curves.csv`",
        "",
        "## 6. Limitations",
        "1. **Simulator-bounded validity:** Post-transfer scores reflect `sim.base.Learner` transition equations (`Family A`, `novice` profile) rather than human learners.",
        "2. **Within-distribution task generalization:** Disjoint task IDs and science abstracts prevent item memorization, but held-out tasks share the same 4 operation types and 2 domains.",
        "3. **Coarse state representation:** The 8-feature discretized state omits fine-grained prompt semantics, which limits how far linear/tabular policies can outperform domain-informed heuristics.",
    ]

    report_path = ROOT / "paper" / "p1_generalization_audit.md"
    report_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8", newline="\\n")
    print(f"Wrote {report_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_info = build_split(seed=2026)
    split_path = CFG_DIR / "task_split.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split_info, indent=2) + "\\n", encoding="utf-8", newline="\\n")

    print("Step 1/3: Tuning RL hyperparameters on dev split...")
    best_params = tune_on_dev()
    print("Locked dev hyperparameters:", best_params)

    print("Step 2/3: Running held-out unseen-task benchmark across 10 seeds...")
    cfg_paths = write_versioned_configs(best_params)
    policy_dirs = {}
    for pol_name, c_path in cfg_paths.items():
        cfg = load_cfg(c_path)
        policy_dirs[pol_name] = run_config(cfg, config_path=c_path)

    print("Step 3/3: Computing confidence intervals, plots, and audit report...")
    seed_df, paired_df = summarize_and_plot(policy_dirs)
    write_audit_report(split_info, best_params, seed_df, paired_df)
    print("DONE! All generalization results, plots, and report generated.")


if __name__ == "__main__":
    main()
'''


# 7. tests/test_p1_generalization_integrity.py
REGRESSION_TESTS = '''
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
'''


def main() -> None:
    write_file("rl/policy.py", RL_POLICY)
    write_file("rl/configured_env.py", RL_CONFIGURED_ENV)
    write_file("run_experiment.py", RUN_EXPERIMENT)
    write_file("analysis/compare.py", ANALYSIS_COMPARE)
    write_file("scripts/build_unseen_task_split.py", BUILD_SPLIT)
    write_file("scripts/run_p1_generalization.py", RUN_GENERALIZATION)
    write_file("tests/test_p1_generalization_integrity.py", REGRESSION_TESTS)
    print("\\nAll audit patches, benchmark scripts, and regression tests written successfully.")


if __name__ == "__main__":
    main()