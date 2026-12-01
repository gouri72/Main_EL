"""Independent robustness and distribution-shift stress-test suite for Person 2.

Evaluates trained RL policies (Tabular Q and Linear Q) and heuristic baselines
(Rule Adaptive, Always None, Fixed Human First) across held-out simulator
families under 7 predefined behavioral perturbations + zero-perturbation control.

Does NOT overwrite existing P1 or P2 cross-family artifacts.
"""

import argparse
import csv
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
def _load_simple_yaml(text: str) -> dict:
    """Zero-dependency parser for flat/nested key-value YAML configs."""
    import ast
    root = {}
    stack = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        key, _, val = stripped.partition(":")
        key = key.strip()
        val = val.strip()
        if val == "":
            new_dict = {}
            parent[key] = new_dict
            stack.append((indent, new_dict))
        else:
            try:
                parent[key] = ast.literal_eval(val)
            except Exception:
                parent[key] = val.strip('"').strip("'")
    return root

from data.loader import draw_session, load_tasks, session_pool
from rl.configured_env import ConfiguredEnv
from rl.policy import TabularQPolicy
from sim.base import Learner, OPERATION_LEVEL_CAPS, PROFILES, VALID_OPERATIONS
from sim.cross_family import BASELINES, BaselinePolicy


DEFAULT_CONFIG = Path("configs/stress_test_v1.yaml")
RAW_OUTPUT = Path("results/person2_stress_test/raw_stress_episodes.csv")
SEED_OUTPUT = Path("results/person2_stress_test/seed_level_stress_results.csv")
SUMMARY_OUTPUT = Path("results/person2_stress_test/stress_summary.csv")
FIG_TRANSFER = Path("results/person2_stress_test/stress_transfer_robustness.png")
FIG_SHIFT = Path("results/person2_stress_test/stress_metrics_shift.png")

# Two-sided 95% t critical value for df = 7 (8 independent training seeds)
T_CRIT_DF7 = 2.364624


@dataclass(frozen=True)
class StressParams:
    name: str = "baseline_control"
    description: str = "Zero perturbation"
    init_mastery_delta: float = 0.0
    frustration_prob_mult: float = 1.0
    abandon_prob: float = 0.15
    dependence_delta: float = 0.0
    assistance_scale: float = 1.0
    practice_gain_scale: float = 1.0
    forgetting_rate: float = 0.985
    prob_noise_std: float = 0.0

    def is_unperturbed(self) -> bool:
        return (
            self.init_mastery_delta == 0.0
            and self.frustration_prob_mult == 1.0
            and self.abandon_prob == 0.15
            and self.dependence_delta == 0.0
            and self.assistance_scale == 1.0
            and self.practice_gain_scale == 1.0
            and self.forgetting_rate == 0.985
            and self.prob_noise_std == 0.0
        )


class StressLearner(Learner):
    """Parametrically perturbed Learner preserving exact RNG consumption when unperturbed."""

    def __init__(self, family="A", operation_caps=None, stress: StressParams | None = None):
        self.stress = stress or StressParams()
        super().__init__(family=family, operation_caps=operation_caps)

    def reset(self, profile, seed) -> None:
        super().reset(profile, seed)
        self._mastery = float(
            np.clip(self._mastery + self.stress.init_mastery_delta, 0.01, 0.99)
        )
        self._dependence = float(
            np.clip(self._dependence + self.stress.dependence_delta, 0.0, 1.0)
        )

    def attempt(self, task, op, level, hint) -> dict:
        if self.stress.is_unperturbed():
            return super().attempt(task, op, level, hint)

        if not isinstance(level, int) or isinstance(level, bool):
            raise ValueError("level must be an integer from 0 to 4")
        if not 0 <= level <= 4:
            raise ValueError("level must be between 0 and 4")
        if op not in VALID_OPERATIONS:
            raise ValueError(f"Unknown operation: {op!r}")
        if level > self.operation_caps[op]:
            raise ValueError(
                f"Level {level} exceeds the cap {self.operation_caps[op]} for {op}"
            )

        self._attempts += 1

        # Forgetting applies in Family C, or globally if forgetting_rate is explicitly tightened
        if self._attempts > 1 and (
            self.family == "C" or self.stress.forgetting_rate < 0.985
        ):
            self._mastery *= self.stress.forgetting_rate

        difficulty = task.get("difficulty", 2)
        if difficulty not in (1, 2, 3):
            raise ValueError("task difficulty must be 1, 2, or 3")

        assistance_effect = (
            0.13
            * level
            * self.stress.assistance_scale
            * (1.0 - 0.35 * self._dependence)
        )
        difficulty_penalty = 0.10 * (difficulty - 1)
        noise = (
            self.rng.gauss(0.0, self.stress.prob_noise_std)
            if self.stress.prob_noise_std > 0.0
            else 0.0
        )

        probability = (
            self._mastery + assistance_effect - difficulty_penalty + noise
        )
        probability = max(0.03, min(0.97, probability))
        success = self.rng.random() < probability

        time_taken = (
            55.0
            - 7.0 * level
            + (12.0 * self._dependence if level == 0 else 0.0)
            + self.rng.uniform(-4.0, 4.0)
        )
        time_taken = max(2.0, time_taken)

        if self.family == "A" and level >= 3:
            self._transfer_damage += 0.025 * (level - 2)
            if level == 4:
                self._transfer_damage += 0.025 * self._dependence

        if success:
            if self.family == "C":
                self._mastery += (
                    0.045 * self.stress.practice_gain_scale * (1.0 - self._mastery)
                )
            elif level <= 2:
                self._mastery += (
                    0.025 * self.stress.practice_gain_scale * (1.0 - self._mastery)
                )

        self._mastery = max(0.01, min(0.99, self._mastery))

        if self.stress.frustration_prob_mult == 1.0:
            frustrated = (
                self.profile == "frustration-prone"
                and not success
                and level <= 1
            )
        else:
            base_frust = (
                0.85
                if self.profile == "frustration-prone"
                else 0.25
            )
            frust_prob = min(0.95, base_frust * (self.stress.frustration_prob_mult - 1.0))
            frustrated = (not success) and (level <= 1) and (self.rng.random() < frust_prob)

        abandoned = frustrated and (self.rng.random() < self.stress.abandon_prob)
        self._last_attempt_time = time_taken

        return {
            "success": bool(success),
            "time": round(time_taken, 2),
            "frustrated": bool(frustrated),
            "abandoned": bool(abandoned),
            "copied": bool(level == 4 and success),
        }


class LinearQComparator:
    """Lightweight linear Q-learning comparator over observable state features."""

    def __init__(self, n_actions=10, alpha=0.02, gamma=0.95, epsilon=0.1, seed=0):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.weights = None

    def _featurize(self, state):
        arr = np.asarray(state, dtype=float).ravel()
        norm = np.tanh(arr / 5.0)
        return np.concatenate(([1.0], norm))

    def _q_values(self, feat):
        if self.weights is None:
            self.weights = np.zeros((self.n_actions, feat.shape[0]), dtype=float)
        return self.weights @ feat

    def get_action(self, state, valid_actions=None, is_training=False):
        valid = valid_actions or list(range(self.n_actions))
        feat = self._featurize(state)
        q = self._q_values(feat)
        if is_training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        best_q = max(q[a] for a in valid)
        best_actions = [a for a in valid if abs(q[a] - best_q) < 1e-12]
        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, done, next_valid_actions=None):
        feat = self._featurize(state)
        q = self._q_values(feat)
        if done or not next_valid_actions:
            target = float(reward)
        else:
            next_q = self._q_values(self._featurize(next_state))
            target = float(reward) + self.gamma * max(next_q[a] for a in next_valid_actions)
        td_error = target - q[action]
        self.weights[action] += self.alpha * np.clip(td_error, -5.0, 5.0) * feat


def attach_stress_learner(env: ConfiguredEnv, family: str, stress: StressParams) -> ConfiguredEnv:
    """Replace env.learner with a StressLearner matching env's operation caps."""
    caps = getattr(env.learner, "operation_caps", OPERATION_LEVEL_CAPS)
    env.learner = StressLearner(family=family, operation_caps=caps, stress=stress)
    return env


def make_stress_env(
    family: str,
    seed: int,
    all_tasks: list,
    pool: list,
    cfg: dict,
    stress: StressParams,
) -> ConfiguredEnv:
    env = ConfiguredEnv(
        tasks=pool[: cfg["session_tasks"]],
        profile=cfg["profile"],
        family=family,
        seed=seed,
        all_tasks=all_tasks,
        reward=cfg["reward"],
        discretize=True,
        transfer_repeats=cfg["transfer_repeats"],
    )
    return attach_stress_learner(env, family, stress)


def run_stress_episode(env, policy, pool, all_tasks, episode_seed, session_tasks, training):
    rng = np.random.default_rng(episode_seed)
    tasks = draw_session(pool=pool, rng=rng, n=session_tasks)
    env.tasks = tasks
    env.all_tasks = all_tasks
    env.seed = episode_seed

    state = env.reset()
    done = False

    total_reward = 0.0
    successes = 0
    total_time = 0.0
    levels = []
    human_first = 0
    frustration = 0
    abandoned = 0
    copied = 0
    info = {}

    while not done:
        valid_actions = env.get_valid_actions()
        action = policy.get_action(
            state, valid_actions=valid_actions, is_training=training
        )
        next_state, reward, done, info = env.step(action)
        next_valid = env.get_valid_actions() if not done else []

        if training:
            policy.update(state, action, reward, next_state, done, next_valid)

        successes += int(info["immediate_success"])
        total_reward += float(reward)
        total_time += float(info.get("time", 0.0))
        levels.append(int(info.get("actual_level", 0)))
        human_first += int(info.get("route", action // 5) == 0)
        frustration += int(info.get("frustrated", False))
        abandoned += int(info.get("abandoned", False))
        copied += int(info.get("copied", False))
        state = next_state

    return {
        "reward": total_reward,
        "practice_success": successes / session_tasks,
        "transfer": float(info.get("transfer_success", 0.0)),
        "pre_transfer": float(info.get("pre_transfer", 0.0)),
        "mean_time": total_time / session_tasks,
        "mean_level": float(np.mean(levels)),
        "human_first_rate": human_first / session_tasks,
        "frustration_rate": frustration / session_tasks,
        "abandonment_rate": abandoned / session_tasks,
        "copying_rate": copied / session_tasks,
    }


def load_stress_config(path: Path = DEFAULT_CONFIG) -> tuple[dict, list[StressParams]]:
    cfg = _load_simple_yaml(path.read_text(encoding="utf-8"))
    conditions = []
    for name, spec in cfg["conditions"].items():
        conditions.append(
            StressParams(
                name=name,
                description=spec.get("description", name),
                init_mastery_delta=float(spec.get("init_mastery_delta", 0.0)),
                frustration_prob_mult=float(spec.get("frustration_prob_mult", 1.0)),
                abandon_prob=float(spec.get("abandon_prob", 0.15)),
                dependence_delta=float(spec.get("dependence_delta", 0.0)),
                assistance_scale=float(spec.get("assistance_scale", 1.0)),
                practice_gain_scale=float(spec.get("practice_gain_scale", 1.0)),
                forgetting_rate=float(spec.get("forgetting_rate", 0.985)),
                prob_noise_std=float(spec.get("prob_noise_std", 0.0)),
            )
        )
    return cfg, conditions


def aggregate_results(raw_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    metrics = [
        "transfer",
        "practice_success",
        "reward",
        "mean_level",
        "human_first_rate",
        "frustration_rate",
        "abandonment_rate",
        "copying_rate",
        "mean_time",
    ]

    # 1. Seed-level aggregation (unit of independence = training_seed)
    seed_groups = {}
    for r in raw_rows:
        key = (r["condition"], r["heldout_family"], r["method"], r["training_seed"])
        seed_groups.setdefault(key, []).append(r)

    seed_rows = []
    for (cond, heldout, method, seed), group in sorted(seed_groups.items()):
        row = {
            "condition": cond,
            "heldout_family": heldout,
            "method": method,
            "training_seed": seed,
            "n_episodes": len(group),
        }
        for m in metrics:
            row[m] = float(np.mean([g[m] for g in group]))
        seed_rows.append(row)

    # 2. Condition x Method summary across all 24 seed-folds (and per heldout family)
    cond_groups = {}
    for r in seed_rows:
        cond_groups.setdefault((r["condition"], r["method"]), []).append(r)

    summary_rows = []
    for (cond, method), group in sorted(cond_groups.items()):
        n = len(group)
        row = {
            "condition": cond,
            "method": method,
            "n_seed_folds": n,
        }
        for m in metrics:
            vals = np.array([g[m] for g in group], dtype=float)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            se = sd / math.sqrt(n) if n > 0 else 0.0
            ci = T_CRIT_DF7 * se
            row[f"{m}_mean"] = round(mean, 6)
            row[f"{m}_ci95"] = round(ci, 6)
        summary_rows.append(row)

    return seed_rows, summary_rows


def generate_figures(summary_rows: list[dict], fig_transfer: Path, fig_shift: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conditions = list(dict.fromkeys(r["condition"] for r in summary_rows))
    methods = ["Tabular_Q", "Linear_Q", "Rule_Adaptive", "Fixed_Human_First", "Always_None"]
    methods = [m for m in methods if any(r["method"] == m for r in summary_rows)]

    lookup = {(r["condition"], r["method"]): r for r in summary_rows}

    # Figure 1: Post-Transfer Success across Stress Conditions with 95% CI
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(conditions))
    width = 0.16
    for idx, m in enumerate(methods):
        means = [lookup[(c, m)]["transfer_mean"] for c in conditions]
        cis = [lookup[(c, m)]["transfer_ci95"] for c in conditions]
        ax.bar(
            x + (idx - (len(methods) - 1) / 2.0) * width,
            means,
            width=width,
            yerr=cis,
            capsize=2.5,
            label=m,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=28, ha="right")
    ax.set_ylabel("Post-Transfer Success Rate")
    ax.set_title("Cross-Family Post-Transfer Success Across Behavioral Stress Conditions (Mean ± 95% CI)")
    ax.legend(ncol=3, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig_transfer.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_transfer, dpi=200)
    plt.close(fig)

    # Figure 2: Multi-panel Reward, Frustration Rate, and Abandonment Rate across Conditions
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    panel_specs = [
        ("reward", "Episode Reward"),
        ("frustration_rate", "Frustration Rate"),
        ("abandonment_rate", "Abandonment Rate"),
    ]
    for ax, (metric, ylabel) in zip(axes, panel_specs):
        for m in methods:
            means = [lookup[(c, m)][f"{metric}_mean"] for c in conditions]
            cis = [lookup[(c, m)][f"{metric}_ci95"] for c in conditions]
            ax.errorbar(x, means, yerr=cis, marker="o", capsize=3, label=m)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_title("Policy Sensitivity Under Distribution Shift: Reward, Frustration, and Abandonment")
    axes[0].legend(ncol=3, frameon=True)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(conditions, rotation=28, ha="right")
    fig.tight_layout()
    fig.savefig(fig_shift, dpi=200)
    plt.close(fig)


def run_stress_suite(
    config_path: Path = DEFAULT_CONFIG,
    raw_out: Path = RAW_OUTPUT,
    seed_out: Path = SEED_OUTPUT,
    summary_out: Path = SUMMARY_OUTPUT,
    fig_transfer: Path = FIG_TRANSFER,
    fig_shift: Path = FIG_SHIFT,
    max_seeds: int | None = None,
    max_eval_episodes: int | None = None,
    condition_filter: list[str] | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    cfg, conditions = load_stress_config(config_path)
    if condition_filter:
        conditions = [c for c in conditions if c.name in condition_filter]

    all_tasks = load_tasks("data/tasks.jsonl")
    pool = session_pool(all_tasks)

    families = cfg["families"]
    train_seeds = list(cfg["train_seeds"])
    if max_seeds is not None:
        train_seeds = train_seeds[:max_seeds]
    n_train = int(cfg["n_train_episodes_per_family"])
    n_eval = int(max_eval_episodes or cfg["n_eval_episodes"])
    session_tasks = int(cfg["session_tasks"])
    unperturbed = StressParams()

    # Step A: Train policies on nominal (unperturbed) 2-family folds so shift is tested out-of-distribution
    trained_policies = {}
    for heldout in families:
        training_families = [f for f in families if f != heldout]
        for train_seed in train_seeds:
            tab_q = TabularQPolicy(
                alpha=0.1, gamma=0.95, epsilon=0.1, seed=100 + train_seed
            )
            lin_q = LinearQComparator(
                alpha=0.02, gamma=0.95, epsilon=0.1, seed=100 + train_seed
            )
            for fam in training_families:
                assert fam != heldout, "Held-out family must never appear in training"
                env = make_stress_env(
                    fam, 100 + train_seed, all_tasks, pool, cfg, unperturbed
                )
                for ep in range(n_train):
                    ep_seed = (
                        10000
                        + train_seed * 100000
                        + ord(heldout) * 1000
                        + ord(fam) * 100
                        + ep
                    )
                    run_stress_episode(
                        env, tab_q, pool, all_tasks, ep_seed, session_tasks, training=True
                    )
                    run_stress_episode(
                        env, lin_q, pool, all_tasks, ep_seed, session_tasks, training=True
                    )
            trained_policies[(heldout, train_seed)] = (tab_q, lin_q)

    # Step B: Evaluate frozen policies + baselines across all stress conditions on held-out families
    raw_rows = []
    for cond in conditions:
        print(f"Evaluating stress condition: {cond.name}")
        for heldout in families:
            training_families = [f for f in families if f != heldout]
            for train_seed in train_seeds:
                tab_q, lin_q = trained_policies[(heldout, train_seed)]
                env = make_stress_env(
                    heldout, 200 + train_seed, all_tasks, pool, cfg, cond
                )
                methods = {
                    "Tabular_Q": tab_q,
                    "Linear_Q": lin_q,
                    **{
                        name: BaselinePolicy(strategy)
                        for name, strategy in BASELINES.items()
                    },
                }
                for method_name, method_policy in methods.items():
                    for ep in range(n_eval):
                        ep_seed = (
                            500000
                            + train_seed * 100000
                            + ord(heldout) * 1000
                            + ep
                        )
                        metrics = run_stress_episode(
                            env,
                            method_policy,
                            pool,
                            all_tasks,
                            ep_seed,
                            session_tasks,
                            training=False,
                        )
                        raw_rows.append(
                            {
                                "condition": cond.name,
                                "heldout_family": heldout,
                                "training_families": "+".join(training_families),
                                "training_seed": train_seed,
                                "method": method_name,
                                "episode": ep,
                                **metrics,
                            }
                        )

    seed_rows, summary_rows = aggregate_results(raw_rows)

    for out_path, data_rows in [
        (raw_out, raw_rows),
        (seed_out, seed_rows),
        (summary_out, summary_rows),
    ]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data_rows[0].keys()))
            writer.writeheader()
            writer.writerows(data_rows)

    generate_figures(summary_rows, fig_transfer, fig_shift)
    print(f"Saved {len(raw_rows)} stress episodes -> {raw_out}")
    print(f"Saved seed-level results -> {seed_out}")
    print(f"Saved summary table -> {summary_out}")
    print(f"Saved figures -> {fig_transfer}, {fig_shift}")
    return raw_rows, seed_rows, summary_rows


def main():
    parser = argparse.ArgumentParser(description="Run P2 independent robustness stress tests.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--max-eval-episodes", type=int, default=None)
    parser.add_argument("--conditions", nargs="*", default=None)
    args = parser.parse_args()
    run_stress_suite(
        config_path=args.config,
        max_seeds=args.max_seeds,
        max_eval_episodes=args.max_eval_episodes,
        condition_filter=args.conditions,
    )


if __name__ == "__main__":
    main()


