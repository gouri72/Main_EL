#!/usr/bin/env python3
"""Run dev hyperparameter lock + held-out unseen-task generalization benchmark + figures + report."""

import argparse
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

OUT_DIR = ROOT / "results" / "generalization_v2"
CFG_DIR = ROOT / "configs" / "generalization_v2"

BASE_TEMPLATE = {
    "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "n_episodes": 600,
    "n_eval_episodes": 100,
    "transfer_repeats": 20,
    "data": {
        "tasks": "data/tasks.jsonl",
        "hints": "data/hints.jsonl",
        "session_tasks": 8,
        "task_split": "configs/generalization_v2/task_split.json",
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
            cfg["output_dir"] = f"{OUT_DIR.relative_to(ROOT).as_posix()}/_dev/{cfg['exp_id']}"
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
        cfg["exp_id"] = f"{OUT_DIR.name}__{name}"
        cfg["output_dir"] = f"{OUT_DIR.relative_to(ROOT).as_posix()}/{name}"
        cfg["policy"] = p_cfg
        p = CFG_DIR / f"{name}.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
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


def write_audit_report(split_info, best_params, seed_df, paired_df, version="generalization_v2"):
    rel_out = OUT_DIR.relative_to(ROOT).as_posix()
    rel_cfg = CFG_DIR.relative_to(ROOT).as_posix()
    lines = [
        f"# Person 1 Audit: RL Evaluation Integrity & Unseen-Task Generalization (`{version}`)",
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
        f"- **Split Manifest SHA-256:** `{split_info['sha256']}` (`{rel_cfg}/task_split.json`).",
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
        f"- `{rel_out}/fig1_train_vs_eval_learning_curves.png`",
        f"- `{rel_out}/fig2_policy_generalization_comparison.png`",
        f"- `{rel_out}/seed_summary.csv`, `{rel_out}/paired_comparisons.csv`, `{rel_out}/learning_curves.csv`",
        "",
        "## 6. Limitations",
        "1. **Simulator-bounded validity:** Post-transfer scores reflect `sim.base.Learner` transition equations (`Family A`, `novice` profile) rather than human learners.",
        "2. **Within-distribution task generalization:** Disjoint task IDs and science abstracts prevent item memorization, but held-out tasks share the same 4 operation types and 2 domains.",
        "3. **Coarse state representation:** The 8-feature discretized state omits fine-grained prompt semantics, which limits how far linear/tabular policies can outperform domain-informed heuristics.",
    ]

    report_name = "p1_generalization_audit.md" if version == "generalization_v1" else f"p1_{version}_audit.md"
    report_path = ROOT / "paper" / report_name
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {report_path}")


def main():
    global OUT_DIR, CFG_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="generalization_v2",
                    help="versioned benchmark folder name (default: generalization_v2)")
    ap.add_argument("--overwrite-historical", action="store_true",
                    help="allow overwriting historical generalization_v1 artifacts")
    args = ap.parse_args()
    if args.version == "generalization_v1" and not args.overwrite_historical:
        raise SystemExit("Refusing to overwrite historical generalization_v1; use a new --version or --overwrite-historical.")

    OUT_DIR = ROOT / "results" / args.version
    CFG_DIR = ROOT / "configs" / args.version
    BASE_TEMPLATE["data"]["task_split"] = f"configs/{args.version}/task_split.json"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_info = build_split(seed=2026, cluster_coding=(args.version != "generalization_v1"))
    split_path = CFG_DIR / "task_split.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8", newline="\n")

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
    write_audit_report(split_info, best_params, seed_df, paired_df, version=args.version)
    print("DONE! All generalization results, plots, and report generated.")


if __name__ == "__main__":
    main()
