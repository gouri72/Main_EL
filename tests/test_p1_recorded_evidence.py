"""Verify P1 recorded seed summaries against archived original episode rows.

This checks the arithmetic of committed historical evidence, not a fresh rerun
under a changed policy implementation.
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("tabular_q", "linear_q", "rule_adaptive", "always_none", "fixed_human_first")


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(row for row in stream if not row.startswith("#")))


def test_archived_unseen_task_seed_statistics_match_original_episode_rows():
    summary = records(ROOT / "results/generalization_v1/seed_summary.csv")
    assert len(summary) == 50
    by_key = {(r["policy"], int(r["seed"])): r for r in summary}
    assert len(by_key) == len(summary)
    assert set(p for p, _ in by_key) == set(RUNS)
    for policy in RUNS:
        path = ROOT / "results/generalization_v1" / policy / "episodes.csv"
        groups = defaultdict(list)
        for row in records(path):
            groups[(int(row["seed"]), row["phase"])].append(row)
        assert set(groups) == {(seed, phase) for seed in range(10)
                               for phase in ("train", "eval")}
        for seed in range(10):
            training = groups[(seed, "train")]
            evaluation = groups[(seed, "eval")]
            assert len(training) == 600
            assert len(evaluation) == 100
            recorded = by_key[(policy, seed)]
            train_last = sorted(training, key=lambda r: int(r["episode"]))[-100:]
            for rows, prefix in ((train_last, "train"), (evaluation, "eval")):
                for col, source in (("reward", "total_reward"),
                                    ("post_transfer", "post_transfer"),
                                    ("transfer_gain", "transfer_gain")):
                    values = [float(r[source]) for r in rows if r[source] != ""]
                    assert values
                    actual = mean(values)
                    assert abs(actual - float(recorded[f"{prefix}_{col}"])) < 0.00011, (
                        policy, seed, prefix, col, actual, recorded[f"{prefix}_{col}"]
                    )
            assert abs(mean(float(r["assist_spent"]) for r in evaluation)
                       - float(recorded["eval_assist_spent"])) < 0.00011
