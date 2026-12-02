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
    out_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Wrote {args.out}: train={len(split['train_base_ids'])} base "
        f"dev={len(split['dev_base_ids'])} base "
        f"test={len(split['test_base_ids'])} base | sha256={split['sha256'][:12]}"
    )


if __name__ == "__main__":
    main()
