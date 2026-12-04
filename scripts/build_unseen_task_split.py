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
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loader import load_tasks, session_pool, transfer_of, abstract_key, draw_session

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FNAME_RE = re.compile(r"assert\s+([A-Za-z_]\w*)\s*\(")


def _shingles(text, n=5):
    words = _TOKEN_RE.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def _coding_fn(task):
    tests = task.get("gold", {}).get("tests", "")
    m = _FNAME_RE.search(tests)
    if m:
        return m.group(1)
    m2 = _FNAME_RE.search(task.get("prompt", ""))
    return m2.group(1) if m2 else None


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


def build_split(tasks_path=ROOT / "data" / "tasks.jsonl", seed=2026, cluster_coding=False, coding_jaccard=0.50):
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

    if cluster_coding:
        coding_base = [t for t in base_tasks if t["domain"] == "coding"]
        by_fn = defaultdict(list)
        coding_sh = {}
        for t in coding_base:
            fn = _coding_fn(t)
            if fn:
                by_fn[fn].append(t["task_id"])
            coding_sh[t["task_id"]] = _shingles(t.get("prompt", ""), n=5)
        for tids in by_fn.values():
            for other in tids[1:]:
                uf.union(f"task:{tids[0]}", f"task:{other}")
        cids = sorted(coding_sh)
        for i, a in enumerate(cids):
            sa = coding_sh[a]
            if not sa:
                continue
            for b in cids[i + 1 :]:
                sb = coding_sh[b]
                if sb and len(sa & sb) / len(sa | sb) >= coding_jaccard:
                    uf.union(f"task:{a}", f"task:{b}")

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
        "protocol_version": "p1_generalization_v2" if cluster_coding else "p1_generalization_v1",
        "split_seed": seed,
        "ratios": {"train": 0.60, "dev": 0.20, "test": 0.20},
        "cluster_coding": bool(cluster_coding),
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
    ap.add_argument("--cluster-coding", action="store_true",
                    help="also group coding tasks sharing function names or >=0.50 prompt 5-gram Jaccard")
    ap.add_argument("--coding-jaccard", type=float, default=0.50)
    args = ap.parse_args()

    split = build_split(seed=args.seed, cluster_coding=args.cluster_coding, coding_jaccard=args.coding_jaccard)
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
