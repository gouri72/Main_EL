#!/usr/bin/env python3
"""Create a dependency-free SVG for the gold-hidden P4 science comparison."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/qwen3_06b_lora_v1/independent_v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = args.results if args.results.is_absolute() else ROOT / args.results
    score = json.loads((results / "independent_scores.json").read_text(encoding="utf-8"))
    challenge = [json.loads(line) for line in (results / "challenge.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = {json.loads(line)["task_id"]: json.loads(line) for line in (ROOT / "data/tasks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    science = [row for row in challenge if row["domain"] == "science"]
    labels = Counter(tasks[row["task_id"]]["gold"]["label"].upper() for row in science)
    baseline = max(labels.values()) / len(science)
    series = [
        ("Base", score["summary"]["science"]["base"]["accuracy"], "#3973ac"),
        ("LoRA", score["summary"]["science"]["lora"]["accuracy"], "#6a9f58"),
        (f"Majority label\n({max(labels, key=labels.get)})", baseline, "#8b8b8b"),
    ]
    output = args.output or results / "figures/independent_science_accuracy.svg"
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    width, height = 900, 510
    left, top, plot_w, plot_h = 100, 100, 700, 290
    max_y = 0.60
    bar_w, gap = 125, 92
    start_x = left + 72
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202733}.title{font-size:25px;font-weight:700}.sub{font-size:15px;fill:#4b5563}.axis{font-size:14px;fill:#4b5563}.value{font-size:17px;font-weight:700}.label{font-size:16px;font-weight:600}.note{font-size:14px;fill:#374151}</style>',
        '<text x="450" y="42" text-anchor="middle" class="title">Gold-hidden science classification</text>',
        '<text x="450" y="69" text-anchor="middle" class="sub">23 prompts; identical predicted labels for Base and LoRA</text>',
    ]
    for tick in (0, 0.2, 0.4, 0.6):
        y = top + plot_h - tick / max_y * plot_h
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#d9dee7" stroke-width="1"/>')
        parts.append(f'<text x="{left-14}" y="{y+5:.1f}" text-anchor="end" class="axis">{tick:.0%}</text>')
    for i, (label, value, color) in enumerate(series):
        x = start_x + i * (bar_w + gap)
        bar_h = value / max_y * plot_h
        y = top + plot_h - bar_h
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" rx="5" fill="{color}"/>')
        parts.append(f'<text x="{x+bar_w/2}" y="{y-12:.1f}" text-anchor="middle" class="value">{value:.1%}</text>')
        line_labels = label.splitlines()
        if len(line_labels) == 1:
            parts.append(f'<text x="{x+bar_w/2}" y="{top+plot_h+29}" text-anchor="middle" class="label">{line_labels[0]}</text>')
        else:
            parts.append(f'<text x="{x+bar_w/2}" y="{top+plot_h+24}" text-anchor="middle" class="label">{line_labels[0]}<tspan x="{x+bar_w/2}" dy="19">{line_labels[1]}</tspan></text>')
    parts += [
        '<text x="450" y="460" text-anchor="middle" class="note">Both models predicted SUPPORT for all 23 prompts. Always-CONTRADICT baseline: 12/23.</text>',
        '<text x="450" y="484" text-anchor="middle" class="note">This selected small benchmark does not establish equivalence or a LoRA benefit.</text>',
        '</svg>',
    ]
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
