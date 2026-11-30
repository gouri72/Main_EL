#!/usr/bin/env python3
"""Plot the committed LoRA training and scheduled development loss history."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("results/qwen3_06b_lora_v1/training/training_log.json"))
    parser.add_argument("--metadata", type=Path, default=Path("results/qwen3_06b_lora_v1/training/training_metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/qwen3_06b_lora_v1/audit_v2"))
    parser.add_argument("--force", action="store_true", help="replace only this script's derived loss figure")
    args = parser.parse_args()
    log_path = args.log if args.log.is_absolute() else ROOT / args.log
    meta_path = args.metadata if args.metadata.is_absolute() else ROOT / args.metadata
    out_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    png_path, svg_path = out_dir / "training_dev_loss.png", out_dir / "training_dev_loss.svg"
    if not args.force and (png_path.exists() or svg_path.exists()):
        parser.error(f"Refusing to overwrite existing figure(s) in {out_dir}; pass --force for derived figures only")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Plotting requires matplotlib; install it with `python -m pip install matplotlib`.") from exc

    history = json.loads(log_path.read_text(encoding="utf-8"))
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    # Trainer logs a final evaluation after loading the best checkpoint. Limit the
    # plotted validation curve to the scheduled checkpoint evaluations before the
    # final train metrics record so the restored best loss is not misplaced at step 531.
    boundary = next((i for i, row in enumerate(history) if "train_runtime" in row), len(history))
    scheduled = history[:boundary]
    train = [(int(row["step"]), float(row["loss"])) for row in scheduled if "step" in row and "loss" in row]
    dev = [(int(row["step"]), float(row["eval_loss"])) for row in scheduled if "step" in row and "eval_loss" in row]
    if not train or not dev:
        raise SystemExit("Training log needs stepwise loss and scheduled eval_loss entries.")
    best_step, best_loss = min(dev, key=lambda item: item[1])
    saved_adapter_loss = float(metadata["final_eval_metrics"]["eval_loss"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 13, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.dpi": 120,
                         "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    ax.plot([x for x, _ in train], [y for _, y in train], color="#52677d", marker="o",
            markersize=3.8, linewidth=1.7, label="Training loss (logged every 25 steps)")
    ax.plot([x for x, _ in dev], [y for _, y in dev], color="#d17b25", marker="s",
            markersize=5, linewidth=1.8, label="Development loss (scheduled evaluations)")
    ax.axvline(best_step, color="#24736a", linestyle="--", linewidth=1.1,
               label=f"Selected checkpoint: step {best_step}")
    ax.annotate(f"Best dev {best_loss:.4f}", xy=(best_step, best_loss),
                xytext=(12, 13), textcoords="offset points", color="#1e625b",
                arrowprops={"arrowstyle": "-", "color": "#1e625b", "lw": .8})
    ax.set_title("Qwen3-0.6B LoRA: training and development loss", loc="left", pad=14)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Loss")
    ax.grid(axis="y", color="#d9e0e6", linewidth=.7, alpha=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.text(.01, -.015,
             f"Saved adapter final evaluation (best checkpoint restored): {saved_adapter_loss:.4f}. "
             "The curve shows filtered pseudo-label loss, not hint correctness.",
             ha="left", va="top", fontsize=8.5, color="#52677d")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(json.dumps({"training_points": len(train), "scheduled_dev_points": len(dev),
                      "best_checkpoint_step": best_step, "best_dev_loss": best_loss,
                      "saved_adapter_eval_loss": saved_adapter_loss,
                      "png": str(png_path), "svg": str(svg_path)}, indent=2))


if __name__ == "__main__":
    main()
