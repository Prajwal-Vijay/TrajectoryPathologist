"""Create publication-quality bar plots for the seven-category experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CATEGORIES = {
    "acquire_release": "Acquire / release",
    "transport_reposition": "Transport / reposition",
    "assembly_contact": "Assembly / contact",
    "articulated_mechanism": "Articulated mechanisms",
    "deformable_manipulation": "Deformable manipulation",
    "tool_material_operation": "Tool / material operations",
    "correction_failure_control": "Correction / failure / control",
}

METHODS = {
    "vlm_only": "VLM only",
    "telemetry_vlm": "Telemetry + VLM",
    "direct_vlm": "Direct VLM query",
    "fv_action": "FV-Action-style",
}

COLORS = {
    "vlm_only": "#3775BA",
    "telemetry_vlm": "#8BCF8B",
    "direct_vlm": "#E69F00",
    "fv_action": "#B64342",
}

HATCHES = {
    "vlm_only": "",
    "telemetry_vlm": "//",
    "direct_vlm": "..",
    "fv_action": "\\\\",
}

METRICS = (
    (
        "trajectory_hit_at_1",
        "Hit@1",
        ("vlm_only", "telemetry_vlm", "direct_vlm", "fv_action"),
    ),
    (
        "trajectory_hit_at_5",
        "Hit@5",
        ("vlm_only", "telemetry_vlm", "direct_vlm"),
    ),
    (
        "precision_at_5",
        "Precision@5",
        ("vlm_only", "telemetry_vlm", "direct_vlm"),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("VL_implemenation/config.json"),
        help="Pipeline config used to locate category evaluation results.",
    )
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        help="Override the directory containing per-category evaluation.json files.",
    )
    parser.add_argument(
        "--direct-vlm-root",
        type=Path,
        help=(
            "Override the corrected whole-video direct-VLM directory "
            "containing per-category evaluation.json files."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("VL_implemenation/figures/seven_category_comparison"),
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def apply_publication_style() -> None:
    """Apply the minimalist figures4papers typography and spine conventions."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 11,
            "axes.linewidth": 1.6,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def evaluation_root(args: argparse.Namespace) -> Path:
    if args.evaluation_root is not None:
        return args.evaluation_root.expanduser().resolve()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    return Path(config["output_root"]).expanduser().resolve() / "category_evaluation"


def direct_vlm_root(args: argparse.Namespace) -> Path:
    if args.direct_vlm_root is not None:
        return args.direct_vlm_root.expanduser().resolve()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    return (
        Path(config["output_root"]).expanduser().resolve()
        / "whole_video_category_localization_v2"
    )


def asymmetric_error(
    value: float,
    interval: list[float],
) -> np.ndarray:
    low, high = (100.0 * float(bound) for bound in interval)
    value_percent = 100.0 * value
    return np.asarray(
        [[max(0.0, value_percent - low)], [max(0.0, high - value_percent)]]
    )


def plot_metric(
    ax: plt.Axes,
    table: dict[str, Any],
    metric_name: str,
    title: str,
    methods: tuple[str, ...],
) -> None:
    x_positions = np.arange(len(methods), dtype=float)
    for position, method in zip(x_positions, methods):
        result = table[method]
        value = float(result[metric_name])
        interval = result["bootstrap_95ci"][metric_name]
        ax.bar(
            position,
            100.0 * value,
            width=0.66,
            color=COLORS[method],
            edgecolor="black",
            linewidth=1.2,
            hatch=HATCHES[method],
            yerr=asymmetric_error(value, interval),
            error_kw={"ecolor": "#272727", "elinewidth": 1.2, "capsize": 3},
            label=METHODS[method],
            zorder=3,
        )
        ax.text(
            position,
            min(107.0, 100.0 * float(interval[1]) + 2.0),
            f"{100.0 * value:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_xlim(-0.65, len(methods) - 0.35)
    ax.set_ylim(0.0, 110.0)
    ax.set_yticks(np.arange(0.0, 101.0, 20.0))
    ax.tick_params(axis="both", width=1.4, length=4)
    ax.grid(axis="y", color="#CFCECE", linewidth=0.7, alpha=0.6, zorder=0)


def plot_category(
    category: str,
    display_name: str,
    evaluation: dict[str, Any],
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    table = evaluation["table"]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.5, 4.2),
        sharey=True,
        gridspec_kw={"wspace": 0.18},
    )
    for ax, (metric_name, title, methods) in zip(axes, METRICS):
        plot_metric(ax, table, metric_name, title, methods)

    axes[0].set_ylabel("Performance (%)", fontsize=12, fontweight="bold")
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False)

    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=COLORS[method],
            edgecolor="black",
            linewidth=1.0,
            hatch=HATCHES[method],
        )
        for method in METHODS
    ]
    fig.legend(
        handles,
        list(METHODS.values()),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=4,
        fontsize=10,
        handlelength=1.8,
        columnspacing=1.6,
    )
    fig.suptitle(display_name, y=0.985, fontsize=15, fontweight="bold")
    fig.text(
        0.995,
        0.012,
        "Error bars: episode-bootstrap 95% CI",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#4D4D4D",
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.99,
        bottom=0.14,
        top=0.71,
        wspace=0.18,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / category
    paths = []
    for extension in ("png", "pdf", "svg"):
        path = base_path.with_suffix(f".{extension}")
        fig.savefig(
            path,
            dpi=dpi if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
        )
        paths.append(path)
    plt.close(fig)
    return paths


def main() -> None:
    args = parse_args()
    apply_publication_style()
    source_root = evaluation_root(args)
    direct_root = direct_vlm_root(args)
    output_dir = args.output_dir.expanduser().resolve()
    generated: dict[str, list[str]] = {}
    for category, display_name in CATEGORIES.items():
        source_path = source_root / category / "evaluation.json"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing category evaluation: {source_path}")
        evaluation = json.loads(source_path.read_text(encoding="utf-8"))
        direct_path = direct_root / category / "evaluation.json"
        if not direct_path.is_file():
            raise FileNotFoundError(
                f"Missing direct-VLM evaluation: {direct_path}"
            )
        direct_evaluation = json.loads(
            direct_path.read_text(encoding="utf-8")
        )
        evaluation["table"]["direct_vlm"] = direct_evaluation["metrics"]
        generated[category] = [
            str(path)
            for path in plot_category(
                category,
                display_name,
                evaluation,
                output_dir,
                args.dpi,
            )
        ]

    manifest = {
        "source_root": str(source_root),
        "direct_vlm_root": str(direct_root),
        "output_dir": str(output_dir),
        "figures": generated,
        "notes": [
            "Hit@1 includes all four methods.",
            "Hit@5 and Precision@5 include all methods that return five peaks.",
            "FV-Action-style returns one prediction, so duplicated @5 values are omitted.",
            "Direct VLM query is the corrected full-resolution whole-video Qwen v2 baseline.",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
