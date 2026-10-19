"""Plot episode-weighted Hit@1 and Hit@5 across VLM sampling strides."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator


STRIDES = (1, 2, 4)
METHODS = {
    "vlm_only": {
        "label": "VLM only",
        "color": "#B64342",
        "marker": "o",
    },
    "telemetry_vlm": {
        "label": "Telemetry + VLM",
        "color": "#0F4D92",
        "marker": "s",
    },
}
METRICS = (
    ("trajectory_hit_at_1", "Hit@1"),
    ("trajectory_hit_at_5", "Hit@5"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("VL_implemenation/config.json"),
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "VL_implemenation/figures/vlm_stride_ablation"
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def apply_publication_style() -> None:
    """Apply the figures4papers compact analytic-plot conventions."""

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 15,
            "axes.linewidth": 2.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def summary_path(args: argparse.Namespace) -> Path:
    if args.summary is not None:
        return args.summary.expanduser().resolve()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    return (
        Path(config["output_root"]).expanduser().resolve()
        / "vlm_sampling_stride_ablation"
        / "seven_category_summary.json"
    )


def extract_values(
    summary: dict[str, Any],
    metric: str,
    method: str,
) -> np.ndarray:
    return np.asarray(
        [
            100.0
            * float(
                summary["episode_weighted_average"][str(stride)][
                    method
                ][metric]
            )
            for stride in STRIDES
        ],
        dtype=np.float64,
    )


def plot_panel(
    axis: plt.Axes,
    summary: dict[str, Any],
    metric: str,
    title: str,
) -> None:
    all_values = []
    for method, style in METHODS.items():
        values = extract_values(summary, metric, method)
        all_values.extend(values.tolist())
        axis.plot(
            STRIDES,
            values,
            color=style["color"],
            linewidth=2.8,
            marker=style["marker"],
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=style["label"],
            zorder=3,
        )
        for stride, value in zip(STRIDES, values):
            vertical_offset = (
                0.55 if method == "telemetry_vlm" else -0.7
            )
            axis.text(
                stride,
                value + vertical_offset,
                f"{value:.1f}",
                color=style["color"],
                fontsize=10,
                fontweight="bold",
                ha="center",
                va=(
                    "bottom"
                    if vertical_offset > 0
                    else "top"
                ),
            )

    low = min(all_values)
    high = max(all_values)
    margin = max(2.3, 0.25 * (high - low))
    axis.set_ylim(low - margin, high + margin)
    axis.set_xlim(0.65, 4.35)
    axis.set_xticks(STRIDES, [f"{stride} s" for stride in STRIDES])
    axis.set_xlabel("VLM sampling stride", fontweight="bold")
    axis.set_ylabel("Episode-weighted score (%)", fontweight="bold")
    axis.set_title(title, fontsize=17, fontweight="bold", pad=10)
    axis.yaxis.set_major_locator(MultipleLocator(2.0))
    axis.grid(
        axis="y",
        color="#CFCECE",
        linewidth=0.8,
        alpha=0.65,
        zorder=0,
    )
    axis.tick_params(axis="both", width=1.5, length=5)


def create_figure(
    summary: dict[str, Any],
    output: Path,
    *,
    dpi: int,
) -> list[Path]:
    apply_publication_style()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.8),
        gridspec_kw={"wspace": 0.30},
    )
    for axis, (metric, title) in zip(axes, METRICS):
        plot_panel(axis, summary, metric, title)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=13,
        handlelength=2.5,
        columnspacing=2.5,
    )
    figure.subplots_adjust(
        left=0.09,
        right=0.985,
        bottom=0.17,
        top=0.80,
        wspace=0.30,
    )

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("png", "pdf", "svg"):
        path = output.with_suffix(f".{extension}")
        figure.savefig(
            path,
            dpi=dpi if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
            facecolor="white",
        )
        paths.append(path)
    plt.close(figure)
    return paths


def main() -> None:
    args = parse_args()
    source = summary_path(args)
    summary = json.loads(source.read_text(encoding="utf-8"))
    paths = create_figure(summary, args.output, dpi=args.dpi)
    print(
        json.dumps(
            {
                "source": str(source),
                "outputs": [str(path) for path in paths],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
