"""Soft-gate direct whole-video VLM points with category telemetry curves."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.events.metric_selector import (
    SurpriseFloodEvent,
    _centered_savgol_filter,
    _extract_surprise_flood_events,
    _rank_surprise_flood_events,
    smoothing_window_samples_for_seconds,
)

from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)
from VL_implemenation.prism_ablation import _score_rows
from VL_implemenation.sparse_coarse_to_fine import (
    write_json_atomic,
    write_npz_atomic,
)


DIRECT_METHOD = "direct_v2"
SOFT_GATE_METHOD = "direct_v2_telemetry_soft_gate"
SIGMA_SEC = 2.0
LAMBDA = 1.0
TELEMETRY_SMOOTHING_SEC = 0.5
RANK_WEIGHTS = np.asarray([5.0, 4.0, 3.0, 2.0, 1.0])


def gaussian_rank_curve(
    timestamps: np.ndarray,
    points: Sequence[float],
    *,
    sigma_sec: float = SIGMA_SEC,
) -> np.ndarray:
    """Construct the rank-weighted sum of full-support Gaussian bumps."""

    times = np.asarray(timestamps, dtype=np.float64)
    point_values = np.asarray(points, dtype=np.float64)
    if sigma_sec <= 0:
        raise ValueError("sigma_sec must be positive")
    if not len(point_values):
        return np.zeros_like(times)
    weights = RANK_WEIGHTS[: len(point_values)]
    offsets = times[:, None] - point_values[None, :]
    return np.sum(
        weights[None, :]
        * np.exp(-(offsets**2) / (2.0 * sigma_sec**2)),
        axis=1,
    )


def smooth_and_rescale_telemetry(
    timestamps: np.ndarray,
    scores: np.ndarray,
    *,
    smoothing_sec: float = TELEMETRY_SMOOTHING_SEC,
) -> tuple[np.ndarray, int]:
    """Smooth in physical time and min-max scale within the episode."""

    times = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if len(times) != len(values):
        raise ValueError("Telemetry timestamps and scores must have equal length")
    if not len(values):
        return values.copy(), 1
    window = smoothing_window_samples_for_seconds(
        times.tolist(),
        smoothing_sec,
    )
    smoothed = np.asarray(
        _centered_savgol_filter(values.tolist(), window_length=window),
        dtype=np.float64,
    )
    minimum = float(np.min(smoothed))
    span = float(np.max(smoothed) - minimum)
    if not np.isfinite(span) or span <= np.finfo(np.float64).eps:
        return np.zeros_like(smoothed), window
    return (smoothed - minimum) / span, window


def multiplicative_soft_gate(
    vlm_curve: np.ndarray,
    normalized_telemetry: np.ndarray,
    *,
    lambda_value: float = LAMBDA,
) -> np.ndarray:
    if len(vlm_curve) != len(normalized_telemetry):
        raise ValueError("VLM and telemetry curves must have equal length")
    return np.asarray(vlm_curve) * (
        1.0 + lambda_value * np.asarray(normalized_telemetry)
    )


def within_episode_timestep_auroc(
    timestamps: np.ndarray,
    scores: np.ndarray,
    ground_intervals: Sequence[dict[str, Any]],
) -> float | None:
    """Return P(score_inside > score_outside), with ties worth one half."""

    times = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if len(times) != len(values) or not len(values):
        return None
    finite = np.isfinite(times) & np.isfinite(values)
    times = times[finite]
    values = values[finite]
    inside = _inside_mask(times, ground_intervals)
    positive = values[inside]
    negative = values[~inside]
    if not len(positive) or not len(negative):
        return None
    ordered = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    index = 0
    while index < len(values):
        end = index + 1
        while (
            end < len(values)
            and values[ordered[end]] == values[ordered[index]]
        ):
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[ordered[index:end]] = average_rank
        index = end
    rank_sum = float(np.sum(ranks[inside]))
    mann_whitney = (
        rank_sum - len(positive) * (len(positive) + 1) / 2.0
    )
    return mann_whitney / (len(positive) * len(negative))


def top_fraction_lift(
    timestamps: np.ndarray,
    scores: np.ndarray,
    ground_intervals: Sequence[dict[str, Any]],
    *,
    fraction: float = 0.05,
) -> float | None:
    """Return top-fraction precision divided by episode occupancy."""

    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must lie in (0, 1]")
    times = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if len(times) != len(values) or not len(values):
        return None
    finite = np.isfinite(times) & np.isfinite(values)
    times = times[finite]
    values = values[finite]
    inside = _inside_mask(times, ground_intervals)
    occupancy = float(np.mean(inside)) if len(inside) else 0.0
    if occupancy <= 0.0:
        return None
    target_count = max(1, int(np.ceil(fraction * len(values))))
    order = np.argsort(-values, kind="mergesort")
    selected_inside = 0.0
    selected_count = 0
    index = 0
    while selected_count < target_count and index < len(order):
        end = index + 1
        while (
            end < len(order)
            and values[order[end]] == values[order[index]]
        ):
            end += 1
        group = order[index:end]
        take = min(target_count - selected_count, len(group))
        selected_inside += (
            take * float(np.mean(inside[group]))
            if len(group)
            else 0.0
        )
        selected_count += take
        index = end
    top_precision = selected_inside / target_count
    return top_precision / occupancy


def _inside_mask(
    timestamps: np.ndarray,
    ground_intervals: Sequence[dict[str, Any]],
) -> np.ndarray:
    inside = np.zeros(len(timestamps), dtype=bool)
    for interval in ground_intervals:
        inside |= (
            (timestamps >= float(interval["start_sec"]))
            & (timestamps < float(interval["end_sec"]))
        )
    return inside


def persistence_peaks(
    timestamps: np.ndarray,
    scores: np.ndarray,
    *,
    gamma: float,
    limit: int = 5,
) -> list[dict[str, float | int | bool | None]]:
    if len(timestamps) < 3 or not np.any(scores > 0):
        return []
    ranked = _rank_surprise_flood_events(
        _extract_surprise_flood_events(
            timestamps=np.asarray(timestamps, dtype=np.float64).tolist(),
            scores=np.asarray(scores, dtype=np.float64).tolist(),
            gamma=gamma,
        ),
        ranking="persistence",
    )
    return [
        _serialize_peak(event, rank)
        for rank, event in enumerate(ranked[:limit], start=1)
    ]


def evaluate_row(
    source: dict[str, Any],
    *,
    curve_path: Path,
    direct_result_path: Path,
    gamma: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not curve_path.is_file():
        raise FileNotFoundError(f"Missing telemetry curve: {curve_path}")
    if not direct_result_path.is_file():
        raise FileNotFoundError(f"Missing direct-v2 result: {direct_result_path}")
    with np.load(curve_path, allow_pickle=False) as cached:
        telemetry_times = np.asarray(
            cached["telemetry_timestamp_sec"], dtype=np.float64
        )
        telemetry_scores = np.asarray(
            cached["telemetry_group_mean"], dtype=np.float64
        )
    finite = np.isfinite(telemetry_times) & np.isfinite(telemetry_scores)
    telemetry_times = telemetry_times[finite]
    telemetry_scores = telemetry_scores[finite]
    direct = json.loads(direct_result_path.read_text(encoding="utf-8"))
    direct_points = [
        float(event["trajectory_midpoint_sec"])
        for event in direct.get("events", [])[:5]
        if "trajectory_midpoint_sec" in event
    ]
    direct_peaks = [
        {"rank": rank, "time_sec": point}
        for rank, point in enumerate(direct_points, start=1)
    ]
    if len(telemetry_times) >= 3:
        telemetry_normalized, smoothing_samples = (
            smooth_and_rescale_telemetry(
                telemetry_times,
                telemetry_scores,
            )
        )
    else:
        telemetry_normalized = np.zeros_like(telemetry_scores)
        smoothing_samples = 1
    if len(telemetry_times) >= 3 and direct_points:
        vlm_curve = gaussian_rank_curve(
            telemetry_times,
            direct_points,
        )
        fused_curve = multiplicative_soft_gate(
            vlm_curve,
            telemetry_normalized,
        )
        fused_peaks = persistence_peaks(
            telemetry_times,
            fused_curve,
            gamma=gamma,
        )
        status = "complete"
    else:
        vlm_curve = np.zeros_like(telemetry_scores)
        fused_curve = np.zeros_like(telemetry_scores)
        fused_peaks = []
        status = (
            "no_usable_telemetry"
            if len(telemetry_times) < 3
            else "no_direct_v2_points"
        )
    chosen_metrics = [
        str(name)
        for name in source.get("telemetry_metrics", [])
    ]
    if not chosen_metrics:
        chosen_metrics = [
            str(name)
            for name in source.get("requested_metric_availability", {})
            if name != "vlm_category_margin"
        ]
    availability = source.get("requested_metric_availability", {})
    actual_sources = [
        str(name)
        for name in source.get("method_source_metrics", {}).get(
            "telemetry_vlm", []
        )
        if name != "vlm_category_margin"
    ]
    unexpected_sources = sorted(set(actual_sources) - set(chosen_metrics))
    if unexpected_sources:
        raise ValueError(
            f"{source['category']}/{source['bundle_id']} telemetry curve "
            f"contains unconfigured metrics: {unexpected_sources}"
        )
    nearest_distances = [
        min(abs(float(peak["time_sec"]) - point) for point in direct_points)
        for peak in fused_peaks
    ]
    row = {
        "category": source["category"],
        "task_name": source["task_name"],
        "bundle_id": source["bundle_id"],
        "duration_sec": source["duration_sec"],
        "ground_intervals": source["ground_intervals"],
        "status": status,
        "telemetry_metrics": chosen_metrics,
        "available_telemetry_metrics": [
            name for name in chosen_metrics if availability.get(name, False)
        ],
        "actual_telemetry_source_metrics": actual_sources,
        "missing_telemetry_metrics": [
            name for name in chosen_metrics if not availability.get(name, False)
        ],
        "direct_result_parse_status": direct.get("parse_status"),
        "smoothing_window_sec": TELEMETRY_SMOOTHING_SEC,
        "smoothing_window_samples": smoothing_samples,
        "sigma_sec": SIGMA_SEC,
        "lambda": LAMBDA,
        "rank_weights": RANK_WEIGHTS.tolist(),
        "peaks": {
            DIRECT_METHOD: direct_peaks,
            SOFT_GATE_METHOD: fused_peaks,
        },
        "selected_peak_nearest_direct_point_sec": nearest_distances,
    }
    arrays = {
        "timestamp_sec": telemetry_times,
        "telemetry_raw": telemetry_scores,
        "telemetry_normalized": telemetry_normalized,
        "direct_point_sec": np.asarray(direct_points, dtype=np.float64),
        "vlm_curve": vlm_curve,
        "fused_curve": fused_curve,
        "selected_peak_sec": np.asarray(
            [peak["time_sec"] for peak in fused_peaks],
            dtype=np.float64,
        ),
        "selected_peak_persistence": np.asarray(
            [peak["persistence"] for peak in fused_peaks],
            dtype=np.float64,
        ),
    }
    row["per_episode_timestep_auroc"] = _curve_aurocs(
        row,
        arrays,
    )
    return row, arrays


def run_category(
    category: str,
    *,
    experiment: dict[str, Any],
    category_root: Path,
    direct_root: Path,
    diagnostic_root: Path,
    output_root: Path,
    limit: int | None,
    make_plots: bool,
    resume: bool,
) -> list[dict[str, Any]]:
    sources = [
        row
        for row in _read_jsonl(category_root / "ranked_peaks.jsonl")
        if row.get("ground_intervals")
    ]
    if limit is not None:
        sources = sources[:limit]
    telemetry_metrics = [
        str(name)
        for name in experiment["categories"][category]["telemetry_metrics"]
    ]
    output = []
    for index, source in enumerate(sources, start=1):
        source = {**source, "telemetry_metrics": telemetry_metrics}
        task_name = str(source["task_name"])
        bundle_id = str(source["bundle_id"])
        row_path = (
            output_root / category / "rows" / task_name / f"{bundle_id}.json"
        )
        curve_output_path = (
            output_root
            / category
            / "curves"
            / task_name
            / f"{bundle_id}.npz"
        )
        plot_path = (
            output_root
            / category
            / "diagnostics"
            / task_name
            / f"{bundle_id}.png"
        )
        if (
            resume
            and row_path.is_file()
            and curve_output_path.is_file()
            and (not make_plots or plot_path.is_file())
        ):
            row = json.loads(row_path.read_text(encoding="utf-8"))
            with np.load(curve_output_path, allow_pickle=False) as cached:
                arrays = {
                    name: np.asarray(cached[name])
                    for name in cached.files
                }
            if (
                row.get("status") == "no_direct_v2_points"
                and len(arrays["timestamp_sec"]) >= 3
            ):
                normalized, smoothing_samples = (
                    smooth_and_rescale_telemetry(
                        arrays["timestamp_sec"],
                        arrays["telemetry_raw"],
                    )
                )
                arrays["telemetry_normalized"] = normalized
                row["smoothing_window_samples"] = smoothing_samples
                write_npz_atomic(curve_output_path, **arrays)
            actual_sources = [
                str(name)
                for name in source.get("method_source_metrics", {}).get(
                    "telemetry_vlm", []
                )
                if name != "vlm_category_margin"
            ]
            unexpected_sources = sorted(
                set(actual_sources) - set(telemetry_metrics)
            )
            if unexpected_sources:
                raise ValueError(
                    f"{category}/{bundle_id} telemetry curve contains "
                    f"unconfigured metrics: {unexpected_sources}"
                )
            row["telemetry_metrics"] = telemetry_metrics
            row["actual_telemetry_source_metrics"] = actual_sources
            row["per_episode_timestep_auroc"] = _curve_aurocs(
                row,
                arrays,
            )
            write_json_atomic(row_path, row)
            output.append(row)
            continue
        curve_path = (
            diagnostic_root
            / category
            / "diagnostic_curves"
            / task_name
            / f"{bundle_id}.npz"
        )
        direct_path = (
            direct_root
            / category
            / "responses"
            / task_name
            / f"{bundle_id}.json"
        )
        row, arrays = evaluate_row(
            source,
            curve_path=curve_path,
            direct_result_path=direct_path,
            gamma=float(experiment["persistence"]["gamma"]),
        )
        write_json_atomic(row_path, row)
        write_npz_atomic(curve_output_path, **arrays)
        if make_plots:
            render_diagnostic(
                row,
                arrays=arrays,
                output_path=plot_path,
            )
        output.append(row)
        if index % 25 == 0 or index == len(sources):
            print(
                f"[{category}] soft gate {index}/{len(sources)}",
                flush=True,
            )
    return output


def render_diagnostic(
    row: dict[str, Any],
    *,
    arrays: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/pathologist_matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/pathologist_cache")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = arrays["timestamp_sec"]
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.8, 1.5, 2.2]},
    )
    axes[0].plot(
        times,
        arrays["vlm_curve"],
        color="#4c78a8",
        linewidth=1.4,
        label="V(t): ranked direct-VLM Gaussian bumps",
    )
    for rank, point in enumerate(arrays["direct_point_sec"], start=1):
        axes[0].axvline(
            point,
            color="#4c78a8",
            alpha=0.35,
            linestyle="--",
            linewidth=0.9,
        )
        axes[0].text(
            point,
            axes[0].get_ylim()[1] * 0.9,
            f"p{rank}",
            color="#4c78a8",
            ha="center",
            va="top",
            fontsize=8,
        )
    axes[1].plot(
        times,
        arrays["telemetry_normalized"],
        color="#f58518",
        linewidth=1.1,
        label="T̃(t): category telemetry, 0.5 s smooth + min-max",
    )
    axes[1].set_ylim(-0.04, 1.04)
    axes[2].plot(
        times,
        arrays["fused_curve"],
        color="#111111",
        linewidth=1.4,
        label="F(t) = V(t) · (1 + T̃(t))",
    )
    if len(arrays["selected_peak_sec"]):
        peak_heights = np.interp(
            arrays["selected_peak_sec"],
            times,
            arrays["fused_curve"],
        )
        axes[2].scatter(
            arrays["selected_peak_sec"],
            peak_heights,
            color="#e45756",
            marker="*",
            s=105,
            zorder=5,
            label="persistence-ranked peaks",
        )
        for rank, (point, height) in enumerate(
            zip(arrays["selected_peak_sec"], peak_heights),
            start=1,
        ):
            axes[2].annotate(
                str(rank),
                (point, height),
                xytext=(4, 5),
                textcoords="offset points",
                color="#e45756",
                fontsize=8,
            )
    for axis in axes:
        for interval_index, interval in enumerate(row["ground_intervals"]):
            axis.axvspan(
                float(interval["start_sec"]),
                float(interval["end_sec"]),
                color="#54a24b",
                alpha=0.18,
                label="ground truth" if interval_index == 0 else None,
            )
        axis.grid(alpha=0.2)
        axis.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("VLM curve")
    axes[1].set_ylabel("Telemetry [0,1]")
    axes[2].set_ylabel("Final fused curve")
    axes[2].set_xlabel("Trajectory time (s)")
    figure.suptitle(
        f"{row['category']} — {row['task_name']} / {row['bundle_id']}\n"
        "σ=2 s, λ=1, full Gaussian support, persistence ranking"
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def summarize(
    rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    methods = {
        method: _score_rows(rows, method_name=method)
        for method in (DIRECT_METHOD, SOFT_GATE_METHOD)
    }
    distances = [
        float(distance)
        for row in rows
        for distance in row["selected_peak_nearest_direct_point_sec"]
    ]
    return {
        "episode_query_count": len(rows),
        "task_count": len({row["task_name"] for row in rows}),
        "status_counts": _counts(row["status"] for row in rows),
        "within_episode_timestep_auroc": _summarize_aurocs(rows),
        "methods": methods,
        "paired_soft_gate_minus_direct": _task_clustered_bootstrap(
            rows,
            samples=samples,
            seed=seed,
        ),
        "selected_peak_distance_from_nearest_direct_point_sec": {
            "count": len(distances),
            "mean": float(np.mean(distances)) if distances else None,
            "median": float(np.median(distances)) if distances else None,
            "maximum": max(distances) if distances else None,
            "over_6_sec_count": sum(value > 6.0 for value in distances),
        },
    }


def _curve_aurocs(
    row: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> dict[str, float | None]:
    times = arrays["timestamp_sec"]
    intervals = row["ground_intervals"]
    return {
        "telemetry_ecod_raw": within_episode_timestep_auroc(
            times,
            arrays["telemetry_raw"],
            intervals,
        ),
        "telemetry_ecod_smoothed_0_5s": (
            within_episode_timestep_auroc(
                times,
                arrays["telemetry_normalized"],
                intervals,
            )
        ),
        "direct_vlm_gaussian": within_episode_timestep_auroc(
            times,
            arrays["vlm_curve"],
            intervals,
        ),
        "multiplicative_fused": within_episode_timestep_auroc(
            times,
            arrays["fused_curve"],
            intervals,
        ),
    }


def _summarize_aurocs(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, float | int | None]]:
    names = (
        "telemetry_ecod_raw",
        "telemetry_ecod_smoothed_0_5s",
        "direct_vlm_gaussian",
        "multiplicative_fused",
    )
    output = {}
    for name in names:
        values = [
            float(row["per_episode_timestep_auroc"][name])
            for row in rows
            if row.get("per_episode_timestep_auroc", {}).get(name)
            is not None
        ]
        output[name] = {
            "valid_episode_count": len(values),
            "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "below_0_5_count": sum(value < 0.5 for value in values),
            "below_0_5_rate": (
                sum(value < 0.5 for value in values) / len(values)
                if values
                else None
            ),
        }
    return output


def _task_clustered_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    metric_names = ("trajectory_hit_at_1", "trajectory_hit_at_5")
    direct = _score_rows(rows, method_name=DIRECT_METHOD)
    fused = _score_rows(rows, method_name=SOFT_GATE_METHOD)
    output = {
        name: {
            "difference": fused[name] - direct[name],
            "bootstrap_95ci": [],
            "two_sided_p": None,
        }
        for name in metric_names
    }
    if not rows or samples <= 0:
        return output
    task_episodes: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        task_episodes[str(row["task_name"])][str(row["bundle_id"])].append(
            row
        )
    tasks = list(task_episodes)
    rng = np.random.default_rng(seed)
    distributions = {name: [] for name in metric_names}
    for _ in range(samples):
        sampled_rows = []
        for task_index in rng.integers(0, len(tasks), len(tasks)):
            episodes = list(task_episodes[tasks[task_index]].values())
            for episode_index in rng.integers(
                0, len(episodes), len(episodes)
            ):
                sampled_rows.extend(episodes[episode_index])
        direct_sample = _score_rows(
            sampled_rows, method_name=DIRECT_METHOD
        )
        fused_sample = _score_rows(
            sampled_rows, method_name=SOFT_GATE_METHOD
        )
        for name in metric_names:
            distributions[name].append(
                fused_sample[name] - direct_sample[name]
            )
    for name, values in distributions.items():
        output[name]["bootstrap_95ci"] = [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]
        nonpositive = sum(value <= 0 for value in values) / len(values)
        nonnegative = sum(value >= 0 for value in values) / len(values)
        output[name]["two_sided_p"] = min(
            1.0, 2.0 * min(nonpositive, nonnegative)
        )
    return output


def _serialize_peak(
    event: SurpriseFloodEvent,
    rank: int,
) -> dict[str, float | int | bool | None]:
    return {
        "rank": rank,
        "time_sec": float(event.peak_sec),
        "persistence": float(event.persistence),
        "peak_score": float(event.peak_score),
        "base_score": float(event.base_score),
        "is_global_peak": bool(event.is_global_peak),
    }


def _counts(values: Sequence[str] | Any) -> dict[str, int]:
    output: dict[str, int] = {}
    for value in values:
        output[str(value)] = output.get(str(value), 0) + 1
    return output


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("VL_implemenation/config.json"),
    )
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
    )
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    base = Path(config["output_root"]).expanduser().resolve()
    category_root = base / "category_evaluation"
    direct_root = base / "whole_video_category_localization_v2"
    diagnostic_root = base / "dense_fixed_width_comparison"
    output_root = base / "direct_v2_telemetry_soft_gate"
    by_category = {}
    for category_index, category in enumerate(categories):
        rows = run_category(
            category,
            experiment=experiment,
            category_root=category_root / category,
            direct_root=direct_root,
            diagnostic_root=diagnostic_root,
            output_root=output_root,
            limit=args.limit,
            make_plots=not args.no_plots,
            resume=args.resume,
        )
        by_category[category] = rows
        category_summary = summarize(
            rows,
            samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]) + category_index,
        )
        category_summary["telemetry_metrics"] = list(
            experiment["categories"][category]["telemetry_metrics"]
        )
        write_json_atomic(
            output_root / category / "evaluation.json",
            category_summary,
        )
        direct = category_summary["methods"][DIRECT_METHOD]
        fused = category_summary["methods"][SOFT_GATE_METHOD]
        print(
            f"RESULT {category}: "
            f"direct H1/H5={direct['trajectory_hit_at_1']:.3f}/"
            f"{direct['trajectory_hit_at_5']:.3f}; "
            f"soft H1/H5={fused['trajectory_hit_at_1']:.3f}/"
            f"{fused['trajectory_hit_at_5']:.3f}",
            flush=True,
        )
    all_rows = [
        row for category in categories for row in by_category[category]
    ]
    summary = {
        "protocol": {
            "direct_point_source": "cached whole-video Qwen direct_v2",
            "rank_weights": RANK_WEIGHTS.tolist(),
            "sigma_sec": SIGMA_SEC,
            "gaussian_support": "full",
            "telemetry_smoothing_sec": TELEMETRY_SMOOTHING_SEC,
            "telemetry_rescaling": "episode min-max to [0,1]",
            "lambda": LAMBDA,
            "fusion": "V(t) * (1 + lambda * normalized_telemetry(t))",
            "selector": "top five local maxima ranked by persistence",
            "telemetry_metrics": {
                category: list(
                    experiment["categories"][category]["telemetry_metrics"]
                )
                for category in categories
            },
        },
        "categories": {
            category: json.loads(
                (output_root / category / "evaluation.json").read_text(
                    encoding="utf-8"
                )
            )
            for category in categories
        },
        "overall": summarize(
            all_rows,
            samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]),
        ),
    }
    write_json_atomic(output_root / "summary.json", summary)


if __name__ == "__main__":
    main()
