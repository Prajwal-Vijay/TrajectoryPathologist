"""Evaluate frozen dense peaks with fixed-width intervals and plot diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.events.metric_selector import _centered_savgol_filter
from pathologist.metrics import CachedVLMYesNoMetric, ECODSurpriseScorer, MetricEngine
from pathologist.schemas.metrics import MetricProfile

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import (
    VLM_METRIC_NAME,
    _cached_camera_refs,
    _metric_computers,
    _method_configs,
    _read_jsonl,
    _write_json_atomic,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)
from VL_implemenation.fv_action_paper_baseline import (
    fixed_width_interval,
    result_paths,
    temporal_iou,
    write_npz_atomic,
)


METHODS = ("vlm_only", "telemetry_vlm", "fv_action_paper")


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
    parser.add_argument("--width-sec", type=float, default=20.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def _peak_interval(
    peak_sec: float,
    *,
    width_sec: float,
    duration_sec: float,
) -> dict[str, float]:
    start_sec, end_sec = fixed_width_interval(
        peak_sec,
        width_sec=width_sec,
        duration_sec=duration_sec,
    )
    return {
        "peak_sec": float(peak_sec),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "width_sec": end_sec - start_sec,
    }


def build_fixed_width_rows(
    *,
    ranked_rows: Sequence[dict[str, Any]],
    episodes: Sequence[Episode],
    category: str,
    width_sec: float,
    paper_root: Path,
) -> list[dict[str, Any]]:
    """Convert frozen rank-1 points into equal fixed-width intervals."""
    episode_lookup = {
        (episode.task_name, episode.bundle_id): episode for episode in episodes
    }
    output = []
    for frozen in ranked_rows:
        ground_intervals = frozen.get("ground_intervals", [])
        if not ground_intervals:
            continue
        key = (str(frozen["task_name"]), str(frozen["bundle_id"]))
        episode = episode_lookup.get(key)
        if episode is None:
            continue
        methods: dict[str, Any] = {}
        for method in ("vlm_only", "telemetry_vlm"):
            peaks = frozen.get("peaks", {}).get(method, [])
            methods[method] = (
                _peak_interval(
                    float(peaks[0]["time_sec"]),
                    width_sec=width_sec,
                    duration_sec=float(episode.duration_sec),
                )
                if peaks
                else None
            )
        paper_path, _ = result_paths(
            paper_root / category,
            episode,
            "predictions",
        )
        if paper_path.is_file():
            with np.load(paper_path, allow_pickle=False) as cached:
                paper_peak = float(cached["prediction_sec"])
            methods["fv_action_paper"] = _peak_interval(
                paper_peak,
                width_sec=width_sec,
                duration_sec=float(episode.duration_sec),
            )
        else:
            methods["fv_action_paper"] = None
        output.append(
            {
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": float(episode.duration_sec),
                "ground_intervals": ground_intervals,
                "methods": methods,
            }
        )
    return output


def _point_hit(
    point_sec: float,
    intervals: Sequence[tuple[float, float]],
) -> bool:
    return any(start <= point_sec < end for start, end in intervals)


def score_fixed_width_rows(
    rows: Sequence[dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    ious = []
    point_hits = []
    available = 0
    for row in rows:
        intervals = [
            (float(item["start_sec"]), float(item["end_sec"]))
            for item in row["ground_intervals"]
            if float(item["end_sec"]) > float(item["start_sec"])
        ]
        prediction = row["methods"].get(method)
        if prediction is None or not intervals:
            ious.append(0.0)
            point_hits.append(False)
            continue
        available += 1
        predicted = (
            float(prediction["start_sec"]),
            float(prediction["end_sec"]),
        )
        ious.append(
            max(temporal_iou(predicted, target) for target in intervals)
        )
        point_hits.append(_point_hit(float(prediction["peak_sec"]), intervals))
    return {
        "trajectory_count": len(rows),
        "prediction_available_count": available,
        "r1_tiou_0.3": _threshold_rate(ious, 0.3),
        "r1_tiou_0.5": _threshold_rate(ious, 0.5),
        "r1_tiou_0.7": _threshold_rate(ious, 0.7),
        "miou": float(np.mean(ious)) if ious else None,
        "point_hit_at_1": float(np.mean(point_hits)) if point_hits else None,
    }


def _threshold_rate(values: Sequence[float], threshold: float) -> float | None:
    if not values:
        return None
    return sum(value >= threshold for value in values) / len(values)


def _bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    method: str,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    if not rows or samples <= 0:
        return {}
    names = (
        "r1_tiou_0.3",
        "r1_tiou_0.5",
        "r1_tiou_0.7",
        "miou",
        "point_hit_at_1",
    )
    values = {name: [] for name in names}
    generator = np.random.default_rng(seed)
    for _ in range(samples):
        selected = generator.integers(0, len(rows), size=len(rows))
        score = score_fixed_width_rows(
            [rows[index] for index in selected],
            method=method,
        )
        for name in names:
            if score[name] is not None:
                values[name].append(float(score[name]))
    return {
        name: [
            float(np.percentile(distribution, 2.5)),
            float(np.percentile(distribution, 97.5)),
        ]
        for name, distribution in values.items()
        if distribution
    }


def _paired_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    left: str,
    right: str,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    if not rows or samples <= 0:
        return {}
    names = (
        "r1_tiou_0.3",
        "r1_tiou_0.5",
        "r1_tiou_0.7",
        "miou",
        "point_hit_at_1",
    )
    observed_left = score_fixed_width_rows(rows, method=left)
    observed_right = score_fixed_width_rows(rows, method=right)
    distributions = {name: [] for name in names}
    generator = np.random.default_rng(seed)
    for _ in range(samples):
        selected = generator.integers(0, len(rows), size=len(rows))
        sampled = [rows[index] for index in selected]
        left_score = score_fixed_width_rows(sampled, method=left)
        right_score = score_fixed_width_rows(sampled, method=right)
        for name in names:
            distributions[name].append(
                float(left_score[name]) - float(right_score[name])
            )
    return {
        name: {
            "difference": float(observed_left[name])
            - float(observed_right[name]),
            "bootstrap_95ci": [
                float(np.percentile(distributions[name], 2.5)),
                float(np.percentile(distributions[name], 97.5)),
            ],
        }
        for name in names
    }


def evaluate_category(
    *,
    category: str,
    rows: Sequence[dict[str, Any]],
    width_sec: float,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    table = {}
    for index, method in enumerate(METHODS):
        metrics = score_fixed_width_rows(rows, method=method)
        metrics["bootstrap_95ci"] = _bootstrap(
            rows,
            method=method,
            samples=bootstrap_samples,
            seed=seed + index,
        )
        table[method] = metrics
    return {
        "protocol": {
            "category": category,
            "population": "category-positive episodes",
            "rank": 1,
            "width_sec": width_sec,
            "output_rule": (
                "Fixed-width interval centered on the frozen rank-1 point and "
                "clipped to trajectory boundaries"
            ),
            "bootstrap_episode_resamples": bootstrap_samples,
            "seed": seed,
        },
        "event_episode_count": len(rows),
        "table": table,
        "paired_difference": {
            "telemetry_vlm_minus_fv_action_paper": _paired_bootstrap(
                rows,
                left="telemetry_vlm",
                right="fv_action_paper",
                samples=bootstrap_samples,
                seed=seed + 100,
            ),
            "telemetry_vlm_minus_vlm_only": _paired_bootstrap(
                rows,
                left="telemetry_vlm",
                right="vlm_only",
                samples=bootstrap_samples,
                seed=seed + 101,
            ),
        },
    }


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "category",
            "task_name",
            "bundle_id",
            "method",
            "peak_sec",
            "start_sec",
            "end_sec",
            "best_tiou",
            "point_hit_at_1",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            targets = [
                (float(item["start_sec"]), float(item["end_sec"]))
                for item in row["ground_intervals"]
            ]
            for method in METHODS:
                prediction = row["methods"].get(method)
                if prediction is None:
                    continue
                predicted = (
                    float(prediction["start_sec"]),
                    float(prediction["end_sec"]),
                )
                writer.writerow(
                    {
                        "category": row["category"],
                        "task_name": row["task_name"],
                        "bundle_id": row["bundle_id"],
                        "method": method,
                        "peak_sec": prediction["peak_sec"],
                        "start_sec": prediction["start_sec"],
                        "end_sec": prediction["end_sec"],
                        "best_tiou": max(
                            (
                                temporal_iou(predicted, target)
                                for target in targets
                            ),
                            default=0.0,
                        ),
                        "point_hit_at_1": _point_hit(
                            float(prediction["peak_sec"]),
                            targets,
                        ),
                    }
                )
    temporary.replace(path)


def _curve_paths(
    output_root: Path,
    episode: Episode,
) -> tuple[Path, Path]:
    directory = output_root / "diagnostic_curves" / episode.task_name
    return (
        directory / f"{episode.bundle_id}.npz",
        output_root
        / "diagnostics"
        / episode.task_name
        / f"{episode.bundle_id}.png",
    )


def _telemetry_group_curve(
    aggregate: Any,
) -> tuple[np.ndarray, np.ndarray]:
    if aggregate is None or not aggregate.samples:
        return np.asarray([]), np.asarray([])
    metadata = aggregate.metadata
    branch_arrays = []
    for key in (
        "group_left_tail_scores",
        "group_right_tail_scores",
        "group_skew_tail_scores",
    ):
        groups = metadata.get(key, {})
        if isinstance(groups, dict) and "telemetry" in groups:
            branch_arrays.append(
                np.asarray(groups["telemetry"], dtype=np.float64)
            )
    if not branch_arrays:
        return np.asarray([]), np.asarray([])
    times = np.asarray(
        [float(sample.timestamp_sec) for sample in aggregate.samples],
        dtype=np.float64,
    )
    return times, np.max(np.stack(branch_arrays), axis=0)


def build_diagnostic_curves(
    *,
    category: str,
    episodes: Sequence[Episode],
    rows: Sequence[dict[str, Any]],
    experiment: dict[str, Any],
    frame_cache_root: Path,
    vlm_cache_root: Path,
    output_root: Path,
    robot_downsample_hz: float,
    resume: bool,
) -> None:
    """Rebuild CPU telemetry group curves and cache all plotted evidence."""
    telemetry_names = [
        str(name)
        for name in experiment["categories"][category]["telemetry_metrics"]
    ]
    metric_computers = _metric_computers(telemetry_names)
    metric_computers.append(CachedVLMYesNoMetric(VLM_METRIC_NAME))
    base_config = {
        "metrics": {
            "action_discontinuity": {"ignored_dimensions": []},
            "visual_flow": dict(experiment["visual_flow"]),
        },
        "surprise": {"enabled": False},
        "vlm_yesno": {
            "cache_root": str(vlm_cache_root),
            "category": category,
            "metric_name": VLM_METRIC_NAME,
        },
    }
    engine = MetricEngine(metrics=metric_computers, config=base_config)
    method_config = _method_configs(
        telemetry_names,
        experiment=experiment,
    )["telemetry_vlm"]
    smoothing_window = int(
        method_config["selector"]["surprise_flood"]["smoothing_window"]
    )
    row_lookup = {str(row["bundle_id"]): row for row in rows}
    adapter = ABC130KBundleAdapter()
    needs_visual = "visual_flow" in telemetry_names
    for index, episode in enumerate(episodes, start=1):
        row = row_lookup.get(episode.bundle_id)
        if row is None:
            continue
        curve_path, figure_path = _curve_paths(output_root, episode)
        if resume and curve_path.is_file() and figure_path.is_file():
            continue
        bundle = adapter.load(
            episode.episode_path,
            episode.annotation_path,
            extract_frames=False,
            robot_downsample_hz=robot_downsample_hz,
        )
        if needs_visual:
            bundle.camera_frames = _cached_camera_refs(
                episode,
                frame_cache_root=frame_cache_root,
                frame_rate=float(experiment["scan"]["frame_rate"]),
            )
        base_profile = engine.compute(bundle)
        profile = ECODSurpriseScorer(config=method_config).append_to_profile(
            MetricProfile(
                bundle_id=base_profile.bundle_id,
                metrics=list(base_profile.metrics),
                global_events=list(base_profile.global_events),
                metadata=dict(base_profile.metadata),
            )
        )
        aggregate = next(
            (
                metric
                for metric in profile.metrics
                if metric.name == "ecod_aggregate_score"
            ),
            None,
        )
        telemetry_times, telemetry_mean = _telemetry_group_curve(aggregate)
        telemetry_smooth = (
            np.asarray(
                _centered_savgol_filter(
                    telemetry_mean.tolist(),
                    smoothing_window,
                ),
                dtype=np.float64,
            )
            if len(telemetry_mean)
            else np.asarray([])
        )
        vlm_path = (
            vlm_cache_root
            / episode.task_name
            / f"{episode.bundle_id}.npz"
        )
        with np.load(vlm_path, allow_pickle=False) as cached:
            vlm_times = np.asarray(cached["center_sec"], dtype=np.float64)
            margins = np.asarray(cached["margin"], dtype=np.float64)
        vlm_p_yes = 1.0 / (1.0 + np.exp(-np.clip(margins, -60.0, 60.0)))
        write_npz_atomic(
            curve_path,
            vlm_center_sec=vlm_times,
            vlm_margin=margins,
            vlm_p_yes=vlm_p_yes,
            telemetry_timestamp_sec=telemetry_times,
            telemetry_group_mean=telemetry_mean,
            telemetry_group_mean_smoothed=telemetry_smooth,
        )
        render_diagnostic(
            row=row,
            curve_path=curve_path,
            output_path=figure_path,
        )
        print(
            f"[{category}] diagnostic {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}",
            flush=True,
        )


def render_diagnostic(
    *,
    row: dict[str, Any],
    curve_path: Path,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(curve_path, allow_pickle=False) as cached:
        vlm_times = np.asarray(cached["vlm_center_sec"], dtype=np.float64)
        vlm_p_yes = np.asarray(cached["vlm_p_yes"], dtype=np.float64)
        telemetry_times = np.asarray(
            cached["telemetry_timestamp_sec"], dtype=np.float64
        )
        telemetry_mean = np.asarray(
            cached["telemetry_group_mean"], dtype=np.float64
        )
        telemetry_smooth = np.asarray(
            cached["telemetry_group_mean_smoothed"], dtype=np.float64
        )
    fusion = row["methods"]["telemetry_vlm"]
    paper = row["methods"].get("fv_action_paper")
    fusion_peak = float(fusion["peak_sec"])
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(14, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 2, 1.7]},
    )
    axes[0].plot(vlm_times, vlm_p_yes, color="#4c78a8", linewidth=1.3)
    axes[0].axvline(
        fusion_peak,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="dense fusion rank-1 peak",
    )
    axes[0].set_ylabel("Dense VLM P(Yes)")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8)

    if len(telemetry_times):
        axes[1].plot(
            telemetry_times,
            telemetry_mean,
            color="#f28e2b",
            alpha=0.25,
            linewidth=0.8,
            label="telemetry group mean (raw)",
        )
        axes[1].plot(
            telemetry_times,
            telemetry_smooth,
            color="#f28e2b",
            linewidth=1.4,
            label="telemetry group mean (smoothed)",
        )
    axes[1].axvline(
        fusion_peak,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )
    axes[1].set_ylabel("Telemetry ECOD mean")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].axvspan(
        float(fusion["start_sec"]),
        float(fusion["end_sec"]),
        ymin=0.05,
        ymax=0.28,
        color="#4c78a8",
        alpha=0.65,
    )
    axes[2].text(
        float(fusion["peak_sec"]),
        0.12,
        "dense VLM+telemetry",
        ha="center",
        va="center",
        fontsize=8,
    )
    if paper is not None:
        axes[2].axvspan(
            float(paper["start_sec"]),
            float(paper["end_sec"]),
            ymin=0.34,
            ymax=0.57,
            color="#e45756",
            alpha=0.55,
        )
        axes[2].text(
            float(paper["peak_sec"]),
            0.41,
            "FV-Action paper",
            ha="center",
            va="center",
            fontsize=8,
        )
    for index, ground in enumerate(row["ground_intervals"]):
        start = float(ground["start_sec"])
        end = float(ground["end_sec"])
        lane = index % 2
        low = 0.64 + 0.17 * lane
        axes[2].axvspan(
            start,
            end,
            ymin=low,
            ymax=min(low + 0.13, 0.98),
            color="#59a14f",
            alpha=0.65,
        )
        axes[2].text(
            (start + end) / 2.0,
            low + 0.015,
            str(ground.get("normalized_label", "")),
            ha="center",
            va="bottom",
            fontsize=7,
            clip_on=True,
        )
    axes[2].set_yticks([0.16, 0.45, 0.76])
    axes[2].set_yticklabels(["dense fusion", "paper", "ground truth"])
    axes[2].set_xlabel("Trajectory time (s)")
    axes[2].set_ylim(0, 1)
    axes[2].grid(axis="x", alpha=0.2)
    fusion_iou = _row_iou(row, "telemetry_vlm")
    paper_iou = _row_iou(row, "fv_action_paper")
    figure.suptitle(
        f"{row['category']} | {row['task_name']} | {row['bundle_id']} | "
        f"dense tIoU={fusion_iou:.3f}, paper tIoU={paper_iou:.3f}",
        fontsize=9,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _row_iou(row: dict[str, Any], method: str) -> float:
    prediction = row["methods"].get(method)
    if prediction is None:
        return 0.0
    predicted = (
        float(prediction["start_sec"]),
        float(prediction["end_sec"]),
    )
    return max(
        (
            temporal_iou(
                predicted,
                (float(item["start_sec"]), float(item["end_sec"])),
            )
            for item in row["ground_intervals"]
        ),
        default=0.0,
    )


def _macro_summary(
    summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    names = (
        "r1_tiou_0.3",
        "r1_tiou_0.5",
        "r1_tiou_0.7",
        "miou",
        "point_hit_at_1",
    )
    macro = {
        method: {
            name: float(
                np.mean(
                    [summary["table"][method][name] for summary in summaries]
                )
            )
            for name in names
        }
        for method in METHODS
    }
    totals = {
        method: {name: 0.0 for name in names} for method in METHODS
    }
    total_episodes = sum(
        int(summary["event_episode_count"]) for summary in summaries
    )
    for summary in summaries:
        count = int(summary["event_episode_count"])
        for method in METHODS:
            for name in names:
                totals[method][name] += (
                    float(summary["table"][method][name]) * count
                )
    weighted = {
        method: {
            name: totals[method][name] / total_episodes
            for name in names
        }
        for method in METHODS
    }
    return {
        "protocol": {
            "category_count": len(summaries),
            "episode_count": total_episodes,
            "macro": "Each category receives equal weight",
            "episode_weighted": "Each category metric is weighted by its episode count",
        },
        "macro_average": macro,
        "episode_weighted_average": weighted,
        "categories": {
            summary["protocol"]["category"]: summary
            for summary in summaries
        },
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    episodes = discover_episodes(base["data_root"])
    external_output = Path(base["output_root"]).expanduser().resolve()
    evaluation_root = external_output / "category_evaluation"
    paper_root = external_output / "fv_action_paper_baseline_by_category"
    output_root = external_output / "dense_fixed_width_comparison"
    summaries = []
    for category_index, category in enumerate(categories):
        ranked_rows = _read_jsonl(
            evaluation_root / category / "ranked_peaks.jsonl"
        )
        category_episode_ids = {
            str(row["bundle_id"])
            for row in ranked_rows
            if row.get("ground_intervals")
        }
        category_episodes = [
            episode
            for episode in episodes
            if episode.bundle_id in category_episode_ids
        ]
        if args.limit is not None:
            category_episodes = category_episodes[: args.limit]
            allowed = {episode.bundle_id for episode in category_episodes}
            ranked_rows = [
                row
                for row in ranked_rows
                if str(row["bundle_id"]) in allowed
            ]
        category_root = output_root / category
        rows = build_fixed_width_rows(
            ranked_rows=ranked_rows,
            episodes=category_episodes,
            category=category,
            width_sec=args.width_sec,
            paper_root=paper_root,
        )
        summary = evaluate_category(
            category=category,
            rows=rows,
            width_sec=args.width_sec,
            bootstrap_samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]) + category_index * 10,
        )
        _write_json_atomic(category_root / "evaluation.json", summary)
        _write_rows(category_root / "evaluation_rows.csv", rows)
        summaries.append(summary)
        print(
            f"RESULT {category}: "
            f"dense R@0.3={summary['table']['telemetry_vlm']['r1_tiou_0.3']:.3f} "
            f"R@0.5={summary['table']['telemetry_vlm']['r1_tiou_0.5']:.3f} "
            f"R@0.7={summary['table']['telemetry_vlm']['r1_tiou_0.7']:.3f} "
            f"mIoU={summary['table']['telemetry_vlm']['miou']:.3f}",
            flush=True,
        )
        if not args.evaluate_only:
            build_diagnostic_curves(
                category=category,
                episodes=category_episodes,
                rows=rows,
                experiment=experiment,
                frame_cache_root=Path(base["frame_cache_root"]),
                vlm_cache_root=(
                    external_output / "vlm_scores_by_category" / category
                ),
                output_root=category_root,
                robot_downsample_hz=args.robot_downsample_hz,
                resume=not args.no_resume,
            )
    _write_json_atomic(
        output_root / "seven_category_summary.json",
        _macro_summary(summaries),
    )


if __name__ == "__main__":
    main()
