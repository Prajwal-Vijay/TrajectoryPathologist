"""Evaluate rank-1 category peaks as FWHM-derived temporal intervals."""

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
    _append_jsonl,
    _cached_camera_refs,
    _method_configs,
    _metric_computers,
    _read_jsonl,
    _selector,
    _write_json_atomic,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    selected_categories,
)


METHODS = ("vlm_only", "telemetry_vlm")
FWHM_VARIANTS = ("absolute", "baseline_corrected")
DEFAULT_POINT_TOLERANCES_SEC = (1.0, 3.0, 5.0)
PAPER_WIDTH_GUARDRAIL_SEC = (2.0, 120.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("VL_implemenation/config.json"))
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
    )
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument(
        "--point-tolerance-sec",
        action="append",
        type=float,
        dest="point_tolerances",
    )
    parser.add_argument("--bootstrap-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    episodes = discover_episodes(base_config["data_root"])
    if args.limit is not None:
        episodes = episodes[: args.limit]
    assignments = assignments_by_bundle(load_segment_assignments())
    external_output = Path(base_config["output_root"]).expanduser().resolve()
    point_tolerances = tuple(
        sorted(
            set(
                float(value)
                for value in (
                    args.point_tolerances or DEFAULT_POINT_TOLERANCES_SEC
                )
            )
        )
    )
    if not point_tolerances or point_tolerances[0] < 0:
        raise ValueError("point tolerances must be non-negative")
    bootstrap_samples = int(
        args.bootstrap_samples or experiment["evaluation"]["bootstrap_samples"]
    )

    for category in categories:
        category_root = external_output / "category_evaluation" / category
        ranked_path = category_root / "ranked_peaks.jsonl"
        if not ranked_path.is_file():
            raise FileNotFoundError(
                f"{category}: missing frozen ranked peaks at {ranked_path}"
            )
        rows = run_category_interval_curves(
            category,
            episodes=episodes,
            assignments=assignments,
            experiment=experiment,
            frame_cache_root=Path(base_config["frame_cache_root"]),
            vlm_cache_root=external_output / "vlm_scores_by_category" / category,
            ranked_rows=_read_jsonl(ranked_path),
            output_root=category_root,
            robot_downsample_hz=args.robot_downsample_hz,
            resume=args.resume,
        )
        summary = evaluate_interval_rows(
            category,
            rows=rows,
            point_tolerances_sec=point_tolerances,
            bootstrap_samples=bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]),
        )
        _write_json_atomic(category_root / "interval_evaluation.json", summary)
        _write_interval_table_csv(
            category_root / "interval_evaluation.csv",
            summary,
        )
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def run_category_interval_curves(
    category: str,
    *,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    experiment: dict[str, Any],
    frame_cache_root: Path,
    vlm_cache_root: Path,
    ranked_rows: Sequence[dict[str, Any]],
    output_root: Path,
    robot_downsample_hz: float,
    resume: bool,
) -> list[dict[str, Any]]:
    """Rebuild frozen aggregate curves and attach paper-style FWHM windows."""

    details = experiment["categories"][category]
    telemetry_names = [str(name) for name in details["telemetry_metrics"]]
    metrics = _metric_computers(telemetry_names)
    metrics.append(CachedVLMYesNoMetric(VLM_METRIC_NAME))
    metric_config = {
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
    engine = MetricEngine(metrics=metrics, config=metric_config)
    method_configs = _method_configs(telemetry_names, experiment=experiment)
    ranked_lookup = {str(row["bundle_id"]): row for row in ranked_rows}
    output_path = output_root / "interval_fwhm_rows.jsonl"
    existing = _read_jsonl(output_path) if resume else []
    completed = {str(row["bundle_id"]) for row in existing}
    if not resume and output_path.exists():
        output_path.unlink()
    rows = list(existing)
    adapter = ABC130KBundleAdapter()
    needs_visual = "visual_flow" in telemetry_names

    for index, episode in enumerate(episodes, start=1):
        if episode.bundle_id in completed:
            continue
        frozen = ranked_lookup.get(episode.bundle_id)
        if frozen is None:
            raise KeyError(f"{category}: no frozen peak row for {episode.bundle_id}")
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
        method_predictions: dict[str, Any] = {}
        for method_name in METHODS:
            method_config = method_configs[method_name]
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
            frozen_peaks = frozen.get("peaks", {}).get(method_name, [])
            if aggregate is None or not aggregate.samples or not frozen_peaks:
                method_predictions[method_name] = None
                continue
            proposals = _selector(method_config, 1).select(
                profile,
                trajectory_bundle=None,
            )
            if not proposals:
                method_predictions[method_name] = None
                continue
            proposal = proposals[0]
            peak_sec = float(proposal.metadata["peak_sec"])
            frozen_peak_sec = float(frozen_peaks[0]["time_sec"])
            if not math.isclose(peak_sec, frozen_peak_sec, abs_tol=1e-6):
                raise RuntimeError(
                    f"{category}/{episode.bundle_id}/{method_name}: "
                    f"rebuilt peak {peak_sec} differs from frozen {frozen_peak_sec}"
                )
            timestamps = [
                float(sample.timestamp_sec)
                for sample in aggregate.samples
                if isinstance(sample.value, (int, float, bool))
            ]
            raw_scores = [
                float(sample.value)
                for sample in aggregate.samples
                if isinstance(sample.value, (int, float, bool))
            ]
            smooth_window = int(
                method_config["selector"]["surprise_flood"]["smoothing_window"]
            )
            scores = _centered_savgol_filter(raw_scores, smooth_window)
            peak_index = int(proposal.metadata["peak_index"])
            if not 0 <= peak_index < len(scores):
                raise RuntimeError("selector returned an invalid peak index")
            variants = {}
            for variant in FWHM_VARIANTS:
                baseline = min(scores) if variant == "baseline_corrected" else 0.0
                support = fwhm_support(
                    timestamps,
                    scores,
                    peak_index=peak_index,
                    baseline=baseline,
                )
                clipped_width = min(
                    PAPER_WIDTH_GUARDRAIL_SEC[1],
                    max(PAPER_WIDTH_GUARDRAIL_SEC[0], support["width_sec"]),
                )
                start_sec, end_sec = centered_window(
                    peak_sec,
                    clipped_width,
                    duration_sec=float(episode.duration_sec),
                )
                variants[variant] = {
                    **support,
                    "unclipped_width_sec": support["width_sec"],
                    "width_sec": clipped_width,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                }
            method_predictions[method_name] = {
                "peak_sec": peak_sec,
                "peak_score": float(scores[peak_index]),
                "smoothing_window": smooth_window,
                "fwhm": variants,
            }

        ground_intervals = [
            {
                "event_type": category,
                "normalized_label": assignment["normalized_label"],
                "start_sec": float(assignment["start_sec"]),
                "end_sec": float(assignment["end_sec"]),
            }
            for assignment in assignments.get(episode.bundle_id, [])
            if assignment["category"] == category
        ]
        row = {
            "task_name": episode.task_name,
            "bundle_id": episode.bundle_id,
            "duration_sec": float(episode.duration_sec),
            "category": category,
            "ground_intervals": ground_intervals,
            "methods": method_predictions,
        }
        _append_jsonl(output_path, row)
        rows.append(row)
        print(
            f"[{category}] FWHM {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}",
            flush=True,
        )
    return rows


def fwhm_support(
    timestamps: Sequence[float],
    scores: Sequence[float],
    *,
    peak_index: int,
    baseline: float = 0.0,
) -> dict[str, float]:
    """Return interpolated half-height support containing one selected peak."""

    times = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if times.ndim != 1 or values.ndim != 1 or len(times) != len(values):
        raise ValueError("timestamps and scores must be equal-length 1D arrays")
    if not len(times) or not 0 <= peak_index < len(times):
        raise ValueError("peak_index is out of range")
    if np.any(np.diff(times) < 0):
        raise ValueError("timestamps must be sorted")
    peak_score = float(values[peak_index])
    if baseline > peak_score:
        raise ValueError("baseline cannot exceed the selected peak")
    threshold = float(baseline + 0.5 * (peak_score - baseline))

    left = peak_index
    while left > 0 and values[left - 1] >= threshold:
        left -= 1
    if left == 0 and values[left] >= threshold:
        start_sec = float(times[0])
    else:
        start_sec = _crossing_time(
            float(times[left - 1]),
            float(times[left]),
            float(values[left - 1]),
            float(values[left]),
            threshold,
        )

    right = peak_index
    while right < len(values) - 1 and values[right + 1] >= threshold:
        right += 1
    if right == len(values) - 1 and values[right] >= threshold:
        end_sec = float(times[-1])
    else:
        end_sec = _crossing_time(
            float(times[right]),
            float(times[right + 1]),
            float(values[right]),
            float(values[right + 1]),
            threshold,
        )
    return {
        "support_start_sec": start_sec,
        "support_end_sec": end_sec,
        "width_sec": max(0.0, end_sec - start_sec),
        "half_height_threshold": threshold,
        "baseline": float(baseline),
    }


def centered_window(
    center_sec: float,
    width_sec: float,
    *,
    duration_sec: float,
) -> tuple[float, float]:
    """Apply the paper's centered fixed-width output rule with boundary clipping."""

    if width_sec < 0 or duration_sec < 0:
        raise ValueError("width and duration must be non-negative")
    return (
        max(0.0, center_sec - width_sec / 2.0),
        min(duration_sec, center_sec + width_sec / 2.0),
    )


def temporal_iou(
    predicted: tuple[float, float],
    target: tuple[float, float],
) -> float:
    """Compute temporal intersection over union for two half-open intervals."""

    pred_start, pred_end = predicted
    target_start, target_end = target
    intersection = max(
        0.0,
        min(pred_end, target_end) - max(pred_start, target_start),
    )
    union = max(pred_end, target_end) - min(pred_start, target_start)
    return intersection / union if union > 0 else 0.0


def evaluate_interval_rows(
    category: str,
    *,
    rows: Sequence[dict[str, Any]],
    point_tolerances_sec: Sequence[float],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate rank-1 interval and point metrics on category-positive episodes."""

    event_rows = [row for row in rows if row["ground_intervals"]]
    table = {}
    for method in METHODS:
        table[method] = {}
        for variant in FWHM_VARIANTS:
            metrics = _score_interval_rows(
                event_rows,
                method=method,
                variant=variant,
                point_tolerances_sec=point_tolerances_sec,
            )
            metrics["bootstrap_95ci"] = _bootstrap_interval_metrics(
                event_rows,
                method=method,
                variant=variant,
                point_tolerances_sec=point_tolerances_sec,
                samples=bootstrap_samples,
                seed=seed,
            )
            table[method][variant] = metrics
    return {
        "protocol": {
            "category": category,
            "population": "episodes with at least one category segment",
            "rank": 1,
            "fwhm_curve": (
                "Savitzky-Golay-smoothed ECOD aggregate curve used for "
                "persistence selection"
            ),
            "absolute_half_height": "0.5 * peak_score",
            "baseline_corrected_half_height": (
                "min(curve) + 0.5 * (peak_score - min(curve))"
            ),
            "output_rule": (
                "FWHM clipped to [2,120] seconds, centered at the frozen "
                "rank-1 peak, and truncated at trajectory boundaries"
            ),
            "paper_replication_scope": (
                "replicates the paper's adaptive-width geometry; the input "
                "curve remains this experiment's ECOD aggregate rather than "
                "the paper's raw P(Yes) coarse curve"
            ),
            "point_tolerances_sec": list(point_tolerances_sec),
            "bootstrap_episode_resamples": bootstrap_samples,
            "seed": seed,
        },
        "event_episode_count": len(event_rows),
        "ground_segment_count": sum(
            len(row["ground_intervals"]) for row in event_rows
        ),
        "table": table,
    }


def _score_interval_rows(
    rows: Sequence[dict[str, Any]],
    *,
    method: str,
    variant: str,
    point_tolerances_sec: Sequence[float],
) -> dict[str, Any]:
    ious = []
    widths = []
    point_hits = {float(tolerance): 0 for tolerance in point_tolerances_sec}
    available = 0
    for row in rows:
        prediction = row["methods"].get(method)
        intervals = [
            (float(item["start_sec"]), float(item["end_sec"]))
            for item in row["ground_intervals"]
            if float(item["end_sec"]) > float(item["start_sec"])
        ]
        if prediction is None or not intervals:
            ious.append(0.0)
            continue
        available += 1
        fwhm = prediction["fwhm"][variant]
        predicted = (float(fwhm["start_sec"]), float(fwhm["end_sec"]))
        widths.append(max(0.0, predicted[1] - predicted[0]))
        ious.append(max(temporal_iou(predicted, target) for target in intervals))
        peak_sec = float(prediction["peak_sec"])
        distance = min(_point_interval_distance(peak_sec, target) for target in intervals)
        for tolerance in point_hits:
            point_hits[tolerance] += int(distance <= tolerance)
    count = len(rows)
    return {
        "trajectory_count": count,
        "prediction_available_count": available,
        "recall_at_1_tiou_0_3": _rate_at_threshold(ious, 0.3),
        "recall_at_1_tiou_0_5": _rate_at_threshold(ious, 0.5),
        "recall_at_1_tiou_0_7": _rate_at_threshold(ious, 0.7),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "mean_predicted_width_sec": float(np.mean(widths)) if widths else None,
        "median_predicted_width_sec": float(np.median(widths)) if widths else None,
        "point_recall_at_1": {
            _tolerance_key(tolerance): hits / count if count else None
            for tolerance, hits in point_hits.items()
        },
    }


def _bootstrap_interval_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    method: str,
    variant: str,
    point_tolerances_sec: Sequence[float],
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    if samples <= 0 or not rows:
        return {}
    names = [
        "recall_at_1_tiou_0_3",
        "recall_at_1_tiou_0_5",
        "recall_at_1_tiou_0_7",
        "mean_iou",
        *[
            f"point_recall_at_1.{_tolerance_key(tolerance)}"
            for tolerance in point_tolerances_sec
        ],
    ]
    values = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        sampled = [rows[index] for index in rng.integers(0, len(rows), len(rows))]
        metrics = _score_interval_rows(
            sampled,
            method=method,
            variant=variant,
            point_tolerances_sec=point_tolerances_sec,
        )
        for name in names:
            value: Any = metrics
            for component in name.split("."):
                value = value[component]
            if value is not None:
                values[name].append(float(value))
    return {
        name: [
            float(np.percentile(metric_values, 2.5)),
            float(np.percentile(metric_values, 97.5)),
        ]
        for name, metric_values in values.items()
        if metric_values
    }


def _rate_at_threshold(values: Sequence[float], threshold: float) -> float | None:
    return (
        sum(float(value) >= threshold for value in values) / len(values)
        if values
        else None
    )


def _point_interval_distance(
    point_sec: float,
    interval: tuple[float, float],
) -> float:
    start_sec, end_sec = interval
    if start_sec <= point_sec < end_sec:
        return 0.0
    if point_sec < start_sec:
        return start_sec - point_sec
    return point_sec - end_sec


def _crossing_time(
    left_time: float,
    right_time: float,
    left_score: float,
    right_score: float,
    threshold: float,
) -> float:
    delta = right_score - left_score
    if delta == 0:
        return (left_time + right_time) / 2.0
    fraction = min(1.0, max(0.0, (threshold - left_score) / delta))
    return left_time + fraction * (right_time - left_time)


def _tolerance_key(tolerance: float) -> str:
    return f"within_{float(tolerance):g}s"


def _write_interval_table_csv(path: Path, summary: dict[str, Any]) -> None:
    rows = []
    for method, variants in summary["table"].items():
        for variant, metrics in variants.items():
            row = {
                "category": summary["protocol"]["category"],
                "method": method,
                "fwhm_variant": variant,
                "trajectory_count": metrics["trajectory_count"],
                "prediction_available_count": metrics[
                    "prediction_available_count"
                ],
                "r1_tiou_0_3": metrics["recall_at_1_tiou_0_3"],
                "r1_tiou_0_5": metrics["recall_at_1_tiou_0_5"],
                "r1_tiou_0_7": metrics["recall_at_1_tiou_0_7"],
                "miou": metrics["mean_iou"],
                "mean_predicted_width_sec": metrics[
                    "mean_predicted_width_sec"
                ],
                "median_predicted_width_sec": metrics[
                    "median_predicted_width_sec"
                ],
            }
            row.update(metrics["point_recall_at_1"])
            rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


if __name__ == "__main__":
    main()
