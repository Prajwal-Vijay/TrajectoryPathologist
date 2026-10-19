"""Compare uniform and telemetry coarse proposals using cached category VLM scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.metrics import ECODSurpriseScorer, MetricEngine
from pathologist.schemas.metrics import MetricProfile

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import (
    _append_jsonl,
    _cached_camera_refs,
    _metric_computers,
    _read_jsonl,
    _selector,
    _write_json_atomic,
)
from VL_implemenation.category_interval_evaluation import (
    DEFAULT_POINT_TOLERANCES_SEC,
    FWHM_VARIANTS,
    PAPER_WIDTH_GUARDRAIL_SEC,
    centered_window,
    fwhm_support,
    temporal_iou,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    selected_categories,
)
from VL_implemenation.yesno_scan import cache_paths


METHODS = ("uniform10", "telemetry10")
DEFAULT_PROPOSAL_COUNT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("VL_implemenation/config.json"))
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
    )
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--proposal-count", type=int, default=DEFAULT_PROPOSAL_COUNT)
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
    if args.proposal_count <= 0:
        raise ValueError("--proposal-count must be positive")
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
    bootstrap_samples = int(
        args.bootstrap_samples or experiment["evaluation"]["bootstrap_samples"]
    )

    for category in categories:
        output_root = external_output / "category_evaluation" / category
        rows = run_proposal_experiment(
            category,
            episodes=episodes,
            assignments=assignments,
            experiment=experiment,
            frame_cache_root=Path(base_config["frame_cache_root"]),
            vlm_cache_root=external_output / "vlm_scores_by_category" / category,
            output_root=output_root,
            proposal_count=args.proposal_count,
            robot_downsample_hz=args.robot_downsample_hz,
            resume=args.resume,
        )
        summary = evaluate_proposal_rows(
            category,
            rows=rows,
            proposal_count=args.proposal_count,
            point_tolerances_sec=point_tolerances,
            bootstrap_samples=bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]),
        )
        _write_json_atomic(output_root / "proposal_comparison_evaluation.json", summary)
        _write_summary_csv(
            output_root / "proposal_comparison_evaluation.csv",
            summary,
        )
        _write_duration_strata_csv(
            output_root / "proposal_duration_strata.csv",
            summary,
        )
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def run_proposal_experiment(
    category: str,
    *,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    experiment: dict[str, Any],
    frame_cache_root: Path,
    vlm_cache_root: Path,
    output_root: Path,
    proposal_count: int,
    robot_downsample_hz: float,
    resume: bool,
) -> list[dict[str, Any]]:
    """Build telemetry and uniform candidates, then rerank cached VLM samples."""

    details = experiment["categories"][category]
    telemetry_names = [str(name) for name in details["telemetry_metrics"]]
    engine = MetricEngine(
        metrics=_metric_computers(telemetry_names),
        config={
            "metrics": {
                "action_discontinuity": {"ignored_dimensions": []},
                "visual_flow": dict(experiment["visual_flow"]),
            },
            "surprise": {"enabled": False},
        },
    )
    telemetry_config = _telemetry_config(
        telemetry_names,
        experiment=experiment,
    )
    output_path = output_root / "proposal_comparison_rows.jsonl"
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
        profile = engine.compute(bundle)
        telemetry_profile = ECODSurpriseScorer(
            config=telemetry_config
        ).append_to_profile(
            MetricProfile(
                bundle_id=profile.bundle_id,
                metrics=list(profile.metrics),
                global_events=list(profile.global_events),
                metadata=dict(profile.metadata),
            )
        )
        telemetry_proposals = _selector(telemetry_config, 0).select(
            telemetry_profile,
            trajectory_bundle=None,
        )
        vlm_path, _ = cache_paths(vlm_cache_root, episode)
        with np.load(vlm_path, allow_pickle=False) as cached:
            centers = np.asarray(cached["center_sec"], dtype=np.float64)
            margins = np.asarray(cached["margin"], dtype=np.float64)
            # Recompute in float64: cached float32 p_yes can saturate and create
            # artificial ties even though the corresponding margins differ.
            probabilities = _sigmoid(margins)
        uniform_targets = np.linspace(
            0.0,
            float(episode.duration_sec),
            proposal_count,
            dtype=np.float64,
        )
        uniform_indices = unique_nearest_sample_indices(
            centers,
            uniform_targets,
            max_count=proposal_count,
        )
        telemetry_targets = [
            float(proposal.metadata["peak_sec"])
            for proposal in telemetry_proposals
        ]
        primary_telemetry_indices = unique_nearest_sample_indices(
            centers,
            telemetry_targets,
            max_count=proposal_count,
        )
        telemetry_aggregate = next(
            (
                metric
                for metric in telemetry_profile.metrics
                if metric.name == "ecod_aggregate_score"
            ),
            None,
        )
        fallback_targets = []
        if telemetry_aggregate is not None:
            fallback_targets = [
                float(sample.timestamp_sec)
                for sample in sorted(
                    (
                        sample
                        for sample in telemetry_aggregate.samples
                        if isinstance(sample.value, (int, float, bool))
                    ),
                    key=lambda sample: (
                        -float(sample.value),
                        float(sample.timestamp_sec),
                    ),
                )
            ]
        telemetry_indices = unique_nearest_sample_indices(
            centers,
            [*telemetry_targets, *fallback_targets],
            max_count=proposal_count,
        )
        method_rows = {
            "uniform10": build_reranked_candidates(
                centers,
                margins,
                probabilities,
                uniform_indices,
                source_times=uniform_targets,
            ),
            "telemetry10": build_reranked_candidates(
                centers,
                margins,
                probabilities,
                telemetry_indices,
                source_times=[float(centers[item]) for item in telemetry_indices],
            ),
        }
        method_rows["telemetry10"]["persistence_candidate_count"] = len(
            primary_telemetry_indices
        )
        method_rows["telemetry10"]["score_fallback_count"] = max(
            0,
            len(telemetry_indices) - len(primary_telemetry_indices),
        )
        for method_row in method_rows.values():
            if not method_row["ranked_candidates"]:
                method_row["top1_fwhm"] = None
                continue
            top_index = int(method_row["ranked_candidates"][0]["vlm_sample_index"])
            variants = {}
            for variant in FWHM_VARIANTS:
                baseline = (
                    float(np.min(probabilities))
                    if variant == "baseline_corrected"
                    else 0.0
                )
                support = fwhm_support(
                    centers,
                    probabilities,
                    peak_index=top_index,
                    baseline=baseline,
                )
                clipped_width = min(
                    PAPER_WIDTH_GUARDRAIL_SEC[1],
                    max(PAPER_WIDTH_GUARDRAIL_SEC[0], support["width_sec"]),
                )
                peak_sec = float(centers[top_index])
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
            method_row["top1_fwhm"] = variants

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
            "methods": method_rows,
        }
        _append_jsonl(output_path, row)
        rows.append(row)
        print(
            f"[{category}] proposals {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}",
            flush=True,
        )
    return rows


def unique_nearest_sample_indices(
    sample_times: Sequence[float],
    target_times: Sequence[float],
    *,
    max_count: int,
) -> list[int]:
    """Snap ordered targets to unique samples, preserving target priority."""

    times = np.asarray(sample_times, dtype=np.float64)
    if times.ndim != 1 or not len(times):
        return []
    if np.any(np.diff(times) < 0):
        raise ValueError("sample_times must be sorted")
    output = []
    used = set()
    for target in target_times:
        index = _nearest_sorted_index(times, float(target))
        if index in used:
            continue
        used.add(index)
        output.append(index)
        if len(output) == max_count:
            break
    return output


def build_reranked_candidates(
    centers: Sequence[float],
    margins: Sequence[float],
    probabilities: Sequence[float],
    indices: Sequence[int],
    *,
    source_times: Sequence[float],
) -> dict[str, Any]:
    """Attach cached scores and rerank candidate samples by VLM probability."""

    center_array = np.asarray(centers, dtype=np.float64)
    margin_array = np.asarray(margins, dtype=np.float64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    candidates = []
    for order, index in enumerate(indices):
        candidates.append(
            {
                "proposal_order": order + 1,
                "source_proposal_sec": (
                    float(source_times[order])
                    if order < len(source_times)
                    else float(center_array[index])
                ),
                "vlm_sample_index": int(index),
                "time_sec": float(center_array[index]),
                "margin": float(margin_array[index]),
                "p_yes": float(probability_array[index]),
            }
        )
    # Margin is a strictly monotone logit transform of p_yes and avoids
    # float32 probability saturation ties.
    ranked = sorted(
        candidates,
        key=lambda item: (
            -float(item["margin"]),
            float(item["time_sec"]),
        ),
    )
    return {
        "proposal_count": len(candidates),
        "candidates": candidates,
        "ranked_candidates": [
            {**candidate, "vlm_rank": rank}
            for rank, candidate in enumerate(ranked, start=1)
        ],
    }


def evaluate_proposal_rows(
    category: str,
    *,
    rows: Sequence[dict[str, Any]],
    proposal_count: int,
    point_tolerances_sec: Sequence[float],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate proposal coverage, VLM reranking, and FWHM interval quality."""

    event_rows = [row for row in rows if row["ground_intervals"]]
    table = {
        method: _score_proposal_rows(
            event_rows,
            method=method,
            point_tolerances_sec=point_tolerances_sec,
        )
        for method in METHODS
    }
    paired = _paired_bootstrap(
        event_rows,
        left="telemetry10",
        right="uniform10",
        point_tolerances_sec=point_tolerances_sec,
        samples=bootstrap_samples,
        seed=seed,
    )
    return {
        "protocol": {
            "category": category,
            "population": "episodes with at least one category segment",
            "proposal_count": proposal_count,
            "uniform": "K centers uniformly spaced over [0,T]",
            "telemetry": (
                "top-K unique cached-VLM samples nearest telemetry-only "
                "ECOD persistence peaks from the category's frozen metric group; "
                "if fewer than K unique peaks exist, fill the remaining fixed "
                "budget with highest telemetry aggregate-score samples"
            ),
            "reranking": (
                "cached category-conditioned VLM margin descending; margin is "
                "monotone with p_yes and avoids saturated probability ties"
            ),
            "interval_rule": (
                "top-1 raw p_yes FWHM clipped to [2,120] seconds, centered on "
                "the selected cached sample, and truncated at boundaries"
            ),
            "fwhm_variants": list(FWHM_VARIANTS),
            "point_tolerances_sec": list(point_tolerances_sec),
            "bootstrap_episode_resamples": bootstrap_samples,
            "seed": seed,
        },
        "event_episode_count": len(event_rows),
        "ground_segment_count": sum(
            len(row["ground_intervals"]) for row in event_rows
        ),
        "table": table,
        "paired_telemetry10_minus_uniform10": paired,
    }


def _score_proposal_rows(
    rows: Sequence[dict[str, Any]],
    *,
    method: str,
    point_tolerances_sec: Sequence[float],
) -> dict[str, Any]:
    trajectory_proposal_hits = 0
    segment_proposal_hits = 0
    trajectory_hit_at_1 = 0
    trajectory_hit_at_5 = 0
    segment_hits_at_5 = 0
    point_hits_at_5 = 0
    prediction_count_at_5 = 0
    proposal_counts = []
    interval_ious = {variant: [] for variant in FWHM_VARIANTS}
    interval_widths = {variant: [] for variant in FWHM_VARIANTS}
    tolerance_hits = {float(value): 0 for value in point_tolerances_sec}

    for row in rows:
        intervals = [
            (float(item["start_sec"]), float(item["end_sec"]))
            for item in row["ground_intervals"]
            if float(item["end_sec"]) > float(item["start_sec"])
        ]
        method_row = row["methods"][method]
        candidate_points = [
            float(item["time_sec"]) for item in method_row["candidates"]
        ]
        ranked_points = [
            float(item["time_sec"]) for item in method_row["ranked_candidates"]
        ]
        proposal_counts.append(len(candidate_points))
        trajectory_proposal_hits += int(
            any(_contains_any(intervals, point) for point in candidate_points)
        )
        segment_proposal_hits += sum(
            any(_contains(interval, point) for point in candidate_points)
            for interval in intervals
        )
        trajectory_hit_at_1 += int(
            any(_contains_any(intervals, point) for point in ranked_points[:1])
        )
        trajectory_hit_at_5 += int(
            any(_contains_any(intervals, point) for point in ranked_points[:5])
        )
        segment_hits_at_5 += sum(
            any(_contains(interval, point) for point in ranked_points[:5])
            for interval in intervals
        )
        point_hits_at_5 += sum(
            _contains_any(intervals, point) for point in ranked_points[:5]
        )
        prediction_count_at_5 += len(ranked_points[:5])
        if ranked_points:
            distance = min(
                _point_interval_distance(ranked_points[0], interval)
                for interval in intervals
            )
            for tolerance in tolerance_hits:
                tolerance_hits[tolerance] += int(distance <= tolerance)
        fwhm = method_row.get("top1_fwhm")
        for variant in FWHM_VARIANTS:
            if fwhm is None:
                interval_ious[variant].append(0.0)
                continue
            prediction = (
                float(fwhm[variant]["start_sec"]),
                float(fwhm[variant]["end_sec"]),
            )
            interval_ious[variant].append(
                max(temporal_iou(prediction, interval) for interval in intervals)
            )
            interval_widths[variant].append(prediction[1] - prediction[0])

    count = len(rows)
    segment_count = sum(len(row["ground_intervals"]) for row in rows)
    output = {
        "trajectory_count": count,
        "segment_count": segment_count,
        "mean_proposal_count": (
            float(np.mean(proposal_counts)) if proposal_counts else None
        ),
        "trajectory_proposal_recall_at_10": (
            trajectory_proposal_hits / count if count else None
        ),
        "segment_proposal_recall_at_10": (
            segment_proposal_hits / segment_count if segment_count else None
        ),
        "trajectory_hit_at_1": trajectory_hit_at_1 / count if count else None,
        "trajectory_hit_at_5": trajectory_hit_at_5 / count if count else None,
        "segment_recall_at_5": (
            segment_hits_at_5 / segment_count if segment_count else None
        ),
        "precision_at_5": (
            point_hits_at_5 / prediction_count_at_5
            if prediction_count_at_5
            else None
        ),
        "point_recall_at_1": {
            _tolerance_key(tolerance): hits / count if count else None
            for tolerance, hits in tolerance_hits.items()
        },
        "interval": {},
        "duration_strata": score_duration_strata(
            rows,
            method=method,
            point_tolerances_sec=point_tolerances_sec,
        ),
    }
    for variant in FWHM_VARIANTS:
        values = interval_ious[variant]
        widths = interval_widths[variant]
        output["interval"][variant] = {
            "recall_at_1_tiou_0_3": _rate(values, 0.3),
            "recall_at_1_tiou_0_5": _rate(values, 0.5),
            "recall_at_1_tiou_0_7": _rate(values, 0.7),
            "mean_iou": float(np.mean(values)) if values else None,
            "mean_predicted_width_sec": (
                float(np.mean(widths)) if widths else None
            ),
        }
    return output


def score_duration_strata(
    rows: Sequence[dict[str, Any]],
    *,
    method: str,
    point_tolerances_sec: Sequence[float],
) -> dict[str, Any]:
    """Score each segment by whether its duration is below T/10."""

    buckets: dict[str, list[dict[str, Any]]] = {
        "segment_lt_T_over_10": [],
        "segment_ge_T_over_10": [],
    }
    for row in rows:
        duration = float(row["duration_sec"])
        method_row = row["methods"][method]
        candidate_points = [
            float(item["time_sec"]) for item in method_row["candidates"]
        ]
        ranked_points = [
            float(item["time_sec"]) for item in method_row["ranked_candidates"]
        ]
        for interval in row["ground_intervals"]:
            start_sec = float(interval["start_sec"])
            end_sec = float(interval["end_sec"])
            if end_sec <= start_sec or duration <= 0:
                continue
            ratio = (end_sec - start_sec) / duration
            bucket = (
                "segment_lt_T_over_10"
                if ratio < 0.1
                else "segment_ge_T_over_10"
            )
            record = {
                "duration_ratio": ratio,
                "proposal_hit": any(
                    start_sec <= point < end_sec for point in candidate_points
                ),
                "rank1_hit": any(
                    start_sec <= point < end_sec for point in ranked_points[:1]
                ),
                "rank5_hit": any(
                    start_sec <= point < end_sec for point in ranked_points[:5]
                ),
                "rank1_distance_sec": (
                    _point_interval_distance(
                        ranked_points[0],
                        (start_sec, end_sec),
                    )
                    if ranked_points
                    else math.inf
                ),
                "interval_iou": {},
            }
            fwhm = method_row.get("top1_fwhm")
            for variant in FWHM_VARIANTS:
                if fwhm is None:
                    record["interval_iou"][variant] = 0.0
                else:
                    prediction = (
                        float(fwhm[variant]["start_sec"]),
                        float(fwhm[variant]["end_sec"]),
                    )
                    record["interval_iou"][variant] = temporal_iou(
                        prediction,
                        (start_sec, end_sec),
                    )
            buckets[bucket].append(record)

    output = {}
    for bucket, records in buckets.items():
        count = len(records)
        bucket_output = {
            "segment_count": count,
            "mean_duration_ratio": (
                float(np.mean([item["duration_ratio"] for item in records]))
                if records
                else None
            ),
            "proposal_recall_at_10": (
                sum(item["proposal_hit"] for item in records) / count
                if count
                else None
            ),
            "segment_recall_at_1": (
                sum(item["rank1_hit"] for item in records) / count
                if count
                else None
            ),
            "segment_recall_at_5": (
                sum(item["rank5_hit"] for item in records) / count
                if count
                else None
            ),
            "point_recall_at_1": {
                _tolerance_key(tolerance): (
                    sum(
                        item["rank1_distance_sec"] <= tolerance
                        for item in records
                    )
                    / count
                    if count
                    else None
                )
                for tolerance in point_tolerances_sec
            },
            "interval": {},
        }
        for variant in FWHM_VARIANTS:
            values = [item["interval_iou"][variant] for item in records]
            bucket_output["interval"][variant] = {
                "recall_at_1_tiou_0_3": _rate(values, 0.3),
                "recall_at_1_tiou_0_5": _rate(values, 0.5),
                "recall_at_1_tiou_0_7": _rate(values, 0.7),
                "mean_iou": float(np.mean(values)) if values else None,
            }
        output[bucket] = bucket_output
    return output


def _paired_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    left: str,
    right: str,
    point_tolerances_sec: Sequence[float],
    samples: int,
    seed: int,
) -> dict[str, Any]:
    metric_paths = (
        ("trajectory_proposal_recall_at_10",),
        ("segment_proposal_recall_at_10",),
        ("trajectory_hit_at_1",),
        ("trajectory_hit_at_5",),
        ("segment_recall_at_5",),
        ("precision_at_5",),
        ("interval", "absolute", "recall_at_1_tiou_0_3"),
        ("interval", "absolute", "recall_at_1_tiou_0_5"),
        ("interval", "absolute", "recall_at_1_tiou_0_7"),
        ("interval", "absolute", "mean_iou"),
    )
    left_observed = _score_proposal_rows(
        rows,
        method=left,
        point_tolerances_sec=point_tolerances_sec,
    )
    right_observed = _score_proposal_rows(
        rows,
        method=right,
        point_tolerances_sec=point_tolerances_sec,
    )
    output = {}
    for path in metric_paths:
        key = ".".join(path)
        output[key] = {
            "difference": _nested_value(left_observed, path)
            - _nested_value(right_observed, path),
            "bootstrap_95ci": [],
        }
    if samples <= 0 or not rows:
        return output
    values = {key: [] for key in output}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        sampled = [rows[index] for index in rng.integers(0, len(rows), len(rows))]
        left_metrics = _score_proposal_rows(
            sampled,
            method=left,
            point_tolerances_sec=point_tolerances_sec,
        )
        right_metrics = _score_proposal_rows(
            sampled,
            method=right,
            point_tolerances_sec=point_tolerances_sec,
        )
        for path in metric_paths:
            key = ".".join(path)
            values[key].append(
                _nested_value(left_metrics, path)
                - _nested_value(right_metrics, path)
            )
    for key, differences in values.items():
        output[key]["bootstrap_95ci"] = [
            float(np.percentile(differences, 2.5)),
            float(np.percentile(differences, 97.5)),
        ]
    return output


def _telemetry_config(
    telemetry_names: Sequence[str],
    *,
    experiment: dict[str, Any],
) -> dict[str, Any]:
    aggregation = experiment["aggregation"]
    return {
        "selector": {"surprise_flood": dict(experiment["persistence"])},
        "surprise": {
            "source_metrics": list(telemetry_names),
            "aggregation_reduction": "sum",
            "aggregation_groups": {"telemetry": list(telemetry_names)},
            "within_group_reduction": aggregation[
                "within_telemetry_reduction"
            ],
            "across_group_reduction": aggregation[
                "across_group_reduction"
            ],
        },
    }


def _nearest_sorted_index(times: np.ndarray, target: float) -> int:
    right = int(np.searchsorted(times, target, side="left"))
    if right <= 0:
        return 0
    if right >= len(times):
        return len(times) - 1
    left = right - 1
    if target - times[left] <= times[right] - target:
        return left
    return right


def _contains(interval: tuple[float, float], point: float) -> bool:
    return interval[0] <= point < interval[1]


def _contains_any(intervals: Sequence[tuple[float, float]], point: float) -> bool:
    return any(_contains(interval, point) for interval in intervals)


def _point_interval_distance(
    point: float,
    interval: tuple[float, float],
) -> float:
    if _contains(interval, point):
        return 0.0
    if point < interval[0]:
        return interval[0] - point
    return point - interval[1]


def _rate(values: Sequence[float], threshold: float) -> float | None:
    return (
        sum(float(value) >= threshold for value in values) / len(values)
        if values
        else None
    )


def _nested_value(payload: dict[str, Any], path: Sequence[str]) -> float:
    value: Any = payload
    for component in path:
        value = value[component]
    return float(value)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    positive = values >= 0
    output = np.empty_like(values, dtype=np.float64)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    output[~positive] = exponent / (1.0 + exponent)
    return output


def _tolerance_key(tolerance: float) -> str:
    return f"within_{float(tolerance):g}s"


def _write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    rows = []
    for method, metrics in summary["table"].items():
        row = {
            "category": summary["protocol"]["category"],
            "method": method,
            "trajectory_count": metrics["trajectory_count"],
            "mean_proposal_count": metrics["mean_proposal_count"],
            "trajectory_proposal_recall_at_10": metrics[
                "trajectory_proposal_recall_at_10"
            ],
            "segment_proposal_recall_at_10": metrics[
                "segment_proposal_recall_at_10"
            ],
            "trajectory_hit_at_1": metrics["trajectory_hit_at_1"],
            "trajectory_hit_at_5": metrics["trajectory_hit_at_5"],
            "segment_recall_at_5": metrics["segment_recall_at_5"],
            "precision_at_5": metrics["precision_at_5"],
        }
        row.update(metrics["point_recall_at_1"])
        for variant, interval_metrics in metrics["interval"].items():
            for name, value in interval_metrics.items():
                row[f"{variant}.{name}"] = value
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_duration_strata_csv(path: Path, summary: dict[str, Any]) -> None:
    rows = []
    for method, metrics in summary["table"].items():
        for stratum, stratum_metrics in metrics["duration_strata"].items():
            row = {
                "category": summary["protocol"]["category"],
                "method": method,
                "duration_stratum": stratum,
                "segment_count": stratum_metrics["segment_count"],
                "mean_duration_ratio": stratum_metrics["mean_duration_ratio"],
                "proposal_recall_at_10": stratum_metrics[
                    "proposal_recall_at_10"
                ],
                "segment_recall_at_1": stratum_metrics["segment_recall_at_1"],
                "segment_recall_at_5": stratum_metrics["segment_recall_at_5"],
            }
            row.update(stratum_metrics["point_recall_at_1"])
            for variant, interval_metrics in stratum_metrics["interval"].items():
                for name, value in interval_metrics.items():
                    row[f"{variant}.{name}"] = value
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
