"""Evaluate persistence-merge and adjacent-minimum intervals around rank-1 peaks."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.events.metric_selector import (
    _centered_savgol_filter,
    _extract_surprise_flood_events,
    _local_maxima_indices,
)
from pathologist.metrics import CachedVLMYesNoMetric, ECODSurpriseScorer, MetricEngine
from pathologist.metrics.surprise import (
    _nearest_sample_indices,
    ecod_scores,
)
from pathologist.schemas.metrics import MetricProfile

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import (
    VLM_METRIC_NAME,
    _cached_camera_refs,
    _method_configs,
    _metric_computers,
    _read_jsonl,
    _write_json_atomic,
)
from VL_implemenation.category_interval_evaluation import temporal_iou
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)


METHODS = ("vlm_only", "telemetry_vlm")
VARIANTS = ("persistence_merge", "adjacent_local_minima")
SCORE_NAMES = ("r1_tiou_0.3", "r1_tiou_0.5", "r1_tiou_0.7", "miou")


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
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rebuild-curves", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    external_root = Path(base["output_root"]).expanduser().resolve()
    source_root = external_root / "category_evaluation"
    output_root = external_root / "persistence_basin_comparison"
    output_root.mkdir(parents=True, exist_ok=True)

    source_rows = {
        category: [
            row
            for row in _read_jsonl(
                source_root / category / "interval_fwhm_rows.jsonl"
            )
            if row.get("ground_intervals")
        ]
        for category in categories
    }
    if any(not rows for rows in source_rows.values()):
        missing = [
            category for category, rows in source_rows.items() if not rows
        ]
        raise FileNotFoundError(
            f"Missing completed interval rows for categories: {missing}"
        )
    if not args.rebuild_curves:
        completed_rows = _run_from_cached_curves(
            source_rows,
            diagnostic_root=(
                external_root / "dense_fixed_width_comparison"
            ),
            output_root=output_root,
            limit=args.limit,
        )
        _write_summary(
            completed_rows,
            categories=categories,
            output_root=output_root,
            bootstrap_samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]),
        )
        return

    episodes = discover_episodes(base["data_root"])
    episode_lookup = {episode.bundle_id: episode for episode in episodes}
    rows_by_bundle: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for category, rows in source_rows.items():
        for row in rows:
            rows_by_bundle[str(row["bundle_id"])][category] = row
    bundle_ids = list(rows_by_bundle)
    if args.limit is not None:
        bundle_ids = bundle_ids[: args.limit]

    completed_rows = {
        category: (
            _read_jsonl(output_root / category / "rows.jsonl")
            if args.resume
            else []
        )
        for category in categories
    }
    completed = {
        category: {str(row["bundle_id"]) for row in rows}
        for category, rows in completed_rows.items()
    }
    if not args.resume:
        for category in categories:
            path = output_root / category / "rows.jsonl"
            if path.exists():
                path.unlink()

    telemetry_names = list(
        dict.fromkeys(
            str(name)
            for category in categories
            for name in experiment["categories"][category][
                "telemetry_metrics"
            ]
        )
    )
    telemetry_engine = MetricEngine(
        metrics=_metric_computers(telemetry_names),
        config={
            "metrics": {
                "action_discontinuity": {"ignored_dimensions": []},
                "visual_flow": dict(experiment["visual_flow"]),
            },
            "surprise": {"enabled": False},
        },
    )
    vlm_engines = {
        category: MetricEngine(
            metrics=[CachedVLMYesNoMetric(VLM_METRIC_NAME)],
            config={
                "surprise": {"enabled": False},
                "vlm_yesno": {
                    "cache_root": str(
                        external_root
                        / "vlm_scores_by_category"
                        / category
                    ),
                    "category": category,
                    "metric_name": VLM_METRIC_NAME,
                },
            },
        )
        for category in categories
    }
    method_configs = {
        category: _method_configs(
            [
                str(name)
                for name in experiment["categories"][category][
                    "telemetry_metrics"
                ]
            ],
            experiment=experiment,
        )
        for category in categories
    }
    adapter = ABC130KBundleAdapter()
    needs_visual = "visual_flow" in telemetry_names

    for index, bundle_id in enumerate(bundle_ids, start=1):
        pending_categories = [
            category
            for category in rows_by_bundle[bundle_id]
            if category in categories and bundle_id not in completed[category]
        ]
        if not pending_categories:
            continue
        episode = episode_lookup.get(bundle_id)
        if episode is None:
            raise KeyError(f"Episode metadata not found for {bundle_id}")
        bundle = adapter.load(
            episode.episode_path,
            episode.annotation_path,
            extract_frames=False,
            robot_downsample_hz=args.robot_downsample_hz,
        )
        if needs_visual:
            bundle.camera_frames = _cached_camera_refs(
                episode,
                frame_cache_root=Path(base["frame_cache_root"]),
                frame_rate=float(experiment["scan"]["frame_rate"]),
            )
        telemetry_profile = telemetry_engine.compute(bundle)
        telemetry_lookup = {
            metric.name: metric for metric in telemetry_profile.metrics
        }

        for category in pending_categories:
            source = rows_by_bundle[bundle_id][category]
            vlm_profile = vlm_engines[category].compute(bundle)
            vlm_metric = next(
                metric
                for metric in vlm_profile.metrics
                if metric.name == VLM_METRIC_NAME
            )
            predictions = {}
            category_telemetry = method_configs[category][
                "telemetry_vlm"
            ]["surprise"]["source_metrics"][:-1]
            for method in METHODS:
                config = method_configs[category][method]
                metrics = (
                    [vlm_metric]
                    if method == "vlm_only"
                    else [
                        *[telemetry_lookup[name] for name in category_telemetry],
                        vlm_metric,
                    ]
                )
                profile = ECODSurpriseScorer(config=config).append_to_profile(
                    MetricProfile(
                        bundle_id=bundle_id,
                        metrics=metrics,
                        global_events=[],
                    )
                )
                predictions[method] = _interval_prediction(
                    profile,
                    config=config,
                    frozen_peak_sec=float(
                        source["methods"][method]["peak_sec"]
                    ),
                )
            output_row = {
                "category": category,
                "task_name": source["task_name"],
                "bundle_id": bundle_id,
                "duration_sec": float(source["duration_sec"]),
                "ground_intervals": source["ground_intervals"],
                "methods": predictions,
            }
            _append_jsonl(output_root / category / "rows.jsonl", output_row)
            completed_rows[category].append(output_row)
            completed[category].add(bundle_id)
        print(
            f"basins {index}/{len(bundle_ids)} "
            f"{episode.task_name}/{bundle_id}",
            flush=True,
        )

    _write_summary(
        completed_rows,
        categories=categories,
        output_root=output_root,
        bootstrap_samples=args.bootstrap_samples,
        seed=int(experiment["evaluation"]["seed"]),
    )


def _run_from_cached_curves(
    source_rows: dict[str, list[dict[str, Any]]],
    *,
    diagnostic_root: Path,
    output_root: Path,
    limit: int | None,
) -> dict[str, list[dict[str, Any]]]:
    """Reconstruct exact aggregate curves from completed diagnostic caches."""

    completed_rows: dict[str, list[dict[str, Any]]] = {}
    for category, category_rows in source_rows.items():
        rows = category_rows[:limit] if limit is not None else category_rows
        output_rows = []
        for source in rows:
            curve_path = (
                diagnostic_root
                / category
                / "diagnostic_curves"
                / str(source["task_name"])
                / f"{source['bundle_id']}.npz"
            )
            if not curve_path.is_file():
                raise FileNotFoundError(
                    f"Missing diagnostic curve: {curve_path}"
                )
            with np.load(curve_path, allow_pickle=False) as cached:
                vlm_times = np.asarray(
                    cached["vlm_center_sec"],
                    dtype=np.float64,
                )
                vlm_margins = np.asarray(
                    cached["vlm_margin"],
                    dtype=np.float64,
                )
                telemetry_times = np.asarray(
                    cached["telemetry_timestamp_sec"],
                    dtype=np.float64,
                )
                telemetry_group = np.asarray(
                    cached["telemetry_group_mean"],
                    dtype=np.float64,
                )
            vlm_raw = np.asarray(
                ecod_scores(vlm_margins.tolist()).right_tail_scores,
                dtype=np.float64,
            )
            if len(telemetry_times):
                nearest = _nearest_sample_indices(
                    telemetry_times.tolist(),
                    vlm_times.tolist(),
                )
                aligned_margins = vlm_margins[nearest]
                aligned_vlm = np.asarray(
                    ecod_scores(
                        aligned_margins.tolist()
                    ).right_tail_scores,
                    dtype=np.float64,
                )
                if len(telemetry_group) != len(aligned_vlm):
                    raise RuntimeError(
                        f"Unequal fusion curve lengths for {category}/"
                        f"{source['bundle_id']}"
                    )
                fusion_times = telemetry_times
                fusion_raw = telemetry_group + aligned_vlm
            else:
                fusion_times = vlm_times
                fusion_raw = vlm_raw
            method_curves = {
                "vlm_only": (vlm_times, vlm_raw),
                "telemetry_vlm": (fusion_times, fusion_raw),
            }
            predictions = {}
            for method, (timestamps, raw_scores) in method_curves.items():
                smoothing_window = int(
                    source["methods"][method]["smoothing_window"]
                )
                predictions[method] = _prediction_from_arrays(
                    timestamps,
                    raw_scores,
                    smoothing_window=smoothing_window,
                    frozen_peak_sec=float(
                        source["methods"][method]["peak_sec"]
                    ),
                )
            output_rows.append(
                {
                    "category": category,
                    "task_name": source["task_name"],
                    "bundle_id": source["bundle_id"],
                    "duration_sec": float(source["duration_sec"]),
                    "ground_intervals": source["ground_intervals"],
                    "methods": predictions,
                }
            )
        _write_jsonl_atomic(output_root / category / "rows.jsonl", output_rows)
        completed_rows[category] = output_rows
        print(f"cached basins {category}: {len(output_rows)}", flush=True)
    return completed_rows


def _interval_prediction(
    profile: MetricProfile,
    *,
    config: dict[str, Any],
    frozen_peak_sec: float,
) -> dict[str, Any]:
    aggregate = next(
        metric
        for metric in profile.metrics
        if metric.name == "ecod_aggregate_score"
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
    smoothing_window = int(
        config["selector"]["surprise_flood"]["smoothing_window"]
    )
    return _prediction_from_arrays(
        np.asarray(timestamps, dtype=np.float64),
        np.asarray(raw_scores, dtype=np.float64),
        smoothing_window=smoothing_window,
        frozen_peak_sec=frozen_peak_sec,
    )


def _prediction_from_arrays(
    timestamps_array: np.ndarray,
    raw_scores_array: np.ndarray,
    *,
    smoothing_window: int,
    frozen_peak_sec: float,
) -> dict[str, Any]:
    timestamps = timestamps_array.astype(np.float64).tolist()
    raw_scores = raw_scores_array.astype(np.float64).tolist()
    scores = _centered_savgol_filter(raw_scores, smoothing_window)
    events = _extract_surprise_flood_events(
        timestamps=timestamps,
        scores=scores,
        gamma=0.0,
    )
    matches = [
        event
        for event in events
        if math.isclose(event.peak_sec, frozen_peak_sec, abs_tol=1e-6)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one basin for frozen peak {frozen_peak_sec}, "
            f"found {len(matches)}"
        )
    event = matches[0]
    left_index, right_index = _adjacent_minimum_indices(
        scores,
        peak_index=event.peak_index,
    )
    return {
        "peak_sec": float(event.peak_sec),
        "peak_score": float(event.peak_score),
        "base_score": float(event.base_score),
        "persistence": float(event.persistence),
        "merge_sec": event.merge_sec,
        "is_global_peak": bool(event.is_global_peak),
        "variants": {
            "persistence_merge": _interval(
                float(event.start_sec),
                float(event.end_sec),
            ),
            "adjacent_local_minima": _interval(
                float(timestamps[left_index]),
                float(timestamps[right_index]),
            ),
        },
    }


def _write_summary(
    completed_rows: dict[str, list[dict[str, Any]]],
    *,
    categories: Sequence[str],
    output_root: Path,
    bootstrap_samples: int,
    seed: int,
) -> None:
    all_rows = [
        row for category in categories for row in completed_rows[category]
    ]
    category_summaries = {
        category: _evaluate(completed_rows[category])
        for category in categories
    }
    overall = _evaluate(all_rows)
    overall["hierarchical_bootstrap_95ci"] = _hierarchical_bootstrap(
        all_rows,
        samples=bootstrap_samples,
        seed=seed,
    )
    summary = {
        "protocol": {
            "population": "category-positive episode-query rows",
            "rank": 1,
            "persistence_merge": (
                "First left/right crossings of the selected peak's "
                "persistence death (merge) level; no width guardrail"
            ),
            "adjacent_local_minima": (
                "Nearest local-minimum timestamps to the left and right of "
                "the selected peak; trajectory boundaries are fallbacks"
            ),
            "curve": (
                "Configured Savitzky-Golay-smoothed ECOD aggregate used for "
                "the frozen persistence ranking"
            ),
            "bootstrap": (
                "Tasks resampled first, then physical episodes within each "
                "sampled task; all category-query rows remain clustered"
            ),
            "bootstrap_samples": bootstrap_samples,
            "task_count": len({row["task_name"] for row in all_rows}),
            "physical_episode_count": len(
                {row["bundle_id"] for row in all_rows}
            ),
            "category_query_count": len(all_rows),
        },
        "overall": overall,
        "categories": category_summaries,
    }
    _write_json_atomic(output_root / "seven_category_summary.json", summary)
    print(json.dumps(summary["overall"], indent=2, sort_keys=True))


def _adjacent_minimum_indices(
    scores: Sequence[float],
    *,
    peak_index: int,
) -> tuple[int, int]:
    minima = _local_maxima_indices(
        [-float(value) for value in scores],
        include_boundary=True,
    )
    left = max((index for index in minima if index < peak_index), default=0)
    right = min(
        (index for index in minima if index > peak_index),
        default=len(scores) - 1,
    )
    return left, right


def _interval(start_sec: float, end_sec: float) -> dict[str, float]:
    return {
        "start_sec": start_sec,
        "end_sec": end_sec,
        "width_sec": max(0.0, end_sec - start_sec),
    }


def _evaluate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method in METHODS:
        output[method] = {}
        for variant in VARIANTS:
            ious = []
            widths = []
            for row in rows:
                prediction = row["methods"][method]["variants"][variant]
                predicted = (
                    float(prediction["start_sec"]),
                    float(prediction["end_sec"]),
                )
                targets = [
                    (float(item["start_sec"]), float(item["end_sec"]))
                    for item in row["ground_intervals"]
                ]
                ious.append(
                    max(
                        (temporal_iou(predicted, target) for target in targets),
                        default=0.0,
                    )
                )
                widths.append(float(prediction["width_sec"]))
            output[method][variant] = _scores(ious, widths)
    return output


def _scores(
    ious: Sequence[float],
    widths: Sequence[float] | None = None,
) -> dict[str, float | int | None]:
    return {
        "count": len(ious),
        "r1_tiou_0.3": _threshold_rate(ious, 0.3),
        "r1_tiou_0.5": _threshold_rate(ious, 0.5),
        "r1_tiou_0.7": _threshold_rate(ious, 0.7),
        "miou": float(np.mean(ious)) if ious else None,
        "mean_width_sec": (
            float(np.mean(widths)) if widths is not None and widths else None
        ),
        "median_width_sec": (
            float(np.median(widths)) if widths is not None and widths else None
        ),
    }


def _threshold_rate(
    values: Sequence[float],
    threshold: float,
) -> float | None:
    if not values:
        return None
    return sum(value >= threshold for value in values) / len(values)


def _hierarchical_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    task_episodes: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        task_episodes[str(row["task_name"])][str(row["bundle_id"])].append(
            row
        )
    tasks = list(task_episodes)
    rng = np.random.default_rng(seed)
    distributions = {
        method: {
            variant: {name: [] for name in SCORE_NAMES}
            for variant in VARIANTS
        }
        for method in METHODS
    }
    for _ in range(samples):
        sampled_rows = []
        for task_index in rng.integers(0, len(tasks), len(tasks)):
            episodes = list(task_episodes[tasks[task_index]].values())
            for episode_index in rng.integers(
                0,
                len(episodes),
                len(episodes),
            ):
                sampled_rows.extend(episodes[episode_index])
        scored = _evaluate(sampled_rows)
        for method in METHODS:
            for variant in VARIANTS:
                for name in SCORE_NAMES:
                    distributions[method][variant][name].append(
                        float(scored[method][variant][name])
                    )
    return {
        method: {
            variant: {
                name: [
                    float(np.percentile(values, 2.5)),
                    float(np.percentile(values, 97.5)),
                ]
                for name, values in metrics.items()
            }
            for variant, metrics in variants.items()
        }
        for method, variants in distributions.items()
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_jsonl_atomic(
    path: Path,
    rows: Sequence[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
