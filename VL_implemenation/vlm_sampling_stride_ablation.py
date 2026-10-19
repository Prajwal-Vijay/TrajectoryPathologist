"""Cache-only 2 s/4 s VLM sampling ablation with frozen ECOD and persistence."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.events.metric_selector import _centered_savgol_filter
from pathologist.metrics import CachedVLMYesNoMetric, ECODSurpriseScorer, MetricEngine
from pathologist.schemas.metrics import MetricProfile, MetricResult

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import (
    VLM_METRIC_NAME,
    _append_jsonl,
    _bootstrap_metrics,
    _cached_camera_refs,
    _metric_computers,
    _method_configs,
    _read_jsonl,
    _score_rows,
    _selector,
    _write_json_atomic,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)
from VL_implemenation.sparse_coarse_to_fine import write_npz_atomic


METHODS = ("vlm_only", "telemetry_vlm")
STRIDES_SEC = (2, 4)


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
    parser.add_argument(
        "--stride-sec",
        action="append",
        type=int,
        dest="strides_sec",
    )
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def subsample_metric(
    metric: MetricResult,
    factor: int,
) -> tuple[MetricResult, list[int]]:
    """Keep every factor-th sample plus the original final coverage sample."""
    if factor <= 0:
        raise ValueError("subsampling factor must be positive")
    if not metric.samples:
        return replace(metric, samples=[]), []
    indices = list(range(0, len(metric.samples), factor))
    if indices[-1] != len(metric.samples) - 1:
        indices.append(len(metric.samples) - 1)
    metadata = dict(metric.metadata)
    metadata.update(
        {
            "subsample_factor": factor,
            "source_sample_count": len(metric.samples),
            "subsampled_sample_count": len(indices),
            "subsampled_source_indices": indices,
        }
    )
    return (
        replace(
            metric,
            samples=[metric.samples[index] for index in indices],
            metadata=metadata,
        ),
        indices,
    )


def _profile_with_subsampled_vlm(
    base_profile: MetricProfile,
    factor: int,
) -> tuple[MetricProfile, list[int]]:
    metrics = []
    selected_indices: list[int] = []
    for metric in base_profile.metrics:
        if metric.name == VLM_METRIC_NAME:
            metric, selected_indices = subsample_metric(metric, factor)
        metrics.append(metric)
    return (
        MetricProfile(
            bundle_id=base_profile.bundle_id,
            metrics=metrics,
            global_events=list(base_profile.global_events),
            metadata=dict(base_profile.metadata),
        ),
        selected_indices,
    )


def _curve_path(
    root: Path,
    episode: Episode,
) -> Path:
    return (
        root
        / "curves"
        / episode.task_name
        / f"{episode.bundle_id}.npz"
    )


def _serialize_proposals(proposals: Sequence[Any]) -> list[dict[str, float]]:
    return [
        {
            "rank": rank,
            "time_sec": float(proposal.metadata["peak_sec"]),
            "persistence": float(proposal.metadata["persistence"]),
            "peak_score": float(proposal.metadata["peak_score"]),
        }
        for rank, proposal in enumerate(proposals, start=1)
    ]


def run_category(
    category: str,
    *,
    episodes: Sequence[Episode],
    frozen_rows: Sequence[dict[str, Any]],
    experiment: dict[str, Any],
    frame_cache_root: Path,
    vlm_cache_root: Path,
    output_root: Path,
    strides_sec: Sequence[int],
    robot_downsample_hz: float,
    resume: bool,
) -> list[dict[str, Any]]:
    """Recompute CPU curves and persistence after VLM sample subsampling."""
    telemetry_names = [
        str(name)
        for name in experiment["categories"][category]["telemetry_metrics"]
    ]
    metrics = _metric_computers(telemetry_names)
    metrics.append(CachedVLMYesNoMetric(VLM_METRIC_NAME))
    engine = MetricEngine(
        metrics=metrics,
        config={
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
        },
    )
    method_configs = _method_configs(telemetry_names, experiment=experiment)
    frozen_lookup = {
        str(row["bundle_id"]): row
        for row in frozen_rows
        if row.get("ground_intervals")
    }
    output_path = output_root / "ranked_peaks.jsonl"
    existing = _read_jsonl(output_path) if resume else []
    completed = {str(row["bundle_id"]) for row in existing}
    if not resume and output_path.exists():
        output_path.unlink()
    rows = list(existing)
    adapter = ABC130KBundleAdapter()
    needs_visual = "visual_flow" in telemetry_names
    for episode_index, episode in enumerate(episodes, start=1):
        frozen = frozen_lookup.get(episode.bundle_id)
        if frozen is None or episode.bundle_id in completed:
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
        vlm_metric = next(
            metric
            for metric in base_profile.metrics
            if metric.name == VLM_METRIC_NAME
        )
        stride_outputs: dict[str, Any] = {}
        curve_arrays: dict[str, np.ndarray] = {}
        sample_counts = {"1": len(vlm_metric.samples)}
        for stride_sec in strides_sec:
            profile, selected_indices = _profile_with_subsampled_vlm(
                base_profile,
                stride_sec,
            )
            sample_counts[str(stride_sec)] = len(selected_indices)
            method_peaks = {}
            for method in METHODS:
                method_config = method_configs[method]
                scored = ECODSurpriseScorer(
                    config=method_config
                ).append_to_profile(
                    MetricProfile(
                        bundle_id=profile.bundle_id,
                        metrics=list(profile.metrics),
                        global_events=list(profile.global_events),
                        metadata=dict(profile.metadata),
                    )
                )
                aggregate = next(
                    (
                        metric
                        for metric in scored.metrics
                        if metric.name == "ecod_aggregate_score"
                    ),
                    None,
                )
                proposals = _selector(method_config, 0).select(
                    scored,
                    trajectory_bundle=None,
                )
                method_peaks[method] = _serialize_proposals(proposals)
                if aggregate is not None and aggregate.samples:
                    times = np.asarray(
                        [
                            float(sample.timestamp_sec)
                            for sample in aggregate.samples
                        ],
                        dtype=np.float64,
                    )
                    values = np.asarray(
                        [float(sample.value) for sample in aggregate.samples],
                        dtype=np.float64,
                    )
                    smoothing_window = int(
                        method_config["selector"]["surprise_flood"][
                            "smoothing_window"
                        ]
                    )
                    smoothed = np.asarray(
                        _centered_savgol_filter(
                            values.tolist(),
                            smoothing_window,
                        ),
                        dtype=np.float64,
                    )
                else:
                    times = np.asarray([], dtype=np.float64)
                    values = np.asarray([], dtype=np.float64)
                    smoothed = np.asarray([], dtype=np.float64)
                prefix = f"stride_{stride_sec}_{method}"
                curve_arrays[f"{prefix}_timestamp_sec"] = times
                curve_arrays[f"{prefix}_ecod_score"] = values
                curve_arrays[f"{prefix}_smoothed_score"] = smoothed
                curve_arrays[f"{prefix}_peak_sec"] = np.asarray(
                    [item["time_sec"] for item in method_peaks[method]],
                    dtype=np.float64,
                )
                curve_arrays[f"{prefix}_persistence"] = np.asarray(
                    [item["persistence"] for item in method_peaks[method]],
                    dtype=np.float64,
                )
            stride_outputs[str(stride_sec)] = {"peaks": method_peaks}
        write_npz_atomic(_curve_path(output_root, episode), **curve_arrays)
        row = {
            "category": category,
            "task_name": episode.task_name,
            "bundle_id": episode.bundle_id,
            "duration_sec": float(episode.duration_sec),
            "ground_intervals": frozen["ground_intervals"],
            "vlm_sample_counts": sample_counts,
            "strides": stride_outputs,
        }
        _append_jsonl(output_path, row)
        rows.append(row)
        print(
            f"[{category}] stride ablation {episode_index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}",
            flush=True,
        )
    return rows


def _evaluation_rows(
    rows: Sequence[dict[str, Any]],
    stride_sec: int,
) -> list[dict[str, Any]]:
    return [
        {
            "category": row["category"],
            "task_name": row["task_name"],
            "bundle_id": row["bundle_id"],
            "duration_sec": row["duration_sec"],
            "ground_intervals": row["ground_intervals"],
            "peaks": {
                method: row["strides"][str(stride_sec)]["peaks"][method][:5]
                for method in METHODS
            },
        }
        for row in rows
    ]


def evaluate_category(
    *,
    category: str,
    rows: Sequence[dict[str, Any]],
    strides_sec: Sequence[int],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    table = {}
    for stride_index, stride_sec in enumerate(strides_sec):
        evaluation_rows = _evaluation_rows(rows, stride_sec)
        table[str(stride_sec)] = {}
        for method_index, method in enumerate(METHODS):
            metrics = _score_rows(evaluation_rows, method_name=method)
            metrics["bootstrap_95ci"] = _bootstrap_metrics(
                evaluation_rows,
                method_name=method,
                samples=bootstrap_samples,
                seed=seed + stride_index * 10 + method_index,
            )
            table[str(stride_sec)][method] = metrics
    source_count = sum(
        int(row["vlm_sample_counts"]["1"]) for row in rows
    )
    counts = {
        str(stride_sec): sum(
            int(row["vlm_sample_counts"][str(stride_sec)]) for row in rows
        )
        for stride_sec in strides_sec
    }
    return {
        "protocol": {
            "category": category,
            "population": "category-positive episodes",
            "source_vlm_stride_sec": 1,
            "subsampled_vlm_strides_sec": list(strides_sec),
            "subsampling_rule": (
                "Keep cache indices 0, stride, 2*stride, ... and append the "
                "original final coverage window when absent"
            ),
            "frozen_components": [
                "VLM margins",
                "telemetry metrics",
                "ECOD settings",
                "grouped aggregation",
                "Savitzky-Golay smoothing",
                "persistence selector",
                "top_k=5",
            ],
        },
        "event_episode_count": len(rows),
        "vlm_call_counts": {
            "1": source_count,
            **counts,
        },
        "vlm_call_fraction": {
            stride: count / source_count if source_count else None
            for stride, count in counts.items()
        },
        "table": table,
    }


def _reference_table(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        (str(row["category"]), str(row["method"])): row
        for row in payload["rows"]
        if row["method"] in METHODS
    }


def build_summary(
    summaries: Sequence[dict[str, Any]],
    *,
    reference: dict[tuple[str, str], dict[str, Any]],
    strides_sec: Sequence[int],
) -> dict[str, Any]:
    metrics = ("trajectory_hit_at_1", "trajectory_hit_at_5")
    categories = [
        str(summary["protocol"]["category"]) for summary in summaries
    ]
    all_strides = (1, *strides_sec)
    category_table: dict[str, Any] = {}
    for category, summary in zip(categories, summaries):
        category_table[category] = {"1": {}}
        for method in METHODS:
            category_table[category]["1"][method] = {
                name: float(reference[(category, method)][name])
                for name in metrics
            }
        for stride_sec in strides_sec:
            category_table[category][str(stride_sec)] = {
                method: {
                    name: float(
                        summary["table"][str(stride_sec)][method][name]
                    )
                    for name in metrics
                }
                for method in METHODS
            }

    macro = {}
    weighted = {}
    total_episodes = sum(
        int(summary["event_episode_count"]) for summary in summaries
    )
    for stride_sec in all_strides:
        stride_key = str(stride_sec)
        macro[stride_key] = {}
        weighted[stride_key] = {}
        for method in METHODS:
            macro[stride_key][method] = {
                name: float(
                    np.mean(
                        [
                            category_table[category][stride_key][method][name]
                            for category in categories
                        ]
                    )
                )
                for name in metrics
            }
            weighted[stride_key][method] = {
                name: sum(
                    int(summary["event_episode_count"])
                    * category_table[category][stride_key][method][name]
                    for category, summary in zip(categories, summaries)
                )
                / total_episodes
                for name in metrics
            }
    source_calls = sum(
        int(summary["vlm_call_counts"]["1"]) for summary in summaries
    )
    calls = {
        "1": source_calls,
        **{
            str(stride_sec): sum(
                int(summary["vlm_call_counts"][str(stride_sec)])
                for summary in summaries
            )
            for stride_sec in strides_sec
        },
    }
    return {
        "protocol": {
            "episode_count": total_episodes,
            "category_count": len(categories),
            "overall_primary": "episode_weighted_average",
        },
        "vlm_call_counts": calls,
        "vlm_call_fraction": {
            stride: count / source_calls
            for stride, count in calls.items()
        },
        "episode_weighted_average": weighted,
        "macro_average": macro,
        "categories": category_table,
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    strides_sec = tuple(
        sorted(set(args.strides_sec or STRIDES_SEC))
    )
    if any(stride <= 1 for stride in strides_sec):
        raise ValueError("ablation strides must be integers greater than one")
    episodes = discover_episodes(base["data_root"])
    external_output = Path(base["output_root"]).expanduser().resolve()
    category_evaluation_root = external_output / "category_evaluation"
    output_root = external_output / "vlm_sampling_stride_ablation"
    summaries = []
    for category_index, category in enumerate(categories):
        frozen_rows = _read_jsonl(
            category_evaluation_root / category / "ranked_peaks.jsonl"
        )
        positive_ids = {
            str(row["bundle_id"])
            for row in frozen_rows
            if row.get("ground_intervals")
        }
        category_episodes = [
            episode
            for episode in episodes
            if episode.bundle_id in positive_ids
        ]
        if args.limit is not None:
            category_episodes = category_episodes[: args.limit]
        category_root = output_root / category
        rows = run_category(
            category,
            episodes=category_episodes,
            frozen_rows=frozen_rows,
            experiment=experiment,
            frame_cache_root=Path(base["frame_cache_root"]),
            vlm_cache_root=(
                external_output / "vlm_scores_by_category" / category
            ),
            output_root=category_root,
            strides_sec=strides_sec,
            robot_downsample_hz=args.robot_downsample_hz,
            resume=not args.no_resume,
        )
        if args.limit is not None:
            allowed = {episode.bundle_id for episode in category_episodes}
            rows = [
                row for row in rows if str(row["bundle_id"]) in allowed
            ]
        summary = evaluate_category(
            category=category,
            rows=rows,
            strides_sec=strides_sec,
            bootstrap_samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"])
            + category_index * 100,
        )
        _write_json_atomic(category_root / "evaluation.json", summary)
        summaries.append(summary)
        print(
            f"RESULT {category}: "
            + " ".join(
                (
                    f"{stride}s "
                    f"VLM-H1={summary['table'][str(stride)]['vlm_only']['trajectory_hit_at_1']:.3f} "
                    f"Fusion-H1={summary['table'][str(stride)]['telemetry_vlm']['trajectory_hit_at_1']:.3f}"
                )
                for stride in strides_sec
            ),
            flush=True,
        )
    reference = _reference_table(
        category_evaluation_root / "seven_category_summary.json"
    )
    _write_json_atomic(
        output_root / "seven_category_summary.json",
        build_summary(
            summaries,
            reference=reference,
            strides_sec=strides_sec,
        ),
    )


if __name__ == "__main__":
    main()
