"""Evaluate persistence using physical smoothing windows in seconds."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.events.metric_selector import (
    _centered_savgol_filter,
    smoothing_window_samples_for_seconds,
)
from pathologist.metrics import CachedVLMYesNoMetric, ECODSurpriseScorer, MetricEngine
from pathologist.schemas.metrics import MetricProfile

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
DEFAULT_WINDOWS_SEC = (0.25, 0.5, 1.0, 2.0)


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
        "--smoothing-window-sec",
        action="append",
        type=float,
        dest="windows_sec",
    )
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def window_key(window_sec: float) -> str:
    return f"{float(window_sec):g}"


def _curve_path(root: Path, episode: Episode) -> Path:
    return (
        root
        / "curves"
        / episode.task_name
        / f"{episode.bundle_id}.npz"
    )


def _method_config_with_window(
    method_config: dict[str, Any],
    window_sec: float,
) -> dict[str, Any]:
    output = copy.deepcopy(method_config)
    output["selector"]["surprise_flood"]["smoothing_window_sec"] = float(
        window_sec
    )
    return output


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
    windows_sec: Sequence[float],
    robot_downsample_hz: float,
    resume: bool,
) -> list[dict[str, Any]]:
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
        method_profiles: dict[str, MetricProfile] = {}
        method_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        curve_arrays: dict[str, np.ndarray] = {}
        for method in METHODS:
            method_profile = ECODSurpriseScorer(
                config=method_configs[method]
            ).append_to_profile(
                MetricProfile(
                    bundle_id=base_profile.bundle_id,
                    metrics=list(base_profile.metrics),
                    global_events=list(base_profile.global_events),
                    metadata=dict(base_profile.metadata),
                )
            )
            aggregate = next(
                metric
                for metric in method_profile.metrics
                if metric.name == "ecod_aggregate_score"
            )
            times = np.asarray(
                [float(sample.timestamp_sec) for sample in aggregate.samples],
                dtype=np.float64,
            )
            scores = np.asarray(
                [float(sample.value) for sample in aggregate.samples],
                dtype=np.float64,
            )
            method_profiles[method] = method_profile
            method_curves[method] = (times, scores)
            curve_arrays[f"{method}_timestamp_sec"] = times
            curve_arrays[f"{method}_raw_ecod_score"] = scores

        window_outputs: dict[str, Any] = {}
        for window_sec in windows_sec:
            key = window_key(window_sec)
            peaks_by_method = {}
            effective_windows = {}
            for method in METHODS:
                times, scores = method_curves[method]
                sample_window = smoothing_window_samples_for_seconds(
                    times.tolist(),
                    window_sec,
                )
                effective_windows[method] = {
                    "sample_count": sample_window,
                    "median_dt_sec": (
                        float(np.median(np.diff(times)))
                        if len(times) > 1
                        else None
                    ),
                }
                method_config = _method_config_with_window(
                    method_configs[method],
                    window_sec,
                )
                proposals = _selector(method_config, 0).select(
                    method_profiles[method],
                    trajectory_bundle=None,
                )
                peaks_by_method[method] = _serialize_proposals(proposals)
                prefix = f"window_{key}_{method}"
                curve_arrays[f"{prefix}_smoothed_score"] = np.asarray(
                    _centered_savgol_filter(
                        scores.tolist(),
                        sample_window,
                    ),
                    dtype=np.float64,
                )
                curve_arrays[f"{prefix}_peak_sec"] = np.asarray(
                    [item["time_sec"] for item in peaks_by_method[method]],
                    dtype=np.float64,
                )
                curve_arrays[f"{prefix}_persistence"] = np.asarray(
                    [item["persistence"] for item in peaks_by_method[method]],
                    dtype=np.float64,
                )
            window_outputs[key] = {
                "peaks": peaks_by_method,
                "effective_windows": effective_windows,
            }
        write_npz_atomic(_curve_path(output_root, episode), **curve_arrays)
        row = {
            "category": category,
            "task_name": episode.task_name,
            "bundle_id": episode.bundle_id,
            "duration_sec": float(episode.duration_sec),
            "ground_intervals": frozen["ground_intervals"],
            "windows": window_outputs,
        }
        _append_jsonl(output_path, row)
        rows.append(row)
        print(
            f"[{category}] second smoothing {episode_index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}",
            flush=True,
        )
    return rows


def _evaluation_rows(
    rows: Sequence[dict[str, Any]],
    window_sec: float,
) -> list[dict[str, Any]]:
    key = window_key(window_sec)
    return [
        {
            "category": row["category"],
            "task_name": row["task_name"],
            "bundle_id": row["bundle_id"],
            "duration_sec": row["duration_sec"],
            "ground_intervals": row["ground_intervals"],
            "peaks": {
                method: row["windows"][key]["peaks"][method][:5]
                for method in METHODS
            },
        }
        for row in rows
    ]


def evaluate_category(
    *,
    category: str,
    rows: Sequence[dict[str, Any]],
    windows_sec: Sequence[float],
    bootstrap_samples: int,
    seed: int,
    vlm_source_description: str = "dense 1 s VLM cache",
) -> dict[str, Any]:
    table = {}
    effective_windows: dict[str, Any] = {}
    for window_index, window_sec in enumerate(windows_sec):
        key = window_key(window_sec)
        evaluation_rows = _evaluation_rows(rows, window_sec)
        table[key] = {}
        effective_windows[key] = {}
        for method_index, method in enumerate(METHODS):
            metrics = _score_rows(evaluation_rows, method_name=method)
            metrics["bootstrap_95ci"] = _bootstrap_metrics(
                evaluation_rows,
                method_name=method,
                samples=bootstrap_samples,
                seed=seed + window_index * 10 + method_index,
            )
            table[key][method] = metrics
            counts = [
                int(
                    row["windows"][key]["effective_windows"][method][
                        "sample_count"
                    ]
                )
                for row in rows
            ]
            effective_windows[key][method] = {
                "median_sample_count": float(np.median(counts)),
                "min_sample_count": min(counts),
                "max_sample_count": max(counts),
            }
    return {
        "protocol": {
            "category": category,
            "population": "category-positive episodes",
            "requested_smoothing_windows_sec": list(windows_sec),
            "conversion": (
                "Round window_sec / median positive timestamp spacing, then "
                "increase even counts to the next odd count"
            ),
            "filter": "centered Savitzky-Golay, polynomial order 3",
            "frozen_components": [
                vlm_source_description,
                "telemetry metrics",
                "ECOD scores",
                "group aggregation",
                "persistence settings except smoothing duration",
                "top_k=5",
            ],
        },
        "event_episode_count": len(rows),
        "effective_smoothing_sample_counts": effective_windows,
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
    windows_sec: Sequence[float],
) -> dict[str, Any]:
    metric_names = ("trajectory_hit_at_1", "trajectory_hit_at_5")
    categories = [
        str(summary["protocol"]["category"]) for summary in summaries
    ]
    category_table = {}
    for category, summary in zip(categories, summaries):
        category_table[category] = {
            "legacy_10_samples": {
                method: {
                    name: float(reference[(category, method)][name])
                    for name in metric_names
                }
                for method in METHODS
            }
        }
        for window_sec in windows_sec:
            key = window_key(window_sec)
            category_table[category][key] = {
                method: {
                    name: float(summary["table"][key][method][name])
                    for name in metric_names
                }
                for method in METHODS
            }
    total_episodes = sum(
        int(summary["event_episode_count"]) for summary in summaries
    )
    variants = ("legacy_10_samples", *map(window_key, windows_sec))
    weighted = {}
    macro = {}
    for variant in variants:
        weighted[variant] = {}
        macro[variant] = {}
        for method in METHODS:
            weighted[variant][method] = {
                name: sum(
                    int(summary["event_episode_count"])
                    * category_table[category][variant][method][name]
                    for category, summary in zip(categories, summaries)
                )
                / total_episodes
                for name in metric_names
            }
            macro[variant][method] = {
                name: float(
                    np.mean(
                        [
                            category_table[category][variant][method][name]
                            for category in categories
                        ]
                    )
                )
                for name in metric_names
            }
    return {
        "protocol": {
            "episode_count": total_episodes,
            "category_count": len(categories),
            "overall_primary": "episode_weighted_average",
        },
        "episode_weighted_average": weighted,
        "macro_average": macro,
        "categories": category_table,
        "effective_smoothing_sample_counts": {
            summary["protocol"]["category"]: summary[
                "effective_smoothing_sample_counts"
            ]
            for summary in summaries
        },
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    windows_sec = tuple(
        sorted(set(args.windows_sec or DEFAULT_WINDOWS_SEC))
    )
    if any(window < 0 for window in windows_sec):
        raise ValueError("smoothing windows must be non-negative")
    episodes = discover_episodes(base["data_root"])
    external_output = Path(base["output_root"]).expanduser().resolve()
    category_root = external_output / "category_evaluation"
    output_root = external_output / "smoothing_seconds_ablation"
    summaries = []
    for category_index, category in enumerate(categories):
        frozen_rows = _read_jsonl(
            category_root / category / "ranked_peaks.jsonl"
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
        category_output = output_root / category
        rows = run_category(
            category,
            episodes=category_episodes,
            frozen_rows=frozen_rows,
            experiment=experiment,
            frame_cache_root=Path(base["frame_cache_root"]),
            vlm_cache_root=(
                external_output / "vlm_scores_by_category" / category
            ),
            output_root=category_output,
            windows_sec=windows_sec,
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
            windows_sec=windows_sec,
            bootstrap_samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"])
            + category_index * 100,
        )
        _write_json_atomic(category_output / "evaluation.json", summary)
        summaries.append(summary)
        print(
            f"RESULT {category}: "
            + " ".join(
                (
                    f"{window_key(window)}s "
                    f"VLM-H1={summary['table'][window_key(window)]['vlm_only']['trajectory_hit_at_1']:.3f} "
                    f"Fusion-H1={summary['table'][window_key(window)]['telemetry_vlm']['trajectory_hit_at_1']:.3f}"
                )
                for window in windows_sec
            ),
            flush=True,
        )
    reference = _reference_table(
        category_root / "seven_category_summary.json"
    )
    _write_json_atomic(
        output_root / "seven_category_summary.json",
        build_summary(
            summaries,
            reference=reference,
            windows_sec=windows_sec,
        ),
    )


if __name__ == "__main__":
    main()
