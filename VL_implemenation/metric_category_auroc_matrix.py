"""Build an ECOD AUROC matrix for every default metric and ABC category."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.events.metric_selector import (
    _centered_savgol_filter,
    smoothing_window_samples_for_seconds,
)
from pathologist.metrics import ECODSurpriseScorer, MetricEngine
from pathologist.metrics.engine import default_metric_computers
from pathologist.schemas.metrics import MetricProfile

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import _cached_camera_refs
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
)
from VL_implemenation.direct_vlm_telemetry_soft_gate import (
    within_episode_timestep_auroc,
)
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


SMOOTHING_SEC = 0.5
DENSE_VLM_NAME = "dense_vlm_category_margin"


def summarize_auroc_values(
    values: Sequence[float],
) -> dict[str, float | int | None]:
    clean = [float(value) for value in values if np.isfinite(value)]
    return {
        "valid_episode_count": len(clean),
        "mean": float(np.mean(clean)) if clean else None,
        "median": float(np.median(clean)) if clean else None,
        "below_0_5_count": sum(value < 0.5 for value in clean),
        "below_0_5_rate": (
            sum(value < 0.5 for value in clean) / len(clean)
            if clean
            else None
        ),
    }


def metric_ecod_curve(
    metric: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pipeline's one-feature max-tail ECOD aggregate."""

    if not metric.samples:
        return np.asarray([]), np.asarray([])
    config = {
        "surprise": {
            "enabled": True,
            "source_metrics": [metric.name],
            "aggregation_reduction": "sum",
        }
    }
    profile = ECODSurpriseScorer(config=config).append_to_profile(
        MetricProfile(
            bundle_id="metric_auroc",
            metrics=[metric],
            global_events=[],
        )
    )
    aggregate = next(
        (
            result
            for result in profile.metrics
            if result.name == "ecod_aggregate_score"
        ),
        None,
    )
    if aggregate is None or not aggregate.samples:
        return np.asarray([]), np.asarray([])
    times = np.asarray(
        [float(sample.timestamp_sec) for sample in aggregate.samples],
        dtype=np.float64,
    )
    scores = np.asarray(
        [float(sample.value) for sample in aggregate.samples],
        dtype=np.float64,
    )
    finite = np.isfinite(times) & np.isfinite(scores)
    return times[finite], scores[finite]


def episode_metric_aurocs(
    episode: Episode,
    *,
    assignments: dict[str, list[dict[str, Any]]],
    categories: Sequence[str],
    engine: MetricEngine,
    adapter: ABC130KBundleAdapter,
    frame_cache_root: Path,
    frame_rate: float,
    robot_downsample_hz: float,
) -> dict[str, Any]:
    bundle = adapter.load(
        episode.episode_path,
        episode.annotation_path,
        extract_frames=False,
        robot_downsample_hz=robot_downsample_hz,
    )
    bundle.camera_frames = _cached_camera_refs(
        episode,
        frame_cache_root=frame_cache_root,
        frame_rate=frame_rate,
    )
    profile = engine.compute(bundle)
    category_intervals = {
        category: [
            {
                "start_sec": float(item["start_sec"]),
                "end_sec": float(item["end_sec"]),
            }
            for item in assignments.get(episode.bundle_id, [])
            if item["category"] == category
        ]
        for category in categories
    }
    output = {
        "task_name": episode.task_name,
        "bundle_id": episode.bundle_id,
        "duration_sec": episode.duration_sec,
        "metrics": {},
    }
    for metric in profile.metrics:
        times, raw = metric_ecod_curve(metric)
        if len(times) >= 2:
            window = smoothing_window_samples_for_seconds(
                times.tolist(),
                SMOOTHING_SEC,
            )
            smoothed = np.asarray(
                _centered_savgol_filter(
                    raw.tolist(),
                    window_length=window,
                ),
                dtype=np.float64,
            )
        else:
            window = 1
            smoothed = raw.copy()
        raw_aurocs = {}
        smoothed_aurocs = {}
        for category, intervals in category_intervals.items():
            if not intervals:
                continue
            raw_aurocs[category] = within_episode_timestep_auroc(
                times,
                raw,
                intervals,
            )
            smoothed_aurocs[category] = within_episode_timestep_auroc(
                times,
                smoothed,
                intervals,
            )
        output["metrics"][metric.name] = {
            "available": bool(
                metric.metadata.get("available", True)
            )
            and len(times) >= 2,
            "sample_count": len(times),
            "smoothing_window_samples": window,
            "raw_auroc": raw_aurocs,
            "smoothed_0_5s_auroc": smoothed_aurocs,
        }
    return output


def dense_vlm_aurocs(
    category: str,
    *,
    rows: Sequence[dict[str, Any]],
    diagnostic_root: Path,
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        intervals = row.get("ground_intervals", [])
        if not intervals:
            continue
        path = (
            diagnostic_root
            / category
            / "diagnostic_curves"
            / str(row["task_name"])
            / f"{row['bundle_id']}.npz"
        )
        with np.load(path, allow_pickle=False) as cached:
            times = np.asarray(
                cached["vlm_center_sec"], dtype=np.float64
            )
            margins = np.asarray(
                cached["vlm_margin"], dtype=np.float64
            )
        from pathologist.metrics.surprise import ecod_scores

        raw = np.asarray(
            ecod_scores(margins.tolist()).right_tail_scores,
            dtype=np.float64,
        )
        window = smoothing_window_samples_for_seconds(
            times.tolist(),
            SMOOTHING_SEC,
        )
        smoothed = np.asarray(
            _centered_savgol_filter(raw.tolist(), window_length=window),
            dtype=np.float64,
        )
        output.append(
            {
                "task_name": row["task_name"],
                "bundle_id": row["bundle_id"],
                "raw": within_episode_timestep_auroc(
                    times, raw, intervals
                ),
                "smoothed": within_episode_timestep_auroc(
                    times, smoothed, intervals
                ),
            }
        )
    return output


def build_matrix(
    episode_rows: Sequence[dict[str, Any]],
    *,
    categories: Sequence[str],
    metric_names: Sequence[str],
    dense_vlm: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    matrices: dict[str, dict[str, dict[str, Any]]] = {
        "raw": {},
        "smoothed_0_5s": {},
    }
    for category in categories:
        matrices["raw"][category] = {}
        matrices["smoothed_0_5s"][category] = {}
        for metric_name in metric_names:
            raw_values = []
            smooth_values = []
            for row in episode_rows:
                metric = row["metrics"].get(metric_name, {})
                raw = metric.get("raw_auroc", {}).get(category)
                smoothed = metric.get(
                    "smoothed_0_5s_auroc", {}
                ).get(category)
                if raw is not None:
                    raw_values.append(float(raw))
                if smoothed is not None:
                    smooth_values.append(float(smoothed))
            matrices["raw"][category][metric_name] = (
                summarize_auroc_values(raw_values)
            )
            matrices["smoothed_0_5s"][category][metric_name] = (
                summarize_auroc_values(smooth_values)
            )
        vlm_rows = dense_vlm[category]
        matrices["raw"][category][DENSE_VLM_NAME] = (
            summarize_auroc_values(
                [
                    float(row["raw"])
                    for row in vlm_rows
                    if row["raw"] is not None
                ]
            )
        )
        matrices["smoothed_0_5s"][category][DENSE_VLM_NAME] = (
            summarize_auroc_values(
                [
                    float(row["smoothed"])
                    for row in vlm_rows
                    if row["smoothed"] is not None
                ]
            )
        )
    return matrices


def write_matrix_csv(
    path: Path,
    matrix: dict[str, dict[str, dict[str, Any]]],
    *,
    categories: Sequence[str],
    metric_names: Sequence[str],
    field: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment_type", *metric_names])
        for category in categories:
            writer.writerow(
                [
                    category,
                    *[
                        matrix[category][metric].get(field)
                        for metric in metric_names
                    ],
                ]
            )
    temporary.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = list(experiment["categories"])
    metrics = default_metric_computers()
    metric_names = [metric.name for metric in metrics]
    engine = MetricEngine(
        metrics=metrics,
        config={
            "metrics": {
                "action_discontinuity": {
                    "ignored_dimensions": [],
                },
                "visual_flow": dict(experiment["visual_flow"]),
            },
            "surprise": {"enabled": False},
        },
    )
    episodes = discover_episodes(config["data_root"])
    if args.limit is not None:
        episodes = episodes[: args.limit]
    if args.num_shards < 1:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    all_episodes = list(episodes)
    shard_episodes = episodes[args.shard_index :: args.num_shards]
    assignments = assignments_by_bundle(load_segment_assignments())
    output_root = (
        Path(config["output_root"]).expanduser().resolve()
        / "metric_category_auroc_matrix"
    )
    rows_path = (
        output_root / "per_episode.jsonl"
        if args.num_shards == 1
        else output_root
        / f"per_episode.shard_{args.shard_index:02d}_of_{args.num_shards:02d}.jsonl"
    )
    existing = _read_jsonl(rows_path) if args.resume else []
    completed = {str(row["bundle_id"]) for row in existing}
    rows = list(existing)
    adapter = ABC130KBundleAdapter()
    for index, episode in enumerate(shard_episodes, start=1):
        if args.aggregate_only:
            break
        if episode.bundle_id in completed:
            continue
        row = episode_metric_aurocs(
            episode,
            assignments=assignments,
            categories=categories,
            engine=engine,
            adapter=adapter,
            frame_cache_root=Path(config["frame_cache_root"]),
            frame_rate=float(experiment["scan"]["frame_rate"]),
            robot_downsample_hz=args.robot_downsample_hz,
        )
        rows.append(row)
        _write_jsonl_atomic(rows_path, rows)
        print(
            f"metric AUROC {index}/{len(shard_episodes)} "
            f"{episode.task_name}/{episode.bundle_id}",
            flush=True,
        )
    if args.compute_only:
        return
    if args.num_shards > 1:
        rows = []
        for shard_index in range(args.num_shards):
            shard_path = (
                output_root
                / f"per_episode.shard_{shard_index:02d}_of_{args.num_shards:02d}.jsonl"
            )
            rows.extend(_read_jsonl(shard_path))
        rows_by_bundle = {str(row["bundle_id"]): row for row in rows}
        rows = [
            rows_by_bundle[episode.bundle_id]
            for episode in all_episodes
            if episode.bundle_id in rows_by_bundle
        ]
        if len(rows) != len(all_episodes):
            raise RuntimeError(
                f"Only {len(rows)}/{len(all_episodes)} sharded episodes "
                "are complete"
            )
        _write_jsonl_atomic(output_root / "per_episode.jsonl", rows)
    base_output = Path(config["output_root"]).expanduser().resolve()
    category_root = base_output / "category_evaluation"
    dense_vlm = {
        category: dense_vlm_aurocs(
            category,
            rows=[
                row
                for row in _read_jsonl(
                    category_root / category / "ranked_peaks.jsonl"
                )
                if row.get("ground_intervals")
            ],
            diagnostic_root=base_output
            / "dense_fixed_width_comparison",
        )
        for category in categories
    }
    matrices = build_matrix(
        rows,
        categories=categories,
        metric_names=metric_names,
        dense_vlm=dense_vlm,
    )
    all_metric_names = [*metric_names, DENSE_VLM_NAME]
    summary = {
        "protocol": {
            "unit": (
                "within-episode timestep AUROC, followed by unweighted "
                "mean across category-positive episodes"
            ),
            "ecod": (
                "one-feature pipeline ECOD score: maximum of left, right, "
                "and skew-tail surprise"
            ),
            "smoothing_sec": SMOOTHING_SEC,
            "interval_semantics": "half-open [start_sec, end_sec)",
            "metric_count": len(all_metric_names),
            "physical_episode_count": len(rows),
            "categories": categories,
            "metrics": all_metric_names,
            "dense_vlm_note": (
                "category-conditioned dense VLM margin uses right-tail ECOD"
            ),
        },
        "matrices": matrices,
    }
    write_json_atomic(output_root / "summary.json", summary)
    for variant, matrix in matrices.items():
        write_matrix_csv(
            output_root / f"{variant}_mean.csv",
            matrix,
            categories=categories,
            metric_names=all_metric_names,
            field="mean",
        )
        write_matrix_csv(
            output_root / f"{variant}_valid_episode_count.csv",
            matrix,
            categories=categories,
            metric_names=all_metric_names,
            field="valid_episode_count",
        )
    print(json.dumps(summary["protocol"], indent=2), flush=True)


if __name__ == "__main__":
    main()
