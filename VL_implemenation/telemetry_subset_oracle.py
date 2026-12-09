"""Exhaustive oracle over frozen telemetry subsets with cached dense VLM scores."""

from __future__ import annotations

import argparse
import copy
import json
import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.events.metric_selector import (
    _centered_savgol_filter,
    smoothing_window_samples_for_seconds,
)
from pathologist.metrics import CachedVLMYesNoMetric, ECODSurpriseScorer
from pathologist.metrics.engine import MetricEngine
from pathologist.schemas.metrics import MetricProfile, MetricResult, MetricSample

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import (
    VLM_METRIC_NAME,
    _cached_camera_refs,
    _metric_computers,
    _method_configs,
    _selector,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
)
from VL_implemenation.direct_vlm_telemetry_soft_gate import (
    top_fraction_lift,
    within_episode_timestep_auroc,
)
from VL_implemenation.prism_ablation import _score_rows
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


DEFAULT_CATEGORY = "acquire_release"
METRIC_FIELDS = (
    "trajectory_hit_at_1",
    "trajectory_hit_at_3",
    "trajectory_hit_at_5",
    "precision_at_5",
    "segment_recall_at_5",
)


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
    parser.add_argument("--category", default=DEFAULT_CATEGORY)
    parser.add_argument(
        "--objective",
        choices=("h1", "h5"),
        default="h5",
        help="Primary subset-ranking objective.",
    )
    parser.add_argument("--smoothing-sec", type=float, default=10.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument(
        "--curve-diagnostics",
        action="store_true",
        help=(
            "Compute per-episode AUROC and top-5%-timestamp lift for the "
            "H@5-selected fused curve, using cached metric profiles."
        ),
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def telemetry_subsets(metric_names: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Enumerate every subset as a deterministic bit mask."""

    names = [str(name) for name in metric_names]
    if len(names) > 15:
        raise ValueError(
            f"Refusing to enumerate 2^{len(names)} telemetry subsets; "
            "the safety limit is 15 metrics."
        )
    return [
        (
            f"subset_{mask:0{max(1, (len(names) + 3) // 4)}x}",
            [name for index, name in enumerate(names) if mask & (1 << index)],
        )
        for mask in range(1 << len(names))
    ]


def experiment_with_smoothing(
    experiment: dict[str, Any],
    *,
    smoothing_sec: float,
) -> dict[str, Any]:
    output = copy.deepcopy(experiment)
    persistence = dict(output["persistence"])
    persistence.pop("smoothing_window", None)
    persistence["smoothing_window_sec"] = float(smoothing_sec)
    output["persistence"] = persistence
    return output


def category_episodes(
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    *,
    category: str,
) -> list[Episode]:
    return [
        episode
        for episode in episodes
        if any(
            assignment["category"] == category
            for assignment in assignments.get(episode.bundle_id, [])
        )
    ]


def ground_intervals(
    episode: Episode,
    assignments: dict[str, list[dict[str, Any]]],
    *,
    category: str,
) -> list[dict[str, Any]]:
    return [
        {
            "event_type": category,
            "normalized_label": assignment["normalized_label"],
            "annotation_text": assignment["annotation_text"],
            "start_sec": float(assignment["start_sec"]),
            "end_sec": float(assignment["end_sec"]),
        }
        for assignment in assignments.get(episode.bundle_id, [])
        if assignment["category"] == category
    ]


def profile_cache_path(cache_root: Path, episode: Episode) -> Path:
    return cache_root / episode.task_name / f"{episode.bundle_id}.pkl"


def peak_row_path(cache_root: Path, episode: Episode) -> Path:
    return cache_root / episode.task_name / f"{episode.bundle_id}.json"


def load_or_compute_profile(
    episode: Episode,
    *,
    engine: MetricEngine,
    adapter: ABC130KBundleAdapter,
    cache_root: Path,
    frame_cache_root: Path,
    camera_frame_rate: float,
    needs_visual: bool,
    robot_downsample_hz: float,
    resume: bool,
) -> tuple[MetricProfile, bool]:
    path = profile_cache_path(cache_root, episode)
    if resume and path.is_file():
        with path.open("rb") as handle:
            profile = pickle.load(handle)
        if not isinstance(profile, MetricProfile):
            raise TypeError(f"Invalid cached metric profile: {path}")
        return profile, True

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
            frame_rate=camera_frame_rate,
        )
    profile = engine.compute(bundle)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(profile, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    return profile, False


def serialize_peaks(
    aggregate: MetricResult | None,
    *,
    bundle_id: str,
    method_config: dict[str, Any],
    top_k: int,
) -> list[dict[str, float | int]]:
    if aggregate is None or not aggregate.samples:
        return []
    aggregate_profile = MetricProfile(
        bundle_id=bundle_id,
        metrics=[aggregate],
    )
    proposals = _selector(method_config, top_k).select(
        aggregate_profile,
        trajectory_bundle=None,
    )
    return [
        {
            "rank": rank,
            "time_sec": float(proposal.metadata["peak_sec"]),
            "persistence": float(proposal.metadata["persistence"]),
            "peak_score": float(proposal.metadata["peak_score"]),
        }
        for rank, proposal in enumerate(proposals[:top_k], start=1)
    ]


def exhaustive_subset_peaks(
    profile: MetricProfile,
    *,
    subsets: Sequence[tuple[str, list[str]]],
    subset_configs: dict[str, dict[str, Any]],
    candidate_metrics: Sequence[str],
    top_k: int,
) -> dict[str, list[dict[str, float | int]]]:
    """Reuse one set of per-feature ECOD branches for every telemetry subset."""

    empty_id = subsets[0][0]
    vlm_config = subset_configs[empty_id]
    vlm_aggregate = ECODSurpriseScorer(
        config=vlm_config
    ).score_aggregate_metric(profile)
    vlm_peaks = serialize_peaks(
        vlm_aggregate,
        bundle_id=profile.bundle_id,
        method_config=vlm_config,
        top_k=top_k,
    )
    output = {empty_id: vlm_peaks}

    full_id = subsets[-1][0]
    full_config = subset_configs[full_id]
    surprise = full_config["surprise"]
    if (
        surprise["within_group_reduction"] != "mean"
        or surprise["across_group_reduction"] != "sum"
    ):
        raise ValueError(
            "Fast subset reuse requires mean-within/sum-across aggregation."
        )
    full_aggregate = ECODSurpriseScorer(
        config=full_config
    ).score_aggregate_metric(profile)
    if full_aggregate is None or not full_aggregate.samples:
        return {
            subset_id: list(vlm_peaks)
            for subset_id, _ in subsets
        }

    metadata = full_aggregate.metadata
    timestamps = np.asarray(
        [sample.timestamp_sec for sample in full_aggregate.samples],
        dtype=np.float64,
    )
    branches = {
        branch: {
            name: np.asarray(values, dtype=np.float64)
            for name, values in metadata[key].items()
        }
        for branch, key in (
            ("left", "feature_left_tail_scores"),
            ("right", "feature_right_tail_scores"),
            ("skew", "feature_skew_tail_scores"),
        )
    }
    if any(VLM_METRIC_NAME not in values for values in branches.values()):
        raise ValueError(
            f"Full aggregate is missing {VLM_METRIC_NAME} branch scores."
        )
    available_telemetry = {
        name
        for name in candidate_metrics
        if all(name in values for values in branches.values())
    }
    metric_lookup = {metric.name: metric for metric in profile.metrics}
    full_timestamps = timestamps.tolist()

    for subset_id, configured_metrics in subsets[1:]:
        active = [
            name
            for name in configured_metrics
            if name in available_telemetry
        ]
        if not active:
            output[subset_id] = list(vlm_peaks)
            continue
        active_sources = [
            metric_lookup[name]
            for name in [*active, VLM_METRIC_NAME]
            if name in metric_lookup and metric_lookup[name].samples
        ]
        anchor = max(active_sources, key=lambda metric: len(metric.samples))
        anchor_timestamps = [
            sample.timestamp_sec for sample in anchor.samples
        ]
        can_reuse_full_grid = (
            len(anchor_timestamps) == len(full_timestamps)
            and np.allclose(
                anchor_timestamps,
                full_timestamps,
                rtol=0.0,
                atol=1e-9,
            )
        )
        if not can_reuse_full_grid:
            exact_aggregate = ECODSurpriseScorer(
                config=subset_configs[subset_id]
            ).score_aggregate_metric(profile)
            output[subset_id] = serialize_peaks(
                exact_aggregate,
                bundle_id=profile.bundle_id,
                method_config=subset_configs[subset_id],
                top_k=top_k,
            )
            continue
        aggregate_branches = []
        for branch in ("left", "right", "skew"):
            telemetry_branch = np.mean(
                np.stack([branches[branch][name] for name in active]),
                axis=0,
            )
            aggregate_branches.append(
                telemetry_branch + branches[branch][VLM_METRIC_NAME]
            )
        scores = np.maximum.reduce(aggregate_branches)
        aggregate = MetricResult(
            name="ecod_aggregate_score",
            description=(
                "Aggregate ECOD score reconstructed from cached feature "
                "branches for exhaustive telemetry-subset evaluation."
            ),
            unit="ecod_surprise",
            samples=[
                MetricSample(timestamp_sec=float(timestamp), value=float(score))
                for timestamp, score in zip(timestamps, scores)
            ],
            metadata={
                "available": True,
                "source_metric_names": [*active, VLM_METRIC_NAME],
                "aggregation_groups": {
                    "telemetry": active,
                    "vlm": [VLM_METRIC_NAME],
                },
                "within_group_reduction": "mean",
                "across_group_reduction": "sum",
                "subset_branch_reuse": True,
            },
        )
        output[subset_id] = serialize_peaks(
            aggregate,
            bundle_id=profile.bundle_id,
            method_config=subset_configs[subset_id],
            top_k=top_k,
        )
    return output


def objective(
    metrics: dict[str, Any],
    *,
    primary: str = "h5",
) -> tuple[float, ...]:
    """Return the requested objective with deterministic tie-breakers."""

    if primary == "h1":
        return (
            float(metrics["trajectory_hit_at_1"]),
            float(metrics["trajectory_hit_at_3"]),
            float(metrics["trajectory_hit_at_5"]),
            float(metrics["precision_at_5"]),
            float(metrics["segment_recall_at_5"]),
        )
    if primary != "h5":
        raise ValueError(f"Unknown subset objective: {primary}")
    return (
        float(metrics["trajectory_hit_at_5"]),
        float(metrics["segment_recall_at_5"]),
        float(metrics["trajectory_hit_at_1"]),
        float(metrics["precision_at_5"]),
        float(metrics["trajectory_hit_at_3"]),
    )


def selected_curve_diagnostics(
    episodes: Sequence[Episode],
    *,
    profile_root: Path,
    assignments: dict[str, list[dict[str, Any]]],
    category: str,
    method_config: dict[str, Any],
    smoothing_sec: float,
    top_fraction: float = 0.05,
) -> dict[str, Any]:
    """Summarize localization quality of the selected fused score curve."""

    per_episode = []
    for episode in episodes:
        path = profile_cache_path(profile_root, episode)
        with path.open("rb") as handle:
            profile = pickle.load(handle)
        if not isinstance(profile, MetricProfile):
            raise TypeError(f"Invalid cached metric profile: {path}")
        aggregate = ECODSurpriseScorer(
            config=method_config
        ).score_aggregate_metric(profile)
        if aggregate is None or not aggregate.samples:
            continue
        timestamps = np.asarray(
            [sample.timestamp_sec for sample in aggregate.samples],
            dtype=np.float64,
        )
        raw_scores = np.asarray(
            [sample.value for sample in aggregate.samples],
            dtype=np.float64,
        )
        window = smoothing_window_samples_for_seconds(
            timestamps,
            smoothing_sec,
        )
        smoothed_scores = np.asarray(
            _centered_savgol_filter(
                raw_scores.tolist(),
                window_length=window,
            ),
            dtype=np.float64,
        )
        intervals = ground_intervals(
            episode,
            assignments,
            category=category,
        )
        per_episode.append(
            {
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "sample_count": len(timestamps),
                "smoothing_window_samples": int(window),
                "raw_auroc": within_episode_timestep_auroc(
                    timestamps,
                    raw_scores,
                    intervals,
                ),
                "smoothed_auroc": within_episode_timestep_auroc(
                    timestamps,
                    smoothed_scores,
                    intervals,
                ),
                "raw_top_fraction_lift": top_fraction_lift(
                    timestamps,
                    raw_scores,
                    intervals,
                    fraction=top_fraction,
                ),
                "smoothed_top_fraction_lift": top_fraction_lift(
                    timestamps,
                    smoothed_scores,
                    intervals,
                    fraction=top_fraction,
                ),
            }
        )

    def summarize(field: str) -> dict[str, float | int | None]:
        values = np.asarray(
            [
                float(row[field])
                for row in per_episode
                if row[field] is not None
            ],
            dtype=np.float64,
        )
        return {
            "valid_episode_count": int(len(values)),
            "mean": float(np.mean(values)) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
        }

    return {
        "protocol": {
            "population": "category-positive episodes",
            "positive_class": "timestamps inside category intervals",
            "negative_class": "timestamps outside category intervals",
            "aggregation": "unweighted mean over episodes with defined values",
            "top_fraction": float(top_fraction),
            "lift_definition": (
                "precision among the highest-scoring top-fraction timestamps "
                "divided by that episode's positive timestamp occupancy"
            ),
            "smoothing": "same centered Savitzky-Golay filter used for peaks",
            "smoothing_window_sec": float(smoothing_sec),
        },
        "episode_count": len(per_episode),
        "raw_auroc": summarize("raw_auroc"),
        "smoothed_auroc": summarize("smoothed_auroc"),
        "raw_top_fraction_lift": summarize("raw_top_fraction_lift"),
        "smoothed_top_fraction_lift": summarize(
            "smoothed_top_fraction_lift"
        ),
        "per_episode": per_episode,
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = experiment_with_smoothing(
        load_experiment_config(args.experiment_config),
        smoothing_sec=args.smoothing_sec,
    )
    if args.category not in experiment["categories"]:
        raise ValueError(f"Unknown category: {args.category}")
    candidate_metrics = [
        str(name)
        for name in experiment["categories"][args.category][
            "telemetry_metrics"
        ]
    ]
    subsets = telemetry_subsets(candidate_metrics)

    assignments = assignments_by_bundle(load_segment_assignments())
    episodes = category_episodes(
        discover_episodes(base["data_root"]),
        assignments,
        category=args.category,
    )
    if args.limit is not None:
        episodes = episodes[: args.limit]
    if args.shard_count < 1:
        raise ValueError("--shard-count must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, shard-count)")

    external_root = Path(base["output_root"]).expanduser().resolve()
    output_root = (
        external_root
        / "token_matched_dense_telemetry_subset_oracle"
        / args.category
    )
    profile_root = output_root / "metric_profiles"
    peak_row_root = output_root / "peak_rows"
    vlm_cache_root = (
        external_root / "token_matched_dense_vlm" / "scores" / args.category
    )
    base_metric_config = {
        "metrics": {
            "action_discontinuity": {"ignored_dimensions": []},
            "visual_flow": dict(experiment["visual_flow"]),
        },
        "surprise": {"enabled": False},
        "vlm_yesno": {
            "cache_root": str(vlm_cache_root),
            "category": args.category,
            "metric_name": VLM_METRIC_NAME,
        },
    }
    engine = MetricEngine(
        metrics=[
            *_metric_computers(candidate_metrics),
            CachedVLMYesNoMetric(VLM_METRIC_NAME),
        ],
        config=base_metric_config,
    )
    adapter = ABC130KBundleAdapter()
    needs_visual = "visual_flow" in candidate_metrics
    subset_configs = {
        subset_id: (
            _method_configs(metrics, experiment=experiment)["telemetry_vlm"]
            if metrics
            else _method_configs([], experiment=experiment)["vlm_only"]
        )
        for subset_id, metrics in subsets
    }

    cache_hits = 0
    if not args.evaluate_only:
        shard_episodes = episodes[args.shard_index :: args.shard_count]
        for index, episode in enumerate(shard_episodes, start=1):
            row_path = peak_row_path(peak_row_root, episode)
            if not args.no_resume and row_path.is_file():
                loaded = json.loads(row_path.read_text(encoding="utf-8"))
                if (
                    loaded.get("candidate_metrics") == candidate_metrics
                    and loaded.get("smoothing_window_sec")
                    == float(args.smoothing_sec)
                    and loaded.get("top_k") == int(args.top_k)
                ):
                    print(
                        f"[{args.category}] subset oracle "
                        f"{index}/{len(shard_episodes)} "
                        f"{episode.task_name}/{episode.bundle_id} "
                        "peak_cache=hit",
                        flush=True,
                    )
                    continue
            profile, cache_hit = load_or_compute_profile(
                episode,
                engine=engine,
                adapter=adapter,
                cache_root=profile_root,
                frame_cache_root=Path(base["frame_cache_root"]),
                camera_frame_rate=float(experiment["scan"]["frame_rate"]),
                needs_visual=needs_visual,
                robot_downsample_hz=args.robot_downsample_hz,
                resume=not args.no_resume,
            )
            cache_hits += int(cache_hit)
            available = {
                metric.name
                for metric in profile.metrics
                if metric.samples and metric.metadata.get("available", True)
            }
            peaks = exhaustive_subset_peaks(
                profile,
                subsets=subsets,
                subset_configs=subset_configs,
                candidate_metrics=candidate_metrics,
                top_k=args.top_k,
            )
            row = {
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": float(episode.duration_sec),
                "category": args.category,
                "candidate_metrics": candidate_metrics,
                "smoothing_window_sec": float(args.smoothing_sec),
                "top_k": int(args.top_k),
                "ground_intervals": ground_intervals(
                    episode,
                    assignments,
                    category=args.category,
                ),
                "available_metrics": sorted(available),
                "peaks": peaks,
            }
            write_json_atomic(row_path, row)
            print(
                f"[{args.category}] subset oracle "
                f"{index}/{len(shard_episodes)} "
                f"{episode.task_name}/{episode.bundle_id} "
                f"profile_cache={'hit' if cache_hit else 'write'}",
                flush=True,
            )
        if args.prepare_only:
            print(
                f"Prepared shard {args.shard_index + 1}/{args.shard_count}: "
                f"{len(shard_episodes)} episodes",
                flush=True,
            )
            return

    rows = []
    for episode in episodes:
        path = peak_row_path(peak_row_root, episode)
        if not path.is_file():
            raise FileNotFoundError(f"Missing peak-row cache: {path}")
        rows.append(json.loads(path.read_text(encoding="utf-8")))

    ranked = []
    for subset_id, metrics in subsets:
        scores = _score_rows(rows, method_name=subset_id)
        ranked.append(
            {
                "subset_id": subset_id,
                "telemetry_metrics": metrics,
                "telemetry_metric_count": len(metrics),
                "episode_with_all_metrics_available_count": sum(
                    all(name in row["available_metrics"] for name in metrics)
                    for row in rows
                ),
                **{field: scores[field] for field in METRIC_FIELDS},
            }
        )
    ranked.sort(
        key=lambda item: (
            objective(item, primary=args.objective),
            -int(item["telemetry_metric_count"]),
            tuple(item["telemetry_metrics"]),
        ),
        reverse=True,
    )
    for rank, item in enumerate(ranked, start=1):
        item["oracle_rank"] = rank

    empty_id = subsets[0][0]
    full_id = subsets[-1][0]
    by_id = {item["subset_id"]: item for item in ranked}
    summary = {
        "protocol": {
            "category": args.category,
            "population": "category-positive episodes",
            "candidate_metrics": candidate_metrics,
            "candidate_metric_count": len(candidate_metrics),
            "configuration_count": len(subsets),
            "includes_vlm_only_empty_subset": True,
            "dense_vlm_always_included": True,
            "within_telemetry_reduction": experiment["aggregation"][
                "within_telemetry_reduction"
            ],
            "across_group_reduction": experiment["aggregation"][
                "across_group_reduction"
            ],
            "smoothing_window_sec": float(args.smoothing_sec),
            "top_k": int(args.top_k),
            "oracle_objective": (
                "maximize H@1; tie-break by H@3, H@5, precision@5, "
                "segment recall"
                if args.objective == "h1"
                else (
                    "maximize H@5; tie-break by segment recall, H@1, "
                    "precision@5, then H@3"
                )
            ),
            "selection_warning": (
                "The best subset is selected and evaluated on the same labels; "
                "it is an oracle upper bound, not a deployable estimate."
            ),
        },
        "episode_count": len(rows),
        "metric_profile_cache_hits_in_this_process": cache_hits,
        "metric_profile_cache_count": sum(
            profile_cache_path(profile_root, episode).is_file()
            for episode in episodes
        ),
        "peak_row_cache_count": len(rows),
        "vlm_only": by_id[empty_id],
        "full_configured_subset": by_id[full_id],
        "best_oracle": ranked[0],
        "ranked_subsets": ranked,
    }
    if args.curve_diagnostics:
        best_subset_id = str(ranked[0]["subset_id"])
        diagnostics = selected_curve_diagnostics(
            episodes,
            profile_root=profile_root,
            assignments=assignments,
            category=args.category,
            method_config=subset_configs[best_subset_id],
            smoothing_sec=float(args.smoothing_sec),
        )
        diagnostics["selected_subset"] = ranked[0]
        write_json_atomic(
            output_root / "best_subset_curve_diagnostics.json",
            diagnostics,
        )
        summary["best_subset_curve_diagnostics"] = {
            key: value
            for key, value in diagnostics.items()
            if key != "per_episode"
        }
    summary_name = (
        "summary.json" if args.objective == "h5" else "summary_h1.json"
    )
    write_json_atomic(output_root / summary_name, summary)
    print(
        json.dumps(
            {
                "vlm_only": summary["vlm_only"],
                "full_configured_subset": summary[
                    "full_configured_subset"
                ],
                "best_oracle": summary["best_oracle"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
