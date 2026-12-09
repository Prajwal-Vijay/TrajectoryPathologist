"""Localize ABC events using only proprioceptive metrics above an AUROC threshold."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.adapters.abc130k_bundle import ABC130KBundleAdapter
from pathologist.metrics import ECODSurpriseScorer, MetricEngine
from pathologist.schemas.metrics import MetricProfile

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_evaluation import (
    _append_jsonl,
    _metric_computers,
    _read_jsonl,
    _selector,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    selected_categories,
)
from VL_implemenation.prism_ablation import (
    _bootstrap_metrics,
    _score_rows,
)
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic
from VL_implemenation.whole_video_category_localization import result_path


METHOD = "auroc_threshold_proprio"
DIRECT_METHOD = "direct_v2"
SMOOTHING_SEC = 0.5
DEFAULT_THRESHOLD = 0.55
NON_PROPRIOCEPTIVE_METRICS = {
    "dense_vlm_category_margin",
    "visual_flow",
    "audio_spectral_flux",
    "force_norm",
}
CUMULATIVE_OR_CONTROL_METRICS = {
    "joint_path_length",
    "end_effector_cartesian_path_length",
    "timestamp_regularity",
    "action_distribution_entropy",
    "action_range_saturation",
}
SCORE_FIELDS = (
    "trajectory_hit_at_1",
    "trajectory_hit_at_3",
    "trajectory_hit_at_5",
    "segment_recall_at_5",
    "precision_at_5",
)


def select_metrics(
    matrix: dict[str, Any],
    categories: Sequence[str],
    *,
    threshold: float,
) -> tuple[dict[str, list[str]], dict[str, dict[str, float]]]:
    smoothed = matrix["matrices"]["smoothed_0_5s"]
    excluded = NON_PROPRIOCEPTIVE_METRICS | CUMULATIVE_OR_CONTROL_METRICS
    selected: dict[str, list[str]] = {}
    aurocs: dict[str, dict[str, float]] = {}
    for category in categories:
        category_values = smoothed[category]
        names = sorted(
            name
            for name, summary in category_values.items()
            if name not in excluded
            and summary.get("mean") is not None
            and float(summary["mean"]) > threshold
        )
        selected[category] = names
        aurocs[category] = {
            name: float(category_values[name]["mean"]) for name in names
        }
    return selected, aurocs


def telemetry_config(
    metric_names: Sequence[str],
    experiment: dict[str, Any],
) -> dict[str, Any]:
    persistence = dict(experiment["persistence"])
    persistence.pop("smoothing_window", None)
    persistence.update(
        {
            "smoothing_window_sec": SMOOTHING_SEC,
            "ranking": "persistence",
            "max_proposals": 0,
        }
    )
    names = list(metric_names)
    return {
        "selector": {"surprise_flood": persistence},
        "surprise": {
            "source_metrics": names,
            "aggregation_reduction": "sum",
            "aggregation_groups": {"telemetry": names},
            "within_group_reduction": "mean",
            "across_group_reduction": "sum",
        },
    }


def direct_peaks(
    episode: Episode,
    *,
    category: str,
    direct_root: Path,
) -> tuple[list[dict[str, float | int]], str]:
    path = result_path(direct_root, category, episode)
    if not path.is_file():
        return [], "missing"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        return [], str(result.get("parse_status", result.get("status")))
    peaks = [
        {
            "rank": rank,
            "time_sec": float(event["trajectory_midpoint_sec"]),
        }
        for rank, event in enumerate(result.get("events", [])[:5], start=1)
        if "trajectory_midpoint_sec" in event
    ]
    return peaks, str(result.get("parse_status", "complete"))


def ground_intervals(
    episode: Episode,
    *,
    category: str,
    assignments: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        {
            "event_type": category,
            "normalized_label": item["normalized_label"],
            "annotation_text": item["annotation_text"],
            "start_sec": float(item["start_sec"]),
            "end_sec": float(item["end_sec"]),
        }
        for item in assignments.get(episode.bundle_id, [])
        if item["category"] == category
    ]


def _serialize_proposals(
    proposals: Sequence[Any],
    *,
    top_k: int,
) -> list[dict[str, float | int]]:
    return [
        {
            "rank": rank,
            "time_sec": float(proposal.metadata["peak_sec"]),
            "persistence": float(proposal.metadata["persistence"]),
            "peak_score": float(proposal.metadata["peak_score"]),
        }
        for rank, proposal in enumerate(proposals[:top_k], start=1)
    ]


def run(
    episodes: Sequence[Episode],
    *,
    assignments: dict[str, list[dict[str, Any]]],
    categories: Sequence[str],
    selected: dict[str, list[str]],
    selected_aurocs: dict[str, dict[str, float]],
    experiment: dict[str, Any],
    direct_root: Path,
    output_root: Path,
    robot_downsample_hz: float,
    top_k: int,
    resume: bool,
) -> list[dict[str, Any]]:
    rows_path = output_root / "rows.jsonl"
    existing = _read_jsonl(rows_path) if resume else []
    completed = {
        (str(row["category"]), str(row["bundle_id"])) for row in existing
    }
    if not resume and rows_path.exists():
        rows_path.unlink()
    rows = list(existing)
    all_metric_names = sorted(
        {name for names in selected.values() for name in names}
    )
    engine = MetricEngine(
        metrics=_metric_computers(all_metric_names),
        config={
            "metrics": {
                "action_discontinuity": {"ignored_dimensions": []},
            },
            "surprise": {"enabled": False},
        },
    )
    adapter = ABC130KBundleAdapter()
    for index, episode in enumerate(episodes, start=1):
        episode_categories = [
            category
            for category in categories
            if ground_intervals(
                episode,
                category=category,
                assignments=assignments,
            )
        ]
        pending = [
            category
            for category in episode_categories
            if (category, episode.bundle_id) not in completed
        ]
        if not pending:
            continue
        profile = None
        lookup: dict[str, Any] = {}
        if any(selected[category] for category in pending):
            bundle = adapter.load(
                episode.episode_path,
                episode.annotation_path,
                extract_frames=False,
                robot_downsample_hz=robot_downsample_hz,
            )
            profile = engine.compute(bundle)
            lookup = {metric.name: metric for metric in profile.metrics}
        for category in pending:
            requested = selected[category]
            available = [
                name
                for name in requested
                if name in lookup
                and bool(lookup[name].metadata.get("available", True))
                and bool(lookup[name].samples)
            ]
            telemetry_peaks: list[dict[str, float | int]] = []
            if available and profile is not None:
                config = telemetry_config(available, experiment)
                scored = ECODSurpriseScorer(
                    config=config
                ).append_to_profile(
                    MetricProfile(
                        bundle_id=profile.bundle_id,
                        metrics=[lookup[name] for name in available],
                        global_events=[],
                        metadata=dict(profile.metadata),
                    )
                )
                proposals = _selector(config, 0).select(
                    scored,
                    trajectory_bundle=None,
                )
                telemetry_peaks = _serialize_proposals(
                    proposals,
                    top_k=top_k,
                )
            qwen_peaks, direct_status = direct_peaks(
                episode,
                category=category,
                direct_root=direct_root,
            )
            row = {
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": episode.duration_sec,
                "category": category,
                "ground_intervals": ground_intervals(
                    episode,
                    category=category,
                    assignments=assignments,
                ),
                "selected_metrics": requested,
                "selection_aurocs": selected_aurocs[category],
                "available_metrics": available,
                "missing_selected_metrics": sorted(
                    set(requested) - set(available)
                ),
                "direct_v2_status": direct_status,
                "peaks": {
                    METHOD: telemetry_peaks,
                    DIRECT_METHOD: qwen_peaks,
                },
            }
            _append_jsonl(rows_path, row)
            rows.append(row)
        print(
            f"[proprio-threshold] {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id} "
            f"categories={len(pending)}",
            flush=True,
        )
    return rows


def task_clustered_paired_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    fields = ("trajectory_hit_at_1", "trajectory_hit_at_5")
    telemetry = _score_rows(rows, method_name=METHOD)
    direct = _score_rows(rows, method_name=DIRECT_METHOD)
    output = {
        field: {
            "difference": telemetry[field] - direct[field],
            "bootstrap_95ci": [],
            "two_sided_p": None,
        }
        for field in fields
    }
    if not rows or samples <= 0:
        return output
    by_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_task[str(row["task_name"])][str(row["bundle_id"])].append(row)
    tasks = sorted(by_task)
    rng = np.random.default_rng(seed)
    distributions = {field: [] for field in fields}
    for _ in range(samples):
        sampled_rows = []
        for task_index in rng.integers(0, len(tasks), len(tasks)):
            episodes = list(by_task[tasks[task_index]].values())
            for episode_index in rng.integers(
                0,
                len(episodes),
                len(episodes),
            ):
                sampled_rows.extend(episodes[episode_index])
        telemetry_sample = _score_rows(
            sampled_rows,
            method_name=METHOD,
        )
        direct_sample = _score_rows(
            sampled_rows,
            method_name=DIRECT_METHOD,
        )
        for field in fields:
            distributions[field].append(
                telemetry_sample[field] - direct_sample[field]
            )
    for field, values in distributions.items():
        output[field]["bootstrap_95ci"] = [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]
        nonpositive = float(np.mean(np.asarray(values) <= 0))
        nonnegative = float(np.mean(np.asarray(values) >= 0))
        output[field]["two_sided_p"] = min(
            1.0,
            2.0 * min(nonpositive, nonnegative),
        )
    return output


def summarize(
    rows: Sequence[dict[str, Any]],
    *,
    categories: Sequence[str],
    selected: dict[str, list[str]],
    selected_aurocs: dict[str, dict[str, float]],
    threshold: float,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    def method_metrics(
        category_rows: Sequence[dict[str, Any]],
        method: str,
        category_seed: int,
    ) -> dict[str, Any]:
        metrics = _score_rows(category_rows, method_name=method)
        metrics["bootstrap_95ci"] = _bootstrap_metrics(
            category_rows,
            method_name=method,
            samples=bootstrap_samples,
            seed=category_seed,
        )
        return metrics

    category_results = {}
    for index, category in enumerate(categories):
        category_rows = [
            row for row in rows if row["category"] == category
        ]
        category_results[category] = {
            "trajectory_count": len(category_rows),
            "selected_metrics": selected[category],
            "selection_aurocs": selected_aurocs[category],
            "episodes_with_no_available_selected_metric": sum(
                not row["available_metrics"] for row in category_rows
            ),
            "telemetry": method_metrics(
                category_rows,
                METHOD,
                seed + index,
            ),
            "direct_v2": method_metrics(
                category_rows,
                DIRECT_METHOD,
                seed + index,
            ),
            "task_clustered_telemetry_minus_direct": (
                task_clustered_paired_bootstrap(
                    category_rows,
                    samples=bootstrap_samples,
                    seed=seed + index,
                )
            ),
        }
    eligible_rows = [row for row in rows if selected[row["category"]]]
    return {
        "protocol": {
            "dataset": "ABC-Bot",
            "selection_source": (
                "0.5-second-smoothed within-episode ECOD AUROC matrix"
            ),
            "selection_threshold_strictly_greater_than": threshold,
            "selection_cross_validated": False,
            "selection_warning": (
                "Metrics were selected and evaluated on the same dataset; "
                "this is a post-hoc diagnostic upper bound."
            ),
            "excluded_non_proprioceptive_metrics": sorted(
                NON_PROPRIOCEPTIVE_METRICS
            ),
            "excluded_cumulative_or_control_metrics": sorted(
                CUMULATIVE_OR_CONTROL_METRICS
            ),
            "combination": (
                "mean of per-metric ECOD scores in one telemetry group"
            ),
            "selector": (
                "all local maxima ranked by persistence; top five scored"
            ),
            "smoothing_window_sec": SMOOTHING_SEC,
            "direct_baseline": (
                "cached whole-video Qwen3-VL relative-timestamp v2"
            ),
            "selected_metrics": selected,
            "selection_aurocs": selected_aurocs,
        },
        "category_event_episode_count": len(rows),
        "overall": {
            "telemetry": method_metrics(rows, METHOD, seed),
            "direct_v2": method_metrics(rows, DIRECT_METHOD, seed),
            "task_clustered_telemetry_minus_direct": (
                task_clustered_paired_bootstrap(
                    rows,
                    samples=bootstrap_samples,
                    seed=seed,
                )
            ),
        },
        "selected_category_overall": {
            "description": (
                "Episode-weighted result restricted to categories with at "
                "least one proprioceptive metric above the threshold."
            ),
            "category_event_episode_count": len(eligible_rows),
            "telemetry": method_metrics(
                eligible_rows,
                METHOD,
                seed,
            ),
            "direct_v2": method_metrics(
                eligible_rows,
                DIRECT_METHOD,
                seed,
            ),
            "task_clustered_telemetry_minus_direct": (
                task_clustered_paired_bootstrap(
                    eligible_rows,
                    samples=bootstrap_samples,
                    seed=seed,
                )
            ),
        },
        "categories": category_results,
    }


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
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, None)
    external_root = Path(config["output_root"]).expanduser().resolve()
    matrix = json.loads(
        (
            external_root / "metric_category_auroc_matrix" / "summary.json"
        ).read_text(encoding="utf-8")
    )
    selected, selected_aurocs = select_metrics(
        matrix,
        categories,
        threshold=args.threshold,
    )
    output_root = external_root / "auroc_threshold_proprio_localization"
    output_root.mkdir(parents=True, exist_ok=True)
    assignments = assignments_by_bundle(load_segment_assignments())
    episodes = discover_episodes(config["data_root"])
    if args.aggregate_only:
        rows = _read_jsonl(output_root / "rows.jsonl")
    else:
        rows = run(
            episodes,
            assignments=assignments,
            categories=categories,
            selected=selected,
            selected_aurocs=selected_aurocs,
            experiment=experiment,
            direct_root=(
                external_root / "whole_video_category_localization_v2"
            ),
            output_root=output_root,
            robot_downsample_hz=args.robot_downsample_hz,
            top_k=args.top_k,
            resume=args.resume,
        )
    summary = summarize(
        rows,
        categories=categories,
        selected=selected,
        selected_aurocs=selected_aurocs,
        threshold=args.threshold,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    write_json_atomic(output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
