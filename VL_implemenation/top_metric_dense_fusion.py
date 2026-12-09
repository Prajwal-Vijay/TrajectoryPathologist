"""Fuse dense VLM with one post-hoc selected physical metric per category."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from VL_implemenation.abc_data import discover_episodes
from VL_implemenation.category_evaluation import (
    evaluate_category,
    run_category,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    selected_categories,
)
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


SMOOTHING_SEC = 0.5
SELECTED_METRICS = {
    "acquire_release": "eef_linear_velocity_spike",
    "transport_reposition": "gripper_aperture_speed",
    "assembly_contact": "eef_translational_stalling",
    "articulated_mechanism": "gripper_aperture_speed",
    "deformable_manipulation": "stalling",
    "tool_material_operation": "stalling",
    "correction_failure_control": "gripper_aperture_speed",
}
SELECTION_AUROC = {
    "acquire_release": 0.5566748266358134,
    "transport_reposition": 0.5517163912991095,
    "assembly_contact": 0.6065009162195429,
    "articulated_mechanism": 0.5238168577992716,
    "deformable_manipulation": 0.5026501623816934,
    "tool_material_operation": 0.6668276919221954,
    "correction_failure_control": 0.5197965522052564,
}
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
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--vlm-cache-root",
        type=Path,
        help="Base cache directory containing one subdirectory per category.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Output directory; defaults to output_root/top_metric_dense_fusion.",
    )
    parser.add_argument(
        "--smoothing-sec",
        type=float,
        default=SMOOTHING_SEC,
        help="Physical smoothing width shared by VLM-only and fused methods.",
    )
    parser.add_argument(
        "--event-episodes-only",
        action="store_true",
        help="Skip episodes without a ground-truth segment in the category.",
    )
    parser.add_argument(
        "--use-configured-telemetry",
        action="store_true",
        help=(
            "Use the frozen telemetry metric lists in the experiment config "
            "instead of the post-hoc selected metric."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def selected_experiment(
    experiment: dict[str, Any],
    *,
    smoothing_sec: float = SMOOTHING_SEC,
) -> dict[str, Any]:
    output = copy.deepcopy(experiment)
    persistence = dict(output["persistence"])
    persistence.pop("smoothing_window", None)
    persistence["smoothing_window_sec"] = float(smoothing_sec)
    output["persistence"] = persistence
    for category, metric_name in SELECTED_METRICS.items():
        output["categories"][category]["telemetry_metrics"] = [
            metric_name
        ]
    return output


def configured_experiment(
    experiment: dict[str, Any],
    *,
    smoothing_sec: float,
) -> dict[str, Any]:
    """Keep configured telemetry lists while setting the shared smoothing."""

    output = copy.deepcopy(experiment)
    persistence = dict(output["persistence"])
    persistence.pop("smoothing_window", None)
    persistence["smoothing_window_sec"] = float(smoothing_sec)
    output["persistence"] = persistence
    return output


def weighted_summary(
    summaries: Sequence[dict[str, Any]],
    *,
    smoothing_sec: float = SMOOTHING_SEC,
    configured_telemetry: bool = False,
    telemetry_metrics: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    total = sum(int(item["event_episode_count"]) for item in summaries)
    methods = ("vlm_only", "telemetry_vlm")
    weighted = {
        method: {
            field: (
                sum(
                    float(item["table"][method][field])
                    * int(item["event_episode_count"])
                    for item in summaries
                )
                / total
            )
            for field in METRIC_FIELDS
        }
        for method in methods
    }
    macro = {
        method: {
            field: float(
                np.mean(
                    [
                        float(item["table"][method][field])
                        for item in summaries
                    ]
                )
            )
            for field in METRIC_FIELDS
        }
        for method in methods
    }
    protocol: dict[str, Any] = {
        "selection": (
            "Frozen category-specific telemetry metric lists from the "
            "experiment config"
            if configured_telemetry
            else (
                "Post-hoc top positively correlated physical metric by "
                "0.5-second-smoothed within-episode ECOD AUROC"
            )
        ),
        "selection_cross_validated": (
            None if configured_telemetry else False
        ),
        "selection_uses_evaluation_labels": not configured_telemetry,
        "excluded_metrics": [
            "joint_path_length",
            "end_effector_cartesian_path_length",
            "timestamp_regularity",
        ],
        "fusion": (
            "Legacy telemetry_vlm: mean within telemetry group, "
            "then sum telemetry and VLM ECOD groups"
        ),
        "smoothing_window_sec": float(smoothing_sec),
        "fallback": (
            "VLM-only whenever all configured physical metrics are "
            "unavailable for an episode"
        ),
        "event_episode_category_pairs": total,
    }
    if configured_telemetry:
        protocol["telemetry_metrics"] = telemetry_metrics or {}
    else:
        protocol["selected_metrics"] = SELECTED_METRICS
        protocol["selection_auroc"] = SELECTION_AUROC
    return {
        "protocol": protocol,
        "episode_weighted": weighted,
        "macro_average": macro,
        "categories": {
            item["protocol"]["category"]: item for item in summaries
        },
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    loaded_experiment = load_experiment_config(args.experiment_config)
    experiment = (
        configured_experiment(
            loaded_experiment,
            smoothing_sec=args.smoothing_sec,
        )
        if args.use_configured_telemetry
        else selected_experiment(
            loaded_experiment,
            smoothing_sec=args.smoothing_sec,
        )
    )
    categories = selected_categories(experiment, args.categories)
    episodes = discover_episodes(base["data_root"])
    if args.limit is not None:
        episodes = episodes[: args.limit]
    assignments = assignments_by_bundle(load_segment_assignments())
    external_root = Path(base["output_root"]).expanduser().resolve()
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else external_root / "top_metric_dense_fusion"
    )
    vlm_cache_root = (
        args.vlm_cache_root.expanduser().resolve()
        if args.vlm_cache_root is not None
        else external_root / "vlm_scores_by_category"
    )

    if not args.aggregate_only:
        for index, category in enumerate(categories):
            category_root = output_root / category
            category_episodes = (
                [
                    episode
                    for episode in episodes
                    if any(
                        assignment["category"] == category
                        for assignment in assignments.get(
                            episode.bundle_id,
                            [],
                        )
                    )
                ]
                if args.event_episodes_only
                else episodes
            )
            rows = run_category(
                category,
                episodes=category_episodes,
                assignments=assignments,
                experiment=experiment,
                frame_cache_root=Path(base["frame_cache_root"]),
                vlm_cache_root=vlm_cache_root / category,
                fv_action_root=(
                    external_root
                    / "fv_action_by_category"
                    / category
                ),
                output_root=category_root,
                robot_downsample_hz=args.robot_downsample_hz,
                top_k=args.top_k,
                resume=args.resume,
            )
            summary = evaluate_category(
                category,
                rows=rows,
                output_root=category_root,
                bootstrap_samples=args.bootstrap_samples,
                seed=int(experiment["evaluation"]["seed"]) + index,
            )
            telemetry_names = [
                str(name)
                for name in experiment["categories"][category][
                    "telemetry_metrics"
                ]
            ]
            if args.use_configured_telemetry:
                summary["protocol"].update(
                    {
                        "telemetry_metrics": telemetry_names,
                        "metric_selection": "frozen_experiment_config",
                        "smoothing_window_sec": float(args.smoothing_sec),
                        "vlm_cache_root": str(vlm_cache_root),
                    }
                )
            else:
                summary["protocol"].update(
                    {
                        "selected_metric": SELECTED_METRICS[category],
                        "selection_auroc": SELECTION_AUROC[category],
                        "selection_cross_validated": False,
                        "smoothing_window_sec": float(args.smoothing_sec),
                        "vlm_cache_root": str(vlm_cache_root),
                    }
                )
            summary["telemetry_missing_episode_count"] = sum(
                any(
                    name in row["missing_requested_metrics"]
                    for name in telemetry_names
                )
                for row in rows
            )
            if not args.use_configured_telemetry:
                summary["selected_metric_missing_episode_count"] = sum(
                    SELECTED_METRICS[category]
                    in row["missing_requested_metrics"]
                    for row in rows
                )
                summary["selected_metric_missing_event_episode_count"] = sum(
                    bool(row["ground_intervals"])
                    and SELECTED_METRICS[category]
                    in row["missing_requested_metrics"]
                    for row in rows
                )
            write_json_atomic(
                category_root / "evaluation.json",
                summary,
            )
            print(
                f"RESULT {category}: "
                f"metrics={','.join(telemetry_names)} "
                f"VLM H@1={summary['table']['vlm_only']['trajectory_hit_at_1']:.4f} "
                f"fusion H@1={summary['table']['telemetry_vlm']['trajectory_hit_at_1']:.4f} "
                f"VLM H@5={summary['table']['vlm_only']['trajectory_hit_at_5']:.4f} "
                f"fusion H@5={summary['table']['telemetry_vlm']['trajectory_hit_at_5']:.4f}",
                flush=True,
            )
    if args.run_only:
        return

    all_categories = list(experiment["categories"])
    summaries = []
    for category in all_categories:
        path = output_root / category / "evaluation.json"
        if not path.is_file():
            raise RuntimeError(f"Missing category result: {path}")
        category_summary = json.loads(path.read_text(encoding="utf-8"))
        if (
            not args.use_configured_telemetry
            and "selected_metric_missing_event_episode_count"
            not in category_summary
        ):
            rows_path = output_root / category / "ranked_peaks.jsonl"
            rows = [
                json.loads(line)
                for line in rows_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]
            category_summary[
                "selected_metric_missing_event_episode_count"
            ] = sum(
                bool(row["ground_intervals"])
                and SELECTED_METRICS[category]
                in row["missing_requested_metrics"]
                for row in rows
            )
        summaries.append(category_summary)
    summary = weighted_summary(
        summaries,
        smoothing_sec=args.smoothing_sec,
        configured_telemetry=args.use_configured_telemetry,
        telemetry_metrics={
            category: [
                str(name)
                for name in experiment["categories"][category][
                    "telemetry_metrics"
                ]
            ]
            for category in all_categories
        },
    )
    write_json_atomic(output_root / "summary.json", summary)
    print(json.dumps(summary["episode_weighted"], indent=2), flush=True)


if __name__ == "__main__":
    main()
