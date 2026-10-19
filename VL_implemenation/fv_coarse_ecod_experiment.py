"""Reuse FV-Action sparse coarse caches with ECOD and persistence selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from VL_implemenation.abc_data import discover_episodes
from VL_implemenation.category_evaluation import _read_jsonl, _write_json_atomic
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)
from VL_implemenation.smoothing_seconds_ablation import (
    DEFAULT_WINDOWS_SEC,
    METHODS,
    evaluate_category,
    run_category,
    window_key,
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
    parser.add_argument(
        "--smoothing-window-sec",
        action="append",
        type=float,
        dest="windows_sec",
    )
    parser.add_argument("--primary-window-sec", type=float, default=1.0)
    parser.add_argument("--robot-downsample-hz", type=float, default=50.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def _build_summary(
    summaries: list[dict[str, Any]],
    *,
    paper_summary: dict[str, Any],
    windows_sec: tuple[float, ...],
    primary_window_sec: float,
    call_cost: dict[str, int],
) -> dict[str, Any]:
    metric_names = ("trajectory_hit_at_1", "trajectory_hit_at_5")
    category_table = {}
    total_episodes = sum(
        int(summary["event_episode_count"]) for summary in summaries
    )
    for summary in summaries:
        category = str(summary["protocol"]["category"])
        category_table[category] = {}
        for window_sec in windows_sec:
            key = window_key(window_sec)
            category_table[category][key] = {
                method: {
                    name: float(summary["table"][key][method][name])
                    for name in metric_names
                }
                for method in METHODS
            }
        category_table[category]["fv_action_paper"] = {
            "trajectory_hit_at_1": float(
                paper_summary["categories"][category]["metrics"][
                    "point_hit_at_1"
                ]
            )
        }

    weighted = {}
    macro = {}
    for window_sec in windows_sec:
        key = window_key(window_sec)
        weighted[key] = {}
        macro[key] = {}
        for method in METHODS:
            weighted[key][method] = {}
            macro[key][method] = {}
            for metric_name in metric_names:
                values = [
                    float(category_table[category][key][method][metric_name])
                    for category in category_table
                ]
                counts = [
                    int(summary["event_episode_count"])
                    for summary in summaries
                ]
                weighted[key][method][metric_name] = sum(
                    count * value
                    for count, value in zip(counts, values)
                ) / total_episodes
                macro[key][method][metric_name] = float(np.mean(values))
    paper_weighted = sum(
        int(summary["event_episode_count"])
        * category_table[str(summary["protocol"]["category"])][
            "fv_action_paper"
        ]["trajectory_hit_at_1"]
        for summary in summaries
    ) / total_episodes
    paper_macro = float(
        np.mean(
            [
                details["fv_action_paper"]["trajectory_hit_at_1"]
                for details in category_table.values()
            ]
        )
    )
    primary_key = window_key(primary_window_sec)
    return {
        "protocol": {
            "category_count": len(summaries),
            "episode_count": total_episodes,
            "primary_smoothing_window_sec": primary_window_sec,
            "overall_primary": "episode_weighted_average",
            "vlm_input": (
                "Exact cached FV-Action coarse probes: five sparse mosaic "
                "frames per probe at approximately 4.2 s center spacing"
            ),
            "comparison": (
                "Only selection/fusion changes; cached coarse VLM evidence "
                "is identical to the FV-Action paper baseline"
            ),
        },
        "vlm_call_cost": call_cost,
        "episode_weighted_average": {
            **weighted,
            "fv_action_paper": {
                "trajectory_hit_at_1": paper_weighted
            },
        },
        "macro_average": {
            **macro,
            "fv_action_paper": {"trajectory_hit_at_1": paper_macro},
        },
        "primary_episode_weighted": {
            "smoothing_window_sec": primary_window_sec,
            "vlm_only": weighted[primary_key]["vlm_only"],
            "telemetry_vlm": weighted[primary_key]["telemetry_vlm"],
            "fv_action_paper": {
                "trajectory_hit_at_1": paper_weighted
            },
        },
        "categories": category_table,
    }


def _call_cost(paper_root: Path, categories: list[str]) -> dict[str, int]:
    coarse = 0
    fine = 0
    for category in categories:
        for path in (paper_root / category / "coarse_scores").glob(
            "**/*.npz"
        ):
            with np.load(path, allow_pickle=False) as cached:
                coarse += len(cached["center_sec"])
        for path in (paper_root / category / "predictions").glob(
            "**/*.npz"
        ):
            with np.load(path, allow_pickle=False) as cached:
                fine += int(cached["fine_center_sec"].size)
    return {
        "shared_sparse_coarse_calls": coarse,
        "ecod_methods_vlm_calls": coarse,
        "fv_action_coarse_calls": coarse,
        "fv_action_fine_calls": fine,
        "fv_action_total_calls": coarse + fine,
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    windows_sec = tuple(
        sorted(set(args.windows_sec or DEFAULT_WINDOWS_SEC))
    )
    if args.primary_window_sec not in windows_sec:
        raise ValueError("primary window must be included in ablation windows")
    episodes = discover_episodes(base["data_root"])
    external_output = Path(base["output_root"]).expanduser().resolve()
    category_root = external_output / "category_evaluation"
    paper_root = external_output / "fv_action_paper_baseline_by_category"
    output_root = external_output / "fv_coarse_ecod_experiment"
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
            vlm_cache_root=paper_root / category / "coarse_scores",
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
            vlm_source_description=(
                "FV-Action sparse five-frame coarse cache"
            ),
        )
        _write_json_atomic(category_output / "evaluation.json", summary)
        summaries.append(summary)
        primary = summary["table"][window_key(args.primary_window_sec)]
        print(
            f"RESULT {category}: primary={args.primary_window_sec:g}s "
            f"VLM-H1={primary['vlm_only']['trajectory_hit_at_1']:.3f} "
            f"VLM-H5={primary['vlm_only']['trajectory_hit_at_5']:.3f} "
            f"Fusion-H1={primary['telemetry_vlm']['trajectory_hit_at_1']:.3f} "
            f"Fusion-H5={primary['telemetry_vlm']['trajectory_hit_at_5']:.3f}",
            flush=True,
        )
    paper_summary = json.loads(
        (paper_root / "seven_category_summary.json").read_text(
            encoding="utf-8"
        )
    )
    _write_json_atomic(
        output_root / "seven_category_summary.json",
        _build_summary(
            summaries,
            paper_summary=paper_summary,
            windows_sec=windows_sec,
            primary_window_sec=args.primary_window_sec,
            call_cost=_call_cost(paper_root, categories),
        ),
    )


if __name__ == "__main__":
    main()
