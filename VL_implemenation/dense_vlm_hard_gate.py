"""Hard-gate dense grouped-telemetry peaks with cached VLM probabilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from pathologist.events.metric_selector import (
    _centered_savgol_filter,
    _extract_surprise_flood_events,
    _rank_surprise_flood_events,
)
from pathologist.metrics.surprise import _nearest_sample_indices, ecod_scores

from VL_implemenation.category_evaluation import (
    _bootstrap_metrics,
    _score_rows,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)


DEFAULT_THRESHOLDS = (0.8, 0.85, 0.9)
TELEMETRY_METHOD = "telemetry_only"


def threshold_key(threshold: float) -> str:
    return f"telemetry_gate_p{float(threshold):g}".replace(".", "_")


def reconstruct_telemetry_score(
    fusion_times: np.ndarray,
    fusion_scores: np.ndarray,
    vlm_times: np.ndarray,
    vlm_margins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the aligned directional VLM ECOD term from grouped fusion."""

    nearest = np.asarray(
        _nearest_sample_indices(fusion_times.tolist(), vlm_times.tolist()),
        dtype=np.int64,
    )
    aligned_margins = vlm_margins[nearest]
    vlm_right_scores = np.asarray(
        ecod_scores(aligned_margins.tolist()).right_tail_scores,
        dtype=np.float64,
    )
    telemetry_scores = fusion_scores - vlm_right_scores
    if np.min(telemetry_scores) < -1e-8:
        raise ValueError(
            "Fusion curve is inconsistent with grouped telemetry + VLM ECOD"
        )
    return np.maximum(telemetry_scores, 0.0), nearest


def telemetry_peaks(
    times: np.ndarray,
    telemetry_scores: np.ndarray,
    *,
    smoothing_window: int,
    gamma: float,
) -> tuple[list[Any], np.ndarray]:
    smoothed = np.asarray(
        _centered_savgol_filter(
            telemetry_scores.tolist(),
            smoothing_window,
        ),
        dtype=np.float64,
    )
    events = _extract_surprise_flood_events(
        times.tolist(),
        smoothed.tolist(),
        gamma,
    )
    return (
        _rank_surprise_flood_events(events, ranking="persistence"),
        smoothed,
    )


def _serialize_peak(
    event: Any,
    *,
    rank: int,
    p_yes: float,
) -> dict[str, float | int]:
    return {
        "rank": rank,
        "time_sec": float(event.peak_sec),
        "persistence": float(event.persistence),
        "peak_score": float(event.peak_score),
        "vlm_p_yes": float(p_yes),
    }


def evaluate_category(
    category: str,
    *,
    source_rows_path: Path,
    curve_root: Path,
    dense_vlm_cache_root: Path,
    gate_cache_root: Path,
    output_root: Path,
    thresholds: Sequence[float],
    smoothing_window: int,
    gamma: float,
    bootstrap_samples: int,
    seed: int,
    gate_source: str,
    gate_spacing_sec: float,
) -> dict[str, Any]:
    methods = [TELEMETRY_METHOD, *(threshold_key(value) for value in thresholds)]
    rows: list[dict[str, Any]] = []
    output_rows: list[dict[str, Any]] = []
    for source in _read_jsonl_stream(source_rows_path):
        task = str(source["task_name"])
        bundle = str(source["bundle_id"])
        curve_path = curve_root / task / f"{bundle}.npz"
        dense_cache_path = (
            dense_vlm_cache_root / task / f"{bundle}.npz"
        )
        gate_cache_path = gate_cache_root / task / f"{bundle}.npz"
        with np.load(curve_path, allow_pickle=False) as cached:
            times = np.asarray(
                cached["telemetry_vlm_timestamp_sec"],
                dtype=np.float64,
            )
            fusion_scores = np.asarray(
                cached["telemetry_vlm_raw_ecod_score"],
                dtype=np.float64,
            )
        with np.load(dense_cache_path, allow_pickle=False) as cached:
            dense_vlm_times = np.asarray(
                cached["center_sec"],
                dtype=np.float64,
            )
            dense_margins = np.asarray(
                cached["margin"],
                dtype=np.float64,
            )
        with np.load(gate_cache_path, allow_pickle=False) as cached:
            gate_times = np.asarray(cached["center_sec"], dtype=np.float64)
            gate_p_yes = np.asarray(cached["p_yes"], dtype=np.float64)

        telemetry_scores, _ = reconstruct_telemetry_score(
            times,
            fusion_scores,
            dense_vlm_times,
            dense_margins,
        )
        events, _ = telemetry_peaks(
            times,
            telemetry_scores,
            smoothing_window=smoothing_window,
            gamma=gamma,
        )
        gate_nearest = np.asarray(
            _nearest_sample_indices(times.tolist(), gate_times.tolist()),
            dtype=np.int64,
        )
        event_probabilities = [
            float(gate_p_yes[gate_nearest[int(event.peak_index)]])
            for event in events
        ]
        peaks: dict[str, list[dict[str, float | int]]] = {
            TELEMETRY_METHOD: [
                _serialize_peak(event, rank=rank, p_yes=probability)
                for rank, (event, probability) in enumerate(
                    zip(events[:5], event_probabilities[:5]),
                    start=1,
                )
            ]
        }
        eligible_counts: dict[str, int] = {}
        for threshold in thresholds:
            method = threshold_key(threshold)
            eligible = [
                (event, probability)
                for event, probability in zip(events, event_probabilities)
                if probability > threshold
            ]
            eligible_counts[method] = len(eligible)
            peaks[method] = [
                _serialize_peak(event, rank=rank, p_yes=probability)
                for rank, (event, probability) in enumerate(
                    eligible[:5],
                    start=1,
                )
            ]
        scoring_row = {
            "category": category,
            "task_name": task,
            "bundle_id": bundle,
            "duration_sec": float(source["duration_sec"]),
            "ground_intervals": source["ground_intervals"],
            "peaks": peaks,
        }
        rows.append(scoring_row)
        output_rows.append(
            {
                **scoring_row,
                "telemetry_candidate_count": len(events),
                "eligible_candidate_counts": eligible_counts,
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    _write_jsonl_atomic(output_root / "ranked_peaks.jsonl", output_rows)
    table = {}
    for index, method in enumerate(methods):
        metrics = _score_rows(rows, method_name=method)
        metrics["bootstrap_95ci"] = _bootstrap_metrics(
            rows,
            method_name=method,
            samples=bootstrap_samples,
            seed=seed + index,
        )
        table[method] = metrics
    summary = {
        "protocol": {
            "category": category,
            "gate_source": gate_source,
            "gate_probe_spacing_sec": gate_spacing_sec,
            "source_score": (
                "Grouped ECOD score from every configured non-VLM metric"
            ),
            "smoothing_window_configured_samples": smoothing_window,
            "smoothing_window_effective_samples": (
                smoothing_window + 1
                if smoothing_window % 2 == 0
                else smoothing_window
            ),
            "selection": (
                "Extract every telemetry-only local maximum, apply strict "
                "cached p_yes > threshold gate, rank eligible peaks by "
                "telemetry-only persistence, take top 5"
            ),
            "vlm_used_for_ranking": False,
            "thresholds": list(map(float, thresholds)),
        },
        "event_episode_count": len(rows),
        "table": table,
        "retention": {
            threshold_key(threshold): {
                "episodes_with_peak": sum(
                    bool(row["peaks"][threshold_key(threshold)])
                    for row in rows
                ),
                "mean_eligible_candidate_count": float(
                    np.mean(
                        [
                            row["eligible_candidate_counts"][
                                threshold_key(threshold)
                            ]
                            for row in output_rows
                        ]
                    )
                ),
            }
            for threshold in thresholds
        },
    }
    _write_json_atomic(output_root / "evaluation.json", summary)
    return summary


def build_overall_summary(
    summaries: Sequence[dict[str, Any]],
    *,
    reference_root: Path,
    thresholds: Sequence[float],
) -> dict[str, Any]:
    methods = [TELEMETRY_METHOD, *(threshold_key(value) for value in thresholds)]
    counts = [
        int(summary["event_episode_count"]) for summary in summaries
    ]
    total = sum(counts)
    weighted = {
        method: {
            metric: sum(
                count * float(summary["table"][method][metric])
                for count, summary in zip(counts, summaries)
            )
            / total
            for metric in ("trajectory_hit_at_1", "trajectory_hit_at_5")
        }
        for method in methods
    }
    categories = {}
    reference_weighted = {
        method: {"trajectory_hit_at_1": 0.0, "trajectory_hit_at_5": 0.0}
        for method in ("vlm_only", "telemetry_vlm")
    }
    for count, summary in zip(counts, summaries):
        category = str(summary["protocol"]["category"])
        reference = json.loads(
            (reference_root / category / "evaluation.json").read_text(
                encoding="utf-8"
            )
        )
        categories[category] = {
            method: {
                metric: float(summary["table"][method][metric])
                for metric in ("trajectory_hit_at_1", "trajectory_hit_at_5")
            }
            for method in methods
        }
        categories[category]["reference"] = {
            method: {
                metric: float(reference["table"][method][metric])
                for metric in ("trajectory_hit_at_1", "trajectory_hit_at_5")
            }
            for method in ("vlm_only", "telemetry_vlm")
        }
        for method in reference_weighted:
            for metric in reference_weighted[method]:
                reference_weighted[method][metric] += (
                    count
                    * categories[category]["reference"][method][metric]
                    / total
                )
    first_protocol = summaries[0]["protocol"]
    return {
        "protocol": {
            "category_count": len(summaries),
            "category_query_rows": total,
            "overall_primary": "episode-weighted across category-query rows",
            "gate_source": first_protocol["gate_source"],
            "gate_probe_spacing_sec": first_protocol[
                "gate_probe_spacing_sec"
            ],
            "smoothing_window_effective_samples": 11,
        },
        "episode_weighted_average": weighted,
        "reference_episode_weighted_average": reference_weighted,
        "categories": categories,
    }


def _read_jsonl_stream(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _write_jsonl_atomic(
    path: Path,
    rows: Iterable[dict[str, Any]],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument(
        "--threshold",
        action="append",
        type=float,
        dest="thresholds",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument(
        "--gate-source",
        choices=("dense", "fv-action"),
        default="dense",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    thresholds = tuple(sorted(set(args.thresholds or DEFAULT_THRESHOLDS)))
    if any(not 0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError("probability thresholds must lie in [0, 1]")
    external = Path(base["output_root"]).expanduser().resolve()
    smoothing_root = external / "smoothing_seconds_ablation"
    category_root = external / "category_evaluation"
    vlm_root = external / "vlm_scores_by_category"
    if args.gate_source == "fv-action":
        gate_root = external / "fv_action_paper_baseline_by_category"
        output_root = external / "fv_action_vlm_hard_gate"
        gate_spacing_sec = 4.2
    else:
        gate_root = vlm_root
        output_root = external / "dense_vlm_hard_gate"
        gate_spacing_sec = 1.0
    if args.aggregate_only:
        summaries = [
            json.loads(
                (output_root / category / "evaluation.json").read_text(
                    encoding="utf-8"
                )
            )
            for category in categories
        ]
        overall = build_overall_summary(
            summaries,
            reference_root=category_root,
            thresholds=thresholds,
        )
        output_root.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(
            output_root / "seven_category_summary.json",
            overall,
        )
        print(json.dumps(overall["episode_weighted_average"], indent=2))
        return
    summaries = []
    for category in categories:
        summary = evaluate_category(
            category,
            source_rows_path=(
                smoothing_root / category / "ranked_peaks.jsonl"
            ),
            curve_root=smoothing_root / category / "curves",
            dense_vlm_cache_root=vlm_root / category,
            gate_cache_root=(
                gate_root / category / "coarse_scores"
                if args.gate_source == "fv-action"
                else gate_root / category
            ),
            output_root=output_root / category,
            thresholds=thresholds,
            smoothing_window=int(
                experiment["persistence"]["smoothing_window"]
            ),
            gamma=float(experiment["persistence"]["gamma"]),
            bootstrap_samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]),
            gate_source=args.gate_source,
            gate_spacing_sec=gate_spacing_sec,
        )
        summaries.append(summary)
        print(
            "RESULT "
            + category
            + " "
            + " ".join(
                f"p>{threshold:g}:"
                f"H1={summary['table'][threshold_key(threshold)]['trajectory_hit_at_1']:.3f},"
                f"H5={summary['table'][threshold_key(threshold)]['trajectory_hit_at_5']:.3f}"
                for threshold in thresholds
            ),
            flush=True,
        )
    if len(categories) == len(experiment["categories"]):
        overall = build_overall_summary(
            summaries,
            reference_root=category_root,
            thresholds=thresholds,
        )
        output_root.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(
            output_root / "seven_category_summary.json",
            overall,
        )
        print(json.dumps(overall["episode_weighted_average"], indent=2))


if __name__ == "__main__":
    main()
