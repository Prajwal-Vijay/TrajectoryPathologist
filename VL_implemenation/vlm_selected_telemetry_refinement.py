"""Select candidates by raw VLM probability and use telemetry only to refine time."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.events.metric_selector import (
    _centered_savgol_filter,
    _local_maxima_indices,
)
from pathologist.metrics.surprise import (
    _nearest_sample_indices,
    ecod_scores,
)

from VL_implemenation.category_evaluation import (
    _read_jsonl,
    _write_json_atomic,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    selected_categories,
)


RADII_SEC = (1.0, 2.0, 4.0)
REFERENCE_METHODS = (
    "existing_vlm_persistence",
    "existing_fusion_persistence",
)
PROPOSED_METHODS = (
    "raw_vlm_max",
    "fusion_peaks_reranked_by_vlm",
    "nearest_telemetry_local_max",
    *tuple(f"fusion_local_snap_{radius:g}s" for radius in RADII_SEC),
)
METHODS = (*REFERENCE_METHODS, *PROPOSED_METHODS)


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
    parser.add_argument("--limit", type=int)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    external_root = Path(base["output_root"]).expanduser().resolve()
    ranked_root = external_root / "category_evaluation"
    diagnostic_root = external_root / "dense_fixed_width_comparison"
    output_root = external_root / "vlm_selected_telemetry_refinement"
    smoothing_window = int(experiment["persistence"]["smoothing_window"])

    by_category: dict[str, list[dict[str, Any]]] = {}
    for category in categories:
        ranked_rows = [
            row
            for row in _read_jsonl(
                ranked_root / category / "ranked_peaks.jsonl"
            )
            if row.get("ground_intervals")
        ]
        if args.limit is not None:
            ranked_rows = ranked_rows[: args.limit]
        rows = []
        for index, ranked in enumerate(ranked_rows, start=1):
            curve_path = (
                diagnostic_root
                / category
                / "diagnostic_curves"
                / str(ranked["task_name"])
                / f"{ranked['bundle_id']}.npz"
            )
            rows.append(
                evaluate_row(
                    ranked,
                    curve_path=curve_path,
                    smoothing_window=smoothing_window,
                )
            )
            if index % 50 == 0 or index == len(ranked_rows):
                print(
                    f"[{category}] cached refinement "
                    f"{index}/{len(ranked_rows)}",
                    flush=True,
                )
        by_category[category] = rows
        _write_jsonl_atomic(output_root / category / "rows.jsonl", rows)
        _write_json_atomic(
            output_root / category / "evaluation.json",
            score_rows(rows),
        )

    all_rows = [
        row for category in categories for row in by_category[category]
    ]
    overall = score_rows(all_rows)
    overall["hierarchical_bootstrap_95ci"] = hierarchical_bootstrap(
        all_rows,
        samples=args.bootstrap_samples,
        seed=int(experiment["evaluation"]["seed"]),
    )
    summary = {
        "protocol": {
            "population": "category-positive episode-query rows",
            "selection_signal": "raw cached VLM Yes-minus-No margin only",
            "fusion_local_snap": (
                "Choose global raw-VLM maximum, then move to the highest "
                "smoothed fusion local maximum within the stated radius"
            ),
            "fusion_peaks_reranked_by_vlm": (
                "Use all existing fusion persistence local maxima, rank by "
                "nearest raw VLM margin, then persistence only as a tie-break"
            ),
            "nearest_telemetry_local_max": (
                "Choose global raw-VLM maximum, then move to the nearest "
                "smoothed telemetry-only local maximum"
            ),
            "smoothing_window_samples": smoothing_window,
            "radii_sec": list(RADII_SEC),
            "vlm_inference_rerun": False,
            "bootstrap": (
                "Tasks resampled first, then physical episodes within task; "
                "category-query rows remain clustered"
            ),
            "bootstrap_samples": args.bootstrap_samples,
            "category_query_count": len(all_rows),
            "physical_episode_count": len(
                {row["bundle_id"] for row in all_rows}
            ),
            "task_count": len({row["task_name"] for row in all_rows}),
        },
        "overall": overall,
        "categories": {
            category: score_rows(rows)
            for category, rows in by_category.items()
        },
    }
    _write_json_atomic(output_root / "seven_category_summary.json", summary)
    print(json.dumps(overall, indent=2, sort_keys=True), flush=True)


def evaluate_row(
    ranked: dict[str, Any],
    *,
    curve_path: Path,
    smoothing_window: int,
) -> dict[str, Any]:
    if not curve_path.is_file():
        raise FileNotFoundError(f"Missing diagnostic curve: {curve_path}")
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
        telemetry_raw = np.asarray(
            cached["telemetry_group_mean"],
            dtype=np.float64,
        )
    if not len(vlm_times):
        raise RuntimeError(f"Empty VLM curve: {curve_path}")

    vlm_index = int(np.argmax(vlm_margins))
    vlm_time = float(vlm_times[vlm_index])
    predictions: dict[str, dict[str, Any]] = {
        "raw_vlm_max": {
            "time_sec": vlm_time,
            "vlm_margin": float(vlm_margins[vlm_index]),
        },
        "existing_vlm_persistence": _frozen_prediction(
            ranked,
            "vlm_only",
        ),
        "existing_fusion_persistence": _frozen_prediction(
            ranked,
            "telemetry_vlm",
        ),
        "fusion_peaks_reranked_by_vlm": rerank_fusion_peaks_by_vlm(
            ranked,
            vlm_times=vlm_times,
            vlm_margins=vlm_margins,
        ),
    }

    if len(telemetry_times):
        telemetry_scores = np.asarray(
            _centered_savgol_filter(
                telemetry_raw.tolist(),
                smoothing_window,
            ),
            dtype=np.float64,
        )
        telemetry_maxima = _local_maxima_indices(
            telemetry_scores.tolist()
        )
        telemetry_index = nearest_local_maximum(
            telemetry_times,
            telemetry_scores,
            maxima=telemetry_maxima,
            target_sec=vlm_time,
        )
        predictions["nearest_telemetry_local_max"] = {
            "time_sec": float(telemetry_times[telemetry_index]),
            "source_vlm_time_sec": vlm_time,
            "shift_sec": float(telemetry_times[telemetry_index] - vlm_time),
            "telemetry_score": float(telemetry_scores[telemetry_index]),
        }

        nearest_vlm = _nearest_sample_indices(
            telemetry_times.tolist(),
            vlm_times.tolist(),
        )
        aligned_margins = vlm_margins[nearest_vlm]
        aligned_vlm_ecod = np.asarray(
            ecod_scores(aligned_margins.tolist()).right_tail_scores,
            dtype=np.float64,
        )
        fusion_scores = np.asarray(
            _centered_savgol_filter(
                (telemetry_raw + aligned_vlm_ecod).tolist(),
                smoothing_window,
            ),
            dtype=np.float64,
        )
        fusion_maxima = _local_maxima_indices(fusion_scores.tolist())
        for radius in RADII_SEC:
            peak_index = strongest_local_maximum_in_radius(
                telemetry_times,
                fusion_scores,
                maxima=fusion_maxima,
                target_sec=vlm_time,
                radius_sec=radius,
            )
            predictions[f"fusion_local_snap_{radius:g}s"] = {
                "time_sec": float(telemetry_times[peak_index]),
                "source_vlm_time_sec": vlm_time,
                "shift_sec": float(telemetry_times[peak_index] - vlm_time),
                "fusion_score": float(fusion_scores[peak_index]),
                "radius_sec": radius,
            }
    else:
        predictions["nearest_telemetry_local_max"] = {
            "time_sec": vlm_time,
            "source_vlm_time_sec": vlm_time,
            "shift_sec": 0.0,
            "fallback": "telemetry_unavailable",
        }
        for radius in RADII_SEC:
            predictions[f"fusion_local_snap_{radius:g}s"] = {
                "time_sec": vlm_time,
                "source_vlm_time_sec": vlm_time,
                "shift_sec": 0.0,
                "radius_sec": radius,
                "fallback": "telemetry_unavailable",
            }

    ground = ranked["ground_intervals"]
    for prediction in predictions.values():
        prediction["hit"] = point_hit(
            float(prediction["time_sec"]),
            ground,
        )
    return {
        "category": ranked["category"],
        "task_name": ranked["task_name"],
        "bundle_id": ranked["bundle_id"],
        "duration_sec": float(ranked["duration_sec"]),
        "ground_intervals": ground,
        "predictions": predictions,
    }


def rerank_fusion_peaks_by_vlm(
    ranked: dict[str, Any],
    *,
    vlm_times: np.ndarray,
    vlm_margins: np.ndarray,
) -> dict[str, Any]:
    candidates = ranked.get("all_peaks", {}).get("telemetry_vlm", [])
    if not candidates:
        return _frozen_prediction(ranked, "telemetry_vlm")
    candidate_times = [float(item["time_sec"]) for item in candidates]
    nearest = _nearest_sample_indices(
        candidate_times,
        vlm_times.tolist(),
    )
    scored = [
        (
            float(vlm_margins[vlm_index]),
            float(candidate.get("persistence", 0.0)),
            -abs(candidate_times[index] - float(vlm_times[vlm_index])),
            -candidate_times[index],
            index,
            vlm_index,
        )
        for index, (candidate, vlm_index) in enumerate(
            zip(candidates, nearest)
        )
    ]
    *_, candidate_index, vlm_index = max(scored)
    candidate = candidates[candidate_index]
    return {
        "time_sec": float(candidate["time_sec"]),
        "vlm_margin": float(vlm_margins[vlm_index]),
        "nearest_vlm_time_sec": float(vlm_times[vlm_index]),
        "persistence_tiebreak": float(candidate.get("persistence", 0.0)),
        "candidate_count": len(candidates),
    }


def strongest_local_maximum_in_radius(
    times: np.ndarray,
    scores: np.ndarray,
    *,
    maxima: Sequence[int],
    target_sec: float,
    radius_sec: float,
) -> int:
    candidates = [
        int(index)
        for index in maxima
        if abs(float(times[index]) - target_sec) <= radius_sec
    ]
    if not candidates:
        candidates = np.flatnonzero(
            np.abs(times - target_sec) <= radius_sec
        ).astype(int).tolist()
    if not candidates:
        return int(np.argmin(np.abs(times - target_sec)))
    return max(
        candidates,
        key=lambda index: (
            float(scores[index]),
            -abs(float(times[index]) - target_sec),
            -float(times[index]),
        ),
    )


def nearest_local_maximum(
    times: np.ndarray,
    scores: np.ndarray,
    *,
    maxima: Sequence[int],
    target_sec: float,
) -> int:
    candidates = [int(index) for index in maxima]
    if not candidates:
        return int(np.argmin(np.abs(times - target_sec)))
    return min(
        candidates,
        key=lambda index: (
            abs(float(times[index]) - target_sec),
            -float(scores[index]),
            float(times[index]),
        ),
    )


def _frozen_prediction(
    ranked: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    peaks = ranked.get("peaks", {}).get(method, [])
    if not peaks:
        raise RuntimeError(
            f"Missing frozen {method} peak for {ranked['bundle_id']}"
        )
    peak = peaks[0]
    return {
        "time_sec": float(peak["time_sec"]),
        "persistence": float(peak.get("persistence", 0.0)),
    }


def point_hit(
    point_sec: float,
    intervals: Sequence[dict[str, Any]],
) -> bool:
    return any(
        float(interval["start_sec"])
        <= point_sec
        < float(interval["end_sec"])
        for interval in intervals
    )


def score_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for method in METHODS:
        shifts = [
            abs(float(row["predictions"][method]["shift_sec"]))
            for row in rows
            if "shift_sec" in row["predictions"][method]
        ]
        output[method] = {
            "count": len(rows),
            "hit_at_1": (
                sum(bool(row["predictions"][method]["hit"]) for row in rows)
                / len(rows)
                if rows
                else None
            ),
            "mean_absolute_shift_sec": (
                float(np.mean(shifts)) if shifts else None
            ),
        }
    return output


def hierarchical_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    task_episodes: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        task_episodes[str(row["task_name"])][str(row["bundle_id"])].append(
            row
        )
    tasks = list(task_episodes)
    distributions = {method: [] for method in METHODS}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        sampled = []
        for task_index in rng.integers(0, len(tasks), len(tasks)):
            episodes = list(task_episodes[tasks[task_index]].values())
            for episode_index in rng.integers(
                0,
                len(episodes),
                len(episodes),
            ):
                sampled.extend(episodes[episode_index])
        for method in METHODS:
            distributions[method].append(
                sum(
                    bool(row["predictions"][method]["hit"])
                    for row in sampled
                )
                / len(sampled)
            )
    return {
        method: [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]
        for method, values in distributions.items()
    }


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
