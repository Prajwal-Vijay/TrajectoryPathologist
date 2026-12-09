"""Evaluate cached REASSEMBLE PRISM curves against failed low-level segments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathologist.events.metric_selector import _extract_surprise_flood_events
from VL_implemenation.direct_vlm_telemetry_soft_gate import (
    within_episode_timestep_auroc,
)
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


def _inside_mask(
    timestamps: np.ndarray,
    intervals: Sequence[dict[str, Any]],
) -> np.ndarray:
    mask = np.zeros(len(timestamps), dtype=bool)
    for interval in intervals:
        mask |= (timestamps >= float(interval["start_sec"])) & (
            timestamps < float(interval["end_sec"])
        )
    return mask


def _summary(values: Sequence[float]) -> dict[str, Any]:
    clean = np.asarray(
        [value for value in values if np.isfinite(value)],
        dtype=np.float64,
    )
    return {
        "valid_trajectory_count": len(clean),
        "mean": float(np.mean(clean)) if len(clean) else None,
        "median": float(np.median(clean)) if len(clean) else None,
        "standard_deviation": (
            float(np.std(clean, ddof=1)) if len(clean) > 1 else None
        ),
        "above_0_5_count": int(np.sum(clean > 0.5)),
        "equal_0_5_count": int(np.sum(clean == 0.5)),
        "below_0_5_count": int(np.sum(clean < 0.5)),
    }


def _cluster_bootstrap(
    rows: Sequence[dict[str, Any]],
    field: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    by_recording: dict[str, list[float]] = {}
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        by_recording.setdefault(str(row["h5_path"]), []).append(float(value))
    clusters = sorted(by_recording)
    if not clusters:
        return {
            "cluster_count": 0,
            "samples": samples,
            "seed": seed,
            "ci_95": None,
            "standard_error": None,
        }
    rng = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        values = [
            value
            for cluster in sampled
            for value in by_recording[str(cluster)]
        ]
        draws[index] = float(np.mean(values))
    return {
        "cluster_count": len(clusters),
        "samples": samples,
        "seed": seed,
        "ci_95": [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        "standard_error": float(np.std(draws, ddof=1)),
    }


def _plot_diagnostic(
    row: dict[str, Any],
    curve: dict[str, Any],
    output_root: Path,
) -> list[str]:
    times = np.asarray(curve["timestamps_sec"], dtype=np.float64)
    raw = np.asarray(curve["raw_scores"], dtype=np.float64)
    smoothed = np.asarray(curve["smoothed_scores"], dtype=np.float64)
    intervals = row["failed_intervals"]
    peaks = row["selected_peak_secs"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)
    for axis, values, title in (
        (axes[0], raw, "Raw PRISM aggregate ECOD"),
        (axes[1], smoothed, "Deployed smoothed PRISM curve"),
    ):
        axis.plot(times, values, color="#3775BA", linewidth=1.2)
        for interval_index, interval in enumerate(intervals):
            axis.axvspan(
                float(interval["start_sec"]),
                float(interval["end_sec"]),
                color="#B64342",
                alpha=0.18,
                label="Failed low-level interval"
                if interval_index == 0
                else None,
            )
        for peak_index, peak in enumerate(peaks):
            axis.axvline(
                peak,
                color="#E69F00",
                linewidth=0.9,
                alpha=0.8,
                label="Selected PRISM peak" if peak_index == 0 else None,
            )
        axis.set_ylabel("ECOD score")
        axis.set_title(title, fontweight="bold")
        axis.grid(axis="y", alpha=0.25)
    axes[1].set_xlabel("Time within high-level trajectory (s)")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    fig.suptitle(
        (
            f"{row['bundle_id']} · occupancy={100 * row['occupancy']:.1f}% · "
            f"smoothed AUROC={row['smoothed_auroc']:.3f}"
        ),
        fontweight="bold",
    )
    fig.tight_layout()
    output_root.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("png", "pdf"):
        path = output_root / f"representative_prism_curve.{extension}"
        fig.savefig(
            path,
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
        paths.append(str(path))
    plt.close(fig)
    return paths


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = [
        "bundle_id",
        "h5_path",
        "task_kind",
        "sample_count",
        "inside_sample_count",
        "outside_sample_count",
        "occupancy",
        "duration_occupancy",
        "raw_auroc",
        "smoothed_auroc",
        "raw_peak_count",
        "raw_inside_peak_count",
        "raw_peak_height_auroc",
        "raw_peak_persistence_auroc",
        "smoothed_peak_count",
        "smoothed_inside_peak_count",
        "smoothed_peak_height_auroc",
        "smoothed_peak_persistence_auroc",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(
            "/home/helen/Documents/TrajectoryPathologist/"
            "REASSEMBLE__outputs_persistence"
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260805)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(
        (args.input_root / "reassemble_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    duration_occupancy = {
        str(row["bundle_id"]): float(
            row["failed_low_level_coverage"][
                "failed_low_level_coverage_fraction"
            ]
        )
        for row in manifest
        if row.get("included")
    }
    metric_rows = {}
    for line in (
        args.input_root / "reassemble_eval.jsonl"
    ).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("selector_name") == "metric":
            metric_rows[str(row["bundle_id"])] = row

    rows = []
    curves = {}
    for bundle_id, metric_row in metric_rows.items():
        curve_path = (
            args.input_root / "ecod_aggregates" / f"{bundle_id}.json"
        )
        if not curve_path.is_file():
            continue
        curve = json.loads(curve_path.read_text(encoding="utf-8"))
        if not curve.get("available"):
            continue
        times = np.asarray(curve["timestamps_sec"], dtype=np.float64)
        raw = np.asarray(curve["raw_scores"], dtype=np.float64)
        smoothed = np.asarray(
            curve["smoothed_scores"], dtype=np.float64
        )
        intervals = list(metric_row["failed_segments"]["low"])
        inside = _inside_mask(times, intervals)
        raw_peaks = _extract_surprise_flood_events(
            timestamps=times.tolist(),
            scores=raw.tolist(),
            gamma=0.5,
        )
        smoothed_peaks = _extract_surprise_flood_events(
            timestamps=times.tolist(),
            scores=smoothed.tolist(),
            gamma=0.5,
        )
        raw_peak_times = np.asarray(
            [peak.peak_sec for peak in raw_peaks], dtype=np.float64
        )
        smoothed_peak_times = np.asarray(
            [peak.peak_sec for peak in smoothed_peaks], dtype=np.float64
        )
        raw_peak_inside = _inside_mask(raw_peak_times, intervals)
        smoothed_peak_inside = _inside_mask(
            smoothed_peak_times,
            intervals,
        )
        row = {
            "bundle_id": bundle_id,
            "h5_path": metric_row["h5_path"],
            "task_kind": metric_row["high_level_task_kind"],
            "sample_count": len(times),
            "inside_sample_count": int(np.sum(inside)),
            "outside_sample_count": int(np.sum(~inside)),
            "occupancy": float(np.mean(inside)),
            "duration_occupancy": duration_occupancy[bundle_id],
            "raw_auroc": within_episode_timestep_auroc(
                times,
                raw,
                intervals,
            ),
            "smoothed_auroc": within_episode_timestep_auroc(
                times,
                smoothed,
                intervals,
            ),
            "raw_peak_count": len(raw_peaks),
            "raw_inside_peak_count": int(np.sum(raw_peak_inside)),
            "raw_peak_height_auroc": within_episode_timestep_auroc(
                raw_peak_times,
                np.asarray(
                    [peak.peak_score for peak in raw_peaks],
                    dtype=np.float64,
                ),
                intervals,
            ),
            "raw_peak_persistence_auroc": within_episode_timestep_auroc(
                raw_peak_times,
                np.asarray(
                    [peak.persistence for peak in raw_peaks],
                    dtype=np.float64,
                ),
                intervals,
            ),
            "smoothed_peak_count": len(smoothed_peaks),
            "smoothed_inside_peak_count": int(
                np.sum(smoothed_peak_inside)
            ),
            "smoothed_peak_height_auroc": (
                within_episode_timestep_auroc(
                    smoothed_peak_times,
                    np.asarray(
                        [peak.peak_score for peak in smoothed_peaks],
                        dtype=np.float64,
                    ),
                    intervals,
                )
            ),
            "smoothed_peak_persistence_auroc": (
                within_episode_timestep_auroc(
                    smoothed_peak_times,
                    np.asarray(
                        [peak.persistence for peak in smoothed_peaks],
                        dtype=np.float64,
                    ),
                    intervals,
                )
            ),
            "failed_intervals": intervals,
            "selected_peak_secs": [
                float(peak["peak_sec"])
                for peak in metric_row["selected_peaks"][:5]
            ],
        }
        rows.append(row)
        curves[bundle_id] = curve

    valid_rows = [
        row for row in rows if row["smoothed_auroc"] is not None
    ]
    task_kinds = sorted({str(row["task_kind"]) for row in valid_rows})
    occupancy_strata = (
        ("<25%", lambda value: value < 0.25),
        ("25–<50%", lambda value: 0.25 <= value < 0.50),
        ("50–<75%", lambda value: 0.50 <= value < 0.75),
        ("75–<100%", lambda value: 0.75 <= value < 1.0),
        ("100%", lambda value: value == 1.0),
    )
    output_root = args.input_root / "prism_auroc"
    summary = {
        "protocol": {
            "dataset": "REASSEMBLE",
            "population": "failed high-level action trajectories",
            "positive_class": "timestamps inside failed low-level intervals",
            "negative_class": "timestamps outside failed low-level intervals",
            "auroc_unit": (
                "within-trajectory timestep AUROC, then unweighted mean "
                "across valid trajectories"
            ),
            "interval_semantics": "half-open [start_sec, end_sec)",
            "curve": "aggregate PRISM ECOD score",
            "smoothed_curve": (
                "deployed centered Savitzky-Golay curve, window length 10"
            ),
            "undefined_policy": (
                "exclude trajectories without both positive and negative "
                "score samples"
            ),
        },
        "trajectory_count": len(rows),
        "valid_auroc_trajectory_count": len(valid_rows),
        "undefined_auroc_trajectory_count": len(rows) - len(valid_rows),
        "undefined_no_inside_count": sum(
            row["inside_sample_count"] == 0 for row in rows
        ),
        "undefined_no_outside_count": sum(
            row["outside_sample_count"] == 0 for row in rows
        ),
        "occupancy": {
            "mean": float(np.mean([row["occupancy"] for row in rows])),
            "median": float(np.median([row["occupancy"] for row in rows])),
        },
        "raw_prism": {
            **_summary(
                [
                    float(row["raw_auroc"])
                    for row in valid_rows
                    if row["raw_auroc"] is not None
                ]
            ),
            "recording_clustered_bootstrap": _cluster_bootstrap(
                valid_rows,
                "raw_auroc",
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
        },
        "smoothed_prism": {
            **_summary(
                [float(row["smoothed_auroc"]) for row in valid_rows]
            ),
            "recording_clustered_bootstrap": _cluster_bootstrap(
                valid_rows,
                "smoothed_auroc",
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
        },
        "all_local_maxima": {
            "protocol": (
                "Within each trajectory, extract every non-boundary local "
                "maximum with the deployed surprise-flood topology. Label "
                "a maximum positive when its peak time is inside a failed "
                "low-level interval. Compare a random inside maximum with "
                "a random outside maximum; trajectories lacking either "
                "class are excluded."
            ),
            "raw_peak_height": {
                **_summary(
                    [
                        float(row["raw_peak_height_auroc"])
                        for row in rows
                        if row["raw_peak_height_auroc"] is not None
                    ]
                ),
                "recording_clustered_bootstrap": _cluster_bootstrap(
                    rows,
                    "raw_peak_height_auroc",
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                ),
            },
            "raw_peak_persistence": {
                **_summary(
                    [
                        float(row["raw_peak_persistence_auroc"])
                        for row in rows
                        if row["raw_peak_persistence_auroc"] is not None
                    ]
                ),
                "recording_clustered_bootstrap": _cluster_bootstrap(
                    rows,
                    "raw_peak_persistence_auroc",
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                ),
            },
            "smoothed_peak_height": {
                **_summary(
                    [
                        float(row["smoothed_peak_height_auroc"])
                        for row in rows
                        if row["smoothed_peak_height_auroc"] is not None
                    ]
                ),
                "recording_clustered_bootstrap": _cluster_bootstrap(
                    rows,
                    "smoothed_peak_height_auroc",
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                ),
            },
            "smoothed_peak_persistence": {
                **_summary(
                    [
                        float(row["smoothed_peak_persistence_auroc"])
                        for row in rows
                        if row["smoothed_peak_persistence_auroc"] is not None
                    ]
                ),
                "recording_clustered_bootstrap": _cluster_bootstrap(
                    rows,
                    "smoothed_peak_persistence_auroc",
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                ),
            },
            "total_raw_peak_count": sum(
                row["raw_peak_count"] for row in rows
            ),
            "total_smoothed_peak_count": sum(
                row["smoothed_peak_count"] for row in rows
            ),
            "raw_peak_inside_share": (
                sum(row["raw_inside_peak_count"] for row in rows)
                / sum(row["raw_peak_count"] for row in rows)
            ),
            "smoothed_peak_inside_share": (
                sum(row["smoothed_inside_peak_count"] for row in rows)
                / sum(row["smoothed_peak_count"] for row in rows)
            ),
        },
        "by_duration_occupancy": {
            label: {
                "trajectory_count": len(stratum_rows),
                "mean_duration_occupancy": (
                    float(
                        np.mean(
                            [
                                row["duration_occupancy"]
                                for row in stratum_rows
                            ]
                        )
                    )
                    if stratum_rows
                    else None
                ),
                "smoothed_dense_timestep": {
                    **_summary(
                        [
                            float(row["smoothed_auroc"])
                            for row in stratum_rows
                            if row["smoothed_auroc"] is not None
                        ]
                    ),
                    "recording_clustered_bootstrap": _cluster_bootstrap(
                        stratum_rows,
                        "smoothed_auroc",
                        samples=args.bootstrap_samples,
                        seed=args.seed,
                    ),
                },
                "smoothed_local_maximum_height": {
                    **_summary(
                        [
                            float(row["smoothed_peak_height_auroc"])
                            for row in stratum_rows
                            if row["smoothed_peak_height_auroc"] is not None
                        ]
                    ),
                    "recording_clustered_bootstrap": _cluster_bootstrap(
                        stratum_rows,
                        "smoothed_peak_height_auroc",
                        samples=args.bootstrap_samples,
                        seed=args.seed,
                    ),
                },
                "smoothed_local_maximum_persistence": {
                    **_summary(
                        [
                            float(
                                row[
                                    "smoothed_peak_persistence_auroc"
                                ]
                            )
                            for row in stratum_rows
                            if row["smoothed_peak_persistence_auroc"]
                            is not None
                        ]
                    ),
                    "recording_clustered_bootstrap": _cluster_bootstrap(
                        stratum_rows,
                        "smoothed_peak_persistence_auroc",
                        samples=args.bootstrap_samples,
                        seed=args.seed,
                    ),
                },
            }
            for label, predicate in occupancy_strata
            for stratum_rows in [
                [
                    row
                    for row in rows
                    if predicate(float(row["duration_occupancy"]))
                ]
            ]
        },
        "by_task_kind": {
            task_kind: {
                "trajectory_count": sum(
                    row["task_kind"] == task_kind for row in rows
                ),
                "valid_trajectory_count": sum(
                    row["task_kind"] == task_kind for row in valid_rows
                ),
                "raw_prism": _summary(
                    [
                        float(row["raw_auroc"])
                        for row in valid_rows
                        if row["task_kind"] == task_kind
                        and row["raw_auroc"] is not None
                    ]
                ),
                "smoothed_prism": _summary(
                    [
                        float(row["smoothed_auroc"])
                        for row in valid_rows
                        if row["task_kind"] == task_kind
                    ]
                ),
                "smoothed_peak_height": _summary(
                    [
                        float(row["smoothed_peak_height_auroc"])
                        for row in rows
                        if row["task_kind"] == task_kind
                        and row["smoothed_peak_height_auroc"] is not None
                    ]
                ),
                "smoothed_peak_persistence": _summary(
                    [
                        float(row["smoothed_peak_persistence_auroc"])
                        for row in rows
                        if row["task_kind"] == task_kind
                        and row["smoothed_peak_persistence_auroc"]
                        is not None
                    ]
                ),
            }
            for task_kind in task_kinds
        },
    }
    representative = min(
        valid_rows,
        key=lambda row: abs(
            float(row["smoothed_auroc"])
            - float(summary["smoothed_prism"]["median"])
        ),
    )
    summary["diagnostic"] = {
        "representative_bundle_id": representative["bundle_id"],
        "paths": _plot_diagnostic(
            representative,
            curves[representative["bundle_id"]],
            output_root,
        ),
    }
    write_json_atomic(output_root / "summary.json", summary)
    _write_csv(output_root / "per_trajectory.csv", rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
