"""Audit whole-video Qwen parsing, timestamp geometry, and model input budget."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("VL_implemenation/config.json"),
    )
    parser.add_argument("--category", default="acquire_release")
    parser.add_argument("--spot-check-count", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    root = (
        Path(config["output_root"]).expanduser().resolve()
        / "whole_video_category_localization"
        / args.category
    )
    response_paths = sorted((root / "responses").glob("**/*.json"))
    if not response_paths:
        raise FileNotFoundError(f"No responses found under {root}")
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in response_paths
    ]
    completed = [row for row in rows if row.get("status") == "complete"]
    audit = _audit_rows(completed)
    audit["category"] = args.category
    audit["response_count"] = len(rows)
    audit["completed_count"] = len(completed)

    audit_root = root / "audit"
    audit_root.mkdir(parents=True, exist_ok=True)
    figure_path = audit_root / "predicted_midpoints_vs_duration.png"
    _plot_midpoints(completed, figure_path)
    audit["midpoint_plot"] = str(figure_path)

    spot_rows = _spot_checks(
        completed,
        count=args.spot_check_count,
    )
    spot_path = audit_root / "spot_check_10.csv"
    _write_csv(spot_path, spot_rows)
    audit["spot_check_csv"] = str(spot_path)
    audit["spot_check_summary"] = {
        "count": len(spot_rows),
        "top1_hit_count": sum(row["top1_hit"] for row in spot_rows),
        "hit_at_5_count": sum(row["hit_at_5"] for row in spot_rows),
        "maximum_range_midpoint_arithmetic_error_sec": max(
            (
                float(row["maximum_midpoint_arithmetic_error_sec"])
                for row in spot_rows
            ),
            default=0.0,
        ),
    }
    summary_path = audit_root / "audit_summary.json"
    write_json_atomic(summary_path, audit)
    print(json.dumps(audit, indent=2, sort_keys=True))


def _audit_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(str(row.get("parse_status")) for row in rows)
    event_counts = [len(row.get("events", [])) for row in rows]
    usable = [row for row in rows if row.get("events")]
    parse_failures = [
        row
        for row in rows
        if row.get("parse_status")
        not in {"valid_event", "valid_no_event"}
    ]
    valid_empty = [
        row for row in rows if row.get("parse_status") == "valid_no_event"
    ]
    events = [
        (row, event)
        for row in rows
        for event in row.get("events", [])
    ]
    normalized_midpoints = [
        float(event["trajectory_midpoint_sec"])
        / float(row["duration_sec"])
        for row, event in events
        if float(row["duration_sec"]) > 0
    ]
    representation_counts = Counter(
        str(event.get("representation")) for _, event in events
    )
    hit_flags = [
        _point_hit(
            float(event["trajectory_midpoint_sec"]),
            row["ground_intervals"],
        )
        for row, event in events
    ]

    raw_out_of_bounds = 0
    raw_event_count = 0
    for row in rows:
        payload = row.get("parsed_payload")
        if not isinstance(payload, dict):
            continue
        payload_events = payload.get("events")
        if not isinstance(payload_events, list):
            continue
        duration = float(row["mosaic"]["video_duration_sec"])
        for event in payload_events[:5]:
            if not isinstance(event, dict):
                continue
            values = []
            for key in ("time_sec", "start_sec", "end_sec"):
                value = event.get(key)
                if isinstance(value, (int, float)):
                    values.append(float(value))
            if values:
                raw_event_count += 1
                raw_out_of_bounds += int(
                    any(value < 0.0 or value > duration for value in values)
                )

    truncation_like = sum(
        str(row.get("raw_answer", "")).lstrip().startswith('{"events"')
        and not str(row.get("raw_answer", "")).rstrip().endswith("}")
        for row in parse_failures
    )
    frame_budget = _frame_budget(rows)
    count = len(rows)
    midpoint_quantiles = (
        np.quantile(normalized_midpoints, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
        .astype(float)
        .tolist()
        if normalized_midpoints
        else []
    )
    return {
        "parse_and_miss_rate": {
            "query_count": count,
            "status_counts": dict(status_counts),
            "strict_parse_or_schema_failure_count": len(parse_failures),
            "strict_parse_or_schema_failure_rate": _rate(
                len(parse_failures),
                count,
            ),
            "valid_no_event_count": len(valid_empty),
            "valid_no_event_rate": _rate(len(valid_empty), count),
            "no_usable_interval_count": count - len(usable),
            "no_usable_interval_rate": _rate(
                count - len(usable),
                count,
            ),
            "usable_interval_query_count": len(usable),
            "usable_interval_query_rate": _rate(len(usable), count),
            "total_usable_interval_count": len(events),
            "mean_intervals_per_all_queries": (
                len(events) / count if count else None
            ),
            "mean_intervals_per_usable_query": (
                len(events) / len(usable) if usable else None
            ),
            "usable_interval_count_distribution": {
                str(key): value
                for key, value in sorted(Counter(event_counts).items())
            },
            "unparseable_outputs_looking_token_truncated": truncation_like,
        },
        "timestamp_range": {
            "prediction_count": len(events),
            "representation_counts": dict(representation_counts),
            "raw_parsed_event_count_checked": raw_event_count,
            "raw_event_count_outside_video_duration": raw_out_of_bounds,
            "stored_event_count_outside_trajectory_duration": sum(
                float(event["trajectory_midpoint_sec"]) < 0
                or float(event["trajectory_midpoint_sec"])
                > float(row["duration_sec"])
                for row, event in events
            ),
            "normalized_midpoint_quantiles": {
                key: value
                for key, value in zip(
                    ("min", "p10", "p25", "median", "p75", "p90", "max"),
                    midpoint_quantiles,
                )
            },
            "fraction_in_first_10_percent": _fraction_at_most(
                normalized_midpoints,
                0.10,
            ),
            "fraction_in_first_25_percent": _fraction_at_most(
                normalized_midpoints,
                0.25,
            ),
            "fraction_in_first_half": _fraction_at_most(
                normalized_midpoints,
                0.50,
            ),
            "event_level_point_hit_rate": (
                float(np.mean(hit_flags)) if hit_flags else None
            ),
        },
        "frame_budget": frame_budget,
    }


def _frame_budget(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        row
        for row in rows
        if row.get("model_input", {}).get("decoded_video_shapes")
        and row.get("mosaic")
    ]
    if not candidates:
        return {}
    example = min(
        candidates,
        key=lambda row: abs(float(row["duration_sec"]) - 190.0),
    )
    shape = [
        int(value)
        for value in example["model_input"]["decoded_video_shapes"][0]
    ]
    frame_count, _, height, width = shape
    metadata = example["model_input"]["original_video_metadata"][0]
    indices = [int(value) for value in metadata.get("frames_indices", [])]
    mosaic = example["mosaic"]
    source_pixels = int(mosaic["output_height"]) * int(
        mosaic["output_width"]
    )
    decoded_pixels = height * width
    video_duration = float(mosaic["video_duration_sec"])
    return {
        "example_task_name": example["task_name"],
        "example_bundle_id": example["bundle_id"],
        "trajectory_duration_sec": float(example["duration_sec"]),
        "mosaic_video_duration_sec": video_duration,
        "mosaic_source_shape_thw": [
            int(mosaic["frame_count"]),
            int(mosaic["output_height"]),
            int(mosaic["output_width"]),
        ],
        "decoded_model_shape_tchw": shape,
        "decoded_frame_count": frame_count,
        "decoded_effective_fps": (
            frame_count / video_duration if video_duration else None
        ),
        "requested_model_sample_fps": float(
            example["model_input"]["model_sample_fps_requested"]
        ),
        "metadata_fps": float(metadata.get("fps", 0.0)),
        "metadata_total_num_frames": int(
            metadata.get("total_num_frames", 0)
        ),
        "metadata_first_frame_index": indices[0] if indices else None,
        "metadata_last_frame_index": indices[-1] if indices else None,
        "metadata_sampled_index_count": len(indices),
        "temporal_frame_retention_fraction": (
            frame_count / int(mosaic["frame_count"])
            if int(mosaic["frame_count"])
            else None
        ),
        "source_pixels_per_frame": source_pixels,
        "decoded_pixels_per_frame": decoded_pixels,
        "spatial_pixel_retention_fraction": (
            decoded_pixels / source_pixels if source_pixels else None
        ),
        "input_token_count": int(
            example["model_input"]["input_token_count"]
        ),
        "total_pixels_setting": int(
            example["model_input"]["total_pixels"]
        ),
        "metadata_rebased_to_window": bool(
            example["model_input"]["metadata_rebased_to_window"]
        ),
    }


def _spot_checks(
    rows: Sequence[dict[str, Any]],
    *,
    count: int,
) -> list[dict[str, Any]]:
    event_rows = [row for row in rows if row.get("events")]
    hits = [row for row in event_rows if _row_hit(row, 5)]
    misses = [row for row in event_rows if not _row_hit(row, 5)]
    selected = []
    half = count // 2
    selected.extend(sorted(hits, key=_row_key)[:half])
    selected.extend(sorted(misses, key=_row_key)[: count - len(selected)])
    if len(selected) < count:
        used = {row["bundle_id"] for row in selected}
        selected.extend(
            row
            for row in sorted(event_rows, key=_row_key)
            if row["bundle_id"] not in used
        )
        selected = selected[:count]

    output = []
    for row in selected:
        serialized_events = []
        midpoint_errors = []
        for event in row["events"]:
            if event["representation"] == "range":
                start = float(event["start_sec"])
                end = float(event["end_sec"])
                expected = (start + end) / 2.0
                midpoint_errors.append(
                    abs(expected - float(event["midpoint_sec"]))
                )
                source = f"[{start:.3f},{end:.3f}]"
            else:
                source = f"{float(event['time_sec']):.3f}"
                midpoint_errors.append(
                    abs(
                        float(event["time_sec"])
                        - float(event["midpoint_sec"])
                    )
                )
            midpoint = float(event["trajectory_midpoint_sec"])
            serialized_events.append(
                {
                    "prediction_video_sec": source,
                    "video_midpoint_sec": float(event["midpoint_sec"]),
                    "trajectory_midpoint_sec": midpoint,
                    "hit": _point_hit(midpoint, row["ground_intervals"]),
                }
            )
        output.append(
            {
                "task_name": row["task_name"],
                "bundle_id": row["bundle_id"],
                "duration_sec": float(row["duration_sec"]),
                "predictions": json.dumps(serialized_events),
                "ground_intervals": json.dumps(row["ground_intervals"]),
                "top1_hit": int(_row_hit(row, 1)),
                "hit_at_5": int(_row_hit(row, 5)),
                "maximum_midpoint_arithmetic_error_sec": max(
                    midpoint_errors,
                    default=0.0,
                ),
            }
        )
    return output


def _row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["task_name"]), str(row["bundle_id"])


def _row_hit(row: dict[str, Any], k: int) -> bool:
    return any(
        _point_hit(
            float(event["trajectory_midpoint_sec"]),
            row["ground_intervals"],
        )
        for event in row.get("events", [])[:k]
    )


def _point_hit(
    point_sec: float,
    intervals: Sequence[dict[str, Any]],
) -> bool:
    return any(
        float(interval["start_sec"])
        <= point_sec
        < float(interval["end_sec"])
        for interval in intervals
    )


def _plot_midpoints(
    rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    durations = []
    midpoints = []
    hits = []
    normalized = []
    for row in rows:
        duration = float(row["duration_sec"])
        for event in row.get("events", []):
            midpoint = float(event["trajectory_midpoint_sec"])
            durations.append(duration)
            midpoints.append(midpoint)
            normalized.append(midpoint / duration if duration else 0.0)
            hits.append(_point_hit(midpoint, row["ground_intervals"]))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["#4c78a8" if hit else "#e45756" for hit in hits]
    axes[0].scatter(durations, midpoints, c=colors, s=14, alpha=0.55)
    limit = max(durations, default=1.0)
    axes[0].plot([0, limit], [0, limit], color="black", linewidth=1)
    axes[0].set_xlabel("Episode duration (s)")
    axes[0].set_ylabel("Predicted trajectory midpoint (s)")
    axes[0].set_title("Qwen predicted midpoint vs. episode duration")
    axes[0].grid(alpha=0.2)

    axes[1].hist(
        normalized,
        bins=np.linspace(0.0, 1.0, 21),
        color="#4c78a8",
        edgecolor="white",
    )
    axes[1].set_xlabel("Predicted midpoint / episode duration")
    axes[1].set_ylabel("Prediction count")
    axes[1].set_title("Normalized position of Qwen predictions")
    axes[1].grid(axis="y", alpha=0.2)
    figure.suptitle(
        "Whole-video Qwen acquire/release timestamp audit "
        "(blue=point hit, red=miss)",
        fontsize=10,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _fraction_at_most(
    values: Sequence[float],
    threshold: float,
) -> float | None:
    return (
        sum(value <= threshold for value in values) / len(values)
        if values
        else None
    )


if __name__ == "__main__":
    main()
