"""Whole-video Qwen baseline with spatially richer frames and relative times."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    selected_categories,
)
from VL_implemenation.mosaic import (
    export_episode_mosaic,
    load_mosaic_timeline,
    video_sec_to_trajectory_sec,
)
from VL_implemenation.prism_ablation import _bootstrap_metrics, _score_rows
from VL_implemenation.qwen_localizer import QwenLocalizer
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic
from VL_implemenation.whole_video_category_localization import (
    MAX_EVENTS,
    category_episodes,
    result_path,
)


METHOD = "whole_video_qwen_relative_v2"
DEFAULT_MODEL_SAMPLE_FPS = 1.0
DEFAULT_TOTAL_PIXELS = 24_000_000


def build_relative_localization_prompt(
    experiment: dict[str, Any],
    category: str,
    *,
    video_duration_sec: float,
    cue_block: str | None = None,
) -> str:
    details = experiment["categories"][category]
    action_type = str(details["type"]).strip()
    examples = ", ".join(map(str, details["examples"]))
    inserted_cues = f"\n\n{cue_block}" if cue_block is not None else ""
    return f"""
You are localizing actions over the complete synchronized three-view robot
video. Its duration is {video_duration_sec:.3f} seconds.

Find visible instances of this action category:
{action_type}.
Examples include: {examples}.{inserted_cues}

Choose one single clearest event center anywhere in the video as best_sec. It
must be your most confident prediction, not the earliest event. If best_sec is
not null, you MUST provide exactly four other strong event centers as
alternatives_sec, ordered from most to least confident. Every value must be in
seconds from 0 to
{video_duration_sec:.3f}. Do not return ranges, do not list every repetition,
and never divide or tile the timeline into regular bins. If no matching event
is visible, set best_sec to null and return an empty alternatives_sec list.

Return JSON only in this compact schema:
{{"best_sec": number, "alternatives_sec": [number, number, number, number]}}
Do not include explanations, Markdown, or any other keys.
""".strip()


def parse_relative_localization_answer(
    answer: str,
    *,
    video_duration_sec: float,
    max_events: int = MAX_EVENTS,
) -> dict[str, Any]:
    raw = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        answer.strip(),
        flags=re.IGNORECASE,
    )
    raw = re.sub(r"\s*```\s*$", "", raw).strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "parse_status": "unparseable_json",
            "parse_error": str(exc),
            "parsed_payload": None,
            "events": [],
        }
    if not isinstance(payload, dict):
        return {
            "parse_status": "invalid_schema",
            "parse_error": "Expected a JSON object.",
            "parsed_payload": payload,
            "events": [],
        }
    alternatives = payload.get("alternatives_sec")
    if not isinstance(alternatives, list):
        return {
            "parse_status": "invalid_schema",
            "parse_error": "Expected an alternatives_sec list.",
            "parsed_payload": payload,
            "events": [],
        }
    best = payload.get("best_sec")
    if best is None:
        if alternatives:
            return {
                "parse_status": "invalid_candidate_count",
                "parse_error": (
                    "best_sec is null but alternatives_sec is not empty."
                ),
                "parsed_payload": payload,
                "events": [],
                "returned_event_count": len(alternatives),
                "invalid_event_count": 0,
                "truncated_event_count": 0,
            }
        values: list[Any] = []
    else:
        required_alternatives = max(0, max_events - 1)
        if len(alternatives) < required_alternatives:
            return {
                "parse_status": "invalid_candidate_count",
                "parse_error": (
                    f"Expected {required_alternatives} alternatives, "
                    f"received {len(alternatives)}."
                ),
                "parsed_payload": payload,
                "events": [],
                "returned_event_count": 1 + len(alternatives),
                "invalid_event_count": 0,
                "truncated_event_count": 0,
            }
        values = [best, *alternatives[:required_alternatives]]

    events = []
    invalid = 0
    for item in values[:max_events]:
        parsed = _parse_relative_event(
            item,
            video_duration_sec=video_duration_sec,
        )
        if parsed is None:
            invalid += 1
        else:
            events.append(parsed)
    if events and invalid == 0 and len(events) == max_events:
        status = "valid_event"
        error = None
    elif values:
        status = "invalid_events"
        error = "One or more candidates did not contain a valid timestamp."
    else:
        status = "valid_no_event"
        error = None
    if status != "valid_event":
        events = []
    return {
        "parse_status": status,
        "parse_error": error,
        "parsed_payload": payload,
        "events": events,
        "returned_event_count": (
            0 if best is None else 1 + len(alternatives)
        ),
        "invalid_event_count": invalid,
        "truncated_event_count": max(
            0,
            (0 if best is None else 1 + len(alternatives)) - max_events,
        ),
    }


def _parse_relative_event(
    value: Any,
    *,
    video_duration_sec: float,
) -> dict[str, float | str] | None:
    try:
        point_sec = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(point_sec):
        return None
    midpoint_sec = max(0.0, min(video_duration_sec, point_sec))
    midpoint_pct = (
        100.0 * midpoint_sec / video_duration_sec
        if video_duration_sec > 0
        else 0.0
    )
    return {
        "representation": "relative_point",
        "raw_time_sec": point_sec,
        "was_clipped_to_video_duration": point_sec != midpoint_sec,
        "start_pct": midpoint_pct,
        "end_pct": midpoint_pct,
        "midpoint_pct": midpoint_pct,
        "start_sec": midpoint_sec,
        "end_sec": midpoint_sec,
        "midpoint_sec": midpoint_sec,
    }


def run_relative_prompt(
    localizer: QwenLocalizer,
    *,
    video_path: Path,
    prompt: str,
    video_duration_sec: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    inputs, input_log, decoded_sec, started = localizer._prepare_inputs(
        video_path=video_path,
        prompt=prompt,
        video_start_sec=None,
        video_end_sec=None,
        rebase_video_metadata=False,
        total_pixels=localizer.total_pixels,
    )
    inference_started = time.perf_counter()
    with localizer.torch.inference_mode():
        generated = localizer.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
        )
    inference_sec = time.perf_counter() - inference_started
    answer_tokens = generated[:, inputs["input_ids"].shape[-1] :]
    answer = localizer.processor.batch_decode(
        answer_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return {
        "raw_answer": answer,
        "prompt": prompt,
        **parse_relative_localization_answer(
            answer,
            video_duration_sec=video_duration_sec,
        ),
        "model_input": input_log,
        "runtime": localizer.runtime,
        "decode_and_preprocess_sec": decoded_sec,
        "inference_sec": inference_sec,
        "total_model_sec": time.perf_counter() - started,
    }


def scan_category(
    category: str,
    *,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    experiment: dict[str, Any],
    localizer: QwenLocalizer,
    output_root: Path,
    frame_cache_root: Path,
    mosaic_root: Path,
    camera_sample_hz: float,
    max_new_tokens: int,
    resume: bool,
) -> None:
    for index, episode in enumerate(episodes, start=1):
        destination = result_path(output_root, category, episode)
        if resume and destination.is_file():
            previous = json.loads(destination.read_text(encoding="utf-8"))
            if previous.get("status") == "complete":
                continue
        started = time.perf_counter()
        try:
            mosaic = export_episode_mosaic(
                episode,
                frame_cache_root=frame_cache_root,
                mosaic_root=mosaic_root,
                camera_sample_hz=camera_sample_hz,
                panel_height=256,
                panel_width=320,
            )
            timeline = load_mosaic_timeline(Path(mosaic["timeline_path"]))
            prompt = build_relative_localization_prompt(
                experiment,
                category,
                video_duration_sec=float(mosaic["video_duration_sec"]),
            )
            result = run_relative_prompt(
                localizer,
                video_path=Path(mosaic["video_path"]),
                prompt=prompt,
                video_duration_sec=float(mosaic["video_duration_sec"]),
                max_new_tokens=max_new_tokens,
            )
            for event in result["events"]:
                event["trajectory_midpoint_sec"] = (
                    video_sec_to_trajectory_sec(
                        timeline,
                        float(event["midpoint_sec"]),
                    )
                )
            row = {
                "status": "complete",
                "protocol_version": 2,
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": episode.duration_sec,
                "ground_intervals": _ground_intervals(
                    episode,
                    category=category,
                    assignments=assignments,
                ),
                "mosaic": mosaic,
                **result,
                "wall_sec": time.perf_counter() - started,
            }
        except Exception as exc:
            row = {
                "status": "error",
                "protocol_version": 2,
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": episode.duration_sec,
                "ground_intervals": _ground_intervals(
                    episode,
                    category=category,
                    assignments=assignments,
                ),
                "parse_status": "runtime_error",
                "parse_error": f"{type(exc).__name__}: {exc}",
                "events": [],
                "wall_sec": time.perf_counter() - started,
            }
        write_json_atomic(destination, row)
        print(
            f"[{category}] {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}: "
            f"{row['status']} {row['parse_status']} "
            f"events={len(row['events'])}",
            flush=True,
        )


def evaluate_category(
    category: str,
    *,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    output_root: Path,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    rows = []
    results = []
    status_counts: dict[str, int] = {}
    missing = 0
    for episode in episodes:
        ground_intervals = _ground_intervals(
            episode,
            category=category,
            assignments=assignments,
        )
        path = result_path(output_root, category, episode)
        if not path.is_file():
            missing += 1
            status = "missing"
            result: dict[str, Any] = {
                "status": "missing",
                "parse_status": status,
                "events": [],
            }
        else:
            result = json.loads(path.read_text(encoding="utf-8"))
            results.append(result)
            status = str(
                result.get("parse_status", result.get("status"))
            )
        status_counts[status] = status_counts.get(status, 0) + 1
        events = (
            result.get("events", [])
            if result.get("status") == "complete"
            else []
        )
        rows.append(
            {
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "ground_intervals": ground_intervals,
                "peaks": {
                    METHOD: [
                        {
                            "rank": rank,
                            "time_sec": float(
                                event["trajectory_midpoint_sec"]
                            ),
                        }
                        for rank, event in enumerate(
                            events,
                            start=1,
                        )
                    ]
                },
            }
        )
    metrics = _score_rows(rows, method_name=METHOD)
    metrics["bootstrap_95ci"] = _bootstrap_metrics(
        rows,
        method_name=METHOD,
        samples=bootstrap_samples,
        seed=seed,
    )
    summary = {
        "protocol": {
            "category": category,
            "method": METHOD,
            "input": "complete 960x256 synchronized three-camera mosaic",
            "output": (
                "up to five event-center timestamps ranked by model confidence"
            ),
            "vlm_calls_per_category_episode": 1,
        },
        "expected_episode_count": len(episodes),
        "evaluated_episode_count": len(rows),
        "missing_episode_count": missing,
        "status_counts": status_counts,
        "no_usable_interval_count": sum(
            not row["peaks"][METHOD] for row in rows
        ),
        "no_usable_interval_rate": (
            sum(not row["peaks"][METHOD] for row in rows) / len(rows)
            if rows
            else None
        ),
        "range_width_sec": _range_width_summary(results),
        "timestamp_output": _timestamp_output_summary(results),
        "model_input_summary": _model_input_summary(results),
        "metrics": metrics,
    }
    write_json_atomic(output_root / category / "evaluation.json", summary)
    return summary


def _ground_intervals(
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
        for item in assignments.get(episode.bundle_id, ())
        if item["category"] == category
    ]


def _range_width_summary(
    results: Sequence[dict[str, Any]],
) -> dict[str, float | int | None]:
    widths = [
        float(event["end_sec"]) - float(event["start_sec"])
        for result in results
        for event in result.get("events", [])
        if "start_sec" in event and "end_sec" in event
    ]
    return {
        "count": len(widths),
        "mean": statistics.fmean(widths) if widths else None,
        "median": statistics.median(widths) if widths else None,
        "maximum": max(widths) if widths else None,
        "wider_than_10_sec_count": sum(width > 10.0 for width in widths),
        "wider_than_30_sec_count": sum(width > 30.0 for width in widths),
    }


def _timestamp_output_summary(
    results: Sequence[dict[str, Any]],
) -> dict[str, float | int | None]:
    events = [
        event
        for result in results
        for event in result.get("events", [])
    ]
    clipped = sum(
        bool(event.get("was_clipped_to_video_duration"))
        for event in events
    )
    return {
        "prediction_count": len(events),
        "raw_out_of_range_count": clipped,
        "raw_out_of_range_rate": (
            clipped / len(events) if events else None
        ),
    }


def _model_input_summary(
    results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    shapes = []
    token_counts = []
    total_pixels = []
    requested_fps = []
    for result in results:
        model_input = result.get("model_input")
        if not isinstance(model_input, dict):
            continue
        decoded = model_input.get("decoded_video_shapes")
        if isinstance(decoded, list) and decoded:
            shapes.append(tuple(int(value) for value in decoded[0]))
        token = model_input.get("input_token_count")
        if isinstance(token, int):
            token_counts.append(token)
        pixels = model_input.get("total_pixels")
        if isinstance(pixels, int):
            total_pixels.append(pixels)
        fps = model_input.get("model_sample_fps_requested")
        if isinstance(fps, (int, float)):
            requested_fps.append(float(fps))
    return {
        "decoded_shape_tchw_counts": {
            "x".join(map(str, shape)): count
            for shape, count in Counter(shapes).most_common()
        },
        "input_token_count_min": min(token_counts) if token_counts else None,
        "input_token_count_median": (
            statistics.median(token_counts) if token_counts else None
        ),
        "input_token_count_max": max(token_counts) if token_counts else None,
        "total_pixels_values": sorted(set(total_pixels)),
        "requested_fps_values": sorted(set(requested_fps)),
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
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--bundle-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--model-sample-fps",
        type=float,
        default=DEFAULT_MODEL_SAMPLE_FPS,
    )
    parser.add_argument(
        "--total-pixels",
        type=int,
        default=DEFAULT_TOTAL_PIXELS,
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    episodes = discover_episodes(config["data_root"])
    assignments = assignments_by_bundle(load_segment_assignments())
    output_root = (
        Path(config["output_root"]).expanduser().resolve()
        / "whole_video_category_localization_v2"
    )
    mosaic_root = (
        Path(config["external_root"]).expanduser().resolve()
        / "whole_video_mosaics_960x256"
    )
    by_category = {
        category: category_episodes(
            category,
            episodes,
            assignments,
        )
        for category in categories
    }
    if args.bundle_id:
        by_category = {
            category: [
                episode
                for episode in items
                if episode.bundle_id == args.bundle_id
            ]
            for category, items in by_category.items()
        }
    if args.limit is not None:
        by_category = {
            category: items[: args.limit]
            for category, items in by_category.items()
        }

    if not args.evaluate_only:
        localizer = QwenLocalizer(
            model_path=config["model_path"],
            model_sample_fps=float(args.model_sample_fps),
            min_pixels=int(config["min_pixels"]),
            max_pixels=int(config["max_pixels"]),
            total_pixels=int(args.total_pixels),
            scan_total_pixels=int(config["scan_total_pixels"]),
            max_new_tokens=args.max_new_tokens,
            seed=int(config["seed"]),
        )
        for category in categories:
            scan_category(
                category,
                episodes=by_category[category],
                assignments=assignments,
                experiment=experiment,
                localizer=localizer,
                output_root=output_root,
                frame_cache_root=Path(config["frame_cache_root"]),
                mosaic_root=mosaic_root,
                camera_sample_hz=float(config["camera_sample_hz"]),
                max_new_tokens=args.max_new_tokens,
                resume=not args.no_resume,
            )
            summary = evaluate_category(
                category,
                episodes=by_category[category],
                assignments=assignments,
                output_root=output_root,
                bootstrap_samples=args.bootstrap_samples,
                seed=int(experiment["evaluation"]["seed"]),
            )
            print(
                f"RESULT {category}: "
                f"H1={summary['metrics']['trajectory_hit_at_1']:.3f} "
                f"H5={summary['metrics']['trajectory_hit_at_5']:.3f}",
                flush=True,
            )
    else:
        for category in categories:
            summary = evaluate_category(
                category,
                episodes=by_category[category],
                assignments=assignments,
                output_root=output_root,
                bootstrap_samples=args.bootstrap_samples,
                seed=int(experiment["evaluation"]["seed"]),
            )
            print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
