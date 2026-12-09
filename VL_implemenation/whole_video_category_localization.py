"""Localize seven open-vocabulary event types with one whole-video Qwen call."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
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
    mosaic_paths,
    video_sec_to_trajectory_sec,
)
from VL_implemenation.prism_ablation import _bootstrap_metrics, _score_rows
from VL_implemenation.qwen_localizer import QwenLocalizer
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


METHOD = "whole_video_qwen"
MAX_EVENTS = 5


def build_category_localization_prompt(
    experiment: dict[str, Any],
    category: str,
) -> str:
    details = experiment["categories"][category]
    action_type = str(details["type"]).strip()
    examples = ", ".join(map(str, details["examples"]))
    return f"""
You are temporally annotating a complete synchronized three-view robot video.

Find every visible instance of the following category of robot action:
{action_type}.
Examples include: {examples}.

Return the instances in chronological order. For an instantaneous event, use
{{"time_sec": <seconds>}}. For an event with visible duration, use
{{"start_sec": <seconds>, "end_sec": <seconds>}}. Return at most five events.
All times are seconds from the beginning of the supplied video. If no matching
event is visible, return an empty events list.

Return JSON only in this exact outer schema:
{{"events": [...]}}
Do not answer Yes or No. Do not include confidence, explanation, or Markdown.
""".strip()


def parse_category_localization_answer(
    answer: str,
    *,
    video_duration_sec: float,
    max_events: int = MAX_EVENTS,
) -> dict[str, Any]:
    stripped = answer.strip()
    raw = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        stripped,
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
    if not isinstance(payload, dict) or not isinstance(
        payload.get("events"),
        list,
    ):
        return {
            "parse_status": "invalid_schema",
            "parse_error": "Expected an object with an events list.",
            "parsed_payload": payload,
            "events": [],
        }

    parsed_events = []
    invalid_events = 0
    for event in payload["events"][:max_events]:
        if not isinstance(event, dict):
            invalid_events += 1
            continue
        parsed = _parse_event(event, video_duration_sec)
        if parsed is None:
            invalid_events += 1
            continue
        parsed_events.append(parsed)
    parsed_events.sort(key=lambda event: float(event["midpoint_sec"]))
    if parsed_events:
        status = "valid_event"
        error = None
    elif payload["events"]:
        status = "invalid_events"
        error = "No returned event contained valid finite timestamps."
    else:
        status = "valid_no_event"
        error = None
    return {
        "parse_status": status,
        "parse_error": error,
        "parsed_payload": payload,
        "events": parsed_events,
        "returned_event_count": len(payload["events"]),
        "invalid_event_count": invalid_events,
        "truncated_event_count": max(
            0,
            len(payload["events"]) - max_events,
        ),
    }


def _parse_event(
    event: dict[str, Any],
    video_duration_sec: float,
) -> dict[str, Any] | None:
    try:
        if "time_sec" in event:
            instant = float(event["time_sec"])
            if not math.isfinite(instant):
                return None
            midpoint = _clip(instant, video_duration_sec)
            return {
                "representation": "instant",
                "time_sec": midpoint,
                "midpoint_sec": midpoint,
            }
        start = float(event["start_sec"])
        end = float(event["end_sec"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(start) or not math.isfinite(end):
        return None
    low, high = sorted(
        (
            _clip(start, video_duration_sec),
            _clip(end, video_duration_sec),
        )
    )
    return {
        "representation": "range",
        "start_sec": low,
        "end_sec": high,
        "midpoint_sec": (low + high) / 2.0,
    }


def _clip(value: float, duration: float) -> float:
    return max(0.0, min(float(value), float(duration)))


def run_whole_video_prompt(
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
            use_cache=False,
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
        **parse_category_localization_answer(
            answer,
            video_duration_sec=video_duration_sec,
        ),
        "model_input": input_log,
        "runtime": localizer.runtime,
        "decode_and_preprocess_sec": decoded_sec,
        "inference_sec": inference_sec,
        "total_model_sec": time.perf_counter() - started,
    }


def result_path(
    output_root: Path,
    category: str,
    episode: Episode,
) -> Path:
    return (
        output_root
        / category
        / "responses"
        / episode.task_name
        / f"{episode.bundle_id}.json"
    )


def category_episodes(
    category: str,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
) -> list[Episode]:
    return [
        episode
        for episode in episodes
        if any(
            row["category"] == category
            for row in assignments.get(episode.bundle_id, ())
        )
    ]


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
    prompt = build_category_localization_prompt(experiment, category)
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
            )
            timeline = load_mosaic_timeline(
                Path(mosaic["timeline_path"])
            )
            result = run_whole_video_prompt(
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
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": episode.duration_sec,
                "ground_intervals": [
                    {
                        "event_type": category,
                        "normalized_label": item["normalized_label"],
                        "annotation_text": item["annotation_text"],
                        "start_sec": float(item["start_sec"]),
                        "end_sec": float(item["end_sec"]),
                    }
                    for item in assignments.get(episode.bundle_id, ())
                    if item["category"] == category
                ],
                "mosaic": mosaic,
                **result,
                "wall_sec": time.perf_counter() - started,
            }
        except Exception as exc:
            row = {
                "status": "error",
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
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
    status_counts: dict[str, int] = {}
    missing = 0
    for episode in episodes:
        ground_intervals = [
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
        path = result_path(output_root, category, episode)
        if not path.is_file():
            missing += 1
            status = "missing"
            result: dict[str, Any] = {
                "status": "missing",
                "events": [],
            }
        else:
            result = json.loads(path.read_text(encoding="utf-8"))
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
            "input": (
                "complete synchronized three-camera mosaic with 256 px "
                "height and aspect-preserving variable width"
            ),
            "output": (
                "up to five direct instants or ranges; ranges evaluated at "
                "their midpoint"
            ),
            "vlm_calls_per_category_episode": 1,
        },
        "expected_episode_count": len(episodes),
        "evaluated_episode_count": len(rows),
        "missing_episode_count": missing,
        "status_counts": status_counts,
        "metrics": metrics,
    }
    write_json_atomic(
        output_root / category / "evaluation.json",
        summary,
    )
    return summary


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
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--scan-only", action="store_true")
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
        / "whole_video_category_localization"
    )
    mosaic_root = (
        Path(config["external_root"]).expanduser().resolve()
        / "whole_video_mosaics_256"
    )
    by_category = {
        category: category_episodes(
            category,
            episodes,
            assignments,
        )
        for category in categories
    }
    if args.limit is not None:
        by_category = {
            category: items[: args.limit]
            for category, items in by_category.items()
        }

    if not args.evaluate_only:
        localizer = QwenLocalizer(
            model_path=config["model_path"],
            model_sample_fps=float(config["model_sample_fps"]),
            min_pixels=int(config["min_pixels"]),
            max_pixels=int(config["max_pixels"]),
            total_pixels=int(config["total_pixels"]),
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
            if not args.scan_only:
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
        if args.scan_only:
            return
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
