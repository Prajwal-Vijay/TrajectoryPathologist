"""Compare direct and telemetry-cued whole-video Qwen localization."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np

from pathologist.events.metric_selector import (
    SurpriseFloodEvent,
    _centered_savgol_filter,
    _extract_surprise_flood_events,
    _rank_surprise_flood_events,
    smoothing_window_samples_for_seconds,
)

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
from VL_implemenation.prism_ablation import _score_rows
from VL_implemenation.qwen_localizer import QwenLocalizer
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic
from VL_implemenation.whole_video_category_localization import (
    category_episodes,
    result_path,
)
from VL_implemenation.whole_video_category_localization_v2 import (
    DEFAULT_MODEL_SAMPLE_FPS,
    DEFAULT_TOTAL_PIXELS,
    _ground_intervals,
    build_relative_localization_prompt,
    run_relative_prompt,
)


VARIANTS = ("direct_v2", "prism_cues", "random_cues")
CUE_COUNT = 9
CUE_MIN_SEPARATION_SEC = 2.0
CUE_SMOOTHING_SEC = 0.5
CUE_BLOCK_TEMPLATE = """Physical-signal cues. The robot's motion, gripper and contact signals change
unusually around these times (seconds), listed in chronological order with
cue strength:
{cue_list}

These cues come from the robot's sensors, not from the video, and do not know
which action category you are looking for. They are incomplete: matching events
can occur where there is no cue, and some cues are unrelated to this category.
Use them only to decide where to look closely. Judge every candidate from the
video itself, and report the visible event center, which may differ from the
cue time."""
ZERO_CUE_BLOCK = "No physical-signal cues are available for this video."


def filter_peaks_by_separation(
    peaks: Sequence[dict[str, Any]],
    *,
    min_separation_sec: float = CUE_MIN_SEPARATION_SEC,
    limit: int = CUE_COUNT,
) -> list[dict[str, Any]]:
    """Keep persistence-ranked peaks separated from every earlier kept peak."""

    kept: list[dict[str, Any]] = []
    for peak in peaks:
        time_sec = float(peak["time_sec"])
        if all(
            abs(time_sec - float(previous["time_sec"])) >= min_separation_sec
            for previous in kept
        ):
            kept.append(dict(peak))
            if limit > 0 and len(kept) >= limit:
                break
    return kept


def label_cue_strengths(
    cues: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Label persistence relative to the strongest retained cue."""

    if not cues:
        return []
    maximum = max(float(cue["persistence"]) for cue in cues)
    output = []
    for cue in cues:
        persistence = float(cue["persistence"])
        if persistence >= 0.66 * maximum or math.isclose(
            persistence, 0.66 * maximum
        ):
            strength = "strong"
        elif persistence >= 0.33 * maximum or math.isclose(
            persistence, 0.33 * maximum
        ):
            strength = "medium"
        else:
            strength = "weak"
        output.append({**cue, "strength": strength})
    return output


def cue_list_text(cues: Sequence[dict[str, Any]]) -> str:
    """Render chronologically ordered, nearest-second cue labels."""

    ordered = sorted(cues, key=lambda cue: float(cue["time_sec"]))
    return ", ".join(
        f"{_round_nonnegative(float(cue['time_sec']))} ({cue['strength']})"
        for cue in ordered
    )


def cue_prompt_block(cues: Sequence[dict[str, Any]]) -> str:
    if not cues:
        return ZERO_CUE_BLOCK
    return CUE_BLOCK_TEMPLATE.format(cue_list=cue_list_text(cues))


def random_cues(
    *,
    category: str,
    bundle_id: str,
    duration_sec: float,
    strengths: Sequence[str],
    min_separation_sec: float = CUE_MIN_SEPARATION_SEC,
) -> list[dict[str, Any]]:
    """Generate deterministic uniform cue times with matched labels."""

    count = len(strengths)
    if count == 0:
        return []
    if duration_sec < max(0, count - 1) * min_separation_sec:
        raise ValueError(
            f"Cannot place {count} cues {min_separation_sec}s apart "
            f"within {duration_sec}s"
        )
    digest = hashlib.sha256(
        f"{category}:{bundle_id}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    times: list[float] = []
    attempts = 0
    while len(times) < count and attempts < 100_000:
        attempts += 1
        candidate = rng.uniform(0.0, duration_sec)
        if all(
            abs(candidate - existing) >= min_separation_sec
            for existing in times
        ):
            times.append(candidate)
    if len(times) != count:
        raise RuntimeError("Random-cue rejection sampling did not converge")
    labels = list(strengths)
    rng.shuffle(labels)
    return [
        {
            "time_sec": time_sec,
            "strength": label,
            "persistence": None,
        }
        for time_sec, label in zip(times, labels)
    ]


def compute_copy_rates(
    rows: Sequence[dict[str, Any]],
    *,
    method_name: str,
    tolerance_sec: float = 1.0,
) -> dict[str, Any]:
    """Count cue copies conservatively over all expected prediction slots."""

    if not rows or all(not row.get("cues") for row in rows):
        return {
            "best_within_cue_rate": None,
            "all_five_within_cue_rate": None,
            "best_copy_count": 0,
            "all_five_copy_count": 0,
            "expected_best_count": len(rows),
            "expected_all_five_count": 5 * len(rows),
        }
    best_copies = 0
    all_copies = 0
    for row in rows:
        cue_times = [float(cue["time_sec"]) for cue in row.get("cues", [])]
        peaks = row["peaks"].get(method_name, [])
        for index, peak in enumerate(peaks[:5]):
            copied = any(
                abs(float(peak["time_sec"]) - cue_time) <= tolerance_sec
                for cue_time in cue_times
            )
            all_copies += int(copied)
            if index == 0:
                best_copies += int(copied)
    return {
        "best_within_cue_rate": best_copies / len(rows),
        "all_five_within_cue_rate": all_copies / (5 * len(rows)),
        "best_copy_count": best_copies,
        "all_five_copy_count": all_copies,
        "expected_best_count": len(rows),
        "expected_all_five_count": 5 * len(rows),
    }


def prepare_telemetry_cues(
    category: str,
    *,
    episodes: Sequence[Episode],
    experiment: dict[str, Any],
    output_root: Path,
    category_evaluation_root: Path,
    diagnostic_root: Path,
    resume: bool,
) -> dict[str, int]:
    telemetry_metrics = [
        str(name)
        for name in experiment["categories"][category]["telemetry_metrics"]
    ]
    source_rows = {
        str(row["bundle_id"]): row
        for row in _read_jsonl(
            category_evaluation_root / category / "ranked_peaks.jsonl"
        )
    }
    counts = Counter()
    for episode in episodes:
        destination = cue_cache_path(output_root, category, episode)
        if resume and destination.is_file():
            cached = json.loads(destination.read_text(encoding="utf-8"))
            if (
                cached.get("protocol_version") == 1
                and all(
                    set(cue) == {"time_sec", "persistence", "strength"}
                    for cue in cached.get("cues", [])
                )
            ):
                counts["cached"] += 1
                counts["zero_cues"] += int(not cached.get("cues"))
                continue
        source = source_rows.get(episode.bundle_id, {})
        availability = {
            name: bool(
                source.get("requested_metric_availability", {}).get(
                    name, False
                )
            )
            for name in telemetry_metrics
        }
        curve_path = (
            diagnostic_root
            / category
            / "diagnostic_curves"
            / episode.task_name
            / f"{episode.bundle_id}.npz"
        )
        peaks: list[dict[str, Any]] = []
        reason = None
        smoothing_samples = None
        if curve_path.is_file():
            with np.load(curve_path, allow_pickle=False) as cached:
                timestamps = np.asarray(
                    cached["telemetry_timestamp_sec"], dtype=np.float64
                )
                scores = np.asarray(
                    cached["telemetry_group_mean"], dtype=np.float64
                )
            finite = np.isfinite(timestamps) & np.isfinite(scores)
            timestamps = timestamps[finite]
            scores = scores[finite]
            if len(timestamps) >= 3:
                smoothing_samples = smoothing_window_samples_for_seconds(
                    timestamps.tolist(),
                    CUE_SMOOTHING_SEC,
                )
                smoothed = _centered_savgol_filter(
                    scores.tolist(),
                    window_length=smoothing_samples,
                )
                events = _rank_surprise_flood_events(
                    _extract_surprise_flood_events(
                        timestamps=timestamps.tolist(),
                        scores=smoothed,
                        gamma=float(experiment["persistence"]["gamma"]),
                    ),
                    ranking="persistence",
                )
                peaks = [_serialize_peak(event) for event in events]
            else:
                reason = "aggregate_has_fewer_than_three_finite_samples"
        else:
            reason = "telemetry_aggregate_cache_missing"
        selected = label_cue_strengths(
            filter_peaks_by_separation(
                peaks,
                min_separation_sec=CUE_MIN_SEPARATION_SEC,
                limit=CUE_COUNT,
            )
        )
        cues = [
            {
                "time_sec": float(cue["time_sec"]),
                "persistence": float(cue["persistence"]),
                "strength": str(cue["strength"]),
            }
            for cue in selected
        ]
        if not cues and reason is None:
            reason = "no_interior_local_maxima"
        payload = {
            "protocol_version": 1,
            "category": category,
            "task_name": episode.task_name,
            "bundle_id": episode.bundle_id,
            "telemetry_metrics": telemetry_metrics,
            "metric_availability": availability,
            "available_metrics": [
                name for name, available in availability.items() if available
            ],
            "missing_metrics": [
                name for name, available in availability.items() if not available
            ],
            "aggregate_available": reason
            not in {
                "telemetry_aggregate_cache_missing",
                "aggregate_has_fewer_than_three_finite_samples",
            },
            "unavailable_reason": reason,
            "smoothing_window_sec": CUE_SMOOTHING_SEC,
            "smoothing_window_samples": smoothing_samples,
            "ranking": "persistence",
            "minimum_separation_sec": CUE_MIN_SEPARATION_SEC,
            "maximum_cues": CUE_COUNT,
            "raw_peak_count": len(peaks),
            "cues": cues,
        }
        write_json_atomic(destination, payload)
        counts["written"] += 1
        counts["zero_cues"] += int(not cues)
    return dict(counts)


def scan_variant(
    category: str,
    variant: str,
    *,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    experiment: dict[str, Any],
    localizer: QwenLocalizer,
    output_root: Path,
    cue_root: Path,
    frame_cache_root: Path,
    mosaic_root: Path,
    camera_sample_hz: float,
    max_new_tokens: int,
    resume: bool,
    print_prompt: bool,
) -> None:
    printed = False
    for index, episode in enumerate(episodes, start=1):
        started = time.perf_counter()
        mosaic = export_episode_mosaic(
            episode,
            frame_cache_root=frame_cache_root,
            mosaic_root=mosaic_root,
            camera_sample_hz=camera_sample_hz,
            panel_height=256,
            panel_width=320,
        )
        timeline = load_mosaic_timeline(Path(mosaic["timeline_path"]))
        duration = float(mosaic["video_duration_sec"])
        prompt_cues, scoring_cues = _variant_cues(
            variant,
            category=category,
            episode=episode,
            duration_sec=duration,
            timeline=timeline,
            cue_root=cue_root,
        )
        block = None if variant == "direct_v2" else cue_prompt_block(prompt_cues)
        prompt = build_relative_localization_prompt(
            experiment,
            category,
            video_duration_sec=duration,
            cue_block=block,
        )
        if print_prompt and not printed:
            print(f"\n--- PROMPT {category} / {variant} ---\n{prompt}\n")
            printed = True
        destination = result_path(output_root, category, episode)
        if resume and _reusable_result(
            destination,
            prompt=prompt,
            variant=variant,
        ):
            continue
        try:
            result = run_relative_prompt(
                localizer,
                video_path=Path(mosaic["video_path"]),
                prompt=prompt,
                video_duration_sec=duration,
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
                "protocol_version": 3,
                "variant": variant,
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": episode.duration_sec,
                "ground_intervals": _ground_intervals(
                    episode,
                    category=category,
                    assignments=assignments,
                ),
                "cues": scoring_cues,
                "prompt_cues": prompt_cues,
                "mosaic": mosaic,
                **result,
                "wall_sec": time.perf_counter() - started,
            }
        except Exception as exc:
            row = {
                "status": "error",
                "protocol_version": 3,
                "variant": variant,
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": episode.duration_sec,
                "ground_intervals": _ground_intervals(
                    episode,
                    category=category,
                    assignments=assignments,
                ),
                "cues": scoring_cues,
                "prompt_cues": prompt_cues,
                "parse_status": "runtime_error",
                "parse_error": f"{type(exc).__name__}: {exc}",
                "events": [],
                "prompt": prompt,
                "wall_sec": time.perf_counter() - started,
            }
        write_json_atomic(destination, row)
        print(
            f"[{category}] {variant} {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id}: "
            f"{row['status']} {row['parse_status']} "
            f"events={len(row['events'])}",
            flush=True,
        )


def evaluate(
    *,
    categories: Sequence[str],
    by_category: dict[str, Sequence[Episode]],
    assignments: dict[str, list[dict[str, Any]]],
    variant_roots: dict[str, Path],
    cue_root: Path,
    output_root: Path,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    category_summaries = {}
    for category in categories:
        rows = _evaluation_rows(
            category,
            episodes=by_category[category],
            assignments=assignments,
            variant_roots=variant_roots,
            cue_root=cue_root,
        )
        summary = _summarize_rows(
            rows,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        category_summaries[category] = summary
        all_rows.extend(rows)
        write_json_atomic(
            output_root / category / "evaluation.json",
            summary,
        )
    overall = _summarize_rows(
        all_rows,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    summary = {
        "protocol": {
            "variants": list(VARIANTS),
            "population": "identical category-positive episode-query rows",
            "bootstrap": (
                "tasks resampled first, then physical episodes within each "
                "sampled task; category-query rows stay clustered"
            ),
            "bootstrap_samples": bootstrap_samples,
            "seed": seed,
            "cue_smoothing_window_sec": CUE_SMOOTHING_SEC,
            "cue_minimum_separation_sec": CUE_MIN_SEPARATION_SEC,
            "maximum_cues": CUE_COUNT,
        },
        "categories": category_summaries,
        "overall": overall,
    }
    write_json_atomic(output_root / "summary.json", summary)
    _print_table(category_summaries, overall)
    return summary


def _evaluation_rows(
    category: str,
    *,
    episodes: Sequence[Episode],
    assignments: dict[str, list[dict[str, Any]]],
    variant_roots: dict[str, Path],
    cue_root: Path,
) -> list[dict[str, Any]]:
    rows = []
    for episode in episodes:
        methods = {}
        statuses = {}
        cues_by_variant = {}
        prism_cache = _read_json(cue_cache_path(cue_root, category, episode))
        prism_cues = prism_cache.get("cues", []) if prism_cache else []
        for variant in VARIANTS:
            result = _read_json(
                result_path(variant_roots[variant], category, episode)
            )
            if not result:
                statuses[variant] = "missing"
                events = []
            else:
                statuses[variant] = str(
                    result.get("parse_status", result.get("status", "unknown"))
                )
                events = (
                    result.get("events", [])
                    if result.get("status") == "complete"
                    else []
                )
            methods[variant] = [
                {
                    "rank": rank,
                    "time_sec": float(event["trajectory_midpoint_sec"]),
                }
                for rank, event in enumerate(events[:5], start=1)
                if "trajectory_midpoint_sec" in event
            ]
            if variant == "direct_v2":
                cues_by_variant[variant] = []
            elif result:
                cues_by_variant[variant] = list(result.get("cues", []))
            elif variant == "prism_cues":
                cues_by_variant[variant] = prism_cues
            else:
                cues_by_variant[variant] = []
        rows.append(
            {
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "ground_intervals": _ground_intervals(
                    episode,
                    category=category,
                    assignments=assignments,
                ),
                "peaks": methods,
                "statuses": statuses,
                "cues_by_variant": cues_by_variant,
            }
        )
    return rows


def _summarize_rows(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    variants = {}
    for variant in VARIANTS:
        variant_rows = [
            {
                **row,
                "cues": row["cues_by_variant"][variant],
            }
            for row in rows
        ]
        metrics = _score_rows(variant_rows, method_name=variant)
        variants[variant] = {
            "metrics": metrics,
            "status_counts": dict(
                Counter(row["statuses"][variant] for row in rows)
            ),
            "copy_rate": compute_copy_rates(
                variant_rows,
                method_name=variant,
            ),
            "hits_away_from_cues": _hits_away_from_cues(
                variant_rows,
                method_name=variant,
            ),
        }
    comparisons = {
        "prism_cues_minus_direct_v2": _clustered_paired_bootstrap(
            rows,
            left="prism_cues",
            right="direct_v2",
            samples=bootstrap_samples,
            seed=seed,
        ),
        "prism_cues_minus_random_cues": _clustered_paired_bootstrap(
            rows,
            left="prism_cues",
            right="random_cues",
            samples=bootstrap_samples,
            seed=seed,
        ),
    }
    return {
        "episode_query_count": len(rows),
        "task_count": len({row["task_name"] for row in rows}),
        "physical_episode_count": len({row["bundle_id"] for row in rows}),
        "variants": variants,
        "paired_difference": comparisons,
    }


def _clustered_paired_bootstrap(
    rows: Sequence[dict[str, Any]],
    *,
    left: str,
    right: str,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    names = ("trajectory_hit_at_1", "trajectory_hit_at_5")
    observed_left = _score_rows(rows, method_name=left)
    observed_right = _score_rows(rows, method_name=right)
    output = {
        name: {
            "difference": float(observed_left[name] - observed_right[name]),
            "bootstrap_95ci": [],
            "two_sided_p": None,
        }
        for name in names
    }
    if samples <= 0 or not rows:
        return output
    task_episodes: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        task_episodes[str(row["task_name"])][str(row["bundle_id"])].append(row)
    tasks = list(task_episodes)
    rng = np.random.default_rng(seed)
    distributions = {name: [] for name in names}
    for _ in range(samples):
        sampled_rows = []
        for task_index in rng.integers(0, len(tasks), len(tasks)):
            episodes = list(task_episodes[tasks[task_index]].values())
            for episode_index in rng.integers(
                0, len(episodes), len(episodes)
            ):
                sampled_rows.extend(episodes[episode_index])
        left_metrics = _score_rows(sampled_rows, method_name=left)
        right_metrics = _score_rows(sampled_rows, method_name=right)
        for name in names:
            distributions[name].append(
                float(left_metrics[name] - right_metrics[name])
            )
    for name, values in distributions.items():
        output[name]["bootstrap_95ci"] = [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]
        nonpositive = sum(value <= 0.0 for value in values) / len(values)
        nonnegative = sum(value >= 0.0 for value in values) / len(values)
        output[name]["two_sided_p"] = min(
            1.0, 2.0 * min(nonpositive, nonnegative)
        )
    return output


def _hits_away_from_cues(
    rows: Sequence[dict[str, Any]],
    *,
    method_name: str,
) -> dict[str, Any]:
    if not rows or all(not row.get("cues") for row in rows):
        return {
            "best_hit_away_rate": None,
            "all_hit_predictions_away_rate": None,
            "best_hit_count": 0,
            "all_hit_prediction_count": 0,
        }
    best_hits = 0
    best_away = 0
    all_hits = 0
    all_away = 0
    for row in rows:
        cues = [float(cue["time_sec"]) for cue in row.get("cues", [])]
        for index, peak in enumerate(row["peaks"].get(method_name, [])[:5]):
            point = float(peak["time_sec"])
            hit = any(
                float(interval["start_sec"])
                <= point
                < float(interval["end_sec"])
                for interval in row["ground_intervals"]
            )
            if not hit:
                continue
            away = not cues or all(abs(point - cue) > 3.0 for cue in cues)
            all_hits += 1
            all_away += int(away)
            if index == 0:
                best_hits += 1
                best_away += int(away)
    return {
        "best_hit_away_rate": (
            best_away / best_hits if best_hits else None
        ),
        "all_hit_predictions_away_rate": (
            all_away / all_hits if all_hits else None
        ),
        "best_hit_count": best_hits,
        "all_hit_prediction_count": all_hits,
    }


def _variant_cues(
    variant: str,
    *,
    category: str,
    episode: Episode,
    duration_sec: float,
    timeline: list[dict[str, Any]],
    cue_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if variant == "direct_v2":
        return [], []
    cache = _read_json(cue_cache_path(cue_root, category, episode))
    prism = list(cache.get("cues", [])) if cache else []
    if variant == "prism_cues":
        scoring = [dict(cue) for cue in prism]
        prompt = [
            {
                **cue,
                "time_sec": _trajectory_sec_to_video_sec(
                    timeline,
                    float(cue["time_sec"]),
                ),
            }
            for cue in prism
        ]
        return prompt, scoring
    prompt = random_cues(
        category=category,
        bundle_id=episode.bundle_id,
        duration_sec=duration_sec,
        strengths=[str(cue["strength"]) for cue in prism],
    )
    scoring = [
        {
            **cue,
            "time_sec": video_sec_to_trajectory_sec(
                timeline, float(cue["time_sec"])
            ),
        }
        for cue in prompt
    ]
    return prompt, scoring


def _trajectory_sec_to_video_sec(
    timeline: Sequence[dict[str, Any]],
    trajectory_sec: float,
) -> float:
    trajectory_times = np.asarray(
        [float(record["trajectory_sec"]) for record in timeline],
        dtype=np.float64,
    )
    video_times = np.asarray(
        [float(record["video_sec"]) for record in timeline],
        dtype=np.float64,
    )
    return float(np.interp(trajectory_sec, trajectory_times, video_times))


def _serialize_peak(event: SurpriseFloodEvent) -> dict[str, Any]:
    return {
        "time_sec": float(event.peak_sec),
        "persistence": float(event.persistence),
        "peak_score": float(event.peak_score),
    }


def _round_nonnegative(value: float) -> int:
    return int(math.floor(max(0.0, value) + 0.5))


def cue_cache_path(
    output_root: Path,
    category: str,
    episode: Episode,
) -> Path:
    return (
        output_root
        / category
        / episode.task_name
        / f"{episode.bundle_id}.json"
    )


def _reusable_result(
    path: Path,
    *,
    prompt: str,
    variant: str,
) -> bool:
    existing = _read_json(path)
    if not existing or existing.get("status") != "complete":
        return False
    if existing.get("prompt") != prompt:
        return False
    if variant != "direct_v2" and existing.get("variant") != variant:
        return False
    model_input = existing.get("model_input", {})
    return (
        float(
            model_input.get(
                "model_sample_fps_requested",
                DEFAULT_MODEL_SAMPLE_FPS,
            )
        )
        == DEFAULT_MODEL_SAMPLE_FPS
        and int(
            model_input.get("total_pixels", DEFAULT_TOTAL_PIXELS)
        )
        == DEFAULT_TOTAL_PIXELS
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _print_table(
    categories: dict[str, dict[str, Any]],
    overall: dict[str, Any],
) -> None:
    print("category                       direct H1/H5  prism H1/H5  random H1/H5")
    for label, summary in [*categories.items(), ("OVERALL", overall)]:
        values = []
        for variant in VARIANTS:
            metrics = summary["variants"][variant]["metrics"]
            values.append(
                f"{metrics['trajectory_hit_at_1']:.3f}/"
                f"{metrics['trajectory_hit_at_5']:.3f}"
            )
        print(f"{label:30s} {values[0]:>12s} {values[1]:>12s} {values[2]:>12s}")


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
        "--variant",
        action="append",
        choices=VARIANTS,
        dest="variants",
    )
    parser.add_argument("--bundle-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--prepare-cues-only", action="store_true")
    parser.add_argument("--print-prompts", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    variants = list(args.variants or VARIANTS)
    episodes = discover_episodes(config["data_root"])
    assignments = assignments_by_bundle(load_segment_assignments())
    by_category = {
        category: category_episodes(category, episodes, assignments)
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

    base_output = Path(config["output_root"]).expanduser().resolve()
    experiment_root = base_output / "telemetry_cued_whole_video"
    cue_root = experiment_root / "telemetry_cues"
    variant_roots = {
        "direct_v2": base_output / "whole_video_category_localization_v2",
        "prism_cues": experiment_root / "prism_cues",
        "random_cues": experiment_root / "random_cues",
    }
    mosaic_root = (
        Path(config["external_root"]).expanduser().resolve()
        / "whole_video_mosaics_960x256"
    )
    cue_counts = {}
    for category in categories:
        cue_counts[category] = prepare_telemetry_cues(
            category,
            episodes=by_category[category],
            experiment=experiment,
            output_root=cue_root,
            category_evaluation_root=base_output / "category_evaluation",
            diagnostic_root=base_output / "dense_fixed_width_comparison",
            resume=args.resume,
        )
        print(f"CUES {category}: {cue_counts[category]}", flush=True)
    write_json_atomic(
        experiment_root / "cue_preparation_summary.json",
        {
            "categories": cue_counts,
            "zero_cue_episode_counts": {
                category: counts.get("zero_cues", 0)
                for category, counts in cue_counts.items()
            },
        },
    )
    if args.prepare_cues_only:
        return

    if not args.evaluate_only:
        localizer = QwenLocalizer(
            model_path=config["model_path"],
            model_sample_fps=DEFAULT_MODEL_SAMPLE_FPS,
            min_pixels=int(config["min_pixels"]),
            max_pixels=int(config["max_pixels"]),
            total_pixels=DEFAULT_TOTAL_PIXELS,
            scan_total_pixels=int(config["scan_total_pixels"]),
            max_new_tokens=args.max_new_tokens,
            seed=int(config["seed"]),
        )
        for category in categories:
            for variant in variants:
                scan_variant(
                    category,
                    variant,
                    episodes=by_category[category],
                    assignments=assignments,
                    experiment=experiment,
                    localizer=localizer,
                    output_root=variant_roots[variant],
                    cue_root=cue_root,
                    frame_cache_root=Path(config["frame_cache_root"]),
                    mosaic_root=mosaic_root,
                    camera_sample_hz=float(config["camera_sample_hz"]),
                    max_new_tokens=args.max_new_tokens,
                    resume=args.resume,
                    print_prompt=args.print_prompts,
                )
            evaluate(
                categories=[category],
                by_category={category: by_category[category]},
                assignments=assignments,
                variant_roots=variant_roots,
                cue_root=cue_root,
                output_root=experiment_root / "evaluation",
                bootstrap_samples=args.bootstrap_samples,
                seed=int(experiment["evaluation"]["seed"]),
            )
    evaluate(
        categories=categories,
        by_category=by_category,
        assignments=assignments,
        variant_roots=variant_roots,
        cue_root=cue_root,
        output_root=experiment_root / "evaluation",
        bootstrap_samples=args.bootstrap_samples,
        seed=int(experiment["evaluation"]["seed"]),
    )


if __name__ == "__main__":
    main()
