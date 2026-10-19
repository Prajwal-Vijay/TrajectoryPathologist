"""Run and evaluate the frozen FV-Action-style ABC category baseline."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from VL_implemenation.abc_data import (
    Episode,
    camera_cache_directory,
    camera_timeline,
    discover_episodes,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    render_category_prompt,
    selected_categories,
)
from VL_implemenation.coarse_to_fine import (
    CoarsePlan,
    build_coarse_plan,
    select_final_peak,
)
from VL_implemenation.mosaic import CAMERA_NAMES, build_mosaic_timeline
from VL_implemenation.sparse_coarse_to_fine import (
    _read_mosaic_record,
    build_sparse_probe_plan,
    nearest_time_index,
    result_paths,
    write_json_atomic,
    write_npz_atomic,
)
from VL_implemenation.yesno_scan import (
    FRAME_RATE,
    LoadedEpisode,
    QwenYesNoScanner,
    Window,
)


PACKAGE_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_METHOD_CONFIG = PACKAGE_DIRECTORY / "abc_fv_action_paper_baseline.json"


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
    parser.add_argument(
        "--method-config",
        type=Path,
        default=DEFAULT_METHOD_CONFIG,
    )
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--jpeg-workers", type=int, default=12)
    parser.add_argument("--queue-depth", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--no-diagnostics", action="store_true")
    return parser.parse_args()


def category_positive_episodes(
    episodes: Sequence[Episode],
    assignment_index: dict[str, list[dict[str, Any]]],
    category: str,
) -> list[Episode]:
    """Return episodes containing at least one retained segment in category."""
    return [
        episode
        for episode in episodes
        if any(
            row["category"] == category
            for row in assignment_index.get(episode.bundle_id, ())
        )
    ]


def build_sparse_fine_episode(
    episode: Episode,
    *,
    plan: CoarsePlan,
    frame_cache_root: Path,
    frame_count: int,
    workers: int,
) -> tuple[LoadedEpisode, np.ndarray, np.ndarray]:
    """Build F-frame paper probes with delta equal to fine spacing / 3."""
    started = time.perf_counter()
    timelines = {
        camera: camera_timeline(
            camera_cache_directory(
                frame_cache_root,
                episode,
                camera,
                FRAME_RATE,
            )
        )
        for camera in CAMERA_NAMES
    }
    records = build_mosaic_timeline(timelines, output_fps=FRAME_RATE)
    times = np.asarray(
        [float(record["trajectory_sec"]) for record in records],
        dtype=np.float64,
    )
    source_index_array, candidate_frame_deltas = (
        build_sparse_fine_source_windows(
            times,
            plan.fine_centers,
            frame_count=frame_count,
        )
    )
    source_windows = [
        tuple(int(index) for index in row)
        for row in source_index_array.reshape(-1, frame_count)
    ]
    frame_deltas = np.repeat(
        candidate_frame_deltas,
        plan.fine_centers.shape[1],
    )

    needed_indices = sorted(
        {index for source_indices in source_windows for index in source_indices}
    )
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        mosaics = list(
            pool.map(
                _read_mosaic_record,
                [records[index] for index in needed_indices],
            )
        )
    local_index = {
        source_index: index
        for index, source_index in enumerate(needed_indices)
    }
    frames = np.stack(mosaics).astype(np.uint8, copy=False)
    flat_centers = plan.fine_centers.reshape(-1)
    windows = []
    observed_frame_times = []
    for center, source_indices, frame_delta in zip(
        flat_centers,
        source_windows,
        frame_deltas,
    ):
        sampled_times = times[list(source_indices)]
        observed_frame_times.append(sampled_times)
        windows.append(
            Window(
                indices=tuple(
                    local_index[index] for index in source_indices
                ),
                start_sec=float(sampled_times[0]),
                end_sec=float(sampled_times[-1]),
                center_sec=float(center),
                metadata_fps=1.0 / frame_delta,
                metadata_duration_sec=(frame_count - 1) * frame_delta,
            )
        )
    loaded = LoadedEpisode(
        episode=episode,
        frames=frames,
        times=times[needed_indices],
        windows=windows,
        frame_loading_sec=time.perf_counter() - started,
    )
    return (
        loaded,
        source_index_array,
        np.asarray(observed_frame_times, dtype=np.float64).reshape(
            (*plan.fine_centers.shape, frame_count)
        ),
    )


def build_sparse_fine_source_windows(
    times: Sequence[float],
    fine_centers: np.ndarray,
    *,
    frame_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map sparse paper-style fine probes to nearest cached frame indices."""
    if frame_count <= 0 or frame_count % 2 == 0:
        raise ValueError("frame_count must be a positive odd number")
    values = np.asarray(times, dtype=np.float64)
    centers_array = np.asarray(fine_centers, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("times must be a nonempty one-dimensional sequence")
    if centers_array.ndim != 2 or not centers_array.shape[1]:
        raise ValueError("fine_centers must be a nonempty two-dimensional array")
    offsets = np.arange(-(frame_count // 2), frame_count // 2 + 1)
    source_windows: list[tuple[int, ...]] = []
    frame_deltas: list[float] = []
    for centers in centers_array:
        center_spacing = (
            float(centers[1] - centers[0])
            if len(centers) > 1
            else 3.0 / FRAME_RATE
        )
        frame_delta = max(center_spacing / 3.0, 1.0 / FRAME_RATE)
        frame_deltas.append(frame_delta)
        for center in centers:
            requested = np.clip(
                center + offsets * frame_delta,
                times[0],
                times[-1],
            )
            source_windows.append(
                tuple(
                    nearest_time_index(times, float(target))
                    for target in requested
                )
            )
    return (
        np.asarray(source_windows, dtype=np.int64).reshape(
            (*centers_array.shape, frame_count)
        ),
        np.asarray(frame_deltas, dtype=np.float64),
    )


def fixed_width_interval(
    center_sec: float,
    *,
    width_sec: float,
    duration_sec: float,
) -> tuple[float, float]:
    """Center and clip the paper's fixed-width output interval."""
    if width_sec <= 0 or duration_sec < 0:
        raise ValueError("width must be positive and duration non-negative")
    half_width = width_sec / 2.0
    return (
        max(0.0, float(center_sec) - half_width),
        min(float(duration_sec), float(center_sec) + half_width),
    )


def temporal_iou(
    prediction: tuple[float, float],
    target: tuple[float, float],
) -> float:
    """Compute temporal intersection over union for half-open intervals."""
    intersection = max(
        0.0,
        min(prediction[1], target[1]) - max(prediction[0], target[0]),
    )
    union = max(prediction[1], target[1]) - min(
        prediction[0], target[0]
    )
    return intersection / union if union > 0 else 0.0


def max_temporal_iou(
    prediction: tuple[float, float],
    targets: Sequence[tuple[float, float]],
) -> float:
    """Return the best overlap with any same-category ground-truth segment."""
    return max(
        (temporal_iou(prediction, target) for target in targets),
        default=0.0,
    )


def _positive_assignments(
    assignment_index: dict[str, list[dict[str, Any]]],
    episode: Episode,
    category: str,
) -> list[dict[str, Any]]:
    return [
        row
        for row in assignment_index.get(episode.bundle_id, ())
        if row["category"] == category
    ]


def _bootstrap(
    values: dict[str, np.ndarray],
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    if not values or not len(next(iter(values.values()))):
        return {}
    size = len(next(iter(values.values())))
    generator = np.random.default_rng(seed)
    distributions = {
        name: np.empty(samples, dtype=np.float64) for name in values
    }
    for sample_index in range(samples):
        selected = generator.integers(0, size, size=size)
        for name, array in values.items():
            distributions[name][sample_index] = np.mean(array[selected])
    return {
        name: [
            float(np.percentile(distribution, 2.5)),
            float(np.percentile(distribution, 97.5)),
        ]
        for name, distribution in distributions.items()
    }


def _metric_values(best_ious: np.ndarray, point_hits: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "r1_tiou_0.3": best_ious >= 0.3,
        "r1_tiou_0.5": best_ious >= 0.5,
        "r1_tiou_0.7": best_ious >= 0.7,
        "miou": best_ious,
        "point_hit_at_1": point_hits,
    }


def evaluate_category(
    *,
    category: str,
    episodes: Sequence[Episode],
    assignment_index: dict[str, list[dict[str, Any]]],
    output_root: Path,
    bootstrap_samples: int,
    make_diagnostics: bool,
) -> dict[str, Any]:
    """Evaluate fixed-width predictions and optionally render diagnostics."""
    rows = []
    missing = []
    for episode in episodes:
        final_path, _ = result_paths(output_root, episode, "predictions")
        coarse_path, _ = result_paths(output_root, episode, "coarse_scores")
        if not final_path.is_file() or not coarse_path.is_file():
            missing.append(f"{episode.task_name}/{episode.bundle_id}")
            continue
        with np.load(final_path, allow_pickle=False) as cached:
            prediction_sec = float(cached["prediction_sec"])
            prediction = (
                float(cached["prediction_start_sec"]),
                float(cached["prediction_end_sec"]),
            )
        assignments = _positive_assignments(
            assignment_index,
            episode,
            category,
        )
        targets = [
            (float(row["start_sec"]), float(row["end_sec"]))
            for row in assignments
        ]
        best_iou = max_temporal_iou(prediction, targets)
        point_hit = any(
            start <= prediction_sec < end for start, end in targets
        )
        row = {
            "task_name": episode.task_name,
            "bundle_id": episode.bundle_id,
            "prediction_sec": prediction_sec,
            "prediction_start_sec": prediction[0],
            "prediction_end_sec": prediction[1],
            "best_tiou": best_iou,
            "point_hit_at_1": bool(point_hit),
            "ground_intervals": [
                {
                    "start_sec": float(item["start_sec"]),
                    "end_sec": float(item["end_sec"]),
                    "normalized_label": item["normalized_label"],
                }
                for item in assignments
            ],
        }
        rows.append(row)
        if make_diagnostics:
            render_diagnostic(
                category=category,
                episode=episode,
                assignments=assignments,
                output_root=output_root,
                best_iou=best_iou,
            )

    best_ious = np.asarray([row["best_tiou"] for row in rows])
    point_hits = np.asarray([row["point_hit_at_1"] for row in rows])
    arrays = _metric_values(best_ious, point_hits)
    metrics = {
        name: float(np.mean(values)) if len(values) else math.nan
        for name, values in arrays.items()
    }
    summary = {
        "category": category,
        "method": "fv_action_paper_baseline",
        "population": len(episodes),
        "evaluated_episodes": len(rows),
        "missing_episodes": len(missing),
        "metrics": metrics,
        "bootstrap_95ci": _bootstrap(
            arrays,
            samples=bootstrap_samples,
            seed=7100 + sum(map(ord, category)),
        ),
        "interval_definition": "fixed 20 s centered on winning fine probe, clipped",
    }
    write_json_atomic(output_root / "evaluation.json", summary)
    _write_evaluation_rows(output_root / "evaluation_rows.csv", rows)
    if make_diagnostics:
        write_json_atomic(
            output_root / "diagnostics" / "manifest.json",
            {
                "category": category,
                "count": len(rows),
                "entries": [
                    {
                        "task_name": row["task_name"],
                        "bundle_id": row["bundle_id"],
                        "best_tiou": row["best_tiou"],
                        "path": (
                            f"{row['task_name']}/{row['bundle_id']}.png"
                        ),
                    }
                    for row in rows
                ],
            },
        )
    return summary


def _write_evaluation_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "task_name",
                "bundle_id",
                "prediction_sec",
                "prediction_start_sec",
                "prediction_end_sec",
                "best_tiou",
                "point_hit_at_1",
            ),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in writer.fieldnames})
    temporary.replace(path)


def render_diagnostic(
    *,
    category: str,
    episode: Episode,
    assignments: Sequence[dict[str, Any]],
    output_root: Path,
    best_iou: float,
) -> Path:
    """Render coarse/fine evidence, selected candidates, prediction, and GT."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coarse_path, _ = result_paths(output_root, episode, "coarse_scores")
    final_path, _ = result_paths(output_root, episode, "predictions")
    with np.load(coarse_path, allow_pickle=False) as coarse:
        coarse_centers = np.asarray(coarse["center_sec"], dtype=np.float64)
        coarse_p = np.asarray(coarse["p_yes"], dtype=np.float64)
    with np.load(final_path, allow_pickle=False) as final:
        candidate_centers = np.asarray(
            final["coarse_candidate_sec"], dtype=np.float64
        )
        candidate_p = np.asarray(
            final["coarse_candidate_p_yes"], dtype=np.float64
        )
        fine_centers = np.asarray(final["fine_center_sec"], dtype=np.float64)
        fine_p = np.asarray(final["fine_p_yes"], dtype=np.float64)
        prediction_sec = float(final["prediction_sec"])
        prediction = (
            float(final["prediction_start_sec"]),
            float(final["prediction_end_sec"]),
        )
        winning_candidate = int(final["winning_candidate_index"])

    figure, (score_axis, interval_axis) = plt.subplots(
        2,
        1,
        figsize=(14, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 2]},
    )
    score_axis.plot(
        coarse_centers,
        coarse_p,
        color="#4c78a8",
        linewidth=1.4,
        marker=".",
        markersize=3,
        label="coarse P(Yes)",
    )
    score_axis.scatter(
        candidate_centers,
        candidate_p,
        color="#e45756",
        marker="v",
        s=45,
        zorder=5,
        label="selected coarse candidates",
    )
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(fine_centers))))
    for candidate_index, (centers, probabilities, color) in enumerate(
        zip(fine_centers, fine_p, colors)
    ):
        suffix = " (winner)" if candidate_index == winning_candidate else ""
        score_axis.plot(
            centers,
            probabilities,
            color=color,
            marker="o",
            linewidth=1.2,
            markersize=4,
            label=f"fine candidate {candidate_index + 1}{suffix}",
        )
    score_axis.axvline(
        prediction_sec,
        color="black",
        linewidth=1.5,
        linestyle="--",
        label="final fine point",
    )
    score_axis.set_ylabel("Yes probability")
    score_axis.set_ylim(-0.03, 1.03)
    score_axis.grid(alpha=0.2)
    score_axis.legend(loc="upper right", fontsize=8, ncol=2)

    interval_axis.axvspan(
        prediction[0],
        prediction[1],
        ymin=0.03,
        ymax=0.30,
        color="#e45756",
        alpha=0.55,
        label="predicted interval",
    )
    for index, assignment in enumerate(assignments):
        start = float(assignment["start_sec"])
        end = float(assignment["end_sec"])
        lane = index % 3
        low = 0.40 + lane * 0.18
        interval_axis.axvspan(
            start,
            end,
            ymin=low,
            ymax=min(low + 0.14, 0.98),
            color="#59a14f",
            alpha=0.6,
        )
        interval_axis.text(
            (start + end) / 2.0,
            low + 0.01,
            str(assignment["normalized_label"]),
            ha="center",
            va="bottom",
            fontsize=7,
            clip_on=True,
        )
    interval_axis.set_ylim(0, 1)
    interval_axis.set_yticks([0.16, 0.66])
    interval_axis.set_yticklabels(["prediction", "ground truth"])
    interval_axis.set_xlabel("Trajectory time (s)")
    interval_axis.grid(axis="x", alpha=0.2)
    figure.suptitle(
        f"{category} | {episode.task_name} | {episode.bundle_id} | "
        f"best tIoU={best_iou:.3f}",
        fontsize=10,
    )
    figure.tight_layout()
    output_path = (
        output_root
        / "diagnostics"
        / episode.task_name
        / f"{episode.bundle_id}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def _score_coarse(
    episode: Episode,
    *,
    category: str,
    prompt: str,
    output_root: Path,
    scanner: QwenYesNoScanner,
    frame_cache_root: Path,
    method: dict[str, Any],
    workers: int,
    resume: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz_path, json_path = result_paths(
        output_root,
        episode,
        "coarse_scores",
    )
    if resume and npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as cached:
            return (
                np.asarray(cached["center_sec"], dtype=np.float64),
                np.asarray(cached["margin"], dtype=np.float64),
                np.asarray(cached["p_yes"], dtype=np.float64),
            )

    from VL_implemenation.sparse_coarse_to_fine import load_sparse_episode

    loaded, probe_plan = load_sparse_episode(
        episode,
        frame_cache_root=frame_cache_root,
        target_spacing_sec=float(method["coarse_target_spacing_sec"]),
        frame_count=int(method["coarse_frame_count"]),
        workers=workers,
    )
    scores = scanner.score(loaded, top_token_limit=0)
    write_npz_atomic(
        npz_path,
        center_sec=probe_plan.centers,
        source_frame_indices=np.asarray(
            probe_plan.source_indices, dtype=np.int64
        ),
        margin=scores.margin,
        p_yes=scores.p_yes,
        yes_no_mass=scores.yes_no_mass,
    )
    write_json_atomic(
        json_path,
        {
            "status": "complete",
            "category": category,
            "prompt": prompt,
            "score_mode": "surface_form_logsumexp",
            "runtime": scanner.runtime,
            "probe_count": len(probe_plan.centers),
            "target_spacing_sec": method["coarse_target_spacing_sec"],
            "observed_center_spacing_sec": probe_plan.center_spacing_sec,
            "frame_count": method["coarse_frame_count"],
            "frame_delta_sec": probe_plan.frame_delta_sec,
            "frame_loading_sec": loaded.frame_loading_sec,
            "preprocessing_sec": scores.preprocessing_sec,
            "gpu_sec": scores.gpu_sec,
            "wall_sec": scores.wall_sec,
        },
    )
    return probe_plan.centers, scores.margin, scores.p_yes


def scan_category(
    *,
    category: str,
    episodes: Sequence[Episode],
    prompt: str,
    output_root: Path,
    scanner: QwenYesNoScanner,
    frame_cache_root: Path,
    method: dict[str, Any],
    workers: int,
    resume: bool,
) -> None:
    """Run resumable paper-style coarse and fine inference for one category."""
    scanner.set_prompt(prompt)
    for episode_index, episode in enumerate(episodes, start=1):
        final_path, _ = result_paths(output_root, episode, "predictions")
        if resume and final_path.is_file():
            continue
        started = time.perf_counter()
        centers, coarse_margins, _ = _score_coarse(
            episode,
            category=category,
            prompt=prompt,
            output_root=output_root,
            scanner=scanner,
            frame_cache_root=frame_cache_root,
            method=method,
            workers=workers,
            resume=resume,
        )
        plan = build_coarse_plan(
            centers,
            coarse_margins,
            duration_sec=episode.duration_sec,
            radius_sec=float(method["fine_radius_sec"]),
            candidate_count=int(method["candidate_count"]),
            fine_count=int(method["fine_count"]),
        )
        loaded, source_indices, source_times = build_sparse_fine_episode(
            episode,
            plan=plan,
            frame_cache_root=frame_cache_root,
            frame_count=int(method["coarse_frame_count"]),
            workers=workers,
        )
        scores = scanner.score(loaded, top_token_limit=0)
        fine_margins = scores.margin.reshape(plan.fine_centers.shape)
        fine_p_yes = scores.p_yes.reshape(plan.fine_centers.shape)
        selection = select_final_peak(
            plan,
            fine_margins,
            alpha=float(method["joint_alpha"]),
        )
        prediction_sec = float(selection["prediction_sec"])
        prediction_start, prediction_end = fixed_width_interval(
            prediction_sec,
            width_sec=float(method["output_window_sec"]),
            duration_sec=episode.duration_sec,
        )
        write_npz_atomic(
            final_path,
            coarse_candidate_index=plan.indices,
            coarse_candidate_sec=plan.centers,
            coarse_candidate_margin=plan.margins,
            coarse_candidate_p_yes=plan.probabilities,
            fine_center_sec=plan.fine_centers,
            fine_source_frame_indices=source_indices,
            fine_source_frame_times=source_times,
            fine_margin=fine_margins,
            fine_p_yes=fine_p_yes,
            candidate_joint_scores=selection["candidate_joint_scores"],
            candidate_fine_max_probabilities=selection[
                "candidate_fine_max_probabilities"
            ],
            candidate_fine_argmax=selection["candidate_fine_argmax"],
            winning_candidate_index=np.asarray(
                selection["winning_candidate_index"]
            ),
            winning_fine_index=np.asarray(selection["winning_fine_index"]),
            prediction_sec=np.asarray(prediction_sec),
            prediction_start_sec=np.asarray(prediction_start),
            prediction_end_sec=np.asarray(prediction_end),
        )
        _, final_json = result_paths(output_root, episode, "predictions")
        write_json_atomic(
            final_json,
            {
                "status": "complete",
                "category": category,
                "prompt": prompt,
                "score_mode": "surface_form_logsumexp",
                "method_config": method,
                "prediction_sec": prediction_sec,
                "prediction_interval_sec": [
                    prediction_start,
                    prediction_end,
                ],
                "coarse_probe_count": len(centers),
                "selected_coarse_count": len(plan.centers),
                "fine_probe_count": int(plan.fine_centers.size),
                "fine_frame_loading_sec": loaded.frame_loading_sec,
                "fine_preprocessing_sec": scores.preprocessing_sec,
                "fine_gpu_sec": scores.gpu_sec,
                "wall_sec": time.perf_counter() - started,
            },
        )
        print(
            f"[{category} {episode_index}/{len(episodes)}] "
            f"{episode.task_name}/{episode.bundle_id}: "
            f"coarse={len(centers)} fine={plan.fine_centers.size} "
            f"point={prediction_sec:.2f}s "
            f"wall={time.perf_counter() - started:.1f}s",
            flush=True,
        )


def _dry_run(
    categories: Sequence[str],
    episodes: Sequence[Episode],
    assignment_index: dict[str, list[dict[str, Any]]],
    method: dict[str, Any],
    limit: int | None,
) -> None:
    for category in categories:
        positives = category_positive_episodes(
            episodes,
            assignment_index,
            category,
        )
        if limit is not None:
            positives = positives[:limit]
        coarse = sum(
            max(
                1,
                int(
                    math.ceil(
                        episode.duration_sec
                        / float(method["coarse_target_spacing_sec"])
                    )
                ),
            )
            for episode in positives
        )
        fine = (
            len(positives)
            * int(method["candidate_count"])
            * int(method["fine_count"])
        )
        print(
            f"{category}: episodes={len(positives)} "
            f"coarse_probes≈{coarse} fine_probes≤{fine} "
            f"five_frame_inputs≈{5 * (coarse + fine)}"
        )


def _write_macro_summary(
    root: Path,
    summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    metric_names = (
        "r1_tiou_0.3",
        "r1_tiou_0.5",
        "r1_tiou_0.7",
        "miou",
        "point_hit_at_1",
    )
    macro = {
        name: float(
            np.mean([summary["metrics"][name] for summary in summaries])
        )
        for name in metric_names
    }
    output = {
        "method": "fv_action_paper_baseline",
        "category_count": len(summaries),
        "macro_metrics": macro,
        "categories": {
            summary["category"]: summary for summary in summaries
        },
    }
    write_json_atomic(root / "seven_category_summary.json", output)
    return output


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    method = json.loads(args.method_config.read_text(encoding="utf-8"))
    categories = selected_categories(experiment, args.categories)
    if args.categories:
        requested_order = list(dict.fromkeys(args.categories))
        categories = [
            category
            for category in requested_order
            if category in categories
        ]
    episodes = discover_episodes(base["data_root"])
    assignment_index = assignments_by_bundle(load_segment_assignments())
    root = (
        Path(base["output_root"]).expanduser().resolve()
        / "fv_action_paper_baseline_by_category"
    )

    if args.dry_run:
        _dry_run(
            categories,
            episodes,
            assignment_index,
            method,
            args.limit,
        )
        return

    scanner: QwenYesNoScanner | None = None
    summaries = []
    for category in categories:
        positives = category_positive_episodes(
            episodes,
            assignment_index,
            category,
        )
        if args.limit is not None:
            positives = positives[: args.limit]
        category_root = root / category
        prompt = render_category_prompt(experiment, category)
        if not args.evaluate_only:
            if scanner is None:
                scanner = QwenYesNoScanner(
                    model_path=Path(base["model_path"]),
                    model_id=str(base["model_id"]),
                    prompt=prompt,
                    frame_rate=FRAME_RATE,
                    window_frames=int(method["coarse_frame_count"]),
                    batch_size=args.batch_size,
                    queue_depth=args.queue_depth,
                    use_surface_form_tokens=True,
                    compile_model=not args.no_compile,
                )
            scan_category(
                category=category,
                episodes=positives,
                prompt=prompt,
                output_root=category_root,
                scanner=scanner,
                frame_cache_root=Path(base["frame_cache_root"]),
                method=method,
                workers=args.jpeg_workers,
                resume=not args.no_resume,
            )
        if args.scan_only:
            continue
        summary = evaluate_category(
            category=category,
            episodes=positives,
            assignment_index=assignment_index,
            output_root=category_root,
            bootstrap_samples=args.bootstrap_samples,
            make_diagnostics=not args.no_diagnostics,
        )
        summaries.append(summary)
        print(
            f"RESULT {category}: "
            f"R@0.3={summary['metrics']['r1_tiou_0.3']:.3f} "
            f"R@0.5={summary['metrics']['r1_tiou_0.5']:.3f} "
            f"R@0.7={summary['metrics']['r1_tiou_0.7']:.3f} "
            f"mIoU={summary['metrics']['miou']:.3f} "
            f"point-H@1={summary['metrics']['point_hit_at_1']:.3f}",
            flush=True,
        )
    if summaries:
        print(json.dumps(_write_macro_summary(root, summaries), indent=2))


if __name__ == "__main__":
    main()
