"""Duration-dependent sparse-probe coarse-to-fine baseline for ABC categories."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
    load_experiment_config,
    load_segment_assignments,
    render_category_prompt,
)
from VL_implemenation.coarse_to_fine import (
    build_coarse_plan,
    fine_cache_paths,
    load_fine_episode,
    select_final_peak,
)
from VL_implemenation.mosaic import CAMERA_NAMES, build_mosaic_timeline
from VL_implemenation.yesno_scan import (
    LoadedEpisode,
    QwenYesNoScanner,
    Window,
    _read_mosaic_record,
    cache_paths,
)


DEFAULT_CATEGORY = "articulated_mechanism"
FRAME_RATE = 5.0


@dataclass(frozen=True, slots=True)
class SparseProbePlan:
    """Uniform coarse centers and five-frame sparse probes."""

    centers: np.ndarray
    source_indices: tuple[tuple[int, ...], ...]
    center_spacing_sec: float
    frame_delta_sec: float


def duration_dependent_probe_count(
    duration_sec: float,
    *,
    target_spacing_sec: float,
) -> int:
    """Return approximately one coarse probe per target-spacing seconds."""

    if duration_sec < 0:
        raise ValueError("duration_sec must be non-negative")
    if target_spacing_sec <= 0:
        raise ValueError("target_spacing_sec must be positive")
    if duration_sec == 0:
        return 1
    return max(2, int(math.ceil(duration_sec / target_spacing_sec)))


def nearest_time_index(times: Sequence[float], target_sec: float) -> int:
    """Return the nearest timestamp index, preferring the lower index on ties."""

    values = np.asarray(times, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("times must be a non-empty one-dimensional sequence")
    right = min(int(np.searchsorted(values, target_sec, side="left")), len(values) - 1)
    left = max(0, right - 1)
    if abs(float(values[left]) - target_sec) <= abs(float(values[right]) - target_sec):
        return left
    return right


def build_sparse_probe_plan(
    times: Sequence[float],
    *,
    target_spacing_sec: float,
    frame_count: int = 5,
) -> SparseProbePlan:
    """Build paper-style probes with F frames and delta=coarse-spacing/3."""

    values = np.asarray(times, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("times must be a non-empty one-dimensional sequence")
    if frame_count <= 0 or frame_count % 2 == 0:
        raise ValueError("frame_count must be a positive odd number")
    span_sec = max(0.0, float(values[-1] - values[0]))
    probe_count = duration_dependent_probe_count(
        span_sec,
        target_spacing_sec=target_spacing_sec,
    )
    centers = np.linspace(values[0], values[-1], probe_count, dtype=np.float64)
    center_spacing_sec = (
        float(centers[1] - centers[0])
        if len(centers) > 1
        else target_spacing_sec
    )
    frame_delta_sec = center_spacing_sec / 3.0
    offsets = np.arange(-(frame_count // 2), frame_count // 2 + 1)
    source_indices = []
    for center in centers:
        requested = np.clip(
            center + offsets * frame_delta_sec,
            values[0],
            values[-1],
        )
        source_indices.append(
            tuple(nearest_time_index(values, float(target)) for target in requested)
        )
    return SparseProbePlan(
        centers=centers,
        source_indices=tuple(source_indices),
        center_spacing_sec=center_spacing_sec,
        frame_delta_sec=frame_delta_sec,
    )


def load_sparse_episode(
    episode: Episode,
    *,
    frame_cache_root: Path,
    target_spacing_sec: float,
    frame_count: int,
    workers: int,
) -> tuple[LoadedEpisode, SparseProbePlan]:
    """Read only cached JPEGs referenced by the sparse probes."""

    started = time.perf_counter()
    timelines = {
        camera: camera_timeline(
            camera_cache_directory(frame_cache_root, episode, camera, FRAME_RATE)
        )
        for camera in CAMERA_NAMES
    }
    records = build_mosaic_timeline(timelines, output_fps=FRAME_RATE)
    times = np.asarray(
        [float(record["trajectory_sec"]) for record in records],
        dtype=np.float64,
    )
    plan = build_sparse_probe_plan(
        times,
        target_spacing_sec=target_spacing_sec,
        frame_count=frame_count,
    )
    needed = sorted({index for indices in plan.source_indices for index in indices})
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        mosaics = list(pool.map(_read_mosaic_record, [records[index] for index in needed]))
    local_index = {source: local for local, source in enumerate(needed)}
    frames = np.stack(mosaics).astype(np.uint8, copy=False)
    windows = []
    for center, source_indices in zip(plan.centers, plan.source_indices):
        observed_times = times[list(source_indices)]
        windows.append(
            Window(
                indices=tuple(local_index[index] for index in source_indices),
                start_sec=float(observed_times[0]),
                end_sec=float(observed_times[-1]),
                center_sec=float(center),
                metadata_fps=1.0 / plan.frame_delta_sec,
                metadata_duration_sec=4.0 * plan.frame_delta_sec,
            )
        )
    return (
        LoadedEpisode(
            episode=episode,
            frames=frames,
            times=times[needed],
            windows=windows,
            frame_loading_sec=time.perf_counter() - started,
        ),
        plan,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("VL_implemenation/config.json"))
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
    )
    parser.add_argument("--category", default=DEFAULT_CATEGORY)
    parser.add_argument("--target-spacing-sec", type=float, default=4.2)
    parser.add_argument("--sparse-frame-count", type=int, default=5)
    parser.add_argument("--candidate-count", type=int)
    parser.add_argument("--fine-count", type=int)
    parser.add_argument("--radius-sec", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--jpeg-workers", type=int)
    parser.add_argument("--queue-depth", type=int)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument(
        "--all-episodes",
        action="store_true",
        help="Scan all episodes instead of the category-positive evaluation population.",
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def result_paths(
    root: Path,
    episode: Episode,
    stage: str,
) -> tuple[Path, Path]:
    directory = root / stage / episode.task_name
    return directory / f"{episode.bundle_id}.npz", directory / f"{episode.bundle_id}.json"


def write_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_or_score_coarse(
    episode: Episode,
    *,
    category: str,
    output_root: Path,
    scanner: QwenYesNoScanner,
    frame_cache_root: Path,
    target_spacing_sec: float,
    frame_count: int,
    workers: int,
    prompt: str,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    npz_path, json_path = result_paths(output_root, episode, "coarse_scores")
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as cached:
            centers = np.asarray(cached["center_sec"], dtype=np.float64)
            margins = np.asarray(cached["margin"], dtype=np.float64)
        metadata = json.loads(json_path.read_text()) if json_path.is_file() else {}
        return centers, margins, 0.0, metadata

    loaded, plan = load_sparse_episode(
        episode,
        frame_cache_root=frame_cache_root,
        target_spacing_sec=target_spacing_sec,
        frame_count=frame_count,
        workers=workers,
    )
    scores = scanner.score(loaded, top_token_limit=0)
    write_npz_atomic(
        npz_path,
        center_sec=plan.centers,
        source_frame_indices=np.asarray(plan.source_indices, dtype=np.int64),
        margin=scores.margin,
        p_yes=scores.p_yes,
        yes_no_mass=scores.yes_no_mass,
    )
    metadata = {
        "status": "complete",
        "category": category,
        "prompt": prompt,
        "probe_count": len(plan.centers),
        "target_spacing_sec": target_spacing_sec,
        "observed_center_spacing_sec": plan.center_spacing_sec,
        "frame_count": frame_count,
        "frame_delta_sec": plan.frame_delta_sec,
        "probe_span_sec": 4.0 * plan.frame_delta_sec,
        "frame_loading_sec": loaded.frame_loading_sec,
        "preprocessing_sec": scores.preprocessing_sec,
        "gpu_sec": scores.gpu_sec,
        "wall_sec": scores.wall_sec,
    }
    write_json_atomic(json_path, metadata)
    return plan.centers, scores.margin, scores.gpu_sec, metadata


def evaluate(
    *,
    category: str,
    episodes: Sequence[Episode],
    output_root: Path,
    category_evaluation_root: Path,
    dense_cache_root: Path,
    dense_fine_root: Path,
    bootstrap_samples: int,
) -> dict[str, Any]:
    from VL_implemenation.prism_ablation import (
        _bootstrap_metrics,
        _paired_bootstrap,
        _score_rows,
    )

    episode_lookup = {(episode.task_name, episode.bundle_id): episode for episode in episodes}
    ranked_path = category_evaluation_root / category / "ranked_peaks.jsonl"
    rows = []
    missing = 0
    for line in ranked_path.open():
        row = json.loads(line)
        if not row["ground_intervals"]:
            continue
        if (row["task_name"], row["bundle_id"]) not in episode_lookup:
            continue
        episode = episode_lookup[(row["task_name"], row["bundle_id"])]
        coarse_path, _ = result_paths(output_root, episode, "coarse_scores")
        final_path, _ = result_paths(output_root, episode, "fine_scores")
        if not coarse_path.is_file() or not final_path.is_file():
            missing += 1
            continue
        with np.load(coarse_path, allow_pickle=False) as coarse:
            coarse_center = np.asarray(coarse["center_sec"], dtype=np.float64)
            coarse_margin = np.asarray(coarse["margin"], dtype=np.float64)
        with np.load(final_path, allow_pickle=False) as final:
            prediction = float(final["prediction_sec"])
        row["peaks"]["sparse_coarse"] = [
            {"rank": 1, "time_sec": float(coarse_center[np.argmax(coarse_margin)])}
        ]
        row["peaks"]["sparse_coarse_to_fine"] = [
            {"rank": 1, "time_sec": prediction}
        ]
        rows.append(row)

    methods = (
        "vlm_only",
        "telemetry_vlm",
        "fv_action",
        "sparse_coarse",
        "sparse_coarse_to_fine",
    )
    table = {}
    for index, method in enumerate(methods):
        table[method] = _score_rows(rows, method_name=method)
        table[method]["bootstrap_95ci"] = _bootstrap_metrics(
            rows,
            method_name=method,
            samples=bootstrap_samples,
            seed=100 + index,
        )
    paired = {
        f"{left}_minus_sparse_coarse_to_fine": _paired_bootstrap(
            rows,
            left=left,
            right="sparse_coarse_to_fine",
            samples=bootstrap_samples,
            seed=200 + index,
        )
        for index, left in enumerate(("vlm_only", "telemetry_vlm", "fv_action"))
    }
    paired["sparse_coarse_to_fine_minus_sparse_coarse"] = _paired_bootstrap(
        rows,
        left="sparse_coarse_to_fine",
        right="sparse_coarse",
        samples=bootstrap_samples,
        seed=203,
    )

    sparse_windows = 0
    dense_windows = 0
    fine_windows = 0
    sparse_coarse_gpu_sec = 0.0
    sparse_fine_gpu_sec = 0.0
    dense_coarse_gpu_sec = 0.0
    dense_fine_gpu_sec = 0.0
    for episode in episodes:
        sparse_path, sparse_json = result_paths(output_root, episode, "coarse_scores")
        final_path, final_json = result_paths(output_root, episode, "fine_scores")
        dense_path, dense_json = cache_paths(dense_cache_root, episode)
        _, dense_fine_json = fine_cache_paths(
            dense_fine_root,
            episode,
            subdirectory=None,
        )
        if sparse_path.is_file():
            with np.load(sparse_path, allow_pickle=False) as cached:
                sparse_windows += len(cached["center_sec"])
            sparse_metadata = json.loads(sparse_json.read_text())
            sparse_coarse_gpu_sec += float(sparse_metadata["gpu_sec"])
        if final_path.is_file():
            with np.load(final_path, allow_pickle=False) as cached:
                fine_windows += int(np.asarray(cached["fine_center_sec"]).size)
            final_metadata = json.loads(final_json.read_text())
            sparse_fine_gpu_sec += float(final_metadata["fine_gpu_sec"])
        if dense_path.is_file():
            with np.load(dense_path, allow_pickle=False) as cached:
                dense_windows += len(cached["center_sec"])
            dense_metadata = json.loads(dense_json.read_text())
            dense_coarse_gpu_sec += float(dense_metadata["timing"]["gpu_sec"])
        if dense_fine_json.is_file():
            dense_fine_metadata = json.loads(dense_fine_json.read_text())
            dense_fine_gpu_sec += float(dense_fine_metadata["timing"]["gpu_sec"])
    sparse_frame_inputs = sparse_windows * 5 + fine_windows * 10
    dense_frame_inputs = dense_windows * 10
    dense_c2f_frame_inputs = dense_frame_inputs + fine_windows * 10
    output = {
        "protocol": {
            "category": category,
            "population": "episodes with at least one category segment",
            "sparse_coarse": "uniform duration-dependent centers; five frames; delta=coarse spacing/3",
            "fine": "same 3 candidates, 8 s NMS radius, and 8 localized probes as dense adapted baseline",
            "output_count": 1,
        },
        "completed_positive_episodes": len(rows),
        "missing_positive_episodes": missing,
        "cost": {
            "dense_coarse_windows": dense_windows,
            "sparse_coarse_windows": sparse_windows,
            "sparse_fine_windows": fine_windows,
            "sparse_total_windows": sparse_windows + fine_windows,
            "sparse_to_dense_coarse_ratio": (
                sparse_windows / dense_windows if dense_windows else None
            ),
            "sparse_frame_inputs": sparse_frame_inputs,
            "dense_persistence_frame_inputs": dense_frame_inputs,
            "dense_coarse_to_fine_frame_inputs": dense_c2f_frame_inputs,
            "sparse_to_dense_persistence_frame_ratio": (
                sparse_frame_inputs / dense_frame_inputs
                if dense_frame_inputs
                else None
            ),
            "sparse_to_dense_coarse_to_fine_frame_ratio": (
                sparse_frame_inputs / dense_c2f_frame_inputs
                if dense_c2f_frame_inputs
                else None
            ),
            "sparse_coarse_gpu_sec": sparse_coarse_gpu_sec,
            "sparse_fine_gpu_sec": sparse_fine_gpu_sec,
            "dense_coarse_gpu_sec": dense_coarse_gpu_sec,
            "dense_fine_gpu_sec": dense_fine_gpu_sec,
        },
        "table": table,
        "paired_difference": paired,
    }
    destination = category_evaluation_root / category / "sparse_probe_comparison.json"
    write_json_atomic(destination, output)
    return output


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text())
    experiment = load_experiment_config(args.experiment_config)
    if args.category not in experiment["categories"]:
        raise ValueError(f"Unknown category: {args.category}")
    episodes = discover_episodes(base["data_root"])
    if not args.all_episodes:
        positive_bundle_ids = {
            str(row["bundle_id"])
            for row in load_segment_assignments()
            if row["category"] == args.category
        }
        episodes = [
            episode for episode in episodes if episode.bundle_id in positive_bundle_ids
        ]
    if args.limit is not None:
        episodes = episodes[: args.limit]
    external_output = Path(base["output_root"]).expanduser().resolve()
    output_root = external_output / "sparse_fv_action_by_category" / args.category
    category_evaluation_root = external_output / "category_evaluation"
    dense_cache_root = external_output / "vlm_scores_by_category" / args.category
    dense_fine_root = external_output / "fv_action_by_category" / args.category
    settings = experiment["fv_action"]
    scan = experiment["scan"]
    candidate_count = int(args.candidate_count or settings["candidate_count"])
    fine_count = int(args.fine_count or settings["fine_count"])
    radius_sec = float(args.radius_sec or settings["radius_sec"])

    if args.dry_run:
        sparse = sum(
            duration_dependent_probe_count(
                episode.duration_sec,
                target_spacing_sec=args.target_spacing_sec,
            )
            for episode in episodes
        )
        dense = 0
        for episode in episodes:
            path, _ = cache_paths(dense_cache_root, episode)
            with np.load(path, allow_pickle=False) as cached:
                dense += len(cached["center_sec"])
        print(
            json.dumps(
                {
                    "episodes": len(episodes),
                    "sparse_coarse_windows": sparse,
                    "dense_coarse_windows": dense,
                    "coarse_ratio": sparse / dense,
                    "projected_fine_windows": len(episodes)
                    * candidate_count
                    * fine_count,
                },
                indent=2,
            )
        )
        return

    if not args.evaluate_only:
        prompt = render_category_prompt(experiment, args.category)
        scanner: QwenYesNoScanner | None = None
        for episode_index, episode in enumerate(episodes, start=1):
            fine_path, _ = result_paths(output_root, episode, "fine_scores")
            if fine_path.is_file() and not args.no_resume:
                continue
            if scanner is None:
                scanner = QwenYesNoScanner(
                    model_path=Path(base["model_path"]),
                    model_id=str(base["model_id"]),
                    prompt=prompt,
                    frame_rate=FRAME_RATE,
                    window_frames=args.sparse_frame_count,
                    batch_size=int(args.batch_size or scan["batch_size"]),
                    queue_depth=int(args.queue_depth or scan["queue_depth"]),
                    compile_model=not args.no_compile,
                )
            coarse_centers, coarse_margins, coarse_gpu, coarse_metadata = (
                load_or_score_coarse(
                    episode,
                    category=args.category,
                    output_root=output_root,
                    scanner=scanner,
                    frame_cache_root=Path(base["frame_cache_root"]),
                    target_spacing_sec=args.target_spacing_sec,
                    frame_count=args.sparse_frame_count,
                    workers=int(args.jpeg_workers or scan["jpeg_workers"]),
                    prompt=prompt,
                )
            )
            plan = build_coarse_plan(
                coarse_centers,
                coarse_margins,
                duration_sec=episode.duration_sec,
                radius_sec=radius_sec,
                candidate_count=candidate_count,
                fine_count=fine_count,
            )
            loaded = load_fine_episode(
                episode,
                plan=plan,
                frame_cache_root=Path(base["frame_cache_root"]),
                frame_rate=FRAME_RATE,
                window_frames=int(round(float(scan["window_sec"]) * FRAME_RATE)),
                workers=int(args.jpeg_workers or scan["jpeg_workers"]),
            )
            scores = scanner.score(loaded.loaded, top_token_limit=0)
            fine_margins = scores.margin.reshape(plan.fine_centers.shape)
            selection = select_final_peak(plan, fine_margins, alpha=float(settings["alpha"]))
            write_npz_atomic(
                fine_path,
                coarse_candidate_index=plan.indices,
                coarse_candidate_sec=plan.centers,
                coarse_candidate_margin=plan.margins,
                fine_center_sec=plan.fine_centers,
                fine_observed_center_sec=np.asarray(
                    [window.center_sec for window in loaded.loaded.windows]
                ).reshape(plan.fine_centers.shape),
                fine_margin=fine_margins,
                fine_p_yes=1.0 / (
                    1.0 + np.exp(-np.clip(fine_margins, -60.0, 60.0))
                ),
                prediction_sec=np.asarray(selection["prediction_sec"]),
            )
            _, fine_json = result_paths(output_root, episode, "fine_scores")
            write_json_atomic(
                fine_json,
                {
                    "status": "complete",
                    "category": args.category,
                    "prediction_sec": selection["prediction_sec"],
                    "coarse_probe_count": len(coarse_centers),
                    "coarse_gpu_sec": coarse_gpu,
                    "coarse_metadata": coarse_metadata,
                    "fine_probe_count": int(plan.fine_centers.size),
                    "fine_gpu_sec": scores.gpu_sec,
                    "fine_frame_loading_sec": loaded.loaded.frame_loading_sec,
                    "candidate_count": candidate_count,
                    "fine_count": fine_count,
                    "radius_sec": radius_sec,
                },
            )
            print(
                f"[{episode_index}/{len(episodes)}] "
                f"{episode.task_name}/{episode.bundle_id}: "
                f"coarse={len(coarse_centers)} fine={plan.fine_centers.size} "
                f"prediction={selection['prediction_sec']:.3f}s "
                f"gpu={coarse_gpu + scores.gpu_sec:.2f}s",
                flush=True,
            )

    if args.scan_only:
        return
    result = evaluate(
        category=args.category,
        episodes=episodes,
        output_root=output_root,
        category_evaluation_root=category_evaluation_root,
        dense_cache_root=dense_cache_root,
        dense_fine_root=dense_fine_root,
        bootstrap_samples=int(experiment["evaluation"]["bootstrap_samples"]),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
