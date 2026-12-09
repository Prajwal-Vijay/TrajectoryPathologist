"""Token-matched dense VLM localization using adjacent 1 Hz frame pairs.

The direct whole-video baseline samples the three-camera mosaic at 1 Hz and
packs adjacent frames into Qwen temporal patches. This experiment sends each
of those two-frame temporal patches as an independent yes/no call. It therefore
uses more calls while preserving the direct baseline's visual frame indices,
spatial grid, and total visual-token count exactly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pathologist.metrics import ECODSurpriseScorer
from pathologist.schemas.metrics import MetricProfile, MetricResult, MetricSample

from VL_implemenation.abc_data import (
    Episode,
    camera_cache_directory,
    camera_timeline,
    discover_episodes,
)
from VL_implemenation.category_evaluation import (
    VLM_METRIC_NAME,
    _bootstrap_metrics,
    _method_configs,
    _selector,
    _write_json_atomic,
)
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    render_category_prompt,
    selected_categories,
)
from VL_implemenation.mosaic import CAMERA_NAMES, build_mosaic_timeline
from VL_implemenation.prism_ablation import _score_rows
from VL_implemenation.whole_video_category_localization import (
    category_episodes,
    result_path,
)
from VL_implemenation.yesno_scan import (
    LoadedEpisode,
    QwenYesNoScanner,
    Window,
    _git_commit,
    _read_mosaic_record,
    cache_paths,
    write_cache,
)


METHOD = "token_matched_dense_motion"
DIRECT_METHOD = "whole_video_qwen_relative_v2"
DIRECT_SAMPLE_FPS = 1.0
TEMPORAL_PATCH_SIZE = 2
SPATIAL_MERGE_SIZE = 2
SMOOTHING_SEC = 10.0


@dataclass(frozen=True, slots=True)
class DirectVisualSpec:
    """Visual sampling and token grid recorded by one direct-VLM response."""

    source_frame_indices: tuple[int, ...]
    decoded_height: int
    decoded_width: int
    temporal_groups: int
    grid_height: int
    grid_width: int
    sample_fps: float

    @property
    def visual_token_count(self) -> int:
        return (
            self.temporal_groups
            * self.grid_height
            * self.grid_width
            // (SPATIAL_MERGE_SIZE**2)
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--jpeg-workers", type=int, default=12)
    parser.add_argument("--queue-depth", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    return parser.parse_args()


def direct_visual_spec(payload: dict[str, Any]) -> DirectVisualSpec:
    """Extract and strictly validate the direct baseline's visual-token grid."""

    model_input = payload.get("model_input")
    if not isinstance(model_input, dict):
        raise ValueError("Direct response does not contain model_input")
    requested_fps = float(model_input.get("model_sample_fps_requested", -1.0))
    if requested_fps != DIRECT_SAMPLE_FPS:
        raise ValueError(
            f"Expected direct sample rate {DIRECT_SAMPLE_FPS:g} Hz, "
            f"found {requested_fps:g} Hz"
        )
    shapes = model_input.get("decoded_video_shapes")
    grids = model_input.get("video_grid_thw")
    metadata = model_input.get("original_video_metadata")
    if (
        not isinstance(shapes, list)
        or len(shapes) != 1
        or not isinstance(shapes[0], list)
        or len(shapes[0]) != 4
    ):
        raise ValueError("Direct response has an invalid decoded video shape")
    if (
        not isinstance(grids, list)
        or len(grids) != 1
        or not isinstance(grids[0], list)
        or len(grids[0]) != 3
    ):
        raise ValueError("Direct response has an invalid video token grid")
    if (
        not isinstance(metadata, list)
        or len(metadata) != 1
        or not isinstance(metadata[0], dict)
        or not isinstance(metadata[0].get("frames_indices"), list)
    ):
        raise ValueError("Direct response has no sampled source-frame indices")

    frame_count, channels, height, width = map(int, shapes[0])
    temporal_groups, grid_height, grid_width = map(int, grids[0])
    source_indices = tuple(
        int(value) for value in metadata[0]["frames_indices"]
    )
    if channels != 3:
        raise ValueError(f"Expected RGB direct input, found {channels} channels")
    if len(source_indices) != frame_count:
        raise ValueError(
            "Direct decoded-frame count does not match source-frame indices"
        )
    if frame_count != temporal_groups * TEMPORAL_PATCH_SIZE:
        raise ValueError(
            "Direct input does not contain exactly two frames per temporal token group"
        )
    if height // 16 != grid_height or width // 16 != grid_width:
        raise ValueError(
            "Direct decoded dimensions do not match its recorded patch grid"
        )
    if any(right <= left for left, right in zip(source_indices, source_indices[1:])):
        raise ValueError("Direct source-frame indices must be strictly increasing")
    return DirectVisualSpec(
        source_frame_indices=source_indices,
        decoded_height=height,
        decoded_width=width,
        temporal_groups=temporal_groups,
        grid_height=grid_height,
        grid_width=grid_width,
        sample_fps=requested_fps,
    )


def paired_windows(times: Sequence[float], spec: DirectVisualSpec) -> list[Window]:
    """Create one motion-preserving dense call per direct temporal token group."""

    if len(times) != len(spec.source_frame_indices):
        raise ValueError("Selected frame times do not match the direct frame count")
    windows = []
    for first in range(0, len(times), TEMPORAL_PATCH_SIZE):
        second = first + 1
        start = float(times[first])
        end = float(times[second])
        windows.append(
            Window(
                indices=(first, second),
                start_sec=start,
                end_sec=end,
                center_sec=(start + end) / 2.0,
                metadata_fps=spec.sample_fps,
                metadata_duration_sec=max(
                    TEMPORAL_PATCH_SIZE / spec.sample_fps,
                    end - start,
                ),
            )
        )
    if len(windows) != spec.temporal_groups:
        raise ValueError("Dense pair count does not match direct temporal groups")
    return windows


def dense_visual_token_count(
    spec: DirectVisualSpec,
    *,
    call_count: int,
) -> int:
    """Visual tokens consumed by fixed-shape two-frame dense calls."""

    return (
        call_count
        * spec.grid_height
        * spec.grid_width
        // (SPATIAL_MERGE_SIZE**2)
    )


def load_token_matched_episode(
    episode: Episode,
    *,
    frame_cache_root: Path,
    camera_frame_rate: float,
    spec: DirectVisualSpec,
    workers: int,
) -> LoadedEpisode:
    """Load only the exact frames sampled by the direct whole-video call."""

    timelines = {
        camera: camera_timeline(
            camera_cache_directory(
                frame_cache_root,
                episode,
                camera,
                camera_frame_rate,
            )
        )
        for camera in CAMERA_NAMES
    }
    records = build_mosaic_timeline(timelines, output_fps=camera_frame_rate)
    if not records:
        raise ValueError(f"No synchronized frames for {episode.bundle_id}")
    if spec.source_frame_indices[-1] >= len(records):
        raise ValueError(
            f"Direct source index {spec.source_frame_indices[-1]} exceeds "
            f"{len(records)} synchronized frames"
        )
    selected_records = [records[index] for index in spec.source_frame_indices]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        source_frames = list(pool.map(_read_mosaic_record, selected_records))

    import cv2

    resized = [
        cv2.resize(
            frame,
            (spec.decoded_width, spec.decoded_height),
            interpolation=cv2.INTER_AREA,
        )
        if frame.shape[:2] != (spec.decoded_height, spec.decoded_width)
        else frame
        for frame in source_frames
    ]
    times = np.asarray(
        [float(record["trajectory_sec"]) for record in selected_records],
        dtype=np.float64,
    )
    return LoadedEpisode(
        episode=episode,
        frames=np.stack(resized).astype(np.uint8, copy=False),
        times=times,
        windows=paired_windows(times.tolist(), spec),
        frame_loading_sec=0.0,
    )


def _dense_peaks(
    *,
    bundle_id: str,
    center_sec: np.ndarray,
    margins: np.ndarray,
    experiment: dict[str, Any],
) -> list[dict[str, float | int]]:
    metric = MetricResult(
        name=VLM_METRIC_NAME,
        description="Token-matched adjacent-frame VLM category margin.",
        samples=[
            MetricSample(timestamp_sec=float(time_sec), value=float(value))
            for time_sec, value in zip(center_sec, margins)
        ],
        metadata={"available": True, "sampling_period_sec": 2.0},
    )
    method_config = _method_configs([], experiment=experiment)["vlm_only"]
    flood = dict(method_config["selector"]["surprise_flood"])
    flood.pop("smoothing_window", None)
    flood["smoothing_window_sec"] = SMOOTHING_SEC
    method_config = {
        **method_config,
        "selector": {"surprise_flood": flood},
    }
    profile = ECODSurpriseScorer(config=method_config).append_to_profile(
        MetricProfile(bundle_id=bundle_id, metrics=[metric])
    )
    proposals = _selector(method_config, 5).select(
        profile,
        trajectory_bundle=None,
    )
    return [
        {
            "rank": rank,
            "time_sec": float(proposal.metadata["peak_sec"]),
            "persistence": float(proposal.metadata["persistence"]),
            "peak_score": float(proposal.metadata["peak_score"]),
        }
        for rank, proposal in enumerate(proposals, start=1)
    ]


def _direct_peaks(payload: dict[str, Any]) -> list[dict[str, float | int]]:
    return [
        {
            "rank": rank,
            "time_sec": float(event["trajectory_midpoint_sec"]),
        }
        for rank, event in enumerate(payload.get("events", [])[:5], start=1)
        if "trajectory_midpoint_sec" in event
    ]


def scan_category(
    category: str,
    *,
    episodes: Sequence[Episode],
    scanner: QwenYesNoScanner,
    frame_cache_root: Path,
    direct_root: Path,
    cache_root: Path,
    camera_frame_rate: float,
    jpeg_workers: int,
    resume: bool,
) -> None:
    for index, episode in enumerate(episodes, start=1):
        npz_path, json_path = cache_paths(cache_root, episode)
        if resume and npz_path.is_file() and json_path.is_file():
            continue
        direct_path = result_path(direct_root, category, episode)
        if not direct_path.is_file():
            raise FileNotFoundError(f"Missing direct result: {direct_path}")
        direct = json.loads(direct_path.read_text(encoding="utf-8"))
        spec = direct_visual_spec(direct)
        loaded = load_token_matched_episode(
            episode,
            frame_cache_root=frame_cache_root,
            camera_frame_rate=camera_frame_rate,
            spec=spec,
            workers=jpeg_workers,
        )
        scores = scanner.score(loaded)
        dense_tokens = dense_visual_token_count(
            spec,
            call_count=len(loaded.windows),
        )
        if dense_tokens != spec.visual_token_count:
            raise RuntimeError(
                f"Visual-token mismatch for {episode.bundle_id}: "
                f"dense={dense_tokens}, direct={spec.visual_token_count}"
            )
        write_cache(
            loaded,
            scores,
            cache_root=cache_root,
            model_id=scanner.model_id,
            window_sec=2.0,
            stride_sec=2.0,
            git_commit=_git_commit(Path(__file__).resolve().parent.parent),
            runtime=scanner.runtime,
            prompt=scanner.prompt,
            provenance={
                "protocol": METHOD,
                "direct_response": str(direct_path),
                "direct_sample_fps": spec.sample_fps,
                "direct_decoded_shape_tchw": [
                    len(spec.source_frame_indices),
                    3,
                    spec.decoded_height,
                    spec.decoded_width,
                ],
                "direct_video_grid_thw": [
                    spec.temporal_groups,
                    spec.grid_height,
                    spec.grid_width,
                ],
                "direct_visual_token_count": spec.visual_token_count,
                "dense_visual_token_count": dense_tokens,
                "dense_call_count": len(loaded.windows),
                "motion_frames_per_call": 2,
                "visual_token_parity": True,
            },
        )
        print(
            f"[{category}] {index}/{len(episodes)} "
            f"{episode.task_name}/{episode.bundle_id} "
            f"calls={len(loaded.windows)} visual_tokens={dense_tokens}",
            flush=True,
        )


def evaluate_category(
    category: str,
    *,
    episodes: Sequence[Episode],
    experiment: dict[str, Any],
    direct_root: Path,
    cache_root: Path,
    output_root: Path,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    rows = []
    token_rows = []
    for episode in episodes:
        direct_path = result_path(direct_root, category, episode)
        npz_path, sidecar_path = cache_paths(cache_root, episode)
        if not direct_path.is_file() or not npz_path.is_file():
            continue
        direct = json.loads(direct_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as cached:
            center_sec = np.asarray(cached["center_sec"], dtype=np.float64)
            margins = np.asarray(cached["margin"], dtype=np.float64)
        dense_peaks = _dense_peaks(
            bundle_id=episode.bundle_id,
            center_sec=center_sec,
            margins=margins,
            experiment=experiment,
        )
        ground_intervals = list(direct.get("ground_intervals", []))
        rows.append(
            {
                "category": category,
                "task_name": episode.task_name,
                "bundle_id": episode.bundle_id,
                "duration_sec": float(episode.duration_sec),
                "ground_intervals": ground_intervals,
                "peaks": {
                    METHOD: dense_peaks,
                    DIRECT_METHOD: _direct_peaks(direct),
                },
            }
        )
        if sidecar_path.is_file():
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            provenance = sidecar.get("provenance", {})
            token_rows.append(
                {
                    "bundle_id": episode.bundle_id,
                    "direct": int(provenance["direct_visual_token_count"]),
                    "dense": int(provenance["dense_visual_token_count"]),
                    "calls": int(provenance["dense_call_count"]),
                }
            )
    table = {}
    for method_index, method in enumerate((METHOD, DIRECT_METHOD)):
        metrics = _score_rows(rows, method_name=method)
        metrics["bootstrap_95ci"] = _bootstrap_metrics(
            rows,
            method_name=method,
            samples=bootstrap_samples,
            seed=seed + method_index,
        )
        table[method] = metrics
    direct_tokens = sum(row["direct"] for row in token_rows)
    dense_tokens = sum(row["dense"] for row in token_rows)
    summary = {
        "protocol": {
            "category": category,
            "direct_method": DIRECT_METHOD,
            "dense_method": METHOD,
            "direct_sample_fps": DIRECT_SAMPLE_FPS,
            "dense_motion_frames_per_call": 2,
            "dense_call_stride_sec": 2.0,
            "visual_token_rule": (
                "Each dense call receives one adjacent-frame temporal patch "
                "at the exact direct baseline spatial grid."
            ),
            "smoothing_sec": SMOOTHING_SEC,
            "ranking": "0-D persistence",
            "top_k": 5,
        },
        "evaluated_episode_count": len(rows),
        "table": table,
        "visual_token_accounting": {
            "episode_count": len(token_rows),
            "direct_visual_tokens": direct_tokens,
            "dense_visual_tokens": dense_tokens,
            "difference": dense_tokens - direct_tokens,
            "ratio": dense_tokens / direct_tokens if direct_tokens else None,
            "dense_call_count": sum(row["calls"] for row in token_rows),
        },
    }
    _write_json_atomic(output_root / category / "evaluation.json", summary)
    return summary


def build_summary(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    methods = (METHOD, DIRECT_METHOD)
    metrics = (
        "trajectory_hit_at_1",
        "trajectory_hit_at_3",
        "trajectory_hit_at_5",
        "precision_at_5",
        "segment_recall_at_5",
    )
    total_episodes = sum(
        int(summary["evaluated_episode_count"]) for summary in summaries
    )
    macro = {
        method: {
            metric: float(
                np.mean(
                    [summary["table"][method][metric] for summary in summaries]
                )
            )
            for metric in metrics
        }
        for method in methods
    }
    weighted = {
        method: {
            metric: sum(
                int(summary["evaluated_episode_count"])
                * float(summary["table"][method][metric])
                for summary in summaries
            )
            / total_episodes
            for metric in metrics
        }
        for method in methods
    }
    direct_tokens = sum(
        int(summary["visual_token_accounting"]["direct_visual_tokens"])
        for summary in summaries
    )
    dense_tokens = sum(
        int(summary["visual_token_accounting"]["dense_visual_tokens"])
        for summary in summaries
    )
    return {
        "protocol": {
            "category_count": len(summaries),
            "episode_count": total_episodes,
            "primary_average": "episode_weighted_average",
        },
        "episode_weighted_average": weighted,
        "macro_average": macro,
        "visual_token_accounting": {
            "direct_visual_tokens": direct_tokens,
            "dense_visual_tokens": dense_tokens,
            "difference": dense_tokens - direct_tokens,
            "ratio": dense_tokens / direct_tokens if direct_tokens else None,
            "dense_call_count": sum(
                int(summary["visual_token_accounting"]["dense_call_count"])
                for summary in summaries
            ),
        },
        "categories": {
            str(summary["protocol"]["category"]): summary
            for summary in summaries
        },
    }


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    experiment = load_experiment_config(args.experiment_config)
    categories = selected_categories(experiment, args.categories)
    episodes = discover_episodes(base["data_root"])
    assignments = assignments_by_bundle(load_segment_assignments())
    external_output = Path(base["output_root"]).expanduser().resolve()
    direct_root = external_output / "whole_video_category_localization_v2"
    output_root = external_output / "token_matched_dense_vlm"
    cache_root = output_root / "scores"
    by_category = {
        category: category_episodes(category, episodes, assignments)
        for category in categories
    }
    if args.limit is not None:
        by_category = {
            category: selected[: args.limit]
            for category, selected in by_category.items()
        }

    if not args.evaluate_only:
        scanner: QwenYesNoScanner | None = None
        for category in categories:
            prompt = render_category_prompt(experiment, category)
            if scanner is None:
                scanner = QwenYesNoScanner(
                    model_path=Path(base["model_path"]),
                    model_id=str(base["model_id"]),
                    prompt=prompt,
                    frame_rate=DIRECT_SAMPLE_FPS,
                    window_frames=TEMPORAL_PATCH_SIZE,
                    batch_size=args.batch_size,
                    queue_depth=args.queue_depth,
                    compile_model=not args.no_compile,
                )
            else:
                scanner.set_prompt(prompt)
            scan_category(
                category,
                episodes=by_category[category],
                scanner=scanner,
                frame_cache_root=Path(base["frame_cache_root"]),
                direct_root=direct_root,
                cache_root=cache_root / category,
                camera_frame_rate=float(base["camera_sample_hz"]),
                jpeg_workers=args.jpeg_workers,
                resume=not args.no_resume,
            )

    summaries = []
    for category_index, category in enumerate(categories):
        summary = evaluate_category(
            category,
            episodes=by_category[category],
            experiment=experiment,
            direct_root=direct_root,
            cache_root=cache_root / category,
            output_root=output_root,
            bootstrap_samples=args.bootstrap_samples,
            seed=int(experiment["evaluation"]["seed"]) + category_index * 10,
        )
        summaries.append(summary)
        dense = summary["table"][METHOD]
        direct = summary["table"][DIRECT_METHOD]
        print(
            f"RESULT {category}: "
            f"dense H@1={dense['trajectory_hit_at_1']:.3f} "
            f"H@5={dense['trajectory_hit_at_5']:.3f}; "
            f"direct H@1={direct['trajectory_hit_at_1']:.3f} "
            f"H@5={direct['trajectory_hit_at_5']:.3f}",
            flush=True,
        )
    _write_json_atomic(
        output_root / "seven_category_summary.json",
        build_summary(summaries),
    )


if __name__ == "__main__":
    main()
