"""Fine VLM selection around telemetry+VLM persistence candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from VL_implemenation.abc_data import Episode, discover_episodes
from VL_implemenation.category_protocol import (
    DEFAULT_EXPERIMENT_CONFIG,
    load_experiment_config,
    render_category_prompt,
)
from VL_implemenation.coarse_to_fine import CoarsePlan, load_fine_episode
from VL_implemenation.sparse_coarse_to_fine import (
    result_paths as sparse_result_paths,
)
from VL_implemenation.sparse_coarse_to_fine import (
    write_json_atomic,
    write_npz_atomic,
)
from VL_implemenation.yesno_scan import QwenYesNoScanner


DEFAULT_CATEGORY = "articulated_mechanism"
FRAME_RATE = 5.0


def build_guided_plan(
    peaks: Sequence[dict[str, Any]],
    *,
    duration_sec: float,
    candidate_count: int,
    radius_sec: float,
    fine_count: int,
) -> CoarsePlan:
    """Create fine grids around persistence-ranked candidate peaks."""

    if duration_sec < 0:
        raise ValueError("duration_sec must be non-negative")
    if candidate_count <= 0 or fine_count <= 0:
        raise ValueError("candidate_count and fine_count must be positive")
    if radius_sec < 0:
        raise ValueError("radius_sec must be non-negative")
    selected = list(peaks[:candidate_count])
    if not selected:
        raise ValueError("at least one candidate peak is required")
    centers = np.asarray(
        [float(peak["time_sec"]) for peak in selected],
        dtype=np.float64,
    )
    persistence = np.asarray(
        [float(peak.get("persistence", 0.0)) for peak in selected],
        dtype=np.float64,
    )
    fine_centers = np.stack(
        [
            np.linspace(
                max(0.0, center - radius_sec),
                min(duration_sec, center + radius_sec),
                fine_count,
                dtype=np.float64,
            )
            for center in centers
        ]
    )
    return CoarsePlan(
        indices=np.arange(len(centers), dtype=np.int64),
        centers=centers,
        margins=persistence,
        probabilities=np.ones(len(centers), dtype=np.float64),
        fine_centers=fine_centers,
    )


def select_fine_only_peak(
    plan: CoarsePlan,
    fine_margins: np.ndarray,
) -> dict[str, Any]:
    """Select the global maximum fine VLM margin, with rank-order tie breaking."""

    margins = np.asarray(fine_margins, dtype=np.float64)
    if margins.shape != plan.fine_centers.shape:
        raise ValueError("fine margin shape does not match the guided plan")
    flat_index = int(np.argmax(margins))
    candidate_index, fine_index = np.unravel_index(flat_index, margins.shape)
    return {
        "prediction_sec": float(plan.fine_centers[candidate_index, fine_index]),
        "winning_candidate_index": int(candidate_index),
        "winning_fine_index": int(fine_index),
        "winning_margin": float(margins[candidate_index, fine_index]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("VL_implemenation/config.json"))
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
    )
    parser.add_argument("--category", default=DEFAULT_CATEGORY)
    parser.add_argument("--candidate-count", type=int)
    parser.add_argument("--fine-count", type=int)
    parser.add_argument("--radius-sec", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--jpeg-workers", type=int)
    parser.add_argument("--queue-depth", type=int)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def result_paths(
    root: Path,
    episode: Episode,
) -> tuple[Path, Path]:
    directory = root / episode.task_name
    return directory / f"{episode.bundle_id}.npz", directory / f"{episode.bundle_id}.json"


def load_ranked_rows(
    category_evaluation_root: Path,
    category: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    path = category_evaluation_root / category / "ranked_peaks.jsonl"
    rows = {}
    for line in path.open():
        row = json.loads(line)
        if row["ground_intervals"]:
            rows[(row["task_name"], row["bundle_id"])] = row
    return rows


def evaluate(
    *,
    category: str,
    episodes: Sequence[Episode],
    output_root: Path,
    sparse_root: Path,
    category_evaluation_root: Path,
    bootstrap_samples: int,
) -> dict[str, Any]:
    from VL_implemenation.prism_ablation import (
        _bootstrap_metrics,
        _paired_bootstrap,
        _score_rows,
    )

    ranked = load_ranked_rows(category_evaluation_root, category)
    rows = []
    missing = 0
    sparse_available = 0
    gpu_sec = 0.0
    fine_windows = 0
    for episode in episodes:
        key = (episode.task_name, episode.bundle_id)
        if key not in ranked:
            continue
        cache_path, sidecar_path = result_paths(output_root, episode)
        if not cache_path.is_file():
            missing += 1
            continue
        with np.load(cache_path, allow_pickle=False) as cached:
            prediction = float(cached["prediction_sec"])
            fine_windows += int(np.asarray(cached["fine_center_sec"]).size)
        metadata = json.loads(sidecar_path.read_text())
        gpu_sec += float(metadata["gpu_sec"])
        row = ranked[key]
        row["peaks"]["telemetry_vlm_fine"] = [
            {"rank": 1, "time_sec": prediction}
        ]
        sparse_path, _ = sparse_result_paths(sparse_root, episode, "fine_scores")
        if sparse_path.is_file():
            with np.load(sparse_path, allow_pickle=False) as sparse:
                row["peaks"]["sparse_coarse_to_fine"] = [
                    {"rank": 1, "time_sec": float(sparse["prediction_sec"])}
                ]
            sparse_available += 1
        rows.append(row)

    methods = [
        "vlm_only",
        "telemetry_vlm",
        "fv_action",
        "telemetry_vlm_fine",
    ]
    if sparse_available == len(rows) and rows:
        methods.insert(3, "sparse_coarse_to_fine")
    table = {}
    for index, method in enumerate(methods):
        table[method] = _score_rows(rows, method_name=method)
        table[method]["bootstrap_95ci"] = _bootstrap_metrics(
            rows,
            method_name=method,
            samples=bootstrap_samples,
            seed=300 + index,
        )
    comparison_methods = ["telemetry_vlm", "fv_action"]
    if "sparse_coarse_to_fine" in methods:
        comparison_methods.append("sparse_coarse_to_fine")
    paired = {
        f"telemetry_vlm_fine_minus_{method}": _paired_bootstrap(
            rows,
            left="telemetry_vlm_fine",
            right=method,
            samples=bootstrap_samples,
            seed=400 + index,
        )
        for index, method in enumerate(comparison_methods)
    }
    output = {
        "protocol": {
            "category": category,
            "candidate_source": "top 3 telemetry+VLM persistence-ranked peaks",
            "fine_grid": "8 probes over candidate +/- 8 s, clipped",
            "selection": "global maximum category-conditioned VLM margin",
            "coarse_fine_combination": "none; persistence is not treated as a calibrated probability",
            "output_count": 1,
        },
        "completed_positive_episodes": len(rows),
        "missing_positive_episodes": missing,
        "sparse_comparison_available_episodes": sparse_available,
        "cost": {
            "fine_windows": fine_windows,
            "frame_inputs": fine_windows * 10,
            "gpu_sec": gpu_sec,
        },
        "table": table,
        "paired_difference": paired,
    }
    destination = (
        category_evaluation_root / category / "telemetry_guided_fine_comparison.json"
    )
    write_json_atomic(destination, output)
    return output


def main() -> None:
    args = parse_args()
    base = json.loads(args.config.read_text())
    experiment = load_experiment_config(args.experiment_config)
    settings = experiment["fv_action"]
    scan = experiment["scan"]
    candidate_count = int(args.candidate_count or settings["candidate_count"])
    fine_count = int(args.fine_count or settings["fine_count"])
    radius_sec = float(args.radius_sec or settings["radius_sec"])
    external_output = Path(base["output_root"]).expanduser().resolve()
    category_evaluation_root = external_output / "category_evaluation"
    output_root = (
        external_output / "telemetry_guided_fine_by_category" / args.category
    )
    sparse_root = (
        external_output / "sparse_fv_action_by_category" / args.category
    )
    ranked = load_ranked_rows(category_evaluation_root, args.category)
    episodes = [
        episode
        for episode in discover_episodes(base["data_root"])
        if (episode.task_name, episode.bundle_id) in ranked
    ]
    if args.limit is not None:
        episodes = episodes[: args.limit]

    if not args.evaluate_only:
        prompt = render_category_prompt(experiment, args.category)
        scanner: QwenYesNoScanner | None = None
        for episode_index, episode in enumerate(episodes, start=1):
            cache_path, sidecar_path = result_paths(output_root, episode)
            if cache_path.is_file() and not args.no_resume:
                continue
            if scanner is None:
                scanner = QwenYesNoScanner(
                    model_path=Path(base["model_path"]),
                    model_id=str(base["model_id"]),
                    prompt=prompt,
                    frame_rate=FRAME_RATE,
                    window_frames=int(round(float(scan["window_sec"]) * FRAME_RATE)),
                    batch_size=int(args.batch_size or scan["batch_size"]),
                    queue_depth=int(args.queue_depth or scan["queue_depth"]),
                    compile_model=not args.no_compile,
                )
            row = ranked[(episode.task_name, episode.bundle_id)]
            plan = build_guided_plan(
                row["peaks"]["telemetry_vlm"],
                duration_sec=episode.duration_sec,
                candidate_count=candidate_count,
                radius_sec=radius_sec,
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
            selection = select_fine_only_peak(plan, fine_margins)
            write_npz_atomic(
                cache_path,
                candidate_sec=plan.centers,
                candidate_persistence=plan.margins,
                fine_center_sec=plan.fine_centers,
                fine_observed_center_sec=np.asarray(
                    [window.center_sec for window in loaded.loaded.windows]
                ).reshape(plan.fine_centers.shape),
                fine_margin=fine_margins,
                prediction_sec=np.asarray(selection["prediction_sec"]),
                winning_candidate_index=np.asarray(
                    selection["winning_candidate_index"]
                ),
                winning_fine_index=np.asarray(selection["winning_fine_index"]),
            )
            write_json_atomic(
                sidecar_path,
                {
                    "status": "complete",
                    "category": args.category,
                    "candidate_source": "telemetry_vlm persistence-ranked peaks",
                    "candidate_count": len(plan.centers),
                    "candidate_sec": plan.centers.tolist(),
                    "candidate_persistence": plan.margins.tolist(),
                    "fine_count": fine_count,
                    "radius_sec": radius_sec,
                    "selection": "global maximum fine VLM margin",
                    "prediction_sec": selection["prediction_sec"],
                    "gpu_sec": scores.gpu_sec,
                    "frame_loading_sec": loaded.loaded.frame_loading_sec,
                    "preprocessing_sec": scores.preprocessing_sec,
                },
            )
            print(
                f"[{episode_index}/{len(episodes)}] "
                f"{episode.task_name}/{episode.bundle_id}: "
                f"prediction={selection['prediction_sec']:.3f}s "
                f"gpu={scores.gpu_sec:.2f}s",
                flush=True,
            )
        if args.scan_only:
            return

    result = evaluate(
        category=args.category,
        episodes=episodes,
        output_root=output_root,
        sparse_root=sparse_root,
        category_evaluation_root=category_evaluation_root,
        bootstrap_samples=int(experiment["evaluation"]["bootstrap_samples"]),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
