"""Diagnose whether telemetry fusion refines VLM peaks or adds new ones."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

from VL_implemenation.prism_ablation import _contains_any
from VL_implemenation.sparse_coarse_to_fine import write_json_atomic


CATEGORIES = (
    "acquire_release",
    "transport_reposition",
    "assembly_contact",
    "articulated_mechanism",
    "deformable_manipulation",
    "tool_material_operation",
    "correction_failure_control",
)


def peak_origin(
    time_sec: float,
    vlm_times: Sequence[float],
    *,
    tolerance_sec: float,
) -> str:
    if any(abs(time_sec - vlm_time) <= tolerance_sec for vlm_time in vlm_times):
        return "vlm_origin"
    return "telemetry_origin"


def analyze_rows(
    rows: Sequence[dict[str, Any]],
    *,
    tolerance_sec: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    episode_rows = []
    for row in rows:
        intervals = row.get("ground_intervals", [])
        if not intervals:
            continue
        vlm_peaks = row["peaks"].get("vlm_only", [])[:5]
        fused_peaks = row["peaks"].get("telemetry_vlm", [])[:5]
        vlm_times = [float(peak["time_sec"]) for peak in vlm_peaks]
        fused = [
            {
                "rank": index + 1,
                "time_sec": float(peak["time_sec"]),
                "origin": peak_origin(
                    float(peak["time_sec"]),
                    vlm_times,
                    tolerance_sec=tolerance_sec,
                ),
                "hit": _contains_any(
                    intervals,
                    float(peak["time_sec"]),
                ),
            }
            for index, peak in enumerate(fused_peaks)
        ]
        vlm_hit = any(
            _contains_any(intervals, float(peak["time_sec"]))
            for peak in vlm_peaks
        )
        fusion_hit = any(item["hit"] for item in fused)
        gain = fusion_hit and not vlm_hit
        winning = [item for item in fused if item["hit"]] if gain else []
        rank1_delta = (
            abs(float(fused_peaks[0]["time_sec"]) - vlm_times[0])
            if fused_peaks and vlm_times
            else None
        )
        episode_rows.append(
            {
                "task_name": row["task_name"],
                "bundle_id": row["bundle_id"],
                "vlm_hit_at_5": vlm_hit,
                "fusion_hit_at_5": fusion_hit,
                "fusion_gain_at_5": gain,
                "winning_hit_count": len(winning),
                "primary_winning_origin": (
                    winning[0]["origin"] if winning else None
                ),
                "telemetry_origin_winning_hit_count": sum(
                    item["origin"] == "telemetry_origin"
                    for item in winning
                ),
                "vlm_origin_winning_hit_count": sum(
                    item["origin"] == "vlm_origin" for item in winning
                ),
                "rank1_delta_sec": rank1_delta,
                "rank1_changed": (
                    rank1_delta > tolerance_sec
                    if rank1_delta is not None
                    else None
                ),
                "fused_vlm_origin_count_at_5": sum(
                    item["origin"] == "vlm_origin" for item in fused
                ),
                "fused_telemetry_origin_count_at_5": sum(
                    item["origin"] == "telemetry_origin"
                    for item in fused
                ),
            }
        )

    gains = [row for row in episode_rows if row["fusion_gain_at_5"]]
    losses = [
        row
        for row in episode_rows
        if row["vlm_hit_at_5"] and not row["fusion_hit_at_5"]
    ]
    primary_telemetry = sum(
        row["primary_winning_origin"] == "telemetry_origin"
        for row in gains
    )
    primary_vlm = sum(
        row["primary_winning_origin"] == "vlm_origin" for row in gains
    )
    all_telemetry_winners = sum(
        int(row["telemetry_origin_winning_hit_count"]) for row in gains
    )
    all_vlm_winners = sum(
        int(row["vlm_origin_winning_hit_count"]) for row in gains
    )
    rank1_comparable = [
        row for row in episode_rows if row["rank1_changed"] is not None
    ]
    rank1_changed = sum(bool(row["rank1_changed"]) for row in rank1_comparable)
    all_fused_count = sum(
        int(row["fused_vlm_origin_count_at_5"])
        + int(row["fused_telemetry_origin_count_at_5"])
        for row in episode_rows
    )
    all_fused_telemetry = sum(
        int(row["fused_telemetry_origin_count_at_5"])
        for row in episode_rows
    )
    summary = {
        "episode_count": len(episode_rows),
        "fusion_gain_episode_count_at_5": len(gains),
        "fusion_loss_episode_count_at_5": len(losses),
        "net_hit_episode_change_at_5": len(gains) - len(losses),
        "gain_primary_winning_origin": {
            "telemetry_origin_count": primary_telemetry,
            "vlm_origin_count": primary_vlm,
            "telemetry_origin_rate": (
                primary_telemetry / len(gains) if gains else None
            ),
        },
        "gain_all_winning_hits": {
            "telemetry_origin_count": all_telemetry_winners,
            "vlm_origin_count": all_vlm_winners,
            "telemetry_origin_rate": (
                all_telemetry_winners
                / (all_telemetry_winners + all_vlm_winners)
                if all_telemetry_winners + all_vlm_winners
                else None
            ),
        },
        "rank1_change": {
            "changed_count": rank1_changed,
            "comparable_episode_count": len(rank1_comparable),
            "rate": (
                rank1_changed / len(rank1_comparable)
                if rank1_comparable
                else None
            ),
        },
        "all_fused_top5_peaks": {
            "telemetry_origin_count": all_fused_telemetry,
            "vlm_origin_count": all_fused_count - all_fused_telemetry,
            "telemetry_origin_rate": (
                all_fused_telemetry / all_fused_count
                if all_fused_count
                else None
            ),
        },
    }
    return summary, episode_rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(
            "/media/helen/8TB_VOL3/TrajectoryPathologist_VL/outputs/"
            "top_metric_dense_fusion"
        ),
    )
    parser.add_argument("--tolerance-sec", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    category_summaries = {}
    all_episode_rows = []
    for category in CATEGORIES:
        rows = _read_jsonl(
            args.input_root / category / "ranked_peaks.jsonl"
        )
        summary, episode_rows = analyze_rows(
            rows,
            tolerance_sec=args.tolerance_sec,
        )
        category_summaries[category] = summary
        all_episode_rows.extend(
            {"category": category, **row} for row in episode_rows
        )
    gain_rows = [
        row for row in all_episode_rows if row["fusion_gain_at_5"]
    ]
    loss_rows = [
        row
        for row in all_episode_rows
        if row["vlm_hit_at_5"] and not row["fusion_hit_at_5"]
    ]
    rank1_rows = [
        row
        for row in all_episode_rows
        if row["rank1_changed"] is not None
    ]
    fused_count = sum(
        int(row["fused_vlm_origin_count_at_5"])
        + int(row["fused_telemetry_origin_count_at_5"])
        for row in all_episode_rows
    )
    fused_telemetry = sum(
        int(row["fused_telemetry_origin_count_at_5"])
        for row in all_episode_rows
    )
    primary_telemetry = sum(
        row["primary_winning_origin"] == "telemetry_origin"
        for row in gain_rows
    )
    all_telemetry_winners = sum(
        int(row["telemetry_origin_winning_hit_count"])
        for row in gain_rows
    )
    all_vlm_winners = sum(
        int(row["vlm_origin_winning_hit_count"]) for row in gain_rows
    )
    rank1_changed = sum(bool(row["rank1_changed"]) for row in rank1_rows)
    overall = {
        "episode_category_pair_count": len(all_episode_rows),
        "fusion_gain_episode_count_at_5": len(gain_rows),
        "fusion_loss_episode_count_at_5": len(loss_rows),
        "net_hit_episode_change_at_5": len(gain_rows) - len(loss_rows),
        "gain_primary_winning_origin": {
            "telemetry_origin_count": primary_telemetry,
            "vlm_origin_count": len(gain_rows) - primary_telemetry,
            "telemetry_origin_rate": (
                primary_telemetry / len(gain_rows)
                if gain_rows
                else None
            ),
        },
        "gain_all_winning_hits": {
            "telemetry_origin_count": all_telemetry_winners,
            "vlm_origin_count": all_vlm_winners,
            "telemetry_origin_rate": (
                all_telemetry_winners
                / (all_telemetry_winners + all_vlm_winners)
                if all_telemetry_winners + all_vlm_winners
                else None
            ),
        },
        "rank1_change": {
            "changed_count": rank1_changed,
            "comparable_episode_count": len(rank1_rows),
            "rate": (
                rank1_changed / len(rank1_rows)
                if rank1_rows
                else None
            ),
        },
        "all_fused_top5_peaks": {
            "telemetry_origin_count": fused_telemetry,
            "vlm_origin_count": fused_count - fused_telemetry,
            "telemetry_origin_rate": (
                fused_telemetry / fused_count if fused_count else None
            ),
        },
    }
    output = {
        "protocol": {
            "input_root": str(args.input_root),
            "origin_tolerance_sec": args.tolerance_sec,
            "vlm_origin_definition": (
                "Fused peak lies within inclusive +/- tolerance of any "
                "VLM-only top-5 peak"
            ),
            "telemetry_origin_definition": (
                "Fused peak lies outside tolerance of every VLM-only "
                "top-5 peak"
            ),
            "winning_hit_definition": (
                "Fused top-5 peak inside a ground-truth interval in an "
                "episode where fusion hits and VLM-only misses at H@5"
            ),
        },
        "overall": overall,
        "categories": category_summaries,
    }
    output_root = args.input_root / "peak_origin_analysis"
    write_json_atomic(output_root / "summary.json", output)
    _write_csv(output_root / "per_episode.csv", all_episode_rows)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
