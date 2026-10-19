from pathlib import Path

import numpy as np
import pytest

from VL_implemenation.abc_data import (
    Episode,
    classify_segment_annotation,
    normalized_action_label,
    semantic_event_type,
)
from VL_implemenation.category_protocol import (
    assignments_by_bundle,
    load_experiment_config,
    load_segment_assignments,
    render_category_prompt,
)
from VL_implemenation.category_interval_evaluation import (
    centered_window,
    evaluate_interval_rows,
    fwhm_support,
    temporal_iou,
)
from VL_implemenation.category_proposal_experiment import (
    build_reranked_candidates,
    score_duration_strata,
    unique_nearest_sample_indices,
)
from VL_implemenation.evaluation import evaluate_localizations, score_row
from VL_implemenation.dense_fixed_width_evaluation import (
    score_fixed_width_rows,
)
from VL_implemenation.dense_vlm_hard_gate import (
    reconstruct_telemetry_score,
)
from VL_implemenation.fv_action_paper_baseline import (
    build_sparse_fine_source_windows,
    fixed_width_interval,
    max_temporal_iou,
    render_diagnostic,
)
from VL_implemenation.mosaic import (
    build_mosaic_timeline,
    video_sec_to_trajectory_sec,
)
from VL_implemenation.qwen_localizer import parse_localization_answer
from VL_implemenation.sparse_coarse_to_fine import (
    build_sparse_probe_plan,
    duration_dependent_probe_count,
    nearest_time_index,
    result_paths,
)
from VL_implemenation.telemetry_guided_fine import (
    build_guided_plan,
    select_fine_only_peak,
)
from VL_implemenation.vlm_sampling_stride_ablation import subsample_metric
from VL_implemenation.whole_video_category_localization import (
    parse_category_localization_answer,
)
from VL_implemenation.yesno_scan import Window, window_video_metadata
from pathologist.schemas.metrics import MetricResult, MetricSample
from pathologist.events.metric_selector import (
    smoothing_window_samples_for_seconds,
)
from pathologist.metrics.surprise import ecod_scores


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Insert the plug into the socket.", "insertion"),
        ("Press the plug into the socket.", "insertion"),
        ("Remove the plug from the socket.", "removal"),
        ("Take out the item from the bag.", "removal"),
        ("Pick up the plug.", None),
        ("mistake", None),
    ],
)
def test_semantic_event_type(text: str, expected: str | None) -> None:
    assert semantic_event_type(text) == expected


def test_reconstruct_telemetry_score_removes_aligned_vlm_ecod() -> None:
    fusion_times = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0])
    vlm_times = np.asarray([0.0, 1.0, 2.0])
    margins = np.asarray([-1.0, 2.0, 0.5])
    aligned_margins = margins[[0, 0, 1, 1, 2]]
    telemetry = np.asarray([0.3, 0.6, 0.2, 0.9, 0.4])
    vlm_ecod = np.asarray(
        ecod_scores(aligned_margins.tolist()).right_tail_scores
    )

    reconstructed, nearest = reconstruct_telemetry_score(
        fusion_times,
        telemetry + vlm_ecod,
        vlm_times,
        margins,
    )

    assert nearest.tolist() == [0, 0, 1, 1, 2]
    assert reconstructed == pytest.approx(telemetry)


def test_parse_whole_video_category_instants_and_ranges() -> None:
    result = parse_category_localization_answer(
        """```json
        {"events": [
          {"start_sec": 8.0, "end_sec": 12.0},
          {"time_sec": 25.5}
        ]}
        ```""",
        video_duration_sec=30.0,
    )

    assert result["parse_status"] == "valid_event"
    assert [event["midpoint_sec"] for event in result["events"]] == [
        10.0,
        25.5,
    ]
    assert result["events"][0]["representation"] == "range"


@pytest.mark.parametrize(
    ("text", "expected_label", "expected_category"),
    [
        (
            "First fold the square sheet of paper in half.",
            "fold",
            "deformable_manipulation",
        ),
        ("Pick up the plug.", "pick up", "acquire_release"),
        ("Take out the item from the bag.", "take out", "assembly_contact"),
        (
            "pass from the left arm to the right",
            "pass/handoff",
            "transport_reposition",
        ),
        ("Press the plug into the socket.", "press", "assembly_contact"),
        ("reset both arms", "reset", "correction_failure_control"),
    ],
)
def test_segment_annotation_taxonomy(
    text: str,
    expected_label: str,
    expected_category: str,
) -> None:
    assert normalized_action_label(text) == expected_label
    assert classify_segment_annotation(text) == (
        expected_label,
        expected_category,
    )


def test_category_experiment_freezes_all_assignments_and_prompts() -> None:
    config = load_experiment_config()
    rows = load_segment_assignments()
    by_bundle = assignments_by_bundle(rows)

    assert len(config["categories"]) == 7
    assert len(rows) == 8045
    assert len(by_bundle) == 280
    assert len({row["normalized_label"] for row in rows}) == 62
    for category in config["categories"]:
        prompt = render_category_prompt(config, category)
        assert prompt.startswith(
            "Does this clip show the following type of robot action:"
        )
        assert prompt.endswith("Answer Yes or No.")
        assert "not reaching" not in prompt.casefold()
        assert "not carrying" not in prompt.casefold()


def test_parser_strips_fences_clips_and_keeps_only_first_event() -> None:
    parsed = parse_localization_answer(
        """```json
{"events":[
  {"type":"removal","start_sec":12,"end_sec":8},
  {"type":"insertion","start_sec":15,"end_sec":16}
]}
```""",
        video_duration_sec=10.0,
    )

    assert parsed["parse_status"] == "valid_event"
    assert parsed["event"] == {
        "type": "removal",
        "start_sec": 8.0,
        "end_sec": 10.0,
        "midpoint_sec": 9.0,
    }
    assert parsed["returned_event_count"] == 2
    assert parsed["extra_events_ignored"] == 1


def test_unparseable_and_valid_empty_are_distinct() -> None:
    invalid = parse_localization_answer("not JSON", video_duration_sec=10.0)
    empty = parse_localization_answer('{"events":[]}', video_duration_sec=10.0)

    assert invalid["parse_status"] == "unparseable_json"
    assert empty["parse_status"] == "valid_no_event"


def test_mosaic_sidecar_maps_video_to_irregular_trajectory_clock(
    tmp_path: Path,
) -> None:
    timelines = {
        "top": [(0.1, tmp_path / "t0.jpg"), (0.31, tmp_path / "t1.jpg")],
        "left_wrist": [(0.09, tmp_path / "l0.jpg"), (0.32, tmp_path / "l1.jpg")],
        "right_wrist": [(0.11, tmp_path / "r0.jpg"), (0.30, tmp_path / "r1.jpg")],
    }

    records = build_mosaic_timeline(timelines, output_fps=5.0)

    assert records[0]["left_wrist_src_sec"] == pytest.approx(0.09)
    assert records[1]["right_wrist_src_sec"] == pytest.approx(0.30)
    assert video_sec_to_trajectory_sec(records, 0.1) == pytest.approx(0.205)


def test_half_open_type_aware_midpoint_scoring_and_no_event_policy() -> None:
    ground = [
        {
            "event_type": "insertion",
            "start_sec": 2.0,
            "end_sec": 4.0,
            "annotation_text": "Insert.",
        }
    ]
    hit = score_row(
        {
            "bundle_id": "hit",
            "status": "complete",
            "parse_status": "valid_event",
            "event": {
                "type": "insertion",
                "trajectory_midpoint_sec": 3.0,
            },
            "ground_intervals": ground,
        }
    )
    wrong_type = score_row(
        {
            "bundle_id": "wrong",
            "status": "complete",
            "parse_status": "valid_event",
            "event": {
                "type": "removal",
                "trajectory_midpoint_sec": 3.0,
            },
            "ground_intervals": ground,
        }
    )
    boundary = score_row(
        {
            "bundle_id": "boundary",
            "status": "complete",
            "parse_status": "valid_event",
            "event": {
                "type": "insertion",
                "trajectory_midpoint_sec": 4.0,
            },
            "ground_intervals": ground,
        }
    )
    parse_failure_without_ground = score_row(
        {
            "bundle_id": "failure",
            "status": "complete",
            "parse_status": "unparseable_json",
            "event": None,
            "ground_intervals": [],
        }
    )

    assert hit["type_aware_hit"]
    assert wrong_type["type_agnostic_hit"]
    assert not wrong_type["type_aware_hit"]
    assert not boundary["type_aware_hit"]
    assert not parse_failure_without_ground["true_no_event"]
    assert not parse_failure_without_ground["decision_correct"]


def test_aggregate_metrics() -> None:
    rows = [
        {
            "bundle_id": "event",
            "status": "complete",
            "parse_status": "valid_event",
            "event": {
                "type": "removal",
                "trajectory_midpoint_sec": 2.0,
            },
            "ground_intervals": [
                {
                    "event_type": "removal",
                    "start_sec": 1.0,
                    "end_sec": 3.0,
                }
            ],
        },
        {
            "bundle_id": "none",
            "status": "complete",
            "parse_status": "valid_no_event",
            "event": None,
            "ground_intervals": [],
        },
    ]

    summary, _ = evaluate_localizations(rows, bootstrap_samples=0, seed=0)

    assert summary["point_precision"] == 1.0
    assert summary["event_episode_hit_recall"] == 1.0
    assert summary["no_event_specificity"] == 1.0
    assert summary["all_episode_decision_accuracy"] == 1.0


def test_fwhm_support_interpolates_crossings_and_accepts_baseline() -> None:
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    scores = [0.0, 1.0, 2.0, 1.0, 0.0]

    absolute = fwhm_support(times, scores, peak_index=2)
    corrected = fwhm_support(times, scores, peak_index=2, baseline=1.0)

    assert absolute["half_height_threshold"] == pytest.approx(1.0)
    assert absolute["support_start_sec"] == pytest.approx(1.0)
    assert absolute["support_end_sec"] == pytest.approx(3.0)
    assert absolute["width_sec"] == pytest.approx(2.0)
    assert corrected["half_height_threshold"] == pytest.approx(1.5)
    assert corrected["support_start_sec"] == pytest.approx(1.5)
    assert corrected["support_end_sec"] == pytest.approx(2.5)


def test_interval_geometry_and_point_tolerance_metrics() -> None:
    assert centered_window(1.0, 4.0, duration_sec=10.0) == (0.0, 3.0)
    assert temporal_iou((0.0, 4.0), (2.0, 6.0)) == pytest.approx(1.0 / 3.0)
    rows = [
        {
            "ground_intervals": [{"start_sec": 2.0, "end_sec": 6.0}],
            "methods": {
                method: {
                    "peak_sec": 1.0,
                    "fwhm": {
                        variant: {
                            "start_sec": 0.0,
                            "end_sec": 4.0,
                            "width_sec": 4.0,
                        }
                        for variant in ("absolute", "baseline_corrected")
                    },
                }
                for method in ("vlm_only", "telemetry_vlm")
            },
        }
    ]

    summary = evaluate_interval_rows(
        "example",
        rows=rows,
        point_tolerances_sec=[0.0, 1.0],
        bootstrap_samples=0,
        seed=0,
    )
    metrics = summary["table"]["vlm_only"]["absolute"]

    assert metrics["recall_at_1_tiou_0_3"] == 1.0
    assert metrics["recall_at_1_tiou_0_5"] == 0.0
    assert metrics["mean_iou"] == pytest.approx(1.0 / 3.0)
    assert metrics["point_recall_at_1"]["within_0s"] == 0.0
    assert metrics["point_recall_at_1"]["within_1s"] == 1.0


def test_proposals_snap_uniquely_and_rerank_by_vlm_margin() -> None:
    indices = unique_nearest_sample_indices(
        [0.0, 1.0, 2.0, 3.0],
        [0.5, 0.6, 2.6, 2.7],
        max_count=3,
    )
    reranked = build_reranked_candidates(
        [0.0, 1.0, 2.0, 3.0],
        [0.0, 2.0, -1.0, 1.0],
        [0.5, 0.88, 0.27, 0.73],
        indices,
        source_times=[0.5, 0.6, 2.6, 2.7],
    )

    assert indices == [0, 1, 3]
    assert [item["vlm_sample_index"] for item in reranked["ranked_candidates"]] == [
        1,
        3,
        0,
    ]


def test_proposal_duration_strata_use_each_segment_ratio() -> None:
    rows = [
        {
            "duration_sec": 100.0,
            "ground_intervals": [
                {"start_sec": 0.0, "end_sec": 5.0},
                {"start_sec": 20.0, "end_sec": 40.0},
            ],
            "methods": {
                "uniform10": {
                    "candidates": [{"time_sec": 2.0}, {"time_sec": 30.0}],
                    "ranked_candidates": [
                        {"time_sec": 2.0},
                        {"time_sec": 30.0},
                    ],
                    "top1_fwhm": {
                        variant: {"start_sec": 0.0, "end_sec": 5.0}
                        for variant in ("absolute", "baseline_corrected")
                    },
                }
            },
        }
    ]

    strata = score_duration_strata(
        rows,
        method="uniform10",
        point_tolerances_sec=[1.0],
    )

    short = strata["segment_lt_T_over_10"]
    long = strata["segment_ge_T_over_10"]
    assert short["segment_count"] == 1
    assert short["segment_recall_at_1"] == 1.0
    assert short["interval"]["absolute"]["mean_iou"] == 1.0
    assert long["segment_count"] == 1
    assert long["proposal_recall_at_10"] == 1.0
    assert long["segment_recall_at_1"] == 0.0


def test_duration_dependent_sparse_probe_geometry() -> None:
    assert duration_dependent_probe_count(
        400.0,
        target_spacing_sec=4.2,
    ) == 96
    assert duration_dependent_probe_count(
        30.0,
        target_spacing_sec=4.2,
    ) == 8

    times = [index / 5.0 for index in range(51)]
    plan = build_sparse_probe_plan(
        times,
        target_spacing_sec=4.2,
        frame_count=5,
    )

    assert len(plan.centers) == 3
    assert plan.centers.tolist() == pytest.approx([0.0, 5.0, 10.0])
    assert plan.center_spacing_sec == pytest.approx(5.0)
    assert plan.frame_delta_sec == pytest.approx(5.0 / 3.0)
    assert all(len(indices) == 5 for indices in plan.source_indices)
    middle_times = [times[index] for index in plan.source_indices[1]]
    assert middle_times == pytest.approx(
        [5.0 / 3.0, 10.0 / 3.0, 5.0, 20.0 / 3.0, 25.0 / 3.0],
        abs=0.1,
    )


def test_sparse_probe_ties_and_processor_metadata() -> None:
    assert nearest_time_index([0.0, 2.0], 1.0) == 0
    window = Window(
        indices=(0, 1, 2, 3, 4),
        start_sec=2.0,
        end_sec=10.0,
        center_sec=6.0,
        metadata_fps=0.5,
        metadata_duration_sec=8.0,
    )

    assert window_video_metadata(window, default_fps=5.0) == {
        "fps": 0.5,
        "frames_indices": [0, 1, 2, 3, 4],
        "total_num_frames": 5,
        "duration": 8.0,
    }


def test_telemetry_guided_fine_plan_and_selection() -> None:
    plan = build_guided_plan(
        [
            {"time_sec": 2.0, "persistence": 9.0},
            {"time_sec": 9.0, "persistence": 4.0},
            {"time_sec": 5.0, "persistence": 1.0},
        ],
        duration_sec=10.0,
        candidate_count=2,
        radius_sec=4.0,
        fine_count=3,
    )

    assert plan.centers.tolist() == [2.0, 9.0]
    assert plan.margins.tolist() == [9.0, 4.0]
    assert plan.fine_centers.tolist() == [[0.0, 3.0, 6.0], [5.0, 7.5, 10.0]]

    selection = select_fine_only_peak(
        plan,
        [[-1.0, 2.0, 0.0], [1.0, 3.0, -2.0]],
    )
    assert selection["prediction_sec"] == 7.5
    assert selection["winning_candidate_index"] == 1
    assert selection["winning_fine_index"] == 1


def test_paper_sparse_fine_probe_geometry_and_interval_metrics() -> None:
    times = np.arange(0.0, 100.01, 0.2)
    fine_centers = np.asarray(
        [
            np.linspace(0.0, 40.0, 8),
            np.linspace(20.0, 80.0, 8),
        ]
    )

    indices, frame_deltas = build_sparse_fine_source_windows(
        times,
        fine_centers,
        frame_count=5,
    )

    assert indices.shape == (2, 8, 5)
    assert frame_deltas == pytest.approx(
        [(40.0 / 7.0) / 3.0, (60.0 / 7.0) / 3.0]
    )
    assert times[indices[0, 0]].tolist() == pytest.approx(
        [0.0, 0.0, 0.0, frame_deltas[0], 2.0 * frame_deltas[0]],
        abs=0.11,
    )
    assert times[indices[1, 4]].tolist() == pytest.approx(
        (
            fine_centers[1, 4]
            + np.arange(-2, 3) * frame_deltas[1]
        ).tolist(),
        abs=0.11,
    )

    assert fixed_width_interval(
        4.0,
        width_sec=20.0,
        duration_sec=100.0,
    ) == (0.0, 14.0)
    assert fixed_width_interval(
        95.0,
        width_sec=20.0,
        duration_sec=100.0,
    ) == (85.0, 100.0)
    assert max_temporal_iou(
        (10.0, 30.0),
        [(0.0, 5.0), (20.0, 40.0)],
    ) == pytest.approx(1.0 / 3.0)


def test_paper_diagnostic_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    episode = Episode(
        task_name="task",
        bundle_id="episode",
        episode_path=Path("episode.mcap"),
        annotation_path=Path("annotation.mcap"),
        duration_sec=50.0,
        ground_intervals=(),
    )
    coarse_path, _ = result_paths(tmp_path, episode, "coarse_scores")
    final_path, _ = result_paths(tmp_path, episode, "predictions")
    coarse_path.parent.mkdir(parents=True)
    final_path.parent.mkdir(parents=True)
    np.savez(
        coarse_path,
        center_sec=np.linspace(0.0, 50.0, 12),
        p_yes=np.linspace(0.1, 0.9, 12),
    )
    np.savez(
        final_path,
        coarse_candidate_sec=np.asarray([10.0, 30.0, 45.0]),
        coarse_candidate_p_yes=np.asarray([0.7, 0.8, 0.6]),
        fine_center_sec=np.asarray(
            [
                np.linspace(0.0, 40.0, 8),
                np.linspace(0.0, 50.0, 8),
                np.linspace(15.0, 50.0, 8),
            ]
        ),
        fine_p_yes=np.full((3, 8), 0.5),
        prediction_sec=np.asarray(27.0),
        prediction_start_sec=np.asarray(17.0),
        prediction_end_sec=np.asarray(37.0),
        winning_candidate_index=np.asarray(1),
    )

    output = render_diagnostic(
        category="assembly_contact",
        episode=episode,
        assignments=[
            {
                "start_sec": 25.0,
                "end_sec": 32.0,
                "normalized_label": "insert",
            }
        ],
        output_root=tmp_path,
        best_iou=0.35,
    )

    assert output.is_file()
    assert output.stat().st_size > 0


def test_dense_fixed_width_interval_scoring() -> None:
    rows = [
        {
            "ground_intervals": [{"start_sec": 5.0, "end_sec": 15.0}],
            "methods": {
                "telemetry_vlm": {
                    "peak_sec": 10.0,
                    "start_sec": 0.0,
                    "end_sec": 20.0,
                }
            },
        },
        {
            "ground_intervals": [{"start_sec": 30.0, "end_sec": 40.0}],
            "methods": {
                "telemetry_vlm": {
                    "peak_sec": 10.0,
                    "start_sec": 0.0,
                    "end_sec": 20.0,
                }
            },
        },
    ]

    result = score_fixed_width_rows(rows, method="telemetry_vlm")

    assert result["r1_tiou_0.3"] == 0.5
    assert result["r1_tiou_0.5"] == 0.5
    assert result["r1_tiou_0.7"] == 0.0
    assert result["miou"] == 0.25
    assert result["point_hit_at_1"] == 0.5


def test_vlm_stride_subsampling_preserves_final_coverage_sample() -> None:
    metric = MetricResult(
        name="vlm_category_margin",
        description="test",
        samples=[
            MetricSample(timestamp_sec=float(index), value=float(index))
            for index in range(10)
        ],
    )

    stride_two, indices_two = subsample_metric(metric, 2)
    stride_four, indices_four = subsample_metric(metric, 4)

    assert indices_two == [0, 2, 4, 6, 8, 9]
    assert indices_four == [0, 4, 8, 9]
    assert [sample.timestamp_sec for sample in stride_two.samples] == indices_two
    assert [sample.timestamp_sec for sample in stride_four.samples] == indices_four
    assert len(metric.samples) == 10


def test_smoothing_window_seconds_uses_timestamp_spacing() -> None:
    telemetry_times = [index * 0.02 for index in range(1000)]
    vlm_times = [float(index) for index in range(100)]

    assert smoothing_window_samples_for_seconds(
        telemetry_times,
        0.25,
    ) == 13
    assert smoothing_window_samples_for_seconds(
        telemetry_times,
        0.5,
    ) == 25
    assert smoothing_window_samples_for_seconds(
        telemetry_times,
        1.0,
    ) == 51
    assert smoothing_window_samples_for_seconds(
        telemetry_times,
        2.0,
    ) == 101
    assert smoothing_window_samples_for_seconds(vlm_times, 0.5) == 1
    assert smoothing_window_samples_for_seconds(vlm_times, 2.0) == 3
