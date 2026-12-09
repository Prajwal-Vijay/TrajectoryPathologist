"""Statistical contracts and synthetic on-disk integration for the GRPO pilot report."""

import json
from pathlib import Path

import numpy as np
import pytest

from pathologist.grpo import analysis as a


def _group(arm, init, seed, successes, step=1):
    return a.Group(Path("."), "eval", arm, "task", init, seed, step, 2., .1,
                   [{"success": s} for s in successes])


def test_paired_contrast_clusters_starts_and_excludes_unmatched_seeds_and_earlier_steps():
    groups = [
        _group("binary", 1, 0, [0]), _group("ecod", 1, 0, [1]),
        _group("binary", 1, 1, [1]), _group("ecod", 1, 1, [1]),
        _group("binary", 2, 0, [1]), _group("ecod", 2, 0, [0]),
        _group("ecod", 1, 2, [0]),  # unmatched policy seed
        _group("ecod", 1, 0, [0] * 100, step=0),  # earlier checkpoint for this seed
    ] + [_group("ecod", 1, 0, [1])] * 10  # repeated measurements of one cell
    _, s = a._endpoints(groups)
    mixed = s["shaped_minus_binary"]["mixed"]
    assert mixed["n_matched_cells"] == 3
    assert mixed["n_unmatched_shaped_cells"] == 1
    assert mixed["paired"] == {
        "n_starts": 2, "mean": pytest.approx((.5 - 1) / 2), "start_bootstrap_95": [-1, .5],
    }
    assert mixed["start_only"]["mean"] == pytest.approx(((2 / 3 - .5) - 1) / 2)
    assert s["n_earlier_eval_groups_omitted"] == 1
    assert s["shaped_minus_binary"]["all"]["paired"]["mean"] is None


def test_within_group_and_outcome_ties_missing_denominators():
    def row(success, progress, score):
        return {"success": success, "progress": progress, "scores": dict.fromkeys(a.METHODS, score)}

    g = _group("ecod", 3, 0, [0])
    rows = [row(False, 0, 0), row(False, 0, 0), row(False, 2, 0), row(False, 1, 1),
            row(False, None, 2), row(True, 3, 4)]
    # A one-episode group of the same start/seed must not generate any pairs with the first.
    result = a._concordance([(g, rows), (g, [row(False, 4, 4)])])
    group = result["failure"]["group"]
    assert group["pair_counts"] == {"all_pairs": 10, "missing": 4, "both_tied": 1,
                                    "score_only_tied": 2, "progress_only_tied": 0,
                                    "concordant": 2, "discordant": 1, "comparable": 5}
    assert group["mean"] == pytest.approx(3 / 5)
    assert group["n_starts"] == 1 and group["start_bootstrap_95"] is None
    assert result["success"]["group"]["mean"] is None
    assert result["success"]["group"]["pair_counts"]["all_pairs"] == 0


def _write(root, phase, arm, init, values, steps, success, *, write_npz=True):
    base = root / ("calibration" if phase == "calibration" else f"{arm}/{phase}") / f"group{init}"
    base.mkdir(parents=True)
    episodes = []
    for i, (v, n, y) in enumerate(zip(values, steps, success)):
        episodes.append({"rollout": i, "success": y, "progress": -i, "area": 0.,
                         "quality": 0., "reward": 0., "duration_s": float(2 * n),
                         "lost_lift_away_from_plate": bool(y)})
        if write_npz:
            path = base / "rollouts" / f"{i:03d}"
            path.mkdir(parents=True)
            np.savez(path / "trajectory.npz", timestamps=np.arange(n, dtype=float),
                     metric__eef_translational_jerk=np.full(n, v),
                     metric__eef_linear_velocity_spike=np.full(n, v / 2))
    (base / "group.json").write_text(json.dumps({
        "phase": phase, "arm": arm, "task": "taskA", "init_id": init, "seed": 123,
        "policy_step": 1, "group_index": 0, "lamb": .1 if arm == "ecod" else 0.,
        "scale": 2., "episodes": episodes,
    }))


def test_report_reads_real_contract_recomputes_ablation_scores(tmp_path):
    _write(tmp_path, "calibration", "calibration", 0, [1, 2], [3, 3], [0, 0])
    _write(tmp_path, "train", "binary", 1, [1], [3], [1], write_npz=False)
    for arm, outcomes in (("binary", [0, 0, 0]), ("ecod", [0, 0, 1])):
        _write(tmp_path, "eval", arm, 2, [1, 3, 9], [3, 4, 5], outcomes)
    a.main([str(tmp_path)])
    output = tmp_path / "analysis"
    s = json.loads((output / "summary.json").read_text())
    assert all((output / name).read_bytes().startswith(b"\x89PNG") for name in s["figures"])
    assert s["calibration_episodes_by_task"] == {"taskA": 2}
    assert s["heldout_success"]["shaped_minus_binary"]["mixed"]["paired"]["mean"] == pytest.approx(1 / 3)
    assert s["within_outcome_concordance"]["failure"]["mean_jerk"]["mean"] == 1.
    example, = s["inspection_proxies"]["taskA"]["unusual_success_inspect_for_recovery"]["examples"]
    assert (tmp_path / example["trajectory"]).is_file()
    assert example["scored_span_s"] == 4 and example["duration_s"] == 10
    assert example["scores"]["normalized_area"] == -example["area"] / 4
    assert example["scores"]["duration"] == -10
    assert example["scores"]["mean_jerk"] == -9
    assert example["scores"]["group"] != example["scores"]["equal_episode"]
    assert example["scores"]["fixed"] != example["scores"]["group"]
    assert example["scores"]["group"] > 0  # bogus saved quality=0 was not reused
    assert s["within_outcome_concordance"]["failure"]["fixed"]["pair_counts"]["comparable"] == 4
    assert s["inspection_proxies"]["taskA"]["possible_lift_recovery"]["n_flagged"] == 1


def test_missing_calibration_does_not_substitute_eval_reference(tmp_path):
    _write(tmp_path, "eval", "binary", 2, [1, 2], [3, 4], [False, False])
    g, = a._read_groups(tmp_path)
    rows = a._offline_rows(tmp_path, g, None)
    fixed = a._concordance([(g, rows)])["failure"]["fixed"]
    assert fixed["mean"] is None and fixed["pair_counts"]["missing"] == 1
    assert a._inspection([(g, rows)])["taskA"]["ordinary_failure"]["examples"] == []


def test_analysis_rejects_split_leakage_before_scoring(tmp_path):
    _write(tmp_path, "calibration", "calibration", 0, [1], [3], [False], write_npz=False)
    _write(tmp_path, "eval", "binary", 0, [1], [3], [True], write_npz=False)
    with pytest.raises(ValueError, match="Eval starts also present"):
        a.analyze(tmp_path)
