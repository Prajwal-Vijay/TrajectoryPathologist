import json

import numpy as np
import pytest

from pathologist.grpo import rate_comparison as report


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def pilot(tmp_path):
    return _pilot(tmp_path)


@pytest.fixture
def dynamic(tmp_path):
    return _pilot(tmp_path / "hard-task", task_index=6, dynamic=True)


def _pilot(root, *, task_index=0, dynamic=False):
    cfg = dict(task_index=task_index, seed=37, eval_ids=list(range(20, 28)), cal_ids=[40], train_ids=[0, 1],
               train_groups=2, group_size=2, epochs=2, bonus_weight=.1)
    arms = ("binary", "ecod", "ecod_rate", "binary_all", "ecod_all", "ecod_rate_all")
    mixed = {arm: (False, True) for arm in arms}
    if dynamic:
        cfg.update(mixed_group_target=2, train_groups=4, metric_profile="reduced")
        # Target reached early at different attempts, or unmet even after the cap.
        mixed = {"binary": (False, True, True), "ecod": (False, True, False, False), "ecod_rate": (True, True)}
    _write(root / "config.json", cfg)
    for arm, accepted in mixed.items():
        rate = arm.startswith("ecod_rate")
        weight = .1 if arm.startswith("ecod") else 0
        step = successes = 0
        for prefix, phase in enumerate(("train", "eval"), start=1):
            ids = cfg[f"{phase}_ids"]
            for i in range(len(accepted) if phase == "train" else len(ids)):
                init = ids[i % len(ids)]
                seed = int(np.random.SeedSequence([37, prefix, i]).generate_state(1)[0])
                if phase == "train":
                    ys = (1, 0) if accepted[i] else (1, 1)
                elif arm.startswith("binary"):
                    ys = (i < 4, i < 4)
                else:
                    # The mixed rate arm gains exactly one slot at every start vs raw.
                    # Reverse this relationship for the all-group rule.
                    ys = (rate != arm.endswith("_all"), i >= 4)
                eps = []
                for slot, y in enumerate(ys):
                    area, span = 6. + slot * 3, 3.
                    rarity = area / span if rate else area
                    quality = 1. / (1. + rarity)
                    ep = dict(rollout=slot, rng_slot=slot, group_seed=seed, init_state_id=init, success=y,
                              quality=quality, reward=y + weight * quality, area=area, duration_s=span + .15)
                    if rate:
                        ep.update(scored_duration_s=span, rarity_per_second=rarity)
                    if dynamic:
                        ep.update(suite="libero_spatial", task_id=task_index)
                    if arm != "binary":  # An older arm can lack hashes.
                        ep["init_state_sha256"] = f"{init:064x}"
                    eps.append(ep)
                folder = root / arm / phase / f"group{i:03}"
                group = dict(task=f"libero_spatial:{task_index}", phase=phase, arm=arm, group_index=i, init_id=init,
                             seed=seed, policy_step=step, scale=1., lamb=weight, episodes=eps[::-1] if rate else eps)
                if rate:
                    group["rarity_measure"] = "per_second"
                if dynamic:
                    group["metric_profile"] = cfg["metric_profile"]
                _write(folder / "group.json", group)
                if phase == "train":
                    reason = None
                    if not accepted[i]:
                        if not arm.endswith("_all"):
                            reason = "homogeneous_outcome"
                        elif arm == "binary_all":
                            reason = "constant_reward"
                    epochs = [] if reason else [{}, {}]
                    step += len(epochs)
                    _write(folder / "update.json", dict(skipped=reason, epochs=epochs, policy_step=step))
                else:
                    successes += sum(ys)
        result = dict(held_out_episodes=16, held_out_successes=successes, optimizer_steps=step,
                      train_rollouts=len(accepted)*cfg["group_size"])
        if dynamic:
            result.update(mixed_group_target=2, accepted_mixed_groups=sum(accepted), target_reached=sum(accepted) == 2)
        _write(root / arm / "result.json", result)
    return root


def test_cli_publishes_matched_endpoints_and_paired_start_intervals(pilot):
    report.main([str(pilot)])
    output = pilot / "analysis_per_second"
    assert {p.name for p in output.iterdir()} == {"summary.json", "heldout_success.png"}
    assert (output / "heldout_success.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    s = json.loads((output / "summary.json").read_text())
    assert s["n_starts"] == 8 and s["group_size"] == 2
    assert s["metric_profile"] == "full"  # Legacy runs used all available metric streams.
    assert [r["init_id"] for r in s["starts"]] == list(range(20, 28))
    assert s["starts"][0]["outcomes_by_arm"]["ecod_rate"] == [1, 0]
    assert s["starts"][0]["init_state_sha256"] == f"{20:064x}"
    assert set(s["arms"]) == {"binary", "ecod", "ecod_rate", "binary_all", "ecod_all", "ecod_rate_all"}
    assert all(v["train_rollouts"] == 4 and v["held_out_episodes"] == 16 for v in s["arms"].values())
    for name in ("ecod_rate", "ecod_rate_all"):
        assert s["arms"][name]["verified_training_bonuses"] == 4
        assert s["arms"][name]["optimizer_steps"] == (4 if name.endswith("_all") else 2)
    assert s["arms"]["ecod_rate"]["held_out_successes"] == 12
    assert s["arms"]["ecod_rate"]["mean"] == .75
    for rule, gain in (("mixed", .5), ("all", -.5)):
        contrast = s["contrasts"][rule]["rate_minus_raw"]
        assert contrast["start_deltas"] == [gain] * 8
        assert contrast["start_bootstrap_95"] == [gain, gain]
        assert contrast["mean"] == gain
    paired = s["contrasts"]["mixed"]["rate_minus_binary"]
    assert paired["start_deltas"] == [-.5] * 4 + [1.] * 4
    assert paired["mean"] == .25 and paired["start_bootstrap_95"] == [-.3125, .8125]
    assert s["contrasts"]["all"]["rate_minus_binary"]["mean"] == -.25
    assert s["contrasts"]["all"]["raw_minus_binary"]["mean"] == .25


def test_mixed_cli_compares_only_this_task_and_records_actual_stops(dynamic):
    # A second task can reuse the same start IDs without entering this comparison.
    other = _pilot(dynamic.parent / "other-task", task_index=3, dynamic=True)
    report.main([str(dynamic), "--mixed-only"])
    output = dynamic / "analysis_per_second"
    s = json.loads((output / "summary.json").read_text())
    assert (output / "heldout_success.png").stat().st_size > 0
    assert not (other / "analysis_per_second").exists()
    assert s["task"] == "libero_spatial:6" and s["metric_profile"] == "reduced"
    assert set(s["contrasts"]) == {"mixed"} and set(s["arms"]) == {"binary", "ecod", "ecod_rate"}
    assert s["train_group_cap"] == 4
    for name, attempts, accepted, reached in [("binary", 3, 2, True), ("ecod", 4, 1, False), ("ecod_rate", 2, 2, True)]:
        arm = s["arms"][name]
        assert arm["attempted_train_groups"] == attempts and arm["train_rollouts"] == 2 * attempts
        assert arm["accepted_mixed_groups"] == accepted and arm["mixed_group_target"] == 2
        assert arm["target_reached"] is reached and arm["optimizer_steps"] == 2 * accepted
        assert arm["stop_reason"] == ("target_reached" if reached else "attempt_cap")
        assert arm["verified_episode_task_ids"] == arm["train_rollouts"] + 16
    assert s["arms"]["ecod_rate"]["verified_training_bonuses"] == 4
    raw = s["contrasts"]["mixed"]["raw_minus_binary"]
    assert raw["arms"] == ["ecod", "binary"] and raw["mean"] == -.25
    assert raw["start_deltas"] == [-1.] * 4 + [.5] * 4
    assert report._compare(other, mixed_only=True)["task"] == "libero_spatial:3"


def test_plot_identifies_profile_arms_and_unequal_budgets(dynamic):
    svg = dynamic / "plot.svg"
    report._figure(svg, report._compare(dynamic, mixed_only=True))
    text = svg.read_text()
    for label in ("metric profile: reduced", "Area − binary", "Binary: 6 rollouts, 4 optimizer steps, 2/2 mixed (met)",
                  "Area: 8 rollouts, 2 optimizer steps, 1/2 mixed (cap)",
                  "Rate: 4 rollouts, 4 optimizer steps, 2/2 mixed (met)"):
        assert label in text


@pytest.mark.parametrize("filename,keys,value,error", [
    ("config.json", ("mixed_group_target",), True, "invalid mixed_group_target"),
    ("config.json", ("mixed_group_target",), 5, "mixed_group_target exceeds"),
    ("config.json", ("metric_profile",), 42, "invalid metric_profile"),
    ("binary/eval/group000/group.json", ("metric_profile",), "full", "metric_profile"),
    ("ecod_rate/train/group000/group.json", ("metric_profile",), None, "metric_profile"),
    ("binary/train/group001/group.json", ("episodes", 1, "task_id"), 0, "task_id"),
    ("ecod_rate/eval/group002/group.json", ("episodes", 0, "task_id"), 3, "task_id"),
    ("ecod/eval/group002/group.json", ("episodes", 1, "suite"), "libero_goal", "simulator suite"),
    ("binary/result.json", ("train_rollouts",), 5, "rollout budget"),
    ("binary/result.json", ("train_rollouts",), 10, "rollout budget"),
    ("binary/result.json", ("mixed_group_target",), 1, "mixed_group_target"),
    ("ecod/result.json", ("accepted_mixed_groups",), 2, "accepted_mixed_groups"),
    ("ecod_rate/result.json", ("target_reached",), False, "target_reached"),
    ("ecod/result.json", ("target_reached",), None, "target_reached"),
])
def test_dynamic_invalid_manifest(dynamic, filename, keys, value, error):
    _check_invalid(dynamic, filename, keys, value, error, mixed_only=True)


def test_dynamic_stop_requires_cap_or_first_target(dynamic):
    # The last attempt was homogeneous, so removing it doesn't change optimizer
    # steps or eval. Only checking the stop reason can catch this shortened run.
    folder = dynamic / "ecod/train/group003"
    folder.rename(folder.with_name("unused"))
    _check_invalid(dynamic, "ecod/result.json", ("train_rollouts",), 6, "before target or attempt cap", mixed_only=True)


def test_dynamic_rejects_later_attempts_and_gaps(dynamic):
    path = dynamic / "ecod_rate/train/group002"
    path.mkdir()
    with pytest.raises(ValueError, match="unexpected group directories"):
        report.analyze(dynamic, mixed_only=True)
    _check_invalid(dynamic, "ecod_rate/result.json", ("train_rollouts",), 6, "after reaching", mixed_only=True)
    path.rename(path.with_name("group003"))
    with pytest.raises(ValueError, match="unexpected group directories"):
        report.analyze(dynamic, mixed_only=True)


def test_report_respects_configured_start_count_and_single_start_uncertainty():
    schedules = report._schedules(dict(cal_ids=[40], train_ids=[0], eval_ids=[20, 22],
                                       seed=37, train_groups=3), "config")
    assert [s for s, _ in schedules["eval"]] == [20, 22]
    assert report._estimate(np.array([.5]), np.zeros((10, 1), dtype=int))["start_bootstrap_95"] is None


def test_rank_report_verifies_outcome_ranking_and_matched_difference(dynamic):
    import shutil
    rank_dir = dynamic / "ecod_rate_rank"
    shutil.copytree(dynamic / "ecod_rate", rank_dir)
    for path in rank_dir.glob("*/*/group.json"):
        g = json.loads(path.read_text())
        g.update(arm="ecod_rate_rank", lamb=.2, bonus_mode="rank", rank_step=.1)
        for e in g["episodes"]:
            others = [x["rarity_per_second"] for x in g["episodes"] if x["success"] == e["success"]]
            i = sorted(set(others), reverse=True).index(e["rarity_per_second"]) + 1
            e.update(rank_in_outcome=i, quality=i / 2, reward=e["success"] + .1*i)
        _write(path, g)
    out = report.analyze(dynamic, include_rank=True)
    assert out["contrasts"]["mixed"]["rank_minus_rate"]["mean"] == 0
    assert (dynamic / "analysis_rank/heldout_success.png").is_file()
    path = rank_dir / "eval/group000/group.json"
    g = json.loads(path.read_text())
    g["episodes"][0]["rank_in_outcome"] += 1
    _write(path, g)
    with pytest.raises(ValueError, match="within-outcome rank"):
        report._compare(dynamic, include_rank=True)


@pytest.mark.parametrize("filename,keys,value,error", [
    ("config.json", ("eval_ids",), [20, 21], "unexpected group directories"),
    ("config.json", ("cal_ids",), [20], "overlapping splits"),
    ("ecod_rate/result.json", ("held_out_successes",), 11, "held-out totals"),
    ("binary/result.json", ("held_out_episodes",), 15, "held-out totals"),
    ("ecod/result.json", ("train_rollouts",), 6, "rollout budget"),
    ("ecod_all/eval/group001/group.json", ("policy_step",), 2, "policy_step"),
    ("binary/eval/group000/group.json", ("episodes",), [], "incomplete"),
    ("ecod/eval/group000/group.json", ("episodes", 1, "success"), .7, "binary simulator"),
    ("ecod/eval/group000/group.json", ("episodes", 0, "init_state_sha256"), "bad", "hash mismatch"),
    ("ecod/eval/group000/group.json", ("episodes", 0, "group_seed"), 1234, "episode seed"),
    ("ecod_all/eval/group004/group.json", ("seed",), 1234, "expected seed"),
    ("binary/eval/group006/group.json", ("init_id",), 88, "expected init_id"),
    ("ecod_rate/eval/group001/group.json", ("episodes", 0, "rng_slot"), 0, "slot"),
    ("ecod_rate/eval/group001/group.json", ("rarity_measure",), "area", "rarity_measure"),
    ("ecod_rate_all/train/group000/group.json", ("rarity_measure",), None, "rarity_measure"),
    ("ecod_rate/train/group000/group.json", ("episodes", 0, "quality"), 1/10, "quality disagrees"),
    ("ecod_rate/train/group001/group.json", ("episodes", 0, "scored_duration_s"), 0, "scored_duration_s"),
    ("ecod_rate_all/train/group000/group.json", ("episodes", 0, "rarity_per_second"), 9, "rarity_per_second"),
    ("ecod_rate_all/train/group001/group.json", ("episodes", 0, "reward"), 1., "reward disagrees"),
    ("ecod_rate/train/group000/update.json", ("skipped",), None, "group update"),
    ("binary/train/group001/update.json", ("policy_step",), 0, "optimizer step history"),
])
def test_invalid_manifests_do_not_publish(pilot, filename, keys, value, error):
    _check_invalid(pilot, filename, keys, value, error)


def _check_invalid(root, filename, keys, value, error, **options):
    path = root / filename
    data = json.loads(path.read_text())
    item = data
    for key in keys[:-1]:
        item = item[key]
    item[keys[-1]] = value
    _write(path, data)
    with pytest.raises(ValueError, match=error):
        report.analyze(root, **options)
    assert not (root / "analysis_per_second").exists()


@pytest.mark.parametrize("relative", ["ecod_rate_all/result.json", "ecod_rate_all/eval/group007/group.json"])
def test_cli_rejects_partial_final_arm(pilot, relative, capsys):
    (pilot / relative).unlink()
    with pytest.raises(SystemExit) as exc:
        report.main([str(pilot)])
    assert exc.value.code != 0 and relative in capsys.readouterr().err
    assert not (pilot / "analysis_per_second").exists()
