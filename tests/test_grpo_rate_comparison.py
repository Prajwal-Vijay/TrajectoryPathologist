import json

import numpy as np
import pytest

from pathologist.grpo import rate_comparison as report


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def pilot(tmp_path):
    cfg = dict(task_index=0, seed=37, eval_ids=list(range(20, 28)), cal_ids=[40], train_ids=[0, 1],
               train_groups=2, group_size=2, epochs=2, bonus_weight=.1)
    _write(tmp_path / "config.json", cfg)
    for arm in ("binary", "ecod", "ecod_rate", "binary_all", "ecod_all", "ecod_rate_all"):
        rate = arm.startswith("ecod_rate")
        weight = .1 if arm.startswith("ecod") else 0
        step = successes = 0
        for prefix, phase in enumerate(("train", "eval"), start=1):
            for i, init in enumerate(cfg[f"{phase}_ids"]):
                seed = int(np.random.SeedSequence([37, prefix, i]).generate_state(1)[0])
                if phase == "train":
                    ys = (1, 1) if i == 0 else (1, 0)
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
                    if arm != "binary":  # An older arm can lack hashes.
                        ep["init_state_sha256"] = f"{init:064x}"
                    eps.append(ep)
                folder = tmp_path / arm / phase / f"group{i:03}"
                group = dict(task="libero_spatial:0", phase=phase, arm=arm, group_index=i, init_id=init,
                             seed=seed, policy_step=step, scale=1., lamb=weight, episodes=eps[::-1] if rate else eps)
                if rate:
                    group["rarity_measure"] = "per_second"
                _write(folder / "group.json", group)
                if phase == "train":
                    reason = None
                    if i == 0:
                        if not arm.endswith("_all"):
                            reason = "homogeneous_outcome"
                        elif arm == "binary_all":
                            reason = "constant_reward"
                    epochs = [] if reason else [{}, {}]
                    step += len(epochs)
                    _write(folder / "update.json", dict(skipped=reason, epochs=epochs, policy_step=step))
                else:
                    successes += sum(ys)
        _write(tmp_path / arm / "result.json", dict(held_out_episodes=16, held_out_successes=successes,
                                                   optimizer_steps=step, train_rollouts=4))
    return tmp_path


def test_cli_publishes_matched_endpoints_and_paired_start_intervals(pilot):
    report.main([str(pilot)])
    output = pilot / "analysis_per_second"
    assert {p.name for p in output.iterdir()} == {"summary.json", "heldout_success.png"}
    assert (output / "heldout_success.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    s = json.loads((output / "summary.json").read_text())
    assert s["n_starts"] == 8 and s["group_size"] == 2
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


def test_report_respects_configured_start_count_and_single_start_uncertainty():
    schedules = report._schedules(dict(cal_ids=[40], train_ids=[0], eval_ids=[20, 22],
                                       seed=37, train_groups=3), "config")
    assert [s for s, _ in schedules["eval"]] == [20, 22]
    assert report._estimate(np.array([.5]), np.zeros((10, 1), dtype=int))["start_bootstrap_95"] is None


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
    path = pilot / filename
    data = json.loads(path.read_text())
    item = data
    for key in keys[:-1]:
        item = item[key]
    item[keys[-1]] = value
    _write(path, data)
    with pytest.raises(ValueError, match=error):
        report.analyze(pilot)
    assert not (pilot / "analysis_per_second").exists()


@pytest.mark.parametrize("relative", ["ecod_rate_all/result.json", "ecod_rate_all/eval/group007/group.json"])
def test_cli_rejects_partial_final_arm(pilot, relative, capsys):
    (pilot / relative).unlink()
    with pytest.raises(SystemExit) as exc:
        report.main([str(pilot)])
    assert exc.value.code != 0 and relative in capsys.readouterr().err
    assert not (pilot / "analysis_per_second").exists()
