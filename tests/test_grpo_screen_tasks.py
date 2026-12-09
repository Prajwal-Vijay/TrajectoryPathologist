import pytest

from pathologist.grpo.experiment import write_json
from pathologist.grpo.screen_tasks import ANCHOR, CANDIDATES, STARTS, _validate, select


def test_select_two_closest_to_drawer_without_using_training_or_eval_data(tmp_path):
    for task in (ANCHOR, *CANDIDATES):
        successes = {3: 7, 7: 7, 8: 8}.get(task, 12)
        eps = [dict(init_state_id=init, success=i < successes, init_state_sha256=f"s{init}",
                    task_id=task, suite="libero_spatial") for i, init in enumerate(STARTS)]
        write_json(tmp_path / f"spatial_{task}/result.json", dict(task_index=task, task="bowl",
                   successes=successes, rollouts=12, episodes=eps))
    result = select(tmp_path)
    assert result["task_indices"] == [ANCHOR, 3, 7]
    assert result["total_screening_rollouts"] == 96
    assert not set(STARTS).intersection(range(32))


def test_wrong_state_slot_cannot_supply_a_selection_outcome():
    with pytest.raises(ValueError, match="screening slot"):
        _validate([dict(init_state_id=33, success=0, init_state_sha256="hash", task_id=3,
                        suite="libero_spatial")], 3, [32])
