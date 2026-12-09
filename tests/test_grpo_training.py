import numpy as np
import pytest

torch = pytest.importorskip("torch")
from pathologist.grpo.training import Replay, group_advantages, update_group


def test_filter_is_outcome_based_and_all_groups_have_separate_semantics():
    assert group_advantages([.02, .08], [0, 0], mixed_only=True)[1] == "homogeneous_outcome"
    assert group_advantages([1, 1], [1, 1], mixed_only=False)[1] == "constant_reward"
    a, _ = group_advantages([.02, .08], [0, 0], mixed_only=False)
    np.testing.assert_allclose(a, [-1, 1], rtol=1e-5)
    a, _ = group_advantages([.1, 1.01, .01], [0, 1, 0], mixed_only=True)
    assert a[1] > a[0] > a[2]


def test_clipped_grpo_updates_an_actual_policy_and_fixes_behavior_logprobs():
    logits = torch.nn.Parameter(torch.zeros(2))
    optim = torch.optim.SGD([logits], lr=0.1)

    def logp(frames, tokens):
        return torch.log_softmax(logits, dim=-1)[torch.as_tensor(tokens)]

    def replay(token, n):
        return Replay([np.zeros(1)] * n, np.full((n, 2), token), np.full((n, 2), -np.log(2), np.float32))

    data = [replay(0, 20), replay(1, 2)]
    hist = update_group(data, [-1, 1], logp, optim, rng=np.random.default_rng(42),
                        batch_size=3, steps_per_episode=4, epochs=2)
    assert logits[1] > logits[0]
    assert hist[0]["sampled_actions"] == 8
    assert hist[0]["abs_log_ratio"] < 1e-6
    assert hist[1]["abs_log_ratio"] > 0
    assert all(x["grad_norm"] > 0 for x in hist)
