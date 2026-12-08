import pytest
import torch

from saferl.algorithms.on_policy.first_order import P3O, P3OConfig


@pytest.mark.parametrize("clip_cost", [True, False])
@pytest.mark.parametrize("early_reward", [True, False])
def test_p3o_cost_clipping_and_initial_reward_update(clip_cost, early_reward):
    learner = P3O()
    learner.config = P3OConfig(
        kappa=2,
        clip=0.2,
        clip_cost_surrogate=clip_cost,
        reward_update_before_cost_estimate=early_reward,
    )
    learner.multiplier = None
    ratio = torch.tensor([1.5, 0.5])
    reward = torch.tensor([1.0, -1.0])
    cost = torch.tensor([-2.0, 1.0])
    reward_loss = torch.tensor([-1.2, 0.8])
    torch.testing.assert_close(
        learner.policy_loss(None, ratio, reward, cost, None, None),
        reward_loss if early_reward else reward_loss * 0,
    )
    penalty = 2.4 if clip_cost else 1.5
    torch.testing.assert_close(
        learner.policy_loss(None, ratio, reward, cost, 2.0, None),
        reward_loss + penalty,
    )
