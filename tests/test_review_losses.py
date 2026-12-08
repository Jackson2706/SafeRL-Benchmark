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


@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_focops_lagrangian_advantage(categorical, normalize):
    from types import SimpleNamespace

    from saferl.algorithms.on_policy.first_order import CategoricalFOCOPS, FOCOPS, FOCOPSConfig

    learner = CategoricalFOCOPS() if categorical else FOCOPS()
    learner.config = FOCOPSConfig(temperature=2, normalize_lagrangian=normalize)
    learner.multiplier = SimpleNamespace(value=2)
    policy = (
        torch.distributions.Categorical(logits=torch.zeros((2, 2)))
        if categorical
        else torch.distributions.Normal(torch.zeros((2, 1)), torch.ones((2, 1)))
    )
    result = learner.policy_loss(
        policy,
        torch.tensor([1.0, 0.5]),
        torch.tensor([4.0, 5.0]),
        torch.tensor([1.0, 1.0]),
        policy,
        torch.arange(2),
    )
    torch.testing.assert_close(result, torch.tensor([-1.0, -0.75]) / (3 if normalize else 1))


@pytest.mark.parametrize("consistent", [False, True])
def test_focops_epoch_stop_matches_new_to_old_kl(consistent):
    from saferl.algorithms.on_policy.first_order import FOCOPS, FOCOPSConfig

    learner = FOCOPS()
    learner.config = FOCOPSConfig(target_kl=0.5, consistent_kl_direction=consistent)
    learner.encoder = lambda observation: observation
    learner.distribution = lambda _: torch.distributions.Normal(torch.zeros(1), torch.full((1,), 2))
    old = torch.distributions.Normal(torch.zeros(1), torch.ones(1))
    # KL(new||old) = 1.5 - log(2) > 0.5, KL(old||new) = log(2) - 0.375 < 0.5.
    assert learner.stop_policy_update(None, old) is consistent


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("categorical", [False, True])
def test_sac_lagrangian_actor_entropy_scaling(scale, categorical):
    from types import SimpleNamespace
    from math import log

    from saferl.algorithms.off_policy.sac import CategoricalSACLagrangian, SACLagrangian

    learner = CategoricalSACLagrangian() if categorical else SACLagrangian()
    learner.config = learner.replay_config(scale_entropy_with_multiplier=scale)
    learner.multiplier = SimpleNamespace(value=2)
    reward = torch.tensor([[3.0, 1.0]])
    cost = torch.tensor([[0.0, 1.0]])
    if categorical:
        actual = learner.actor_loss(torch.zeros_like(reward), reward, cost, 0.6)
        entropy_term = -0.6 * log(2)
    else:
        actual = learner.constrained_actor_loss(torch.full_like(reward, -0.5), reward, cost, 0.6)
        entropy_term = -0.3
    expected = -1 / 3 + entropy_term / (3 if scale else 1)
    assert actual.item() == pytest.approx(expected)
