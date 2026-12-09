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


def test_cost_surrogate_factor_conventions():
    from saferl.components.trust_region import cost_surrogate_factor

    assert cost_surrogate_factor("paper", 0.99) == pytest.approx(100.0)
    assert cost_surrogate_factor("omnisafe", 0.99) == 1.0
    with pytest.raises(ValueError):
        cost_surrogate_factor("paper", 1.0)
    with pytest.raises(ValueError):
        cost_surrogate_factor("other", 0.99)


@pytest.mark.parametrize("mode,expected", [("paper", 0.1 * 4.0), ("omnisafe", 4.0)])
def test_p3o_excess_uses_discounted_occupancy_scale(mode, expected):
    from types import SimpleNamespace

    learner = P3O()
    learner.config = P3OConfig(cost_gamma=0.9, cost_limit=1.0, cost_surrogate_scale=mode)
    learner.build_multiplier()
    transitions = [SimpleNamespace(episode_cost=5.0), SimpleNamespace(episode_cost=None)]
    # P3O Eq. 7: the excess enters as (1 - gamma)(J_C - d) next to the per-step surrogate.
    assert learner.prepare_policy_update(None, transitions) == pytest.approx(expected)


@pytest.mark.parametrize("mode,factor", [("paper", 10.0), ("omnisafe", 1.0)])
def test_cpo_cost_surrogate_is_in_episode_units(mode, factor):
    from saferl.algorithms.on_policy.second_order import CPO
    from saferl.environments.gridworld import GridWorld

    model = CPO()
    model.setup(
        GridWorld(continuous=True, horizon=3).get_spec(),
        {"hidden": [8, 8], "cost_gamma": 0.9, "cost_surrogate_scale": mode},
    )
    observations = model.observations.batch([GridWorld(continuous=True).reset(seed=0)] * 2)
    with torch.no_grad():
        old = model.distribution(model.encoder(observations))
        latent = old.sample()
        old_log_prob = old.log_prob(latent).sum(-1) * 0  # ratio = exp(log_prob) != 1
    cost = torch.tensor([1.0, 2.0])
    _, scaled, _ = model._surrogates(observations, old, latent, old_log_prob, cost * 0, cost)
    from saferl.components.networks import squashed_log_prob

    ratio = squashed_log_prob(old, latent).exp()
    # CPO Eq. 10: J_C + E[ratio * A_C] / (1 - gamma) <= d, so the surrogate is in J_C units.
    torch.testing.assert_close(scaled, factor * ((ratio - 1) * cost).mean())
