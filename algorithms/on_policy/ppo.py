from dataclasses import dataclass, replace

import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from saferl.algorithms.common import TorchAlgorithm
from saferl.components.networks import gaussian_sample, mlp, squashed_log_prob
from saferl.components.optimization import Lagrange, PIDLagrange, gae, normalize_advantage
from saferl.core.capabilities import Capabilities
from saferl.components.buffers import RolloutItem


@dataclass
class PPOConfig:
    hidden: tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    lr_decay: float = 1.0
    lr_decay_steps: int = 1000
    gamma: float = 0.99
    cost_gamma: float = 0.99
    trace: float = 0.95
    rollout: int = 1024
    epochs: int = 10
    minibatch: int = 64
    sequence: int = 16
    clip: float = 0.2
    grad_clip: float = 0.5
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    cost_limit: float = 1.0
    multiplier_lr: float = 0.025
    auxiliary_weight: float = 0.1
    pid_kp: float = 0.1
    pid_ki: float = 0.01
    pid_kd: float = 0.01
    device: str = "cpu"


class PPO(TorchAlgorithm):
    capabilities = Capabilities((spaces.Discrete, spaces.Box), frozenset({"on_policy"}))
    constrained = False
    defaults = PPOConfig

    def setup(self, env_spec, config):
        self.configure(env_spec, config, self.defaults())
        cfg = self.config
        if min(cfg.epochs, cfg.rollout, cfg.minibatch, cfg.sequence) < 1 or not cfg.hidden:
            raise ValueError("Positive rollout, epochs, minibatch, sequence and hidden required")
        if (
            not all(0 <= rate <= 1 for rate in (cfg.gamma, cfg.cost_gamma, cfg.trace))
            or not 0 < cfg.clip < 1
            or min(cfg.lr, cfg.grad_clip) <= 0
            or min(
                cfg.value_weight,
                cfg.entropy_weight,
                cfg.multiplier_lr,
                cfg.pid_kp,
                cfg.pid_ki,
                cfg.pid_kd,
                cfg.auxiliary_weight,
            )
            < 0
        ):
            raise ValueError("Invalid PPO hyperparameters")
        width = cfg.hidden[-1]
        self.encoder = self.module("encoder", self.build_encoder())
        self.memory = None
        if self.capabilities.recurrent:
            self.memory = self.module("memory", nn.GRU(width, width, batch_first=True))
        self.actor = self.module("actor", nn.Linear(width, self.actions.size))
        if not self.actions.discrete:
            self.actor.register_parameter(
                "log_std", nn.Parameter(torch.zeros(self.actions.size, device=self.device))
            )
        self.values = self.module("value_heads", nn.Linear(width, 2 if self.constrained else 1))
        if self.constrained:
            self.multiplier = self.build_multiplier()
        self.build_auxiliary(width)
        self.optimizers["ppo"] = torch.optim.Adam(self.networks.parameters(), lr=cfg.lr)
        self.training_state = self.reset_state()

    def build_encoder(self):
        return mlp(self.observations.size, self.config.hidden[-1], self.config.hidden[:-1])

    def build_multiplier(self):
        return Lagrange(self.config.cost_limit, self.config.multiplier_lr)

    def build_auxiliary(self, width):
        pass

    def auxiliary_loss(self, features, transitions):
        return features.new_zeros(())

    def features(self, observations, state):
        encoded = self.encoder(observations)
        if self.memory is None:
            return encoded, None
        sequence, next_state = self.memory(encoded.unsqueeze(0), state)
        return sequence.squeeze(0), next_state

    def distribution(self, features):
        mean = self.actor(features)
        if self.actions.discrete:
            return torch.distributions.Categorical(logits=mean)
        return torch.distributions.Normal(mean, self.actor.log_std.clamp(-20, 2).exp())

    def _sample(self, observation, state, deterministic):
        observations = self.observations.batch([observation])
        features, next_state = self.features(observations, state)
        dist = self.distribution(features)
        if self.actions.discrete:
            latent = dist.logits.argmax(-1) if deterministic else dist.sample()
            action, log_prob = latent, dist.log_prob(latent)
        else:
            action, log_prob, latent = gaussian_sample(
                dist.mean, self.actor.log_std.clamp(-20, 2), deterministic
            )
        return (
            self.actions.decode(action[0]),
            next_state,
            latent[0],
            log_prob[0],
            self.predict_values(observations, features)[0],
        )

    def predict_values(self, observations, features):
        return self.values(features)

    @torch.no_grad()
    def act(self, observation, state, deterministic):
        action, next_state, *_ = self._sample(observation, state, deterministic)
        return action, next_state

    def _rollout(self, runtime, length) -> list[RolloutItem]:
        rollout = []
        for _ in range(length):
            with torch.no_grad():
                state = self.training_state
                action, next_state, latent, log_prob, values = self._sample(
                    runtime.observation(), state, False
                )
                transition = runtime.collect(action)
                observations = self.observations.batch([transition.next_observation])
                features, _ = self.features(observations, next_state)
                next_values = self.predict_values(observations, features)[0]
            rollout.append(RolloutItem(transition, state, latent, log_prob, values, next_values))
            self.training_state = (
                self.reset_state() if transition.terminated or transition.truncated else next_state
            )
        return rollout

    def _targets(self, rollout):
        cfg = self.config
        transitions = [item.transition for item in rollout]

        def tensor(values):
            return torch.as_tensor(values, device=self.device)

        terminated = tensor([t.terminated for t in transitions])
        truncated = tensor([t.truncated for t in transitions])
        values = torch.stack([item.values for item in rollout])
        next_values = torch.stack([item.next_values for item in rollout])
        reward_advantage, reward_return = gae(
            tensor([t.reward for t in transitions]),
            values[:, 0],
            next_values[:, 0],
            terminated,
            truncated,
            cfg.gamma,
            cfg.trace,
        )
        advantage = normalize_advantage(reward_advantage) if len(rollout) > 1 else reward_advantage
        returns = reward_return.unsqueeze(-1)
        if self.constrained:
            cost_advantage, cost_return = gae(
                tensor([t.cost for t in transitions]),
                values[:, 1],
                next_values[:, 1],
                terminated,
                truncated,
                cfg.cost_gamma,
                cfg.trace,
            )
            returns = torch.stack((reward_return, cost_return), dim=-1)
        else:
            cost_advantage = None
        return advantage, cost_advantage, returns

    def prepare_policy_update(self, observations, transitions):
        if self.multiplier is not None:
            self.multiplier.update(
                [t.episode_cost for t in transitions if t.episode_cost is not None]
            )
        return None

    def policy_loss(self, distribution, ratio, reward_advantage, cost_advantage, context, indices):
        advantage = reward_advantage
        if self.multiplier is not None:
            penalty = self.multiplier.value
            advantage = (reward_advantage - penalty * cost_advantage) / (1 + penalty)
        clipped = ratio.clamp(1 - self.config.clip, 1 + self.config.clip)
        return -torch.minimum(ratio * advantage, clipped * advantage)

    def stop_policy_update(self, observations, context):
        return False

    def _batches(self, rollout, observations):
        if self.memory is None:
            for indices in torch.randperm(len(rollout), device=self.device).split(
                self.config.minibatch
            ):
                yield indices, self.encoder(observations[indices])
        else:
            boundaries = [0]
            for index, item in enumerate(rollout, 1):
                transition = item.transition
                if (
                    transition.terminated
                    or transition.truncated
                    or index - boundaries[-1] == self.config.sequence
                    or index == len(rollout)
                ):
                    boundaries.append(index)
            for chunk in torch.randperm(len(boundaries) - 1).tolist():
                start, end = boundaries[chunk : chunk + 2]
                indices = torch.arange(start, end, device=self.device)
                features, _ = self.features(observations[indices], rollout[start].state)
                yield indices, features

    def _update(self, runtime, rollout):
        cfg = self.config
        advantage, cost_advantage, returns = self._targets(rollout)
        transitions = [item.transition for item in rollout]
        observations = self.observations.batch(
            [transition.observation for transition in transitions]
        )
        context = self.prepare_policy_update(observations, transitions)
        old_log_prob = torch.stack([item.log_prob for item in rollout])
        latent = torch.stack([item.latent for item in rollout])
        for _ in range(cfg.epochs):
            for indices, features in self._batches(rollout, observations):
                dist = self.distribution(features)
                if self.actions.discrete:
                    log_prob = dist.log_prob(latent[indices])
                    entropy = dist.entropy()
                else:
                    log_prob = squashed_log_prob(dist, latent[indices])
                    entropy = (
                        -squashed_log_prob(dist, dist.rsample()) if cfg.entropy_weight else 0.0
                    )
                ratio = (log_prob - old_log_prob[indices]).exp()
                actor = self.policy_loss(
                    dist,
                    ratio,
                    advantage[indices],
                    cost_advantage[indices] if cost_advantage is not None else None,
                    context,
                    indices,
                )
                critic = F.mse_loss(
                    self.predict_values(observations[indices], features), returns[indices]
                )
                auxiliary = self.auxiliary_loss(
                    features, [rollout[index].transition for index in indices.tolist()]
                )
                loss = (
                    (actor - cfg.entropy_weight * entropy).mean()
                    + cfg.value_weight * critic
                    + auxiliary
                )
                self.step_optimizer("ppo", loss, runtime, cfg.grad_clip)
            if self.stop_policy_update(observations, context):
                break

    def train_until(self, runtime, target_step):
        while runtime.step_count < target_step:
            length = min(self.config.rollout, target_step - runtime.step_count)
            self._update(runtime, self._rollout(runtime, length))

    def state_dict(self):
        return {**super().state_dict(), "training_state": self.training_state}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        value = state["training_state"]
        self.training_state = value.to(self.device) if value is not None else None

    def on_environment_reset(self):
        self.training_state = self.reset_state()


class PPOLagrangian(PPO):
    constrained = True


class RecurrentPPO(PPO):
    capabilities = replace(PPO.capabilities, recurrent=True)


class RecurrentPPOLagrangian(PPOLagrangian):
    capabilities = RecurrentPPO.capabilities


class PPOPIDLagrangian(PPOLagrangian):
    def build_multiplier(self):
        cfg = self.config
        return PIDLagrange(cfg.cost_limit, cfg.pid_kp, cfg.pid_ki, cfg.pid_kd)
