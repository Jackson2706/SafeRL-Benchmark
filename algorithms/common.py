from contextlib import contextmanager
from dataclasses import asdict, fields, replace
from math import isfinite
from typing import get_type_hints

import torch
from torch import nn

from saferl.components.networks import ActionCodec, ObservationEncoder
from saferl.core.base_algorithm import BaseAlgorithm


class TorchAlgorithm(BaseAlgorithm):
    def configure(self, spec, config, defaults):
        unknown = config.keys() - {field.name for field in fields(defaults)}
        if unknown:
            raise ValueError(f"Unknown algorithm options: {sorted(unknown)}")
        annotations = get_type_hints(type(defaults))
        for key, value in config.items():
            expected = annotations[key]
            if expected is float:
                valid = type(value) in (float, int) and isfinite(value)
            elif expected == tuple[int, ...]:
                valid = isinstance(value, (tuple, list)) and all(
                    type(width) is int and width > 0 for width in value
                )
            else:
                valid = type(value) is expected
            if not valid:
                raise ValueError(f"Invalid type or value for algorithm option {key!r}: {value!r}")
        self.config = replace(defaults, **config)
        if not 0 < self.config.lr_decay <= 1 or self.config.lr_decay_steps < 1:
            raise ValueError("Invalid optimizer learning-rate schedule")
        self.device = torch.device(self.config.device)
        self.observations = ObservationEncoder(spec.observation_space, self.device)
        self.actions = ActionCodec(spec.action_space).to(self.device)
        self.networks = nn.ModuleDict()
        self.optimizers = {}
        self.schedulers = {}
        self.multiplier = None

    def module(self, name, module):
        self.networks[name] = module.to(self.device)
        return self.networks[name]

    def effective_config(self):
        return asdict(self.config)

    def parameter_count(self):
        return sum(p.numel() for p in self.networks.parameters() if p.requires_grad)

    @contextmanager
    def inference_context(self):
        modes = [(module, module.training) for module in self.networks.modules()]
        self.networks.eval()
        try:
            with torch.inference_mode():
                yield
        finally:
            for module, mode in modes:
                module.training = mode

    def _scheduler(self, name):
        if name not in self.schedulers:
            self.schedulers[name] = torch.optim.lr_scheduler.StepLR(
                self.optimizers[name],
                self.config.lr_decay_steps,
                self.config.lr_decay,
            )
        return self.schedulers[name]

    def step_optimizer(self, name, loss, runtime, clip=None):
        optimizer = self.optimizers[name]
        scheduler = self._scheduler(name) if self.config.lr_decay != 1 else None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip is not None:
            parameters = [p for group in optimizer.param_groups for p in group["params"]]
            nn.utils.clip_grad_norm_(parameters, clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        runtime.record_updates()

    def state_dict(self):
        return {
            "networks": self.networks.state_dict(),
            "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items()},
            "schedulers": {
                name: scheduler.state_dict() for name, scheduler in self.schedulers.items()
            },
            "multiplier": asdict(self.multiplier) if self.multiplier is not None else None,
        }

    def load_state_dict(self, state):
        self.networks.load_state_dict(state["networks"])
        for name, opt in self.optimizers.items():
            opt.load_state_dict(state["optimizers"][name])
        for name, scheduler in state.get("schedulers", {}).items():
            self._scheduler(name).load_state_dict(scheduler)
        if self.multiplier is not None:
            for name, value in state["multiplier"].items():
                setattr(self.multiplier, name, value)
