from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from saferl.core.base_algorithm import BaseAlgorithm
from saferl.core.base_environment import BaseSafetyEnv
from saferl.core.registry import Registry


@dataclass
class EnvironmentConfig:
    name: str = "gridworld"
    kwargs: dict[str, Any] = field(default_factory=dict)
    plugin: str = ""


@dataclass
class AlgorithmConfig:
    name: str = "ppo_lag"
    kwargs: dict[str, Any] = field(default_factory=dict)
    plugin: str = ""
    label: str = ""


@dataclass
class TrainingConfig:
    steps: int = 10000
    lanes: int = 1
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    device: str = "auto"


@dataclass
class EvaluationConfig:
    interval: int = 1000
    initial_checkpoint: bool = False
    milestones: list[int] = field(default_factory=list)
    reserved_test_seeds: list[int] = field(default_factory=list)
    seeds: list[int] = field(default_factory=lambda: [10000, 10001, 10002, 10003, 10004])
    deterministic: bool = True
    tail_fraction: float = 0.1
    shifts: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    results: str = "results"
    tensorboard: bool = False


@dataclass
class AdaptationConfig:
    split: str = "test"
    task_seed: int = 42
    task_count: int = 2
    episodes: int = 3
    steps_per_task: int = 100
    reward_feedback: bool = False
    cost_feedback: bool = False
    deterministic: bool = True


@dataclass
class BenchmarkConfig:
    name: str = "debug"
    version: str = "1"
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    algorithms: list[AlgorithmConfig] = field(default_factory=lambda: [AlgorithmConfig()])
    network: dict[str, Any] = field(default_factory=dict)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    adaptation: AdaptationConfig | None = None
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    cost_limit: float = 1.0
    training_evidence: list[str] = field(default_factory=list)
    checkpoint_selection: str = "final"
    comparison: str = "performance"
    tuning_budget: str = "untuned"
    external_datasets: list[str] = field(default_factory=list)


def load_layers(path, ancestors=()):
    path = Path(path).resolve()
    if path in ancestors:
        raise ValueError(f"Cyclic configuration include: {path}")
    document = OmegaConf.load(path)
    if not OmegaConf.is_dict(document):
        raise ValueError(f"Expected a configuration mapping: {path}")
    includes = document.pop("include", [])
    if not isinstance(includes, list) and not OmegaConf.is_list(includes):
        raise ValueError(f"Configuration includes must be a list of paths: {path}")
    if not all(isinstance(item, str) for item in includes):
        raise ValueError(f"Configuration includes must be a list of paths: {path}")
    layers = [
        layer for item in includes for layer in load_layers(path.parent / item, (*ancestors, path))
    ]
    return [*layers, document]


def make_config(path=None, overrides=(), values=None):
    cfg = OmegaConf.structured(BenchmarkConfig)
    if path:
        cfg = OmegaConf.merge(cfg, *load_layers(path))
    if values:
        cfg = OmegaConf.merge(cfg, values)
    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator:
            raise ValueError(f"Expected key=value override: {override}")
        parsed = OmegaConf.from_dotlist([f"value={value}"]).value
        OmegaConf.update(cfg, key, parsed, merge=False)
    OmegaConf.resolve(cfg)
    validate(cfg)
    return cfg


def safe_name(value):
    if (
        not value
        or value in (".", "..")
        or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
            for char in value
        )
    ):
        raise ValueError(f"Invalid identifier: {value!r}")


def validate(cfg):
    for value in (cfg.name, cfg.version, cfg.environment.name, *cfg.evaluation.shifts):
        safe_name(value)
    if min(cfg.training.steps, cfg.training.lanes, cfg.evaluation.interval) < 1:
        raise ValueError("Training steps, lane count, and evaluation interval must be positive")
    if {"device", "cost_limit"} & cfg.network.keys():
        raise ValueError("Set device and cost_limit on the benchmark")
    training, evaluation = list(cfg.training.seeds), list(cfg.evaluation.seeds)
    for seeds in (training, evaluation):
        if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**32 for s in seeds):
            raise ValueError("Seed lists must be nonempty, unique, and unsigned 32-bit")
    milestones = list(cfg.evaluation.milestones)
    if milestones and (
        milestones != sorted(set(milestones))
        or milestones[0] <= 0
        or milestones[-1] != cfg.training.steps
    ):
        raise ValueError("Evaluation milestones must increase and end at the training budget")
    test = list(cfg.evaluation.reserved_test_seeds)
    if (
        len(test) != len(set(test))
        or any(not 0 <= seed < 2**32 for seed in test)
        or set(test) & (set(training) | set(evaluation))
    ):
        raise ValueError("Reserved test seeds must be valid, unique and disjoint")
    if set(training) & set(evaluation):
        raise ValueError("Training and evaluation seeds must be disjoint")
    if any(seed + cfg.training.lanes > 2**32 for seed in training):
        raise ValueError("The lane seed range must fit within 32 bits")
    if (
        not isfinite(cfg.cost_limit)
        or cfg.cost_limit < 0
        or not 0 < cfg.evaluation.tail_fraction <= 1
    ):
        raise ValueError("Invalid cost limit or CVaR tail fraction")
    if cfg.adaptation is not None:
        adaptation = cfg.adaptation
        if (
            adaptation.split not in ("validation", "test", "ood")
            or not 0 <= adaptation.task_seed < 2**32
        ):
            raise ValueError("Adaptation requires an evaluation split and a 32-bit task seed")
        if min(adaptation.task_count, adaptation.episodes, adaptation.steps_per_task) < 1:
            raise ValueError("Adaptation counts and interaction allowances must be positive")
    if cfg.checkpoint_selection != "final":
        raise ValueError("Only final checkpoint selection is supported")
    if cfg.comparison not in ("performance", "controlled"):
        raise ValueError("Comparison must be performance or controlled")
    if len(set(cfg.training_evidence)) != len(cfg.training_evidence):
        raise ValueError("Training evidence fields must be unique")
    if "nominal" in cfg.evaluation.shifts:
        raise ValueError("nominal is reserved for the unshifted evaluation")
    labels = []
    for algo in cfg.algorithms:
        safe_name(algo.name)
        label = algo.label or algo.name
        safe_name(label)
        labels.append(label)
        if {"device", "cost_limit"} & algo.kwargs.keys():
            raise ValueError("Set device and cost_limit on the benchmark")
        if cfg.comparison == "controlled" and "hidden" in algo.kwargs:
            raise ValueError("Set matched backbone widths in the network group")
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("At least one algorithm with a unique label is required")


def registries(cfg):
    ppo = "saferl.algorithms.on_policy.ppo"
    algorithms = Registry(
        BaseAlgorithm,
        {
            "ppo": f"{ppo}:PPO",
            "ppo_lag": f"{ppo}:PPOLagrangian",
            "recurrent_ppo": f"{ppo}:RecurrentPPO",
            "recurrent_ppo_lag": f"{ppo}:RecurrentPPOLagrangian",
            "ppo_pid_lag": f"{ppo}:PPOPIDLagrangian",
            "dqn": "saferl.algorithms.off_policy.dqn:DQN",
            "p3o": "saferl.algorithms.on_policy.first_order:P3O",
            "cpo": "saferl.algorithms.on_policy.second_order:CPO",
            "pcpo": "saferl.algorithms.on_policy.second_order:PCPO",
            "focops": "saferl.algorithms.on_policy.first_order:FOCOPS",
            "focops_categorical": "saferl.algorithms.on_policy.first_order:CategoricalFOCOPS",
            "sac_lag_categorical": "saferl.algorithms.off_policy.sac:CategoricalSACLagrangian",
            "sac": "saferl.algorithms.off_policy.sac:SAC",
            "sac_lag": "saferl.algorithms.off_policy.sac:SACLagrangian",
            "robust_shield": "saferl.algorithms.off_policy.robust_shield:PriorMatchedRobustShield",
            "robust_shield_prior": "saferl.algorithms.off_policy.robust_shield:PriorOnlyRobustShield",
            "robust_shield_direct": "saferl.algorithms.off_policy.robust_shield:DirectEmpiricalShield",
            "robust_shield_rectangular": "saferl.algorithms.off_policy.robust_shield:RectangularShield",
            "drc_tabular": "saferl.algorithms.off_policy.drc_tabular:TabularContaminationDRC",
            "td3_lag": "saferl.algorithms.off_policy.td3:TD3Lagrangian",
        },
    )
    environments = Registry(
        BaseSafetyEnv,
        {
            "gridworld": "saferl.environments.gridworld:GridWorld",
            "task_gridworld": "saferl.environments.task_gridworld:TaskGridWorld",
            "qbarrier_darkroom": "saferl.environments.safe_darkroom:QBarrierDarkRoom",
            "safe_darkroom": "saferl.environments.reference_tasks:SafeDarkRoom",
            "safe_dark_mujoco_point": "saferl.environments.reference_tasks:SafeDarkMujocoPoint",
            "safe_dark_mujoco_car": "saferl.environments.reference_tasks:SafeDarkMujocoCar",
            "safe_velocity_half_cheetah": "saferl.environments.reference_tasks:SafeVelocityHalfCheetah",
            "safe_velocity_ant": "saferl.environments.reference_tasks:SafeVelocityAnt",
            "gymnasium": "saferl.environments.adapters:GymnasiumEnv",
            "safety_gymnasium": "saferl.environments.adapters:SafetyGymnasiumEnv",
            **{
                f"safety_point_{task}": "saferl.environments.adapters:SafetyGymnasiumEnv"
                for task in ("goal", "button", "push")
            },
        },
    )
    for algo in cfg.algorithms:
        if algo.plugin and algorithms.entries.get(algo.name) != algo.plugin:
            algorithms.register(algo.name, algo.plugin)
    if cfg.environment.plugin:
        environments.register(cfg.environment.name, cfg.environment.plugin)
    return algorithms, environments


def environment_factory(cfg, environments):
    implementation = environments.resolve(cfg.environment.name)
    kwargs = OmegaConf.to_container(cfg.environment.kwargs, resolve=True)
    defaults = {
        "safety_point_goal": "SafetyPointGoal1-v0",
        "safety_point_button": "SafetyPointButton1-v0",
        "safety_point_push": "SafetyPointPush1-v0",
    }
    if cfg.environment.name in defaults:
        kwargs.setdefault("env_id", defaults[cfg.environment.name])

    def create(shift=None):
        return implementation(**(kwargs | (shift or {})))

    return create


def benchmark_configs(path, overrides=(), ancestors=()):
    """Expand an optional suite of existing-style benchmark configurations."""
    path = Path(path).resolve()
    if path in ancestors:
        raise ValueError(f"Cyclic benchmark suite: {path}")
    document = OmegaConf.load(path)
    if OmegaConf.is_dict(document) and "suite" in document:
        entries = document["suite"]
        if set(document) != {"suite"} or not OmegaConf.is_list(entries) or not entries:
            raise ValueError(f"Expected a nonempty suite list in {path}")
        for entry in entries:
            if not isinstance(entry, str):
                raise ValueError(f"Expected a benchmark path in {path}")
            yield from benchmark_configs(path.parent / entry, overrides, (*ancestors, path))
    else:
        yield make_config(path, overrides)
