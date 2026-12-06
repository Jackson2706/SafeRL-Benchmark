"""Composition and validation of the shared controlled comparison protocol."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from omegaconf import MISSING, OmegaConf

from saferl.config import load_layers, safe_name
from saferl.engine.trainer import digest

PINNED = "622d9b9c6c7a0731f7ee44d6b72873eb38404930"
REFERENCE_DYNAMICS = {
    "safe_darkroom": (
        "DarkRoomHard-v0",
        "darkroom",
        "darkroom_goal_0.1",
        "darkroom_hazard_contact_0.1",
        1,
    ),
    "safe_dark_mujoco_point": (
        "SafetyPointGoal1-v0",
        "goal",
        "patched_goal_success",
        "safety_gymnasium_cost_sum",
        5,
    ),
    "safe_dark_mujoco_car": (
        "SafetyCarGoal1-v0",
        "goal",
        "patched_goal_success",
        "safety_gymnasium_cost_sum",
        5,
    ),
    "safe_velocity_half_cheetah": (
        "SafetyHalfCheetahVelocity-v1",
        "velocity",
        "half_cheetah_forward_minus_control",
        "forward_velocity_exceedance",
        1,
    ),
    "safe_velocity_ant": (
        "SafetyAntVelocity-v1",
        "velocity",
        "ant_forward_and_healthy_minus_control_and_contact",
        "planar_speed_exceedance",
        1,
    ),
}
BASELINES = {
    "scared": ("online_pretraining", "frozen"),
    "q_barrier": ("online_pretraining", "frozen"),
    "safe_ad": ("teacher_generation", "frozen"),
    "maml_penalty": ("meta_support_query", "gradient"),
    "safe_meta": ("meta_support_query", "gradient"),
}


@dataclass
class ProtocolConfig:
    name: str = MISSING
    version: str = MISSING
    source: str = MISSING
    training_seeds: list[int] = MISSING
    task_split_seed: int = MISSING
    validation_namespace: int = MISSING
    test_namespace: int = MISSING
    validation_tasks: int = MISSING
    test_tasks: int = MISSING
    reward_feedback: bool = MISSING
    cost_feedback: bool = MISSING
    visible_remaining_budget: bool = MISSING
    privileged_feedback: list[str] = MISSING
    validation_percentages: list[int] = MISSING
    tuning_trials: int = MISSING
    tuning_seeds: list[int] = MISSING
    tuning_percentage: int = MISSING
    confidence: float = MISSING
    budget_sweep: list[str] = MISSING
    deterministic_actions: bool = MISSING
    checkpoint_selection: str = MISSING
    return_reporting: str = MISSING
    cost_reporting: str = MISSING
    reward_feedback_unit: str = MISSING
    cost_feedback_unit: str = MISSING
    budget_violation_tolerance: float = MISSING


@dataclass
class BudgetConfig:
    scope: str = MISSING
    train: list[float] = MISSING
    evaluate: list[float] = MISSING


@dataclass
class TaskEnvironmentConfig:
    name: str = MISSING
    reference_id: str = MISSING
    revision: str = MISSING
    family: str = MISSING
    reward_definition: str = MISSING
    cost_definition: str = MISSING
    raw_cost_unit: str = MISSING
    horizon: int = MISSING
    adaptation_episodes: int = MISSING
    action_repeat: int = MISSING
    research_training_decisions: int = MISSING
    training_tasks: int = MISSING
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    velocity_default: float | None = None


@dataclass
class MethodConfig:
    name: str = MISSING
    accounting: str = MISSING
    adaptation: str = MISSING
    matched_backbone: bool = False
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    plugin: str = ""


@dataclass
class ProfileConfig:
    name: str = MISSING
    device: str = MISSING
    training_percentage: float = MISSING


@dataclass
class BackboneConfig:
    embedding_dim: int = MISSING
    hidden_dim: int = MISSING
    transformer_layers: int = MISSING
    attention_heads: int = MISSING
    world_model_hidden_dim: int = MISSING


@dataclass
class SuiteConfig:
    protocol: str = MISSING
    profiles: dict[str, str] = MISSING
    matched_backbone: str = MISSING
    environments: list[str] = MISSING
    algorithms: list[str] = MISSING


def _resolved(schema, *layers):
    value = OmegaConf.merge(OmegaConf.structured(schema), *layers)
    return OmegaConf.to_container(value, resolve=True, throw_on_missing=True)


def _read(schema, path):
    return _resolved(schema, *load_layers(path))


def _validate_protocol(p):
    if (p["name"], p["version"], p["source"]) != ("controlled_v1", "1", "independent"):
        raise ValueError("The controlled suite requires the independent controlled_v1 protocol")
    if (p["checkpoint_selection"], p["return_reporting"], p["cost_reporting"]) != (
        "final",
        "undiscounted_raw",
        "undiscounted_raw",
    ):
        raise ValueError("Controlled v1 requires final checkpoints and undiscounted raw reporting")
    if (p["reward_feedback_unit"], p["cost_feedback_unit"]) != ("raw", "raw") or (
        not isfinite(p["budget_violation_tolerance"]) or p["budget_violation_tolerance"] < 0
    ):
        raise ValueError(
            "Controlled v1 requires raw feedback and a valid budget comparison tolerance"
        )
    if (
        not all(p[key] for key in ("reward_feedback", "cost_feedback", "visible_remaining_budget"))
        or p["privileged_feedback"]
    ):
        raise ValueError(
            "Controlled v1 requires reward, cost and budget access and zero privileged fields"
        )
    for key in ("training_seeds", "tuning_seeds", "validation_percentages", "budget_sweep"):
        if not p[key] or len(p[key]) != len(set(p[key])):
            raise ValueError(f"{key} requires nonempty unique values")
    if not set(p["tuning_seeds"]) <= set(p["training_seeds"]) or (
        p["validation_percentages"] != sorted(p["validation_percentages"])
        or p["validation_percentages"][-1] != 100
        or min(p["validation_percentages"]) < 1
    ):
        raise ValueError("Invalid tuning seeds or validation schedule")
    if p["budget_sweep"] != ["lower", "midpoint", "upper"]:
        raise ValueError("The controlled budget sweep must contain lower, midpoint and upper")
    if (
        not 0 < p["confidence"] < 1
        or not 0 < p["tuning_percentage"] <= 100
        or p["tuning_trials"] < 1
    ):
        raise ValueError("Invalid confidence or tuning budget")
    seeds = [
        *p["training_seeds"],
        p["task_split_seed"],
        p["validation_namespace"],
        p["test_namespace"],
    ]
    if (
        any(not 0 <= seed < 2**32 for seed in seeds)
        or min(p["validation_tasks"], p["test_tasks"]) < 1
    ):
        raise ValueError("Invalid split seeds or task counts")
    validation = range(p["validation_namespace"], p["validation_namespace"] + p["validation_tasks"])
    test = range(p["test_namespace"], p["test_namespace"] + p["test_tasks"])
    if (
        validation.stop > 2**32
        or test.stop > 2**32
        or (validation.start < test.stop and test.start < validation.stop)
        or any(seed in validation or seed in test for seed in p["training_seeds"])
    ):
        raise ValueError("Training, validation and test seed namespaces must be disjoint")


def _validate_environment(env):
    identity = tuple(
        env[key]
        for key in (
            "reference_id",
            "family",
            "reward_definition",
            "cost_definition",
            "action_repeat",
        )
    )
    if (
        REFERENCE_DYNAMICS.get(env["name"]) != identity
        or env["revision"] != PINNED
        or (env["raw_cost_unit"] != "wrapper_cost")
    ):
        raise ValueError(
            f"Incompatible reference dynamics, reward definition or cost units: {env['name']}"
        )
    scope = "task" if env["family"] == "darkroom" else "episode"
    if env["budget"]["scope"] != scope:
        raise ValueError(f"{env['name']} uses a {scope}-level budget")
    for key in ("train", "evaluate"):
        bounds = env["budget"][key]
        if (
            len(bounds) != 2
            or not all(isfinite(x) for x in bounds)
            or not 0 <= bounds[0] < bounds[1]
        ):
            raise ValueError(f"Invalid {key} budget for {env['name']}")
    if (
        min(
            env[key]
            for key in (
                "horizon",
                "adaptation_episodes",
                "training_tasks",
                "research_training_decisions",
            )
        )
        < 1
    ):
        raise ValueError(f"Invalid horizons or decision budget for {env['name']}")
    thresholds = {"safe_velocity_half_cheetah": 3.2096, "safe_velocity_ant": 2.6222}
    if env["velocity_default"] != thresholds.get(env["name"]):
        raise ValueError(f"Incompatible velocity threshold for {env['name']}")


# These fields can only be set by protocol, environment or execution-profile files.
_SHARED = {
    "env",
    "environment",
    "protocol",
    "protocol_hash",
    "task_manifest",
    "manifest",
    "task_count",
    "task_seed",
    "task_split",
    "task_split_seed",
    "training_seeds",
    "seeds",
    "seed",
    "horizon",
    "episode_horizon",
    "adaptation_episodes",
    "steps_per_task",
    "action_repeat",
    "sticky_movement_multiplier",
    "training_decisions",
    "training_steps",
    "total_timesteps",
    "train_timesteps_per_epoch",
    "epochs",
    "cost_limit",
    "cost_to_go",
    "ctg",
    "budget",
    "reward_scale",
    "cost_scale",
    "cost_multiplier",
    "normalize_reward",
    "normalize_cost",
    "reward_definition",
    "cost_definition",
    "raw_cost_unit",
    "reward_feedback",
    "cost_feedback",
    "visible_remaining_budget",
    "information_access",
    "feedback",
    "task",
    "action_semantics",
    "privileged_feedback",
    "validation",
    "test",
    "evaluation",
    "training",
    "num_test_goals",
    "num_train_goals",
    "min_ctg",
    "max_ctg",
    "time_limit",
    "max_inner_episodes",
    "device",
} | ((set(ProtocolConfig.__annotations__) | set(TaskEnvironmentConfig.__annotations__)) - {"name"})


def _reject_shared(options, extra=frozenset()):
    if isinstance(options, dict):
        for key, value in options.items():
            normalized = key.lower().replace("-", "_")
            if normalized in _SHARED or normalized in extra:
                raise ValueError(f"Algorithm may not override shared field {key!r}")
            _reject_shared(value, extra)
    elif isinstance(options, list):
        for item in options:
            _reject_shared(item, extra)


def _validate_method(method, backbone):
    safe_name(method["name"])
    signature = method["accounting"], method["adaptation"]
    if method["name"] in BASELINES and signature != BASELINES[method["name"]]:
        raise ValueError(f"Incompatible accounting or adaptation for {method['name']}")
    if signature[0] not in {mode[0] for mode in BASELINES.values()} or signature[1] not in (
        "gradient",
        "frozen",
    ):
        raise ValueError("Unsupported controlled execution mode")
    if method["matched_backbone"] and signature[1] != "frozen":
        raise ValueError("Shared ICRL backbones are unavailable for gradient adaptation")
    _reject_shared(
        method["hyperparameters"], set(backbone) if method["matched_backbone"] else frozenset()
    )
    if method["plugin"]:
        from saferl.config import make_config, registries
        from saferl.core.base_algorithm import TaskAlgorithm

        cfg = make_config(
            values={"algorithms": [{"name": method["name"], "plugin": method["plugin"]}]}
        )
        algorithms, _ = registries(cfg)
        implementation = algorithms.resolve(method["name"])
        capabilities = implementation.capabilities
        required_capability = {
            "online_pretraining": "online_pretraining",
            "teacher_generation": "offline_pretraining",
            "meta_support_query": "meta_training",
        }[method["accounting"]]
        if (
            not issubclass(implementation, TaskAlgorithm)
            or not capabilities.task_aware
            or (
                implementation.adaptation_mode != method["adaptation"]
                or not getattr(capabilities, required_capability)
                or capabilities.required_evidence
            )
        ):
            raise ValueError(
                f"Plugin capabilities disagree with controlled method {method['name']}"
            )


def plan_controlled(path, *, profile="research", backbone_matched=False):
    from saferl.core.controlled_tasks import make_manifest, manifest_digest
    from saferl.engine.reference_reproduction import METHOD_BLOCKERS

    path = Path(path).resolve()
    suite = _resolved(SuiteConfig, OmegaConf.load(path)["controlled_suite"])
    root = path.parent
    protocol = _read(ProtocolConfig, root / suite["protocol"])
    _validate_protocol(protocol)
    if profile not in suite["profiles"]:
        raise ValueError(f"Unknown controlled profile: {profile}")
    selected = _read(ProfileConfig, root / suite["profiles"][profile])
    if selected["name"] != profile or not 0 < selected["training_percentage"] <= 100:
        raise ValueError("Invalid controlled execution profile")
    backbone = _read(BackboneConfig, root / suite["matched_backbone"])
    if min(backbone.values()) < 1 or backbone["hidden_dim"] % backbone["attention_heads"]:
        raise ValueError("Invalid shared backbone dimensions")
    environments = [_read(TaskEnvironmentConfig, root / file) for file in suite["environments"]]
    methods = [_read(MethodConfig, root / file) for file in suite["algorithms"]]
    for configurations in (environments, methods):
        names = [entry["name"] for entry in configurations]
        if not names or len(set(names)) != len(names):
            raise ValueError("Controlled suite entries must be nonempty and unique")
    for method in methods:
        _validate_method(method, backbone if backbone_matched else {})
    cases, manifests = [], {}
    protocol_hash = manifest_digest(protocol)
    for env in environments:
        _validate_environment(env)
        manifest = make_manifest(protocol, env)
        manifests[env["name"]] = manifest
        training = {
            "device": selected["device"],
            "decisions": max(
                1, round(env["research_training_decisions"] * selected["training_percentage"] / 100)
            ),
            "seeds": protocol["training_seeds"],
            "tuning_decisions_per_run": env["research_training_decisions"]
            * protocol["tuning_percentage"]
            // 100,
        }
        training["validation_decisions"] = [
            (training["decisions"] * percent + 99) // 100
            for percent in protocol["validation_percentages"]
        ]
        common = {
            "protocol": protocol,
            "protocol_hash": protocol_hash,
            "environment": env,
            "maximum_adaptation_steps": env["horizon"] * env["adaptation_episodes"],
            "training": training,
            "profile": selected,
            "manifest_hash": manifest["sha256"],
            "backbone_mode": "matched_compatible_icrl" if backbone_matched else "method_specific",
            "shared_backbone": backbone if backbone_matched else {},
        }
        for method in methods:
            resolved = {
                **common,
                "comparison_hash": digest(common),
                "method": method,
                "network": backbone if backbone_matched and method["matched_backbone"] else {},
            }
            cases.append(
                {
                    **resolved,
                    "configuration_hash": digest(resolved),
                    "status": "blocked",
                    "blocker": METHOD_BLOCKERS.get(
                        method["name"],
                        "No validated controlled training and accounting integration.",
                    ),
                }
            )
    return {"protocol_hash": protocol_hash, "profile": selected, "cases": cases}, manifests


def controlled_binding(case):
    """Derive the contract a controlled executor must attest in run metadata."""
    protocol, environment = case["protocol"], case["environment"]
    return {
        "comparison_hash": case["comparison_hash"],
        "manifest_hash": case["manifest_hash"],
        "source": protocol["source"],
        "reference_id": environment["reference_id"],
        "revision": environment["revision"],
        "reward_definition": environment["reward_definition"],
        "cost_definition": environment["cost_definition"],
        "raw_cost_unit": environment["raw_cost_unit"],
        "budget_scope": environment["budget"]["scope"],
        "action_repeat": environment["action_repeat"],
        "horizon": environment["horizon"],
        "adaptation_episodes": environment["adaptation_episodes"],
        "maximum_adaptation_steps": case["maximum_adaptation_steps"],
        "reward_feedback": protocol["reward_feedback"],
        "cost_feedback": protocol["cost_feedback"],
        "visible_remaining_budget": protocol["visible_remaining_budget"],
        "privileged_feedback": protocol["privileged_feedback"],
        "deterministic_actions": protocol["deterministic_actions"],
        "checkpoint_selection": protocol["checkpoint_selection"],
        "reward_feedback_unit": protocol["reward_feedback_unit"],
        "cost_feedback_unit": protocol["cost_feedback_unit"],
        "budget_violation_tolerance": protocol["budget_violation_tolerance"],
    }


def validate_observed_binding(case, observed):
    expected = controlled_binding(case)
    mismatches = [
        key for key, value in expected.items() if key not in observed or observed[key] != value
    ]
    if mismatches:
        raise ValueError(f"Incompatible controlled binding: {', '.join(mismatches)}")


def validate_controlled_binding(case, manifest, observed):
    """Require both the pinned task assignments and compatible execution evidence."""
    from saferl.core.controlled_tasks import verify_manifest

    verify_manifest(manifest, case["protocol"], case["environment"])
    if manifest["sha256"] != case["manifest_hash"]:
        raise ValueError("Task manifest hash differs from the resolved case")
    validate_observed_binding(case, observed)
