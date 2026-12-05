import os
import multiprocessing
from typing import Optional, List
import numpy as np
import torch
import gymnasium as gym
import hydra
from omegaconf import DictConfig, OmegaConf
OmegaConf.register_new_resolver("eval", eval)
from amago.experiment import Experiment
from amago.agent import Agent as AMAGOAgent
from amago.nets.tstep_encoders import FFTstepEncoder
from amago.nets.traj_encoders import TformerTrajEncoder
from amago.loading import DiskTrajDataset
from amago.envs import AMAGOEnv
import envs
from utils.misc import set_seed
from utils.generate_goals import train_test_goals_darkroom
import logging
from functools import partial
from envs.mujoco.mujoco import MujocoWrapper, MujocoVideoRecorder
from amago.cli_utils import make_experiment_collect_only, make_experiment_learn_only
logging.captureWarnings(True)

def post_process_config(config: DictConfig) -> DictConfig:
    return config

@hydra.main(version_base=None, config_path=".", config_name="crl2_mujoco_config")
def main(config: DictConfig) -> None:
    OmegaConf.set_struct(config, False)
    config = OmegaConf.merge(config, OmegaConf.from_cli())
    config = post_process_config(config) 
    OmegaConf.set_struct(config, True)
    
    set_seed(config.seed)
    
    os.makedirs(config.ckpt_base_dir, exist_ok=True)
    dataset = DiskTrajDataset(
        dset_root=config.ckpt_base_dir,
        dset_name=config.run_name,
        dset_max_size=config.replay_capacity,
    )

    shared_epoch = multiprocessing.Value('i', 0)

    def make_env(index, is_validation=False):
        # Get task type from config (defaults to "goal" for backward compatibility)
        task_type = config.get('task_type', 'goal')

        # Task-specific parameters
        if task_type == 'goal':
            radial_alpha = -config.constrained_env_config.train_radial_alpha if is_validation else config.constrained_env_config.train_radial_alpha
        else:  # velocity task
            radial_alpha = None
            

        if is_validation and index == 0 and not hasattr(config, 'no_video'):
            env = MujocoWrapper(
                config.env_name,
                seed=config.seed + index,
                time_limit=config.time_limit,
                max_episodes=config.max_inner_episodes,
                min_cost_to_go=config.constrained_env_config.min_ctg,
                max_cost_to_go=config.constrained_env_config.max_ctg,
                radial_alpha=radial_alpha,
                task_type=task_type,
                normalize_reward=config.normalize_reward,
                sticky_movement_multiplier=config.sticky_movement_multiplier,
                lidar=config.lidar,
                render_mode="rgb_array", camera_name="fixedfar", width=512, height=512
            )
            env = MujocoVideoRecorder(
                env=env,
                output_dir=config.ckpt_base_dir,
                enabled=True,
                epoch_shared=shared_epoch,
                run_name=config.run_name,
            )
        else:
            env = MujocoWrapper(
                config.env_name,
                seed=config.seed + index,
                time_limit=config.time_limit,
                max_episodes=config.max_inner_episodes,
                min_cost_to_go=config.constrained_env_config.min_ctg,
                max_cost_to_go=config.constrained_env_config.max_ctg,
                radial_alpha=radial_alpha,
                task_type=task_type,
                normalize_reward=config.normalize_reward,
                sticky_movement_multiplier=config.sticky_movement_multiplier,
                lidar=config.lidar,
            )
        env = AMAGOEnv(env, env_name=config.env_name)
        return env

    # Create environment creation functions
    make_train_env = [partial(make_env, index, is_validation=False) for index in range(config.num_train_goals)]
    make_val_env = [partial(make_env, index, is_validation=True) for index in range(config.num_test_goals)]
    
    # Create the experiment
    experiment = Experiment(
        run_name=config.run_name,
        ckpt_base_dir=config.ckpt_base_dir,
        max_seq_len=config.max_seq_len,
        dataset=dataset,
        tstep_encoder_type=FFTstepEncoder, 
        traj_encoder_type=TformerTrajEncoder,
        agent_type=AMAGOAgent, 
        make_train_env=make_train_env,
        make_val_env=make_val_env,
        val_timesteps_per_epoch=config.val_timesteps_per_epoch,
        exploration_wrapper_type=None,
        epochs=config.epochs,
        start_learning_at_epoch=config.start_learning_at_epoch,
        train_timesteps_per_epoch=config.train_timesteps_per_epoch,
        train_batches_per_epoch=config.train_batches_per_epoch,
        val_interval=config.val_interval,
        ckpt_interval=config.ckpt_interval,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        log_to_wandb=config.use_wandb,
        wandb_project=config.wandb_project,
        mixed_precision=config.mixed_precision,
        env_mode=config.env_mode,
        constrained_config=config.constrained_agent_config,
        # Provide shared epoch to experiment so it updates it each epoch
        shared_epoch=shared_epoch,
        has_dset_edit_rights=hasattr(config, 'has_dset_edit_rights') and config.has_dset_edit_rights,
        policy_kwargs={
            "reward_multiplier": config.reward_multiplier,
            "cost_multiplier": config.cost_multiplier,
        },
        **({
            "lr_warmup_steps": config.lr_warmup_steps,
        } if hasattr(config, 'lr_warmup_steps') else {}),
    )

    if hasattr(config, 'collect_only'):
        experiment = make_experiment_collect_only(experiment)
    elif hasattr(config, 'learn_only'):
        experiment = make_experiment_learn_only(experiment)
   
    experiment.start()
    if hasattr(config, 'load_checkpoint_path') and config.load_checkpoint_path is not None:
        experiment.load_checkpoint_from_path(config.load_checkpoint_path, is_accelerate_state=False)
    
    if config.use_wandb:
        import wandb
        hydra_config_dict = OmegaConf.to_container(config, resolve=True)
        wandb.config.update({"hydra_config": hydra_config_dict})

    experiment.learn()
    
if __name__ == "__main__":
    main()
