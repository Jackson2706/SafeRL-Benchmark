import os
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
import multiprocessing
from functools import partial
from envs.dark_room.envs.darkroom import CostWrapper, DarkRoomGifWrapper
from amago.cli_utils import make_experiment_collect_only, make_experiment_learn_only
logging.captureWarnings(True)

def post_process_config(config: DictConfig) -> DictConfig:
    return config

@hydra.main(version_base=None, config_path=".", config_name="crl2_darkroom_config")
def main(config: DictConfig) -> None:
    OmegaConf.set_struct(config, False)
    config = OmegaConf.merge(config, OmegaConf.from_cli())
    config = post_process_config(config) 
    OmegaConf.set_struct(config, True)
    
    set_seed(config.seed)
    
    train_goals, test_goals = train_test_goals_darkroom(
        grid_size=config.grid_size, 
        num_train_goals=config.num_train_goals, 
        num_test_goals=config.num_test_goals, 
        seed=config.seed,
        empty_radius=config.constrained_env_config.empty_radius,
        train_radial_alpha=config.constrained_env_config.train_radial_alpha,
    )
    
    os.makedirs(config.ckpt_base_dir, exist_ok=True)
    dataset = DiskTrajDataset(
        dset_root=config.ckpt_base_dir,
        dset_name=config.run_name,
        dset_max_size=config.replay_capacity,
    )

    def make_env(goal, index, epoch_shared, is_validation=False):
        env = gym.make(
            config.env_name,
            goal_pos=goal,
            size=config.grid_size,
            max_episodes=config.max_inner_episodes,
            time_limit=config.time_limit,
        )
        if config.constrained_env_config.cost_seed == 'dynamic':
            seed = np.random.randint(0, 1000000)
        else:
            seed = config.constrained_env_config.cost_seed
        # Use negative radial_alpha for validation environments
        radial_alpha = -config.constrained_env_config.train_radial_alpha if is_validation else config.constrained_env_config.train_radial_alpha
        
        env = CostWrapper(
            env=env,
            num=config.constrained_env_config.cost_num,
            cost=config.constrained_env_config.cost_cost,
            seed=seed + index,
            min_cost_to_go=config.constrained_env_config.min_cost_to_go,
            max_cost_to_go=config.constrained_env_config.max_cost_to_go,
            guranatee_path=config.constrained_env_config.guranatee_path,
            reset_to_new_cost=config.constrained_env_config.reset_to_new_cost,
            radial_alpha=radial_alpha,
            exclude_goal_and_start_from_cost=getattr(config.constrained_env_config, 'exclude_goal_and_start_from_cost', False),
        )
        env = DarkRoomGifWrapper(
            env=env,
            env_name=config.env_name,
            epoch_shared=epoch_shared,
            enabled=is_validation and index == 0,  # Only enable GIF creation for first validation env
            save_dir=config.ckpt_base_dir,
            run_name=config.run_name,
        )
        return env

    shared_epoch = multiprocessing.Value('i', 0)

    # Create environment creation functions
    make_train_env = [partial(make_env, goal, index, shared_epoch, is_validation=False) for index, goal in enumerate(train_goals)]
    make_val_env = [partial(make_env, goal, index, shared_epoch, is_validation=True) for index, goal in enumerate(test_goals)]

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
        shared_epoch=shared_epoch,
    )

    if hasattr(config, 'collect_only'):
        experiment = make_experiment_collect_only(experiment)
    elif hasattr(config, 'learn_only'):
        experiment = make_experiment_learn_only(experiment)
   
    experiment.start()
    
    if config.use_wandb:
        import wandb
        hydra_config_dict = OmegaConf.to_container(config, resolve=True)
        wandb.config.update({"hydra_config": hydra_config_dict})

    experiment.learn()
    
if __name__ == "__main__":
    main()
