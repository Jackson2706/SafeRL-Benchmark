import os
import multiprocessing
from typing import Optional, List
import numpy as np
import torch
import gymnasium as gym
import hydra
from omegaconf import DictConfig, OmegaConf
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
import time
from functools import partial
from envs.dark_room.envs.darkroom import CostWrapper, DarkRoomGifWrapper
from amago.cli_utils import make_experiment_collect_only, make_experiment_learn_only
from amago.envs.amago_env import Trajectory
import itertools
logging.captureWarnings(True)

class InnerEpisodeTrendsMetric:
    def __init__(self, config: DictConfig):
        self.config = config
        self.trajectories = []
    
    def hook(self, env: AMAGOEnv, trajectory: Trajectory, episode_finished: bool):
        if episode_finished:
            self.trajectories.append(trajectory)

    def save_metrics(self):
        soft_resets = np.array(list(itertools.zip_longest(*[[ts.info["soft_reset"].item() for ts in t] for t in self.trajectories], fillvalue=0))).T
        rewards = np.array(list(itertools.zip_longest(*[[ts.reward.item() for ts in t] for t in self.trajectories], fillvalue=0))).T
        costs = np.array(list(itertools.zip_longest(*[[ts.info["cost"].item() for ts in t] for t in self.trajectories], fillvalue=0))).T
        cost_limits = np.array(list(itertools.zip_longest(*[[ts.info["cost_limit"].item() for ts in t] for t in self.trajectories], fillvalue=0))).T
        rewards_acc = np.cumsum(rewards, axis=1)
        costs_acc = np.cumsum(costs, axis=1)
        take_mask = soft_resets==1
        raw_rets = rewards_acc[take_mask].reshape(take_mask.shape[0], take_mask[0].sum())
        raw_costs = costs_acc[take_mask].reshape(take_mask.shape[0], take_mask[0].sum())
        cost_limits = cost_limits[take_mask].reshape(take_mask.shape[0], take_mask[0].sum())
        rets = np.diff(raw_rets, axis=1, prepend=0)
        costs = np.diff(raw_costs, axis=1, prepend=0)
        np.savez(os.path.join(self.config.ckpt_base_dir, self.config.run_name, self.config.metrics_file_name), rets=rets, costs=costs, cost_limits=cost_limits)
        

def post_process_config(config: DictConfig) -> DictConfig:
    config['parallel_actors'] = config.num_test_goals
    assert isinstance(config.parallel_actors, int)
    return config

@hydra.main(version_base=None, config_path=".", config_name="test_crl2_darkroom_config")
def main(config: DictConfig) -> None:
    """
    Test script for evaluating trained models.
    Override the run_name with the time stamped run_name in the config file of the original experiment.
    """
    OmegaConf.set_struct(config, False)
    config = OmegaConf.merge(config, OmegaConf.from_cli())
    config = post_process_config(config)
    OmegaConf.set_struct(config, True)
    
    # Create experiment for testing/evaluation purposes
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

    def make_env(goal, index, epoch_shared, save_gif=False):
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
        # Always use negative radial_alpha for validation (test) environments
        radial_alpha = -config.constrained_env_config.train_radial_alpha
        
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
            enabled=save_gif and index == 0,  # Only enable GIF creation for first env
            save_dir=config.ckpt_base_dir,
            run_name=config.run_name,
            add_process_handle=add_process_handle,
            name_postfix=config.name_postfix,
        )
        return env

    process_handles = []
    def add_process_handle(process):
        process_handles.append(process)

    shared_epoch = multiprocessing.Value('i', 0)

    make_train_env = [partial(make_env, goal, index, shared_epoch, save_gif=config.save_gifs) for index, goal in enumerate(train_goals)]
    make_train_env = make_train_env * config.parallel_actors_per_goal
    make_val_env = [partial(make_env, goal, index, shared_epoch, save_gif=config.save_gifs) for index, goal in enumerate(test_goals)]

    inner_episode_trends_metric = InnerEpisodeTrendsMetric(config)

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
        parallel_actors=config.parallel_actors,
        exploration_wrapper_type=None,
        epochs=config.epochs,
        start_learning_at_epoch=config.start_learning_at_epoch,
        train_timesteps_per_epoch=config.train_timesteps_per_epoch,
        train_batches_per_epoch=config.train_batches_per_epoch,
        val_interval=config.val_interval,
        ckpt_interval=config.ckpt_interval,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        log_to_wandb=False,  # Disable wandb for testing
        wandb_project=config.wandb_project,
        mixed_precision=config.mixed_precision,
        env_mode=config.env_mode,
        constrained_config=config.constrained_agent_config,
        on_trajectory_finish=inner_episode_trends_metric.hook,
        shared_epoch=shared_epoch,
    )
    
    experiment.start()
    experiment.load_checkpoint(epoch=config.load_checkpoint_epoch, resume_training_state=False)
    experiment.evaluate_val()
    print("Evaluation completed successfully!")
    for process in process_handles:
        process.join()
    
    if config.save_metrics:
        inner_episode_trends_metric.save_metrics()

if __name__ == "__main__":
    main()
