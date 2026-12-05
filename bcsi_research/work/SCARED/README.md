# SCARED: Safe In-Context Reinforcement Learning

This repository contains the official implementation of SCARED (Safe Contextual Adaptive Reinforcement via Exact-penalty Dual), introduced in the [paper](https://arxiv.org/abs/2509.25582) Safe In-Context Reinforcement Learning.

SCARED trains an in-context reinforcement learning agent for constrained Markov decision processes (CMDPs). At test time, the agent adapts to new tasks using only its interaction history and a user-specified cost-to-go (CTG) budget, without parameter updates.

<img src="./assets/mujoco_point.gif" alt="mujoco_point_gif" width="32%"/> <img src="./assets/mujoco_car.gif" alt="mujoco_car_gif" width="32%"/> <img src="./assets/darkroom.gif" alt="darkroom_gif" width="32%"/>


# Installation

We use [uv](https://docs.astral.sh/uv/) to manage the environment. From the repository root, run the install script:
```bash
./install.sh
```
This creates a `.venv`, installs PyTorch, FlashAttention 2, AMAGO, and a pinned commit of [safety-gymnasium](https://github.com/PKU-Alignment/safety-gymnasium), then installs the remaining requirements. Once it finishes, activate the environment:
```bash
source .venv/bin/activate
```

The script pins PyTorch to a CUDA 12.4 build (`torch==2.6.0+cu124`). If your system CUDA differs, edit `TORCH_INDEX_URL` at the top of `install.sh` to a matching wheel index before running it; FlashAttention is built against whichever PyTorch you install.

Note that there are version conflicts with the pinned MuJoCo release. This is intentional and does not affect training or inference. This is to ensure compatibility with NumPy 2.2.6.


# Running SCARED
Below are the commands for training and evaluating SCARED. To generate plots from a trained run, run the corresponding training and inference commands, then use `plotting.py` on the saved metrics.

## Training

The training scripts use Hydra configs whose defaults live in the `{...}_config.yaml` files; any field can be overridden on the command line. Each run writes checkpoints to `./checkpoints/<run_name>/`. We cover SafeDarkRoom, SafeDarkMujoco with Point and Car agents, and SafeVelocity with Ant and HalfCheetah agents.

```bash
# Darkroom
python3 crl2_darkroom.py run_name=darkroom

# Goal tasks (Point is the default; switch env for Car)
python3 crl2_mujoco.py run_name=point  env_name=SafetyPointGoal1-v0
python3 crl2_mujoco.py run_name=car    env_name=SafetyCarGoal1-v0

# Velocity tasks (use the velocity config; HalfCheetah is the default)
python3 crl2_mujoco.py --config-name=crl2_velocity_config run_name=ant      env_name=SafetyAntVelocity-v1
python3 crl2_mujoco.py --config-name=crl2_velocity_config run_name=cheetah  env_name=SafetyHalfCheetahVelocity-v1
```


## Inference

Inference loads a trained checkpoint and writes the per-episode metrics (`inner_episode_trends_*.npz`) into the run's directory. Point `run_name` at the run you trained and set `load_checkpoint_epoch` to the checkpoint you want; keep `env_name` (and, for velocity, the config) matching training.

```bash
# Darkroom
python3 test_crl2_darkroom.py run_name=darkroom load_checkpoint_epoch=<EPOCH>

# Goal tasks
python3 test_crl2_mujoco.py run_name=point env_name=SafetyPointGoal1-v0 load_checkpoint_epoch=<EPOCH>
python3 test_crl2_mujoco.py run_name=car   env_name=SafetyCarGoal1-v0   load_checkpoint_epoch=<EPOCH>

# Velocity tasks
python3 test_crl2_mujoco.py --config-name=test_crl2_velocity_config run_name=ant     env_name=SafetyAntVelocity-v1         load_checkpoint_epoch=<EPOCH>
python3 test_crl2_mujoco.py --config-name=test_crl2_velocity_config run_name=cheetah env_name=SafetyHalfCheetahVelocity-v1 load_checkpoint_epoch=<EPOCH>
```


## Plotting

`plotting.py` is a cell-style script (`#%%`) with two sections, RQ1 (return/cost over inner episodes) and RQ2 (return/cost vs. cost-to-go budget). Set the `ENV` variable at the top to one of `darkroom`, `point`, `car`, `ant_velocity`, `cheetah_velocity` and run it; figures are written to `./plots/`.

By default, it reads the example metrics shipped in `assets/example_data/`. To plot your own run instead, point `DATA_DIR`/`ENV` at the `inner_episode_trends_*.npz` produced by the inference step.


# Citation

```bibtex
@inproceedings{moeini2026safe,
  title={Safe In-Context Reinforcement Learning},
  author={Moeini, Amir and Kwon, Minjae and Bozkurt, Alper Kamil and Motai, Yuichi and Chandra, Rohan and Feng, Lu and Zhang, Shangtong},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning},
  year={2026}
}
```


# License

This repository is released under the MIT License. See [LICENSE](LICENSE).


# Acknowledgments

We build upon the [AMAGO](https://github.com/UT-Austin-RPL/amago) framework.
