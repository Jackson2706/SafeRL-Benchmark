"""
Script to count parameters in the darkroom neural network model
"""
import torch
import gymnasium as gym
from gymnasium import spaces
from amago.agent import Agent as AMAGOAgent
from amago.nets.tstep_encoders import FFTstepEncoder
from amago.nets.traj_encoders import TformerTrajEncoder

def count_parameters(model):
    """Count total and trainable parameters in a model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def count_parameters_by_module(model):
    """Count parameters broken down by module"""
    print("\nParameter breakdown by module:")
    print("-" * 80)
    total = 0
    for name, module in model.named_children():
        module_params = sum(p.numel() for p in module.parameters())
        total += module_params
        print(f"{name:30s}: {module_params:>15,d} parameters")
    print("-" * 80)
    print(f"{'Total':30s}: {total:>15,d} parameters")
    return total

def main():
    # Configuration matching crl2_darkroom_config.yaml
    max_seq_len = 1500  # 30 * 50
    embedding_dim = 64
    hidden_dim = 64
    num_layers = 4
    num_heads = 8
    grid_size = 17
    time_limit = 30
    max_inner_episodes = 50
    
    print("=" * 80)
    print("DARKROOM MODEL PARAMETER COUNT")
    print("=" * 80)
    print(f"\nModel Configuration:")
    print(f"  Grid size: {grid_size}x{grid_size}")
    print(f"  Max sequence length: {max_seq_len}")
    print(f"  Embedding dimension: {embedding_dim}")
    print(f"  Hidden dimension: {hidden_dim}")
    print(f"  Number of layers: {num_layers}")
    print(f"  Number of attention heads: {num_heads}")
    print(f"  Time limit: {time_limit}")
    print(f"  Max inner episodes: {max_inner_episodes}")
    
    # Create observation and action spaces manually based on darkroom environment
    print("\nCreating spaces...")
    # DarkRoom observation is position (2,) wrapped with cost_to_go
    obs_space = spaces.Dict({
        'observation': spaces.Box(low=0, high=grid_size-1, shape=(2,), dtype='int32'),
        'cost_to_go': spaces.Box(low=0.0, high=1.5, shape=(), dtype='float32')
    })
    # DarkRoom action space: 5 discrete actions (noop, up, right, down, left)
    action_space = spaces.Discrete(5)
    # RL2 space includes previous action (one-hot encoded) and reward (1,)
    # For Discrete(5): 5 dims for action + 1 dim for reward = 6 dims
    rl2_space = spaces.Box(low=-float('inf'), high=float('inf'), shape=(6,), dtype='float32')
    
    print(f"\nObservation space: {obs_space}")
    print(f"Action space: {action_space}")
    print(f"RL2 space (prev action + reward): {rl2_space}")
    
    # Create the timestep encoder
    print("\nCreating FFTstepEncoder...")
    tstep_encoder = FFTstepEncoder(
        obs_space=obs_space,
        rl2_space=rl2_space,
        n_layers=2,
        d_hidden=hidden_dim,
        d_output=embedding_dim,
    )
    
    tstep_params, _ = count_parameters(tstep_encoder)
    print(f"  Timestep encoder parameters: {tstep_params:,}")
    
    # Create the trajectory encoder (Transformer)
    print("\nCreating TformerTrajEncoder...")
    traj_encoder = TformerTrajEncoder(
        tstep_dim=embedding_dim,
        max_seq_len=max_seq_len,
        d_model=hidden_dim,
        n_heads=num_heads,
        d_ff=hidden_dim * 4,  # Standard Transformer convention
        n_layers=num_layers,
    )
    
    traj_params, _ = count_parameters(traj_encoder)
    print(f"  Trajectory encoder parameters: {traj_params:,}")
    
    # Create actor and critic heads to get full model parameter count
    # The agent also includes actor and critic networks
    print("\nCreating Actor and Critic heads...")
    from amago.nets.actor_critic import Actor, NCritics
    
    # For Discrete(5) action space
    action_dim = 5
    discrete = True
    gammas = torch.Tensor([0.999])  # Default gamma
    
    # Actor head
    actor = Actor(
        state_dim=hidden_dim,
        action_dim=action_dim,
        discrete=discrete,
        gammas=gammas,
    )
    actor_params, _ = count_parameters(actor)
    print(f"  Actor parameters: {actor_params:,}")
    
    # Critic ensemble (4 critics by default)
    critic = NCritics(
        state_dim=hidden_dim,
        action_dim=action_dim,
        discrete=discrete,
        gammas=gammas,
        num_critics=4,  # default
    )
    critic_params, _ = count_parameters(critic)
    print(f"  Critic ensemble parameters: {critic_params:,}")
    
    # Total model parameters
    total_params = tstep_params + traj_params + actor_params + critic_params
    trainable_params = total_params  # All are trainable by default
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS - DARKROOM MODEL")
    print("=" * 80)
    print(f"Timestep Encoder:     {tstep_params:>15,d}")
    print(f"Trajectory Encoder:   {traj_params:>15,d}")
    print(f"Actor Head:           {actor_params:>15,d}")
    print(f"Critic Ensemble:      {critic_params:>15,d}")
    print("-" * 80)
    print(f"Total parameters:     {total_params:>15,d}")
    print(f"Trainable parameters: {trainable_params:>15,d}")
    print("=" * 80)

if __name__ == "__main__":
    main()

