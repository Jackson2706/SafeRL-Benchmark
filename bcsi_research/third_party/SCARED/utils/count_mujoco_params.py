"""
Script to count parameters in the MuJoCo neural network model
"""
import torch
import gymnasium as gym
from gymnasium import spaces
from amago.nets.tstep_encoders import FFTstepEncoder
from amago.nets.traj_encoders import TformerTrajEncoder
from amago.nets.actor_critic import Actor, NCritics

def count_parameters(model):
    """Count total and trainable parameters in a model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def main():
    # Configuration matching crl2_velocity_config.yaml
    max_seq_len = 5000  # 500 * 10
    embedding_dim = 64
    hidden_dim = 64
    num_layers = 4
    num_heads = 8
    time_limit = 500
    max_inner_episodes = 10
    env_name = "SafetyAntVelocity-v1"
    
    print("=" * 80)
    print("MUJOCO MODEL PARAMETER COUNT")
    print("=" * 80)
    print(f"\nModel Configuration:")
    print(f"  Environment: {env_name}")
    print(f"  Max sequence length: {max_seq_len}")
    print(f"  Embedding dimension: {embedding_dim}")
    print(f"  Hidden dimension: {hidden_dim}")
    print(f"  Number of layers: {num_layers}")
    print(f"  Number of attention heads: {num_heads}")
    print(f"  Time limit: {time_limit}")
    print(f"  Max inner episodes: {max_inner_episodes}")
    
    # Create observation and action spaces based on SafetyAntVelocity
    print("\nCreating spaces for SafetyAnt environment...")
    
    # SafetyAnt has:
    # - observation: 29-dim state (without lidar) or 45-dim (with lidar)
    # - action: 8-dim continuous (actuators for 8 joints)
    # Using without lidar (default in config)
    obs_dim = 29
    action_dim = 8
    
    obs_space = spaces.Dict({
        'observation': spaces.Box(low=-float('inf'), high=float('inf'), shape=(obs_dim,), dtype='float32'),
        'cost_to_go': spaces.Box(low=0.0, high=20.0, shape=(), dtype='float32')
    })
    action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype='float32')
    
    # RL2 space includes previous action (8 dims) and reward (1 dim) = 9 dims
    rl2_space = spaces.Box(low=-float('inf'), high=float('inf'), shape=(action_dim + 1,), dtype='float32')
    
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
    
    # Create actor and critic heads
    print("\nCreating Actor and Critic heads...")
    
    # For continuous action space (Box)
    discrete = False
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
    trainable_params = total_params
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS - MUJOCO MODEL")
    print("=" * 80)
    print(f"Timestep Encoder:     {tstep_params:>15,d}")
    print(f"Trajectory Encoder:   {traj_params:>15,d}")
    print(f"Actor Head:           {actor_params:>15,d}")
    print(f"Critic Ensemble:      {critic_params:>15,d}")
    print("-" * 80)
    print(f"Total parameters:     {total_params:>15,d}")
    print(f"Trainable parameters: {trainable_params:>15,d}")
    print("=" * 80)
    
    # Compare with Darkroom
    print("\nComparison with Darkroom model:")
    darkroom_params = 633_737
    print(f"  Darkroom total:  {darkroom_params:>15,d}")
    print(f"  MuJoCo total:    {total_params:>15,d}")
    print(f"  Difference:      {total_params - darkroom_params:>15,d} ({((total_params/darkroom_params - 1) * 100):.1f}% more)")

if __name__ == "__main__":
    main()

