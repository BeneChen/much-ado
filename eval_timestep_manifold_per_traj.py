"""
Experiment 2: Compute manifold adherence for each time step in each trajectory.

This script:
1. Runs trajectories with and without OOD perturbation
2. Computes manifold adherence at each time step
3. Plots manifold adherence over time for each trajectory (one plot per trajectory)
   Each plot contains two lines: one for OOD and one for not OOD
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import hydra
import loguru
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
import matplotlib.pyplot as plt

from mip.agent import TrainingAgent
from mip.config import Config
from mip.datasets.robomimic_dataset import make_dataset
from mip.envs.robomimic.robomimic_env import make_vec_env
from mip.torch_utils import set_seed
from utils import manifold_adherence_normalized

# Save original argv before Hydra processes it
import sys
_original_argv = sys.argv.copy()


def get_dataset_factory(config: Config):
    """Get the appropriate dataset factory based on task configuration."""
    env_name = config.task.env_name.lower()

    if env_name in ["can", "lift", "square", "tool_hang", "transport"]:
        from mip.datasets.robomimic_dataset import make_dataset
        return make_dataset
    elif "pusht" in env_name or "push" in env_name:
        from mip.datasets.pusht_dataset import make_dataset
        return make_dataset
    elif "kitchen" in env_name:
        from mip.datasets.kitchen_dataset import make_dataset
        return make_dataset
    else:
        from mip.datasets.robomimic_dataset import make_dataset
        return make_dataset


def extract_expert_actions(dataset, config=None, num_samples: int = 1000, seed: int = 42) -> np.ndarray:
    """Extract expert actions from dataset for manifold computation.

    Args:
        dataset: Dataset with replay buffer
        config: Config object (optional)
        num_samples: Number of expert actions to sample (default: 1000)
        seed: Random seed for reproducible sampling (default: 42)

    Note: We sample instead of using all data for computational efficiency.
    kNN search on large datasets (e.g., 100k+ samples) would be very slow.
    Using a fixed seed ensures reproducibility across runs.
    """
    replay_buffer = dataset.replay_buffer
    n_samples = min(num_samples, replay_buffer.n_steps)

    # Use fixed seed for reproducibility
    rng = np.random.RandomState(seed)
    indices = rng.choice(replay_buffer.n_steps, n_samples, replace=False)

    actions = replay_buffer["action"][indices]
    loguru.logger.info(f"Raw actions from dataset: shape {actions.shape}")

    # Get act_dim and horizon from config if available
    act_dim = None
    horizon = None
    if config is not None:
        act_dim = getattr(config.task, "act_dim", None)
        horizon = getattr(config.task, "horizon", None)
        loguru.logger.info(f"From config: act_dim={act_dim}, horizon={horizon}")

    # Handle different action shapes
    if actions.ndim == 3:
        # (n_samples, horizon, act_dim) -> (n_samples, act_dim) using first action
        actions = actions[:, 0, :]
        loguru.logger.info(f"After extracting first action from 3D: shape {actions.shape}")
    elif actions.ndim == 2:
        # Check if it's (n_samples, act_dim) or (n_samples, horizon) or (n_samples, horizon*act_dim)
        second_dim = actions.shape[1]

        if act_dim is not None and horizon is not None:
            # We know the expected dimensions
            if second_dim == act_dim:
                # Already correct shape (n_samples, act_dim)
                loguru.logger.info(f"2D actions already correct: shape {actions.shape}")
            elif second_dim == horizon:
                # This is (n_samples, horizon) - we need act_dim, but we only have horizon
                # This shouldn't happen, but if it does, we can't extract act_dim
                loguru.logger.error(
                    f"Unexpected: actions shape is (n_samples, horizon={horizon}), "
                    f"but we need act_dim={act_dim}. Cannot extract single action."
                )
                raise ValueError(f"Cannot extract act_dim from actions with shape {actions.shape}")
            elif second_dim == horizon * act_dim:
                # Flattened: (n_samples, horizon*act_dim) -> reshape -> (n_samples, horizon, act_dim) -> (n_samples, act_dim)
                actions = actions.reshape(n_samples, horizon, act_dim)[:, 0, :]
                loguru.logger.info(f"Reshaped flattened actions: shape {actions.shape}")
            else:
                # Unknown shape, try to infer
                loguru.logger.warning(
                    f"Unknown 2D action shape: {actions.shape}, "
                    f"expected act_dim={act_dim} or horizon*act_dim={horizon*act_dim if horizon else 'unknown'}"
                )
                # If second_dim matches act_dim, use as-is
                if act_dim is not None and second_dim == act_dim:
                    pass
                else:
                    loguru.logger.warning(f"Using actions as-is, may cause dimension mismatch")
        else:
            # No config info, try to infer
            if second_dim > 20:  # Likely flattened (horizon * act_dim)
                loguru.logger.warning(
                    f"Actions appear flattened: shape {actions.shape}. "
                    f"Cannot reshape without act_dim and horizon from config."
                )
            loguru.logger.info(f"Using 2D actions as-is: shape {actions.shape}")
    else:
        raise ValueError(f"Unexpected action shape: {actions.shape}")

    loguru.logger.info(f"Final expert_actions shape: {actions.shape}")
    return actions


def compute_timestep_manifold_adherence(
    action: np.ndarray,
    expert_actions: np.ndarray,
    k: int = 10,
) -> float:
    """Compute manifold adherence for a single action."""
    if action.ndim > 1:
        action = action.flatten()

    # Ensure action has the same dimension as expert_actions
    action_dim = action.shape[0]
    if expert_actions.ndim == 2:
        expert_dim = expert_actions.shape[1]
    else:
        expert_dim = expert_actions.shape[0] if expert_actions.ndim == 1 else expert_actions.shape[-1]

    if action_dim != expert_dim:
        # Try to fix: if expert_actions has more dimensions, truncate to match action_dim
        if expert_actions.ndim == 2 and expert_dim > action_dim:
            # Take first action_dim columns from all samples
            expert_actions = expert_actions[:, :action_dim]
        elif expert_actions.ndim == 2 and expert_dim < action_dim:
            # Pad action to match expert_dim
            action = action[:expert_dim]
            loguru.logger.info(f"Truncated action to shape: {action.shape}")
        else:
            loguru.logger.error(
                f"Cannot fix dimension mismatch. Action: {action.shape}, Expert: {expert_actions.shape}"
            )
            return np.nan

    # Ensure expert_actions is 2D for NearestNeighbors
    if expert_actions.ndim == 1:
        expert_actions = expert_actions.reshape(-1, 1)
    elif expert_actions.ndim != 2:
        loguru.logger.error(f"expert_actions must be 2D, got shape: {expert_actions.shape}")
        return np.nan

    action_reshaped = action.reshape(1, -1)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
    nbrs.fit(expert_actions)
    distances, indices = nbrs.kneighbors(action_reshaped)

    neighbor_actions = expert_actions[indices[0]].T  # (act_dim, k)

    try:
        metrics = manifold_adherence_normalized(
            neighbor_actions, action, method="svd", svd_tol=1e-3
        )
        return metrics["abs_residual"]
    except Exception as e:
        loguru.logger.warning(f"Error computing manifold adherence: {e}")
        return np.nan


def perturb_observation(obs: np.ndarray, noise_scale: float = 0.1) -> np.ndarray:
    """Add noise to observation for OOD perturbation."""
    if isinstance(obs, dict):
        perturbed = {}
        for k, v in obs.items():
            noise = np.random.normal(0, noise_scale, v.shape)
            perturbed[k] = v + noise
        return perturbed
    else:
        noise = np.random.normal(0, noise_scale, obs.shape)
        return obs + noise


def run_trajectory_with_manifold(
    agent: TrainingAgent,
    envs,
    dataset,
    config: Config,
    num_episodes: int = 10,
    num_steps: int = 1,
    expert_actions: np.ndarray = None,
    k: int = 10,
    use_ood_perturbation: bool = False,
    noise_scale: float = 0.1,
) -> List[Dict]:
    """Run trajectories and compute manifold adherence at each time step."""
    agent.eval()

    trajectories = []
    num_envs = config.task.num_envs
    episodes_per_batch = max(1, num_episodes // num_envs)

    for batch_idx in tqdm(range(episodes_per_batch), desc=f"Running trajectories (OOD={use_ood_perturbation})"):
        obs, _ = envs.reset()
        episode_rewards = [0.0] * num_envs
        t = 0

        # Initialize trajectory data for each env
        traj_data = [{
            "manifold_losses": [],
            "timesteps": [],
            "actions": [],
        } for _ in range(num_envs)]

        while t < config.task.max_episode_steps:
            # Apply OOD perturbation if requested
            if use_ood_perturbation:
                obs = perturb_observation(obs, noise_scale=noise_scale)

            # Prepare observation
            if config.task.obs_type == "state":
                obs_normalized = dataset.normalizer["obs"]["state"].normalize(
                    obs.astype(np.float32)
                )
                obs_tensor = torch.tensor(
                    obs_normalized, device=config.optimization.device, dtype=torch.float32
                )
                obs_dict = {"state": obs_tensor}
            else:
                obs_dict = {}
                for o in obs:
                    obs_normalized = dataset.normalizer["obs"][o].normalize(
                        obs[o].astype(np.float32)
                    )
                    obs_tensor = torch.tensor(
                        obs_normalized, device=config.optimization.device, dtype=torch.float32
                    )
                    obs_dict[o] = obs_tensor

            # Sample action
            act_0 = torch.randn(
                (num_envs, config.task.horizon, config.task.act_dim),
                device=config.optimization.device,
            )

            with torch.no_grad():
                act_normed = agent.sample(
                    act_0=act_0,
                    obs=obs_dict,
                    num_steps=num_steps,
                    use_ema=True,
                )

            # Unnormalize action
            act_normed_np = act_normed.detach().cpu().numpy()
            act_normed_np = act_normed_np[:, config.task.obs_steps - 1:config.task.obs_steps - 1 + config.task.act_steps, :]
            act = dataset.normalizer["action"].unnormalize(act_normed_np)

            if hasattr(config.task, "abs_action") and config.task.abs_action:
                if hasattr(dataset, "undo_transform_action"):
                    act = dataset.undo_transform_action(act)

            # Compute manifold adherence for each env at this timestep
            for i in range(num_envs):
                if expert_actions is not None:
                    # Use first action in the sequence
                    if act.ndim == 3:
                        # (num_envs, act_steps, act_dim) -> (act_dim,)
                        action_at_timestep = act[i, 0, :]
                    elif act.ndim == 2:
                        # (num_envs, act_dim) -> (act_dim,)
                        action_at_timestep = act[i, :]
                    else:
                        loguru.logger.warning(f"Unexpected act shape: {act.shape}, using flatten")
                        action_at_timestep = act[i].flatten()

                    # Ensure action is 1D
                    if action_at_timestep.ndim > 1:
                        action_at_timestep = action_at_timestep.flatten()
                    manifold_loss = compute_timestep_manifold_adherence(
                        action_at_timestep, expert_actions, k=k
                    )
                    traj_data[i]["manifold_losses"].append(manifold_loss)
                    traj_data[i]["timesteps"].append(t)
                    traj_data[i]["actions"].append(action_at_timestep.tolist())

            # Execute action
            obs, reward, terminated, truncated, info = envs.step(act)
            episode_rewards += reward
            t += config.task.act_steps

        # Store trajectory data
        for i in range(num_envs):
            trajectories.append({
                "manifold_losses": traj_data[i]["manifold_losses"],
                "timesteps": traj_data[i]["timesteps"],
                "success": 1.0 if episode_rewards[i] > 0 else 0.0,
                "reward": float(episode_rewards[i]),
            })

    return trajectories


def plot_single_trajectory(
    traj_no_ood: Dict,
    traj_with_ood: Dict,
    save_path: str,
    policy_name: str = "Policy",
    traj_idx: int = 0,
):
    """Plot manifold adherence over time for a single trajectory with both OOD and no OOD lines."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Determine success status (use no_ood trajectory's success status)
    success = traj_no_ood["success"]
    success_label = "success" if success > 0 else "fail"

    # Plot no OOD line
    timesteps_no_ood = traj_no_ood["timesteps"]
    manifold_losses_no_ood = traj_no_ood["manifold_losses"]

    valid_mask_no_ood = ~np.isnan(manifold_losses_no_ood)
    if valid_mask_no_ood.sum() > 0:
        valid_timesteps_no_ood = np.array(timesteps_no_ood)[valid_mask_no_ood]
        valid_losses_no_ood = np.array(manifold_losses_no_ood)[valid_mask_no_ood]

        ax.plot(
            valid_timesteps_no_ood,
            valid_losses_no_ood,
            color='blue',
            alpha=0.7,
            linewidth=2,
            label='No OOD',
            marker='o',
            markersize=3,
        )

    # Plot with OOD line
    timesteps_with_ood = traj_with_ood["timesteps"]
    manifold_losses_with_ood = traj_with_ood["manifold_losses"]

    valid_mask_with_ood = ~np.isnan(manifold_losses_with_ood)
    if valid_mask_with_ood.sum() > 0:
        valid_timesteps_with_ood = np.array(timesteps_with_ood)[valid_mask_with_ood]
        valid_losses_with_ood = np.array(manifold_losses_with_ood)[valid_mask_with_ood]

        ax.plot(
            valid_timesteps_with_ood,
            valid_losses_with_ood,
            color='red',
            alpha=0.7,
            linewidth=2,
            label='With OOD',
            marker='s',
            markersize=3,
        )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Manifold Loss (Off-manifold Norm)", fontsize=12)
    title = f"Trajectory {traj_idx + 1} - {policy_name} ({success_label.upper()})"
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    loguru.logger.info(f"Saved plot to {save_path}")
    plt.close()


def main_impl(config: Config, args):
    """Main evaluation function implementation."""
    set_seed(args.seed)

    device = config.optimization.device
    loguru.logger.info(f"Using device: {device}")

    # Load dataset
    loguru.logger.info("Loading dataset...")
    make_dataset_fn = get_dataset_factory(config)
    dataset = make_dataset_fn(config.task, mode="train")

    # Auto-detect obs_dim
    if config.task.obs_type == "state":
        if "state" in dataset.normalizer["obs"]:
            obs_key = "state"
            sample_obs = dataset.replay_buffer["obs"][0] if "obs" in dataset.replay_buffer else dataset.replay_buffer["state"][0]
            if sample_obs.ndim > 1:
                actual_obs_dim = sample_obs.shape[-1]
            else:
                actual_obs_dim = sample_obs.shape[0]
            config.task.obs_dim = actual_obs_dim
        else:
            obs_key = list(dataset.normalizer["obs"].keys())[0]
            sample_obs = dataset.replay_buffer[obs_key][0]
            if sample_obs.ndim > 1:
                actual_obs_dim = sample_obs.shape[-1]
            else:
                actual_obs_dim = sample_obs.shape[0]
            config.task.obs_dim = actual_obs_dim
    else:
        config.task.obs_dim = config.network.emb_dim
        obs_key = list(dataset.normalizer["obs"].keys())[0]

    loguru.logger.info(f"Using obs_dim: {config.task.obs_dim}")

    # Extract expert actions
    loguru.logger.info("Extracting expert actions...")
    expert_actions = extract_expert_actions(dataset, config=config, num_samples=args.num_expert_samples, seed=args.seed)
    loguru.logger.info(f"Extracted {len(expert_actions)} expert actions (using seed={args.seed} for reproducibility)")

    # Setup environment
    loguru.logger.info("Setting up environment...")
    envs = make_vec_env(config.task, seed=args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate each policy
    for policy_name, model_path in [("MIP", args.mip_model_path), ("Flow", args.flow_model_path)]:
        if model_path is None or model_path == "None":
            continue

        loguru.logger.info(f"=" * 80)
        loguru.logger.info(f"Evaluating {policy_name} policy...")
        loguru.logger.info(f"=" * 80)

        agent = TrainingAgent(config)
        agent.load(model_path, load_optimizer=False)
        agent.eval()

        # Run without OOD perturbation
        loguru.logger.info("Running trajectories without OOD perturbation...")
        trajectories_no_ood = run_trajectory_with_manifold(
            agent=agent,
            envs=envs,
            dataset=dataset,
            config=config,
            num_episodes=args.num_episodes,
            num_steps=args.num_steps,
            expert_actions=expert_actions,
            k=args.k,
            use_ood_perturbation=False,
        )

        # Run with OOD perturbation
        loguru.logger.info("Running trajectories with OOD perturbation...")
        trajectories_with_ood = run_trajectory_with_manifold(
            agent=agent,
            envs=envs,
            dataset=dataset,
            config=config,
            num_episodes=args.num_episodes,
            num_steps=args.num_steps,
            expert_actions=expert_actions,
            k=args.k,
            use_ood_perturbation=True,
            noise_scale=args.noise_scale,
        )

        loguru.logger.info(f"Generated {len(trajectories_no_ood)} trajectories (no OOD) and {len(trajectories_with_ood)} trajectories (with OOD)")

        # Create subdirectory for this policy
        policy_output_dir = output_dir / policy_name.lower()
        policy_output_dir.mkdir(parents=True, exist_ok=True)

        # Plot each trajectory separately
        num_trajectories = min(len(trajectories_no_ood), len(trajectories_with_ood))
        for i in tqdm(range(num_trajectories), desc="Plotting trajectories"):
            traj_no_ood = trajectories_no_ood[i]
            traj_with_ood = trajectories_with_ood[i]

            # Determine success status for filename
            success = traj_no_ood["success"]
            success_label = "success" if success > 0 else "fail"

            # Create filename with success/fail label
            plot_filename = f"traj_{i+1:03d}_{success_label}.png"
            plot_path = policy_output_dir / plot_filename

            plot_single_trajectory(
                traj_no_ood=traj_no_ood,
                traj_with_ood=traj_with_ood,
                save_path=str(plot_path),
                policy_name=policy_name,
                traj_idx=i,
            )

        # Save results
        results_file = policy_output_dir / f"timestep_manifold_{policy_name.lower()}.json"
        with open(results_file, 'w') as f:
            json.dump({
                "no_ood": [
                    {
                        "manifold_losses": [float(x) if not np.isnan(x) else None for x in t["manifold_losses"]],
                        "timesteps": t["timesteps"],
                        "success": t["success"],
                        "reward": t["reward"],
                    }
                    for t in trajectories_no_ood
                ],
                "with_ood": [
                    {
                        "manifold_losses": [float(x) if not np.isnan(x) else None for x in t["manifold_losses"]],
                        "timesteps": t["timesteps"],
                        "success": t["success"],
                        "reward": t["reward"],
                    }
                    for t in trajectories_with_ood
                ],
            }, f, indent=2)

        loguru.logger.info(f"Results saved to {results_file}")
        loguru.logger.info(f"Plots saved to {policy_output_dir}")


if __name__ == "__main__":
    import sys
    from hydra.core.global_hydra import GlobalHydra

    original_argv = sys.argv.copy()
    argparse_args = []
    hydra_overrides = []
    config_name = "main"

    if '--' in original_argv:
        separator_idx = original_argv.index('--')
        argparse_args = original_argv[separator_idx + 1:]
        i = 1
        while i < separator_idx:
            arg = original_argv[i]
            if arg.startswith('--config-name'):
                if '=' in arg:
                    config_name = arg.split('=', 1)[1]
                elif i + 1 < separator_idx:
                    config_name = original_argv[i + 1]
                    i += 1
            elif '=' in arg:
                hydra_overrides.append(arg)
            i += 1
    else:
        i = 1
        while i < len(original_argv):
            arg = original_argv[i]
            if arg.startswith('--config-name'):
                if '=' in arg:
                    config_name = arg.split('=', 1)[1]
                elif i + 1 < len(original_argv):
                    config_name = original_argv[i + 1]
                    i += 1
            elif arg.startswith('--') and '=' not in arg:
                argparse_args.append(arg)
            elif '=' in arg:
                hydra_overrides.append(arg)
            i += 1

    parser = argparse.ArgumentParser()
    parser.add_argument("--mip_model_path", type=str, default=None, help="Path to MIP model")
    parser.add_argument("--flow_model_path", type=str, default=None, help="Path to flow model")
    parser.add_argument("--num_episodes", type=int, default=20, help="Number of episodes to run")
    parser.add_argument("--num_steps", type=int, default=1, help="Number of sampling steps")
    parser.add_argument("--num_expert_samples", type=int, default=1000, help="Number of expert actions for manifold")
    parser.add_argument("--k", type=int, default=10, help="Number of kNN neighbors")
    parser.add_argument("--noise_scale", type=float, default=0.1, help="OOD perturbation noise scale")
    parser.add_argument("--output_dir", type=str, default="eval_results/timestep_manifold_per_traj", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argparse_args)

    GlobalHydra.instance().clear()
    from hydra import initialize, compose

    with initialize(config_path="examples/configs", version_base=None):
        config = compose(config_name=config_name, overrides=hydra_overrides)
        config = Config(**config)
        main_impl(config, args)
