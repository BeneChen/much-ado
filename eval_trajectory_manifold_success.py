"""
Experiment 1: Evaluate manifold adherence for each trajectory and correlate with success rate.

This script:
1. Runs trajectories using trained policies
2. Computes manifold adherence for each trajectory
3. Correlates manifold adherence with success/failure
4. Plots success rate vs manifold loss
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
from mip.dataset_utils import loop_dataloader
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


def extract_expert_actions(dataset, num_samples: int = 1000) -> np.ndarray:
    """Extract expert actions from dataset for manifold computation."""
    replay_buffer = dataset.replay_buffer
    n_samples = min(num_samples, replay_buffer.n_steps)
    indices = np.random.choice(replay_buffer.n_steps, n_samples, replace=False)

    actions = replay_buffer["action"][indices]  # (n_samples, horizon, act_dim) or (n_samples, act_dim)

    # Flatten to (n_samples, act_dim)
    if actions.ndim == 3:
        actions = actions[:, 0, :]  # Use first action in sequence
    elif actions.ndim == 2:
        pass
    else:
        raise ValueError(f"Unexpected action shape: {actions.shape}")

    return actions


def compute_trajectory_manifold_adherence(
    trajectory_actions: np.ndarray,
    expert_actions: np.ndarray,
    k: int = 10,
) -> float:
    """Compute average manifold adherence for a trajectory."""
    if len(trajectory_actions) == 0:
        return np.nan

    # Flatten trajectory actions if needed
    if trajectory_actions.ndim > 2:
        trajectory_actions = trajectory_actions.reshape(-1, trajectory_actions.shape[-1])

    off_manifold_norms = []

    for action in trajectory_actions:
        # Find k nearest neighbors
        action_reshaped = action.reshape(1, -1)
        nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
        nbrs.fit(expert_actions)
        distances, indices = nbrs.kneighbors(action_reshaped)

        neighbor_actions = expert_actions[indices[0]].T  # (act_dim, k)

        # Compute manifold adherence
        try:
            metrics = manifold_adherence_normalized(
                neighbor_actions, action, method="svd", svd_tol=1e-3
            )
            off_manifold_norms.append(metrics["abs_residual"])
        except Exception as e:
            loguru.logger.warning(f"Error computing manifold adherence: {e}")
            continue

    return np.mean(off_manifold_norms) if off_manifold_norms else np.nan


def run_trajectory_evaluation(
    agent: TrainingAgent,
    envs,
    dataset,
    config: Config,
    num_episodes: int = 100,
    num_steps: int = 1,
    expert_actions: np.ndarray = None,
    k: int = 10,
) -> Tuple[List[float], List[bool]]:
    """Run trajectories and compute manifold adherence for each."""
    agent.eval()

    manifold_losses = []
    successes = []

    num_envs = config.task.num_envs
    # Calculate how many batches we need to run to get num_episodes total
    episodes_per_batch = (num_episodes + num_envs - 1) // num_envs  # Ceiling division

    loguru.logger.info(f"Running {num_episodes} episodes with {num_envs} parallel envs")
    loguru.logger.info(f"Will run {episodes_per_batch} batches ({episodes_per_batch * num_envs} total trajectories)")

    for batch_idx in tqdm(range(episodes_per_batch), desc="Running trajectories"):
        obs, _ = envs.reset()
        episode_rewards = [0.0] * num_envs
        episode_actions = [[] for _ in range(num_envs)]
        t = 0

        while t < config.task.max_episode_steps:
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
                for k in obs:
                    obs_normalized = dataset.normalizer["obs"][k].normalize(
                        obs[k].astype(np.float32)
                    )
                    obs_tensor = torch.tensor(
                        obs_normalized, device=config.optimization.device, dtype=torch.float32
                    )
                    obs_dict[k] = obs_tensor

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

            # Store actions
            act_normed_np = act_normed.detach().cpu().numpy()
            for i in range(num_envs):
                episode_actions[i].append(act_normed_np[i])

            # Unnormalize and execute
            act_normed_np = act_normed_np[:, config.task.obs_steps - 1:config.task.obs_steps - 1 + config.task.act_steps, :]
            act = dataset.normalizer["action"].unnormalize(act_normed_np)

            if hasattr(config.task, "abs_action") and config.task.abs_action:
                if hasattr(dataset, "undo_transform_action"):
                    act = dataset.undo_transform_action(act)

            obs, reward, terminated, truncated, info = envs.step(act)
            episode_rewards += reward
            t += config.task.act_steps

        # Compute success and manifold adherence for each episode
        # Only process up to num_episodes total
        trajectories_in_batch = min(num_envs, num_episodes - len(successes))

        for i in range(trajectories_in_batch):
            success = 1.0 if episode_rewards[i] > 0 else 0.0
            successes.append(success)

            # Compute manifold adherence
            if expert_actions is not None and len(episode_actions[i]) > 0:
                traj_actions = np.array(episode_actions[i])  # (T, act_steps, act_dim)
                manifold_loss = compute_trajectory_manifold_adherence(
                    traj_actions, expert_actions, k=k
                )
                manifold_losses.append(manifold_loss)
            else:
                manifold_losses.append(np.nan)

        # Stop if we've reached the desired number of episodes
        if len(successes) >= num_episodes:
            break

    loguru.logger.info(f"Completed {len(successes)} trajectories")
    return manifold_losses, successes


def plot_success_vs_manifold(
    manifold_losses: List[float],
    successes: List[bool],
    save_path: str,
    policy_name: str = "Policy",
):
    """Plot success rate vs manifold loss using smoothed methods."""
    # Filter out NaN values
    valid_indices = ~np.isnan(manifold_losses)
    valid_manifold = np.array(manifold_losses)[valid_indices]
    valid_success = np.array(successes)[valid_indices]

    if len(valid_manifold) == 0:
        loguru.logger.warning("No valid manifold loss values to plot")
        return

    # Sort by manifold loss for smoothing
    sort_indices = np.argsort(valid_manifold)
    sorted_manifold = valid_manifold[sort_indices]
    sorted_success = valid_success[sort_indices]

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Scatter plot (with jitter for better visibility)
    jitter = np.random.normal(0, 0.02, size=len(valid_success))
    ax.scatter(
        valid_manifold,
        valid_success + jitter,
        alpha=0.3,
        s=20,
        label="Individual trajectories",
        zorder=1
    )

    # Method 1: Quantile-based bins (ensures each bin has similar number of samples)
    n_quantiles = 20
    quantiles = np.linspace(0, 100, n_quantiles + 1)
    quantile_values = np.percentile(sorted_manifold, quantiles)

    quantile_centers = []
    quantile_success_rates = []
    quantile_counts = []

    for i in range(n_quantiles):
        if i == 0:
            mask = sorted_manifold <= quantile_values[i + 1]
        elif i == n_quantiles - 1:
            mask = sorted_manifold >= quantile_values[i]
        else:
            mask = (sorted_manifold >= quantile_values[i]) & (sorted_manifold < quantile_values[i + 1])

        if mask.sum() > 0:
            quantile_centers.append(sorted_manifold[mask].mean())
            quantile_success_rates.append(sorted_success[mask].mean())
            quantile_counts.append(mask.sum())

    # Plot quantile-based bins
    ax.plot(
        quantile_centers,
        quantile_success_rates,
        'o-', linewidth=2, markersize=8, label="Quantile-binned success rate", zorder=3
    )

    # Method 2: Moving average with fixed window size
    window_size = max(10, len(sorted_manifold) // 20)  # Adaptive window size
    if window_size < len(sorted_manifold):
        # Use convolution for moving average
        kernel = np.ones(window_size) / window_size
        smoothed_success = np.convolve(sorted_success.astype(float), kernel, mode='valid')
        smoothed_manifold = np.convolve(sorted_manifold, kernel, mode='valid')

        ax.plot(
            smoothed_manifold,
            smoothed_success,
            '-', linewidth=2.5, alpha=0.8, label=f"Moving average (window={window_size})", zorder=2
        )

    # Method 3: Local regression (LOESS-like) using scipy if available
    try:
        from scipy.interpolate import UnivariateSpline

        # Use spline smoothing
        # Only use points with enough neighbors to avoid overfitting
        if len(sorted_manifold) > 30:
            # Use smoothing factor based on data size
            smoothing_factor = len(sorted_manifold) * 0.1
            spline = UnivariateSpline(
                sorted_manifold,
                sorted_success.astype(float),
                s=smoothing_factor,
                k=3  # cubic spline
            )
            smooth_x = np.linspace(sorted_manifold.min(), sorted_manifold.max(), 100)
            smooth_y = spline(smooth_x)

            ax.plot(
                smooth_x,
                smooth_y,
                '--', linewidth=2, alpha=0.7, label="Spline smoothing", zorder=2
            )
    except ImportError:
        loguru.logger.info("scipy not available, skipping spline smoothing")

    ax.set_xlabel("Manifold Loss (Off-manifold Norm)", fontsize=12)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_title(f"Success Rate vs Manifold Loss - {policy_name}", fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)  # Slight padding for jitter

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

    # Auto-detect obs_dim (same as training script)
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

    # Extract expert actions for manifold computation
    loguru.logger.info("Extracting expert actions...")
    expert_actions = extract_expert_actions(dataset, num_samples=args.num_expert_samples)
    loguru.logger.info(f"Extracted {len(expert_actions)} expert actions")

    # Setup environment
    loguru.logger.info("Setting up environment...")
    envs = make_vec_env(config.task, seed=args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate each policy
    results = {}

    for policy_name, model_path in [("MIP", args.mip_model_path), ("Flow", args.flow_model_path)]:
        if model_path is None or model_path == "None":
            continue

        loguru.logger.info(f"=" * 80)
        loguru.logger.info(f"Evaluating {policy_name} policy...")
        loguru.logger.info(f"=" * 80)

        agent = TrainingAgent(config)
        agent.load(model_path, load_optimizer=False)
        agent.eval()

        # Run trajectories
        manifold_losses, successes = run_trajectory_evaluation(
            agent=agent,
            envs=envs,
            dataset=dataset,
            config=config,
            num_episodes=args.num_episodes,
            num_steps=args.num_steps,
            expert_actions=expert_actions,
            k=args.k,
        )

        # Store results
        results[policy_name] = {
            "manifold_losses": manifold_losses,
            "successes": successes,
        }

        # Plot
        plot_path = output_dir / f"success_vs_manifold_{policy_name.lower()}.png"
        plot_success_vs_manifold(
            manifold_losses, successes, str(plot_path), policy_name
        )

    # Save results
    results_file = output_dir / "trajectory_manifold_success.json"
    with open(results_file, 'w') as f:
        json.dump({
            k: {
                "manifold_losses": [float(x) if not np.isnan(x) else None for x in v["manifold_losses"]],
                "successes": [bool(x) for x in v["successes"]],
            }
            for k, v in results.items()
        }, f, indent=2)

    loguru.logger.info(f"Results saved to {results_file}")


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
    parser.add_argument("--num_episodes", type=int, default=100, help="Number of episodes to run")
    parser.add_argument("--num_steps", type=int, default=1, help="Number of sampling steps")
    parser.add_argument("--num_expert_samples", type=int, default=1000, help="Number of expert actions for manifold")
    parser.add_argument("--k", type=int, default=10, help="Number of kNN neighbors")
    parser.add_argument("--output_dir", type=str, default="eval_results/trajectory_manifold_success", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argparse_args)

    GlobalHydra.instance().clear()
    from hydra import initialize, compose

    with initialize(config_path="examples/configs", version_base=None):
        config = compose(config_name=config_name, overrides=hydra_overrides)
        config = Config(**config)
        main_impl(config, args)
