"""
Simple experiment: Sort trajectories by manifold loss and visualize success/failure.

This script:
1. Runs trajectories and computes manifold adherence
2. Sorts trajectories by manifold loss (smallest to largest)
3. Creates a bar plot showing success/failure for each trajectory
"""

import argparse
import json
import os
import shutil
import psutil
import gc
from pathlib import Path
from typing import Dict, List, Tuple, Optional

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


def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics in GB."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()

    # System memory
    system_mem = psutil.virtual_memory()

    return {
        "process_rss_gb": mem_info.rss / (1024 ** 3),  # Resident Set Size
        "process_vms_gb": mem_info.vms / (1024 ** 3),  # Virtual Memory Size
        "system_available_gb": system_mem.available / (1024 ** 3),
        "system_used_percent": system_mem.percent,
        "system_total_gb": system_mem.total / (1024 ** 3),
    }


def get_disk_usage(path: str) -> Dict[str, float]:
    """Get disk usage statistics in GB."""
    stat = shutil.disk_usage(path)
    return {
        "total_gb": stat.total / (1024 ** 3),
        "used_gb": stat.used / (1024 ** 3),
        "free_gb": stat.free / (1024 ** 3),
        "used_percent": (stat.used / stat.total) * 100,
    }


def check_memory_threshold(warning_threshold_gb: float = 20.0,
                          critical_threshold_gb: float = 30.0,
                          system_warning_percent: float = 85.0,
                          system_critical_percent: float = 95.0) -> Tuple[bool, str]:
    """
    Check if memory usage exceeds thresholds.
    Returns (is_safe, warning_message)
    """
    mem_usage = get_memory_usage()
    warnings = []

    # Check process memory
    if mem_usage["process_rss_gb"] > critical_threshold_gb:
        return False, f"CRITICAL: Process memory usage ({mem_usage['process_rss_gb']:.2f} GB) exceeds critical threshold ({critical_threshold_gb} GB)"
    elif mem_usage["process_rss_gb"] > warning_threshold_gb:
        warnings.append(f"WARNING: Process memory usage ({mem_usage['process_rss_gb']:.2f} GB) exceeds warning threshold ({warning_threshold_gb} GB)")

    # Check system memory
    if mem_usage["system_used_percent"] > system_critical_percent:
        return False, f"CRITICAL: System memory usage ({mem_usage['system_used_percent']:.1f}%) exceeds critical threshold ({system_critical_percent}%)"
    elif mem_usage["system_used_percent"] > system_warning_percent:
        warnings.append(f"WARNING: System memory usage ({mem_usage['system_used_percent']:.1f}%) exceeds warning threshold ({system_warning_percent}%)")

    if warnings:
        return True, "; ".join(warnings)
    return True, ""


def check_disk_threshold(path: str,
                        warning_percent: float = 85.0,
                        critical_percent: float = 95.0,
                        min_free_gb: float = 5.0) -> Tuple[bool, str]:
    """
    Check if disk usage exceeds thresholds.
    Returns (is_safe, warning_message)
    """
    disk_usage = get_disk_usage(path)
    warnings = []

    # Check disk usage percentage
    if disk_usage["used_percent"] > critical_percent:
        return False, f"CRITICAL: Disk usage ({disk_usage['used_percent']:.1f}%) exceeds critical threshold ({critical_percent}%)"
    elif disk_usage["used_percent"] > warning_percent:
        warnings.append(f"WARNING: Disk usage ({disk_usage['used_percent']:.1f}%) exceeds warning threshold ({warning_percent}%)")

    # Check free space
    if disk_usage["free_gb"] < min_free_gb:
        return False, f"CRITICAL: Disk free space ({disk_usage['free_gb']:.2f} GB) below minimum ({min_free_gb} GB)"

    if warnings:
        return True, "; ".join(warnings)
    return True, ""


def estimate_image_memory_usage(config: Config, num_episodes: int, num_envs: int) -> float:
    """Estimate memory usage for image-based policies in GB."""
    if config.task.obs_type == "state":
        return 0.0

    # Estimate image size (assuming typical 84x84x3 or 224x224x3)
    # Get image keys from config
    if hasattr(config.task, "shape_meta") and "obs" in config.task.shape_meta:
        image_keys = [k for k, v in config.task.shape_meta["obs"].items()
                     if v.get("type") == "rgb"]
        if not image_keys:
            return 0.0

        # Assume average image size (conservative estimate)
        # For tool_hang: typically 84x84x3 or 240x240x3
        # Estimate: 240x240x3 = 172800 bytes per image
        bytes_per_image = 240 * 240 * 3 * 4  # float32 = 4 bytes
        images_per_obs = len(image_keys)

        # Memory per step: obs_steps * num_envs * images_per_obs * bytes_per_image
        obs_steps = getattr(config.task, "obs_steps", 2)
        bytes_per_step = obs_steps * num_envs * images_per_obs * bytes_per_image

        # Memory for all episodes (conservative: store all actions)
        horizon = getattr(config.task, "horizon", 16)
        act_dim = getattr(config.task, "act_dim", 7)
        bytes_per_action = horizon * act_dim * 4  # float32

        max_episode_steps = getattr(config.task, "max_episode_steps", 200)
        steps_per_episode = max_episode_steps // getattr(config.task, "act_steps", 1)

        # Total: observations + actions + intermediate tensors (2x overhead)
        total_bytes = (
            bytes_per_step * steps_per_episode * num_episodes +
            bytes_per_action * steps_per_episode * num_episodes
        ) * 2  # 2x overhead for intermediate computations

        return total_bytes / (1024 ** 3)

    return 0.0


def log_memory_status(context: str = ""):
    """Log current memory and disk status."""
    mem_usage = get_memory_usage()
    disk_usage = get_disk_usage(".")

    loguru.logger.info(f"{'='*60}")
    loguru.logger.info(f"Memory & Disk Status {context}")
    loguru.logger.info(f"{'='*60}")
    loguru.logger.info(f"Process Memory: {mem_usage['process_rss_gb']:.2f} GB RSS, {mem_usage['process_vms_gb']:.2f} GB VMS")
    loguru.logger.info(f"System Memory: {mem_usage['system_used_percent']:.1f}% used ({mem_usage['system_available_gb']:.2f} GB available / {mem_usage['system_total_gb']:.2f} GB total)")
    loguru.logger.info(f"Disk: {disk_usage['used_percent']:.1f}% used ({disk_usage['free_gb']:.2f} GB free / {disk_usage['total_gb']:.2f} GB total)")
    loguru.logger.info(f"{'='*60}")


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

    actions = replay_buffer["action"][indices]

    if actions.ndim == 3:
        actions = actions[:, 0, :]
    elif actions.ndim == 2:
        pass
    else:
        raise ValueError(f"Unexpected action shape: {actions.shape}")

    return actions


def compute_trajectory_manifold_adherence(
    trajectory_actions: np.ndarray,
    expert_actions: np.ndarray,
    k: int = 10,
    t_range: Tuple[int, int] = (10, 50),
) -> float:
    """Compute average manifold adherence for a trajectory."""
    if len(trajectory_actions) == 0:
        return np.nan

    if trajectory_actions.ndim > 2:
        trajectory_actions = trajectory_actions.reshape(-1, trajectory_actions.shape[-1])

    off_manifold_norms = []

    for action in trajectory_actions:
        action_reshaped = action.reshape(1, -1)
        nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
        nbrs.fit(expert_actions)
        distances, indices = nbrs.kneighbors(action_reshaped)

        neighbor_actions = expert_actions[indices[0]].T

        try:
            metrics = manifold_adherence_normalized(
                neighbor_actions, action, method="svd", svd_tol=1e-3
            )
            off_manifold_norms.append(metrics["abs_residual"])
        except Exception as e:
            loguru.logger.warning(f"Error computing manifold adherence: {e}")
            continue
    if off_manifold_norms and len(off_manifold_norms) < t_range[1]:
        loguru.logger.warning(f"Not enough timesteps to compute manifold adherence for t_range {t_range}")
        return np.nan
    return np.mean(off_manifold_norms[t_range[0]:t_range[1]])


def run_trajectory_evaluation(
    agent: TrainingAgent,
    envs,
    dataset,
    config: Config,
    num_episodes: int = 100,
    num_steps: int = 1,
    expert_actions: np.ndarray = None,
    k: int = 10,
    monitor_memory: bool = True,
    memory_check_interval: int = 10,
) -> Tuple[List[float], List[bool]]:
    loguru.logger.info(f"k {k}, expert_actions.shape {expert_actions.shape}")
    """Run trajectories and compute manifold adherence for each."""
    agent.eval()

    manifold_losses = []
    successes = []

    num_envs = config.task.num_envs
    episodes_per_batch = (num_episodes + num_envs - 1) // num_envs

    loguru.logger.info(f"Running {num_episodes} episodes with {num_envs} parallel envs")
    loguru.logger.info(f"Will run {episodes_per_batch} batches ({episodes_per_batch * num_envs} total trajectories)")

    # Estimate memory usage for image policies
    if config.task.obs_type != "state":
        estimated_mem = estimate_image_memory_usage(config, num_episodes, num_envs)
        loguru.logger.warning(f"IMAGE POLICY DETECTED: Estimated memory usage ~{estimated_mem:.2f} GB")
        if estimated_mem > 20.0:
            loguru.logger.warning(f"High memory usage expected. Consider reducing num_episodes or num_envs.")

    # Initial memory check
    if monitor_memory:
        is_safe, msg = check_memory_threshold()
        if not is_safe:
            loguru.logger.error(f"Memory check failed before starting: {msg}")
            raise RuntimeError(f"Memory check failed: {msg}")
        elif msg:
            loguru.logger.warning(msg)

    for batch_idx in tqdm(range(episodes_per_batch), desc="Running trajectories"):
        # Memory check at intervals
        if monitor_memory and batch_idx > 0 and batch_idx % memory_check_interval == 0:
            is_safe, msg = check_memory_threshold()
            if not is_safe:
                loguru.logger.error(f"Memory check failed at batch {batch_idx}: {msg}")
                log_memory_status(f"(at batch {batch_idx})")
                raise RuntimeError(f"Memory check failed: {msg}")
            elif msg:
                loguru.logger.warning(f"Batch {batch_idx}: {msg}")
                log_memory_status(f"(at batch {batch_idx})")

        obs, _ = envs.reset()
        episode_rewards = [0.0] * num_envs
        episode_actions = [[] for _ in range(num_envs)]
        t = 0

        while t < config.task.max_episode_steps:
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

            act_normed_np = act_normed.detach().cpu().numpy()
            for i in range(num_envs):
                episode_actions[i].append(act_normed_np[i])

            act_normed_np = act_normed_np[:, config.task.obs_steps - 1:config.task.obs_steps - 1 + config.task.act_steps, :]
            act = dataset.normalizer["action"].unnormalize(act_normed_np)

            if hasattr(config.task, "abs_action") and config.task.abs_action:
                if hasattr(dataset, "undo_transform_action"):
                    act = dataset.undo_transform_action(act)

            obs, reward, terminated, truncated, info = envs.step(act)
            episode_rewards += reward
            t += config.task.act_steps

        trajectories_in_batch = min(num_envs, num_episodes - len(successes))

        for i in range(trajectories_in_batch):
            success = 1.0 if episode_rewards[i] > 0 else 0.0
            successes.append(success)

            if expert_actions is not None and len(episode_actions[i]) > 0:
                traj_actions = np.array(episode_actions[i])
                loguru.logger.info(f"k {k}, traj_actions.shape {traj_actions.shape}, expert_actions.shape {expert_actions.shape}")
                manifold_loss = compute_trajectory_manifold_adherence(
                    traj_actions, expert_actions, k=k
                )
                manifold_losses.append(manifold_loss)
            else:
                manifold_losses.append(np.nan)

        # Clear episode_actions to free memory (especially important for image policies)
        # We've already processed them, so we can clear them
        del episode_actions
        episode_actions = None

        # Force garbage collection periodically for image policies
        if config.task.obs_type != "state" and batch_idx % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if len(successes) >= num_episodes:
            break

    loguru.logger.info(f"Completed {len(successes)} trajectories")

    # Final memory check
    if monitor_memory:
        log_memory_status("(after trajectory evaluation)")

    return manifold_losses, successes


def plot_combined_manifold_success(
    mip_data: Dict,
    flow_data: Dict,
    save_path: str,
) -> Dict:
    """Plot combined MIP and Flow trajectories sorted by manifold loss with different colors.

    Color scheme:
    - MIP success: green
    - MIP failure: red
    - Flow success: blue
    - Flow failure: black
    """
    # Extract data
    mip_manifold = np.array(mip_data.get("manifold_losses", []))
    mip_success = np.array(mip_data.get("successes", []), dtype=bool)
    flow_manifold = np.array(flow_data.get("manifold_losses", []))
    flow_success = np.array(flow_data.get("successes", []), dtype=bool)

    # Combine and create labels
    all_manifold = np.concatenate([mip_manifold, flow_manifold])
    all_success = np.concatenate([mip_success, flow_success])
    all_policy = np.concatenate([
        np.full(len(mip_manifold), "MIP"),
        np.full(len(flow_manifold), "Flow")
    ])

    # Sort by manifold loss
    sort_indices = np.argsort(all_manifold)
    sorted_manifold = all_manifold[sort_indices]
    sorted_success = all_success[sort_indices]
    sorted_policy = all_policy[sort_indices]

    # Create color mapping
    # MIP: success=green, failure=red
    # Flow: success=blue, failure=black
    colors = []
    for policy, success in zip(sorted_policy, sorted_success):
        if policy == "MIP":
            colors.append('green' if success else 'red')
        else:  # Flow
            colors.append('blue' if success else 'black')

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    # Top plot: Success/Failure bars
    x_indices = np.arange(len(sorted_success))
    ax1.bar(x_indices, sorted_success.astype(float), color=colors, alpha=0.7, width=1.0)
    ax1.set_ylabel("Success (1) / Failure (0)", fontsize=12)
    ax1.set_title("Combined MIP & Flow Trajectories Sorted by Manifold Loss", fontsize=14)
    ax1.set_ylim(-0.1, 1.1)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='MIP Success'),
        Patch(facecolor='red', alpha=0.7, label='MIP Failure'),
        Patch(facecolor='blue', alpha=0.7, label='Flow Success'),
        Patch(facecolor='black', alpha=0.7, label='Flow Failure')
    ]
    ax1.legend(handles=legend_elements, loc='upper right')

    # Bottom plot: Manifold loss with different colors for each policy
    mip_mask = sorted_policy == "MIP"
    flow_mask = sorted_policy == "Flow"

    # Plot MIP points
    mip_indices = x_indices[mip_mask]
    mip_manifold_vals = sorted_manifold[mip_mask]
    mip_colors = [colors[i] for i in range(len(colors)) if mip_mask[i]]
    ax2.scatter(mip_indices, mip_manifold_vals,
                c=mip_colors, alpha=0.6, s=15, marker='o', label="MIP", edgecolors='none')

    # Plot Flow points
    flow_indices = x_indices[flow_mask]
    flow_manifold_vals = sorted_manifold[flow_mask]
    flow_colors = [colors[i] for i in range(len(colors)) if flow_mask[i]]
    ax2.scatter(flow_indices, flow_manifold_vals,
                c=flow_colors, alpha=0.6, s=15, marker='s', label="Flow", edgecolors='none')

    ax2.set_xlabel("Trajectory Index (sorted by Manifold Loss)", fontsize=12)
    ax2.set_ylabel("Manifold Loss (Off-manifold Norm)", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    loguru.logger.info(f"Saved combined plot to {save_path}")
    plt.close()

    # Print statistics
    mip_stats = mip_data.get("statistics", {})
    flow_stats = flow_data.get("statistics", {})

    loguru.logger.info("=" * 80)
    loguru.logger.info("COMBINED STATISTICS")
    loguru.logger.info("=" * 80)
    loguru.logger.info(f"MIP:  {mip_stats.get('total_trajectories', 0)} trajectories, "
                      f"{mip_stats.get('num_success', 0)} success ({mip_stats.get('success_rate', 0):.2%})")
    loguru.logger.info(f"Flow: {flow_stats.get('total_trajectories', 0)} trajectories, "
                      f"{flow_stats.get('num_success', 0)} success ({flow_stats.get('success_rate', 0):.2%})")
    loguru.logger.info("=" * 80)

    return {
        "mip": mip_stats,
        "flow": flow_stats,
        "total_trajectories": len(sorted_success),
    }


def plot_sorted_manifold_success(
    manifold_losses: List[float],
    successes: List[bool],
    save_path: str,
    policy_name: str = "Policy",
) -> Dict:
    """Plot trajectories sorted by manifold loss."""
    # Filter out NaN values
    valid_indices = ~np.isnan(manifold_losses)
    valid_manifold = np.array(manifold_losses)[valid_indices]
    valid_success = np.array(successes)[valid_indices]

    if len(valid_manifold) == 0:
        loguru.logger.warning("No valid manifold loss values to plot")
        return

    # Sort by manifold loss (smallest to largest)
    sort_indices = np.argsort(valid_manifold)
    sorted_manifold = valid_manifold[sort_indices]
    sorted_success = valid_success[sort_indices]

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Top plot: Success/Failure bars
    x_indices = np.arange(len(sorted_success))
    colors = ['green' if s > 0 else 'red' for s in sorted_success]

    ax1.bar(x_indices, sorted_success, color=colors, alpha=0.7, width=1.0)
    ax1.set_ylabel("Success (1) / Failure (0)", fontsize=12)
    ax1.set_title(f"Trajectories Sorted by Manifold Loss - {policy_name}", fontsize=14)
    ax1.set_ylim(-0.1, 1.1)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Success'),
        Patch(facecolor='red', alpha=0.7, label='Failure')
    ]
    ax1.legend(handles=legend_elements, loc='upper right')

    # Bottom plot: Manifold loss
    ax2.plot(x_indices, sorted_manifold, 'b-', linewidth=1, alpha=0.6, label="Manifold Loss")
    ax2.fill_between(x_indices, 0, sorted_manifold, alpha=0.3, color='blue')
    ax2.set_xlabel("Trajectory Index (sorted by Manifold Loss)", fontsize=12)
    ax2.set_ylabel("Manifold Loss (Off-manifold Norm)", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    loguru.logger.info(f"Saved plot to {save_path}")
    plt.close()

    # Print statistics
    total_trajectories = len(sorted_success)
    num_success = int(sorted_success.sum())
    num_failure = total_trajectories - num_success
    success_rate = sorted_success.mean()

    loguru.logger.info("=" * 60)
    loguru.logger.info(f"Statistics for {policy_name}:")
    loguru.logger.info(f"  Total trajectories: {total_trajectories}")
    loguru.logger.info(f"  Success: {num_success} ({success_rate:.2%})")
    loguru.logger.info(f"  Failure: {num_failure} ({1-success_rate:.2%})")
    loguru.logger.info("=" * 60)

    # Success rate in different quantiles
    n_quantiles = 4
    quantile_size = len(sorted_success) // n_quantiles
    loguru.logger.info("Success rate by quantile (sorted by manifold loss):")
    for i in range(n_quantiles):
        start_idx = i * quantile_size
        end_idx = (i + 1) * quantile_size if i < n_quantiles - 1 else len(sorted_success)
        quantile_success = sorted_success[start_idx:end_idx].mean()
        quantile_manifold = sorted_manifold[start_idx:end_idx].mean()
        loguru.logger.info(
            f"  Quantile {i+1} (manifold loss {sorted_manifold[start_idx]:.3f} - {sorted_manifold[end_idx-1]:.3f}): "
            f"success rate = {quantile_success:.2%}, avg manifold = {quantile_manifold:.4f}"
        )

    return {
        "total_trajectories": total_trajectories,
        "num_success": num_success,
        "num_failure": num_failure,
        "success_rate": float(success_rate),
    }


def main_impl(config: Config, args):
    """Main evaluation function implementation."""
    set_seed(args.seed)

    device = config.optimization.device
    loguru.logger.info(f"Using device: {device}")

    # Initial memory and disk check
    log_memory_status("(startup)")
    is_safe, msg = check_memory_threshold()
    if not is_safe:
        loguru.logger.error(f"Memory check failed at startup: {msg}")
        raise RuntimeError(f"Memory check failed: {msg}")
    elif msg:
        loguru.logger.warning(msg)

    is_safe, msg = check_disk_threshold(".")
    if not is_safe:
        loguru.logger.error(f"Disk check failed at startup: {msg}")
        raise RuntimeError(f"Disk check failed: {msg}")
    elif msg:
        loguru.logger.warning(msg)

    # Warn about image policy memory usage
    if config.task.obs_type != "state":
        estimated_mem = estimate_image_memory_usage(config, args.num_episodes, config.task.num_envs)
        loguru.logger.warning("="*80)
        loguru.logger.warning("IMAGE POLICY DETECTED - HIGH MEMORY USAGE EXPECTED")
        loguru.logger.warning(f"Estimated memory usage: ~{estimated_mem:.2f} GB")
        loguru.logger.warning(f"Parameters: {args.num_episodes} episodes, {config.task.num_envs} parallel envs")
        loguru.logger.warning("="*80)
        loguru.logger.warning(f"Estimated memory usage: ~{estimated_mem:.2f} GB")
        if estimated_mem > 200.0:
            loguru.logger.error("Estimated memory usage exceeds 30GB. Consider reducing num_episodes or num_envs.")
            raise RuntimeError("Estimated memory usage too high. Reduce num_episodes or num_envs.")

    # Load dataset
    loguru.logger.info("Loading dataset...")
    make_dataset_fn = get_dataset_factory(config)
    dataset = make_dataset_fn(config.task, mode="train")
    log_memory_status("(after loading dataset)")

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
    expert_actions = extract_expert_actions(dataset, num_samples=args.num_expert_samples)
    loguru.logger.info(f"Extracted {len(expert_actions)} expert actions")
    log_memory_status("(after extracting expert actions)")

    # Setup environment
    loguru.logger.info("Setting up environment...")
    envs = make_vec_env(config.task, seed=args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check disk space for output directory
    is_safe, msg = check_disk_threshold(str(output_dir))
    if not is_safe:
        loguru.logger.error(f"Disk check failed for output directory: {msg}")
        raise RuntimeError(f"Disk check failed: {msg}")
    elif msg:
        loguru.logger.warning(msg)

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
            monitor_memory=getattr(args, "monitor_memory", True),
            memory_check_interval=getattr(args, "memory_check_interval", 10),
        )

        # Clear agent from memory before next policy
        del agent
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_memory_status(f"(after {policy_name} evaluation)")

        # Plot
        plot_path = output_dir / f"sorted_manifold_success_{policy_name.lower()}.png"
        stats = plot_sorted_manifold_success(
            manifold_losses, successes, str(plot_path), policy_name
        )

        # Save data
        data_file = output_dir / f"sorted_manifold_success_{policy_name.lower()}.json"
        # Sort data
        valid_indices = ~np.isnan(manifold_losses)
        valid_manifold = np.array(manifold_losses)[valid_indices]
        valid_success = np.array(successes)[valid_indices]
        sort_indices = np.argsort(valid_manifold)

        with open(data_file, 'w') as f:
            json.dump({
                "statistics": stats,
                "manifold_losses": [float(x) for x in valid_manifold[sort_indices]],
                "successes": [bool(x) for x in valid_success[sort_indices]],
            }, f, indent=2)

        loguru.logger.info(f"Data saved to {data_file}")

    # Create combined plot if both policies were evaluated
    mip_data_file = output_dir / "sorted_manifold_success_mip.json"
    flow_data_file = output_dir / "sorted_manifold_success_flow.json"

    if mip_data_file.exists() and flow_data_file.exists():
        loguru.logger.info("=" * 80)
        loguru.logger.info("Creating combined MIP & Flow visualization...")
        loguru.logger.info("=" * 80)

        with open(mip_data_file, 'r') as f:
            mip_data = json.load(f)
        with open(flow_data_file, 'r') as f:
            flow_data = json.load(f)

        combined_plot_path = output_dir / "sorted_manifold_success_combined.png"
        plot_combined_manifold_success(mip_data, flow_data, str(combined_plot_path))

        # Save combined data
        combined_data_file = output_dir / "sorted_manifold_success_combined.json"
        with open(combined_data_file, 'w') as f:
            json.dump({
                "mip": mip_data,
                "flow": flow_data,
            }, f, indent=2)
        loguru.logger.info(f"Combined data saved to {combined_data_file}")

    # Print summary comparison
    loguru.logger.info("")
    loguru.logger.info("=" * 80)
    loguru.logger.info("SUMMARY COMPARISON")
    loguru.logger.info("=" * 80)

    # Load and compare results
    summary_data = {}
    for policy_name in ["mip", "flow"]:
        data_file = output_dir / f"sorted_manifold_success_{policy_name}.json"
        if data_file.exists():
            with open(data_file, 'r') as f:
                data = json.load(f)
                if "statistics" in data:
                    summary_data[policy_name.upper()] = data["statistics"]

    if summary_data:
        loguru.logger.info(f"{'Policy':<10} {'Total':<10} {'Success':<10} {'Failure':<10} {'Success Rate':<15}")
        loguru.logger.info("-" * 80)
        for policy, stats in summary_data.items():
            loguru.logger.info(
                f"{policy:<10} {stats['total_trajectories']:<10} {stats['num_success']:<10} "
                f"{stats['num_failure']:<10} {stats['success_rate']:.2%}"
            )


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
    parser.add_argument("--output_dir", type=str, default="eval_results/sorted_manifold_success", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--monitor_memory", action="store_true", default=True, help="Enable memory monitoring")
    parser.add_argument("--no_monitor_memory", dest="monitor_memory", action="store_false", help="Disable memory monitoring")
    parser.add_argument("--memory_check_interval", type=int, default=10, help="Check memory every N batches")
    args = parser.parse_args(argparse_args)

    GlobalHydra.instance().clear()
    from hydra import initialize, compose

    with initialize(config_path="examples/configs", version_base=None):
        config = compose(config_name=config_name, overrides=hydra_overrides)
        config = Config(**config)
        main_impl(config, args)
