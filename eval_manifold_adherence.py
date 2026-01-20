"""
Evaluate manifold adherence (off-manifold norm) on OOD states.

This script implements Section 5.1 "Manifold adherence, not reconstruction, drives performance":
- Generates OOD states by perturbing expert trajectories
- Finds k nearest neighbor expert actions for each OOD state
- Computes off-manifold norm for predicted actions
- Compares MIP and flow methods
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import loguru
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from mip.agent import TrainingAgent
from mip.config import Config
from mip.torch_utils import set_seed
from utils import manifold_adherence_normalized

# Save original argv before Hydra processes it
import sys
_original_argv = sys.argv.copy()

# Import dataset factories based on task type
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
        # Default to robomimic
        from mip.datasets.robomimic_dataset import make_dataset
        return make_dataset


def perturb_state(
    state: np.ndarray, noise_scale: float = 0.1, seed: Optional[int] = None
) -> np.ndarray:
    """
    Perturb a state to create an OOD state.

    Args:
        state: State vector of shape (obs_dim,) or (obs_steps, obs_dim)
        noise_scale: Scale of Gaussian noise to add
        seed: Random seed for reproducibility

    Returns:
        Perturbed state with same shape as input
    """
    rng = np.random.default_rng(seed)
    if state.ndim == 1:
        # Single state vector
        noise = rng.normal(0, noise_scale, state.shape)
        return state + noise
    else:
        # State sequence (obs_steps, obs_dim)
        noise = rng.normal(0, noise_scale, state.shape)
        return state + noise


def extract_expert_trajectories(
    dataset, num_trajectories: int = 100, obs_key: str = "state"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract expert states and actions from dataset.

    Args:
        dataset: Dataset object with replay_buffer
        num_trajectories: Number of trajectories to extract
        obs_key: Key for observations (e.g., "state")

    Returns:
        states: Array of shape (N, obs_dim) - flattened states
        actions: Array of shape (N, action_dim) - expert actions
    """
    replay_buffer = dataset.replay_buffer

    # Get all states and actions from replay buffer
    all_states = []
    all_actions = []

    # Sample trajectories
    n_episodes = min(num_trajectories, replay_buffer.n_episodes)
    episode_indices = np.random.choice(replay_buffer.n_episodes, n_episodes, replace=False)

    # Access obs data - check structure
    if obs_key in replay_buffer:
        # Direct access (e.g., for state observations)
        obs_data = replay_buffer[obs_key]
    elif "obs" in replay_buffer:
        # Nested structure (e.g., for image observations)
        obs_data = replay_buffer["obs"]
        if isinstance(obs_data, dict):
            obs_data = obs_data[obs_key]
    else:
        raise ValueError(f"Could not find observation key: {obs_key}")

    for ep_idx in episode_indices:
        ep_start = replay_buffer.episode_ends[ep_idx - 1] if ep_idx > 0 else 0
        ep_end = replay_buffer.episode_ends[ep_idx]

        # Extract states and actions for this episode
        ep_states = obs_data[ep_start:ep_end]  # (T, obs_steps, obs_dim) or (T, obs_dim)
        ep_actions = replay_buffer["action"][ep_start:ep_end]  # (T, horizon, action_dim) or (T, action_dim)

        # Flatten observation sequences to single vectors
        # Use the last observation in each sequence
        if ep_states.ndim == 3:  # (T, obs_steps, obs_dim)
            states_flat = ep_states[:, -1, :]  # (T, obs_dim)
        elif ep_states.ndim == 2:  # (T, obs_dim)
            states_flat = ep_states
        else:
            raise ValueError(f"Unexpected state shape: {ep_states.shape}")

        # Flatten action sequences to single vectors
        # Use the first action in each sequence
        if ep_actions.ndim == 3:  # (T, horizon, action_dim)
            actions_flat = ep_actions[:, 0, :]  # (T, action_dim)
        elif ep_actions.ndim == 2:  # (T, action_dim)
            actions_flat = ep_actions
        else:
            raise ValueError(f"Unexpected action shape: {ep_actions.shape}")

        all_states.append(states_flat)
        all_actions.append(actions_flat)

    states = np.concatenate(all_states, axis=0)  # (N, obs_dim)
    actions = np.concatenate(all_actions, axis=0)  # (N, action_dim)

    return states, actions


def create_ood_states(
    expert_states: np.ndarray,
    num_ood: int = 1000,
    noise_scale: float = 0.1,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Create OOD states by perturbing expert states.

    Args:
        expert_states: Array of shape (N, obs_dim)
        num_ood: Number of OOD states to generate
        noise_scale: Scale of perturbation noise
        seed: Random seed

    Returns:
        ood_states: Array of shape (num_ood, obs_dim)
    """
    rng = np.random.default_rng(seed)
    n_expert = len(expert_states)

    # Sample random expert states to perturb
    indices = rng.choice(n_expert, num_ood, replace=True)
    selected_states = expert_states[indices]

    # Perturb each state
    ood_states = []
    for i, state in enumerate(selected_states):
        perturbed = perturb_state(state, noise_scale=noise_scale, seed=seed + i if seed else None)
        ood_states.append(perturbed)

    return np.array(ood_states)


def find_knn_expert_actions(
    ood_state: np.ndarray,
    expert_states: np.ndarray,
    expert_actions: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """
    Find k nearest neighbor expert actions for a given OOD state.

    Args:
        ood_state: OOD state vector of shape (obs_dim,)
        expert_states: Expert states array of shape (N, obs_dim)
        expert_actions: Expert actions array of shape (N, action_dim)
        k: Number of neighbors to find

    Returns:
        neighbor_actions: Array of shape (action_dim, k) - k nearest neighbor actions
    """
    # Reshape for sklearn
    ood_state = ood_state.reshape(1, -1)  # (1, obs_dim)

    # Build kNN index
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
    nbrs.fit(expert_states)

    # Find k nearest neighbors
    distances, indices = nbrs.kneighbors(ood_state)

    # Extract corresponding expert actions
    neighbor_indices = indices[0]  # (k,)
    neighbor_actions = expert_actions[neighbor_indices]  # (k, action_dim)

    # Transpose to (action_dim, k) for manifold_adherence_normalized
    neighbor_actions = neighbor_actions.T  # (action_dim, k)

    return neighbor_actions


def evaluate_manifold_adherence(
    agent: TrainingAgent,
    dataset,
    config: Config,
    num_trajectories: int = 100,
    num_ood: int = 1000,
    k: int = 10,
    noise_scale: float = 0.1,
    num_steps: int = 1,
    obs_key: str = "state",
    seed: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate manifold adherence on OOD states.

    Args:
        agent: Trained agent
        dataset: Dataset with expert trajectories
        config: Configuration object
        num_trajectories: Number of expert trajectories to use
        num_ood: Number of OOD states to generate
        k: Number of kNN neighbors
        noise_scale: Scale of perturbation noise
        num_steps: Number of sampling steps
        obs_key: Key for observations
        seed: Random seed

    Returns:
        Dictionary with metrics (mean, std of off-manifold norms, etc.)
    """
    agent.eval()

    loguru.logger.info("Extracting expert trajectories...")
    expert_states, expert_actions = extract_expert_trajectories(
        dataset, num_trajectories=num_trajectories, obs_key=obs_key
    )
    loguru.logger.info(f"Extracted {len(expert_states)} expert state-action pairs")

    loguru.logger.info("Creating OOD states...")
    ood_states = create_ood_states(
        expert_states, num_ood=num_ood, noise_scale=noise_scale, seed=seed
    )
    loguru.logger.info(f"Created {len(ood_states)} OOD states")

    # Store off-manifold norms
    off_manifold_norms = []
    off_manifold_norms_relative = []
    off_manifold_energies = []

    loguru.logger.info("Evaluating manifold adherence...")
    with torch.no_grad():
        for i, ood_state in enumerate(tqdm(ood_states, desc="Evaluating OOD states")):
            # Find k nearest neighbor expert actions
            neighbor_actions = find_knn_expert_actions(
                ood_state, expert_states, expert_actions, k=k
            )

            # Prepare observation for model
            obs_steps = config.task.obs_steps

            if config.task.obs_type == "state":
                # For state observations, use the flattened state
                obs_dim = ood_state.shape[0]
                obs_seq = np.tile(ood_state, (obs_steps, 1))  # (obs_steps, obs_dim)
                obs_seq = obs_seq.astype(np.float32)

                # Normalize observation
                obs_normalized = dataset.normalizer["obs"][obs_key].normalize(
                    obs_seq[np.newaxis, :, :]
                )  # (1, obs_steps, obs_dim)
                obs_tensor = torch.tensor(
                    obs_normalized, device=config.optimization.device, dtype=torch.float32
                )
                obs = {"state": obs_tensor}
            else:
                # For image observations, each key is stored directly in replay_buffer
                # (e.g., 'sideview_image', 'robot0_eye_in_hand_image', etc.)
                replay_buffer = dataset.replay_buffer
                # Use n_steps instead of len() for ReplayBuffer
                random_idx = np.random.randint(0, replay_buffer.n_steps)

                # Prepare observation dict with all required keys
                obs = {}
                for key in config.task.shape_meta["obs"].keys():
                    if key in replay_buffer:
                        # Get the observation for this key directly from replay_buffer
                        obs_data = replay_buffer[key][random_idx]  # (H, W, C) for images or (dim,) for low_dim

                        # Handle different observation types
                        key_meta = config.task.shape_meta["obs"][key]
                        obs_type = key_meta.get("type", "low_dim")

                        if obs_type == "rgb":
                            # Image observation: (H, W, C) -> need to convert to (obs_steps, C, H, W)
                            if obs_data.ndim == 3:  # (H, W, C)
                                # Convert to (C, H, W) and replicate for obs_steps
                                obs_data = np.moveaxis(obs_data, -1, 0)  # (C, H, W)
                                obs_data = obs_data.astype(np.float32) / 255.0  # Normalize to [0, 1]
                                obs_data = np.tile(obs_data[np.newaxis, :], (obs_steps, 1, 1, 1))  # (obs_steps, C, H, W)
                            else:
                                raise ValueError(f"Unexpected image shape for key {key}: {obs_data.shape}")
                        else:
                            # Low-dim observation: (dim,) -> need to replicate for obs_steps
                            if obs_data.ndim == 1:  # (dim,)
                                obs_data = np.tile(obs_data[np.newaxis, :], (obs_steps, 1))  # (obs_steps, dim)
                            elif obs_data.ndim == 2:  # Already has sequence dimension
                                if obs_data.shape[0] != obs_steps:
                                    # Replicate first element if needed
                                    obs_data = np.tile(obs_data[0:1, :], (obs_steps, 1))
                            else:
                                raise ValueError(f"Unexpected low_dim shape for key {key}: {obs_data.shape}")
                            obs_data = obs_data.astype(np.float32)

                        # Normalize
                        obs_normalized = dataset.normalizer["obs"][key].normalize(
                            obs_data[np.newaxis, :]
                        )  # (1, obs_steps, ...)
                        obs_tensor = torch.tensor(
                            obs_normalized, device=config.optimization.device, dtype=torch.float32
                        )
                        obs[key] = obs_tensor
                    else:
                        loguru.logger.warning(f"Key {key} not found in replay buffer, skipping")

            # Sample action from model
            horizon = config.task.horizon
            act_dim = config.task.act_dim
            act_0 = torch.randn(
                (1, horizon, act_dim), device=config.optimization.device
            )

            act_pred_normed = agent.sample(
                act_0=act_0, obs=obs, num_steps=num_steps, use_ema=True
            )

            # Unnormalize prediction
            act_pred_normed = act_pred_normed.detach().cpu().numpy()  # (1, horizon, act_dim)

            # Extract first action (similar to evaluation)
            start = config.task.obs_steps - 1
            end = start + config.task.act_steps
            act_pred_normed = act_pred_normed[:, start:end, :]  # (1, act_steps, action_dim)
            act_pred_normed = act_pred_normed[0, 0, :]  # (action_dim,) - use first action

            act_pred = dataset.normalizer["action"].unnormalize(
                act_pred_normed[np.newaxis, :]
            )[0]  # (action_dim,)

            # Handle abs_action transformation if needed
            # If abs_action is True, we need to apply undo_transform_action to both
            # act_pred and neighbor_actions to ensure they use the same representation
            if hasattr(config.task, "abs_action") and config.task.abs_action:
                if hasattr(dataset, "undo_transform_action"):
                    # Transform act_pred: (action_dim,) -> (1, 1, action_dim) -> transform -> (action_dim,)
                    act_pred_reshaped = act_pred[np.newaxis, np.newaxis, :]  # (1, 1, action_dim)
                    act_pred_reshaped = dataset.undo_transform_action(act_pred_reshaped)
                    act_pred = act_pred_reshaped[0, 0, :]  # (action_dim,)

                    # Transform neighbor_actions: (action_dim, k) -> (k, action_dim) -> (k, 1, action_dim) -> transform -> (k, action_dim) -> (action_dim, k)
                    neighbor_actions_T = neighbor_actions.T  # (k, action_dim)
                    neighbor_actions_reshaped = neighbor_actions_T[:, np.newaxis, :]  # (k, 1, action_dim)
                    neighbor_actions_transformed = dataset.undo_transform_action(neighbor_actions_reshaped)  # (k, action_dim)
                    neighbor_actions = neighbor_actions_transformed.T  # (action_dim, k)

            # Compute off-manifold norm
            # neighbor_actions is (action_dim, k)
            # act_pred is (action_dim,)
            # Ensure dimensions match
            if neighbor_actions.shape[0] != act_pred.shape[0]:
                raise ValueError(
                    f"Dimension mismatch: neighbor_actions has {neighbor_actions.shape[0]} dims, "
                    f"but act_pred has {act_pred.shape[0]} dims. "
                    f"This may indicate a mismatch in action representation."
                )
            print(neighbor_actions.shape, act_pred.shape)
            neighbor_actions = neighbor_actions.squeeze(1)
            print(neighbor_actions.shape, act_pred.shape)
            metrics = manifold_adherence_normalized(
                neighbor_actions, act_pred, method="svd", svd_tol=1e-3
            )

            off_manifold_norms.append(metrics["abs_residual"])
            off_manifold_norms_relative.append(metrics["rel_residual"])
            off_manifold_energies.append(metrics["rel_energy"])

    # Compute statistics
    results = {
        "off_manifold_norm_mean": float(np.mean(off_manifold_norms)),
        "off_manifold_norm_std": float(np.std(off_manifold_norms)),
        "off_manifold_norm_median": float(np.median(off_manifold_norms)),
        "off_manifold_norm_rel_mean": float(np.mean(off_manifold_norms_relative)),
        "off_manifold_norm_rel_std": float(np.std(off_manifold_norms_relative)),
        "off_manifold_energy_mean": float(np.mean(off_manifold_energies)),
        "off_manifold_energy_std": float(np.std(off_manifold_energies)),
        "num_evaluated": len(off_manifold_norms),
    }

    return results


def main_impl(config: Config, args):
    """Main evaluation function implementation."""
    set_seed(args.seed)

    # Setup device
    device = config.optimization.device
    loguru.logger.info(f"Using device: {device}")

    # Load dataset
    loguru.logger.info("Loading dataset...")
    make_dataset = get_dataset_factory(config)
    dataset = make_dataset(config.task, mode="train")

    # Auto-detect obs_dim from dataset (same as training script)
    if config.task.obs_type == "state":
        # For state observations, get actual obs_dim from dataset
        # This matches the training script behavior: config.task.obs_dim = obs.shape[-1]
        if "state" in dataset.normalizer["obs"]:
            obs_key = "state"
            # Get actual observation dimension from dataset
            sample_obs = dataset.replay_buffer["obs"][0] if "obs" in dataset.replay_buffer else dataset.replay_buffer["state"][0]
            if sample_obs.ndim > 1:
                # If it's a sequence, get the last dimension
                actual_obs_dim = sample_obs.shape[-1]
            else:
                actual_obs_dim = sample_obs.shape[0]
            config.task.obs_dim = actual_obs_dim
            loguru.logger.info(f"Auto-detected obs_dim from dataset: {actual_obs_dim}")
        else:
            # Fallback to first key
            obs_key = list(dataset.normalizer["obs"].keys())[0]
            sample_obs = dataset.replay_buffer[obs_key][0]
            if sample_obs.ndim > 1:
                actual_obs_dim = sample_obs.shape[-1]
            else:
                actual_obs_dim = sample_obs.shape[0]
            config.task.obs_dim = actual_obs_dim
            loguru.logger.info(f"Auto-detected obs_dim from dataset (key={obs_key}): {actual_obs_dim}")
    else:
        # For image observations, set obs_dim to embedding dimension (same as training)
        config.task.obs_dim = config.network.emb_dim
        obs_key = list(dataset.normalizer["obs"].keys())[0]

    loguru.logger.info(f"Dataset loaded. Using obs_key: {obs_key}")
    loguru.logger.info(f"Available obs keys: {list(dataset.normalizer['obs'].keys())}")
    loguru.logger.info(f"Using obs_dim: {config.task.obs_dim}")

    # Evaluate MIP model
    loguru.logger.info("=" * 80)
    loguru.logger.info("Evaluating MIP model...")
    loguru.logger.info("=" * 80)

    agent_mip = TrainingAgent(config)
    agent_mip.load(args.mip_model_path, load_optimizer=False)
    agent_mip.eval()

    results_mip = evaluate_manifold_adherence(
        agent=agent_mip,
        dataset=dataset,
        config=config,
        num_trajectories=args.num_trajectories,
        num_ood=args.num_ood,
        k=args.k,
        noise_scale=args.noise_scale,
        num_steps=args.num_steps,
        obs_key=obs_key,
        seed=args.seed,
    )

    loguru.logger.info("MIP Results:")
    for key, value in results_mip.items():
        loguru.logger.info(f"  {key}: {value:.6f}")

    # Evaluate Flow model
    loguru.logger.info("=" * 80)
    loguru.logger.info("Evaluating Flow model...")
    loguru.logger.info("=" * 80)

    agent_flow = TrainingAgent(config)
    agent_flow.load(args.flow_model_path, load_optimizer=False)
    agent_flow.eval()

    results_flow = evaluate_manifold_adherence(
        agent=agent_flow,
        dataset=dataset,
        config=config,
        num_trajectories=args.num_trajectories,
        num_ood=args.num_ood,
        k=args.k,
        noise_scale=args.noise_scale,
        num_steps=args.num_steps,
        obs_key=obs_key,
        seed=args.seed,
    )

    loguru.logger.info("Flow Results:")
    for key, value in results_flow.items():
        loguru.logger.info(f"  {key}: {value:.6f}")

    # Comparison
    loguru.logger.info("=" * 80)
    loguru.logger.info("COMPARISON: MIP vs Flow")
    loguru.logger.info("=" * 80)

    comparison_metrics = [
        "off_manifold_norm_mean",
        "off_manifold_norm_rel_mean",
        "off_manifold_energy_mean",
    ]

    for metric in comparison_metrics:
        mip_val = results_mip[metric]
        flow_val = results_flow[metric]
        diff = mip_val - flow_val
        pct_diff = (diff / flow_val * 100) if flow_val != 0 else 0

        loguru.logger.info(f"{metric}:")
        loguru.logger.info(f"  MIP:   {mip_val:.6f}")
        loguru.logger.info(f"  Flow:  {flow_val:.6f}")
        loguru.logger.info(f"  Diff:  {diff:.6f} ({pct_diff:+.2f}%)")
        loguru.logger.info(
            f"  Winner: {'MIP' if mip_val < flow_val else 'Flow'} "
            f"({'better' if metric == 'off_manifold_norm_mean' and mip_val < flow_val else 'worse' if metric == 'off_manifold_norm_mean' else 'N/A'})"
        )

    # Save results
    output_dir = Path("eval_results")
    output_dir.mkdir(exist_ok=True)

    # Save as JSON for programmatic access
    results_json = {
        "config": {
            "env_name": config.task.env_name,
            "num_trajectories": args.num_trajectories,
            "num_ood": args.num_ood,
            "k": args.k,
            "noise_scale": args.noise_scale,
            "num_steps": args.num_steps,
            "seed": args.seed,
        },
        "mip": results_mip,
        "flow": results_flow,
        "comparison": {},
    }

    for metric in comparison_metrics:
        mip_val = results_mip[metric]
        flow_val = results_flow[metric]
        diff = mip_val - flow_val
        pct_diff = (diff / flow_val * 100) if flow_val != 0 else 0
        results_json["comparison"][metric] = {
            "mip": float(mip_val),
            "flow": float(flow_val),
            "diff": float(diff),
            "pct_diff": float(pct_diff),
            "winner": "MIP" if mip_val < flow_val else "Flow",
        }

    json_file = output_dir / "manifold_adherence_comparison.json"
    with open(json_file, "w") as f:
        json.dump(results_json, f, indent=2)
    loguru.logger.info(f"JSON results saved to {json_file}")

    # Save as text for human readability
    results_file = output_dir / "manifold_adherence_comparison.txt"
    with open(results_file, "w") as f:
        f.write("Manifold Adherence Evaluation (Section 5.1)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Config: {config.task.env_name}\n")
        f.write(f"Num trajectories: {args.num_trajectories}\n")
        f.write(f"Num OOD states: {args.num_ood}\n")
        f.write(f"k (kNN): {args.k}\n")
        f.write(f"Noise scale: {args.noise_scale}\n")
        f.write(f"Num steps: {args.num_steps}\n\n")

        f.write("MIP Results:\n")
        for key, value in results_mip.items():
            f.write(f"  {key}: {value:.6f}\n")

        f.write("\nFlow Results:\n")
        for key, value in results_flow.items():
            f.write(f"  {key}: {value:.6f}\n")

        f.write("\nComparison:\n")
        for metric in comparison_metrics:
            mip_val = results_mip[metric]
            flow_val = results_flow[metric]
            diff = mip_val - flow_val
            pct_diff = (diff / flow_val * 100) if flow_val != 0 else 0

            f.write(f"{metric}:\n")
            f.write(f"  MIP:   {mip_val:.6f}\n")
            f.write(f"  Flow:  {flow_val:.6f}\n")
            f.write(f"  Diff:  {diff:.6f} ({pct_diff:+.2f}%)\n\n")

    loguru.logger.info(f"Results saved to {results_file}")


if __name__ == "__main__":
    import sys
    from hydra.core.global_hydra import GlobalHydra

    # First, parse argparse arguments (everything after '--' separator)
    original_argv = sys.argv.copy()
    argparse_args = []
    hydra_overrides = []
    config_name = "main"  # default config name

    if '--' in original_argv:
        separator_idx = original_argv.index('--')
        argparse_args = original_argv[separator_idx + 1:]
        # Process Hydra arguments before '--'
        i = 1
        while i < separator_idx:
            arg = original_argv[i]
            if arg.startswith('--config-name'):
                # Extract config name: --config-name main -> main
                if '=' in arg:
                    config_name = arg.split('=', 1)[1]
                elif i + 1 < separator_idx:
                    # Next argument is the config name
                    config_name = original_argv[i + 1]
                    i += 1  # Skip the next argument as we've consumed it
            elif '=' in arg:
                # This is a Hydra override (key=value format)
                hydra_overrides.append(arg)
            i += 1
    else:
        # If no '--' separator, try to separate Hydra and argparse args
        i = 1
        while i < len(original_argv):
            arg = original_argv[i]
            if arg.startswith('--config-name'):
                # Extract config name
                if '=' in arg:
                    config_name = arg.split('=', 1)[1]
                elif i + 1 < len(original_argv):
                    config_name = original_argv[i + 1]
                    i += 1
            elif arg.startswith('--') and '=' not in arg:
                # This looks like an argparse argument
                argparse_args.append(arg)
            elif '=' in arg:
                # This looks like a Hydra override
                hydra_overrides.append(arg)
            i += 1

    # Parse argparse arguments first
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mip_model_path", type=str, required=True, help="Path to MIP model checkpoint"
    )
    parser.add_argument(
        "--flow_model_path", type=str, required=True, help="Path to flow model checkpoint"
    )
    parser.add_argument(
        "--num_trajectories",
        type=int,
        default=100,
        help="Number of expert trajectories to use",
    )
    parser.add_argument(
        "--num_ood", type=int, default=1000, help="Number of OOD states to generate"
    )
    parser.add_argument("--k", type=int, default=10, help="Number of kNN neighbors")
    parser.add_argument(
        "--noise_scale", type=float, default=0.1, help="Scale of perturbation noise"
    )
    parser.add_argument("--num_steps", type=int, default=1, help="Number of sampling steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argparse_args)

    # Now initialize Hydra manually
    GlobalHydra.instance().clear()
    from hydra import initialize, compose

    with initialize(config_path="examples/configs", version_base=None):
        # Compose config with overrides (only key=value format, not --config-name)
        config = compose(config_name=config_name, overrides=hydra_overrides)
        config = Config(**config)

        # Call the implementation
        main_impl(config, args)
