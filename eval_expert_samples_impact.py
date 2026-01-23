"""
Evaluate the impact of different numbers of expert samples on manifold adherence computation.

This script tests:
1. How manifold adherence values change with different sample sizes
2. Computational time vs sample size
3. Stability of results across different random seeds
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import hydra
import loguru
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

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
    """Extract expert actions from dataset for manifold computation."""
    replay_buffer = dataset.replay_buffer
    n_samples = min(num_samples, replay_buffer.n_steps)

    # Use fixed seed for reproducibility
    rng = np.random.RandomState(seed)
    indices = rng.choice(replay_buffer.n_steps, n_samples, replace=False)

    actions = replay_buffer["action"][indices]

    # Handle different action shapes
    if actions.ndim == 3:
        actions = actions[:, 0, :]
    elif actions.ndim == 2:
        second_dim = actions.shape[1]
        if config is not None:
            act_dim = getattr(config.task, "act_dim", None)
            horizon = getattr(config.task, "horizon", None)
            if act_dim is not None and horizon is not None:
                if second_dim == horizon * act_dim:
                    actions = actions.reshape(n_samples, horizon, act_dim)[:, 0, :]

    return actions


def compute_manifold_adherence(
    action: np.ndarray,
    expert_actions: np.ndarray,
    k: int = 10,
) -> float:
    """Compute manifold adherence for a single action."""
    if action.ndim > 1:
        action = action.flatten()

    action_dim = action.shape[0]
    if expert_actions.ndim == 2:
        expert_dim = expert_actions.shape[1]
    else:
        expert_dim = expert_actions.shape[0] if expert_actions.ndim == 1 else expert_actions.shape[-1]

    if action_dim != expert_dim:
        if expert_actions.ndim == 2 and expert_dim > action_dim:
            expert_actions = expert_actions[:, :action_dim]
        elif expert_actions.ndim == 2 and expert_dim < action_dim:
            action = action[:expert_dim]
        else:
            return np.nan

    if expert_actions.ndim == 1:
        expert_actions = expert_actions.reshape(-1, 1)
    elif expert_actions.ndim != 2:
        return np.nan

    action_reshaped = action.reshape(1, -1)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
    nbrs.fit(expert_actions)
    distances, indices = nbrs.kneighbors(action_reshaped)

    neighbor_actions = expert_actions[indices[0]].T

    try:
        metrics = manifold_adherence_normalized(
            neighbor_actions, action, method="svd", svd_tol=1e-3
        )
        return metrics["abs_residual"]
    except Exception as e:
        return np.nan


def evaluate_sample_sizes(
    dataset,
    config: Config,
    test_actions: np.ndarray,
    sample_sizes: List[int],
    k: int = 10,
    num_seeds: int = 5,
) -> Dict:
    """Evaluate manifold adherence with different sample sizes."""
    results = {
        "sample_sizes": sample_sizes,
        "dataset_size": dataset.replay_buffer.n_steps,
        "test_actions_count": len(test_actions),
        "results": {}
    }

    loguru.logger.info(f"Dataset size: {results['dataset_size']} steps")
    loguru.logger.info(f"Testing {len(test_actions)} actions with sample sizes: {sample_sizes}")

    for num_samples in sample_sizes:
        loguru.logger.info(f"\nEvaluating with {num_samples} expert samples...")

        sample_results = {
            "manifold_losses": [],
            "computation_times": [],
            "stability_across_seeds": []
        }

        # Test with different seeds for stability
        seed_results = []
        for seed in range(num_seeds):
            # Extract expert actions
            start_time = time.time()
            expert_actions = extract_expert_actions(dataset, config=config, num_samples=num_samples, seed=seed)
            extract_time = time.time() - start_time

            # Compute manifold adherence for all test actions
            manifold_losses = []
            compute_times = []

            for action in tqdm(test_actions, desc=f"  Seed {seed}", leave=False):
                start_time = time.time()
                loss = compute_manifold_adherence(action, expert_actions, k=k)
                compute_time = time.time() - start_time

                if not np.isnan(loss):
                    manifold_losses.append(loss)
                    compute_times.append(compute_time)

            seed_results.append({
                "seed": seed,
                "mean_loss": np.mean(manifold_losses) if manifold_losses else np.nan,
                "std_loss": np.std(manifold_losses) if manifold_losses else np.nan,
                "extract_time": extract_time,
                "mean_compute_time": np.mean(compute_times) if compute_times else np.nan,
                "total_compute_time": np.sum(compute_times) if compute_times else np.nan,
            })

        # Calculate stability (std of means across seeds)
        means = [r["mean_loss"] for r in seed_results if not np.isnan(r["mean_loss"])]
        if means:
            stability = np.std(means)
        else:
            stability = np.nan

        sample_results["stability_across_seeds"] = stability
        sample_results["seed_results"] = seed_results
        sample_results["mean_loss_across_seeds"] = np.mean(means) if means else np.nan
        sample_results["mean_compute_time"] = np.mean([r["mean_compute_time"] for r in seed_results])
        sample_results["total_time"] = np.mean([r["total_compute_time"] for r in seed_results])

        results["results"][num_samples] = sample_results

        loguru.logger.info(f"  Mean loss: {sample_results['mean_loss_across_seeds']:.6f}")
        loguru.logger.info(f"  Stability (std across seeds): {stability:.6f}")
        loguru.logger.info(f"  Mean compute time per action: {sample_results['mean_compute_time']*1000:.2f}ms")

    return results


def main_impl(config: Config, args):
    """Main evaluation function implementation."""
    set_seed(args.seed)

    device = config.optimization.device
    loguru.logger.info(f"Using device: {device}")

    # Load dataset
    loguru.logger.info("Loading dataset...")
    make_dataset_fn = get_dataset_factory(config)
    dataset = make_dataset_fn(config.task, mode="train")

    loguru.logger.info(f"Dataset loaded: {dataset.replay_buffer.n_steps} steps, {dataset.replay_buffer.n_episodes} episodes")

    # Get test actions from a small sample of trajectories
    loguru.logger.info("Extracting test actions...")
    num_test_actions = args.num_test_actions
    n_samples = min(num_test_actions, dataset.replay_buffer.n_steps)
    test_indices = np.random.choice(dataset.replay_buffer.n_steps, n_samples, replace=False)
    test_actions_raw = dataset.replay_buffer["action"][test_indices]

    # Process test actions to match expert action format
    if test_actions_raw.ndim == 3:
        test_actions = test_actions_raw[:, 0, :]
    elif test_actions_raw.ndim == 2:
        second_dim = test_actions_raw.shape[1]
        act_dim = getattr(config.task, "act_dim", None)
        horizon = getattr(config.task, "horizon", None)
        if act_dim is not None and horizon is not None and second_dim == horizon * act_dim:
            test_actions = test_actions_raw.reshape(n_samples, horizon, act_dim)[:, 0, :]
        else:
            test_actions = test_actions_raw
    else:
        raise ValueError(f"Unexpected test action shape: {test_actions_raw.shape}")

    loguru.logger.info(f"Extracted {len(test_actions)} test actions")

    # Define sample sizes to test
    dataset_size = dataset.replay_buffer.n_steps
    sample_sizes = args.sample_sizes
    if sample_sizes is None:
        # Default: test various fractions of dataset
        sample_sizes = [
            100,
            500,
            1000,
            2000,
            5000,
            min(10000, dataset_size),
            min(20000, dataset_size),
        ]
        # Remove duplicates and sort
        sample_sizes = sorted(list(set([s for s in sample_sizes if s <= dataset_size])))

    loguru.logger.info(f"Testing sample sizes: {sample_sizes}")

    # Evaluate
    results = evaluate_sample_sizes(
        dataset=dataset,
        config=config,
        test_actions=test_actions,
        sample_sizes=sample_sizes,
        k=args.k,
        num_seeds=args.num_seeds,
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / "expert_samples_evaluation.json"

    # Convert numpy types to native Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj

    serializable_results = convert_to_serializable(results)

    with open(results_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    loguru.logger.info(f"\nResults saved to {results_file}")

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Dataset size: {results['dataset_size']:,} steps")
    print(f"Test actions: {len(test_actions):,}")
    print("\nSample Size | Mean Loss | Stability | Time/action (ms)")
    print("-" * 80)
    for num_samples in sample_sizes:
        r = results["results"][num_samples]
        mean_loss = r["mean_loss_across_seeds"]
        stability = r["stability_across_seeds"]
        time_ms = r["mean_compute_time"] * 1000
        print(f"{num_samples:11,} | {mean_loss:9.6f} | {stability:9.6f} | {time_ms:15.2f}")

    print("\n" + "="*80)
    print("RECOMMENDATIONS:")
    print("="*80)

    # Find optimal sample size (balance between stability and speed)
    best_size = None
    best_score = float('inf')

    for num_samples in sample_sizes:
        r = results["results"][num_samples]
        stability = r["stability_across_seeds"]
        time_ms = r["mean_compute_time"] * 1000

        # Score: lower is better (balance stability and speed)
        # Weight stability more heavily
        score = stability * 10 + time_ms * 0.1

        if score < best_score and not np.isnan(stability):
            best_score = score
            best_size = num_samples

    if best_size:
        print(f"Recommended sample size: {best_size:,}")
        print(f"  - Stability (std): {results['results'][best_size]['stability_across_seeds']:.6f}")
        print(f"  - Time per action: {results['results'][best_size]['mean_compute_time']*1000:.2f}ms")

        # Check if 1000 is close to optimal
        if 1000 in results["results"]:
            r_1000 = results["results"][1000]
            if abs(r_1000["stability_across_seeds"] - results["results"][best_size]["stability_across_seeds"]) < 0.001:
                print("\n✓ Current default (1000) is close to optimal")
            else:
                print(f"\n⚠ Consider using {best_size} instead of 1000 for better stability")
    else:
        print("Could not determine optimal sample size")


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

    parser = argparse.ArgumentParser(description="Evaluate impact of expert sample size on manifold adherence")
    parser.add_argument("--num_test_actions", type=int, default=100, help="Number of test actions to evaluate")
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=None, help="Sample sizes to test (default: auto)")
    parser.add_argument("--k", type=int, default=10, help="Number of kNN neighbors")
    parser.add_argument("--num_seeds", type=int, default=5, help="Number of random seeds to test stability")
    parser.add_argument("--output_dir", type=str, default="eval_results/expert_samples_evaluation", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argparse_args)

    GlobalHydra.instance().clear()
    from hydra import initialize, compose

    with initialize(config_path="examples/configs", version_base=None):
        config = compose(config_name=config_name, overrides=hydra_overrides)
        config = Config(**config)
        main_impl(config, args)
