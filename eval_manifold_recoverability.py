"""
Experiment: Manifold loss vs short-horizon recoverability.

Goal
----
Measure correlation between per-timestep manifold loss m_t and recoverability y_t^(n),
where y_t^(n) = 1 if the system enters a "success basin" B within the next n decision steps.

We do NOT measure "returning to the manifold". We measure "returning to the success basin".

Key outputs
-----------
For each setting (policy, OOD/no-OOD, traj_group, n, sigma):
- Reliability curve:  Pr(y=1 | m in bin) vs m
- ROC-AUC / PR-AUC using score = -m (lower manifold loss => more recoverable)

Implementation notes
--------------------
- We collect "critical timesteps" by running normal rollouts and snapshotting env state at each decision step.
- For each sampled timestep, we restore the exact env state and execute a perturbed action, then roll out for n steps.
- This requires env state snapshot/restore. For robomimic EnvRobosuite, this is done via env.get_state()["states"]
  and env.reset_to({"states": state}).

Limitations
-----------
- For tasks without state snapshot support, this script will raise with a helpful error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import loguru
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

import matplotlib.pyplot as plt

from mip.agent import TrainingAgent
from mip.config import Config
from mip.envs.robomimic.robomimic_env import make_vec_env
from mip.torch_utils import set_seed
from utils import manifold_adherence_normalized


# -------------------------
# Expert-action manifold loss
# -------------------------


def get_dataset_factory(config: Config):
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


def extract_expert_actions(
    dataset, config: Optional[Config] = None, num_samples: int = 1000, seed: int = 42
) -> np.ndarray:
    replay_buffer = dataset.replay_buffer
    n_samples = min(num_samples, replay_buffer.n_steps)
    rng = np.random.RandomState(seed)
    indices = rng.choice(replay_buffer.n_steps, n_samples, replace=False)

    actions = replay_buffer["action"][indices]
    # Flatten to (n_samples, act_dim) using first action in sequence
    if actions.ndim == 3:
        actions = actions[:, 0, :]
    elif actions.ndim == 2:
        # may already be (n_samples, act_dim) or flattened horizon*act_dim
        if config is not None:
            act_dim = getattr(config.task, "act_dim", None)
            horizon = getattr(config.task, "horizon", None)
            if act_dim is not None and horizon is not None:
                if actions.shape[1] == horizon * act_dim:
                    actions = actions.reshape(n_samples, horizon, act_dim)[:, 0, :]
    else:
        raise ValueError(f"Unexpected action shape: {actions.shape}")

    return actions


def compute_manifold_loss(action_1d: np.ndarray, expert_actions: np.ndarray, k: int) -> float:
    if action_1d.ndim != 1:
        action_1d = action_1d.reshape(-1)

    # Ensure 2D expert_actions
    if expert_actions.ndim == 1:
        expert_actions = expert_actions.reshape(-1, 1)
    if expert_actions.ndim != 2:
        return float("nan")

    # Align dims (truncate if necessary)
    if expert_actions.shape[1] != action_1d.shape[0]:
        d = min(expert_actions.shape[1], action_1d.shape[0])
        expert_actions = expert_actions[:, :d]
        action_1d = action_1d[:d]

    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto", metric="euclidean")
    nbrs.fit(expert_actions)
    distances, indices = nbrs.kneighbors(action_1d.reshape(1, -1))
    neighbor_actions = expert_actions[indices[0]].T  # (act_dim, k)

    metrics = manifold_adherence_normalized(neighbor_actions, action_1d, method="svd", svd_tol=1e-3)
    return float(metrics["abs_residual"])


# -------------------------
# Env snapshot/restore utils
# -------------------------


def _unwrap_env(env: Any) -> Any:
    """Unwrap common wrappers by following `.env`."""
    seen = set()
    cur = env
    while hasattr(cur, "env") and id(cur) not in seen:
        seen.add(id(cur))
        cur = getattr(cur, "env")
    return cur


def find_robomimic_env_and_wrapper(ms_env: Any) -> Tuple[Any, Any]:
    """
    Given a MultiStepWrapper instance (ms_env), find:
    - wrapper: RobomimicLowdimWrapper or RobomimicImageWrapper (or similar) which holds `env` = EnvRobosuite
    - base_env: EnvRobosuite instance supporting get_state/reset_to
    """
    # MultiStepWrapper.env -> VideoRecordingWrapper -> Robomimic*Wrapper -> EnvRobosuite
    cur = ms_env
    for _ in range(10):
        if hasattr(cur, "env"):
            nxt = cur.env
        else:
            break
        cur = nxt

    # Now walk again but keep last wrapper before EnvRobosuite
    wrapper = ms_env
    cur = ms_env
    for _ in range(15):
        if not hasattr(cur, "env"):
            break
        nxt = cur.env
        wrapper = cur
        cur = nxt
        if hasattr(cur, "reset_to") and hasattr(cur, "get_state"):
            # cur is EnvRobosuite
            return wrapper, cur

    raise RuntimeError(
        "Could not find underlying robomimic env supporting get_state/reset_to. "
        "This experiment requires state snapshot/restore (robomimic/robosuite)."
    )


def multistep_reset_buffers_to_obs(ms_env: Any, obs: Any):
    """Reset MultiStepWrapper buffers so that next policy query sees consistent obs history."""
    # MultiStepWrapper fields: obs (deque), reward(list), done(list), info(defaultdict(deque))
    if not hasattr(ms_env, "n_obs_steps"):
        raise RuntimeError("Expected MultiStepWrapper-like env with n_obs_steps.")
    from collections import defaultdict, deque

    ms_env.obs = deque([obs], maxlen=ms_env.n_obs_steps + 1)
    ms_env.reward = []
    ms_env.done = []
    ms_env.info = defaultdict(lambda: deque(maxlen=ms_env.n_obs_steps + 1))


def restore_env_state(ms_env: Any, state: np.ndarray) -> Any:
    """
    Restore underlying robomimic env state and return the observation in *ms_env* observation format.
    """
    wrapper, base_env = find_robomimic_env_and_wrapper(ms_env)
    raw_obs = base_env.reset_to({"states": state})
    # wrapper may have get_observation(raw_obs=...) (image) or get_observation() (lowdim)
    if hasattr(wrapper, "get_observation"):
        try:
            obs = wrapper.get_observation(raw_obs)
        except TypeError:
            obs = wrapper.get_observation()
    else:
        # fallback: try base env obs
        obs = raw_obs

    multistep_reset_buffers_to_obs(ms_env, obs)
    # Return stacked obs format expected by agent (MultiStepWrapper.reset returns (obs, info))
    obs_stacked = ms_env._get_obs(ms_env.n_obs_steps)  # type: ignore[attr-defined]
    return obs_stacked


def snapshot_env_state(ms_env: Any) -> np.ndarray:
    _wrapper, base_env = find_robomimic_env_and_wrapper(ms_env)
    st = base_env.get_state()
    if not isinstance(st, dict) or "states" not in st:
        raise RuntimeError(f"Unexpected get_state() format: {type(st)} keys={list(st.keys()) if isinstance(st, dict) else None}")
    return np.array(st["states"])


# -------------------------
# Recoverability definitions
# -------------------------


def is_in_success_basin(
    reward: Any,
    terminated: Any,
    info: Any,
    reward_threshold: float,
) -> bool:
    """
    Basin predicate B. Preference order:
    - info['success'|'task_success'|'is_success'] if present
    - else reward >= threshold
    - else terminated
    """
    # Gym vector env can return info as dict of arrays; handle best-effort.
    def _extract_scalar(x):
        if isinstance(x, (list, tuple)) and len(x) == 1:
            return x[0]
        if isinstance(x, np.ndarray) and x.size == 1:
            return x.reshape(()).item()
        return x

    # info may be dict with many keys
    if isinstance(info, dict):
        for k in ["success", "task_success", "is_success", "episode_success"]:
            if k in info:
                v = _extract_scalar(info[k])
                try:
                    return bool(v)
                except Exception:
                    pass

    r = _extract_scalar(reward)
    try:
        if float(r) >= reward_threshold:
            return True
    except Exception:
        pass

    t = _extract_scalar(terminated)
    try:
        return bool(t)
    except Exception:
        return False


# -------------------------
# Data structures
# -------------------------


@dataclass
class CriticalStep:
    state: np.ndarray
    obs: Any  # stacked obs at this step (as seen by policy)
    base_action_1d: np.ndarray  # first action in sequence (env action space)
    manifold_m: float
    traj_success: int  # 0/1 label of original trajectory outcome
    source_ood: int  # 0/1 whether this step came from OOD rollout


# -------------------------
# Rollout collection
# -------------------------


def extract_single_env_obs(obs: Any) -> Any:
    """
    Extract observation for single env from vectorized env output.
    Handles both dict (image-based) and array (state-based) observations.
    """
    if isinstance(obs, dict):
        # For dict obs, each value has shape (num_envs, ...), extract first env
        return {k: v[0] if isinstance(v, np.ndarray) and v.ndim > 0 else v for k, v in obs.items()}
    elif isinstance(obs, np.ndarray):
        # For array obs, shape is (num_envs, ...), extract first env
        return obs[0] if obs.ndim > 0 else obs
    else:
        # Fallback: try indexing if it's a list/tuple
        return obs[0] if hasattr(obs, '__getitem__') and hasattr(obs, '__len__') and len(obs) > 0 else obs


def perturb_observation(obs: Any, noise_scale: float) -> Any:
    if isinstance(obs, dict):
        out = {}
        for k, v in obs.items():
            out[k] = v + np.random.normal(0, noise_scale, size=v.shape)
        return out
    return obs + np.random.normal(0, noise_scale, size=obs.shape)


def sample_policy_action_sequence(
    agent: TrainingAgent, obs_dict: Dict[str, torch.Tensor], config: Config, num_steps: int
) -> torch.Tensor:
    num_envs = 1
    act_0 = torch.randn((num_envs, config.task.horizon, config.task.act_dim), device=config.optimization.device)
    with torch.no_grad():
        act_normed = agent.sample(
            act_0=act_0,
            obs=obs_dict,
            num_steps=num_steps,
            use_ema=True,
        )
    return act_normed


def obs_to_agent_input(obs: Any, dataset, config: Config) -> Dict[str, torch.Tensor]:
    """
    Convert observation to agent input format.
    obs is already stacked by MultiStepWrapper: (obs_steps, ...) for state or dict of (obs_steps, ...) for images.
    We need to add batch dimension: (1, obs_steps, ...)
    """
    if config.task.obs_type == "state":
        # obs is stacked: (obs_steps, obs_dim)
        # Add batch dimension: (1, obs_steps, obs_dim)
        obs_batch = obs[np.newaxis, :].astype(np.float32)
        obs_normalized = dataset.normalizer["obs"]["state"].normalize(obs_batch)
        obs_tensor = torch.tensor(obs_normalized, device=config.optimization.device, dtype=torch.float32)
        return {"state": obs_tensor}
    # image: obs is dict of stacked arrays for each key
    obs_dict: Dict[str, torch.Tensor] = {}
    for k in obs:
        # obs[k] is stacked: (obs_steps, C, H, W) or (obs_steps, dim)
        # Add batch dimension: (1, obs_steps, C, H, W) or (1, obs_steps, dim)
        obs_batch = obs[k][np.newaxis, :].astype(np.float32)
        obs_normalized = dataset.normalizer["obs"][k].normalize(obs_batch)
        obs_tensor = torch.tensor(obs_normalized, device=config.optimization.device, dtype=torch.float32)
        obs_dict[k] = obs_tensor
    return obs_dict


def unnormalize_action_sequence(act_normed: torch.Tensor, dataset, config: Config) -> np.ndarray:
    act_normed_np = act_normed.detach().cpu().numpy()
    # take predicted action window
    act_normed_np = act_normed_np[
        :, config.task.obs_steps - 1 : config.task.obs_steps - 1 + config.task.act_steps, :
    ]
    act = dataset.normalizer["action"].unnormalize(act_normed_np)
    if hasattr(config.task, "abs_action") and config.task.abs_action:
        if hasattr(dataset, "undo_transform_action"):
            act = dataset.undo_transform_action(act)
    return act


def collect_critical_steps(
    agent: TrainingAgent,
    envs,
    dataset,
    config: Config,
    expert_actions: np.ndarray,
    k: int,
    num_episodes: int,
    num_steps: int,
    use_ood: bool,
    obs_noise_scale: float,
) -> List[CriticalStep]:
    """
    Run rollouts and collect per-decision-step snapshots: (state, obs, base action, manifold m).
    """
    agent.eval()
    num_envs = 1
    ms_env = envs.envs[0]  # SyncVectorEnv with num_envs=1

    critical: List[CriticalStep] = []
    episodes = 0

    pbar = tqdm(total=num_episodes, desc=f"Collect rollouts (OOD={use_ood})")
    while episodes < num_episodes:
        obs, _info = envs.reset()
        # Extract single env obs from vectorized output (handles both dict and array)
        obs = extract_single_env_obs(obs)
        ep_reward = 0.0
        t = 0

        # store per-step items, fill traj_success at end
        per_step: List[Tuple[np.ndarray, Any, np.ndarray, float]] = []

        while t < config.task.max_episode_steps:
            if use_ood:
                obs = perturb_observation(obs, noise_scale=obs_noise_scale)

            # snapshot BEFORE action
            state = snapshot_env_state(ms_env)

            obs_dict = obs_to_agent_input(obs, dataset, config)
            act_normed = sample_policy_action_sequence(agent, obs_dict, config, num_steps=num_steps)
            act_seq = unnormalize_action_sequence(act_normed, dataset, config)  # (1, act_steps, act_dim)

            # first action for manifold metric / perturbation
            base_action_1d = act_seq[0, 0, :].astype(np.float32).copy()
            m = compute_manifold_loss(base_action_1d, expert_actions, k=k)

            per_step.append((state, obs, base_action_1d, m))

            # step env with the full sequence
            obs, reward, terminated, truncated, info = envs.step(act_seq)
            # Extract single env obs from vectorized output
            obs = extract_single_env_obs(obs)
            # Extract single env reward/terminated/truncated
            if isinstance(reward, (list, np.ndarray)):
                ep_reward += float(reward[0])
            else:
                ep_reward += float(reward)
            t += config.task.act_steps

            # Check termination/truncation (handle both array and scalar)
            term = terminated[0] if isinstance(terminated, (list, np.ndarray)) else terminated
            trunc = truncated[0] if isinstance(truncated, (list, np.ndarray)) else truncated
            if bool(term) or bool(trunc):
                break

        traj_success = 1 if ep_reward > 0 else 0
        for (state, obs_at_t, a0, m) in per_step:
            critical.append(
                CriticalStep(
                    state=state,
                    obs=obs_at_t,
                    base_action_1d=a0,
                    manifold_m=m,
                    traj_success=traj_success,
                    source_ood=1 if use_ood else 0,
                )
            )

        episodes += 1
        pbar.update(1)
    pbar.close()
    return critical


# -------------------------
# Perturb + rollout short horizon to get y^(n)
# -------------------------


def clip_action_to_space(action_1d: np.ndarray, action_space) -> np.ndarray:
    """
    Clip action to action space bounds.
    Handles both single action space (act_dim,) and MultiStepWrapper space (n_action_steps, act_dim).
    """
    a = action_1d.copy()
    if hasattr(action_space, "low") and hasattr(action_space, "high"):
        low = np.array(action_space.low)
        high = np.array(action_space.high)

        # If action_space is from MultiStepWrapper, it has shape (n_action_steps, act_dim)
        # We need to extract the single action space (act_dim,)
        if low.ndim > 1 and low.shape[0] > 1:
            # This is a stacked action space, extract first action's bounds
            low = low[0]
            high = high[0]

        # Ensure shapes match
        if a.shape != low.shape:
            # Try to match by taking first elements if action is longer
            if len(a) <= len(low):
                low = low[:len(a)]
                high = high[:len(a)]
            else:
                # Action is longer than space bounds, this shouldn't happen but handle gracefully
                loguru.logger.warning(f"Action shape {a.shape} doesn't match space bounds {low.shape}, clipping may be incorrect")
                return a

        a = np.clip(a, low, high)
    return a


def rollout_recoverability_from_state(
    agent: TrainingAgent,
    envs,
    dataset,
    config: Config,
    start_state: np.ndarray,
    start_obs: Any,  # Not used, kept for API compatibility
    first_action_1d: np.ndarray,
    n_steps_ahead: int,
    reward_threshold: float,
    policy_num_steps: int,
) -> int:
    """
    Restore state, execute first_action_1d (tiled to act_steps), then follow policy for n_steps_ahead-1 steps.
    Returns y in {0,1} for reaching basin within horizon.
    """
    ms_env = envs.envs[0]
    # restore_env_state returns the correct stacked observation after restoring state
    obs = restore_env_state(ms_env, start_state)

    # Step 1: apply perturbed action
    a_seq = np.tile(first_action_1d[None, None, :], (1, config.task.act_steps, 1)).astype(np.float32)
    obs, reward, terminated, truncated, info = envs.step(a_seq)
    obs = extract_single_env_obs(obs)
    # Extract single env reward/terminated/truncated
    r = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
    term = terminated[0] if isinstance(terminated, (list, np.ndarray)) else terminated
    trunc = truncated[0] if isinstance(truncated, (list, np.ndarray)) else truncated
    if is_in_success_basin(r, term, info, reward_threshold):
        print("in condition 1")
        return 1
    if bool(term) or bool(trunc):
        print("in condition 2")
        return 0

    # Steps 2..n: follow policy
    steps_done = 1
    while steps_done < n_steps_ahead:
        loguru.logger.info(f"in condition 3, steps_done: {steps_done}")
        obs_dict = obs_to_agent_input(obs, dataset, config)
        act_normed = sample_policy_action_sequence(agent, obs_dict, config, num_steps=policy_num_steps)
        act_seq = unnormalize_action_sequence(act_normed, dataset, config)
        obs, reward, terminated, truncated, info = envs.step(act_seq)
        obs = extract_single_env_obs(obs)
        # Extract single env reward/terminated/truncated
        r = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
        term = terminated[0] if isinstance(terminated, (list, np.ndarray)) else terminated
        trunc = truncated[0] if isinstance(truncated, (list, np.ndarray)) else truncated
        if is_in_success_basin(r, term, info, reward_threshold):
            loguru.logger.info("in condition 4")
            return 1
        if bool(term) or bool(trunc):
            loguru.logger.info("in condition 5")
            return 0
        steps_done += 1

    return 0


# -------------------------
# Metrics + plotting
# -------------------------


def compute_reliability_curve(m: np.ndarray, y: np.ndarray, num_bins: int) -> Dict[str, Any]:
    finite = np.isfinite(m)
    m = m[finite]
    y = y[finite]
    if len(m) == 0:
        return {"bin_centers": [], "p": [], "counts": []}

    # Quantile bins to stabilize counts
    qs = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(m, qs)
    # Ensure strictly increasing edges
    edges = np.unique(edges)
    if len(edges) < 3:
        return {"bin_centers": [], "p": [], "counts": []}

    bin_ids = np.digitize(m, edges[1:-1], right=False)
    centers = []
    ps = []
    counts = []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        ps.append(float(np.mean(y[mask])))
        counts.append(int(mask.sum()))
    return {"bin_centers": centers, "p": ps, "counts": counts, "edges": edges.tolist()}


def safe_auc(y: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
    }


def plot_reliability(
    curve: Dict[str, Any],
    title: str,
    save_path: Path,
):
    xs = curve.get("bin_centers", [])
    ps = curve.get("p", [])
    counts = curve.get("counts", [])
    if len(xs) == 0:
        return

    plt.figure(figsize=(7, 5))
    plt.plot(xs, ps, marker="o", linewidth=2)
    plt.ylim(-0.05, 1.05)
    plt.xlabel("Manifold loss m (bin center)")
    plt.ylabel("Pr(recover within n steps)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    # annotate counts lightly
    for x, p, c in zip(xs, ps, counts):
        plt.annotate(str(c), (x, p), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, alpha=0.7)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


# -------------------------
# Main experiment
# -------------------------


def main_impl(config: Config, args):
    set_seed(args.seed)

    # Force single env for deterministic snapshot/restore
    config.task.num_envs = 1

    device = config.optimization.device
    loguru.logger.info(f"Using device: {device}")

    # Dataset + expert actions
    make_dataset_fn = get_dataset_factory(config)
    dataset = make_dataset_fn(config.task, mode="train")
    expert_actions = extract_expert_actions(dataset, config=config, num_samples=args.num_expert_samples, seed=args.seed)
    loguru.logger.info(f"Expert actions: {expert_actions.shape} (sampled={len(expert_actions)})")

    # Env
    envs = make_vec_env(config.task, seed=args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Policies
    policies: List[Tuple[str, Optional[str]]] = [("MIP", args.mip_model_path), ("Flow", args.flow_model_path)]
    policies = [(n, p) for (n, p) in policies if p not in (None, "None")]

    if len(policies) == 0:
        raise ValueError("No model paths provided. Set --mip_model_path and/or --flow_model_path.")

    for policy_name, model_path in policies:
        loguru.logger.info("=" * 80)
        loguru.logger.info(f"Policy: {policy_name}")
        loguru.logger.info("=" * 80)

        agent = TrainingAgent(config)
        agent.load(model_path, load_optimizer=False)
        agent.eval()

        # Step 1: collect critical steps from rollouts (both OOD and no-OOD)
        steps_no_ood = collect_critical_steps(
            agent=agent,
            envs=envs,
            dataset=dataset,
            config=config,
            expert_actions=expert_actions,
            k=args.k,
            num_episodes=args.collect_num_episodes,
            num_steps=args.policy_num_steps,
            use_ood=False,
            obs_noise_scale=args.obs_noise_scale,
        )
        steps_ood = collect_critical_steps(
            agent=agent,
            envs=envs,
            dataset=dataset,
            config=config,
            expert_actions=expert_actions,
            k=args.k,
            num_episodes=args.collect_num_episodes,
            num_steps=args.policy_num_steps,
            use_ood=True,
            obs_noise_scale=args.obs_noise_scale,
        )
        all_steps = steps_no_ood + steps_ood
        loguru.logger.info(f"Collected critical steps: no_ood={len(steps_no_ood)} ood={len(steps_ood)} total={len(all_steps)}")

        # Step 1b: sample T timesteps
        rng = np.random.RandomState(args.seed)
        if len(all_steps) == 0:
            raise RuntimeError("No critical steps collected.")
        idxs = rng.choice(len(all_steps), size=min(args.num_critical_steps, len(all_steps)), replace=False)
        sampled = [all_steps[i] for i in idxs]
        loguru.logger.info(f"Sampled |T|={len(sampled)} critical steps")

        # Evaluate for each (sigma, n)
        sigmas = [float(s) for s in args.action_noise_sigmas]
        n_list = [int(n) for n in args.n_steps_ahead]
        traj_groups = {
            "all": lambda cs: True,
            "traj_success": lambda cs: cs.traj_success == 1,
            "traj_fail": lambda cs: cs.traj_success == 0,
        }
        source_groups = {
            "no_ood": lambda cs: cs.source_ood == 0,
            "ood": lambda cs: cs.source_ood == 1,
        }

        results: Dict[str, Any] = {
            "policy": policy_name,
            "model_path": model_path,
            "k": args.k,
            "num_critical_steps": len(sampled),
            "M": args.num_action_perturbations,
            "sigmas": sigmas,
            "n_steps_ahead": n_list,
            "reward_threshold": args.reward_threshold,
            "splits": {},
        }

        for n_ahead in n_list:
            for sigma in sigmas:
                for source_name, source_pred in source_groups.items():
                    for traj_name, traj_pred in traj_groups.items():
                        key = f"{source_name}/{traj_name}/n{n_ahead}/sigma{sigma}"
                        filtered = [cs for cs in sampled if source_pred(cs) and traj_pred(cs)]
                        if len(filtered) == 0:
                            continue

                        m_vals: List[float] = []
                        y_vals: List[int] = []

                        # Get single action space from underlying env (not MultiStepWrapper's stacked space)
                        # MultiStepWrapper wraps the env, so we need to go through the wrappers
                        ms_env = envs.envs[0]  # Get MultiStepWrapper
                        # Get the underlying env's action space (before MultiStepWrapper)
                        underlying_env = ms_env.env
                        # Unwrap through VideoRecordingWrapper if present
                        while hasattr(underlying_env, "env") and hasattr(underlying_env, "action_space"):
                            if hasattr(underlying_env.env, "action_space"):
                                underlying_env = underlying_env.env
                            else:
                                break
                        action_space = underlying_env.action_space

                        pbar = tqdm(filtered, desc=f"{policy_name} {key}", leave=False)
                        for cs in pbar:
                            # For each critical step, do M perturbations
                            base = cs.base_action_1d.astype(np.float32)
                            for _j in range(args.num_action_perturbations):
                                noise = rng.normal(0.0, sigma, size=base.shape).astype(np.float32)
                                a_pert = clip_action_to_space(base + noise, action_space)
                                m = compute_manifold_loss(a_pert.astype(np.float32), expert_actions, k=args.k)
                                y = rollout_recoverability_from_state(
                                    agent=agent,
                                    envs=envs,
                                    dataset=dataset,
                                    config=config,
                                    start_state=cs.state,
                                    start_obs=cs.obs,
                                    first_action_1d=a_pert,
                                    n_steps_ahead=n_ahead,
                                    reward_threshold=args.reward_threshold,
                                    policy_num_steps=args.policy_num_steps,
                                )
                                loguru.logger.info(f"m: {m}, y: {y}")
                                m_vals.append(m)
                                y_vals.append(int(y))
                        pbar.close()

                        m_arr = np.array(m_vals, dtype=np.float32)
                        y_arr = np.array(y_vals, dtype=np.int32)
                        curve = compute_reliability_curve(m_arr, y_arr, num_bins=args.num_bins)
                        aucs = safe_auc(y_arr, score=-m_arr)  # score higher => more recoverable
                        print("aucs", aucs)
                        print("m_arr", m_arr)
                        print("y_arr", y_arr)
                        print("curve", curve)

                        results["splits"][key] = {
                            "count": int(len(y_arr)),
                            "mean_m": float(np.nanmean(m_arr)),
                            "recover_rate": float(np.mean(y_arr)) if len(y_arr) else float("nan"),
                            "reliability_curve": curve,
                            "auc": aucs,
                        }

                        # Plot reliability curve
                        title = f"{policy_name} | {source_name} | {traj_name} | n={n_ahead} | sigma={sigma} | ROC-AUC={aucs['roc_auc']:.3f} PR-AUC={aucs['pr_auc']:.3f}"
                        plot_path = output_dir / policy_name.lower() / f"reliability_{source_name}_{traj_name}_n{n_ahead}_sigma{sigma}.png"
                        plot_reliability(curve, title=title, save_path=plot_path)

        # Save JSON
        out_json = output_dir / policy_name.lower() / "manifold_recoverability_results.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        loguru.logger.info(f"Saved results: {out_json}")


if __name__ == "__main__":
    import sys
    from hydra.core.global_hydra import GlobalHydra

    original_argv = sys.argv.copy()
    argparse_args: List[str] = []
    hydra_overrides: List[str] = []
    config_name = "main"

    if "--" in original_argv:
        sep = original_argv.index("--")
        argparse_args = original_argv[sep + 1 :]
        i = 1
        while i < sep:
            arg = original_argv[i]
            if arg.startswith("--config-name"):
                if "=" in arg:
                    config_name = arg.split("=", 1)[1]
                elif i + 1 < sep:
                    config_name = original_argv[i + 1]
                    i += 1
            elif "=" in arg:
                hydra_overrides.append(arg)
            i += 1
    else:
        i = 1
        while i < len(original_argv):
            arg = original_argv[i]
            if arg.startswith("--config-name"):
                if "=" in arg:
                    config_name = arg.split("=", 1)[1]
                elif i + 1 < len(original_argv):
                    config_name = original_argv[i + 1]
                    i += 1
            elif arg.startswith("--") and "=" not in arg:
                argparse_args.append(arg)
            elif "=" in arg:
                hydra_overrides.append(arg)
            i += 1

    parser = argparse.ArgumentParser()
    parser.add_argument("--mip_model_path", type=str, default=None)
    parser.add_argument("--flow_model_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="eval_results/manifold_recoverability")
    parser.add_argument("--seed", type=int, default=42)

    # Sampling critical timesteps
    parser.add_argument("--collect_num_episodes", type=int, default=10, help="Episodes to collect per condition (OOD/no-OOD)")
    parser.add_argument("--num_critical_steps", type=int, default=200, help="|T| number of sampled timesteps")

    # Perturbation
    parser.add_argument("--num_action_perturbations", type=int, default=32, help="M perturbations per timestep")
    parser.add_argument(
        "--action_noise_sigmas",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.1],
        help="Gaussian noise std in env action space",
    )

    # Recoverability horizons
    parser.add_argument("--n_steps_ahead", type=int, nargs="+", default=[10, 20], help="n decision steps ahead")

    # Manifold parameters
    parser.add_argument("--num_expert_samples", type=int, default=1000)
    parser.add_argument("--k", type=int, default=10)

    # Policy sampling
    parser.add_argument("--policy_num_steps", type=int, default=1, help="Diffusion sampling steps used by agent.sample")

    # OOD obs noise for collecting critical timesteps
    parser.add_argument("--obs_noise_scale", type=float, default=0.1)

    # Basin predicate
    parser.add_argument(
        "--reward_threshold",
        type=float,
        default=1e-6,
        help="If no explicit success flag in info, treat reward>=threshold as success basin",
    )

    # Reliability curve bins
    parser.add_argument("--num_bins", type=int, default=10)

    args = parser.parse_args(argparse_args)

    GlobalHydra.instance().clear()
    from hydra import initialize, compose

    with initialize(config_path="examples/configs", version_base=None):
        cfg = compose(config_name=config_name, overrides=hydra_overrides)
        cfg = Config(**cfg)
        main_impl(cfg, args)
