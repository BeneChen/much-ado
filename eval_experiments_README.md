# Manifold Adherence Experiments

This directory contains two experiments for evaluating manifold adherence:

## Experiment 1: Trajectory Manifold vs Success Rate

**Script**: `eval_trajectory_manifold_success.py`

This experiment:
- Runs trajectories using trained policies
- Computes average manifold adherence for each trajectory
- Correlates manifold adherence with success/failure
- Plots success rate vs manifold loss

### Usage

```bash
python eval_trajectory_manifold_success.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path /path/to/mip/model.pt \
    --flow_model_path /path/to/flow/model.pt \
    --num_episodes 100 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --output_dir eval_results/trajectory_manifold_success \
    --seed 42
```

### Arguments

- `--mip_model_path`: Path to MIP model checkpoint (optional)
- `--flow_model_path`: Path to flow model checkpoint (optional)
- `--num_episodes`: Number of episodes to run (default: 100)
- `--num_steps`: Number of sampling steps (default: 1)
- `--num_expert_samples`: Number of expert actions for manifold computation (default: 1000)
- `--k`: Number of kNN neighbors (default: 10)
- `--output_dir`: Output directory for results (default: eval_results/trajectory_manifold_success)
- `--seed`: Random seed (default: 42)

### Output

- `success_vs_manifold_mip.png`: Plot for MIP policy
- `success_vs_manifold_flow.png`: Plot for Flow policy
- `trajectory_manifold_success.json`: JSON file with all results

---

## Experiment 2: Time-step Manifold Adherence

**Script**: `eval_timestep_manifold.py`

This experiment:
- Runs trajectories with and without OOD perturbation
- Computes manifold adherence at each time step
- Plots manifold adherence over time for each trajectory

### Usage

```bash
python eval_timestep_manifold.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path /path/to/mip/model.pt \
    --flow_model_path /path/to/flow/model.pt \
    --num_episodes 20 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --noise_scale 0.1 \
    --output_dir eval_results/timestep_manifold \
    --seed 42
```

### Arguments

- `--mip_model_path`: Path to MIP model checkpoint (optional)
- `--flow_model_path`: Path to flow model checkpoint (optional)
- `--num_episodes`: Number of episodes to run (default: 20)
- `--num_steps`: Number of sampling steps (default: 1)
- `--num_expert_samples`: Number of expert actions for manifold computation (default: 1000)
- `--k`: Number of kNN neighbors (default: 10)
- `--noise_scale`: OOD perturbation noise scale (default: 0.1)
- `--output_dir`: Output directory for results (default: eval_results/timestep_manifold)
- `--seed`: Random seed (default: 42)

### Output

For each policy (MIP and Flow):
- `timestep_manifold_{policy}_no_ood.png`: Plot without OOD perturbation
- `timestep_manifold_{policy}_with_ood.png`: Plot with OOD perturbation
- `timestep_manifold_{policy}.json`: JSON file with all results

### Plot Details

- **Green lines**: Successful trajectories
- **Red lines**: Failed trajectories
- X-axis: Time step
- Y-axis: Manifold loss (off-manifold norm)

---

## Example: Running Both Experiments

```bash
# Experiment 1: Trajectory-level analysis
python eval_trajectory_manifold_success.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path checkpoints/tool_hang_ph_state_mip_chitransformer_384_seed0_success85.pt \
    --flow_model_path checkpoints/tool_hang_ph_state_flow_chitransformer_384_seed0_success70.pt \
    --num_episodes 100 \
    --output_dir eval_results/exp1

# Experiment 2: Time-step analysis
python eval_timestep_manifold.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path checkpoints/tool_hang_ph_state_mip_chitransformer_384_seed0_success85.pt \
    --flow_model_path checkpoints/tool_hang_ph_state_flow_chitransformer_384_seed0_success70.pt \
    --num_episodes 20 \
    --noise_scale 0.1 \
    --output_dir eval_results/exp2
```

## Notes

- Both scripts automatically detect `obs_dim` from the dataset (same as training script)
- Make sure to specify the correct `task` and `network` configs that match your checkpoints
- For image observations, the scripts handle multi-key observations automatically
- The scripts support both state and image observations
