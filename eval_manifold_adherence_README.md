# Manifold Adherence Evaluation (Section 5.1)

This script evaluates manifold adherence (off-manifold norm) on OOD states, as described in Section 5.1 "Manifold adherence, not reconstruction, drives performance" of the paper.

## Overview

The evaluation:
1. **Extracts expert trajectories** from the training dataset
2. **Generates OOD states** by perturbing expert states with Gaussian noise
3. **Finds k nearest neighbor expert actions** for each OOD state (using kNN in state space)
4. **Computes off-manifold norm** for predicted actions using the `manifold_adherence_normalized` function from `utils.py`
5. **Compares MIP and flow methods** on this metric

## Usage

```bash
python eval_manifold_adherence.py \
    hydra/job_logging=disabled \
    --config-name main \
    -- \
    --mip_model_path /path/to/mip/model.pt \
    --flow_model_path /path/to/flow/model.pt \
    --num_trajectories 100 \
    --num_ood 1000 \
    --k 10 \
    --noise_scale 0.1 \
    --num_steps 1 \
    --seed 42

python eval_manifold_adherence.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_image \
    network=chitransformer \
    optimization.loss_type=flow \
    -- \
    --mip_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_image_mip_chitransformer_384_seed0_success37.pt \
    --flow_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_image_flow_chitransformer_384_seed0_success31.pt \
    --num_trajectories 100 \
    --num_ood 1000 \
    --k 10 \
    --noise_scale 0.1 \
    --num_steps 1 \
    --seed 42


python eval_manifold_adherence.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_state_mip_chitransformer_384_seed0_success85.pt \
    --flow_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_state_flow_chitransformer_384_seed0_success70.pt \
    --num_trajectories 100 \
    --num_ood 1000 \
    --k 10 \
    --noise_scale 0.1 \
    --num_steps 1 \
    --seed 42

```

### Arguments

- `--mip_model_path`: Path to trained MIP model checkpoint (required)
- `--flow_model_path`: Path to trained flow model checkpoint (required)
- `--num_trajectories`: Number of expert trajectories to extract (default: 100)
- `--num_ood`: Number of OOD states to generate and evaluate (default: 1000)
- `--k`: Number of kNN neighbors to use for manifold subspace (default: 10)
- `--noise_scale`: Scale of Gaussian noise for perturbing states (default: 0.1)
- `--num_steps`: Number of ODE integration steps for sampling (default: 1)
- `--seed`: Random seed for reproducibility (default: 42)

### Configuration

The script uses Hydra to load configuration from `examples/configs/main.yaml`. Make sure to set the correct task configuration (e.g., environment name, observation type) before running.

Example: For a lift task with state observations, your config should specify:
```yaml
task:
  env_name: lift
  obs_type: state
  ...
```

## Output

The script generates two output files in `eval_results/`:

1. **`manifold_adherence_comparison.json`**: JSON format with all metrics for programmatic access
2. **`manifold_adherence_comparison.txt`**: Human-readable text format with comparison results

### Metrics

- **off_manifold_norm_mean**: Mean absolute residual norm (off-manifold component)
- **off_manifold_norm_rel_mean**: Mean relative residual norm (normalized by action norm)
- **off_manifold_energy_mean**: Mean relative energy in off-manifold component
- Plus standard deviations and medians for each metric

**Lower values indicate better manifold adherence** (i.e., predictions stay closer to the expert action manifold).

## Example Output

```
COMPARISON: MIP vs Flow
================================================================================
off_manifold_norm_mean:
  MIP:   0.123456
  Flow:  0.234567
  Diff:  -0.111111 (-47.37%)
  Winner: MIP (better)

off_manifold_norm_rel_mean:
  MIP:   0.045678
  Flow:  0.056789
  Diff:  -0.011111 (-19.56%)
  Winner: MIP (better)
```

## Theory

The off-manifold norm measures how much of a predicted action lies outside the subspace spanned by k nearest neighbor expert actions. This is computed as:

```
||a - P_A(a)||_2
```

where:
- `a` is the predicted action
- `A` is a matrix whose columns are the k nearest neighbor expert actions
- `P_A(a)` is the projection of `a` onto the column space of `A`

A lower off-manifold norm indicates better adherence to the expert action manifold, which is hypothesized to correlate with better performance on OOD states (Section 5.1).
