#!/bin/bash
# Run manifold loss vs recoverability experiment.
#
# Outputs (per policy):
# - reliability_*.png (reliability curves)
# - manifold_recoverability_results.json (metrics incl ROC-AUC/PR-AUC)
#
# Notes:
# - This script assumes robomimic tasks (state snapshot/restore via reset_to/get_state).

export HF_ENDPOINT=https://hf-mirror.com

BASE_DIR="/root/much-ado-about-noising"
CHECKPOINT_DIR="${BASE_DIR}/checkpoints"
OUTPUT_BASE="eval_results/manifold_recoverability"

# Common args (tune these for speed/quality)
COLLECT_EPISODES=10         # per condition (OOD/no-OOD)
CRITICAL_STEPS=200          # |T|
M_PERTURB=32                # perturbations per timestep
SIGMAS="0.02 0.05 0.1"      # action noise std (env action space)
N_STEPS="5 10 20"           # recover horizon (decision steps)

COMMON_ARGS="--collect_num_episodes ${COLLECT_EPISODES} --num_critical_steps ${CRITICAL_STEPS} --num_action_perturbations ${M_PERTURB} --action_noise_sigmas ${SIGMAS} --n_steps_ahead ${N_STEPS} --num_expert_samples 5000 --k 10 --policy_num_steps 1 --obs_noise_scale 0.1 --reward_threshold 1e-6 --num_bins 10 --seed 42"

echo "=========================================="
echo "Running manifold recoverability experiment"
echo "=========================================="
echo ""

# Example 1: tool_hang_ph_image + chitransformer
echo "Experiment: tool_hang_ph_image (chitransformer)"
echo "---------------------------------------------------"
python eval_manifold_recoverability.py \
  hydra/job_logging=disabled \
  --config-name main \
  task=tool_hang_ph_image \
  network=chitransformer \
  task.val_dataset_percentage=0.95 \
  -- \
  --mip_model_path ${CHECKPOINT_DIR}/tool_hang_ph_image_mip_chitransformer_384_seed0_success37.pt \
  --flow_model_path ${CHECKPOINT_DIR}/tool_hang_ph_image_flow_chitransformer_384_seed0_success31.pt \
  ${COMMON_ARGS} \
  --output_dir ${OUTPUT_BASE}/tool_hang_ph_image_chitransformer

echo ""
echo "=========================================="
echo "Done."
echo "Output: ${OUTPUT_BASE}"
echo "=========================================="
