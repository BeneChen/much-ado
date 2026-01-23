#!/bin/bash
# Script to run timestep manifold per-trajectory experiments
# This script generates one plot per trajectory with both OOD and no-OOD lines

BASE_DIR="/root/much-ado-about-noising"
CHECKPOINT_DIR="${BASE_DIR}/checkpoints"
OUTPUT_BASE="eval_results/timestep_manifold_per_traj"

# Common parameters
COMMON_ARGS="--num_episodes 20 --num_steps 1 --num_expert_samples 1000 --k 10 --noise_scale 0.1 --seed 42"

echo "=========================================="
echo "Running timestep manifold per-trajectory experiments"
echo "=========================================="
echo ""

# Experiment 1: tool_hang_ph_state with chitransformer
echo "Experiment 1: tool_hang_ph_state (chitransformer)"
echo "---------------------------------------------------"
python eval_timestep_manifold_per_traj.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path ${CHECKPOINT_DIR}/tool_hang_ph_state_mip_chitransformer_384_seed0_success85.pt \
    --flow_model_path ${CHECKPOINT_DIR}/tool_hang_ph_state_flow_chitransformer_384_seed0_success70.pt \
    ${COMMON_ARGS} \
    --output_dir ${OUTPUT_BASE}/tool_hang_ph_state_chitransformer
echo ""

# Experiment 2: tool_hang_ph_image with chitransformer
echo "Experiment 2: tool_hang_ph_image (chitransformer)"
echo "---------------------------------------------------"
python eval_timestep_manifold_per_traj.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_image \
    network=chitransformer \
    -- \
    --mip_model_path ${CHECKPOINT_DIR}/tool_hang_ph_image_mip_chitransformer_384_seed0_success37.pt \
    --flow_model_path ${CHECKPOINT_DIR}/tool_hang_ph_image_flow_chitransformer_384_seed0_success31.pt \
    ${COMMON_ARGS} \
    --output_dir ${OUTPUT_BASE}/tool_hang_ph_image_chitransformer
echo ""

# Experiment 3: tool_hang_ph_image with chiunet
echo "Experiment 3: tool_hang_ph_image (chiunet)"
echo "---------------------------------------------------"
python eval_timestep_manifold_per_traj.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_image \
    network=chiunet \
    -- \
    --mip_model_path ${CHECKPOINT_DIR}/tool_hang_ph_image_mip_chiunet_256_seed0_success60.pt \
    --flow_model_path ${CHECKPOINT_DIR}/tool_hang_ph_image_flow_chiunet_256_seed0_success41.pt \
    ${COMMON_ARGS} \
    --output_dir ${OUTPUT_BASE}/tool_hang_ph_image_chiunet
echo ""

# Uncomment below experiments if you have the checkpoints available
# # Experiment 4: lift_ph_image with chitransformer (only flow available)
# echo "Experiment 4: lift_ph_image (chitransformer, flow only)"
# echo "---------------------------------------------------"
# python eval_timestep_manifold_per_traj.py \
#     hydra/job_logging=disabled \
#     --config-name main \
#     task=lift_ph_image \
#     network=chitransformer \
#     -- \
#     --mip_model_path None \
#     --flow_model_path ${CHECKPOINT_DIR}/lift_ph_image_flow_chitransformer_384_seed0_success100.pt \
#     ${COMMON_ARGS} \
#     --output_dir ${OUTPUT_BASE}/lift_ph_image_chitransformer
# echo ""

# # Experiment 5: lift_ph_state with chiunet (only flow available)
# echo "Experiment 5: lift_ph_state (chiunet, flow only)"
# echo "---------------------------------------------------"
# python eval_timestep_manifold_per_traj.py \
#     hydra/job_logging=disabled \
#     --config-name main \
#     task=lift_ph_state \
#     network=chiunet \
#     -- \
#     --mip_model_path None \
#     --flow_model_path ${CHECKPOINT_DIR}/lift_ph_state_flow_chiunet_256_seed0_success100.pt \
#     ${COMMON_ARGS} \
#     --output_dir ${OUTPUT_BASE}/lift_ph_state_chiunet
# echo ""

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
echo ""
echo "Output directory: ${OUTPUT_BASE}"
echo "Each trajectory will have its own plot file named: traj_XXX_success.png or traj_XXX_fail.png"
echo "Plots are organized by policy (mip/flow) in subdirectories"
