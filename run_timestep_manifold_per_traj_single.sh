#!/bin/bash
# Single experiment script for timestep manifold per-trajectory
# Usage: ./run_timestep_manifold_per_traj_single.sh [task] [network] [mip_model] [flow_model]

# Default values
TASK=${1:-tool_hang_ph_image}
NETWORK=${2:-chitransformer}
MIP_MODEL=${3:-checkpoints/tool_hang_ph_image_mip_chitransformer_384_seed0_success37.pt}
FLOW_MODEL=${4:-checkpoints/tool_hang_ph_image_flow_chitransformer_384_seed0_success31.pt}
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0
# Output directory
OUTPUT_DIR="eval_results/timestep_manifold_per_traj_sample5000/${TASK}_${NETWORK}"

echo "=========================================="
echo "Running timestep manifold per-trajectory experiment"
echo "=========================================="
echo "Task: ${TASK}"
echo "Network: ${NETWORK}"
echo "MIP Model: ${MIP_MODEL}"
echo "Flow Model: ${FLOW_MODEL}"
echo "Output: ${OUTPUT_DIR}"
echo ""

python eval_timestep_manifold_per_traj.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=${TASK} \
    network=${NETWORK} \
    -- \
    --mip_model_path ${MIP_MODEL} \
    --flow_model_path ${FLOW_MODEL} \
    --num_episodes 20 \
    --num_steps 1 \
    --num_expert_samples 5000 \
    --k 10 \
    --noise_scale 0.1 \
    --output_dir ${OUTPUT_DIR} \
    --seed 42

echo ""
echo "=========================================="
echo "Experiment completed!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================="
