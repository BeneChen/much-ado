#!/bin/bash
# Script to evaluate the impact of different expert sample sizes

export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=1

BASE_DIR="/root/much-ado-about-noising"
OUTPUT_BASE="eval_results/expert_samples_evaluation"

echo "=========================================="
echo "Evaluating expert sample size impact"
echo "=========================================="
echo ""

# Test different tasks
TASKS=(
    "tool_hang_ph_image:chitransformer"
    "tool_hang_ph_state:chitransformer"
)

for task_config in "${TASKS[@]}"; do
    IFS=':' read -r task network <<< "$task_config"

    echo "=========================================="
    echo "Evaluating: $task ($network)"
    echo "=========================================="

    python eval_expert_samples_impact.py \
        hydra/job_logging=disabled \
        --config-name main \
        task=${task} \
        network=${network} \
        -- \
        --num_test_actions 200 \
        --k 10 \
        --num_seeds 5 \
        --output_dir ${OUTPUT_BASE}/${task}_${network} \
        --seed 42

    echo ""
done

echo "=========================================="
echo "Evaluation completed!"
echo "Results saved to: ${OUTPUT_BASE}"
echo "=========================================="
