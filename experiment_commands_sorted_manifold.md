# Sorted Manifold Success 实验指令

根据现有 checkpoints 生成的实验命令。

## 1. tool_hang_ph_state (chitransformer)

```bash
python eval_manifold_success_sorted.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_state \
    network=chitransformer \
    -- \
    --mip_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_state_mip_chitransformer_384_seed0_success85.pt \
    --flow_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_state_flow_chitransformer_384_seed0_success70.pt \
    --num_episodes 100 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --output_dir eval_results/sorted_manifold_success/tool_hang_ph_state_chitransformer \
    --seed 42
```

## 2. tool_hang_ph_image (chitransformer)

```bash
python eval_manifold_success_sorted.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_image \
    network=chitransformer \
    -- \
    --mip_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_image_mip_chitransformer_384_seed0_success37.pt \
    --flow_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_image_flow_chitransformer_384_seed0_success31.pt \
    --num_episodes 100 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --output_dir eval_results/sorted_manifold_success/tool_hang_ph_image_chitransformer \
    --seed 42
```

## 3. tool_hang_ph_image (chiunet)

```bash
python eval_manifold_success_sorted.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_image \
    network=chiunet \
    -- \
    --mip_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_image_mip_chiunet_256_seed0_success60.pt \
    --flow_model_path /root/much-ado-about-noising/checkpoints/tool_hang_ph_image_flow_chiunet_256_seed0_success41.pt \
    --num_episodes 100 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --output_dir eval_results/sorted_manifold_success/tool_hang_ph_image_chiunet \
    --seed 42
```

## 4. lift_ph_image (chitransformer, 只有 Flow)

```bash
python eval_manifold_success_sorted.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=lift_ph_image \
    network=chitransformer \
    -- \
    --mip_model_path None \
    --flow_model_path /root/much-ado-about-noising/checkpoints/lift_ph_image_flow_chitransformer_384_seed0_success100.pt \
    --num_episodes 100 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --output_dir eval_results/sorted_manifold_success/lift_ph_image_chitransformer \
    --seed 42
```

## 5. lift_ph_state (chiunet, 只有 Flow)

```bash
python eval_manifold_success_sorted.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=lift_ph_state \
    network=chiunet \
    -- \
    --mip_model_path None \
    --flow_model_path /root/much-ado-about-noising/checkpoints/lift_ph_state_flow_chiunet_256_seed0_success100.pt \
    --num_episodes 100 \
    --num_steps 1 \
    --num_expert_samples 1000 \
    --k 10 \
    --output_dir eval_results/sorted_manifold_success/lift_ph_state_chiunet \
    --seed 42
```

## 说明

- 所有实验使用相同的参数：100 episodes, 1 step, 1000 expert samples, k=10
- 输出目录按任务和网络类型组织
- 对于只有 Flow 的 checkpoint，设置 `--mip_model_path None`
