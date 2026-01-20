# 内存和磁盘监控指南

## 概述

使用 image policy 时，内存和磁盘占用可能显著增加，导致容器异常下线。本指南说明已实现的预防和监控机制。

## 主要风险点

### 1. 内存风险
- **图像数据**：每个观测可能是 `(H, W, C)` 或 `(obs_steps, C, H, W)`，比 state 观测大得多
- **并行环境**：`num_envs` 个环境同时运行，每个都需要存储图像
- **轨迹存储**：`episode_actions` 存储所有轨迹的所有 actions
- **模型推理**：图像编码器产生大量中间激活值
- **Expert actions**：1000 个样本的数组

### 2. 磁盘风险
- **JSON 文件**：包含所有轨迹的 manifold_losses 和 successes
- **PNG 图片**：高分辨率图片（dpi=300）

## 已实现的预防措施

### 1. 内存监控函数

#### `get_memory_usage()`
- 获取进程和系统内存使用情况（GB）
- 返回：RSS、VMS、系统可用内存、使用百分比

#### `check_memory_threshold()`
- 检查内存使用是否超过阈值
- 默认阈值：
  - 进程内存警告：20 GB
  - 进程内存临界：30 GB
  - 系统内存警告：85%
  - 系统内存临界：95%

#### `estimate_image_memory_usage()`
- 在运行前估算 image policy 的内存使用
- 基于图像尺寸、并行环境数、轨迹数估算

### 2. 磁盘监控函数

#### `get_disk_usage()`
- 获取磁盘使用情况（GB）
- 返回：总容量、已用、可用、使用百分比

#### `check_disk_threshold()`
- 检查磁盘使用是否超过阈值
- 默认阈值：
  - 警告：85%
  - 临界：95%
  - 最小可用空间：5 GB

### 3. 运行时监控

#### 启动时检查
- 加载数据集前检查内存和磁盘
- 检测到 image policy 时估算内存并警告
- 如果估算超过 30GB，直接报错退出

#### 运行中检查
- 每 N 个 batch（默认 10）检查一次内存
- 超过阈值时记录警告或报错
- 定期记录内存和磁盘状态

#### 内存优化
- 处理完轨迹后立即清理 `episode_actions`
- 每 5 个 batch 强制垃圾回收（image policy）
- 每个 policy 评估后清理 agent 和 CUDA cache

### 4. 日志记录

#### `log_memory_status()`
- 在关键点记录内存和磁盘状态：
  - 启动时
  - 加载数据集后
  - 提取 expert actions 后
  - 每个 policy 评估后
  - 轨迹评估过程中（定期）

## 使用方法

### 基本使用（默认启用监控）

```bash
python eval_manifold_success_sorted.py \
    hydra/job_logging=disabled \
    --config-name main \
    task=tool_hang_ph_image \
    network=chitransformer \
    -- \
    --mip_model_path /path/to/model.pt \
    --flow_model_path /path/to/model.pt \
    --num_episodes 100 \
    --memory_check_interval 10
```

### 禁用内存监控（不推荐）

```bash
python eval_manifold_success_sorted.py \
    ... \
    -- \
    --no_monitor_memory
```

### 调整监控间隔

```bash
python eval_manifold_success_sorted.py \
    ... \
    -- \
    --memory_check_interval 5  # 每 5 个 batch 检查一次
```

## 监控输出示例

```
============================================================
Memory & Disk Status (startup)
============================================================
Process Memory: 2.45 GB RSS, 15.23 GB VMS
System Memory: 45.2% used (32.15 GB available / 64.00 GB total)
Disk: 67.3% used (125.43 GB free / 500.00 GB total)
============================================================

WARNING: IMAGE POLICY DETECTED - HIGH MEMORY USAGE EXPECTED
Estimated memory usage: ~18.50 GB
Parameters: 100 episodes, 4 parallel envs
============================================================

============================================================
Memory & Disk Status (at batch 10)
============================================================
Process Memory: 15.23 GB RSS, 28.45 GB VMS
System Memory: 68.5% used (20.15 GB available / 64.00 GB total)
Disk: 67.5% used (125.20 GB free / 500.00 GB total)
============================================================
WARNING: Process memory usage (15.23 GB) exceeds warning threshold (20 GB)
```

## 建议的参数设置

### 小内存环境（< 32 GB）
```bash
--num_episodes 50 \
--memory_check_interval 5 \
task.num_envs=2  # 通过 Hydra override
```

### 中等内存环境（32-64 GB）
```bash
--num_episodes 100 \
--memory_check_interval 10 \
task.num_envs=4
```

### 大内存环境（> 64 GB）
```bash
--num_episodes 200 \
--memory_check_interval 20 \
task.num_envs=8
```

## 故障排查

### 问题：容器异常下线
1. 检查日志中的内存警告
2. 降低 `num_episodes` 或 `num_envs`
3. 增加 `memory_check_interval` 以减少检查开销

### 问题：磁盘空间不足
1. 检查输出目录的磁盘使用
2. 清理旧的实验结果
3. 使用不同的输出目录（如果有更多空间）

### 问题：内存估算不准确
- 估算基于典型图像尺寸（240x240x3）
- 实际使用可能因图像尺寸、模型大小而异
- 建议先运行少量 episodes 测试

## 依赖

需要安装 `psutil`：
```bash
pip install psutil
```

## 注意事项

1. **监控开销**：内存检查本身有少量开销，但通常可忽略
2. **阈值调整**：可根据实际环境调整阈值（修改代码中的默认值）
3. **CUDA 内存**：仅监控系统内存，CUDA 内存由 PyTorch 管理
4. **并发运行**：如果同时运行多个实验，需要确保总内存足够
