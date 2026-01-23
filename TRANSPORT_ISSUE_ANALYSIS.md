# Transport 环境问题根本原因分析

## 问题现象

Transport 环境在运行时出现观察键不匹配：
- **配置文件期望**：`robot0_eye_in_hand_image`, `robot1_eye_in_hand_image`, `shouldercamera0_image`, `shouldercamera1_image`
- **实际环境提供**：只有 `robot1_eye_in_hand_image`，没有 `robot0_eye_in_hand_image`

## 根本原因

### 1. 环境创建机制

代码流程（`mip/envs/robomimic/robomimic_env.py:107`）：
```python
env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
env = EnvUtils.create_env_from_metadata(env_meta=env_meta, ...)
```

**关键点**：环境是从**数据集的 metadata** 创建的，而不是从配置文件创建的。

这意味着：
- 环境的实际配置（包括哪些相机可用）由**数据集创建时的环境配置**决定
- 如果数据集创建时的环境配置与当前期望不一致，就会出现不匹配

### 2. Transport 的特殊性

Transport 是**双机器人任务**（robot0 和 robot1），这增加了复杂性：

1. **数据集可能包含的观察**：
   - 数据集在收集时可能包含了所有相机的观察（robot0 和 robot1 的 eye-in-hand，以及 shoulder cameras）
   - 这些观察被保存在数据集中

2. **环境重建时的配置**：
   - 当从数据集 metadata 重建环境时，robosuite 可能只恢复了部分相机配置
   - 或者，数据集 metadata 本身就不完整，只记录了部分相机

3. **配置文件的问题**：
   - `transport_ph_image.yaml` 中的 `shape_meta` 可能：
     - 从模板复制而来，没有根据实际数据集调整
     - 反映了数据集中**所有可能的观察键**，而不是环境运行时**实际提供的观察键**

### 3. 设计理念的冲突

代码中有两个不同的设计理念：

1. **`shape_meta` 应该反映数据集中的观察键**（用于训练）
   - 数据集可能包含 `shouldercamera0_image`，即使环境不提供
   - 这是合理的，因为训练时只需要数据集中的观察

2. **环境应该提供配置文件中期望的所有观察**（用于评估）
   - 评估时，环境需要提供与训练时相同的观察
   - 但环境是从数据集 metadata 创建的，可能配置不同

### 4. 为什么其他任务没问题？

查看其他任务的配置：
- `tool_hang_ph_image.yaml`: 只有 `sideview_image` 和 `robot0_eye_in_hand_image`（单机器人）
- `can_ph_image.yaml`: 只有 `agentview_image` 和 `robot0_eye_in_hand_image`（单机器人）

Transport 是**唯一一个双机器人任务**，所以：
- 配置更复杂（需要 robot0 和 robot1 的观察）
- 更容易出现配置不一致

## 解决方案

### 方案 1：修正配置文件（推荐）

根据实际环境提供的观察键，修正 `transport_ph_image.yaml`：

```yaml
shape_meta:
  obs:
    # 只保留环境实际提供的观察键
    robot1_eye_in_hand_image:  # 环境实际提供
      shape: [3, 84, 84]
      type: rgb
    # 移除 robot0_eye_in_hand_image（环境不提供）
    # 移除 shouldercamera0_image 和 shouldercamera1_image（环境不提供）
```

**问题**：如果数据集中确实有这些观察，训练时会出错。

### 方案 2：确保环境配置与数据集一致

修改环境创建逻辑，确保环境提供的观察与数据集中的观察一致：

1. 从数据集 metadata 中提取实际使用的相机列表
2. 确保环境配置了这些相机
3. 如果环境无法配置某些相机，应该在配置文件中移除它们

### 方案 3：分离数据集观察和环境观察

明确区分：
- **数据集观察键**：用于训练，可能包含环境不提供的观察
- **环境观察键**：用于评估，必须与环境实际提供的观察一致

在 wrapper 中处理缺失的观察（当前代码已经这样做了，但只是用零填充）。

## 建议

1. **立即修复**：根据实际环境提供的观察键，修正 `transport_ph_image.yaml` 的 `shape_meta`
2. **长期改进**：
   - 添加验证逻辑，检查环境提供的观察是否与配置文件一致
   - 在环境创建时，从数据集 metadata 中提取实际使用的相机，并验证配置
   - 改进错误提示，明确指出哪些观察键不匹配

## 验证方法

运行以下代码检查实际环境提供的观察键：

```python
from mip.envs.robomimic.robomimic_env import make_robomimic_env
from mip.config import Config
import hydra

with hydra.initialize(config_path="examples/configs"):
    config = hydra.compose(config_name="main", overrides=["task=transport_ph_image"])
    config = Config(**config)

    env = make_robomimic_env(config.task, idx=0)()
    obs = env.reset()[0]
    print("Available observation keys:", list(obs.keys()))
```

这将显示环境实际提供的观察键，然后可以据此修正配置文件。
