# Data Generation for DimTime

这份文档只解释 `DimTime/` 的数据生成部分。这里的“数据生成”分成两层：

1. 原始数据文件到统一 `source dataset`
2. DimTime 训练/评估用的时间窗口数据

`DimTime/` 当前默认直接读取现成原始数据文件，不要求每次都从 PDE 求解器重新开始。

## 总览

`DimTime` 使用三类数据目录：

- source dataset
  - 由原始 HDF5 文件整理而来
  - 默认原始来源包括 `/data/ycsong/pdebench/` 和 `/data/ycsong/data/ns_contextual/ns_random_forces_v0.h5`
- time-window dataset
  - 把一条时序轨迹切成“单个初值 + 多个未来 horizon”的监督样本
- augmented dataset
  - 在 `scale=1` 的窗口样本上施加 similar transformation，生成不同 scale 视角

最终训练真正使用的是 `augmented dataset`。
最终 STI 验证使用的是 `full_eval` 对应的 `time-window dataset`。

## 一、Source Dataset

`DimTime` 现在先把原始文件整理成统一的 source dataset，再往后切时间窗口。

脚本：

- [scripts/build_source_dataset.py](/home/ycsong/cfd/DimTime/scripts/build_source_dataset.py)

三个 1D PDEBench 任务的默认来源写在：

- [configs/source_data/advection.yaml](/home/ycsong/cfd/DimTime/configs/source_data/advection.yaml)
- [configs/source_data/burgers.yaml](/home/ycsong/cfd/DimTime/configs/source_data/burgers.yaml)
- [configs/source_data/reaction_diffusion.yaml](/home/ycsong/cfd/DimTime/configs/source_data/reaction_diffusion.yaml)

`prepare_task_data.py` 会自动先生成两份 `source dataset`：

- `scale1_root`
  - 只包含 `scale=1` 的数据
  - 用来构造训练起点
- `full_eval_root`
  - 包含全部 scale
  - 用来做 STI 检查

这些 source dataset 里会生成：

- `train.npz`
- `test.npz`
- `task_config.yaml`
- `metadata.yaml`

并且 `npz` 中通常包含：

- `u0`: 初始场
- `u`: 后续时序场
- `consts`: scale 等常数
- `params`: PDE 参数
- `x_coordinate`
- `t_coordinate`
- 以及索引字段

对 PDEBench 1D 文件，导入时会做两件针对当前任务的重要处理：

1. 依据文件参数值推断它对应的 similarity scale
2. 把原始轨迹重写成当前仓库使用的 physical-view 表示

这样后续 `DimTime` / `STI` 逻辑仍然面对统一的数据约定，而不是直接耦合原始文件格式。

## 二、从轨迹切成 DimTime 样本

脚本：

- [scripts/build_time_dataset.py](/home/ycsong/cfd/DimINO/DimTime/scripts/build_time_dataset.py)

作用：

- 读取 source dataset 中一整条轨迹
- 把轨迹切成多个监督样本
- 每个样本形式为：
  - 输入：`x = u(t_anchor)`
  - 输出：`y = [u(t_anchor+h1), u(t_anchor+h2), ...]`
  - 辅助量：`delta_t = [h1, h2, ...]` 对应的真实时间差

### 关键参数

在 `configs/pipeline/*.yaml` 里定义：

- `window.horizons`
  - 例如 `[1, 2, 4, 8]`
  - 表示预测 1、2、4、8 个保存步长之后的场
- `window.anchor_stride`
  - 例如 `2`
  - 表示 anchor 时间点每隔几个时间步采一个

### 切分逻辑

对每条轨迹：

1. 先把 `u0` 和 `u` 拼起来得到完整轨迹
2. 遍历可用的 anchor index
3. 对每个 anchor，提取多个 target horizon
4. 形成一个多时间跨度样本

输出目录下会生成：

- `train.npz`
- `test.npz`
- `task_config.yaml`
- `metadata.yaml`

### 输出 `train.npz` 结构

字段如下：

- `x`
  - shape: `[N, X]`
  - anchor 时刻的输入场
- `y`
  - shape: `[N, H, X]`
  - 多个未来 horizon 的目标场
- `delta_t`
  - shape: `[N, H]`
  - 每个 horizon 对应的时间差
- `anchor_t`
  - shape: `[N, 1]`
- `target_t`
  - shape: `[N, H]`
- `consts`
  - shape: `[N, C]`
  - 这里主要保留 scale 等信息
- `params`
  - shape: `[N, P]`
  - PDE 参数
- `x_coordinate`
  - shape: `[N, X]`
- `indices`
- `source_scale_index`
- `traj_index`
- `anchor_index`
- `local_index`

这里：

- `N` 是切出来的总窗口数
- `H` 是 horizon 数目
- `X` 是空间离散点数

## 三、构造 similarity-augmented 数据

脚本：

- [scripts/build_augmented_dataset.py](/home/ycsong/cfd/DimINO/DimTime/scripts/build_augmented_dataset.py)

作用：

- 从 `scale=1` 的 time-window dataset 出发
- 直接对每个窗口样本施加 similar transformation
- 生成多个 scale 视角

这是当前 `DimTime` 训练的核心。

### 为什么只从 `scale=1` 出发

这里的设计是：

- 用 `scale=1` 作为规范参考视角
- 再人工生成 `0.5/1/2/4` 等不同物理 scale 的等价样本
- 这样训练中可以同时看到：
  - 原始样本
  - 相似变换后的样本

于是模型训练时就会直接面对“同一动力学在不同 physical scale 下的不同表象”。

### 增广规则

对每个窗口样本和每个 scale `p`：

- `x -> x * p^(field_scale_exponent)`
- `y -> y * p^(field_scale_exponent)`
- `delta_t -> delta_t * p^(time_scale_exponent)`
- `anchor_t -> anchor_t * p^(time_scale_exponent)`
- `target_t -> target_t * p^(time_scale_exponent)`
- `params -> params * p^(parameter_scale)`
- `consts -> [p]`

这些指数来自对应任务的：

- [configs/source_data/advection.yaml](/home/ycsong/cfd/DimINO/DimTime/configs/source_data/advection.yaml)
- [configs/source_data/burgers.yaml](/home/ycsong/cfd/DimINO/DimTime/configs/source_data/burgers.yaml)
- [configs/source_data/reaction_diffusion.yaml](/home/ycsong/cfd/DimINO/DimTime/configs/source_data/reaction_diffusion.yaml)

例如 Burgers:

- `field_scale_exponent = -1`
- `time_scale_exponent = 1`
- `epsilon` 的参数缩放指数是 `-1`

### 增广输出额外字段

除了原来的字段外，还会多出：

- `view_scale`
  - 当前样本属于哪个 scale 视角
- `is_transformed`
  - `0` 表示 `scale=1`
  - `1` 表示变换得到的样本

## 四、整任务一键准备

脚本：

- [scripts/prepare_task_data.py](/home/ycsong/cfd/DimINO/DimTime/scripts/prepare_task_data.py)

它会按顺序执行三步：

1. 从原始文件生成 `scale1_root` 和 `full_eval_root`
2. 从 `scale1_root` / `full_eval_root` 生成时间窗口数据
3. 默认不再落盘生成 `augmented_root`，而是在训练阶段按需做 augmentation

因此平时不需要手动逐个调用两个底层脚本，直接运行：

```bash
cd /home/ycsong/cfd/DimINO/DimTime
python scripts/prepare_task_data.py --config configs/pipeline/burgers.yaml
```

## 五、生成后的目录含义

以 Burgers 为例，默认会生成：

- `generated/time/burgers_scale1`
  - `scale=1` 的时间窗口数据
- `generated/time/burgers_full_eval`
  - 全部 scale 的时间窗口评估数据

如果把 `configs/pipeline/*.yaml` 里的 `augment.materialize` 改成 `true`，还会额外生成：

- `generated/time_aug/burgers_scale1_aug`
  - 物化后的增广训练数据

对应关系是：

- 训练：
  - 默认使用 `generated/time/*_scale1`
- STI 验证：
  - `generated/time/*_full_eval`

## 六、与训练/验证的关系

`TimeConcat` 和 `DimTime` 都用同一份 `scale=1` window dataset 训练，并在训练时按需生成增广视图。

区别只在模型侧：

- `TimeConcat`
  - 把 `delta_t` 直接作为 backbone 输入
- `DimTime`
  - 先逆变换到规范时间尺度
  - 默认不再把时间作为额外常数输入 backbone

STI 验证时：

- 在 `full_eval` 数据集上逐 scale 推理
- 把预测结果 inverse-scale 回 base scale
- 再与同一 `local_index + anchor_index` 的 base 样本预测/目标比较

## 七、最常改的地方

如果你要改实验数据设置，通常只需要改这几类配置：

- 改 source 路径：
  - `configs/pipeline/*.yaml`
- 改 horizon 和 anchor stride：
  - `configs/pipeline/*.yaml`
- 改增广 scale：
  - `configs/pipeline/*.yaml`
- 改是否把增广结果物化到磁盘：
  - `configs/pipeline/*.yaml` 里的 `augment.materialize`
- 改相似变换指数：
  - `configs/source_data/*.yaml`

## 八、当前默认假设

这份干净版目前假设：

- 原始 PDEBench / fourierflow 文件已经存在
- 当前默认训练主线覆盖 1D PDEBench、`ns_random_force` 和 PDEBench 2D diffusion-reaction
- 当前 backbone 主线只保留 FNO

如果之后你要把 solver 级原始生成也完全内聚到 `DimTime/`，那才需要再补一层“自动调用底层求解器生成原始 HDF5”的脚本。当前仓库已经接管的是“从原始数据文件到最终训练数据”的全流程。
