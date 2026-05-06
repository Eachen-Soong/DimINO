# DimTime

`DimTime` : 多时间跨度数据构造、similarity augmentation、`TimeConcat`/`DimTime` 两条 FNO 主线，以及对应的 STI 评估。

## 核心问题

这里做的不是单步时间推进，而是多时间跨度预测：

- 输入：`u(t0)`
- 输出：`[u(t0 + h1), u(t0 + h2), ...]`

因此每个样本对应一个 anchor 时刻和多个 future horizons，而不是传统的单个 `next-step` 标签。

两条模型线分别是：

- `TimeConcat`
  - 直接把 `delta_t` broadcast 成常数通道送入 FNO
  - 作为显式时间条件化基线
- `DimTime`
  - 先根据 similar transformation 把输入和查询时间逆变换到规范尺度
  - 在规范尺度上统一预测
  - 再把输出变回原物理尺度

## STI

`STI` 这里指的是 `Similarity-Transformation Invariance`。这是这条线里很重要的核心思路，不只是一个额外评估指标。

直观上，若两个样本只是在 physical scale 上不同，但它们对应同一个相似类动力学，那么模型在做过适当的 inverse scaling 之后，应该给出一致的预测。`DimTime` 的目标就是把这种一致性尽量内化为模型和数据构造的一部分，而不是只在测试时碰运气出现。

这里主要通过两件事把 STI 落到实现里：

- 规范化建模
  - `DimTime` 在前向过程中先把场量和时间量映射到规范尺度，再交给 backbone 预测
- 显式增广训练
  - 训练时按需生成 original / transformed scale views
  - 模型在训练阶段就必须面对“同一动力学、不同物理尺度表象”的配对样本

当前 STI 验证方式也不是泛泛地看不同 scale 上的误差，而是：

1. 在 `full_eval` 数据集上逐个 scale 推理。
2. 把该 scale 下的预测 inverse-scale 回 base scale。
3. 按同一个 `local_index + anchor_index`，与 base-scale 的预测和目标逐项比较。

对应脚本是 [scripts/verify_sti.py](./scripts/verify_sti.py)，输出会写到 `scaling_eval.yaml`。

## 数据与训练流程

完整流程分三步：

1. 先把原始 PDEBench / fourierflow 文件整理成统一的 `source dataset`
2. 从 `source dataset` 切出 `time-window dataset`
3. 训练阶段在 `scale=1` 窗口样本上按需做 similarity augmentation

每个 `shell_scripts/*.sh` 脚本都会顺序执行这三步。

更详细的数据说明见 [DATA_GENERATION.md](./DATA_GENERATION.md)。

### 四种方法的数据流

下面这张图把目前实际在跑的四种组合放在一起看：

- 不用 `DimTime` + 不加 `DimAug` = `TimeConcat no_aug`
- 不用 `DimTime` + 加 `DimAug` = `TimeConcat`
- 用 `DimTime` + 不加 `DimAug` = `DimTime no_aug`
- 用 `DimTime` + 加 `DimAug` = `DimTime`

其中：

- `DimAug` 对应训练配置里的 `augment_on_the_fly: true/false`
- `DimTime` 对应模型配置里的 `kind: dimtime`，不用时就是 `kind: timeconcat`

```mermaid
flowchart TD
    A[Raw PDEBench / fourierflow data] --> B[build_source_dataset.py<br/>统一成 source dataset]
    B --> C[build_time_dataset.py<br/>切成 scale=1 time-window dataset]
    B --> D[build_time_dataset.py<br/>切成 full_eval time-window dataset]
    C --> E{训练时是否开启 DimAug?<br/>augment_on_the_fly}

    E -->|No| F1[Base window dataset<br/>只保留 scale=1 view]
    E -->|Yes| F2[OnTheFlyAugmentDataset<br/>按 scale 生成多视角 view<br/>x, y, delta_t, params, consts 同步缩放]

    F1 --> G{模型是否使用 DimTime?<br/>model.kind}
    F2 --> H{模型是否使用 DimTime?<br/>model.kind}

    G -->|timeconcat| I1[TimeConcat no_aug<br/>x 与 delta_t 常数通道拼接<br/>直接送入 backbone]
    G -->|dimtime| I2[DimTime no_aug<br/>先将 x 和 delta_t canonicalize<br/>再预测并 inverse-scale]

    H -->|timeconcat| I3[TimeConcat 加 DimAug<br/>多尺度 augmented view<br/>x 与 delta_t 常数通道拼接]
    H -->|dimtime| I4[DimTime 加 DimAug<br/>多尺度 augmented view<br/>canonicalize 后预测再 inverse-scale]

    I1 --> J[train.py 训练 / 验证]
    I2 --> J
    I3 --> J
    I4 --> J

    D --> K[full_eval / STI evaluation<br/>verify_sti.py]
    J --> K
```

如果拆开看，这四条线分别是：

```mermaid
flowchart LR
    A1[scale=1 window dataset] --> B1[不做 augmentation]
    B1 --> C1[TimeConcat<br/>delta_t 作为显式条件通道]
```

```mermaid
flowchart LR
    A2[scale=1 window dataset] --> B2[不做 augmentation]
    B2 --> C2[DimTime<br/>先 canonicalize 再 inverse-scale]
```

```mermaid
flowchart LR
    A3[scale=1 window dataset] --> B3[OnTheFlyAugmentDataset<br/>展开为 0.5 / 1 / 2 / 4 等多尺度 view]
    B3 --> C3[TimeConcat<br/>直接学习不同 physical view]
```

```mermaid
flowchart LR
    A4[scale=1 window dataset] --> B4[OnTheFlyAugmentDataset<br/>展开为 0.5 / 1 / 2 / 4 等多尺度 view]
    B4 --> C4[DimTime<br/>把不同 physical view 先拉回 canonical view 再预测]
```

### `augment_on_the_fly` 真实在做什么

这一点之前 README 说得不够清楚。当前默认训练并不是提前把所有 augmented view 落盘，而是：

1. 磁盘上只准备一份 `generated/time/*_scale1` 的 base window dataset。
2. `train.py` 里的 `build_dataset(...)` 读入这份 base dataset。
3. 如果配置里有
   - `augment_on_the_fly: true`
   - `augment_scales: [1.0, 0.5, 2.0, 4.0]`
   那么 `build_dataset(...)` 会把 base dataset 包一层 `OnTheFlyAugmentDataset`。
4. 这层 wrapper 不会新建随机样本，而是把每个 base sample 扩展成多个固定 view：
   - `__len__ = len(base) * len(augment_scales)`
   - `base_index = index // len(augment_scales)`
   - `scale = augment_scales[index % len(augment_scales)]`
5. 取样时才根据这个 `scale` 现场构造对应 view，并返回给 DataLoader。

也就是说，所谓 `on the fly` 的含义是“按取样时即时做 deterministic transform”，不是“每个 epoch 随机新造一批数据”。每个 epoch 看到的仍然是同一组有限的 expanded views，只是因为 `shuffle=True`，顺序会变。

当前 `OnTheFlyAugmentDataset.__getitem__(...)` 会对同一个 base sample 做这些变换：

- `x` 按 `input_channel_scale_exponents` 或 `field_scale_exponent` 缩放
- `y` 按 `field_scale_exponent` 缩放
- `delta_t`、`anchor_t`、`target_t` 按 `time_scale_exponent` 缩放
- `params` 按任务里的 `parameter_scale` 缩放
- `consts` 直接写成当前 view 的 `scale`
- 同时补充 `view_scale`、`is_transformed` 等标记

这和 [scripts/build_augmented_dataset.py](./scripts/build_augmented_dataset.py) 里 materialize augmentation 的数学操作是一致的，只是一个是在训练时即时做，一个是预先写回磁盘。

### baseline 和 `DimTime` 为什么训练时长几乎一样

当前仓库里有三种相关线：

- `TimeConcat`
- `DimTime`
- `Canonical baseline`

三者的训练配置现在共享下面这些关键条件：

- 同一个 `generated/time/*_scale1` 数据根目录
- 同样的 `augment_on_the_fly: true`
- 同样的 `augment_scales: [1.0, 0.5, 2.0, 4.0]`
- 同样的 `batch_size`
- 同样的 `epochs`
- 同样数量的 train/test samples after expansion

因此它们每个 epoch 的 batch 数几乎相同，optimizer step 数也相同。训练时长接近是预期行为，不代表 `DimTime` 没有做 canonicalization。

两者真正的区别只在前向里：

- `TimeConcat`
  - 把 `delta_t` broadcast 成常数通道后直接送进 FNO
- `DimTime`
  - 先用 `consts[:, 0]` 里的 `scale` 把 `x` 和 `delta_t` 归一到 canonical scale
  - backbone 在 canonical view 上预测
  - 再把输出乘回物理尺度
- `Canonical baseline`
  - 先用 `consts[:, 0]` 里的 `scale` 把 `x` 和 `delta_t` 归一到 canonical scale
  - backbone 只吃 canonicalized `x*`
  - 不做 time concat

这些额外操作主要是逐元素乘除与少量通道拼接，和 FNO backbone 本身相比开销很小，所以 wall-clock time 往往仍然差不多。

还需要特别说明一件事：`train.py` 现在是对 `train_set` 和 `test_set` 都调用同一个 `build_dataset(...)`。所以只要配置里开了 `augment_on_the_fly`，验证集也会被同样展开成多尺度 views，而不是只在训练集上展开。

### 如果怀疑 augmentation 让效果变差

现在仓库里已经补了一套不做 augmentation 的对照实验，目的就是直接回答这个问题。

这组 `no_aug` 实验的设置是：

- 仍然复用同一份 `generated/time/*_scale1` 训练集
- 不生成新的 augmented dataset
- 只是在训练配置里把
  - `augment_on_the_fly: false`
  - `augment_scales: []`
  这样 `build_dataset(...)` 就会直接返回 base dataset，不再包 `OnTheFlyAugmentDataset`
- STI / full-eval 仍然使用原来的 `*_eval.yaml`

因此它是一个很干净的 ablation：

- augment 版：同一份 base dataset + 在线多尺度 view 展开
- no-aug 版：同一份 base dataset + 不做任何在线 view 展开

当前 FNO 主实验都已提供对应脚本，例如：

```bash
bash shell_scripts/burgers/fno/timeconcat_no_aug.sh
bash shell_scripts/burgers/fno/dimtime_no_aug.sh
```

批量运行全部 no-aug 对照实验：

```bash
bash shell_scripts/run_all_no_aug.sh
```

为了避免和原先 augment 实验混在一起，`no_aug` 结果会单独写到：

```text
runs/<dataset>/fno/<timeconcat_no_aug|dimtime_no_aug>/<timestamp>/
```

## 当前实验的数据集 Setting

目前仓库里实际整理好的实验数据线有五条：

- 1D Advection
- 1D Burgers
- 1D Reaction-Diffusion
- 2D Navier-Stokes with random forcing (`ns_random_force`)
- 2D diffusion-reaction

这些实验目前共享一套统一的数据组织方式：

- 原始数据先整理成 `source dataset`
- 再切成多时间跨度 `time-window dataset`
- 训练阶段默认使用 `augment_on_the_fly`
- window 配置当前统一为：
  - `horizons = [1, 2, 4, 8]`
  - `anchor_stride = 2`
- 也就是说，每个训练样本都是：
  - 输入 `u(t0)`
  - 输出 `[u(t0+h1), u(t0+h2), u(t0+h3), u(t0+h4)]`

各数据集的具体 setting 如下。

### 1D Advection

governing equation:

```math
\frac{\partial u}{\partial t} + \beta \frac{\partial u}{\partial x} = 0.
```

- 原始来源：
  - PDEBench `1D/Advection/Train/*.hdf5`
- 原始 scale：
  - `[0.25, 0.5, 1.0, 2.5, 5.0, 10.0]`
- 每个 scale 的样本数：
  - train `256`
  - test `64`
- 总样本数：
  - train `1536`
  - test `384`
- 下采样：
  - `time_stride = 2`
  - `space_stride = 4`
- 参数：
  - `beta`
- 训练时在线 augment scale：
  - `[1.0, 0.5, 2.0, 4.0]`
- similarity family 来源：
  - PDEBench 原始数据里已经显式提供了多组 scale，对应不同 `beta`
  - 训练时另外再从 `scale=1` 窗口样本在线 augment 出更多 view

### 1D Burgers

governing equation:

```math
\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x}
= \epsilon \frac{\partial^2 u}{\partial x^2}.
```

- 原始来源：
  - PDEBench `1D/Burgers/Train/*.hdf5`
- 原始 scale：
  - `[0.25, 0.5, 1.0, 2.5, 5.0, 10.0]`
- 每个 scale 的样本数：
  - train `256`
  - test `64`
- 总样本数：
  - train `1536`
  - test `384`
- 下采样：
  - `time_stride = 2`
  - `space_stride = 4`
- 参数：
  - `epsilon`
- 训练时在线 augment scale：
  - `[1.0, 0.5, 2.0, 4.0]`
- similarity family 来源：
  - PDEBench 原始数据里已经显式提供了多组 scale，对应不同 `epsilon`
  - 训练时另外再从 `scale=1` 窗口样本在线 augment 出更多 view

### 1D Reaction-Diffusion

governing equation:

```math
\frac{\partial u}{\partial t}
= \nu \frac{\partial^2 u}{\partial x^2} + \rho\, u(1-u).
```

这里 PDEBench 的 `data_gen_NLE` 实现采用 operator splitting:

- diffusion 部分由 `\nu \partial_{xx} u` 给出
- reaction 部分通过
  `u_t = \rho u(1-u)`
  的解析更新完成

- 原始来源：
  - PDEBench `1D/ReactionDiffusion/Train/*.hdf5`
- 原始 scale：
  - `[0.2, 1.0, 2.0]`
- 每个 scale 的样本数：
  - train `256`
  - test `64`
- 总样本数：
  - train `768`
  - test `192`
- 下采样：
  - `time_stride = 2`
  - `space_stride = 4`
- 参数：
  - `nu`
  - `rho`
- 训练时在线 augment scale：
  - `[1.0, 0.5, 2.0, 4.0]`
- similarity family 来源：
  - PDEBench 原始数据里已经显式提供了多组 scale，对应不同 `nu, rho`
  - 训练时另外再从 `scale=1` 窗口样本在线 augment 出更多 view

### 2D `ns_random_force` / TorusVisForce

governing equation:

```math
\frac{\partial \omega}{\partial t} + \mathbf{u}\cdot\nabla \omega
= \nu \nabla^2 \omega + f,
\qquad
\nabla\cdot\mathbf{u}=0,
\qquad
\nabla\times\mathbf{u}=\omega \mathbf{e}_z.
```

- 原始来源：
  - `/data/ycsong/data/ns_contextual/ns_random_forces_v0.h5`
- 原始 scale：
  - 只有 `1.0`
- 样本数：
  - train `1024`
  - test `256`
- 原始张量布局：
  - `u` 在 HDF5 里是 `[B, H, W, T]`
  - `f` 在 HDF5 里是 `[B, H, W]`
  - 导入后主场 `u` 转成 `[B, T, H, W]`
- 输入/输出通道：
  - 输入是 2 通道：`[omega, f]`
  - 输出只预测 1 通道：未来时刻的 `omega`
- 下采样：
  - `time_stride = 1`
  - `space_stride = 1`
- 时间步：
  - `dt = 0.1`
- 参数：
  - `mu`
- 训练时在线 augment scale：
  - `TimeConcat` 当前是 `[1.0, 0.5, 2.0, 4.0]`
  - `DimTime` 当前配置为 `[1.0, 0.5, 2.0, 4.0]`
- 备注：
  - 当前这条线接的是现成数据导入，不再走原来的生成脚本
  - 当前已经把 forcing `f` 正式接进数据流，因为它参与 similarity transform
  - 当前已提供 `TimeConcat` 和 `DimTime` 训练脚本
- similarity family 来源：
  - 原始 HDF5 并没有像 1D PDEBench 那样显式存出多组 `p`
  - 当前 similarity family 主要是在训练阶段通过在线 augment 构造出来的
  - 也就是说，这条线的非平凡相似视角目前不是“原始数据显式枚举”，而是“后续按缩放律生成”

### 2D diffusion-reaction

governing equation:

```math
\frac{\partial u}{\partial t} = (u-u^3-k-v) + D_u \nabla^2 u,
\qquad
\frac{\partial v}{\partial t} = (u-v) + D_v \nabla^2 v.
```

这里 `k` 是 PDEBench 生成器里的固定反应参数，当前使用的数据文件通过不同 `D_u, D_v` 组合生成。

- 原始来源：
  - `/data/ycsong/pdebench/2D/diffusion-reaction/*.h5`
- 数据组织方式：
  - 当前主实验已经整理成一个严格两尺度 family
  - 具体选用的是：
    - `Du=1e-3, Dv=3e-3, scale=1.0`
    - `Du=2e-3, Dv=6e-3, scale=0.5`
  - 这两份文件满足固定比例 `Dv/Du=3`，并且初值样本一一对齐
- 每个 scale 抽样：
  - train `8`
  - test `2`
- 总样本数：
  - train `16`
  - test `4`
- 下采样：
  - `time_stride = 2`
  - `space_stride = 4`
- 场通道：
  - 2 个通道
- 参数：
  - `Du`
  - `Dv`
- 训练时在线 augment scale：
  - `TimeConcat` 当前是 `[1.0, 0.5, 2.0, 4.0]`
  - `DimTime` 当前配置为 `[1.0, 0.5, 2.0, 4.0]`
- 备注：
  - 当前已按 reaction-diffusion-style scaling 处理 `Du/Dv` 与时间
  - 当前已重组为严格可用于 STI/full-eval 的 family 版本
  - 当前已提供 `TimeConcat` 和 `DimTime` 训练脚本
- similarity family 来源：
  - PDEBench 原始 2D diffusion-reaction 文件整体不是一个整齐显式的单 family
  - 但当前主实验已经从中筛出一对严格对齐的文件，重新组织成显式两尺度 family
  - 训练时再基于这份显式 family 继续做在线 augment

## DimTime 的相似变换与逆变换

当前实现里，`DimTime` 的核心逻辑是先把样本映射到 canonical view，再在 canonical view 上预测，最后再 inverse transform 回当前物理 view。

通用公式如下。记当前 view 的相似尺度为 `s`：

- 数据侧在线增广：
  - `u^(s) = s^(a_u) u`
  - `Delta t^(s) = s^(a_t) Delta t`
  - `p_k^(s) = s^(a_k) p_k`
- 如果输入里包含额外上下文通道：
  - `c_j^(s) = s^(a_{c_j}) c_j`
- 模型侧 canonicalization：
  - `u* = u^(s) / s^(a_u)`
  - `Delta t* = Delta t^(s) / s^(a_t)`
- 如果输入里包含额外上下文通道：
  - `c_j* = c_j^(s) / s^(a_{c_j})`
- 模型输出逆变换：
  - `y^(s) = s^(a_u) y*`

这里：

- `a_u` 对应 `field_scale_exponent`
- `a_t` 对应 `time_scale_exponent`
- `a_k` 对应 `parameter_scale`
- `a_{c_j}` 对应 `input_channel_scale_exponents`
- 当前所有实验里 `geometry_scale_exponent = 0.0`
  - 也就是空间坐标目前不做额外缩放

代码上对应的是：

- 数据侧在线增广：
  - [train.py](/home/ycsong/cfd/DimTime/train.py)
  - `OnTheFlyAugmentDataset`
- 模型侧 canonicalization / inverse transform：
  - [models/time_fno.py](/home/ycsong/cfd/DimTime/models/time_fno.py)
  - `DimTimeModel.forward_canonical(...)`
  - `DimTimeModel.forward(...)`

下面按 PDE 系统分别写清楚。

### Advection

配置：

- `field_scale_exponent = 0`
- `time_scale_exponent = 1`
- `parameter_scale.beta = -1`
- 不变量写法：
  - `beta * t / L`

因此数据侧的相似变换是：

- `u^(s) = u`
- `Delta t^(s) = s Delta t`
- `beta^(s) = beta / s`

模型里的 canonicalization 是：

- `u* = u^(s)`
- `Delta t* = Delta t^(s) / s = Delta t`

逆变换是：

- `y^(s) = y*`

也就是说，Advection 这条线上 `DimTime` 真正处理的是“时间尺度归一化”，场量本身不做 rescale。

### Burgers

配置：

- `field_scale_exponent = -1`
- `time_scale_exponent = 1`
- `parameter_scale.epsilon = -1`
- 不变量写法：
  - `u * t / L`
  - `epsilon * t / L^2`

因此数据侧的相似变换是：

- `u^(s) = u / s`
- `Delta t^(s) = s Delta t`
- `epsilon^(s) = epsilon / s`

模型里的 canonicalization 是：

- `u* = u^(s) / s^(-1) = s u^(s)`
- `Delta t* = Delta t^(s) / s = Delta t`

逆变换是：

- `y^(s) = s^(-1) y* = y* / s`

也就是说，Burgers 这条线上 `DimTime` 同时做两件事：

- 把时间归一回 canonical time
- 把场量振幅也归一回 canonical amplitude

### Reaction-Diffusion

配置：

- `field_scale_exponent = 0`
- `time_scale_exponent = 1`
- `parameter_scale.nu = -1`
- `parameter_scale.rho = -1`
- 不变量写法：
  - `nu * t / L^2`
  - `rho * t`

因此数据侧的相似变换是：

- `u^(s) = u`
- `Delta t^(s) = s Delta t`
- `nu^(s) = nu / s`
- `rho^(s) = rho / s`

模型里的 canonicalization 是：

- `u* = u^(s)`
- `Delta t* = Delta t^(s) / s = Delta t`

逆变换是：

- `y^(s) = y*`

因此这条线上 `DimTime` 与 Advection 类似，主要是在做时间尺度归一化；场量本身不缩放。

### `ns_random_force` / TorusVisForce

当前配置：

- `field_scale_exponent = -1`
- `time_scale_exponent = 1`
- `parameter_scale.mu = -1`
- `force_scale_exponent = -2`
- `input_channel_scale_exponents = [-1, -2]`
- 输入通道顺序：
  - 第 1 通道是 `omega`
  - 第 2 通道是 `f`

因此数据侧的相似变换是：

- `omega^(s) = omega / s`
- `f^(s) = f / s^2`
- `Delta t^(s) = s Delta t`
- `mu^(s) = mu / s`

模型里的 canonicalization 是：

- `omega* = s omega^(s)`
- `f* = s^2 f^(s)`
- `Delta t* = Delta t^(s) / s = Delta t`

逆变换是：

- `omega_pred^(s) = y^(s) = y* / s`

这里有一个实现上的关键点：这条线不能只缩放 `omega` 和 `t`，还必须把 forcing `f` 一起接入并按 `f -> f / s^2` 处理，否则 similarity relation 在数据流里是不闭合的。

### 2D diffusion-reaction

当前配置：

- `coordinate_representation = physical_view_from_reference`
- `field_scale_exponent = 0`
- `time_scale_exponent = 1`
- `parameter_scale.Du = -1`
- `parameter_scale.Dv = -1`

因此方程层面的相似变换写成：

- `u^(s) = u`
- `v^(s) = v`
- `Delta t^(s) = s Delta t`
- `Du^(s) = Du / s`
- `Dv^(s) = Dv / s`

模型里的 canonicalization 是：

- `u* = u^(s)`
- `v* = v^(s)`
- `Delta t* = Delta t^(s) / s = Delta t`

逆变换是：

- `y^(s) = y*`

这里当前已经不只是“方程缩放律成立”了，而是实际筛出了一对可做严格 STI 对齐的文件：

- base scale:
  - `Du=1e-3, Dv=3e-3`
- scaled family member:
  - `Du=2e-3, Dv=6e-3`
  - 对应 `p=0.5`

所以当前这条线的实现是：

- 原始数据侧已有一个显式两尺度 family
- 训练侧再基于 `scale=1` 窗口做在线 augmentation
- full-eval/STI 也可以直接在这份 family 上运行

## 目录

- `configs/source_data/`
  - 原始数据路径、参数映射，以及场量/时间/参数缩放规则
- `configs/pipeline/`
  - 从 source dataset 构造时间窗口数据，以及控制是否落盘增广的配置
- `configs/train/fno/`
  - 训练与 STI 评估配置
- `scripts/`
  - 原始数据导入、时间窗口构建、增广工具、一键数据准备、STI 验证
- `models/`
  - 干净版 `TimeConcat-FNO` 和 `DimTime-FNO`
- `shell_scripts/`
  - 按“数据集 / 模型”分目录组织的 `prepare_data` / `timeconcat` / `dimtime` 运行脚本，以及一键运行入口
- `data_gen/`
  - 保留的底层 PDE 数据生成相关内容

## 相关内容

这份仓库当前围绕 `DimTime` 主线组织，但上下游仍分成几层：

- source dataset
  - 当前默认直接从已有原始文件构造，而不是重新调求解器
  - PDEBench 根目录默认是 `/data/ycsong/pdebench/`
  - fourierflow `ns_contextual` 默认文件是 `/data/ycsong/data/ns_contextual/ns_random_forces_v0.h5`
- neural operator backbone
  - 当前主线保留 FNO，并新增了 `CROP` / `WNO` / `LSM`
  - 其中 `CROP` / `WNO` / `LSM` 当前只接 2D 数据集（`diffusion_reaction_2d`、`ns_random_force`）
  - 具体 backbone 实现已经内置在本仓库的 `models/` 目录中
- solver/data generation
  - 更底层的 PDE 数据生成相关代码保留在本目录的 `data_gen/`
  - `DimTime` 自己接管的是“从已有 solver 数据到训练/评估样本”的这段流程
- legacy references
  - 一些旧脚本和旧实验组织方式没有删掉，但这里只把它们视为参考资料，不再继续沿用原来的主入口结构

## 运行方式

在 `DimTime/` 目录下直接运行：

```bash
bash shell_scripts/burgers/fno/dimtime.sh
```

或者批量运行全部脚本：

```bash
bash shell_scripts/run_all.sh
```

单个任务脚本会依次执行：

1. `scripts/prepare_task_data.py`
2. `train.py`
3. `scripts/verify_sti.py`

如果只想提前准备全部数据集：

```bash
bash shell_scripts/prepare_all_datasets.sh
```

`prepare_data.sh` 默认会复用已经存在的 `generated/source/*` 和 `generated/time/*`，只有缺文件时才重新准备。需要强制重建时可以加：

```bash
PREPARE_DATASET=1 bash shell_scripts/ns_random_force/prepare_data.sh
```

训练产物现在会按如下结构写入：

```text
runs/task_name/model_name/method/current_time/
```

例如：

```text
runs/burgers/fno/dimtime/20260504-153012/
```

每个 run 目录下会包含：

- `config.snapshot.yaml`：启动训练时使用的 config 快照
- `run_info.yaml`：run 元信息
- `history.yaml`：逐 epoch 指标
- `latest.pt`：可继续训练的完整 checkpoint
- `best.pt`：最佳模型权重
- `best_metrics.yaml`：最佳指标
- `tensorboard/`：TensorBoard event files

同一级目录下还会维护：

- `latest -> current_time`：指向最近一次实验目录的软链接
- `last_run.yaml`：最近一次实验目录记录

查看 TensorBoard：

```bash
tensorboard --logdir runs
```

对 2D 任务（当前是 `ns_random_force` 和 `diffusion_reaction_2d`），训练还会按配置周期把一个测试 batch 的 `prediction`、`ground_truth`、`error` 分别作为独立 TensorBoard 图像写入 `qualitative/<task_name>/...`，并使用红蓝发散配色。
频率由各训练配置里的 `task.io.tensorboard_image_every_epochs` 控制，当前默认是每 `5` 个 epoch 记录一次。

从已有实验目录继续训练：

```bash
python scripts/resume_experiment.py \
  --run-dir runs/burgers/fno/dimtime/20260504-153012
```

## 当前约束

- 当前主线只维护 original FNO backbone，不再使用 `new_fno`。
- 当前数据侧已支持 1D PDEBench、`ns_random_force`，以及 PDEBench 2D diffusion-reaction。
- `DimTime` 默认不再把物理时间 `T` 直接喂给 backbone，因为查询时间已先被归一到规范尺度。
- `TimeConcat` 保留时间输入，用来作为直接基线。

## 关于共享数据集

当前“共享”的是准备后的磁盘数据：

- 多个实验脚本都会复用同一份 `generated/source/*` 和 `generated/time/*`
- 由于训练阶段改成了 `augment_on_the_fly`，不会再为不同实验额外落盘一份 `time_aug/*`

但如果你同时启动两个独立训练进程，它们各自都会把自己的 `npz` 读进本进程内存，操作系统页缓存只能部分缓解，不能保证真正共享用户态内存。要进一步避免这类重复占用，通常有两种做法：

- 改成单进程顺序跑多个实验，复用同一个 dataset 对象
- 把 `NPZTimeDataset` 改成基于 `np.load(..., mmap_mode=\"r\")` 或 HDF5/zarr 的懒加载读取，而不是当前一次性整包载入

如果你要的是“两个实验并发跑，但底层样本只保留一份内存映射”，第二种才是严格意义上的解决方案。
