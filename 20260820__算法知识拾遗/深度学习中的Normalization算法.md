# 深度学习中的 Normalization 算法拾遗

> 日期：2026-08-20
> 主题：BatchNorm / LayerNorm 原理对比、推理行为细节、NLP 场景实际运作方式

---

## Q1：深度学习模型里面有哪些 normalization 算法？如果是 layernorm 和 batchnorm 的话，它们是怎么 norm 的？

### 常见 Normalization 算法总览

| 算法名称 | 英文全称 | 归一化维度 | 适用场景 |
|---------|---------|-----------|---------|
| **BatchNorm** | Batch Normalization | 批次维度（沿 N 维度） | 视觉任务（CNN）、固定 batch size |
| **LayerNorm** | Layer Normalization | 特征维度（沿 C 维度） | NLP、RNN、Transformer、变长序列 |
| **InstanceNorm** | Instance Normalization | 单个样本的空间维度 | 风格迁移、图像生成 |
| **GroupNorm** | Group Normalization | 分组后的特征维度 | 小 batch size、检测/分割任务 |
| **WeightNorm** | Weight Normalization | 权重向量本身 | RNN、强化学习、小网络 |
| **RMSNorm** | Root Mean Square Normalization | 特征维度（简化版 LayerNorm） | LLaMA 等大语言模型 |

---

### BatchNorm（批归一化）详解

**核心思想**：对 **一个 mini-batch 内** 的 **同一通道特征** 做标准化。

**计算公式**（以 CNN 输入 shape = `(N, C, H, W)` 为例）：

$$
\mu_c = \frac{1}{N \cdot H \cdot W} \sum_{n=1}^{N} \sum_{h=1}^{H} \sum_{w=1}^{W} x_{n,c,h,w}
$$

$$
\sigma_c^2 = \frac{1}{N \cdot H \cdot W} \sum_{n=1}^{N} \sum_{h=1}^{H} \sum_{w=1}^{W} (x_{n,c,h,w} - \mu_c)^2
$$

$$
\hat{x}_{n,c,h,w} = \frac{x_{n,c,h,w} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}
$$

$$
y_{n,c,h,w} = \gamma_c \cdot \hat{x}_{n,c,h,w} + \beta_c
$$

**按维度 "抹平" 示意图**：

```
输入 shape: (N=4, C=3, H=2, W=2)

BatchNorm 计算每个通道的统计量：
┌──────── C=0 ────────┐  ┌──────── C=1 ────────┐  ┌──────── C=2 ────────┐
│  N=0: [a b]         │  │  N=0: [m n]         │  │  N=0: [x y]         │
│       [c d]         │  │       [o p]         │  │       [z w]         │
│  N=1: [e f]         │  │  N=1: [q r]         │  │  N=1: [...]         │
│       [g h]         │  │       [s t]         │  │                     │
│  N=2: ...           │  │  N=2: ...           │  │                     │
│  N=3: ...           │  │  N=3: ...           │  │                     │
└─────────────────────┘  └─────────────────────┘  └─────────────────────┘
   ↑ 这 4×2×2 = 16 个数一起算 μ₀, σ₀²    ↑ 同理算 μ₁, σ₁²   ↑ 同理算 μ₂, σ₂²
```

**关键特点**：
- 归一化维度：**N, H, W**（保留 C 独立）
- 依赖 batch size：batch 太小 → 统计量不准
- 推理时用训练期累计的 `running_mean` / `running_var`，不用当前 batch

---

### LayerNorm（层归一化）详解

**核心思想**：对 **单个样本** 的 **所有通道特征** 做标准化，不依赖 batch。

**计算公式**（以 Transformer 输入 shape = `(N, T, C)` 为例）：

$$
\mu_n = \frac{1}{C} \sum_{c=1}^{C} x_{n,t,c}
$$

$$
\sigma_n^2 = \frac{1}{C} \sum_{c=1}^{C} (x_{n,t,c} - \mu_n)^2
$$

$$
\hat{x}_{n,t,c} = \frac{x_{n,t,c} - \mu_n}{\sqrt{\sigma_n^2 + \epsilon}}
$$

$$
y_{n,t,c} = \gamma_c \cdot \hat{x}_{n,t,c} + \beta_c
$$

**按维度 "抹平" 示意图**：

```
输入 shape: (N=2, T=3, C=4)

LayerNorm 对每个 token 独立计算统计量：
┌── N=0, T=0 ──┐  ┌── N=0, T=1 ──┐  ┌── N=0, T=2 ──┐  ...
│ [a, b, c, d] │  │ [e, f, g, h] │  │ [i, j, k, l] │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        ↓                   ↓                   ↓
  这 4 个数算 μ₀, σ₀²   这 4 个数算 μ₁, σ₁²   ...
```

**关键特点**：
- 归一化维度：**C**（或 C, H, W），每个样本独立
- **不依赖 batch size**：batch=1 也能用
- 训练和推理行为一致，不需要 `running_mean/var`

---

### BatchNorm vs LayerNorm 对比总结

| 对比项 | BatchNorm | LayerNorm |
|-------|-----------|-----------|
| **统计维度** | 跨样本（N）、空间（H,W） | 跨特征（C），单样本 |
| **依赖 batch size** | 强依赖，小 batch 效果差 | 不依赖 |
| **序列任务（NLP）** | 不友好（变长 padding 干扰统计） | 标配 |
| **CNN 视觉** | 标配 | 较少使用 |
| **推理行为** | 用全局 running mean/var | 和训练一致 |
| **参数数量** | 2×C（γ, β） | 2×C（γ, β） |
| **代表模型** | ResNet, VGG, YOLO | BERT, GPT, LLaMA, ViT |

---

### PyTorch 代码示例

```python
import torch
import torch.nn as nn

# ---- BatchNorm ----
bn = nn.BatchNorm2d(num_features=3)          # 3 个通道
x = torch.randn(4, 3, 2, 2)                  # (N=4, C=3, H=2, W=2)
y_bn = bn(x)
# → 内部对 C=0 下的 4×2×2=16 个值算 μ/σ，C=1、C=2 同理

# ---- LayerNorm ----
ln = nn.LayerNorm(normalized_shape=4)        # 归一化最后 1 维（C=4）
x = torch.randn(2, 3, 4)                     # (N=2, T=3, C=4)
y_ln = ln(x)
# → 内部对 N=0,T=0 下的 4 个值算 μ/σ，每个 token 独立
```

---

## Q2：请确定一下，LayerNorm 的原理到底是什么？

### 定义（原论文出处）

**论文**：Ba et al., 2016, *Layer Normalization*（arXiv:1607.06450）

**核心思想**：对**单个训练样本**的**所有隐层神经元（特征维度）**进行归一化，使得该样本的特征分布均值为 0、方差为 1。归一化**不跨越 batch 维度**，因此统计量与 batch size 完全无关。

---

### 严格数学公式

设某一层的输入为向量 $x \in \mathbb{R}^d$（$d$ = 特征维度）：

$$
\mu = \frac{1}{d} \sum_{i=1}^{d} x_i \tag{均值}
$$

$$
\sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2 \tag{方差}
$$

$$
\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} \tag{标准化}
$$

$$
y_i = \gamma_i \cdot \hat{x}_i + \beta_i \tag{仿射变换（可学习）}
$$

其中：
- $\epsilon$：数值稳定项（通常 $10^{-5}$）
- $\gamma \in \mathbb{R}^d, \beta \in \mathbb{R}^d$：可学习参数（逐元素的缩放和平移），用于恢复模型的表达能力

---

### 高维张量的维度选择（关键）

| 场景 | 输入 shape | `normalized_shape` | 求统计量的维度 | 均值/方差 shape |
|------|-----------|-------------------|--------------|---------------|
| **NLP / Transformer** | `(N, T, C)`<br>N=batch, T=序列长, C=hidden dim | `C`（只写最后一维） | 沿 C 维度 | `(N, T, 1)` |
| **CNN 图像** | `(N, C, H, W)` | `(C, H, W)`（后三维） | 沿 C, H, W 维度 | `(N, 1, 1, 1)` |
| **全连接层** | `(N, D)` | `D` | 沿 D 维度 | `(N, 1)` |

**Transformer 场景图示**：

```
输入 shape = (N=2, T=3, C=4)
normalized_shape = 4  →  对最后一维(C=4)归一化

          ┌─ C=4 个元素 ─┐
N=0, T=0: [ 1,  2,  3,  4 ]  → 算 μ₀₀, σ₀₀² → 归一化 → ×γ + β
N=0, T=1: [ 5,  6,  7,  8 ]  → 算 μ₀₁, σ₀₁² → 归一化 → ×γ + β
N=0, T=2: [ 9, 10, 11, 12 ]  → 算 μ₀₂, σ₀₂² → 归一化 → ×γ + β
N=1, T=0: [13, 14, 15, 16 ]  → 算 μ₁₀, σ₁₀² → 归一化 → ×γ + β
N=1, T=1: [17, 18, 19, 20 ]  → 算 μ₁₁, σ₁₁² → 归一化 → ×γ + β
N=1, T=2: [21, 22, 23, 24 ]  → 算 μ₁₂, σ₁₂² → 归一化 → ×γ + β
          └─────────────────┘

  - 每个 (N, T) 位置独立计算自己的 μ, σ
  - 不跨 N，不跨 T
  - γ, β 的 shape = (4,)，所有 (N, T) 位置共享同一套 γ, β
```

---

### PyTorch 手动验证（100% 对齐）

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

# === 1. Transformer 场景: (N, T, C) ===
N, T, C = 2, 3, 4
x = torch.randn(N, T, C)
ln = nn.LayerNorm(normalized_shape=C, eps=1e-5)
y_torch = ln(x)

# --- 手动计算 ---
mu = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)   # 原论文用【有偏估计】(除以d)
x_hat = (x - mu) / torch.sqrt(var + 1e-5)
y_manual = x_hat * ln.weight + ln.bias

print(f"y_torch ≈ y_manual? {torch.allclose(y_torch, y_manual, atol=1e-6)}")
# 输出: True ✅

# === 2. CNN 场景: (N, C, H, W) ===
N, C, H, W = 2, 3, 2, 2
x_cnn = torch.randn(N, C, H, W)
ln_cnn = nn.LayerNorm(normalized_shape=[C, H, W], eps=1e-5)
y_cnn_torch = ln_cnn(x_cnn)

# --- 手动计算 ---
mu_cnn = x_cnn.mean(dim=[1, 2, 3], keepdim=True)
var_cnn = x_cnn.var(dim=[1, 2, 3], keepdim=True, unbiased=False)
x_hat_cnn = (x_cnn - mu_cnn) / torch.sqrt(var_cnn + 1e-5)
y_cnn_manual = x_hat_cnn * ln_cnn.weight + ln_cnn.bias

print(f"CNN 场景 y_torch ≈ y_manual? {torch.allclose(y_cnn_torch, y_cnn_manual, atol=1e-6)}")
# 输出: True ✅
```

> ⚠️ **注意**：PyTorch 的 LayerNorm 默认用**有偏方差**（`unbiased=False`，即除以 $d$ 而不是 $d-1$），和原论文定义一致。BatchNorm 默认也是有偏估计。

---

### 训练 vs 推理：行为完全一致

| 阶段 | LayerNorm | BatchNorm |
|------|-----------|-----------|
| **训练** | 用当前样本自身的 μ, σ 归一化 | 用当前 batch 的 μ, σ，同时更新 running_mean/var |
| **推理** | 和训练完全一样，用当前样本自身的 μ, σ | 用训练期累计的 running_mean/var |
| **是否需要缓存统计量** | ❌ 不需要 | ✅ 需要 `running_mean`, `running_var` |

**原因**：LayerNorm 的统计量只依赖**单个样本本身**，和其他样本无关，所以训练和推理没有区别。

---

### LayerNorm 为什么有效？

1. **稳定前向传播的数值分布**：使每层输出的均值≈0、方差≈1，避免特征值越来越大/越来越小。
2. **缓解梯度消失/爆炸**：标准化后 Jacobian 矩阵的奇异值更接近 1，梯度回传更稳定。
3. **不依赖 batch size**：小 batch、变长序列（NLP）、batch=1（推理）都不受影响。
4. **对 padding 不敏感**（NLP 场景）：即使序列被 padding，LayerNorm 也是对每个 token 单独算，不会因为 padding token 扭曲全局统计量。

---

### 和 BatchNorm 的本质区别（一句话）

- **BatchNorm**：对**同一通道**，**跨所有样本和空间位置**求 μ, σ（`N, H, W` → 保留 `C`）
- **LayerNorm**：对**同一样本**，**跨所有通道（和空间位置）**求 μ, σ（`C, H, W` → 保留 `N`）

---

## Q3：假设在 NLP 领域，一个 batch 有 32 句话，每句话长度可能为 10 或 11，一个单词的 embedding 是 64 维。那么 layer_norm 就是在一个单词的 64 维里面去做 norm？相当于一句话要做 10 次 layernorm？

**结论：完全正确！** 下面用你给的参数做严格拆解。

---

### 实际输入形状（padding 后）

NLP 中 batch 内句子必须长度对齐，所以长度为 10 的句子补 1 个 `<pad>` token，统一到 max_len = 11：

```
shape = (N=32, T=11, C=64)
  │      │      └─ 每个 token 的 embedding 维度（64）
  │      └───────── 序列长度（padding 后统一为 11）
  └──────────────── batch size（32 句话）
```

---

### 归一化的对象和次数

如果定义：
```python
layer_norm = nn.LayerNorm(normalized_shape=64, eps=1e-5)
```

那么行为是：

- **归一化对象**：每一个 token 自己的 64 维 embedding 向量，独立计算均值和方差。
- **总计算次数**：$32 \times 11 = 352$ 次独立的归一化。
- **每一次归一化做 4 件事**：
  1. 算这 64 个数的均值 $\mu$
  2. 算这 64 个数的方差 $\sigma^2$
  3. 标准化：$(x_i - \mu) / \sqrt{\sigma^2 + \epsilon}$
  4. 仿射变换：$\gamma_i \times \hat{x}_i + \beta_i$
- **共享参数**：$\gamma$ 和 $\beta$ 只有一套，shape = `(64,)`，352 次归一化共用。

---

### 代码手动验证

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

# ========== 按给定参数构造输入 ==========
N, T_max, C = 32, 11, 64
x = torch.randn(N, T_max, C)                  # 随机模拟 embedding
padding_mask = torch.ones(N, T_max, dtype=torch.bool)
padding_mask[31, 10] = False                  # 第32句的第11个token是padding

# ========== 调用 PyTorch API ==========
ln = nn.LayerNorm(normalized_shape=C, eps=1e-5)
y_torch = ln(x)

# ========== 手动计算（验证第1句话第1个token）==========
token_0_0 = x[0, 0, :]                        # shape=(64,)

mu = token_0_0.mean()
var = ((token_0_0 - mu) ** 2).mean()          # 有偏估计，除以64
x_hat = (token_0_0 - mu) / torch.sqrt(var + 1e-5)
y_manual = x_hat * ln.weight + ln.bias

print(f"第1句话第1个token：手动计算 ≈ API结果？ {torch.allclose(y_manual, y_torch[0, 0, :], atol=1e-6)}")
# 输出: True ✅
```

---

### 关于 Padding Token 的处理

第 32 句话最后一个 `<pad>` token 也会被 LN 处理，但**不会有问题**：
1. **Attention Mask 会屏蔽它**：后续 Self-Attention 中 padding 位置的 attention weight = $-\infty$，softmax 后变成 0，不参与语义聚合。
2. **Padding Embedding 本身通常是全 0**：即使 LN 了，只要后续被 mask 掉，就不影响模型效果。

---

### 为什么不跨 token 做？

理论上可以对一句话的 11×64=704 个数一起做归一化（`normalized_shape=(11, 64)`），但 NLP 里**几乎从来不这么做**，原因：
- 每个 token 是**独立的语义单元**（一个单词/子词），跨 token 归一化会把不同单词的语义"抹平"，丢失语义独立性。
- 句子长度可变，跨 token 归一化会让统计量随长度剧烈波动。
- 每个 token 的 64 维 embedding 内部的分布才是需要稳定的对象。

---

### 拓展：Transformer 里的 LN 实际位置（Pre-LN vs Post-LN）

| 范式 | 位置 | 代表模型 |
|------|------|---------|
| **Pre-LN**（主流） | LayerNorm → MHA → 残差 → LayerNorm → FFN → 残差 | GPT-2/3/4, LLaMA, 现代 Transformer |
| **Post-LN**（原论文） | MHA → 残差 → LayerNorm → FFN → 残差 → LayerNorm | 原始 Transformer 论文、BERT |

Pre-LN 训练更稳定，不需要 warmup 也能收敛，所以现代模型基本都是 Pre-LN。

---

## Q4：为什么 BN 的时候，要用 running_mean/var，而不是在推理的时候重新计算当前 batch 的 mean/var？

### 先回顾训练和推理流程

**训练阶段（training=True）**：
1. 用当前 batch 自己算 $\mu_{\text{batch}}, \sigma^2_{\text{batch}}$
2. 用它们做归一化
3. 同时做**移动平均**，更新全局缓存：
   $$\text{running_mean} = (1 - \text{momentum}) \cdot \text{running_mean} + \text{momentum} \cdot \mu_{\text{batch}}$$
   $$\text{running_var} = (1 - \text{momentum}) \cdot \text{running_var} + \text{momentum} \cdot \sigma^2_{\text{batch}}$$
   （PyTorch 默认 `momentum=0.1`，每次取当前 batch 统计量的 10% 融入全局）

**推理阶段（training=False，eval 模式）**：
1. 完全不用推理时的输入数据算任何统计量
2. 直接用训练期累计好的 $\text{running_mean}, \text{running_var}$ 做归一化

---

### 为什么推理不能用当前 batch 自己算？—— 5 个硬核原因

#### 原因 1：推理时 batch size 可能极小，甚至 = 1

这是最直接、最致命的原因。

| 场景 | 推理时 batch size | 用当前 batch 算 μ/σ 的后果 |
|------|-----------------|------------------------|
| **在线服务**（搜索引擎 rerank） | 1 条/次 | batch=1 时方差恒为 0，所有特征被归一化到 0，只剩 γ 和 β 起作用，等于 BN 失效 |
| **流式输出**（LLM 逐 token 生成） | 1 条提示词 | 同上 |
| **离线批量推理** | 任意值（2, 3, 7…） | 统计量噪声极大，输出不稳定 |

**数字例子**：
```
训练时 batch=64，某通道 μ≈0.5，σ≈0.3 → running_mean/var 逼近这个值
推理时用户一次只发 1 条样本，该通道值是 0.8：
  用当前 batch 算: μ=0.8, σ=0 → (0.8-0.8)/0 → 全 0（数值炸了）
  用 running 算:  (0.8-0.5)/√0.3² → 正常归一化 ✅
```

#### 原因 2：同一个样本放在不同 batch 里推理结果不一样（不可复现）

这是绝对不允许的系统行为。一个训练好的模型，输入同一个 $x$，不管和什么其他样本拼在一个 batch 里推理，输出必须严格相同。

举例：
- 样本 A 单独推理 → BN 用 batch={A} 算统计量 → 输出 $y_A^{(1)}$
- 样本 A 和 B、C 一起推理 → BN 用 batch={A,B,C} 算统计量 → 输出 $y_A^{(2)}$
- $y_A^{(1)} \neq y_A^{(2)}$，**同一个输入得到不同输出**，模型是不可用的。

用 running_mean/var 就能保证：$y_A$ 只跟 A 自己有关，和 batch 里其他样本无关。

#### 原因 3：线上数据分布和训练数据分布可能不一致

训练期累计的 running_mean/var 反映的是**训练集整体分布**，这是模型**学习过、见过**的分布。

推理时如果遇到：
- 线上数据有噪声/漂移
- 某些 batch 内分布异常（比如同一批请求恰好都来自某个极端用户群）

用当前 batch 统计量会把 BN 的归一化基准拉偏，导致模型输出剧烈抖动。running_mean/var 作为训练期的"全局先验"，天然抵抗这种波动。

#### 原因 4：训练期间 γ, β 是配合 running_mean/var 学习的

这是最容易被忽略的**分布对齐问题**。

训练过程中：
- 前若干步：running_mean/var 还没收敛，BN 主要用当前 batch 统计量
- 训练中后期：running_mean/var 越来越接近**全局总体均值/方差**，γ, β 这两个可学习参数，是在「配合当前 batch 统计量归一化后的分布」一点点学出来的

到训练结束时，γ, β 的最优值对应的就是「以 running_mean/var 为基准的归一化分布」。如果推理时换用当前 batch 统计量，γ, β 的取值就和归一化后的特征分布**不匹配**了，性能必然掉。

#### 原因 5：Padding / Mask 在推理时无法与训练保持一致（NLP 场景）

- 训练时 padding 的位置是**随机分布**在不同 batch 里的，running_mean/var 对 padding 噪声有平滑作用
- 推理时如果某个 batch 恰好 padding 比例特别高，当前 batch 统计量会被 padding 值严重拉偏

---

### 代码实验验证：用当前 batch 推理 vs 用 running 推理

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- 构造极简 CNN + BN ----------
class ToyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)
    
    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)

model = ToyCNN()
# （假设已经训练收敛，running_mean/var 累计完毕）

# ---------- 方式 A：标准推理（用 running_mean/var）----------
model.eval()
x_test = torch.randn(1, 3, 32, 32)            # batch=1 推理
y_A = model(x_test)

# ---------- 方式 B：推理时用当前 batch 算统计量（错误做法）----------
model.train()
with torch.no_grad():
    y_B = model(x_test)                       # batch=1 时方差≈0，输出异常

print(f"方式 A vs 方式 B 输出差异: {torch.norm(y_A - y_B).item():.4f}")
# 通常是一个比较大的差异
```

---

### LayerNorm 为什么不需要 running 统计量？

| 维度 | BatchNorm | LayerNorm |
|------|-----------|-----------|
| 统计量依赖谁 | **跨样本**的 batch 内其他数据 | **单个样本自己**的特征维度 |
| batch=1 时统计量 | 无意义（方差=0） | 完全正常（64 维照样有均值方差） |
| 同一个样本放不同 batch 里 | 若用当前 batch 算 → 结果变 | 始终只和自己有关 → 结果不变 |
| 所以推理时… | 必须用训练期累计的 running 统计量兜底 | 和训练行为完全一致，不用缓存 |

---

### 一句话总结

> 推理阶段用当前 batch 重算 μ/σ，会导致 **batch=1 失效、结果随 batch 组成变化、和训练时学到的 γ/β 不匹配** 三大问题，而 BatchNorm 设计 running_mean/var 就是为了解决这些问题 —— 用训练期累计的**全局统计量**作为推理时的固定基准，保证推理行为稳定、可复现、不依赖 batch size。
