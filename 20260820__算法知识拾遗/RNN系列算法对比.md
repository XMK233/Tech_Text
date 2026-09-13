# RNN系列算法对比总结

> 面向信贷风控场景的算法选型参考

---

## 一、RNN家族成员概览

循环神经网络（Recurrent Neural Network, RNN）是专门处理**序列数据**的深度学习模型。在信贷风控中，常见的序列数据包括：

- 用户的历史交易流水（按时间排序的消费/还款记录）
- 多头借贷查询记录（征信查询时序）
- App行为埋点日志（点击、浏览序列）
- 贷后还款行为序列（逾期-催收-还款的状态转移）

RNN家族的核心进化脉络如下：

```
Vanilla RNN → LSTM → GRU
     ↓          ↓       ↓
  BiRNN    BiLSTM   BiGRU
     ↓
  Seq2Seq（Encoder-Decoder架构，可搭载上述任意Cell）
```

---

## 二、各算法原理与优缺点

### 2.1 Vanilla RNN（基础循环神经网络）

**核心思想**：每一步的隐藏状态 $h_t$ 由当前输入 $x_t$ 和上一步隐藏状态 $h_{t-1}$ 共同决定：

$$h_t = \sigma(W_{xh} \cdot x_t + W_{hh} \cdot h_{t-1} + b_h)$$

$$y_t = W_{hy} \cdot h_t + b_y$$

**优点**：
- **结构简单**，参数少，训练速度快
- 是理解所有RNN变体的基础
- 对短序列（如几步到十几步）建模效果尚可

**缺点**：
- **长期依赖能力弱**：当序列较长时（如50步以上），早期信息会在传递过程中逐渐"稀释"，即**梯度消失**问题
- 容易出现**梯度爆炸**（虽然可以用梯度裁剪缓解）
- 实际业务中很少直接使用

**风控场景举例**：如果只用最近3天的交易记录判断是否异常，Vanilla RNN勉强可用；但如果要回溯半年的还款行为，它就"记不住"了。

---

### 2.2 LSTM（Long Short-Term Memory，长短期记忆网络）

**核心思想**：通过**门控机制**（输入门、遗忘门、输出门）和**细胞状态 $c_t$**（长期记忆）来选择性地保留和遗忘信息。

三个门的作用可以通俗理解为：

| 门 | 作用 | 风控场景类比 |
|---|---|---|
| **遗忘门** $f_t$ | 决定丢弃哪些旧信息 | "上个月的一笔100元消费，时间太久了，可以忘掉" |
| **输入门** $i_t$ | 决定写入哪些新信息 | "最近3天连续3次大额取现，这个很重要，记下来" |
| **输出门** $o_t$ | 决定输出哪些记忆 | "综合所有历史，输出当前的风险评分" |

**优点**：
- **完美解决长期依赖问题**：在几百步的长序列上仍能有效保留关键信息
- 门控机制可解释性相对较强（可以分析哪些时刻的信息被保留/遗忘）
- 工业界最主流、最稳妥的选择，落地案例丰富

**缺点**：
- **参数量大**（4组权重矩阵），训练和推理速度较慢
- 结构复杂，调参成本高
- 对**非常短**的序列（<10步），相比GRU没有明显优势

**风控场景举例**：分析用户过去12个月的还款序列，识别"早期还款良好、近3个月开始逾期"的风险迁移模式——LSTM能精准抓住这种长跨度的模式变化。

---

### 2.3 GRU（Gated Recurrent Unit，门控循环单元）

**核心思想**：LSTM的简化版，将遗忘门和输入门合并为**更新门 $z_t$**，并将细胞状态 $c_t$ 和隐藏状态 $h_t$ 合并。只有两个门：

| 门 | 作用 |
|---|---|
| **更新门** $z_t$ | 控制当前状态保留多少旧信息、引入多少新信息（相当于LSTM的遗忘门+输入门合体） |
| **重置门** $r_t$ | 控制计算候选状态时，对之前隐藏状态的依赖程度 |

**优点**：
- **参数量比LSTM少约25%**，训练速度更快，显存占用更低
- 在多数任务上效果**与LSTM相当**，甚至在中等长度序列上略优
- 结构更简洁，更容易调参

**缺点**：
- 在**超长期序列**（>500步）上，记忆能力略逊于LSTM（因为缺少独立的细胞状态）
- 工业界落地案例略少于LSTM，部分团队出于"稳妥"考虑仍优先选LSTM

**风控场景举例**：每日交易序列建模（30~180天），GRU通常是"性价比"最高的选择——效果不输给LSTM，但训练快一倍。

---

### 2.4 双向版本：BiRNN / BiLSTM / BiGRU

**核心思想**：将序列**正向跑一遍 + 反向跑一遍**，然后把两个方向的隐藏状态拼接（或相加）。这样每一步的输出不仅能看到"过去"的信息，还能看到"未来"的信息。

**优点**：
- 能捕获**上下文双向依赖**，效果通常比单向版好5%~15%
- 特别适合序列标注任务（如交易异常检测：一笔交易是否异常，既要参考之前的消费，也要看之后的行为）

**缺点**：
- **不能用于在线实时推理**（因为反向传播需要"未来"的数据）——这是最大的硬伤！
- 参数量和计算量翻倍
- 如果是"因果性"任务（只用过去预测未来，不能偷看未来），双向版会引入**数据泄露**

**风控场景举例**：
- ✅ **离线反欺诈**：事后分析整段交易序列，识别中间的异常点 → 可用BiLSTM
- ❌ **实时风险评分**：用户刚发生一笔交易，立刻判断风险 → **绝不能用双向版**，只能用单向版

---

### 2.5 Seq2Seq（Encoder-Decoder 架构）

**核心思想**：用一个Encoder（可以是LSTM/GRU）把输入序列编码成一个**上下文向量 $c$**，再用一个Decoder把 $c$ 解码成输出序列。经典的机器翻译就是这个架构。

后续改进：引入**Attention机制**（注意力机制），让Decoder每一步都可以动态关注Encoder的不同位置，而不是只用一个固定的 $c$。

**优点**：
- 能处理**输入和输出长度不一致**的任务（这是普通RNN做不到的）
- 搭配Attention后，效果大幅提升，也更可解释

**缺点**：
- 结构复杂，训练难度大，容易不收敛
- 推理速度慢，通常需要**自回归解码**（一步一步生成）
- Attention的计算复杂度是 $O(T^2)$，长序列上很慢

**风控场景举例**：
- 输入：用户过去6个月的每日交易特征序列
- 输出：未来3个月的每月逾期概率预测（输入长度180，输出长度3，长度不等）
- 这就是典型的Seq2Seq应用场景

---

## 三、横向对比总结表

| 算法 | 长程记忆 | 参数量 | 训练速度 | 推理速度 | 可解释性 | 双向可用 | 变长输入输出 | 推荐使用场景 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Vanilla RNN** | ⭐ | 少 | 快 | 快 | ⭐⭐ | ✅ | ❌ | 教学Demo，短序列基线 |
| **LSTM** | ⭐⭐⭐⭐⭐ | 多 | 慢 | 中 | ⭐⭐⭐ | ✅ | ❌ | 长序列、超长期依赖、稳妥首选 |
| **GRU** | ⭐⭐⭐⭐ | 中 | 中快 | 快 | ⭐⭐⭐ | ✅ | ❌ | 中长序列、追求性价比、快速迭代 |
| **BiLSTM/BiGRU** | ⭐⭐⭐⭐⭐ | 双倍 | 双倍慢 | 双倍慢 | ⭐⭐⭐ | ✅ | ❌ | 离线分析、序列标注、**严禁在线实时** |
| **Seq2Seq+Attn** | ⭐⭐⭐⭐⭐ | 很多 | 很慢 | 很慢 | ⭐⭐⭐⭐ | ✅ | ✅ | 输入输出长度不等、需要生成序列 |

---

## 四、风控场景选型建议

### 4.1 决策流程

```
拿到序列建模任务
    │
    ├─► 输入输出长度是否不同？
    │      ├─ 是 → 选 Seq2Seq + Attention
    │      └─ 否 → 继续往下
    │
    ├─► 是否需要在线实时推理？
    │      ├─ 是 → 只能用 单向版（LSTM或GRU）
    │      └─ 否 → 可以考虑 双向版（BiLSTM/BiGRU）
    │
    ├─► 序列长度？
    │      ├─ <30步 → GRU足够，LSTM也可以，差距不大
    │      ├─ 30~200步 → 优先GRU（性价比最高）
    │      └─ >200步 → 优先LSTM（长程记忆更稳）
    │
    └─► 团队经验？
           ├─ 首次落地RNN → 选LSTM（资料多、坑少、稳妥）
           └─ 有经验、追求效率 → 选GRU（更快迭代）
```

### 4.2 常见业务场景与推荐算法

| 风控业务场景 | 序列内容 | 典型长度 | 在线/离线 | 推荐算法 |
|:---|:---|:---:|:---:|:---|
| 交易反欺诈（实时） | 用户近N笔交易 | 10~50 | 在线 | **GRU** |
| 交易反欺诈（离线） | 整月交易流水 | 30~100 | 离线 | **BiGRU** |
| 贷前额度评估 | 近6个月每日消费/还款 | 180 | 离线/准实时 | **LSTM** |
| 贷后行为评分 | 历史还款状态序列 | 12~36 | 离线 | **GRU 或 LSTM** |
| 多头借贷识别 | 征信查询时序 | 10~50 | 准实时 | **GRU** |
| 早期逾期预测 | 输入6个月 → 输出3个月 | 180→90 | 离线 | **Seq2Seq + Attention** |

---

## 五、实战Tips（踩过的坑）

1. **梯度裁剪（Gradient Clipping）**：所有RNN变体都建议加，阈值一般设为5~10，能有效防止梯度爆炸
2. **Packed Sequence**：处理变长序列时（如用户交易笔数不同），一定要用`pack_padded_sequence`，否则Padding的位置会引入噪声
3. **Dropout加在哪**：RNN的Dropout不要加在时间维度上（会破坏时序依赖），只加在非循环的连接上
4. **初始化很重要**：LSTM的遗忘门偏置建议初始化为较大的正值（如1或2），让模型一开始倾向于"记住"，训练更稳定
5. **和Attention搭配**：如果序列较长（>100步），即使不是Seq2Seq任务，也可以在LSTM/GRU上面加一层Self-Attention，效果通常有提升，而且可以输出注意力权重做可解释性分析

---

## 六、一句话总结

> **GRU是日常的"黄金中庸"，LSTM是长序列的"保险选择"，双向版是离线分析的"效果加成器"，Seq2Seq是变长任务的"专属方案"。**

在信贷风控的大多数序列建模场景中，**单向GRU + 一层Attention** 是一个兼顾效果、速度、可解释性的优秀起点。

---

## 七、代码实现：单向GRU + 一层Attention

下面是基于 **PyTorch** 的核心代码实现，面向信贷风控中最常见的场景：
- 输入：用户最近 `T=180` 天的每日交易特征（每条 `D=32` 维，包含金额、笔数、消费类别等）
- 输出：该用户未来30天逾期概率（二分类）
- 中间：**单向1层GRU** 提取时序特征 → **一层Attention** 自适应加权 → MLP输出概率

### 7.1 核心模型代码

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AttentionLayer(nn.Module):
    """
    最经典的乘性注意力（Tanh压缩 + 可学习向量u做打分）
    输入: (B, T, H)   输出: 加权向量 (B, H) + 注意力权重 (B, T)
    可解释性：返回的attention_weight就是"模型更关注哪几天的交易"
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # W: 把H维映射到H维，过一层Tanh做非线性压缩
        self.W = nn.Linear(hidden_dim, hidden_dim)
        # u: 可学习的打分向量，给每个时刻打一个标量分数
        self.u = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        # h:    (B, T, H)   GRU输出的所有时刻隐藏状态
        # mask: (B, T)      Padding位置=0，真实位置=1，用于屏蔽补零的地方

        # 1) 非线性投影 + Tanh压缩       (B,T,H) -> (B,T,H)
        u_it = torch.tanh(self.W(h))

        # 2) 用可学习向量u打分           (B,T,H) -> (B,T,1) -> (B,T)
        scores = self.u(u_it).squeeze(-1)

        # 3) Padding位置设为负无穷，Softmax后权重为0
        scores = scores.masked_fill(mask == 0, -1e9)

        # 4) Softmax归一化得到注意力权重 (B,T)
        attn_weight = F.softmax(scores, dim=1)

        # 5) 加权求和得到定长向量         (B,T) * (B,T,H) -> (B,H)
        output = torch.bmm(attn_weight.unsqueeze(1), h).squeeze(1)

        return output, attn_weight


class GRUAttentionModel(nn.Module):
    """
    单向GRU + 一层Attention 的风控序列打分模型
    适用：贷前评分 / 交易反欺诈 / 贷后行为评分 等 二分类场景
    """

    def __init__(
        self,
        input_dim: int = 32,        # 每日特征维度（交易金额、笔数、类别等）
        hidden_dim: int = 64,       # GRU隐藏层维度
        num_layers: int = 1,        # GRU层数（1层最常用，避免过拟合）
        dropout: float = 0.3,       # 非循环连接的Dropout
        mlp_hidden: int = 32,       # 分类头MLP隐藏层
    ):
        super().__init__()

        # ---------- 1) 单向GRU Encoder ----------
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,      # 单向！注意：在线推理绝对不能开bidirectional
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ---------- 2) Attention层 ----------
        self.attention = AttentionLayer(hidden_dim)

        # ---------- 3) 分类头MLP ----------
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),   # 输出logit，外面接BCEWithLogitsLoss
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """
        x:       (B, T, D)   补零后的序列特征
        lengths: (B,)        每条序列的真实长度（未Padding前的天数/笔数）
        返回:
            logit:       (B,)   逾期logit概率
            attn_weight: (B,T)  注意力权重，用于可解释性分析
        """
        B, T, _ = x.shape
        device = x.device

        # ---------- 构造Mask：真实位置=1，Padding=0 ----------
        mask = (torch.arange(T, device=device)
                .unsqueeze(0)
                .expand(B, T) < lengths.unsqueeze(1)).float()

        # ---------- Step1: Pack + GRU前向，避免Padding污染 ----------
        packed_x = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_h, _ = self.gru(packed_x)           # (B,T,H) （Packed形式）
        h, _ = pad_packed_sequence(
            packed_h, batch_first=True, total_length=T
        )                                          # (B, T, H)

        # ---------- Step2: Attention加权求和 ----------
        vec, attn_weight = self.attention(h, mask)  # vec: (B,H)

        # ---------- Step3: MLP分类 ----------
        logit = self.classifier(vec).squeeze(-1)    # (B,)

        return logit, attn_weight
```

### 7.2 训练侧关键代码（含梯度裁剪）

```python
def train_one_epoch(model, loader, optimizer, criterion, device, clip_norm=5.0):
    """
    训练一个epoch，包含：梯度裁剪、Packed Sequence、返回AUC辅助指标
    """
    from tqdm import tqdm
    from sklearn.metrics import roc_auc_score

    model.train()
    total_loss, y_true, y_pred = 0.0, [], []

    for batch in tqdm(loader, desc="Training", leave=False):
        x, y, lengths = [t.to(device) for t in batch]
        # x: (B,T,D), y: (B,), lengths: (B,)

        optimizer.zero_grad()
        logit, _ = model(x, lengths)                  # Attention权重这里不用
        loss = criterion(logit, y.float())            # BCEWithLogitsLoss
        loss.backward()

        # ---------- 实战Tip1：梯度裁剪，防止RNN梯度爆炸 ----------
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

        optimizer.step()

        total_loss += loss.item() * x.size(0)
        y_true.append(y.cpu())
        y_pred.append(torch.sigmoid(logit).detach().cpu())

    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    auc = roc_auc_score(y_true, y_pred)
    return total_loss / len(loader.dataset), auc
```

### 7.3 推理 + 可解释性用法（查看Attention权重）

```python
@torch.no_grad()
def infer_and_explain(model, x, lengths, feature_dates):
    """
    推理同时输出：
    1) 该用户的逾期概率
    2) 模型"最关注"的Top-5日期（用于向风控/产品解释）
    """
    model.eval()
    logit, attn_weight = model(x, lengths)        # attn_weight: (B, T)
    prob = torch.sigmoid(logit).item()            # 标量：逾期概率

    # ---------- 可解释性：找Attention权重最大的5天 ----------
    weights = attn_weight.squeeze(0).cpu().numpy()          # (T,)
    top_idx = weights.argsort()[-5:][::-1]                  # Top5索引
    top_days = [feature_dates[i] for i in top_idx]          # 对应日期
    top_weights = weights[top_idx]                          # 对应权重

    return prob, list(zip(top_days, top_weights))


# ========== 给领导汇报的话术示例 ==========
# 某用户模型给出逾期概率 = 18.2%
# 最关注的5天：
#   2026-07-28: 权重 0.31 （当天取现3笔共2.1万）
#   2026-07-26: 权重 0.22 （当天查询征信3次）
#   2026-07-20: 权重 0.14 （多笔小额高风险消费）
#   ...
# => 这样模型的判断依据就"看得见、讲得清"了。
```

### 7.4 核心超参推荐（信贷风控落地经验值）

| 超参 | 推荐值 | 说明 |
|:---|:---:|:---|
| GRU层数 | **1** | 2层以上很容易过拟合，风控数据量虽大但信噪比低 |
| hidden_dim | 64 / 128 | 交易序列64够了，征信这种多源融合可以128 |
| Attention类型 | 乘性（上述实现） | 结构简单、可解释性好，比加性Attention更稳 |
| Dropout | 0.2 ~ 0.4 | 只加在MLP和GRU层间（非循环连接） |
| 梯度裁剪 clip_norm | **5.0** | RNN标配，防止训练初期爆梯度 |
| 学习率 | 1e-3 ~ 3e-3 | AdamW优化器，比普通Adam泛化好 |

