# 先解释一下什么是adapter吧。

Adapter（在大模型/Transformer 语境里通常指 *Adapter Module / Bottleneck Adapter*）是一种**参数高效微调（PEFT）**方法：在不改动（或几乎不改动）原模型权重的前提下，**在每层（或部分层）插入一个很小的可训练模块**，只训练这个小模块来适配新任务/新领域。

**它长什么样（典型结构）**
- 一般是一个“瓶颈”两层 MLP：
  - 先把隐藏维度从 \(d\) 降到 \(r\)（\(r \ll d\)）
  - 再从 \(r\) 升回 \(d\)
- 常见写法（带残差）：
  \[
  y = x + W_{\text{up}}\;\sigma(W_{\text{down}} x)
  \]
  其中 \(W_{\text{down}}\in \mathbb{R}^{r\times d}\)，\(W_{\text{up}}\in \mathbb{R}^{d\times r}\)

**插在哪里**
- Transformer 的每层里通常有两个子层：
  - Attention 子层
  - FFN 子层  
- Adapter 可能插在 attention 后、FFN 后，或两处都插；也会配合 LayerNorm/残差的具体位置（pre-norm/post-norm 变体）。

**为什么它有用**
- 只训练少量参数（大约每层 \(2dr\) 级别），就能在保持底座能力的同时，让模型学到新任务的偏移。
- 多任务时可以“一套底座 + 多个 adapter”，按需切换，存储和部署都更灵活（不合并也能用）。

**和 LoRA 的直观区别（一句话）**
- Adapter 是“**加一个小网络分支**”（改变前向结构）。
- LoRA 是“**给现有线性层加一个低秩权重增量**”（不改结构，只改权重分解形式）。

如果你希望更贴近你现在看的 LoRA.md，我也可以把 LoRA/Adapter/Prompt Tuning 三者的“参数量、推理开销、适用场景”做一个对比表，方便你形成稳定的直觉。