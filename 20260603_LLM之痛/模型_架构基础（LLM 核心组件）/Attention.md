# Attention

## 1）概念含义

注意力机制通过计算 Query 与 Key 的相似度得到权重，再对 Value 做加权求和，实现“按相关性聚合信息”。Transformer 常用 Scaled Dot-Product Attention：

- score = QKᵀ / √d
- α = softmax(score + mask)
- output = αV

注意力可以是自注意力（Q/K/V 来自同一序列）或交叉注意力（Q 来自解码端，K/V 来自编码端）。

## 2）工程挑战与解决方案

- mask 与广播易出错（causal mask、padding mask、prefix mask）
  - 方案：统一 mask 约定（形状/取值）、用成熟实现（Torch/FlashAttention）、加单测
- softmax 数值稳定与溢出
  - 方案：减去 max、bf16 优先、使用 fused kernel
- 长序列显存爆炸
  - 方案：FlashAttention（不显式存 attention matrix）、分块/稀疏

## 3）可能的面试题

- Q：为什么要除以 √d？不除会怎样？
  - A：QKᵀ 的方差会随维度 d 增大而增大，直接送入 softmax 会导致分布过尖、梯度变小或不稳定；除以 √d 做尺度归一化，让 logits 的尺度更稳定，训练更容易。
- Q：causal mask 的作用是什么？训练与推理有什么不同？
  - A：causal mask 保证位置 t 只能看见 ≤t 的 token，防止“看未来”。训练时通常一次性喂入整段序列并用 mask 控制可见性；推理时是自回归逐步生成，每步只新增一个 token，配合 KV cache 实际上无需对历史重复计算，但逻辑上仍等价于使用 causal mask。
- Q：cross-attention 在 seq2seq 中起什么作用？
  - A：cross-attention 让解码器在生成每个 token 时都能“对齐并读取”编码器输出（输入序列的表示），实现输入到输出的条件生成；它是翻译/摘要等任务里对齐信息传递的关键通道。

## 参考

- Attention is All You Need：https://arxiv.org/abs/1706.03762
