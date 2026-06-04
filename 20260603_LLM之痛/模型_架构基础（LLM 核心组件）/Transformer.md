# Transformer

## 1）概念含义

Transformer 是以注意力机制为核心的序列建模架构，通过自注意力（Self-Attention）在一个层内建立任意位置之间的依赖，配合前馈网络（FFN）、残差连接与归一化（LayerNorm/RMSNorm）实现稳定训练。LLM 常用 Decoder-only Transformer（自回归生成）。

## 2）工程挑战与解决方案

- 注意力 O(n²) 复杂度：长序列训练/推理昂贵
  - 方案：FlashAttention、稀疏/块注意力、滑窗、检索增强、长上下文位置策略
- 数值稳定与训练不收敛
  - 方案：合适的归一化（Pre-LN/RMSNorm）、学习率 warmup、梯度裁剪、混精策略（bf16）
- 吞吐与显存
  - 方案：激活检查点、ZeRO/FSDP、张量并行、算子融合

## 3）可能的面试题

- Q：Self-Attention 的计算流程与复杂度？
  - A：输入 X 线性映射得到 Q,K,V；计算 score=QKᵀ/√d，加 mask 后做 softmax 得到权重 α，再输出 αV。时间/空间复杂度在标准实现下是 O(T²·d) 与 O(T²)（T 为序列长度），因为需要考虑任意两位置的交互。
- Q：Decoder-only 与 Encoder-Decoder 的差别？各自适用场景？
  - A：Decoder-only 用 causal mask 做自回归生成，适合续写、对话、通用生成（LLM 主流）。Encoder-Decoder 由编码端建表示、解码端做生成且可 cross-attention 到编码器输出，适合输入输出有明确对齐的任务（翻译、摘要、结构化生成等）。
- Q：为什么多头注意力有效？head 的维度怎么选？
  - A：多头相当于在多个子空间并行做注意力，每个 head 可学习不同关系模式；同时单头维度变小让 softmax 更“尖锐”，有助于表达不同粒度依赖。通常 head_dim = d_model / n_heads（保证拼接回 d_model），工程上常让 head_dim 为 64/128 等便于 kernel 优化；n_heads 增加会增加并行度与参数/计算，但也会带来 KV cache 与带宽压力。

## 参考

- Attention is All You Need：https://arxiv.org/abs/1706.03762
