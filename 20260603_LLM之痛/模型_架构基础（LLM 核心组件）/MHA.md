# MHA（Multi-Head Attention，多头注意力）

## 1）概念含义

多头注意力把输入通过不同的线性投影得到多组 (Q, K, V)，在多个子空间并行计算注意力，再拼接并线性映射。直觉上：不同 head 可以学习不同的对齐/关系模式（局部、长距、语法、实体等）。

## 2）工程挑战与解决方案

- 形状与维度易错（[B, T, H, D] 等布局）
  - 方案：明确张量布局与 reshape/transpose 规则，写 shape asserts
- 推理的 KV Cache 与 head 数相关：MHA/MQA/GQA 不同实现复杂
  - 方案：统一接口（按 head 分组），使用成熟推理框架（vLLM/TensorRT-LLM 等）
- 性能：attention kernel 是热点
  - 方案：FlashAttention、融合 QKV 投影、减少内存拷贝

## 3）可能的面试题

- Q：MHA 的参数量如何计算？为什么 head_dim 往往固定？
  - A：典型实现把 Q/K/V 各自做一次线性投影：Wq,Wk,Wv ∈ R^{d_model×d_model}，再加输出投影 Wo ∈ R^{d_model×d_model}，总参数约 4·d_model²（忽略 bias）。head_dim 通常取 d_model/n_heads，且常固定为 64/128 这类“好优化的尺寸”，便于 CUDA kernel 做向量化与张量核加速。
- Q：MQA/GQA 与 MHA 的差异是什么？为什么能省 KV cache？
  - A：MHA 每个 query head 都有独立的 K/V head；MQA 让所有 query head 共享同一组 K/V（kv_heads=1）；GQA 介于两者之间，用更少的 kv_heads 分组共享。KV cache 的体积与 kv_heads 成正比，因此 MQA/GQA 在长上下文推理时能显著降低 cache 显存与带宽压力。
- Q：为什么某些 head 会“失效”？你会怎么监控？
  - A：可能原因包括：训练中部分 head 学到冗余模式、梯度/初始化导致某些 head 长期输出接近常数、正则或剪枝/量化影响、或任务本身不需要那么多头。监控可看：attention entropy（是否总很均匀/总极尖）、head 输出/权重的方差、不同 head 的相似度（相关系数）、移除/屏蔽某些 head 的影响（ablation）以及可视化注意力模式。

## 参考

- Attention is All You Need：https://arxiv.org/abs/1706.03762
