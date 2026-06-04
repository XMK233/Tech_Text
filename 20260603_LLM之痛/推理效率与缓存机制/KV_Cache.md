# KV Cache

## 1）概念含义

在自回归推理中，第 t 步生成时会用到前面所有 token 的 Key/Value。如果每步都重新计算历史 token 的 K/V，代价会随长度线性累积。KV Cache 的做法是：在第一次计算历史 token 的 K/V 后缓存起来，后续步只需计算新 token 的 Q/K/V，并把新 K/V 追加到缓存里，从而把推理复杂度从“每步重算历史”变成“每步只算新增”。

## 2）工程挑战与解决方案

- 显存占用：上下文越长 KV 越大（尤其是多头注意力 + 大 batch）
  - 方案：MQA/GQA 减少 KV head、KV 量化、分页/块式缓存（PagedAttention）、滑窗注意力
- 多请求并发：不同请求长度不同，cache 管理复杂
  - 方案：内存池 + block 分配、请求合并与长度分桶、服务端调度（prefill/decode 分离）
- Prefill 与 Decode 路径差异：prefill 是大矩阵，decode 是小步迭代
  - 方案：分别优化 kernel、使用 fused kernel、把瓶颈从 Python 迁到 C++/CUDA

## 3）可能的面试题

- Q：KV Cache 为什么能加速？它把哪个部分缓存了？
  - A：缓存的是历史 token 在每一层 attention 中产生的 Key/Value（K/V），避免 decode 阶段每步都对历史 token 重新计算 K/V；每步只需对新 token 计算 Q，并与缓存的 K/V 做注意力即可。
- Q：KV Cache 的显存如何估算？与 batch、seq_len、n_layers、n_heads、head_dim 的关系？
  - A：粗略公式：mem ≈ batch × n_layers × seq_len × (K+V) × (n_kv_heads × head_dim) × bytes_per_elem。通常 K 与 V 各一份，所以乘 2。若是 MHA，n_kv_heads = n_heads；若是 GQA/MQA，n_kv_heads 更小。bytes_per_elem 取决于 dtype（fp16/bf16=2 bytes，fp32=4 bytes）。
- Q：PagedAttention 解决了什么问题？为什么对并发友好？
  - A：解决变长请求下 KV cache 的内存碎片与分配困难：把 KV cache 做成固定大小 block 的“页式管理”，请求按需申请/释放块，避免为每个请求预留一整段连续大内存；同时更容易做并发调度与动态 batching。
- Q：为什么 MQA/GQA 能显著节省 KV Cache？
  - A：因为 KV cache 的体积与“KV head 数”成正比。MQA 让所有 query head 共享 1 组 KV，GQA 用少量 KV head 分组共享，因此能按比例减少 KV cache 显存与带宽开销，长上下文收益最明显。

## 参考

- vLLM（PagedAttention）：https://arxiv.org/abs/2309.06180
- Transformers KV cache（概念与实现可从 HF 代码/文档理解）：https://huggingface.co/docs/transformers
