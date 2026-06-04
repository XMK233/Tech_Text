# FlashAttention

## 1）概念含义

FlashAttention 是一种“IO-aware”的精确注意力计算实现：通过分块（tiling）在片上 SRAM / shared memory 中计算 softmax 注意力，避免显式构建和保存完整的 attention matrix，从而大幅降低显存读写并提升速度。

## 2）工程挑战与解决方案

- 兼容性与算子选择：不同 GPU/驱动/框架版本对 flash kernel 支持不同
  - 方案：优先使用官方/主流实现（FlashAttention2、xFormers、PyTorch SDPA），保留 fallback
- 变长序列与 padding：批内长度差异会带来浪费或实现复杂
  - 方案：packed sequence、按长度分桶（bucketing）、使用 varlen kernel
- mask/dropout/causal 等细节易踩坑
  - 方案：用单测覆盖（与非 flash 版本数值对齐），明确 mask 语义与 dtype

## 3）可能的面试题

- Q：FlashAttention 为什么更快？它省的是什么（FLOPs 还是内存 IO）？
  - A：主要省的是显存 IO（带宽/读写次数），不是 FLOPs。它通过分块把 softmax 注意力的中间量留在片上内存中，不显式存整张 attention matrix，减少 HBM 读写，从而显著提速并降低显存峰值。
- Q：FlashAttention 是否改变了注意力的数学结果？（近似还是精确）
  - A：经典 FlashAttention 是精确计算（exact），只是改变了计算顺序与内存访问方式；数值上可能存在浮点舍入差异，但不是近似注意力那种“改公式”的方法。
- Q：变长 batch 下如何减少 padding 浪费？
  - A：常见做法是按长度分桶（bucketing）让同一 batch 的长度接近；或用 packed sequence/varlen kernel（把样本拼接并用 offset 描述边界）避免对齐到同一长度；服务端推理还会做请求调度与动态 batching 来控制浪费。

## 参考

- FlashAttention 论文：https://arxiv.org/abs/2205.14135
- FlashAttention-2：https://arxiv.org/abs/2307.08691
- PyTorch SDPA：https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
