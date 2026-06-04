# RMSNorm

## 1）概念含义

RMSNorm（Root Mean Square Layer Normalization）是一种归一化方法，和 LayerNorm 类似，但通常不减均值，只用均方根进行缩放：

- x̂ = x / RMS(x)
- y = g ⊙ x̂

它常被用于大模型中以提升训练稳定性与性能（实现更简单、开销更低），例如某些 LLaMA 系列结构偏好 RMSNorm。

## 2）工程挑战与解决方案

- 混精下数值稳定：需要合理 eps，防止除零或精度问题
  - 方案：bf16 优先、eps 取经验值（如 1e-6/1e-5），使用 fused norm kernel
- Pre-Norm/ Post-Norm 选择影响收敛
  - 方案：大模型常用 Pre-Norm 结构；对齐已有开源实现超参

## 3）可能的面试题

- Q：RMSNorm 与 LayerNorm 的差异是什么？为什么不减均值也能工作？
  - A：LayerNorm 会对每个 token 的特征维做“减均值、除标准差”，再做缩放平移；RMSNorm 通常不减均值，只用 RMS 做缩放（方差尺度归一），省掉均值项与偏置项，计算更简洁。在 Transformer 的残差结构里，均值漂移不一定是主要不稳定来源，控制尺度（norm）往往已足够稳定训练。
- Q：Pre-LN 和 Post-LN 的优缺点？
  - A：Post-LN（原始 Transformer）是子层输出加残差后再 LN，深层时更易训练不稳；Pre-LN 是先 LN 再进子层，梯度路径更顺畅，深层更稳定，成为大模型常用选择。但 Pre-LN 有时在早期训练/表征上需要配合合适初始化与学习率策略。
- Q：eps 过大/过小可能造成什么问题？
  - A：eps 过小在混精下可能出现除零/数值不稳定（NaN/Inf）；eps 过大会让归一化“变弱”，等价于把尺度压得不够，可能影响收敛或性能。工程上通常按经验值（如 1e-6/1e-5）并结合 dtype（bf16/fp16）做验证。

## 参考

- RMSNorm 论文：https://arxiv.org/abs/1910.07467
