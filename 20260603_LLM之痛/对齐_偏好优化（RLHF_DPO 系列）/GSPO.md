# GSPO（Group Sequence Policy Optimization）

## 1）概念含义

GSPO 是一种面向 LLM 的 RL 算法，强调“序列级”（sequence-level）的重要性比率、剪切与优化：把更新约束与奖励粒度对齐到“整段输出序列”，以缓解 GRPO/token-level 方法在长序列下方差大、训练不稳定的问题。

## 2）工程挑战与解决方案

- 序列级 credit assignment：奖励在序列级，如何让梯度对关键 token 更敏感
  - 方案：配合 token-level 辅助项、分段奖励、或把奖励设计得更可分解（可验证任务）
- rollout 吞吐：需要大量生成，且要组内采样
  - 方案：高吞吐推理框架、长度分桶、并行化生成与训练（流水线）
- 与 MoE 等结构的稳定性：路由波动会放大不稳定
  - 方案：序列级目标更“容错”；必要时用路由重放/缓存策略

## 3）可能的面试题

- Q：GSPO 相比 GRPO 的关键差异是什么？为什么序列级更稳？
  - A：核心差异是把重要性比率、剪切与优化粒度从 token-level 提升到 sequence-level，使其与很多任务的 reward 粒度（对整段输出打分）一致。token-level 比率在长序列下方差更大且剪切丢信号，序列级能降低方差、减少不一致更新，从而更稳定。
- Q：序列级 importance ratio 怎么定义？为什么要做长度归一化？
  - A：序列级 ratio 通常基于整段序列的似然比 π(y|x)/π_old(y|x)。为控制数值范围与方差，常对长度做归一化（等价于对 token-level log-ratio 求平均再指数化，即几何平均），避免长序列比率指数级爆炸/塌缩。
- Q：训练里最关键的稳定性指标有哪些？（KL、clip fraction、entropy、reward stats）
  - A：KL（与 reference 的偏离是否受控）、entropy（是否塌缩到单一模式）、ratio/clip fraction（是否大量样本被剪切导致学习信号浪费）、reward 的均值/方差/分位数（是否出现异常飙升或崩盘）、长度分布与拒答率等行为指标，以及离线基准的回归（防止只对 reward 过拟合）。

## 参考

- Qwen 团队 GSPO 博客：https://qwenlm.github.io/blog/gspo/
- 论文入口（arXiv:2507.18071）：https://huggingface.co/papers/2507.18071
- ROLL 文档（实现与配置视角）：http://alibaba.github.io/ROLL/docs/User%20Guides/Algorithms/GSPO/
