# GRPO（Group Relative Policy Optimization）

## 1）概念含义

GRPO 是面向 LLM 对齐/推理强化训练的一类“无 critic（critic-free）”策略优化方法。其典型做法是：对同一个 prompt 采样一组回答（group），用组内奖励的相对关系（例如减去组均值、再可选除以组方差）来构造 advantage/baseline，从而避免训练价值网络；同时保留类似 PPO 的重要性采样与剪切思路以稳定更新。

## 2）工程挑战与解决方案

- 组内归一化细节：组大小、是否除 std、奖励离散/稀疏会影响训练信号
  - 方案：调 group size；对奖励做 shaping；对 advantage 做裁剪/白化（whitening）
- off-policy 与长序列方差：token-level ratio 在长序列下方差大、容易不稳定
  - 方案：序列级方法（如 GSPO）、改 clipping/信任域策略、缩短/分段生成
- 基础设施：需要高吞吐生成（rollout），工程上常与推理框架强绑定
  - 方案：用 vLLM/TGI 做 rollout；prefill/decode 分离；流水线并行

## 3）可能的面试题

- Q：GRPO 相比 PPO 省掉了什么？为什么还能工作？
  - A：通常省掉 value/critic（价值网络/优势估计器）。GRPO 用同一 prompt 下“多次采样的组内相对奖励”来构造 baseline/advantage，相当于用组均值（或 leave-one-out 均值）替代价值函数，降低方差并提供学习信号，因此在很多可验证或奖励可定义的任务上能工作。
- Q：group relative advantage 怎么计算？为什么能当 baseline？
  - A：常见形式是 A_i = r_i − mean(r_group)（可选再除以 std 做标准化）。mean(r_group) 近似该 prompt 下策略的期望回报，起到 baseline 作用：减去 baseline 不改变期望梯度方向，但能显著降低方差，使更新更稳定。
- Q：token-level ratio 在长序列下为什么会不稳定？你会怎么改？
  - A：长序列下 token 级重要性比率会连乘/累积，方差放大，且剪切会丢失大量训练信号，容易导致不稳定或效率低。改法包括：转向序列级 ratio/剪切（如 GSPO 思路）、更柔性的信任域（KL/软剪切）、缩短或分段生成、优势裁剪/白化，以及更好的采样与奖励设计降低噪声。

## 参考

- GRPO 理论与实践分析（综述性论文）：https://arxiv.org/html/2508.02833v1
- PaddleNLP 对 GRPO 的说明（工程视角）：https://github.com/PaddlePaddle/PaddleNLP/blob/develop/llm/alignment/rl/README.md
