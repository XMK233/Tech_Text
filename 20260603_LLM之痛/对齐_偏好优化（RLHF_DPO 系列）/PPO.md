# PPO（Proximal Policy Optimization）

## 1）概念含义

PPO 是一种强化学习的策略梯度算法，通过“剪切（clipping）代理目标”限制新旧策略差异，提升训练稳定性。用于 LLM 的 RLHF 时，通常流程是：SFT 模型作为初始策略，Reward Model 给生成结果打分，再用 PPO 更新策略，同时加 KL 惩罚避免偏离参考模型过远。

```
2）工程挑战与解决方案
```

- 训练不稳定：奖励尺度、KL 系数、clip range 等超参敏感，容易崩
  - 方案：奖励归一化/裁剪、逐步增大 KL、监控 entropy/ratio/clip fraction
- 成本高：需要 rollout、训练 value/critic（或 baseline），以及大量采样
  - 方案：并行化 rollout、采用 critic-free 替代（如 GRPO 类），用可验证 reward（数学/代码）
- Reward hacking：模型学会“骗分”
  - 方案：改 reward、加入拒绝/安全约束、多 reward 组合、对抗评测

```
3）可能的面试题
```

- Q：PPO 的 clipped objective 直觉是什么？为什么能稳定？
  - A：用新旧策略概率比 r=π/π_old 乘 advantage 来做策略梯度更新，但用 clip(r, 1−ε, 1+ε) 限制单次更新幅度，避免策略一步走太远导致训练崩溃。直觉是“给策略更新加了一个软信任域”：收益高的方向仍更新，但不允许过激跳变。
- Q：KL 惩罚在 RLHF 中起什么作用？KL 系数怎么设？
  - A：KL 用来约束策略不要偏离参考模型（通常是 SFT 模型）太远，防止语言质量崩坏、模式塌缩或 reward hacking。系数可固定也可自适应：工程上常根据目标 KL（target_kl）做动态调节，若实际 KL 高于目标就增大系数、低于目标就减小，保持稳定更新。
- Q：rollout、policy、value、reward model 各自角色是什么？
  - A：policy 是被训练的生成模型；rollout 是用 policy（或旧 policy）在 prompt 上采样得到的回答序列；reward model 给序列打分（近似人类偏好/目标）；value/critic 估计基线（期望回报）用于算 advantage，降低方差，帮助稳定优化。



## 参考

- PPO 原始论文：[https://arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347)
- InstructGPT（RLHF）：[https://arxiv.org/abs/2203.02155](https://arxiv.org/abs/2203.02155)

