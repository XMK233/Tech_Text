# ZeRO-1 / ZeRO-2 / ZeRO-3

## 1）概念含义

ZeRO（Zero Redundancy Optimizer）是一类用于大规模分布式训练的内存优化思想：在数据并行（Data Parallel）的场景下，把原本每张卡都“完整复制一份”的训练状态拆分到不同 GPU 上，从而减少冗余存储、降低显存占用，支持更大的模型或更大的 batch。

常见的分阶段版本（社区语境里多指 DeepSpeed ZeRO）：

- ZeRO-1：切分 Optimizer States（例如 Adam 的一阶/二阶动量等）
- ZeRO-2：在 ZeRO-1 基础上，再切分 Gradients（梯度）
- ZeRO-3：在 ZeRO-2 基础上，再切分 Parameters（模型参数本身），训练时按需 gather/partition

粗略记忆：阶段越高，显存节省越明显，但通信与实现复杂度也更高。

## 2）工程挑战与解决方案

### 挑战 A：通信开销与性能退化

ZeRO-2/3 会引入更多 all-gather / reduce-scatter 等通信操作，若通信无法与计算重叠，吞吐可能显著下降。

可用方案：

- 通信与计算重叠：启用通信 overlap、调整 bucket size（让通信更连续、可流水）
- 网络与拓扑优化：优先 NVLink/IB，合理设置 NCCL 参数与拓扑（多机多卡时尤其关键）
- 混合并行：当 ZeRO-3 通信太重时，结合 Tensor Parallel / Pipeline Parallel，减少 DP 维度压力

### 挑战 B：显存碎片与动态分配导致 OOM

ZeRO-3 的参数按需 gather/释放，若配合激活检查点、混精、长序列等，可能出现显存碎片或峰值不易预估。

可用方案：

- 统一 tensor 生命周期：减少频繁创建临时 tensor；必要时用 fused kernel/算子
- 合理的 activation checkpoint 策略：降低激活峰值但避免过度重算导致时间爆炸
- 设定 micro-batch 与 gradient accumulation：平衡吞吐与峰值显存

### 挑战 C：与混精/优化器/权重衰减等细节交互

ZeRO 需要正确处理 fp16/bf16 与 master weight（fp32）关系，尤其是 AdamW、梯度缩放（GradScaler）等细节。

可用方案：

- 优先使用成熟实现（如 DeepSpeed / FSDP）默认的 AMP 配置，减少手写 glue code
- 校验数值：loss scale、梯度溢出统计、NaN/Inf 监控、对齐 seed 与确定性开关

### 挑战 D：保存/加载 checkpoint 复杂、耗时

ZeRO-3 常用分片 checkpoint（每 rank 一份），迁移、合并或推理加载时容易踩坑。

可用方案：

- 训练期使用分片 checkpoint，必要时提供“合并成全量权重”的导出脚本
- 保存时额外记录：模型结构版本、并行策略、ZeRO stage、dtype、tokenizer/config 等
- 大规模训练用异步/分级存储（本地 SSD → 共享存储 → 对象存储），减少停机时间

### 挑战 E：与推理/部署路径不一致

训练用 ZeRO-3 并行分片，但推理常需要单卡/张量并行/服务框架权重格式，格式转换是常见工程痛点。

可用方案：

- 在训练后固定一个“权重发布格式”（HF safetensors/gguf/自研格式），并建立自动化转换与校验
- 用小规模样例做端到端 smoke test：训练 checkpoint → 导出 → 推理一致性检查

## 3）可能的面试题

- Q：解释 ZeRO-1/2/3 分别切分了什么？为什么能省显存？
  - A：ZeRO-1 切分优化器状态（Adam 的 m/v 等），减少每卡冗余；ZeRO-2 在此基础上切分梯度；ZeRO-3 进一步切分参数本身。显存省的本质是：原本 DDP 下每卡都存“全量参数+全量梯度+全量优化器状态”，ZeRO 通过分片把其中一部分变成“每卡只存 1/N”，把冗余变为分布式存储。
- Q：ZeRO 和纯 Data Parallel（DDP）相比，训练状态（参数/梯度/优化器状态）的复制关系有什么变化？
  - A：DDP：参数/梯度/优化器状态通常都是每卡一份（梯度通过 all-reduce 同步）。ZeRO：优化器状态（stage1）、梯度（stage2）、参数（stage3）被分片到各 rank，训练时需要额外通信把“本卡需要用到的那部分”临时聚合或同步。
- Q：ZeRO-3 训练时参数是怎么用的？（什么时候 all-gather？什么时候 reduce-scatter？）
  - A：ZeRO-3 每卡只持有参数分片。前向/反向到某层时，需要把该层参数从各卡 all-gather 到本卡（或分组 gather）以完成计算；反向得到梯度后，通常用 reduce-scatter 把梯度聚合并分回各卡对应分片；优化器更新只更新本卡持有的参数分片，之后继续下一轮。
- Q：ZeRO-3 为什么可能更慢？瓶颈通常在哪，怎么定位？（compute bound vs comm bound）
  - A：因为参数按需聚合引入更多通信与同步点，且通信不一定能完全与计算重叠。定位思路：先看整体 GPU 利用率/吞吐是否被通信拖低；用 profiler（Nsight/torch profiler）观察 all-gather/reduce-scatter 占比；若通信占比高则是 comm-bound，可通过 bucket、overlap、拓扑/网络优化或混合并行降低 DP 维度。
- Q：ZeRO vs FSDP：两者的思想相同点和差异点是什么？如何选择？
  - A：相同点：都做参数/梯度/状态的分片，目标是降低显存冗余。差异：FSDP 是 PyTorch 原生参数分片方案（更贴近 PyTorch 生态与 composability），DeepSpeed ZeRO 在工程与特性上更“全家桶”（优化器、checkpoint、offload 等更完整）。选择上：若团队深度依赖 PyTorch 原生/生态与可维护性，优先 FSDP；若需要 DeepSpeed 的成熟工程能力（复杂并行、offload、工具链），考虑 ZeRO。
- Q：如果训练一直 OOM，你会从哪些角度排查？（seq_len、micro-batch、ckpt、dtype、bucket、碎片等）
  - A：先确认峰值发生点（forward/ backward/ optimizer step/ checkpoint）。优先动的旋钮：降低 micro-batch 或 seq_len、开启/调整 activation checkpoint、用 bf16/fp16、调大 gradient accumulation；再看并行策略（ZeRO stage、TP/PP）、bucket 设置与通信缓存；若怀疑碎片，减少临时张量创建/改用 fused kernel、尝试重启进程验证；同时检查 dataloader 是否意外把数据搬到 GPU、以及是否有缓存泄漏。

## 参考

- DeepSpeed 论文（ZeRO）：https://arxiv.org/abs/1910.02054
- DeepSpeed 官方文档：https://www.deepspeed.ai/
- PyTorch FSDP 文档（同类思路的参数/状态分片）：https://pytorch.org/docs/stable/fsdp.html
