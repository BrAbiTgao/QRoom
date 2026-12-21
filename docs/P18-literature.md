# P18 | 哪些调度证据能用于整任务 JCT？

2026-12-20。本文是外部证据与待检验假设，不是本项目的实验结果。页码按所链 PDF 从 1 开始；仅有 arXiv 链接的条目按预印本看待。

**决策目标。** 固定一批任务，令 `N(t)` 为已经提交首轮、还没有完成末轮的 Agent 数，包含工具等待中的 Agent。则所有任务 JCT 之和等于 `N(t)` 曲线的面积：每个任务在这段区间内恰好贡献 1。因此先减少积压任务数有价值，但不能靠推迟计时起点、漏掉未完成任务或只完成最短一部分来缩小面积。平均 JCT、整批最后完成时刻、秒/token、请求 TTFT 是不同指标。

## 五阶段的证据边界

| 阶段 | 核实的原始证据 | 在本项目应如何解释 |
|---|---|---|
| 1. FCFS | [Continuum，图 13、16，页 11](https://arxiv.org/pdf/2511.02230#page=11) 在多轮任务上分离按程序到达顺序、固定期限保留 KV 与完整方法，另扫最大批量及分块。 | 请求 FCFS 按本轮到达；Program-FCFS 按首次调用到达。后者是无需预测器的连续性对照。只移植排序，不等于复现依赖工具信息的完整系统。 |
| 2. 最长命中 | [SGLang，定理 3.1，页 6](https://arxiv.org/pdf/2312.07104#page=6) 讨论给定批次、缓存能容纳最长路径时的**命中率**；在线到达会打断遍历顺序。[k-LPM，算法 1、图 2，页 7–9](https://arxiv.org/pdf/2502.04677#page=7) 将最老请求和最长命中穿插，实测重点是 P99 TTFT。 | 均未证明多轮平均 JCT 最优。私有追加链上，有命中常常就意味着回访。对比“所有有命中的请求同级、组内 FCFS”才能判断绝对命中深度是否有增量价值。 |
| 3. 剩余 Prefill | [Tandem，图 6、§6.1，页 6–8](https://arxiv.org/pdf/2612.14344#page=6) 用 GPU 未缓存输入量除以服务权重排序，在 BeyondSWE、SWE-bench Pro 上记录已完成程序的**最大**耗时及未完成者最大年龄。 | 等权时可试最少未命中量优先。论文另含多实例路由、CPU 回写和程序状态提示，不能把整体收益算给单卡排序。一次预算能否容纳，还取决于正在运行的请求。 |
| 4. 预测当前 Decode | [Fu 等，NeurIPS 2024，表 1、2，页 8](https://papers.neurips.cc/paper_files/paper/2024/file/6c8985579293e0209bdaa4f21bb1d237-Paper-Conference.pdf#page=8) 用提示内容预测相对次序。[TRAIL，ICLR 2025，§4、图 5–7，页 7–10](https://proceedings.iclr.cc/paper_files/paper/2025/file/9eb8b5ccb0de594a16548f7c058fdadf-Paper-Conference.pdf#page=7) 在 Alpaca、Llama 3 8B 上以生成时隐藏状态修正剩余长度，限制抢占。 | 前者的 2.8 倍是 2,000 请求突发下相对 PO 的 P90 秒/token；6.5 倍是从 10,000 个提示中先产出 1,000 个样本的用时比。后者测请求延迟与 TTFT。仅凭匿名长度不能复现语义排序或隐藏状态预测。 |
| 5. 预测 Agent 剩余工作 | [JS²，§3.2、图 7(e)、表 2、图 9，页 4–8](https://arxiv.org/pdf/2611.38629#page=8) 在路由队列中优先预计剩余步骤更少的任务。Qwen3-14B、单 A100、Azure 到达时序上，作者报告仅加调度后平均 JCT 从 82.5 降至 55.1 秒。 | 这是相对 ThunderAgent，不是相对最长命中。研究使用工作流、增量文本和可用计划；显式计划下成对排序准确率 100%，ReAct 仅 75.6%。本地应先测“只看已完成轮数”的增量价值，再加历史长度。 |

## 并发参数核对

用户举例的数值有出处，但参数的角色不同。没有一项能直接给出本实验应该配置的运行槽数。

- [The Evaluation Substrate Matters，附录 D.3 表 4，页 19](https://arxiv.org/pdf/2611.28671#page=19)：16 槽搭配 32 GiB KV；1 槽搭配 2 GiB。并非只变槽位。
- [D-cut，表 5，页 18](https://arxiv.org/pdf/2607.14647#page=18)：默认 64 槽，单步 32,768 token，最大上下文 8,192，针对批量投机解码。
- [InferLog，表 1，页 8](https://arxiv.org/pdf/2507.08523#page=8)：64 到 256 是调参范围；日志解析测试的客户端并发默认 100。
- [MiniPIC，表 1，页 7](https://arxiv.org/pdf/2606.13126#page=7)：ISPS 比较 64、1,024、2,048，在 12,576 个 2Wiki 样本上测 Prefill 吞吐，不含解码竞争。

[vLLM 官方说明](https://docs.vllm.ai/en/stable/configuration/optimization/)和 [Sarathi-Serve，算法 3，页 10](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=10)解释了分块对解码延迟与吞吐的取舍。实际行为以本地版本为准：[运行上限](https://github.com/vllm-project/vllm/blob/d7725f2bfc35ef8f1eecd985dcfbe82d2f68735c/vllm/v1/core/sched/scheduler.py#L151)可能另受 `max_num_active_seqs` 限制；[默认完整输入可容纳检查](https://github.com/vllm-project/vllm/blob/d7725f2bfc35ef8f1eecd985dcfbe82d2f68735c/vllm/config/scheduler.py#L232)不等于[立刻分配全部页](https://github.com/vllm-project/vllm/blob/d7725f2bfc35ef8f1eecd985dcfbe82d2f68735c/vllm/v1/core/kv_cache_manager.py#L586)。[等待队首分配失败时会中断准入循环](https://github.com/vllm-project/vllm/blob/d7725f2bfc35ef8f1eecd985dcfbe82d2f68735c/vllm/v1/core/sched/scheduler.py#L1643)。应报告实际并发峰值和各类阻塞，不把配置上限当成有效并发。

## 下一轮的可证伪假设

1. **缓存决定排序价值，还是让旧任务先完成就够了？** 固定回收方式，用同一候选窗口对比请求 FCFS、Program-FCFS、回访优先、最长命中、最少未命中量。若前几者与最长命中几乎同序，先统计真正改变的准入机会，别把同序时差当作排序收益。[Agentix，算法 1、图 12](https://www.usenix.org/system/files/nsdi26-luo.pdf#page=7)还提供相反的 PLAS 对照：优先累计已获服务少的程序，防饥饿参考等待与服务之比；其主实验用程序秒/token，不能直接转写为等权 JCT。
2. **是否值得预测长度？** 仅离线分别给排序器本次真实输出、真实后续调用数和真实剩余总工作，完整回放到所有任务结束。它们是信息价值对照，不是全局最优下界。若连真实当前输出排序都无法改善 JCT，就不应继续优化其预测误差。若有价值，比较实际竞争者之间的成对排序准确率，首轮与回访分开，报告平局、翻转次数和预测开销。
3. **瓶颈是否转向 KV？** 仅当高并发时存在可见的 KV 阻塞，尝试按 [Justitia，式 1，页 5](https://arxiv.org/pdf/2510.17015#page=5)估算解码期 KV 占用量：完整上下文乘预计输出，再加输出长度的三角数。它不是执行秒数，也不是待算 Prefill 量。对比只按预测输出和只按完整输入排序；若容量充足时与受压时无差异，不把收益归因于缓解 KV。
4. **是否真的需要联合策略？** 固定输入，比较回收与调度各自替换和同时替换。[AgentServeSim，表 1，页 7](https://arxiv.org/pdf/2606.09613#page=7)的 50 程序模拟中，相对 LRU+FCFS，单改压力感知 TTL 为 +0.4%，单改 PLAS 为 −3.9%，联合为 −5.0%。这是模拟而非实机证明。[TOPAS，式 4–6、图 3–4](https://arxiv.org/pdf/2608.25523#page=4)有真实工作流级 JCT 对照，但依赖拓扑与阶段信息；本项目不能假设未来调用图已知。

**数据边界。** [Copilot 数据说明](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md)仅提供结构元数据，无提示正文。[官方加载器](https://github.com/Azure/AzurePublicDataset/blob/master/analysis/GitHubCopilotCodingAgents/trace_loader.py#L142-L148)将时间戳加持续时长视为结束；[P17](P17.md)采用结束时间戳假设。沿用 P17 时必须明示，建议另测按开始时间戳解释、负间隔裁零的敏感性，不能称精确还原。尤其要屏蔽[回放器的输出上限](../lab/traffic.py#L23)：此处是轨迹标签，不是在线可见特征。
