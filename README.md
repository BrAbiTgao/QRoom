# DROOM | 基于 vLLM 的多轮 Agent 推理 KV 感知调度

多轮 Agent 请求在排队时，已命中的历史 KV 可能被回收。即使命中全部历史，请求也可能要等前面的长输入处理完。DROOM 在 vLLM V1 中联合考虑缓存回收、请求排序和准入时机，减少非首轮请求的等待与前缀重算。

在 72 个任务的突发负载回放中，相比采用相同回收和排序策略的固定 6 路并发，**非首轮平均首 token 延迟从 2.25 秒降至 0.99 秒（降低 56.1%）**，平均历史重算量从 214 降至 23 token。

## 调度策略

1. [队列感知回收](lab/waiting_policy.py)：优先回收没有请求排队的会话尾部空闲 KV 块，不额外锁页。
2. [前缀命中排序](lab/p11_probe.py#L224)：在 32 项候选窗口内优先调度命中前缀更长的请求。
3. [动态准入](lab/cohort_lane.py#L34)：已有请求运行、候选零命中，且运行中请求与候选的输入长度之和超过可用 KV token 容量的 65% 时，暂缓本步准入。该阈值衡量输入规模，不是预留 35% 显存。

**名称对照**：DROOM 在原始实验中称为 Q-Room。仓库地址保留 `QRoom`，代码、冻结协议和数据表保留实验标签 `q-room`，便于核对 [P21 主实验](docs/P21.md)。

## 实测结果

单卡 RTX 5880 Ada 48 GB，Qwen3-4B BF16。根据 [GitHub Copilot 公开轨迹](docs/DATA.md)的请求长度和推算间隔，用合成 token 做 HTTP 流式闭环回放。两批各 36 个不同任务，每批在 3 秒内发起首轮，正反序各测一次。各组次等权，只统计 H1、H2、I1、I2，不计暖机和 14 人补充组。

| 同一 16 槽引擎 | 回访平均 TTFT | 每次回访历史重算 | 平均任务 JCT |
| --- | ---: | ---: | ---: |
| 16 路上限 `q-depth` | 15.08 s | 5,537 token | 149.41 s |
| 固定 6 路 `q-fixed` | 2.25 s | 214 token | 106.08 s |
| DROOM `q-room` | **0.99 s** | **23 token** | **103.79 s** |

三组只改变准入策略。回访指非首轮请求；完整任务耗时（JCT）从首次提交算到末轮完成，包含轮间间隔。相对开发集选出的固定 6 路，平均 JCT 降低 **2.16%**。四个组次中两个达到速度门槛，均未通过速度与严格公平联合判据。该结果不代表线上普遍收益，也不改变 vLLM 默认策略。

[冻结协议](lab/P21-plan.md) · [逐组结果](lab/runs/p21-report/summary.csv) · [验收判据](lab/runs/p21-report/checks.csv) · [个体退化分析](docs/P21-followup.md)

![两批任务正反序回放的未完成任务数](lab/runs/p21-report/comparison.png)

## 离线复算

在仓库根目录使用 Python 3.13。安装依赖后不需要 GPU、权重、vLLM 或联网。

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify.py
```

[verify.py](verify.py) 校验 [20 项冻结文件](lab/P21-freeze.sha256)，在临时目录重建 P18、P20、P21 的 17 张 CSV 并逐字节比对，再打印上表。核查涉及 69 个策略实例、6,192 次调用，包含暖机和重复，不是独立任务数。

[环境与测试](docs/ENVIRONMENT.md) · [分步复算与重新采集](docs/P21-reproduce.md) · [输入来源和署名](docs/DATA.md) · [实验数据索引](lab/runs/README.md)

## 从代码到实验

| 问题 | 实现 | 实验 |
| --- | --- | --- |
| 何时保护队中请求的空闲 KV？ | [Q-LRU](lab/waiting_policy.py) | [P12 回收](docs/P12.md)、[P13 失页与排队](docs/P13.md) |
| 哪条链应先运行？ | [回访排序](lab/return_lane.py)、[跨轮补偿](lab/agent_lane.py) | [P14](docs/P14.md)、[P15](docs/P15.md)、[P16](docs/P16.md)、[P17](docs/P17.md) |
| 并发、容量和预测分别影响什么？ | [资源探针](lab/cohort_diag.py)、[CPU 模拟](lab/cohort_sim.py) | [P18 压力扫描](docs/P18.md)、[P19 信息量消融](docs/P19.md) |
| 何时暂缓冷请求？ | [准入条件](lab/cohort_lane.py#L34)、[调度器接入](lab/p11_probe.py) | [P20 开发集消融](docs/P20.md) |
| 留出组能否复现？ | [实验矩阵](lab/room_probe.py)、[配对统计](lab/room_report.py)、[工作量核查](lab/cohort_audit.py) | [P21 实机报告](docs/P21.md)、[CPU 规模对照](lab/runs/p21-confirm/summary.csv) |

保留 `lab/` 内的模块名、运行标签和冻结清单。历史报告中的命令除特别说明外均从 `lab/` 执行。P11 前期实验只带入必要的依赖、输入和方法说明。
