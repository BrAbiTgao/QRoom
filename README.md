# Q-Room | 多轮 Agent 推理的 KV 感知准入调度

一次回访可能命中全部历史 KV，却仍要等前面的长输入处理完。Q-Room 在 vLLM V1 的最长前缀命中排序和 Q-LRU 回收之上，增加一次准入判断：**已有请求运行、候选零命中，且运行中的输入长度与候选输入长度之和超过可用 KV token 容量的 65% 时，暂缓本步准入。** 这是输入量门槛，不是预留 35% 显存。引擎空闲时不拦截。

项目二的工程名 DROOM 对应 [P21](docs/P21.md) 的 `q-room`。本仓库收录 P12 至 P21 的策略、实验驱动、模拟器、测试、归档记录和报告。不含 P22 起的独立研究，也没有替换 vLLM 的默认策略。

## 先看结果

单卡 RTX 5880 Ada 48 GB，Qwen3-4B BF16，vLLM HTTP 流式闭环回放。两批各 36 个不同任务，每批正反序各一次。各组次等权，只统计 H1、H2、I1、I2，不计暖机和 14 人补充组。

| 同一 16 槽引擎 | 回访平均 TTFT | 每次回访历史重算 | 平均任务 JCT |
| --- | ---: | ---: | ---: |
| 16 路上限 `q-depth` | 15.08 s | 5,537 token | 149.41 s |
| 固定 6 路 `q-fixed` | 2.25 s | 214 token | 106.08 s |
| Q-Room `q-room` | **0.99 s** | **23 token** | **103.79 s** |

相对开发集选出的固定 6 路，回访平均首 token 时间降低 **56.1%**，而完整任务平均耗时仅降低 **2.16%**。四个组次中两个达到速度门槛，均未通过速度与严格公平联合判据。回放保留调用长度与推算的间隔，使用合成 token，不代表线上普遍收益。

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
