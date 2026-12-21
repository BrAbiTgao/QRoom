# 数据来源与处理

复算使用仓库中的去标识化结构表、合成负载的客户端记录和引擎快照。无需访问原始发布包。这里的回放、调度策略和结果均为本项目实验，不是数据发布方的评测。

## Copilot 调用轨迹

Azure [GitHub Copilot Coding Agent 2026](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md)，CC BY。Banruo Liu、Haoran Qiu、Íñigo Goiri、Rodrigo Fonseca、Ricardo Bianchini、Esha Choukse，[Agentic Coding in the Wild](https://arxiv.org/abs/2608.00101)。

仅保留分区内顺序号、相对时间、调用时长、输入输出长度、同模型标记和轮序。实际回放用合成 token，控制输出长度和内容；没有原用户文本、源会话 ID、工具参数或线上 KV 命中记录。

| 分区 | 用途 | 提取逻辑 |
| --- | --- | --- |
| [06-01、06-07](../lab/runs/copilot-input/partitions.csv) | P15、P16 的 A/B 组 | [copilot_prepare.py](../lab/copilot_prepare.py) |
| [06-03、06-05](../lab/runs/p17-input/partitions.csv) | P17 及后续开发 | [agent_prepare.py](../lab/agent_prepare.py) |
| [06-02、06-04](../lab/runs/p19-input/partitions.csv) | 开发和 P21 留出 | [cohort_data.py](../lab/cohort_data.py) |

P21 主实验只从 06-04 按预定顺序取两批不重叠的 36 个任务，每批以两种策略顺序回放。首发压至 3 秒，后续调用由上轮完成触发。间隔是推算值，见[时间戳敏感性](P18-timestamps.md)和[筛选协议](../lab/P21-plan.md)。

## 前期对照

- P13 的 [FreeInference 派生表](../lab/runs/prefix-input/)来自 [FreeInference Agentic Trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace)，William Nixon、Muxin Tian、Yunjia Zheng、Haryadi S. Gunawi、Juncheng Yang，[From Requests to Sessions](https://arxiv.org/abs/2612.11778)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[提取器](../lab/prefix_prepare.py)将输入块匹配转换为页数、相对时间与等待标签，不保留原始块 ID。
- P12 的 [generalization.csv](../lab/generalization.csv) 来自 Zhao 等的 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)（ODC-By）和 [Inferact SWE-bench Pro](https://huggingface.co/datasets/Inferact/codex_swebenchpro_traces)。[提取器](../lab/prepare_generalization.py)使用 Qwen3 tokenizer 计算长度，排除前期 `lengths.csv`、`holdout.csv` 中已用的 SWE 轨迹。只保留数值特征，不含原对话。由原文件重建时另需 DuckDB、tokenizers；FreeInference 的原始 Parquet 提取另需 PyArrow。

P11 系列是前期实验的编号，未作为 Q-Room 留出结果。早期回收、CPU 模拟和 P21 单卡实测各有自己的对照，不能合并计算收益。
