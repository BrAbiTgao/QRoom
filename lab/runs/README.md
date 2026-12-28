# DROOM 实验索引

主策略在原始报告中称为 Q-Room，运行标签为 `q-room`。

先看 [P21 主实验](../../docs/P21.md)。以下从留出结果回溯到早期对照。不同目录可能含同一批任务的暖机、反序、消融、模拟和多次汇总，不能把所有请求相加当成独立样本。

实机目录中的 `complete` 是完成标志，`config.json` 给出运行参数，`engine.jsonl` 为引擎快照。组内 `.jsonl` 是客户端记录，`.json` 为该组快照。这里不包含终端启动日志、原始文本、模型文件或运行环境。

[P21](../../docs/P21.md)：[实机汇总](p21-report/summary.csv)、[正反序验收](p21-report/checks.csv)、[逐任务](p21-report/sessions.csv)、[完成曲线](p21-report/comparison.png)、[插队来源](p21-report/origin.csv)、[跨引擎输入及 GPU 核查](p21-report/audit.csv)、[留出日多规模模拟](p21-confirm/summary.csv)。p21-hold 实机含旧 G0 整批预热、H/I 各 36 人和 J 14 人，三组不重叠。p21-relief 为观察结果后回到旧开发日的模拟，不纳入验收。

[P20](../../docs/P20.md)：[准入消融](p20-report/summary.csv)、[冻结对手前的反序对照](p20-report/checks.csv)、[实机排序](p20-ranking-report/summary.csv)、[个体代价](p20-ranking-report/sessions.csv)。p20-g 与 p20-ranking 均使用开发 G，模拟分别见 [p20-choices](p20-choices/summary.csv)、[p20-screen](p20-screen/summary.csv) 和 [p20-origin](p20-origin/summary.csv)。

[P19](../../docs/P19.md)：[新日期来源及校验](p19-input/partitions.csv)、[预测研究](../../docs/P19-prediction.md)、[信息量消融](p19-choices/summary.csv)、[候选窗口](p19-choices/opportunities.csv)。06-02 用于开发，06-04 仅在冻结后评测。

[P18](../../docs/P18.md)：[同策略对照](p18-aa/noise.csv)、[实机压力扫描](p18-report/summary.csv)、[图](p18-report/pressure.png)、[资源模拟](p18-sensitivity/summary.csv)、[工作集留量](p18-gate/summary.csv)。p18-g4/g8/g16/g32 是四臂实机，p18-g6、p18-b4096、p18-v12 为单臂探针。p18-screen 是早期模拟，已由 p18-sensitivity 取代。整轮[复算指南](../../docs/P21-reproduce.md)。

[P17](../../docs/P17.md)：[GPU 验收](p17-report/checks.csv)、[会话损益](p17-report/sessions.csv)、[逐请求](p17-report/requests.csv)、[准入决策](p17-report/decisions.csv)、[同序耗时](p17-report/common_prefix.csv)、[结果图](p17-report/comparison.png)。p17-discover 为 C/D 开发日诊断，p17-test 与 p17-repeat 为 E/F 留出日首测与反序复测。另存[新轨迹清单和校验值](p17-input/partitions.csv)、[开发日基线模拟](p17-discover-cpu.csv)、[开发日设计筛选](p17-dev-cpu.csv)、[双日 CPU 消融及敏感性](p17-screen/summary.csv)、[开发日容量与限额对照](p17-controls.csv)。模拟不计入 GPU 样本。

[P16](../../docs/P16.md)：[受压强基线配对](p16-report/checks.csv)、[全指标](p16-report/summary.csv)、[逐会话](p16-report/sessions.csv)、[逐请求](p16-report/requests.csv)、[Q-Set 和 Q-Bound 决策核对](p16-report/decisions.csv)、[当前分轮](p16-report/groups.csv)、[P15 分轮归因](p16-report/previous.csv)、[实测图](p16-report/comparison.png)。相对变化以同组内置最长命中排序 + Q-LRU 为分母。p16-r1 为四策略首测，p16-r2 为 Q-Depth 与 Q-Set 的反序复测；[CPU 小试](p16-screen.csv) 不混入上述统计。

[P15](../../docs/P15.md)：[受压验收](p15-report/checks.csv)、[全策略计时](p15-report/summary.csv)、[逐会话](p15-report/sessions.csv)、[逐请求准入与失页](p15-report/requests.csv)、[反序一致性](p15-report/consistency.csv)、[会话完成时间图](p15-report/jct.png)。p15-a1 / a2 和 p15-b1 / b2 是两个 Copilot 分区的 8,191 页配对重启；p15-a3 和 p15-b3 是同轨迹 14,335 页容量对照，不计作额外重复。各目录 calls.csv 是来源和重建计划，子目录的策略 .jsonl 是流式客户端记录，.json 是引擎快照。

[P14](../../docs/P14.md)：[逐组实测汇总](p14-complete.csv)、[对同组 Q-LRU + FCFS 的变化](p14-pairs.csv)、[分轮均值图](p14-ttft.png)。按执行次序为[首发错开](p14-arrival/summary.csv)、[8 次版](p14-pilot/summary.csv)、[穿插版](p14-pace/summary.csv)、[反序、受压、错开负控](p14-check/summary.csv)，各目录的子目录内保留同名策略 .jsonl 客户端记录和 .json 引擎快照。逐组汇总从快照重算，另含会话重叠和首轮积压，原阶段表不重复计数。[串行筛选](p14-screen.csv)、[多槽筛选](p14-step-pace.csv) 是 CPU 近似模型，p14-steps.csv 是增加连续前移参数前的中间表。

[P13](../../docs/P13.md)：[服务日志重新分组](p13-backlog.csv)、[条件匹配比例](p13-cadence.csv)、[64 会话开发回放](p13-dev.csv)、[配对得失与离线对照](p13-paired.csv)。p13-service 和 p13-headroom 为新增字段前的中间表，不独立计数。开发未过门，不应有扩展验证结果。

| 路径 | 用途 |
|---|---|
| [p12-summary.csv](p12-summary.csv) | [P12](../../docs/P12.md) 配对中位变化，原表为 [SWE](p12-swe.csv)、[混合](p12-mixed.csv)、[宽等待](p12-wide.csv)、[长尾](p12-long.csv)；[开发](p12-dev.csv) 不入表。[C 追加](p12-robust.csv) 单独比较。仿真 `queued_pages` 以页计 |
| [p12-audit.csv](p12-audit.csv) | 真实 V1 物理池核对及[压力复查](p12-pressure-audit.csv)，每个策略按请求序逐次验命中页数，非 GPU 时延 |
| [p12-pilot/](p12-pilot/summary.csv) | 20 槽短服务，另有[反序与 16 槽负控](p12-confirm/summary.csv)；服务 `queued` 为排队丢失 token 总量。[固定时间诊断](p12-locked.csv) 的 source 为原服务日程，arm 为在该日程上重放的策略，实测列重复，不能累加 |
| [prefix-input/](prefix-input/) | [P11d 数据来源和授权](../../docs/DATA.md)：FreeInference 前三周训练、隔一周、两周留出。相对毫秒、输入页数、各类最长匹配、等待标签，负值表示未观察到。没有真实块 ID，重建需下载原表 |
| [copilot-input/](copilot-input/) | [P11c 数据来源与授权](../../docs/DATA.md)。6 月 1 日训练、7 日留出。相对时间、未缩放长度、模型是否变化、轮序；分区内会话编号从零开始 |
