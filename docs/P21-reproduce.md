# P18–P21 | 实验复算

在仓库根目录执行 `python verify.py` 即可重建、比对 17 张 CSV。以下是分步版本，使用 Bash，从 `lab/` 目录执行。先按[环境说明](ENVIRONMENT.md)安装离线依赖。归档复算不需要 vLLM、模型或 GPU。各输出目录应不存在。输入来源、快照哈希和筛选规则见 [P18](P18-plan.md)、[P19](P19.md) 与 [cohort_data.py](../lab/cohort_data.py)。

## 只用 CPU 重算 GPU 观测

```bash
V="${VLLM_ENV:-../.venv}/bin/python"
D=$(mktemp -d)
cpu() { CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$V" -B "$@"; }
cpu -m unittest discover -s tests
G=(runs/p18-g{4,8,16,32,6} runs/p18-b4096 runs/p18-v12)
cpu cohort_report.py "$D/p18" "${G[@]}"
cpu room_report.py development runs/p20-g "$D/p20"
cpu room_report.py ranking runs/p20-ranking "$D/p20-ranking"
cpu room_report.py hold runs/p21-hold "$D/p21"
cpu cohort_audit.py "$D/audit.csv" runs/p18-aa "${G[@]}" runs/p20-g runs/p20-ranking runs/p21-hold
cpu cohort_origin.py "$D/origin.csv" "$D/p18" "$D/p20" "$D/p20-ranking" "$D/p21"
sha256sum -c P21-freeze.sha256
```

- [cohort_report.py](../lab/cohort_report.py) 逐臂读引擎快照和客户端响应，验证配置、输入增量和间隔、命中与 Q-LRU 账、抢占恢复、累计被超次数、JCT 面积。P18 单臂中的 mean_pct 等相对指标为与自己比较的占位零值，跨并发需看绝对数。lost 为每回访均值，preempt_recompute 另计总数。首次准入前排队为 queue_s，加暂停等待为 total_queue_s；暂停时间已在首 token 前或首 token 后的耗时内，不重复加到 JCT。
- [room_report.py](../lab/room_report.py) 的 summary 含 warmup 列。首批 G0 只用于暖机。checks 为同 case 逐任务对照，数值变化为 100 ×（策略 / 对照 − 1）；负值是改善。speed 同时要求均值至少降 3%、多数任务获益、最大 JCT 不增超 5%；fair 同时要求每人累计被超 ≤12、最大累计等待不增、无人慢超 25%。不能以均值替代任一条件。重跑同一批不视为新增独立任务。
- [cohort_verify.py](../lab/cohort_verify.py) 回算已记录的门控与成功排序，私有串行前缀需满足准入命中 ≤ 排序可见命中 ≤ 入队命中。held 表示暂缓的步数，不是受益请求数；cold_hold_with_warm 是停止扫描时有其他在队请求最终仍命中的步数，不能推断当时一定能放入。rank_checks 不包括未获准的尝试。
- [cohort_audit.py](../lab/cohort_audit.py) 不跨不同样本做配对。对同组每次重启独立核对计划延迟、prompt 与输出长度和 token 哈希；核对每个实例所有权轮询。G6、预算、扩容及以后新增墙钟与单调时钟校准，能对准约 3 秒一次的 GPU 样本，早期文件缺校准的一律留空。GPU 利用率不能直接衡量是否有利于任务完成。
- [cohort_origin.py](../lab/cohort_origin.py) 统计所有入队和首次准入顺序颠倒的请求对。对每一对用双方任务的第一轮入队序号区分：超车者来自先开始的 Agent 记 earlier_pairs，来自后开始的 Agent 记 later_pairs；同一个回访同时越过三条请求会记三对。peak_later 限于后者，不能代替全任务 peak_session。
- 作图用安装 Matplotlib 和 Noto Sans CJK JP 的解释器，执行 `python plot_cohort.py "$D/p18" "$D/pressure.png"`。曲线图使用 sessions.csv，时间起点为首次实际提交。绘图依赖与推理环境隔离。

```bash
python plot_cohort.py "$D/p21" "$D/comparison.png" --cases H1 H2 I1 I2 --arms q-depth q-fixed q-room
```

主表聚合只取 H1、H2、I1、I2，按每臂的四个 mean_s 等权平均，对均值取比值，不是把四个相对百分数再平均。两次均获益按 (group, sid) 对同人、两次不同顺序分别与同 case 的对手比。J1、J2 按同法单列。独立日期只有一天。

## CPU 诊断

```bash
cpu cohort_sensitivity.py "$D/sensitivity"
cpu cohort_gate_study.py "$D/gate"
cpu cohort_choices.py "$D/choices"
cpu cohort_counterfactuals.py "$D/counterfactuals"
cpu room_screen.py "$D/screen"
cpu cohort_confirm.py tune q-fixed "$D/tune"
cpu cohort_confirm.py hold q-fixed "$D/confirm"
```

输出分别对照 runs/p18-sensitivity、p18-gate、p19-choices、p20-choices、p20-screen、p20-origin 和 p21-confirm。早期 runs/p18-screen 已被替代，不纳入结论。更多独立复算见 [时间戳](P18-timestamps.md)、[预测](P19-prediction.md) 和 [模拟器](P18-simulator.md)。仅解释负载机制，不把模拟结果与实机混算。特别注意：模拟分解的 first_wait_s、later_wait_s 和派生的冷、回访等待差值包含暂停后的等待，resume_wait_diff_s 已在其中，不可再相加；GPU 中对应的两段初次排队和恢复等待是分列的。两种口径计算最大累计排队时均包含暂停等待。

## 重新采集

先按[实机环境](ENVIRONMENT.md)指定 `VLLM_ENV`、`MODEL`，再设置 `V="$VLLM_ENV/bin/python"`。下列命令会运行真实推理，离线复算不执行这一节。

需要空闲独占 48 GB 级 GPU 和空闲端口。先手工检查资源，替换下面的设备号和端口；采集器还会拒绝被占用的卡、活动期间轮询 GPU 进程。每个 tag 只能使用一次，异常时保留原目录，换新 tag 重跑整个进程，不拼接。GPU 任务逐个执行，不要并行。以下为新标签示例，复算时须替换输入目录。

```bash
gpu() { GPU=2 PORT=18182 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$V" -B "$@"; }
gpu noise_probe.py new-aa
gpu cohort_probe.py new-g4 4
gpu cohort_probe.py new-g8 8
gpu cohort_probe.py new-g16 16
gpu cohort_probe.py new-g32 32
gpu cohort_probe.py new-g6 6 --mode depth
gpu cohort_probe.py new-b4096 16 --mode depth --budget 4096
gpu cohort_probe.py new-v12 16 --mode depth --blocks 12287
gpu room_probe.py new-dev development
gpu room_probe.py new-rank ranking
gpu room_probe.py new-hold hold
```

首发偏移固定，下一次调用的到达依赖该策略下的实际完成时刻，重采不保证获得相同顺序和秒数。应比较同一批次的不同策略，并报告顺序与偏差，不能把重采字节相同当作验收条件。
