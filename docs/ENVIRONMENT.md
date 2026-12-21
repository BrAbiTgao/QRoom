# 环境与测试

## CPU 复算

按[根目录说明](../README.md)安装 Python 3.13 和 [requirements.txt](../requirements.txt) 中的依赖。运行单元测试：

```bash
cd lab
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ../.venv/bin/python -B -m unittest discover -s tests
```

不装 vLLM 时只跳过 `test_blockpool`，它直接调用 vLLM V1 的物理块池。使用下述实机环境的解释器可运行全部测试，仍无需启用 GPU。P12 的 `waiting_audit.py` 也依赖 vLLM。图已归档；重新绘图时另需 Matplotlib 和 Noto Sans CJK JP 字体。

## GPU 重新采集

这一步不属于离线复算。原实验使用 Linux、Python 3.13.13、PyTorch 2.14.0+cu132、Transformers 5.27.1、NCCL 2.30.7 和 [vLLM d7725f2bfc35](https://github.com/vllm-project/vllm/tree/d7725f2bfc35ef8f1eecd985dcfbe82d2f68735c)。原工作区另有 MoE 相关改动，未打入本仓库，实验模型为稠密模型。调度器使用内部 API，不保证跨版本兼容。

准备独立的 vLLM 环境和本地 Qwen3-4B 权重，不要把权重放进仓库。先确认物理卡和本机端口空闲，再从 `lab/` 执行。以下路径、卡号、端口和新标签需按机器替换：

```bash
export VLLM_ENV=/absolute/path/to/vllm-venv
export MODEL=/absolute/path/to/Qwen3-4B
export GPU=0 PORT=18182 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V="$VLLM_ENV/bin/python"
"$V" -B room_probe.py new-hold hold
"$V" -B room_report.py hold runs/new-hold "$(mktemp -d)/report"
```

[serve.sh](../lab/serve.sh) 使用 Python 3.13 环境中的 CUDA 13 和 NCCL 路径，依赖 `nvidia-smi`，只监听本机。需要独占 48 GB 级 GPU，启动前可用显存需至少 40 GiB。各次运行必须串行，每次换新标签，不能拼接中断实验。新运行默认被 Git 忽略。标签、卡号与端口不会影响归档复算。

P21 使用 16 槽、8,191 个可用页、每页 16 token、单步预算 2,048 token、32 项排序窗口。重采会受实际完成时刻、温度和负载影响，不要求与归档字节相同。完整矩阵见[分步复算](P21-reproduce.md)。

## 整理范围

冻结清单中的策略、驱动及协议保留原始字节。其余调整限于整理：报告链接改为仓库相对路径，测试移到 `lab/tests/`，物理池测试按安装环境启用，启动脚本改用仓库虚拟环境或显式路径，并移除 P22 的启动分支。未打包原始下载文件、用户文本、服务启动日志、权重或第三方源码树。
