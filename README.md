# GPU Monitor

一个面向 Linux + NVIDIA GPU 服务器的自动监控与占用脚本。

## 当前核心功能

- 每 `5` 秒检测一次所有 GPU 的利用率和显存占用。
- 当所有 GPU 都空闲时，在最后一张 GPU 上启动占用程序。
- 占用程序默认面向 `NVIDIA H200` 调优，并基于实时 `nvidia-smi` 反馈闭环逼近 `80%` 的 GPU 算力占用。
- 自动停止占用程序需要同时满足两个条件：检测到其他进程正在使用 GPU，且目标 GPU 的实时利用率达到 `90%` 阈值。
- 支持禁用时间段，在指定时段内不会启动占用程序。
- 每天自动汇总日志，生成 GPU 使用时长和占比报告。

## 重要说明

- 监控脚本依赖 `nvidia-smi`、`conda` 和带 CUDA 的 `PyTorch`。
- “检测到其他程序使用 GPU” 主要基于 `nvidia-smi` 的 GPU 利用率和 compute process 列表。
- 对于短到小于采样间隔的瞬时负载，或者未出现在 compute process 列表中的特殊图形负载，仍然可能存在极短暂的判断窗口。
- H200 的 80% 占用是“闭环目标”，实际值会受驱动、功耗墙、矩阵尺寸和其他系统负载影响，脚本会持续按 `nvidia-smi` 反馈调节负载。
- 当前停机条件按你的要求是“与条件”，这意味着即使检测到其他程序使用 GPU，只要目标卡实时利用率还没到 `90%`，burner 仍会继续运行。

## 配置项

在 `gpu_monitor.sh` 顶部可以调整：

```bash
INTERVAL=5
CONDA_ENV_NAME="torch"
RESTRICTED_START_HOUR=18
RESTRICTED_END_HOUR=21
BURNER_TARGET_UTILIZATION=80
BURNER_POLL_SECONDS=2.0
BURNER_STOP_UTILIZATION_THRESHOLD=90
```

如果需要进一步调节 burner 行为，也可以通过环境变量覆盖：

```bash
GPU_BURNER_MATRIX_SIZE=6144
GPU_BURNER_STREAMS=2
GPU_BURNER_WARMUP_STEPS=4
GPU_BURNER_MAX_CYCLE_STEPS=16
GPU_BURNER_MAX_THROTTLE_SECONDS=1.5
```

## 使用方式

前台运行：

```bash
./gpu_monitor.sh
```

后台运行：

```bash
./gpu_monitor_nohup.sh
```

停止运行：

```bash
./stop_system.sh
```

手动启动 burner：

```bash
python gpu_burner.py <device_id> <pid_file_path>
```

## 日志文件

- `log/gpu_usage_YYYYMMDD.log`：每轮监控明细。
- `log/gpu_daily_summary.log`：每日统计报告。
- `log/gpu_burner.pid`：占用程序 PID。
- `log/gpu_burner.stdout.log`：占用程序标准输出和错误输出。
- `log/monitor_output.log`：后台运行时的主脚本输出。

## 安全与运行建议

- 建议以普通用户运行，不要使用 root。
- `conda` 环境里只安装运行所需依赖，避免把高权限工具混进同一个环境。
- 上线前先手动执行一次 `nvidia-smi` 和 `conda run -n <env> python -c "import torch; print(torch.cuda.is_available())"` 做环境确认。
- 如果是多租户服务器，建议再配合调度系统或权限策略，避免单纯依赖占用脚本作为资源管理手段。
