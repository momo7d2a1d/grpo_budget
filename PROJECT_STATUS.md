# 项目二进度记录

## V3.0 第一阶段　训练与判题工程验证

**本地 189 项测试通过，Docker 自检通过。** 本阶段没有支付 GPU 费用、运行 2B 模型、改变题池或评测 257 题测试集。后续训练使用新运行编号，旧日志可以复算，旧格式检查点不能用新训练器续跑。

| 检查项 | 实测结果 |
|---|---|
| 训练器与恢复 | 六种策略均完成 CPU 连续运行和中断续跑对照，最终训练参数校验值一致。首批无信号时跳过一次，继续采样直至满足真实更新目标。 |
| 故障与预算 | 模拟提交前中断，未提交的 16 份回答计入实际成本，重启后没有重复样本或更新。模拟累计 20 秒预算，首段用 16 秒，恢复后再生成 4 份即停。 |
| 真实库集成 | 随机两层 Qwen3.5 共 169,028 参数，PEFT 命中 9 个文本投影，训练 1,000 个参数。CPU FP32 首次有效更新前最大概率比偏差约 2.38e-7。连续两次更新、暂停后续跑和重新加载适配器得到相同参数校验值。此处用合成奖励验证计算路径。 |
| 隔离判题 | 本机 Linux 容器通过五项自检。额外核对正确、错误、执行超时、语法异常。无隔离条件时训练和评测会在加载模型前停止。 |
| 历史复算 | 重新运行 seed 17 的六组汇总，已评时间点仍为 21/42，无一达到 60%。 |

### 复核方法

在独立 Python 环境中使用 `python -m pip install -e ".[integration]"`，再执行 `python -m pytest -q -rs`。本次验证使用 Python 3.13.9、torch 2.8.0+cpu、Transformers 5.3.0、PEFT 0.18.1 和 Accelerate 1.13.0。最小开发环境缺少训练组件时，训练相关测试会标为跳过。Docker 工作机另运行 `python -m budget judge --self-test --backend isolated`。

- [训练参数、输出和恢复命令](README.md#v30-第一阶段的训练协议)
- [采样与参数更新](src/budget/trainer.py)、[恢复与开销账本](src/budget/run_store.py)、[隔离执行](src/budget/sandbox.py)
- [故障注入与六组恢复测试](tests/test_training_run.py)、[微型 Qwen 集成测试](tests/test_qwen_cpu.py)

### 下一阶段

先核实拟使用的 GPU 工作机能否运行断网、只读、降权的 Docker 容器。旧云端使用受限子进程，无法保证满足本轮要求。自行配置新协议时不要从旧目录恢复，也不要用运行名指定学习率。用 `--learning-rate` 显式覆盖参数，并核对 `config.json`。

第二阶段优先检查 E1 的可学习性。在有预算的前提下，按真实更新次数留存 0、10、20 次更新的观测记录，比较同题通过率、验证成绩、参数变化和实际开销。第三阶段再验证首轮训练兼顾估计难度的策略。本次没有改动 E3–E6 首轮只建立历史的规则。

## 历史实验记录　旧协议 seed 17

以下内容对应提交 `9d17e50`，用于追溯旧实验。原试训为 20 个采样步、19 次参数更新。原报告提出的训练量与选题难度解释仍待对照验证。

### 已做

- M1–M4：骨架 / 数据 / A·B 纯函数策略 / 模拟闭环（全部离线测试）。
- 阶段 1：Qwen3.5-2B 接入、10 题与 100 题预实验（pilot100：39.5% 通过、参考解 100/100、扩量门槛通过）。
- 阶段 2：单卡 GRPO 训练器（LoRA 114 层 / 3,691,008 参数 / 裁剪损失 / 无信号跳过 / 检查点恢复 / 云端受限子进程判题 / 关闭 hub kernels）。
- 阶段 3：E0–E6 六臂 × 90 分钟同卡时实验（seed 17，4080S）+ 时间点验证集评测 + `report` 汇总命令；修复「时间点必须落在已存检查点」的 bug（`5e3622b`）。
- 阶段 4：本报告 `REPORT.md`、三张曲线（`docs/figs/`）、`scripts/make_curves.py`、`scripts/diag_seed17.py`、`PROJECT_STATUS.md`；README 勾选阶段 4。

### 核心结果（seed 17，T=90 分钟）

- 六个臂所有已评时间点验证集通过率 **21/42 = 50.0%**，与 E0 持平；60% 阈值全部未达标。
- E3–E6 首轮历史 476 份 / 42.4%（共享起点）；E2 无信号跳过 12 次（E1 仅 1 次）；E5/E6 的 B 追加 7/9 次；E6 生成 token 最多 86,643。
- 原报告的假设：① 训练量不足（75 步×lr=1e-6 只改 2–5/42 题输出，先验校准不随时间改善）；② A 的选题杠杆小（52.9% 的题分数为 0，A 选中题先验分数 0.21 vs 均匀 0.17）。
- lr 试点：lr=1e-5（45 步）→ 22/42 ×2 点（+1 题 589）；lr=5e-5（41 步）→ 23/42 峰值后回 21/42，输出文本变化 10→25/42，出现 2 题由对变错（556、585）。

### 未做

- 种子 29/43（另外 12 次训练，约 18 GPU·h）；测试集 257 题一次性评测（配置未锁定，未做）。
- E7 消融（历史窗口 / 探索率 / 题组权重）、E8 外部题集测试。
- 日志缺口：`select_reason` / `append_reason` 未逐样本落盘（只有 `append_count`）；诊断里用历史重建近似。

### 证据位置

- 本机 `runs/real/e{1..6}-s17/`（config/manifest/steps/samples/train_summary）；`runs/real/e1-lr{1e5,5e5}-s17-pilot/`；`runs/real/logs_seed17/`；`runs/eval/*`（含 `seed17_report.json`）。这些目录不入库（.gitignore）。
- 云端数据盘 `/root/autodl-tmp/grpo_budget/`：全部同上 + `checkpoints/step-*/`（adapter/optimizer/rng/state）与原始生成。
- 报告与图：`REPORT.md`、`docs/figs/fig1_val_vs_gpu_hours.png`、`fig2_val_vs_tokens.png`、`fig3_mixed_vs_step.png`。

### 费用 / 资源（实测）

- 六臂训练按各自清单求和约 9.06 GPU·h + 计划内评测约 0.3 h（4080S）+ e4-smoke 0.59 h + 试点 1（3090）0.80 h + 试点 2（4080S）0.82 h ≈ **11.6 GPU·h**（金额未计，按平台单价自算）。
- 说明：本报告只记 GPU·h；租赁/开关机/挂机耗时未计入。

### 旧结果复算

```bash
python -m budget report --run-ids e1-s17,e2-s17,e3-s17,e4-s17,e5-s17,e6-s17 --time-budget-minutes 90 --threshold 0.6 --baseline e1-s17
python scripts/diag_seed17.py
```
