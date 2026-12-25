# PROJECT_STATUS（阶段 4 交接）

> 更新时间：2026-12-25（白天）
> 项目：grpo_budget — 单卡 GRPO 自适应采样与训练效率优化（Qwen3.5-2B / MBPP sanitized）
> 仓库：https://github.com/momo7d2a1d/grpo_budget

## 已做

- M1–M4：骨架 / 数据 / A·B 纯函数策略 / 模拟闭环（全部离线测试）。
- 阶段 1：Qwen3.5-2B 接入、10 题与 100 题预实验（pilot100：39.5% 通过、参考解 100/100、扩量门槛通过）。
- 阶段 2：单卡 GRPO 训练器（LoRA 114 层 / 3,691,008 参数 / 裁剪损失 / 无信号跳过 / 检查点恢复 / 云端受限子进程判题 / 关闭 hub kernels）。
- 阶段 3：E0–E6 六臂 × 90 分钟同卡时实验（seed 17，4080S）+ 时间点验证集评测 + `report` 汇总命令；修复「时间点必须落在已存检查点」的 bug（`5e3622b`）。
- 阶段 4：本报告 `REPORT.md`、三张曲线（`docs/figs/`）、`scripts/make_curves.py`、`scripts/diag_seed17.py`、`PROJECT_STATUS.md`；README 勾选阶段 4。

## 核心结果（seed 17，T=90 分钟）

- 六个臂所有已评时间点验证集通过率 **21/42 = 50.0%**，与 E0 持平；60% 阈值全部未达标。
- E3–E6 首轮历史 476 份 / 42.4%（共享起点）；E2 无信号跳过 12 次（E1 仅 1 次）；E5/E6 的 B 追加 7/9 次；E6 生成 token 最多 86,643。
- 归因：① 训练量不足（75 步×lr=1e-6 只改 2–5/42 题输出，先验校准不随时间改善）；② A 的选题杠杆小（52.9% 的题分数为 0，A 选中题先验分数 0.21 vs 均匀 0.17）。
- lr 试点：lr=1e-5（45 步）→ 22/42 ×2 点（+1 题 589）；lr=5e-5（41 步）→ 23/42 峰值后回 21/42，输出文本变化 10→25/42，出现 2 题由对变错（556、585）。

## 未做

- 种子 29/43（另外 12 次训练，约 18 GPU·h）；测试集 257 题一次性评测（配置未锁定，未做）。
- E7 消融（历史窗口 / 探索率 / 题组权重）、E8 外部题集测试。
- 日志缺口：`select_reason` / `append_reason` 未逐样本落盘（只有 `append_count`）；诊断里用历史重建近似。

## 证据位置

- 本机 `runs/real/e{1..6}-s17/`（config/manifest/steps/samples/train_summary）；`runs/real/e1-lr{1e5,5e5}-s17-pilot/`；`runs/real/logs_seed17/`；`runs/eval/*`（含 `seed17_report.json`）。这些目录不入库（.gitignore）。
- 云端数据盘 `/root/autodl-tmp/grpo_budget/`：全部同上 + `checkpoints/step-*/`（adapter/optimizer/rng/state）与原始生成。
- 报告与图：`REPORT.md`、`docs/figs/fig1_val_vs_gpu_hours.png`、`fig2_val_vs_tokens.png`、`fig3_mixed_vs_step.png`。

## 费用 / 资源（实测）

- 六臂训练 9.07 GPU·h + 计划内评测约 0.3 h（4080S）+ e4-smoke 0.59 h + 试点 1（3090）0.80 h + 试点 2（4080S）0.82 h ≈ **11.6 GPU·h**（金额未计，按平台单价自算）。
- 说明：本报告只记 GPU·h；租赁/开关机/挂机耗时未计入。

## 阻塞点

- 无硬阻塞。结论受限于「训练量不足 + 题池难度双峰 + 验证集只有 42 题」。

## 下一条可执行命令

```bash
# 本机复算 / 重画：
python -m pytest -q
python -m budget report --run-ids e1-s17,e2-s17,e3-s17,e4-s17,e5-s17,e6-s17 --time-budget-minutes 90 --threshold 0.6 --baseline e1-s17
python scripts/make_curves.py
python scripts/diag_seed17.py

# 云端（重新开机后；token 会变，从控制台 JupyterLab 链接拿）：
cd /root/autodl-tmp/grpo_budget && PYTHONPATH=src python -m budget train --arm E1 --seed 17 --updates 200 --run-id e1-lr2e5-s17-pilot --model-dir /root/autodl-tmp/models/Qwen3.5-2B --time-budget-minutes 90 --max-blocks 400
```
