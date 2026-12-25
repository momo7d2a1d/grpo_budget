# grpo_budget

GRPO 自适应采样与训练效率优化。用 Qwen3.5-2B 在 MBPP 函数生成任务上做单卡实验，回答两个问题：

1. 同一张卡训练同样长的时间，模型能否多做对几道未见题？
2. 达到同一正确率时，能否少用 GPU 小时？

研究对象是两种采样策略：**A 选题**（按历史通过率优先练接近 50% 的题）与 **B 追加**（首题首批全错且上次有成功时，补原题四份）。实现依据为《项目二 GRPO 自适应采样 V2.0》计划文档 03–13 节。

## 环境

- Python >= 3.11（本机开发用 3.13；云端训练环境在阶段 1 固定版本）

```bash
python -m venv .venv
# Windows 激活：.venv\Scripts\activate    macOS/Linux 激活：source .venv/bin/activate
python -m pip install -e ".[dev]"
```

可选依赖组（按需安装；只装 `dev` 也能运行帮助命令与离线测试，不下载模型）：

| 组 | 内容 | 安装时机 |
|---|---|---|
| `dev` | pytest | 安装后即可 |
| `data` | pyarrow（缺 raw 文件时重新下载 parquet 用） | 需要重新下载数据时 |
| `train` | torch / transformers / peft / trl / accelerate | 阶段 2（需 GPU） |
| `judge` | 隔离判题依赖 | 阶段 1 落地后填写 |
| `plot` | matplotlib（三张曲线） | 阶段 4 画图时 |

## 命令

| 命令 | 说明 | 状态 |
|---|---|---|
| `python -m budget --help` | 子命令一览 | 可用 |
| `python -m pytest -q` | 离线测试 | 可用 |
| `python -m budget prepare --dataset mbpp --config sanitized --seed 1224` | 获取数据、划分去重、分离题面与判题 | 可用 |
| `python -m budget simulate --seed 1224 --blocks 2` | 模拟闭环：选题、补采、判题、记账 | 可用 |
| `python -m budget diagnose --run-id <id>` | 运行诊断（模拟运行 runs/sim 与预实验运行 runs/real） | 可用 |
| `python -m budget pilot --tasks 10 --dry-run` / `--execute --run-id pilot10` | 10 题预实验（`--execute` 需 GPU 与 `--model-dir`） | 可用 |
| `python -m budget judge --run-id pilot10 --backend isolated` | 批量判题（本机 Docker 一次性容器；`--self-test` 跑 last_nonnegative 自检） | 可用 |
| `python -m budget train --arm E1 --seed 17 --updates 20 --run-id smoke17` | 单卡 GRPO 训练（E1–E6 多臂；需 GPU 与 `--model-dir`） | 可用 |
| `python -m budget eval --split validation --model-dir <M> [--run-id <id> --step N]` | 基座/检查点评测（贪心、同模板、每题一次） | 可用 |
| `python -m budget report --run-ids e1-s17,... --time-budget-minutes 90` | 同卡时汇总：验证时间点成绩、达标用时、资源总账 | 可用 |
| `python scripts/make_curves.py` | 阶段 4：三张曲线（需 `pip install -e ".[plot]"`；读 runs/ 与 runs/eval/） | 可用 |
| `python scripts/diag_seed17.py` | 阶段 4：seed 17 离线诊断（先验校准 / 选题轨迹 / 配对比较） | 可用 |

未实现的子命令返回退出码 3 并提示所属里程碑（argparse 的参数错误是退出码 2）。

## 数据（data/）

`python -m budget prepare` 的产出。数据来自 MBPP sanitized：本机直连 huggingface.co 不通，走 ModelScope 同名官方镜像
`google-research-datasets/mbpp`；版本固定在 `configs/data.toml` 的 revision，下载时逐文件核对 sha256。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 版本/校验值/许可、条数、shuffle_seed、pipeline_check_ids（前 10）、diagnostic_ids（前 100）、各文件 sha256 |
| `prompts/{train,validation,test}.jsonl` | 仅 `task_id` + `prompt` + `signature`（写入前白名单强制校验） |
| `tests/{train,validation,test}.jsonl` | 仅 `task_id` + `code` + `test_imports` + `test_list` + `tests_version` |
| `exclusions.csv` | 每条被排除的题：`task_id,split,reason,detail` |
| `review.jsonl` | 复核清单：近似题对、同集合重复、待审（签名提取失败） |
| `raw/mbpp_sanitized_raw.json` | 原始 427 行 + 来源元数据（下载日期、parquet sha256） |

当前结果：原始 7/257/43/120 → 可用 train 119、validation 42、test 257；
排除 9 条（7 条示例 + 569、625 两条跨集合重复）；复核清单 10 条（8 对近似题 + 2 组同集合重复）。

## 模拟运行（runs/sim/）

不加载模型、不出网、不需要 GPU 的模拟闭环（mock 生成 + mock 判题 + A/B 策略 + 记账）：

```bash
python -m budget simulate --seed 1224 --blocks 2   # 默认写到 runs/sim/s1224-b2/
python -m budget diagnose --run-id s1224-b2
```

- 模拟世界由 `(seed, 标签 tag)` 决定，完全确定性；默认 tag `mock-v779` 让 seed 1224 的两块正好覆盖
  两条手算路径：块 1 补采（757 旧 1/4 → 首批 0/4 → 追加 1/4 = 1/8），块 2 全错换题（→ 796 2/4）。
- 每次运行写 4 个文件：`config.json`（解析后的参数）、`manifest.json`（题池/预算/账目）、
  `events.jsonl`（每份样本一行：attempt_id、访问编号、策略版本、候选题、旧历史、决策原因、组长、
  奖励、生成长度、耗时、错误码；按 attempt_id 去重）、`metrics.csv`（每块一行）。
- 账目口径：本次账只算预算块（blocks × 8 份）；首轮历史（119 题 × 4 份 = 476 份探针）是共享起点，
  单列在 manifest 的 `budget.history_bootstrap_samples`，不计入。
- 账目不平（attempt_id 重复、每块不是 8 份、组长与份数对不上、状态与奖励矛盾）或参数非法时，
  返回非零退出码并在 stderr 说明原因。

## 预实验运行（runs/real/）

```bash
# 云端（有 GPU）：先 dry-run 再生成 10 题 × 3 批 × 4 份 = 120 份
python -m budget pilot --tasks 10 --dry-run --model-dir <权重目录>
python -m budget pilot --tasks 10 --run-id pilot10 --execute --model-dir <权重目录>
# 本机（Docker Desktop 已启动，镜像 python:3.11-slim）：
python -m budget judge --self-test --backend isolated       # 文档 05 自检（last_nonnegative）
python -m budget judge --run-id pilot10 --backend isolated  # 隔离判题 + 参考解检查
python -m budget diagnose --run-id pilot10                  # 两种分析 + 扩量门槛 + 100 题外推
```

- 目录内容：`config.json`、`manifest.json`、`generations.jsonl`（原始生成，**不入库**）、`metrics.csv`；
  判题后多出 `judge.jsonl` 与 `judge_summary.json`（含 `reference_check`、`elapsed_ms_sum`）。
- 隔离判题：每份候选一次 `docker run --rm --network none --read-only --user 65534:65534 --memory 256m --cpus 1`
  的一次性容器，容器内 `timeout -k 1 3` 包住执行（执行超时→`timeout`，容器启动/调度超时→`infra_error`）。
- `diagnose` 对预实验输出：逐题逐批通过数、追加探查（第 2 批全错→第 3 批有通过，按上次有无成功分层 +
  混合组对照）、选题回放（固定 vs 动态）、扩量门槛（参考解/账目/infra_error/截断率≤10%/首批有对有错≥2 题）、
  100 题（1,200 份）用时外推。

## 训练（runs/real/，阶段 2）

```bash
# 云端（GPU；模型目录与 pilot 相同）：前 5 步 + 检查点（模拟中断）
python -m budget train --arm E1 --seed 17 --updates 20 --run-id smoke17 \
  --model-dir /root/autodl-tmp/models/Qwen3.5-2B --stop-after 5
# 从检查点续到 20 步（恢复时自动核对 步数/随机状态/历史表/下一块候选/剩余预算）
python -m budget train --arm E1 --seed 17 --updates 20 --run-id smoke17 \
  --model-dir /root/autodl-tmp/models/Qwen3.5-2B --resume runs/real/smoke17
```

- **E1**：每块均匀抽 2 道不同题 × 4 份（16 份/步）；组内优势 `(r−m)/(s+1e-6)`（s=0 整组置零）、
  token 级裁剪损失（旧值/优势停梯度）、三层均值 + 微批量权重 `1/(G·n_g)`、无信号跳过优化器；
  LoRA 目标层覆盖文本主干（q/k/v/o_proj + linear_attn 投影），冻结视觉塔与 mtp（启动时打印命中并断言）。
- 云端判题用受限子进程版（同一 `sandbox_runner.py`；超时 + rlimit + 降权，能 `unshare -n` 就断网）。
- 产物：`config.json`、`manifest.json`（LoRA 命中报告、耗时、显存、账目）、`steps.jsonl`（每步训练信号）、
  `samples.jsonl`、`checkpoints/step-N/`（`adapter/` + `optimizer.pt` + `state.json` + `rng.pt`）、`train_summary.json`；
  限额：`--updates` / `--max-blocks`（默认 60）/ `--time-budget-minutes T` 任一先到即停并报告真实步数。

### 阶段 3：E1–E6 多臂、同卡时 T 与评测

```bash
# 云端：T=90 分钟总时长（端到端含加载/首轮历史），到点即停；--updates 给足，让 T 生效
# 注意 --max-blocks 也要给足：默认 60 块=30 步，会在 T 之前先停（stop_reason=max_blocks）
python -m budget train --arm E4 --seed 17 --updates 200 --run-id e4-s17 \
  --model-dir <权重目录> --time-budget-minutes 90 --max-blocks 400
# 评测：基座 E0 / 单个检查点 / 时间点批量
python -m budget eval --split validation --model-dir <权重目录> --label e0
python -m budget eval --split validation --model-dir <权重目录> --run-id e4-s17 --step 20
python -m budget eval --split validation --model-dir <权重目录> --run-id e4-s17 \
  --time-points --time-budget-minutes 90        # 25/50/75/100% 各取已存检查点里「未超过上限的最后一步」
# 汇总（本机，读 runs/real 与 runs/eval 拷回的产物）：时间点成绩 / 达标用时 / 资源总账
python -m budget report --run-ids e1-s17,e2-s17,e3-s17,e4-s17,e5-s17,e6-s17 \
  --time-budget-minutes 90 --threshold 0.6 --baseline e1-s17
```

- 臂：E1 均匀 2题×4；E2 均匀 1题×8；E3 A（fixed, 20% 探索）；E4 A（cumulative）；E5 均匀+B；E6 A（cumulative）+B。
  E3–E6 先建**首轮历史**（119 题 × 4 份 = 476 份，计入该臂预算；同 seed 各臂共享起点、成本照计）。
- 评测：贪心、同一提示模板、每题只计一次；验证 42 题（画曲线/选配置），测试 257 题（配置锁定后一次）；
  输出 `runs/eval/<label>--<split>.{jsonl,summary.json}`（`runs/eval/` 不入库）。
- 汇总口径：时间点在**已存检查点的步**里取「累计 elapsed_s 不超过 f·T 的最后一步」（检查点每
  `checkpoint_every` 步才存，如 E1 的 25/50/75/100% 实际落到 step 15/35/55/70；评测产物 summary 记录
  `frac`/`step`）；没有任何完整检查点满足记「—」（如 E3–E6 的 25% 常在首轮历史内）、选了步但没有评测
  产物记「未评」；token 曲线按 completion_tokens 求和（首轮历史 + 到该步的训练样本）；达标节约比例
  只在两组都达标时有定义。

**seed 17 结果**（T=90 分钟，RTX 4080 SUPER 单卡；2026-12-24 18:23 → 12-25 03:38；E1 时间点评测于 12-25 在 3090 实例补跑）

| 臂 | 步数 | 预算份数 | 有效更新 | 无信号跳过 | 追加 | 混合组/百份 | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 基座 | — | — | — | — | — | — | — | — | — | 21/42 = 50.0% |
| E1 | 75 | 1200 | 74 | 1 | 0 | 11.92 | 50.0% | 50.0% | 50.0% | 50.0% |
| E2 | 75 | 1200 | 63 | 12 | 0 | 7.50 | 50.0% | 50.0% | 50.0% | 50.0% |
| E3 | 43 | 688 | 41 | 2 | 0 | 13.37 | — | 50.0% | 50.0% | 50.0% |
| E4 | 45 | 720 | 43 | 2 | 0 | 13.75 | — | 50.0% | 50.0% | 50.0% |
| E5 | 49 | 784 | 45 | 4 | 7 | 12.37 | — | 50.0% | 50.0% | 50.0% |
| E6 | 50 | 800 | 46 | 4 | 9 | 12.88 | — | 50.0% | 50.0% | 50.0% |

- 时间点实际步号：E1 15/35/55/70；E2 15/35/50/70；E3 5/25/40；E4 10/25/40；E5 5/25/45；E6 10/30/45。
  E3–E6 的 25%（1350s）落在首轮历史（约 30–33 分钟）内，无完整检查点，记「—」。
- 结论（单种子 17，探索性）：六臂所有已评时间点的验证集贪心通过率均为 21/42 = 50.0%，与 E0 持平；
  预设阈值 60%（26/42）六臂均未达标。E2-t100 与 E0 有 4/42 题输出文本不同（560/562/591/595，均未通过），
  说明 adapter 生效但未改变答对题数。
- 训练信号差异存在：E2 同题 8 份全同奖多，12 次无信号跳过（E1 仅 1 次）；E5/E6 的 B 追加分别触发 7/9 次；
  E6 生成 token 最多（86,643，约 5.7 万/h）。E3–E6 首轮历史均 476 份、通过率 42.4%（同 seed 共享起点）。
- 过程记录：E1 首次评测因选中未存检查点的步（19/38/55/74；检查点每 5 步才存）失败，修复为
  「只在已存检查点的步里挑」后补跑通过。种子 29/43、测试集 257 题（配置锁定后）与曲线/最终报告属阶段 4，未做。

## 最终报告与交付（阶段 4）

- [REPORT.md](REPORT.md)：最终报告（结论摘要、实验设置、主/次指标、资源总账、归因诊断、lr 试点、同题案例、边界与复现、简历 bullet 与面试复盘）。
- [PROJECT_STATUS.md](PROJECT_STATUS.md)：交接状态（已做 / 未做 / 证据位置 / 费用 / 阻塞点 / 下一条命令）。
- 三张曲线：`docs/figs/fig1_val_vs_gpu_hours.png`（验证通过率随 GPU 小时）、`fig2_val_vs_tokens.png`（随生成 token）、
  `fig3_mixed_vs_step.png`（混合组占比随更新步）；重画：`pip install -e ".[plot]" && python scripts/make_curves.py`。
- 归因诊断：`python scripts/diag_seed17.py`（先验校准、选题轨迹、评估配对比较）。
- 一句话结论：T=90 分钟 × LoRA r=8 × lr=1e-6 × 119 道训练题下，六臂验证集均 21/42 = 50.0%（持平 E0，60% 阈值未达标）；
  归因为训练量不足（文本变化 2–5/42 题、先验校准不随训练改善）+ A 选题杠杆小（52.9% 的题分数为 0）；
  lr 1e-5 / 5e-5 两次 45 分钟试点只增加输出波动（变化题数 9→25/42），通过率在 21–23/42 波动。

## 目录结构

```text
grpo_budget/
├── README.md
├── pyproject.toml          包与命令入口、依赖分组
├── configs/                预实验 / 训练 / 评测 / 数据四套 TOML 配置（未知字段报错）
├── docs/figs/              阶段 4 三张曲线（scripts/make_curves.py 生成）
├── scripts/                make_curves.py（三张曲线）、diag_seed17.py（离线归因诊断）
├── src/budget/
│   ├── __main__.py         命令分发（python -m budget）
│   ├── config.py           TOML 配置加载与严格校验
│   ├── data.py             获取、划分、签名、题面与判题分离（M2）
│   ├── policy.py           选题 A 与追加 B 的纯函数（M3）
│   ├── rollout.py          生成器：MockRollout + RealRollout（Qwen3.5-2B，S1-1）
│   ├── judge.py            判题：MockJudge + 解析器 / IsolatedJudge / 自检 / 批量判题（S1-3）
│   ├── sandbox.py          一次性 Docker 容器执行器（隔离判题，S1-3）
│   ├── sandbox_runner.py   容器内运行的判题小程序（S1-3）
│   ├── simulate.py         模拟闭环：选题/补采/记账/落盘 + simulate 命令（M4）
│   ├── pilot.py            10 题预实验：dry-run 检查 + 真实生成落盘（S1-2）
│   ├── trainer.py          GRPO 训练器：E1–E6 多臂 / 优势 / 裁剪损失 / LoRA / 检查点恢复（阶段 2–3）
│   ├── eval.py             聚合指标与 diagnose 命令（模拟 + 预实验诊断，S1-4）；eval 子命令（阶段 3）
│   └── report.py           同卡时汇总：时间点成绩、达标用时、资源总账（阶段 3）
├── data/                   数据产物：manifest.json、prompts/、tests/、exclusions.csv、review.jsonl、raw/
├── tests/                  确定性样例与离线测试
├── REPORT.md               阶段 4 最终报告
├── PROJECT_STATUS.md       阶段 4 交接状态
└── runs/                   运行记录：模拟在 runs/sim/<run-id>/，真实运行以后在 runs/real/
```

## 里程碑

- [x] M1 项目骨架：可安装、`--help`、配置加载、占位子命令、离线测试
- [x] M2 数据：`prepare`，三组 ID 与重复族无交叉
- [x] M3 决策：A/B 纯函数 + 两条手算路径
- [x] M4 模拟闭环：`simulate` 可复现、预算守恒、账目可审计
- [x] 阶段 1：接入 Qwen3.5-2B 与隔离判题，10 题预实验，扩到 100 题
- [x] 阶段 2：固定 GRPO 训练器与 20 步试训（smoke17：20/20 步、320 份、1 次无信号跳过、恢复核对通过）
- [x] 阶段 3：E0–E6 对照实验（seed 17 六臂 × 90 分钟完成：各时间点验证通过率均 50.0% 持平 E0；种子 29/43 待跑）
- [x] 阶段 4：报告与交付（REPORT.md、PROJECT_STATUS.md、三张曲线、离线诊断脚本；种子 29/43 与测试集未做）

## 约定

- 模拟与真实运行分开存放，互不覆盖；每次运行按编号落盘。
- 配置文件只允许出现约定的字段，未知字段直接报错（`budget/config.py`）。
- MBPP sanitized 为 CC BY 4.0：M2 起在 `data/manifest.json` 与仓库中保留作者与许可说明。
- 运行产物（权重、原始生成、日志）不入库。
