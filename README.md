# grpo_budget

GRPO 自适应采样与训练效率优化。用 Qwen3.5-2B 在 MBPP 函数生成任务上做单卡实验，回答两个问题：

1. 同一张卡训练同样长的时间，模型能否多做对几道未见题？
2. 达到同一正确率时，能否少用 GPU 小时？

研究对象是两种采样策略：**A 选题**（按历史通过率优先练接近 50% 的题）与 **B 追加**（首题首批全错且上次有成功时，补原题四份）。实现依据为《项目二 GRPO 自适应采样 V2.0》计划文档 03–13 节。

**当前进度**　V3.0 第一阶段（`2742e3c`）与第二阶段 E1 2B 上机（`v3-e1-s17-1229`：20 次有效更新，Δ 0→0.0056→0.0084，固定训练题 8→7→7，验证 21/42 三点不变；分支诊断 A2 少量题重复训练 `v3-e1-pool12-s17-1229`：12 题池反复练 20 次，固定题 8→8→7、验证 21/42 仍不变；分支诊断 A3 lr=1e-5 单列实验 `v3-e1-lr1e5-s17-1229`：固定题 8→8→7、验证 21/42 仍不变）已完成；12 道诊断题单学习率扫描（seed 17，同题单）：lr=1e-6 诊断题 20→20→21/48、验证 21/42 不变；lr=1e-5 诊断题 20→19→19/48、验证 21/42 不变（ΔL2 0.1085，方向差未放大）；**lr=5e-5 三 seed 全部复现提升**：seed 17 诊断题 20→23→32/48、验证 21→24→25/42；seed 29 诊断题 16→26→27/48、验证 21→22→25/42；seed 43 诊断题 17→22→30/48、验证 21→23→26/42（61.9%，达 60%）；三 seed 最终 ΔL2 0.548/0.564/0.606，方向差均值均约 +0.007/步（正步 20/20、20/20、19/20），实际裁剪均 <0.05%。第三阶段全池三 seed（119 题、lr=5e-5、同卡时 100 分钟）：首轮覆盖 30 步检查点验证 24/27/29（均值 26.67/42=63.5%，耗时 58–71 分钟，与 100 分钟基线不等时）；覆盖后固定难度 26/26/27（均值 26.33=62.7%）；覆盖后均匀 22/28/29（均值 26.33=62.7%）；均匀基线 24/24/25（均值 24.33=57.9%）；约 100 分钟同卡时下覆盖策略较均匀基线均值 +2 题，收益值得进一步检验：两个后续策略均值相同，尚不能单独确定覆盖的贡献。257 题测试集一次性评测：E0 128/257=49.8%，覆盖后固定难度 128/124/135（均值 50.2%，略高于 E0），均匀基线 127/124/125（均值 48.8%，低于 E0），配对 95% 区间均跨零，验证集收益未复现。`eval --split test --base` 可复算测试集；本地判题白名单加入 test 划分。租卡前诊断日志已完成（`steps.jsonl` 增加非零优势裁剪与更新前后 logp 差，`probe/summary.json` 汇总；本地测试通过）。下文 seed 17 成绩均为旧协议历史实验。[第二阶段租卡与启动手册](docs/E1_GPU.md)


**验收补做进展（2026-12-31）**　E7 覆盖消融（只比较全程均匀 vs 首轮覆盖后均匀，T=100 分钟，三 seed，25/50/75/100% 时间点）：三 seed 均值 21.67/23.33/24.00/25.00 vs 22.67/25.00/27.00/26.67（42 题）；75% 点覆盖后均匀 64.3% 首次达 60%，全程均匀 100% 仍 59.5% 未达，平均节时不可计算；仅 seed 43 两臂达标，按 25% 网格粗估节时 56.3%（单 seed，不可作稳定证据）。E8 同源去重扩展评测（MBPP full 与现有 418 题+9 排除项去重后 509 题，参考解 509/509 通过，固定种子抽 128 题）：E0 45/128=35.2%，覆盖后固定 49.33/128=38.5%，覆盖后均匀 49.00/128=38.3%，全程均匀 47.33/128=37.0%；所有配对 95% 区间跨零，仍不足以确认稳定泛化提升。三张曲线已按第三阶段+E7 重画（`docs/figs/`），`REPORT.md`、`PROJECT_STATUS.md` 已更新；新增 `scripts/prepare_external_e8.py` 与 `eval --split external`。

## 环境

- Python >= 3.11（本机开发用 3.13；云端训练环境在阶段 1 固定版本）

```bash
python -m venv .venv
# Windows 激活：.venv\Scripts\activate    macOS/Linux 激活：source .venv/bin/activate
python -m pip install -e ".[dev]"
```

按需选择依赖组。只装 `dev` 可以运行帮助和基础测试，依赖训练组件的测试会显式跳过。

| 组 | 内容 | 安装时机 |
|---|---|---|
| `dev` | pytest | 基础离线测试 |
| `test` | pytest、torch、numpy | CPU 训练器单测 |
| `integration` | pytest、torch、Transformers、PEFT、Accelerate | 微型 Qwen 集成测试 |
| `data` | pyarrow（缺 raw 文件时重新下载 parquet 用） | 需要重新下载数据时 |
| `train` | torch / transformers / peft / trl / accelerate | 阶段 2（需 GPU） |
| `judge` | 无额外 Python 依赖 | 需要 Docker 和本地镜像 |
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
| `python -m budget train --arm E1 --seed 17 --updates 20 --run-id v3-smoke17 --model-dir <M>` | 单卡 GRPO 训练（E1–E6 多臂；需 GPU 与 `--model-dir`） | 可用 |
| `python -m budget probe --plan --seed 17` | 查看 E1 的固定观测题与独立评测工作量，无需 GPU | 可用 |
| `python -m budget probe --run-dir runs/real/v3-e1-s17` | 对使用 `train --learnability` 的本机隔离判题运行进行独立评测 | 可用 |
| `python -m budget eval --split validation --model-dir <M> [--run-id <id> --step N]` | 基座/检查点评测（贪心、同模板、每题一次） | 可用 |
| `python -m budget report --run-ids e1-s17,... --time-budget-minutes 90` | 同卡时汇总：验证时间点成绩、达标用时、资源总账 | 可用 |
| `python scripts/make_curves.py` | 第三阶段 + E7 时间点三张曲线（需 `pip install -e ".[plot]"`；读 runs/real/s3-* 与 eval/） | 可用 |
| `python scripts/prepare_external_e8.py --out-dir data` | 重下 MBPP full、去重、Docker 参考解验证并固定抽样 E8 同源去重扩展题集（需 pyarrow/Docker） | 可用 |
| `python scripts/remote_v3.py --host <host> --port <port> --key <key> --remote-dir <dir> eval ...` | 经 SSH/stdio 驱动云端 e1.py 并调用本机 Docker 隔离判题（本机需 Docker 与镜像） | 可用 |
| `python scripts/analyze_e7_e8.py` | 复算 E7/E8 统计与配对 bootstrap（读本机 runs/real 产物；需 numpy） | 可用 |
| `python scripts/build_report_docx.py --out <docx>` | 生成最终 Word 报告（需 python-docx / numpy / matplotlib 曲线已生成） | 可用 |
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
python -m budget pilot --tasks 10 --dry-run --model-dir "$MODEL_DIR"
python -m budget pilot --tasks 10 --run-id pilot10 --execute --model-dir "$MODEL_DIR"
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

## V3.0 第一阶段的训练协议

新运行使用恢复格式 `grpo_budget.train/2`。原来的 `smoke17`、`e1-s17` 等目录仅用于复核历史结果。请为新实验分配新编号。历史报告来自提交 `9d17e50` 下的旧协议。

### 运行前自检

```bash
python -m pytest -q -rs
python -m budget judge --backend isolated --self-test
```

- 离线单测不执行模型生成的代码。安装 `.[integration]` 后，`tests/test_qwen_cpu.py` 会用两层随机初始化的 Qwen3.5、真实 PEFT LoRA 和合成奖励，验证 CPU 采样、反传、恢复和适配器重载。测试不下载模型。
- 真实判题需要能够启动一次性 Linux 容器的专用工作机、本地 Docker 引擎和本地 `python:3.11-slim` 镜像。程序禁止自动拉取镜像，候选和断言仅通过 stdin 传入。每次容器内执行前都核验网络接口、只读根文件系统、非特权身份、有效能力与禁止提权标记。训练和评测在加载模型前先发送一个固定探针。无法提供这些条件的 GPU 工作机需先更换判题环境。
- 训练初始化前和挂载 LoRA 前固定随机种子。生成使用温度 1、top-p 1、top-k 0、重复惩罚 1。旧 logp 直接从生成时返回的采样分数抽取，包含真实 EOS。训练按相同前缀计算新 logp。第一批全同奖时，首次比率检查延迟至第一批真实更新。检查 `ratio_dev_step1` 和 `grad_norm_preclip`，排查非有限值或异常漂移。
- `--learning-rate` 覆盖 `configs/train.toml` 中的 1e-6，运行名不影响参数。预实验 `pilot.toml` 仍使用原有探索设置。

### 暂停与恢复

以下示例用于已准备好隔离和权重的工作机。先将 `MODEL_DIR` 指向本地模型目录。

```bash
python -m budget train --arm E1 --seed 17 --updates 20 --run-id v3-smoke17 \
  --model-dir "$MODEL_DIR" --learning-rate 1e-6 --stop-after 5
python -m budget train --arm E1 --seed 17 --updates 20 --run-id v3-smoke17 \
  --model-dir "$MODEL_DIR" --learning-rate 1e-6 --resume runs/real/v3-smoke17
```

| 记录 | 解释 |
|---|---|
| `config.json` | 训练协议、生效学习率和生成参数、初始适配器校验值、依赖与硬件。恢复时校验协议一致性。 |
| `steps.jsonl` | 每个完整采样步 2 个预算块，共 16 份回答。`policy_version` 是采样前已更新次数，`optimizer_updates` 是该步结束后的更新次数。 |
| `samples.jsonl` | 逐份记录组号、题号、候选、选题与追加原因、策略版本、回答 token 和旧 logp。A/B 臂记录选择前可见历史。 |
| `recovery.pt` | 保存最新已提交的训练参数、优化器、随机流、历史与日志位置。每个完整采样步和每道完整冷启动题原子更新。 |
| `checkpoints/step-N/`、`checkpoint_times.json` | 评测适配器、状态摘要和实际完成保存的时刻。N 是采样步编号。 |
| `cost.json`、`interruptions.jsonl` | 实际累计时间、生成份数与 token、已启动预算块及异常信息。未完成批次也消耗预算。 |
| `manifest.json`、`train_summary.json` | 区分采样步、真实更新和跳过。资源账中的 `uncommitted_samples` 是实际生成但未进入已提交记录的回答。 |

`--updates` 以实际优化器更新次数为准，`--stop-after` 按完整采样步暂停。恢复时沿用相同运行编号、模型、依赖、配置和预算，仅移除暂停参数并添加 `--resume`。只能从最新已提交位置续跑，避免重复应用旧更新。中断后程序会截掉未提交的日志尾部，已经生成的回答仍计入成本。单个目录同时只运行一个训练进程。

`--time-budget-minutes` 按多次进程实际累计运行时间控制，包含初始化、恢复、冷启动、生成、判题、更新及检查点写入，排除停机间隔。每份生成前检查剩余时间。已经派发的工作和收尾保存可能略超时，未完成的批次不更新参数。独立 `eval` 的耗时另计，训练时限不能替代云平台费用上限。突然断电或强制终止时，尚未写入最后一条开销记录的部分无法精确追溯。

### V3.0 第二阶段的 E1 观测

按[运行手册](docs/E1_GPU.md)用 `scripts/e1.py` 的 `check`、`smoke`、`train --resume`、`probe` 依次自检、试跑、继续训练、独立评测。工作机没有 Docker 时，手册提供从电脑发起 SSH 连接并在本机 Docker 判题的方式。训练和评测的时间上限分别用 `--minutes` 传入。

只为显式开启 `--learnability` 的 E1 保存 0、10、20 次实际更新对应的额外检查点。每次比较 12 道训练题各 4 份独立采样，以及 42 道验证题各 1 份贪心回答。每份评测均单独保存到运行目录下的 `probe/`，汇总见 `probe/summary.json`。最终测试集不参与。

每步更新还会写入诊断字段：非零优势 token 的裁剪统计 `clip_*`（正优势 ratio > 1.2、负优势 ratio < 0.8 的触发比例），以及同一批回答更新前后的正确-错误 token 平均 logp 差 `logp_gap_*`（含同题配对 `logp_paired_gap_*`）。`probe/summary.json` 的每个检查点给出累计 `update_diagnostics`，每份观测回答记录 `mean_logp` 并在 `train/validation.logp` 汇总。这些日志只读前向，不改变训练结果。

单卡诊断运行 `v3-e1-diag12-s17-1229`（12 题 `616,633,726,730,732,744,754,760,767,770,778,779`，20 次更新 20 步）结果：训练题 20 → 20 → 21/48（仅 770 增 1 份），验证 21/42 三点不变；混合组 61/80 = 76.3%，实际裁剪 8/15399 token（0.052%，6/20 步），方向上每步 gap 变化均值 +0.00054（12/20 步为正），检查点 train gap 0.1267 → 0.1523 → 0.1145、validation gap 0.0706 → 0.0721 → 0.0723 未扩大。未达复测条件（+2 份且 +2 题），不进入第三阶段。

同一 12 题诊断池的学习率单变量扫描（seed 17）：`v3-e1-diag12-lr1e5-s17-1229`（lr=1e-5）训练题 20 → 19 → 19/48（633 退 1 份）、验证 21/42 不变，ΔL2 0.1085，方向 delta 均值 −0.00042（9/20 步为正），无改善。`v3-e1-diag12-lr5e5-s17-1229`（lr=5e-5，21 采样步/20 更新，1 步跳过）**首次出现明确提升**：训练题 20 → 23 → 32/48（改进 616、633、754、760、767、770、778；退步 730；+12 份、净增 6 题），验证 21 → 24 → 25/42 = 59.5%（改进 578、589、591、593，无退步，+4 题）；ΔL2 0 → 0.348 → 0.548；实际裁剪 1/16672 token（0.006%）；方向 delta 均值 +0.00678（20/20 步为正，t≈10.3），配对 +0.00760（t≈13.6）。满足复测条件；`scripts/e1.py` 已增加 `--seed`。独立种子复跑 `v3-e1-diag12-lr5e5-s29-1229`（seed 29，其余协议不变）：训练题 16 → 26 → 27/48（改进 616、633、726、730、744、754、760、767、779；退步 778；+11 份、净增 8 题），验证 21 → 22 → 25/42（改进 558、578、597、598，无退步）；ΔL2 0 → 0.365 → 0.564；实际裁剪 4/18239 token（0.022%）；方向 delta 均值 +0.00694（20/20 步为正，t≈6.2），与 seed 17 一致。第三个种子 `v3-e1-diag12-lr5e5-s43-1229`（seed 43）：训练题 17 → 22 → 30/48（改进 616、633、726、732、744、754、760、767、770，无退步，+13 份、净增 9 题），验证 21 → 23 → 26/42 = 61.9%（改进 558、578、583、591、592、593；退步 563；+5 份）；ΔL2 0 → 0.371 → 0.606；实际裁剪 6/14969 token（0.040%）；方向 delta 均值 +0.00789（19/20 步为正，t≈8.1）。三 seed 共同确认 lr=5e-5 的可重复学习信号。

第三阶段策略对照 pilot（12 题诊断池、seed 17、lr=5e-5、20 次更新）：`scripts/e1.py` 新增 `--strategy {uniform,coverage_uniform,coverage_fixed}`（首轮确定性打乱题序覆盖全部 12 题后切换策略）。`coverage_uniform`（`v3-e1-diag12-cov-uniform-s17-1230`）：训练题 20→29→35/48，验证 21→21→23/42（改进 558、560、598，退步 563），ΔL2 0.604，152/320=47.5%，方向差 +0.00708（20/20 步为正）；`coverage_fixed`（`v3-e1-diag12-cov-fixed-s17-1230`）：训练题 20→26→37/48，验证 21→22→23/42（改进 558、578、583，退步 563），ΔL2 0.602，208/352=59.1%，方向差 +0.00742（20/20 步为正）。均匀基线 seed 17 为诊断题 32/48、验证 25/42；单 seed pilot 中两覆盖策略提高训练题通过数但未提高验证集，完整 119 题全池协议与多种子复跑暂缓。

全池协议本地入口已补齐：`run_training(..., branch_from=...)` 支持从首轮覆盖检查点分支续跑（复制权重/优化器/RNG/历史/日志并改写策略协议），`scripts/e1.py` 增加 `--updates`、`--stop-after`、`--max-blocks`、`--no-probe`、`--branch-from` 及 `eval --step` 验证集评测动作；119 题 30 步覆盖与分支续跑有单测。

第三阶段全池三 seed（119 题、lr=5e-5、同卡时 T=100 分钟）：首轮覆盖 30 步检查点验证为 24/27/29（均值 26.67/42=63.5%，耗时 58–71 分钟，预算与 100 分钟不等时），覆盖后固定难度 26/26/27（均值 26.33=62.7%），覆盖后均匀 22/28/29（均值 26.33=62.7%），均匀基线 24/24/25（均值 24.33=57.9%）。约 100 分钟同卡时下覆盖策略较均匀基线均值 +2 题；覆盖策略值得进一步检验：两个后续策略均值相同，最终测试只纳入固定难度方案，尚不能单独确定覆盖的贡献，也没有证据支持固定难度优于覆盖后均匀。257 题测试集锁定后一次性评测：E0 128/257=49.8%，覆盖后固定难度 128/124/135（均值 129.0/257=50.2%，略高于 E0），均匀基线 127/124/125（均值 125.3/257=48.8%，低于 E0）；配对 95% 区间均跨零，验证集收益未在测试集复现。

第三阶段全池 seed 17 gate（119 题、lr=5e-5、T=100 分钟同卡时）：`s3-cov-base-s17-1230` 首轮覆盖 30 步（58.3 分钟）验证 24/42（改进 558、578、583，无退步）；`s3-cov-fixed-s17-1230` 覆盖后固定难度 54 步/54 更新验证 26/42 = 61.9%（改进 558、578、581、583、589、592，退步 576；相对首轮 +2 题）；`s3-cov-uniform-s17-1230` 覆盖后均匀 54 步/50 更新验证 22/42 = 52.4%（改进 558、578，退步 576）；`s3-e1-s17-1230` 均匀基线 52 步/46 更新验证 24/42 = 57.1%（改进 558、578、593，无退步；只访问 98/119 题）。seed 29/43 结果已补入上方三 seed 汇总。

### E1–E6 多臂与时间点评测

```bash
# 示例预算含加载与首轮历史，验证另计。
# 注意 --max-blocks 也要给足：默认 60 块最多支持 30 个采样步，会在 T 之前先停（stop_reason=max_blocks）
python -m budget train --arm E4 --seed 17 --updates 200 --run-id v3-e4-s17 \
  --model-dir "$MODEL_DIR" --time-budget-minutes 90 --max-blocks 400
# 评测：基座 E0 / 单个检查点 / 时间点批量
python -m budget eval --out-root runs/eval/v3 --split validation --model-dir "$MODEL_DIR" --label e0
python -m budget eval --out-root runs/eval/v3 --split validation --model-dir "$MODEL_DIR" --run-id v3-e4-s17 --step 20
python -m budget eval --out-root runs/eval/v3 --split validation --model-dir "$MODEL_DIR" --run-id v3-e4-s17 \
  --time-points --time-budget-minutes 90        # 25/50/75/100% 各取已存检查点里「未超过上限的最后一步」
python -m budget report --eval-root runs/eval/v3 --run-ids v3-e4-s17 --time-budget-minutes 90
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

**历史协议 seed 17 结果**（T=90 分钟，RTX 4080 SUPER 单卡；2026-12-24 18:23 → 12-25 03:38；E1 时间点评测于 12-25 在 3090 实例补跑）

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
  「只在已存检查点的步里挑」后补跑通过。种子 29/43 与测试集 257 题仍未评测。

## 最终报告与交付（阶段 4）

- [REPORT.md](REPORT.md)：最终报告（结论摘要、实验设置、主/次指标、资源总账、归因诊断、lr 试点、同题案例、边界与复现、简历 bullet 与面试复盘）。
- [PROJECT_STATUS.md](PROJECT_STATUS.md)：交接状态（已做 / 未做 / 证据位置 / 费用 / 阻塞点 / 下一条命令）。
- 三张曲线：`docs/figs/fig1_val_vs_gpu_hours.png`（验证通过率随 GPU 小时）、`fig2_val_vs_tokens.png`（随生成 token）、
  `fig3_mixed_vs_step.png`（混合组占比随更新步）；重画：`pip install -e ".[plot]" && python scripts/make_curves.py`。
- 归因诊断：`python scripts/diag_seed17.py`（先验校准、选题轨迹、评估配对比较）。
- 一句话结论：T=90 分钟 × LoRA r=8 × lr=1e-6 × 119 道训练题下，六臂验证集均 21/42 = 50.0%（持平 E0，60% 阈值未达标）；
  训练量不足和难度分布是待验证的可能原因。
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
│   ├── run_store.py        原子恢复点、累计开销与参数校验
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
- [x] 阶段 2：固定 GRPO 训练器与 20 步试训（smoke17：20 个采样步、19 次更新、320 份、1 次无信号跳过、恢复核对通过）
- [x] 阶段 3：E0–E6 对照实验（seed 17 六臂 × 90 分钟完成：各时间点验证通过率均 50.0% 持平 E0；种子 29/43 待跑）
- [x] 阶段 4：报告与交付（REPORT.md、PROJECT_STATUS.md、三张曲线、离线诊断脚本；种子 29/43 与测试集未做）

## 约定

- 模拟与真实运行分开存放，互不覆盖；每次运行按编号落盘。
- 配置文件只允许出现约定的字段，未知字段直接报错（`budget/config.py`）。
- MBPP sanitized 为 CC BY 4.0：M2 起在 `data/manifest.json` 与仓库中保留作者与许可说明。
- 运行产物（权重、原始生成、日志）不入库。
