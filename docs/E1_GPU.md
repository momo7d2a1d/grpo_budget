# 第二阶段　E1 租卡运行手册

## 先选环境

先做 E1，seed 17，学习率 1e-6，固定 20 次实际更新。建议优先看已有模型数据盘、可用的 SSH 连接和每小时价格。3090、4090 或 32 GB vGPU 都是候选，按实际可用显存、CUDA 和 BF16 自检决定是否继续。无需为了本轮实验单独升级到 32 GB。用独立 Linux 环境，建议 Python 3.11 或 3.12，预装 CUDA 版 PyTorch，预留模型和恢复点的磁盘空间。

**先把实例上的自动关机时间设好。** 训练计时不覆盖安装、下载、自检、两条命令之间的等待及关机时间。训练和评测使用各自的累计分钟数，达到上限时停止派发下一份生成，当前调用和保存仍可能耗时。项目脚本不会创建、续租或关闭实例。

上一轮 E1 的前 20 次更新约 23 分钟，使用旧判题和旧解码，未含本轮的 270 份独立评测。开机后先跑一小步，再根据这台机器的实际耗时决定是否继续。以 20 次更新、60 块上限计，正常训练预计 320 至 480 份回答，另有观测 270 份。训练中没有信号的采样步仍计费。

## 1. 把第二阶段代码放到实例

GitHub 上的第一阶段提交是 `2742e3c`。本轮运行包另含第二阶段改动和训练、验证数据，未打包最终测试集、日志、模型及凭据。将 `grpo_e1_v3.tar.gz` 上传到实例的数据盘。以下示例可以在无 GPU 的准备环境执行，正式自检需开 GPU。

```bash
cd /root/autodl-tmp
# 使用新目录，若已存在同名目录请先核对，避免混用代码和旧运行。
test ! -e grpo_budget_v3 && tar -xzf grpo_e1_v3.tar.gz
cd grpo_budget_v3
sha256sum -c SHA256SUMS
python -V
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
python -m pip install -e ".[integration]"
python -m budget probe --plan --seed 17
```

如果已复用原来的模型，先检查 `/root/autodl-tmp/models/Qwen3.5-2B`。没有权重时才执行下面的下载命令。使用项目配置固定的 ModelScope 版本，不填写账号或口令。目录中已有其他来源的权重时请另选空目录，并向后面的命令传入相同的 `--model-dir`。

```bash
python -m pip install modelscope
python - <<'PY'
from pathlib import Path
import tomllib
from modelscope import snapshot_download
cfg = tomllib.loads(Path("configs/train.toml").read_text(encoding="utf-8"))
dest = Path("/root/autodl-tmp/models/Qwen3.5-2B")
if dest.exists() and any(dest.iterdir()):
    raise SystemExit("目录非空，请先核对已有模型")
snapshot_download(cfg["model_id"], revision=cfg["model_revision"], local_dir=str(dest))
PY
```

自检核对架构、分片、分词器和聊天模板。模型提交版本要结合实际下载记录确认。项目不在训练时自动切换远程权重。

## 2. 选定判题位置后保持一致

**实例没有 Docker 时，在 Windows 电脑上运行。** 电脑需保持开机、联网，Docker Desktop 使用 Linux 容器，已有 `python:3.11-slim`。下列命令在本机项目根目录的 PowerShell 中执行。先用已有 SSH 配置确认能登录，替换主机、端口和解释器路径。优先使用 SSH 别名或密钥，避免在命令里写口令。

```powershell
$gpu = @('--ssh','root@主机名','--port','端口号','--remote-python','/root/miniconda3/bin/python')
.\.venv\Scripts\python.exe scripts/e1.py check @gpu
```

SSH 使用标准输入输出传输候选代码和用例指纹。电脑只接受本地训练、验证和自检库内的用例，断言从本地读取。代码在断网、只读、降权的一次性容器中执行。无端口转发，云端不接触 Docker 套接字。SSH 断开时中止当前步，重新连接后用相同参数续跑。

**实例自身支持 Docker 时，可以直接在实例运行。** 在实例的项目目录执行 `python scripts/e1.py check`。隔离自检要求 Docker 引擎和本地 `python:3.11-slim` 镜像。以下命令将 `.\.venv\Scripts\python.exe` 改成 `python`，去掉 `@gpu`，分钟数用实际授权的数字。不要在同一次运行中切换判题后端。

## 3. 一步试跑，核对后继续

下面使用两个预算变量，分别为本轮训练总分钟数和额外评测分钟数。根据租用时长填入，留出回收结果和关机余量。保留同一运行编号，试跑消耗计入训练总时长。

```powershell
$trainMin = Read-Host '训练累计分钟数'
$evalMin = Read-Host '独立评测累计分钟数'
.\.venv\Scripts\python.exe scripts/e1.py smoke --minutes $trainMin @gpu
```

- 检查 `runs/real/v3-e1-s17/config.json`、`steps.jsonl` 和 `manifest.json`。首步应有 16 份回答和 4 组。无混合组时更新次数为 0，首个有效更新才有梯度和概率比记录。
- 首次有效更新前若概率比偏差超出裁剪范围、梯度异常、权重不变或出现判题故障，先排查再继续。若显存不足，保存日志，暂停当前实验。
- 按自检时选定的路径逐条执行。判题机器、模型、学习率、环境和原时间上限都应保持不变。训练停止原因是 `max_blocks` 或 `time_budget` 时只能评已有观测点，不能把未完成的实验写成 20 次更新。

```powershell
.\.venv\Scripts\python.exe scripts/e1.py train --resume --minutes $trainMin @gpu
.\.venv\Scripts\python.exe scripts/e1.py probe --minutes $evalMin @gpu
```

评测中断时原样重发 `probe`，已完成的单份判题会复用。首次试跑若在创建 `recovery.pt` 前失败，先检查目录，使用新 `--run-id` 重试。

### 诊断运行的两项可选设置

- **明确获准延长训练时长后**，使用 `train --resume --minutes 41 --extended-total-minutes 75` 可将原 41 分钟的累计时限提高至 75 分钟。数字仅作示例。若已经用掉 41 分钟，只能再花 34 分钟。原始配置、实际花掉的时间、失败生成和块数都保留。`cost.json`、`manifest.json` 的 `budget_extensions` 记录前后时限、当时的用时和训练进度。再次续跑要显式传入已获准的累计时限。此选项仅适用于 E1 的 20 次更新诊断，不用于固定时长的多臂对比。
- **评测时重叠生成和判题**。给 `probe` 增加 `--overlap-judge`，在单个后台线程隔离判题时，GPU 可预生成下一份回答。每份仍独立运行，当前检查点的所有判题结束后才汇总。如果判题服务中断，未完成的回答计入耗时和生成量，重试时只复用已落盘的有效判定。评测重启需沿用相同选项和预算。耗时按实际墙钟时间统计，不能再加一遍判题用时。

### 下一轮单卡诊断题单（2026-12-29 方案）

确认预算后，可从已有训练题中单列 12 道诊断题，其余协议沿用 A2（seed 17、学习率 1e-6、384 token 上限、20 次更新或 30 个采样步），用新运行编号启动。`probe` 必须与训练使用同一题池：

```powershell
$pool = '616,633,726,730,732,744,754,760,767,770,778,779'
.\.venv\Scripts\python.exe scripts/e1.py train --minutes $trainMin --run-id $diagRun --pool-ids $pool @gpu
.\.venv\Scripts\python.exe scripts/e1.py probe --minutes $evalMin --run-id $diagRun --overlap-judge @gpu
```

`steps.jsonl` 新增 `clip_*`（非零优势 token 的裁剪分子/分母与正负方向）和 `logp_gap_*` / `logp_paired_gap_*`（同批回答更新前后正确-错误 logp 差）；`probe/summary.json` 的每个检查点给出 `update_diagnostics` 与观测回答的 `logp` 汇总。

2026-12-29 seed 17 学习率扫描（同 12 题）：lr=1e-6 与 lr=1e-5 无改善；lr=5e-5 首次出现提升（诊断题 32/48、验证 25/42，方向差 20/20 步为正）。用 `--learning-rate 5e-5` 指定，独立种子复跑用 `--seed 29` / `--seed 43`（其余参数不变）；`--seed` 仅用于 `train`/`smoke`，`probe` 读取运行配置中的种子。seed 29 与 seed 43 复跑均复现提升：诊断题 27/48、30/48，验证 25/42、26/42，方向差 20/20、19/20 步为正。

第三阶段策略对照仍在 12 题诊断池做 pilot：`--strategy coverage_uniform`（首轮覆盖后均匀二选一）或 `--strategy coverage_fixed`（首轮覆盖后按 initial/4 固定难度二选一，20% 探索），默认 `uniform`。覆盖臂前 3 个采样步覆盖全部 12 题，随后切换策略；seed 17 结果见 `PROJECT_STATUS.md`（验证 23/42，未超过均匀基线 25/42）。

### 第三阶段全池协议（119 题，命令入口）

本地已实现全池流程的代码入口（尚未上机）：首轮覆盖用 `--no-probe --updates 1000 --stop-after 30 --max-blocks 60 --strategy coverage_uniform --learning-rate 5e-5 --minutes T` 跑 30 个采样步（120 题次：119 题各一次 + 1 次回访，训练同步进行），结束后自动保存 step-30 检查点；随后用 `--branch-from <首轮 run-id> --strategy coverage_fixed`（或 `coverage_uniform`）从同一起点复制状态并续跑，分支的 `cost.json` 计入首轮耗时。均匀基线用 `--strategy uniform --no-probe --stop-after N --max-blocks ...` 跑同样总时间预算 T。每个运行结束后用 `eval` 动作在最终检查点评验证集：

```powershell
.\.venv\Scripts\python.exe scripts/e1.py train --run-id s3-cov-base-s17 --minutes 150 `
  --updates 1000 --stop-after 30 --max-blocks 60 --learning-rate 5e-5 --seed 17 `
  --strategy coverage_uniform --no-probe @gpu
.\.venv\Scripts\python.exe scripts/e1.py train --run-id s3-cov-fixed-s17 --minutes 150 `
  --updates 1000 --stop-after 45 --max-blocks 90 --learning-rate 5e-5 --seed 17 `
  --strategy coverage_fixed --no-probe --branch-from s3-cov-base-s17 @gpu
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-cov-fixed-s17 --step <最终步> @gpu
```

（上面步数/时间仅示意；实际 T 与 follow-up 步数待预算确认；`--branch-from` 会校验源配置一致且首轮覆盖题池已完成。）

2026-12-30 RTX 3090 实测（seed 17，T=100 分钟，lr=5e-5）：首轮覆盖 base 30 步 58.3 分钟、验证 24/42；覆盖后固定难度 54 步/54 更新验证 26/42（61.9%）；覆盖后均匀 54 步/50 更新验证 22/42；均匀基线 52 步/46 更新验证 24/42。分支从 base 复制状态与日志并改写协议，`cost.json` 累计包含首轮 58.3 分钟到 100 分钟止。`eval` 动作在 42 题 validation 上约 52–55 秒。

三 seed 汇总（2026-12-31）：seed 17/29/43 的 base 为 24/27/29（均值 26.67/42），覆盖后固定 26/26/27（均值 26.33），覆盖后均匀 22/28/29（均值 26.33），均匀基线 24/24/25（均值 24.33）。覆盖臂均值比均匀基线高 2 题；首轮覆盖后的后续选题无一致增量。

2026-12-31 最终 257 题测试集一次性评测（`eval --run-id <id> --step <N> --split test`，E0 用 `--base --split test`）：E0 128/257=49.8%；覆盖后固定难度 128/124/135（均值 129.0/257=50.2%）；均匀基线 127/124/125（均值 125.3/257=48.8%）。验证集收益未在测试集复现，测试集 257 题二项标准误约 8 题（3.1pp）。

## 4. 核对结果并回收

- 观测集是用独立随机流预先回放 E1 选题顺序，取最早出现的 12 道不同训练题。每题每次固定 4 个相同随机种子，另对验证集 42 题各做一次贪心解码。独立评测不参与训练、选题或历史更新。
- 只使用第 0、10、20 次真实更新的权重。每次先重载并校验 LoRA 指纹。查看 `probe/summary.json` 的 `delta_l2`、`zero_gradients`、训练题通过数与实际访问次数、验证题通过数、相对初始时改善或退步的题号、`update_diagnostics`、`logp` 汇总，以及训练和评测各自的耗时。逐份评测记录位于 `probe/update-*/`。
- 在实例项目目录执行下面的归档命令，取回整个目录。若改过编号，请替换路径。确认本地文件完整后再释放实例。

```bash
tar -czf ../v3-e1-s17-results.tar.gz runs/real/v3-e1-s17
sha256sum ../v3-e1-s17-results.tar.gz
```

20 次更新只用来定位问题。权重变化但训练题没有改善时，优先做小题集重复训练诊断。仅训练题改善时，检查泛化和逐题变化。最终测试集继续保留。

### E7 覆盖消融与 E8 同源去重扩展评测（2026-12-31）

E7 复用全池已有检查点，不改训练：固定后续均匀规则，只比较全程均匀 `uniform` 与首轮覆盖后均匀 `coverage_uniform`；在 T=100 分钟的 25/50/75/100% 时间点（取不超过上限的最后完整检查点）分别评 validation 42 题：

```powershell
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-e1-s17-1230 --step 10 --split validation @gpu
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-cov-uniform-s29-1230 --step 45 --split validation @gpu
```

三 seed 结果（通过数 / 42）：25% 均匀 21.67 vs 覆盖 22.67；50% 23.33 vs 25.00；75% 24.00 vs 27.00；100% 25.00 vs 26.67（均值，分别 57.1% vs 64.3%、59.5% vs 63.5%）。三 seed 均值上全程均匀未达到 60%（25.0/42 = 59.5%），无法计算平均节时；仅 seed 43 两臂在评测点上都达到 60%（覆盖 50% 点 27/42、均匀 100% 点 26/42），按 25% 网格粗估节时约 56%，仅单 seed 粗估。`coverage_fixed` 是覆盖后固定历史难度（不动态更新），与补采未并入 E7 解释，需另做独立对照；真正按最新历史动态更新的选题本轮未实现。

E8 同源去重扩展评测题集由 MBPP full 与现有 train/validation/test 去重（与现有划分同源，不是全新独立基准）（题号、规范化题面、参考解 AST、题面 Jaccard≥0.85）并排除含 test_setup_code 的题，参考解经本机 Docker 隔离判题 509/509 通过后，固定种子 20261231 抽取 128 题；已用过的 257 题测试集不参与任何选择。本地生成/校验与评测命令：

```powershell
python scripts/prepare_external_e8.py --out-dir data
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-cov-base-s17-1230 --base --split external @gpu
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-cov-fixed-s17-1230 --step 54 --split external @gpu
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-cov-uniform-s17-1230 --step 54 --split external @gpu
.\.venv\Scripts\python.exe scripts/e1.py eval --run-id s3-e1-s17-1230 --step 52 --split external @gpu
```

复现入口均在仓库内：单次评测用 `scripts/remote_v3.py`（SSH/stdio 驱动云端 e1.py，本机 Docker 判题），统计用 `scripts/analyze_e7_e8.py`，Word 报告用 `scripts/build_report_docx.py`。

E8 结果（10 组均在同一 RTX 4080 SUPER 32G vGPU 完成）：E0 45/128=35.2%；覆盖后固定难度 49/51/48（均值 49.33/128=38.5%）；覆盖后均匀 51/47/49（均值 49.00/128=38.3%）；全程均匀 48/48/46（均值 47.33/128=37.0%）。三训练方法均值略高于 E0，覆盖两臂略高于全程均匀，但配对 bootstrap 95% 区间全部跨零；详见 `REPORT.md` 与 `PROJECT_STATUS.md`；同源去重扩展评测结果文件为各运行 `eval/*--external.summary.json`。重画曲线：`python scripts/make_curves.py`（输出 `docs/figs/fig1..fig3`）。
