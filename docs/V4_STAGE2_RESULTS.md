# 4.0 第二阶段（小规模试跑）上机结果

2027-01-01 17:13–19:17（约 2 小时 4 分占卡），单卡 **RTX 3090 24GB**（AutoDL nmb2 实例
`925f41904c-4f9b06f5`，数据盘 50G），云端目录 `/root/autodl-tmp/grpo_v4_0101`，
使用 `/root/autodl-tmp/grpo_v3_1229_e1/.venv/bin/python`（torch 2.8.0+cu128 / transformers 5.3.0 /
peft 0.18.1）；判题仍经 SSH stdio 桥接回**本机 Docker**（`python:3.11-slim`，一次一容器）。
**实例保持运行，未关机**（由用户决定）；结果归档 `/root/autodl-tmp/v4-stage2-results.tar.gz`
（sha256 `c20d0430…6ebc9749`，已拉回 `_scratch/v4-stage2-results.tar.gz`）。

## 0. 环境与预检（两款模型都通过）

| 项目 | Qwen3.5-2B | Qwen3.5-4B |
|---|---|---|
| 权重 | 1 片（原有） | 2 片（本机从 ModelScope 下载 9.3GB，逐文件 sha256 校验 `DOWNLOAD_ALL_OK`） |
| 分词器核验 | len 248077 / max 248076 / eos `<|im_end|>` 248046 / pad 248044 | 同左 |
| LoRA（train.toml） | 114 层，3,691,008 参数（0.1665%） | 152 层，7,188,480 参数（0.1581%） |
| 保存/重载（`preflight_model_v4.py`） | 权重相等、logits 差 0.0、argmax 相同、贪心 8 token，16.7s | 权重相等、logits 差 0.0、argmax 相同，21.6s |
| 加载耗时 / 显存 | 3.2–4.3s / 峰值 4.5GB | 4.5–5.5s / 峰值 9.3GB（验证批量时 12.15GB） |

协议：同题序、同随机种子（`derive_seed(20270101,"v4-stage2",task_id,slot)`），关闭思考，
温度 1.0 / top-p 1 / top-k 0 / 重复惩罚 1 / max_new_tokens 384，每题 4 份；验证贪心每题 1 次；
判题超时 function 6s / stdin 10s（本题池全为 function 题）。

## 1. 24 题小批测速（subset24：每长度层 8 题）

| 指标 | 2B | 4B |
|---|---:|---:|
| 样本通过 / 总份 | 10/96（10.4%） | 25/96（26.0%） |
| 全错 / 混合 / 全对（题） | 18 / 5 / 1 | 12 / 10 / 2 |
| 混合组数 | 5 | 10 |
| 生成 + 判题（分钟） | 595.9s + 62.0s = 10.97 | 1015.3s + 47.8s = 17.72 |
| **每分钟混合组数** | **0.456** | **0.564** |
| 截断率 / 生成速度 | 18.8% / 27.9 token/s | 24.0% / 18.2 token/s |
| 端到端墙钟 | 662s | 1077s |

## 2. 120 题主体对照（subset120：每层 40 题，含 subset24 全部 24 题）

| 指标 | 2B | 4B |
|---|---:|---:|
| 样本通过 / 总份 | 57/480（11.9%） | 162/480（33.8%） |
| 全错 / 混合 / 全对（题） | 90 / 27 / 3 | 59 / 43 / 18 |
| 混合组数 | 27 | 43 |
| 生成 + 判题（分钟） | 3690.0s + 282.3s = 66.21 | 5125.0s + 270.5s = 89.92 |
| **每分钟混合组数** | **0.408** | **0.478** |
| 截断率 / 生成速度 | 17.9% / 23.1 token/s | 24.0% / 17.9 token/s |
| 错误分布（错因） | wrong_answer 192、exception 105、syntax 112、timeout 9、memory 2、missing 3 | wrong_answer 146、exception 49、syntax 114、timeout 7、missing 2 |
| 峰值显存 / 端到端 | 4.48GB / 3999s（与 4B 并行占卡） | 9.28GB / 4355s（与 2B 并行占卡） |

- 4B 的 120 题运行复用了 24 题那次已完成且同种子同题号的 96 份（预填 `samples.jsonl`，脚本跳过已判份；
  其余 384 份新采）；2B 120 题独立全量跑了 480 份（`subset24`/`subset120` 分属不同运行目录，
  同题号同种子样本重算一致）。
- 两个 120 题进程在本机 3090 上**并发生成**（利用 2B 单独跑时 GPU 利用率仅 25%）：显存合计约 14GB/24GB，
  GPU 利用率 99%。`gen_seconds` 是各自进程内实测（含并行争用）；端到端墙钟见上表。
- **全错 → 混合 / 混合 → 全对**（2B → 4B，同题 120 道）：
  - 全错→混合 28、全错→全对 7、混合→全对 8、混合→全错 4、全错→全错 55、混合→混合 15、全对→全对 3；
  - 逐题 3×3 转移矩阵在 `docs/v4_stage2_results/compare-120.json`（24 题版本 `compare-24.json`：
    全错→混合 7、全错→全对 1、混合→全错 2、混合→混合 3、全对→全对 1）。

## 3. 验证集（APPS validation 175 题，贪心 1 答/题）

| 指标 | 2B | 4B |
|---|---:|---:|
| 通过 | **36/175 = 20.57%** | **88/175 = 50.29%** |
| 生成 + 判题（分钟） | 284.5s + 82.6s = 6.12 | 428.0s + 106.8s = 8.91 |
| 截断率 | 16.0% | 11.4% |
| 峰值显存 / 端到端 | 5.87GB / 392s | 12.15GB / 548s |
| 错误分布 | wrong_answer 102、syntax 24、exception 13、passed 36 | （见 summary.json） |

## 4. 决策（按计划 4.0「何时把 4B 带入主实验」）

- 4B 验证成绩更高（50.3% vs 20.6%），且每分钟混合组数不低于 2B（120 题 0.478 vs 0.408；24 题 0.564 vs 0.456）
  → **优先试 4B**（`compare` 输出的决策提示同此）。
- 代价：4B 生成速度约 0.78×（17.9 vs 23.1 token/s），单份答案耗时约 1.5×，显存约 2×（9.3GB）；
  但每分钟产出的混合组更多、样本通过率 2.8×（33.8% vs 11.9%）。
- 备注：4B 截断率高于 2B（24.0% vs 17.9%），与计划里「长度诊断 384→768」相关，可后续按需做。

## 5. 产物与复现

- 汇总快照入库：`docs/v4_stage2_results/`（两次预检 JSON、6 个运行目录的 config/summary、
  compare-24.json、compare-120.json）。
- 逐份样本（生成文本、判题明细）在本机 `runs/v4_stage2/`（已加 .gitignore）与云端
  `/root/autodl-tmp/grpo_v4_0101/runs/v4_stage2/`，完整归档 `_scratch/v4-stage2-results.tar.gz`。
- 云端启动方式（本机发起的 SSH 判题桥，Git Bash 需 `MSYS_NO_PATHCONV=1`）：
  `python scripts/remote_v3.py --host connect.nmb2.seetacloud.com --port 45613 --key <key> --known-hosts <kh> --remote-dir /root/autodl-tmp/grpo_v4_0101 --remote-python /root/autodl-tmp/grpo_v3_1229_e1/.venv/bin/python --model-dir /root/autodl-tmp/models/Qwen3.5-4B --script scripts/stage2_apps_v4.py sample --subset 120 --out-dir /root/autodl-tmp/grpo_v4_0101/runs/v4_stage2`
- 复算：`python scripts/stage2_apps_v4.py compare --a <2B目录> --b <4B目录> --val-a <2B验证summary> --val-b <4B验证summary>`。

## 6. 下一步（按 4.0 计划）

- 阶段 3 采样策略对照：固定 4B、LoRA r=8、lr 5e-5、每步 4 题×4 答；先从训练池抽 32 题×4 答作共同起始，
  三组（A 均匀 / B 固定难度 / C 动态难度，权重 `1−p⁴−(1−p)⁴`、20% 探索）同状态分开训练；
  先 1 seed 三组各 30 分钟短训（1.5 卡时）可行后，再 3 组×3 seed×100 分钟（约 15 卡时）+ 独立评测。
- 正式训练前门禁：trainer.py 仍指 MBPP，需先做 APPS 题的小批训练冒烟（生成→判题→更新→保存→重载）；
  并确认 4B 在 3090 24GB 上的训练显存（bf16 9.3GB + LoRA 7.2M 参数 + 梯度检查点）。
- 可选：长度诊断（384→768，按计划对长短分层样本或截断题子集）；MBPP 旧题复核。
