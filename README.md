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

## 命令

| 命令 | 说明 | 状态 |
|---|---|---|
| `python -m budget --help` | 子命令一览 | 可用 |
| `python -m pytest -q` | 离线测试 | 可用 |
| `python -m budget prepare --dataset mbpp --config sanitized --seed 1224` | 获取数据、划分去重、分离题面与判题 | 可用 |
| `python -m budget simulate --seed 1224 --blocks 2` | 模拟闭环：选题、补采、判题、记账 | M4 |
| `python -m budget diagnose --run-id <id>` | 运行诊断 | M4 起 |
| `python -m budget pilot --tasks 10 --dry-run` / `--execute --run-id pilot10` | 10 题预实验 | 阶段 1 |
| `python -m budget judge --run-id pilot10 --backend isolated` | 批量判题 | 阶段 1 |
| `python -m budget train --arm E1 --seed 17 --updates 20 --run-id smoke17` | 单卡训练 | 阶段 2 |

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

## 目录结构

```text
grpo_budget/
├── README.md
├── pyproject.toml          包与命令入口、依赖分组
├── configs/                预实验 / 训练 / 评测 / 数据四套 TOML 配置（未知字段报错）
├── src/budget/
│   ├── __main__.py         命令分发（python -m budget）
│   ├── config.py           TOML 配置加载与严格校验
│   ├── data.py             获取、划分、签名、题面与判题分离（M2）
│   ├── policy.py           选题 A 与追加 B 的纯函数（M3 已实现）
│   ├── rollout.py          生成器：模拟 + 真实（M4 / 阶段 1）
│   ├── judge.py            判题后端：模拟 + 隔离（M4 / 阶段 1）
│   ├── trainer.py          优势、损失、更新、恢复（阶段 2）
│   └── eval.py             独立评测与指标聚合（阶段 1 起）
├── data/                   数据产物：manifest.json、prompts/、tests/、exclusions.csv、review.jsonl、raw/
├── tests/                  确定性样例与离线测试
└── runs/                   运行记录按编号落盘（不入库）
```

## 里程碑

- [x] M1 项目骨架：可安装、`--help`、配置加载、占位子命令、离线测试
- [x] M2 数据：`prepare`，三组 ID 与重复族无交叉
- [x] M3 决策：A/B 纯函数 + 两条手算路径
- [ ] M4 模拟闭环：`simulate` 可复现、预算守恒、账目可审计
- [ ] 阶段 1：接入 Qwen3.5-2B 与隔离判题，10 题预实验
- [ ] 阶段 2：固定 GRPO 训练器与 20 步试训
- [ ] 阶段 3：E0–E6 对照实验
- [ ] 阶段 4：报告与交付

## 约定

- 模拟与真实运行分开存放，互不覆盖；每次运行按编号落盘。
- 配置文件只允许出现约定的字段，未知字段直接报错（`budget/config.py`）。
- MBPP sanitized 为 CC BY 4.0：M2 起在 `data/manifest.json` 与仓库中保留作者与许可说明。
- 运行产物（权重、原始生成、日志）不入库。
