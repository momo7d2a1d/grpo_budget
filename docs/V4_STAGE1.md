# 4.0 第一阶段（本地准备）结果记录

2027-01-01。依据《项目二_GRPO_Budget_4.0_公开数据与训练实验计划》第一至二阶段里
「租卡前」的条目完成；**本阶段 0 GPU·h**，全部在本机 + 本机 Docker 隔离容器完成。

## 1. 原始数据（只读、按哈希固定）

| 来源 | 文件 | 大小 | 行数 | sha256 |
|---|---|---|---|---|
| HF `codeparrot/apps`（MIT） | train.jsonl | 107,101,272 B | 5,000（intro 2,639 / interview 2,000 / comp 361） | `45e82ef2…994cae` |
| HF `codeparrot/apps` | test.jsonl | 1,292,436,853 B | 5,000（intro 1,000 / interview 3,000 / comp 1,000） | `5b003a65…e760c` |
| HF `livecodebench/code_generation_lite`（release_v6，pin `0fe84c39…`） | test6.jsonl | 134,303,240 B | 175 | `bb4c364f…fd1f5` |

- 详细来源/修订号/时间见 `data/apps/raw_manifest.json`。raw 文件不入库（约 1.4GB），放
  `_scratch/apps_raw/`，可按 `source_url` 重下（本机直连 huggingface.co 需强制 IPv4：`curl -4`）。
- 数据卡许可：APPS = MIT；LiveCodeBench = CC。

## 2. 静态筛选（`scripts/prepare_apps_v4.py`）

**APPS 训练候选（官方 train 划分，仅 function 类）**

| 步骤 | 剩余 | 本步排除 |
|---|---:|---:|
| 读取入门级训练划分 | 2,639 | — |
| S2 有函数名 + 参考解 + ≥3 组配对输入输出 | 1,923 | 716（582 配对不足、134 非函数类/标准输入题） |
| S3 ≥3 组不同输入、同输入输出一致 | 1,923 | 0 |
| S4 入口签名/参考解参数个数匹配 | 1,923 | 0 |

与计划文档静态数字（1,917）的差异说明：
- 文档的 1,921/1,917（S3 排除 1、S4 排除 4）用更严格的规则没有复现；按
  「默认参数/`*args`/self 正确解析、任意一份参考解定义入口」复核，1,923 题全部通过
  名字与参数个数检查。
- 文档的 1,922 比这里少 1 题：Python 3.11 默认禁止把超过 4300 位的整数转成字符串/解析，
  #3028（factorial）的期望输出含 9131 位大整数，在默认限制下被当成坏 JSON 排掉；判题容器与
  脚本统一 `sys.set_int_max_str_digits(0)` 后它成为合法候选。**正式名单以沙盒回放为准**。

**APPS 测试候选（官方 test 划分，入门级）**

- 官方 test 入门级 1,000 题里 992 题是标准输入输出题、只有 8 题带 `fn_name`（来源：
  AtCoder/Codeforces/Kattis/LeetCode）——必须按计划里的「标准输入输出题另用适配器」实现
  stdin 协议后才够用。
- 静态筛选：function 8 → 7、stdin 618 → 617（同输入冲突 1、签名不符 1、无解/pairs<3 374）。

## 3. 判题适配（`src/budget/sandbox_runner.py` / `sandbox.py`）

在同一套一次性 Docker 容器（`--network none --read-only --user 65534 --cap-drop ALL
--memory 256m --cpus 1`）里新增两种协议，与 MBPP 断言协议并存：

1. **function 协议**（`run_isolated_cases`）：执行候选代码 → 顶层同名函数或
   `class Solution` 方法 → 逐条 `fn(*args)` 与期望值比较。比较规则：tuple 按 list；
   bool/None 类型严格；整数精确；浮点 `isclose(rel=1e-6, abs=1e-6)`；list/dict 递归；
   兼容 APPS 官方「期望值外多包一层 list」写法。参数适配模式依次尝试
   `strip_quotes`（只解码首尾带双引号的 JSON 字符串）→ `json_str` → `direct` →
   `strip_quotes_dict_int`（另在容器内把整数字串键还原为 int 键，对应 APPS 官方 JSON 键修正）。
2. **stdin 协议**（`run_isolated_stdin`）：逐用例替换 `sys.stdin`、以 `__name__=="__main__"`
   重新执行候选代码，收集 stdout 与期望输出按空白 token 比较（忽略行尾空格/空行），
   token 数相同且全为数字时按浮点容差比较。
3. 容器内统一 `sys.set_int_max_str_digits(0)`（允许大整数转字符串，如 Fibonacci 类题）。

## 4. 隔离沙盒回放（`scripts/replay_apps_v4.py`）

规则：每份参考解独立容器执行两次，两次都 passed 才入选；第一遍失败换下一份参考解
（最多 3 份）或下一适配模式；两遍不一致记不稳定并隔离。

| 划分 | 候选 | accepted | rejected | 容器运行次数 | 接受模式 |
|---|---:|---:|---:|---:|---|
| train | 1,923 | **1,915**（99.6%） | 8 | 4,022 | strip_quotes 1,908 + strip_quotes_dict_int 7 |
| test | 624 | **553** | 71 | 1,290 | stdin 549 + strip_quotes 4 |

排除分类（进 `data/apps/exclusions.csv`）：
- train 8：4 题参考解 `from fractions import gcd`（Python 3.8 旧 API，3.11 已移除）、
  2 题依赖 numpy（镜像无）、1 题参考解超 256MB 内存、1 题依赖 Codewars 预置全局变量
  `WORD_LIST`（数据缺预置代码）。
- test 71：29 题单题 I/O 字符数超 1,000,000（最大 44MB，存储/判题都不可行，`io_exceeds_cap`）；
  42 题参考解未通过——28 答案不符/多解不唯一、7 参考解顶层 `return`（官方 harness 会把
  代码包进函数执行，我们未采用该包装）、4 超时（10 秒）、3 异常（`typing.List` 未导入、
  测试参数结构异常等）。

## 5. 题族 / 跨库去重（`scripts/finalize_apps_v4.py`）

- 信号：链接完全相同、规范化题面完全相同、参考解 AST 完全相同、题面 token Jaccard ≥ 0.6
  （尺寸预筛 1.25 倍）。跨库对比 APPS train / APPS test / LiveCodeBench / MBPP 历史 546 题。
- 结果：精确信号命中 0；近似族 **36 个**（33 个 2 题、3 个 3–5 题），全部在各自池内
  （train 18、test 15、MBPP 2、LCB 1），**没有跨池同族**，训练侧因跨集重复被移除 0 题。
- 近似对人工复核：均为 Codewars 同系列/模板题（如 Nova polynomial、pattern、palindrome、
  add 系列）或同题不同版本（tv_remote、oddest），规则/示例不同，不算同一题；
  同族仅用于划分隔离（同一族整族进同一划分，本次覆盖 0 跨划分）。
- APPS 与 MBPP（546 题）近似对 ≥0.6 为 0；LCB 与 APPS 测试/训练近似对最高 0.56（AtCoder
  通用模板句），链接无重合。

## 6. 独立划分（seed 20270101，`data/apps/manifest.json`）

| 划分 | 题数 | 计划规模 | 来源/平台 |
|---|---:|---|---|
| train | 1,200 | 800–1,200 | Codewars 1,200 |
| validation | 175 | 150–200 | Codewars 175（题族原子抽样，未跨集） |
| reserve | 540 | — | 训练候选剩余（未冻结题面/测试，留作后续补采样） |
| test | 400 | 300–500 | atcoder.jp 233 / codeforces.com 164 / leetcode.com 3 |
| lcb | 175 | 100–200 | LiveCodeBench release_v6：atcoder 112 / leetcode 63；easy 43 / medium 52 / hard 80；stdin 112 / functional 63；2025-01-04 至 2025-04-06 |

- 冻结文件（`data/apps/`）：`prompts/{train,validation,test,lcb}.jsonl`（题面只含
  task_id/apps_id/kind/prompt/signature，无答案无测试，约 5.3MB，全部入库）；
  `tests/{train,validation,test}.jsonl`（function: `cases=[{args,expected}]` + `dict_int_keys`；
  stdin: `cases=[{input,output}]`；带 `tests_version=apps-v4-20270101`）。
- LCB 测试（`tests/lcb.jsonl.gz`，101MB，私有测试合计 6,537 例、282M 字符）体积大不入库，
  放 `_scratch/apps_work/frozen/`，可按 manifest 的 LCB 修订号/哈希重建。
  LCB 无参考解，无法做参考解回放，只做了结构一致性检查（题面/测试 175 对 175 对齐）。

## 7. 模型预检准备（GPU 阶段即可用）

- `src/budget/model_spec.py`：按官方 config.json 固定两款模型规格，`scripts/e1.py` 的
  `check_weights` 已改为走这里（2B 旧行为不变）：
  - Qwen3.5-2B：文本 24 层，vocab 248,320，hidden 2,048，eos 248,044，1 份 safetensors；
  - Qwen3.5-4B：文本 32 层，vocab 248,320，hidden 2,560，eos 248,044，2 份 safetensors（约 9.3GB）。
    两者聊天模板/分词器文件同名同大小（tokenizer.json 12.8MB），ModelScope `Qwen/Qwen3.5-4B`
    可取。
- `scripts/preflight_model_v4.py`：一次运行检查一款模型——官方配置/分片核验 → 分词器词表
  与 eos、聊天模板渲染 → 加载 bf16 + LoRA（train.toml）→ 保存 adapter 重载到新基座 →
  LoRA 权重与 logits 一致 → 贪心生成冒烟。**尚未在 GPU 上实跑**，租卡后第一件事就是它。

## 8. 复现命令

```bash
# 原始文件放 _scratch/apps_raw/{train.jsonl,test.jsonl} 与 _scratch/apps_raw/lcb_raw/test6.jsonl
python scripts/prepare_apps_v4.py --train-jsonl ../_scratch/apps_raw/train.jsonl --test-jsonl ../_scratch/apps_raw/test.jsonl
PYTHONPATH=src python scripts/replay_apps_v4.py --split train --workers 8
PYTHONPATH=src python scripts/replay_apps_v4.py --split test --workers 6 --io-cap-chars 1000000
PYTHONPATH=src python scripts/finalize_apps_v4.py
# GPU 机器上（第一款模型）：
python scripts/preflight_model_v4.py --model-dir /root/autodl-tmp/models/Qwen3.5-2B --out preflight_2b.json
python scripts/preflight_model_v4.py --model-dir /root/autodl-tmp/models/Qwen3.5-4B --out preflight_4b.json
```

## 9. 第二阶段（推理与测速）脚本已就绪（2027-01-01 追加）

- `data/apps/stage2_plan.json`：从冻结 APPS train（1,200 题）按题面字符长度三等分
  （short/medium/long 各 400）分层固定抽样，seed 20270101：**subset24 = 每层 8 题（24 题）；
  subset120 = 每层 40 题（120 题，含前 24）**，plan_sha256 `afe4b0b0…`。
- `scripts/stage2_apps_v4.py`（2B/4B 通用，`--stdio` 经 SSH 把判题送本机 Docker）：
  - `plan`：生成/复核抽样计划；
  - `sample`：题面用与 MBPP 相同的三行指令模板（`Write a Python 3 function...` + 题意 +
    签名），关闭思考，采样温度 1.0 / top-p 1 / top-k 0 / 重复惩罚 1 / max_new_tokens 384，
    同题序同随机种子（`derive_seed(seed,"v4-stage2",task_id,slot)`），每题 4 份，逐份判题，
    `samples.jsonl` 可断点续跑（`infra_error` 重跑、配置不一致报错），`summary.json` 给出
    全错/混合/全对、混合组/分钟（生成+判题合计分钟）、截断率、错误分布、token/s、加载耗时、
    峰值显存；
  - `validate`：APPS validation 175 题贪心（批量 8、左填充）每题 1 答，出验证通过率；
  - `compare --a <2B目录> --b <4B目录> [--val-a --val-b]`：只在两款模型都完成的同一批题上
    比较混合组/速度，统计全错→混合、混合→全对等 3×3 转移与决策提示；
  - `--task-ids-file` + `--max-new-tokens 768` 可做长度诊断（长短题分层样本或只复测截断题）。
- 判题桥：`ssh_judge` 新增 `apps-v4` 协议（请求只带候选代码 + 冻结测试记录指纹，本机
  以 `data/apps/tests/*.jsonl` 白名单核对后调 `AppsJudge`；回包带 `detail` 与判题耗时；
  行上限提高到 2MB 以容纳最大 505KB 的 train 用例）。`scripts/remote_v3.py` 新增
  `--script`（默认 `scripts/e1.py`；第二阶段传 `scripts/stage2_apps_v4.py`）。
- 租卡后顺序：`preflight_model_v4.py`（2B、4B 各一次，4B 需先下载约 9.3GB）→
  `remote_v3.py --script scripts/stage2_apps_v4.py sample --subset 24`（2B、4B）→
  看实测速度决定是否 `--subset 120` + `validate` → `compare`。
- 仍需 GPU 实跑验证：`preflight_model_v4.py`、`stage2_apps_v4.py sample/validate` 的
  加载/生成路径只在离线假模型测试中走过（11 项单测），真机首跑需盯日志。

## 10. 自检、修正与报告（2027-01-01 追加）

- **50 题分层抽查**（计划第 5 项检查）：`scripts/spot_check_apps_v4.py` 按题面长度三分层从冻结 train 1,200 题抽
  16/17/17=50 题，逐题看过题意、签名与隐藏测试类型 → `data/apps/spot_check_50.jsonl`（50/50 pass，含 4 条特殊说明：
  int→float 数值等价、含默认参数签名、int 键 dict 测试、空串/空矩阵边界）。
- **一键核对**：`PYTHONPATH=src python scripts/verify_v4_stage1.py` 共 74 项断言（raw 哈希、静态步骤、回放计数、
  排除表、prompt 字段白名单、文件 sha256、划分不相交、题族不跨划分、阶段二计划可复算、50 题抽查），全部通过。
- **核对中修的 bug**：验证集抽样是题族原子的，但 train/reserve 抽样曾按个体打散（fam-0002 2719/2941 被拆到
  train 与 reserve）。已改为剩余题族整族随机累积抽取（train=1,200 取整族后可能差 1–4 题，实际 1,200）并重跑
  finalize / 抽样计划 / 50 题抽查；当前题族 100% 不跨 train/validation/reserve。
- 报告：`docs/项目二_GRPO_4.0_预备工作报告.docx`（桌面副本同名），生成脚本
  `scripts/build_v4_prep_report_docx.py`（数字现场从 data/apps 产物读取并断言）。
- 本地测试最终 **249 passed + 3 skipped**（新增 4.0 相关 34 项）。

## 11. 上机前复核修复（2027-01-01，对照《GRPO4.0_上机前复核记录》）

复核记录在 `_scratch/review_preparation_0101/GRPO4.0_上机前复核记录.md`（对应提交 dc8ec30）。逐条处理：

1. **模型配置与分词器共用同一套校验值（阻塞）→ 已修**
   - 实测真实分词器（官方 2B/4B 文件）：len 248,077、最大 id 248,076、eos `<|im_end|>`=248,046、pad `<|endoftext|>`=248,044；
     模型配置 vocab_size=248,320（容量）、config eos_token_id=248,044。
   - `model_spec.py` 分开校验：`identify_model` 管模型配置；`verify_tokenizer(tok, spec)` 查词表大小/最大 id 不超容量、
     `<|im_end|>`↔EOS、`<|endoftext|>`↔模型配置 eos 映射；`verify_chat_template(tok, spec)` 查关闭思考可渲染、token 不越界、
     提示尾不是 EOS。`preflight_model_v4.py`、`stage2_apps_v4.py`、`e1.py` 预检共用。
   - 回归：Transformers 5.3.0（anaconda + 复核留下的 tf530 依赖路径）真实 2B/4B AutoTokenizer 均通过；
     `tokenizers` 离线文件视图测试（`tests/test_model_spec.py`，缺库时跳过）；错配/越界/映射不符均被拒绝。
2. **SSH 判题桥读取冻结测试中止（阻塞）→ 已修**
   - 已知最大整数 56,130 位（apps-tr-3028 期望输出 9,131 位、另一处 56,130 位）。新增 `budget/int_limits.py`：
     `MAX_INT_DIGITS = 200_000`（有限上限，保留 DoS 保护）；`apps_judge` 导入即生效（`ssh_judge`/`remote_v3` 入口同上），
     所有脚本与容器 runner 统一改为该有限值（不再用 0 关闭限制）。
   - 默认环境冷启动：`from budget.apps_judge import approved_apps_tests; print(len(...))` → **1,923 个不同指纹**
     （train+validation+test+test_func 共 1,925 条记录；其中 train 两对测试完全同构：3357/4188 find_dup、3710/4202
     ulam_sequence，指纹相同判题等价）。修复前该命令在 4300 位限制下抛 ValueError。
   - 真实本地入口冷启动（`ssh_judge.serve` + stdio 客户端 + 本机 Docker）：train `apps-tr-2651` 与 validation
     `apps-va-2845` 参考解 passed、错误代码 failed/missing_entry，SERVE_RC=0。真实 SSH 网络待新实例验证。
3. **恒定期望输出题（训练/评测前）→ 已隔离并重冻结**
   - Docker 复现：`apps-tr-3027 is_solved` 恒定返回 False → passed、True → failed（用例期望全 False）。
   - `finalize_apps_v4.py` 加质量过滤：16 道全部用例期望值相同的题（旧冻结 11 train + 2 validation + 3 reserve）
     写入排除表（stage=quality, reason=constant_expected_outputs）并从池中移除；重抽划分：
     **train 1200 / validation 175 / test_func 150 / reserve 374 / test 400 / lcb 175**；
     `tests_version` 升为 **apps-v4-20270101b**；plan 与 50 题抽查随之重生成并复核（新抽 44 题逐题看过）。
4. **标准输出整数被近似判对（训练/评测前）→ 已修**
   - `sandbox_runner._stdout_match`：期望 token 是整数字面量时必须逐字符精确（1000000 ≠ 1000001；期望 5 不认 5.0），
     仅期望 token 为浮点字面量时才用 isclose(1e-6)。回归单测覆盖。
5. **测试集全是 stdin、建议预留函数测试（训练/评测前）→ 已加 test_func**
   - 从 reserve 按题族整族锁定 150 题（seed 20270101+3），冻结 `prompts/test_func.jsonl` / `tests/test_func.jsonl`
     （前缀 `apps-tf-`），单独写进 manifest / splits / 判题白名单 / verify，与 400 题主测试分开报告。
6. **峰值显存与耗时口径（训练/评测前）→ 已修**
   - `stage2_apps_v4.py` 的 summary 新增：`peak_vram_gib`（整段运行到生成结束的峰值，`torch.cuda.max_memory_allocated()`
     在结束时读取）、`peak_vram_at_load_gib`、`end_to_end_seconds`（本次调用墙钟）、`judge_seconds_source`
     （--stdio 为本机回传 elapsed_ms，本地为容器计时）；生成/判题时间分项保留。
7. **trainer.py 仍指 MBPP、缺 APPS 真实训练冒烟 → 未处理（正式训练前门禁）**
   - 本次未改 trainer.py；24 题推理测速不受阻；正式 GRPO 训练前需用小批 APPS 题跑通 生成→判题→参数更新→保存→重载。
8. **报告勘误 → 已改**
   - 静态排除 957 → **1,092**（S2 1,090 + S3 1 + S4 1）；+ 回放 79 + 质量隔离 16 = 排除表 1,187 条。
   - 测试规模口径：4.0 相关测试函数 39 个 / pytest 采集 44 项（模型规格 5 个函数参数化出 10 项）。
   - `spot_check_50.jsonl` 每条加 `review_checks`（distinct_expected、signature_matches_entry、first_case_parses、
     回放依据）与复核备注；报告补 PowerShell 与 Bash 两种命令、提交号动态列出。
   - 回放容器运行次数：train 按题号保留末次 4,022 次（含全部重试 4,341 次）、test 1,290 次。
- 当前自检：`verify_v4_stage1.py` **98 项通过**；pytest **253 passed + 4 skipped**（加 tf530 依赖路径 254 passed + 3 skipped）。
