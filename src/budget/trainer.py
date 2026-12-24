"""GRPO 训练器（文档 08、09 节；阶段 2 实现 E1 基线）。

结构分三层：

1. 数学核心（纯 torch，可离线单测）：
   - compute_advantages：组内优势 A_i = (r_i - m) / (s + 1e-6)，s 是总体标准差（除以 n）；
     s == 0 时整组置零（同奖组贡献零）；同一 group_id 的 8 份补采算一组，共用同一组均值；
   - token_level_loss：ratio = exp(logp_new - logp_old)，
     loss_token = -min(ratio * A, clip(ratio, 0.8, 1.2) * A)（旧值、优势停止梯度）；
   - answer_loss：一份回答的损失 = token 级损失在有效生成位置上的均值；
   - group_weights / batch_loss：三层均值（有效位置 -> 组内回答 -> 题组），
     每份回答权重 1/(G·n_g)——4 份组与 8 份组题组等权，分块反传（micro_batch_size=1）等价于整批；
   - completion_mask：用前一个位置的 logits 预测当前 token；掩码只由真实长度决定
     （排除提示与填充、保留真实结束标记；PAD 与 EOS 同号也不会错）；
   - has_signal：整批优势全零 → 跳过优化器与学习率更新（仍计采样量、时间与历史）。

2. 训练器（只在云端构造；torch / transformers / peft 在函数里延迟导入）：
   - _build_policy：加载 Qwen3.5-2B（bf16，冻结基座 / 视觉塔 / mtp）+ LoRA（r=8, alpha=16,
     dropout=0）；先列出实际模块路径并断言只命中文本主干；打印目标层、排除项、可训练参数总量；
   - E1 采样器：每块均匀抽 2 道不同的题 × 每題 4 份（不看历史）；每份种子按
     （seed, 步, 块, 题号, 序号）派生；采样参数 0.8 / 0.95 / 20 / 384、关思考；
   - 判题：parse_candidate_code + 隔离判题后端（云端用受限子进程版）；truncated 按失败计 0；
     infra_error 立即抛错停止（先记录原因，保持账目）；
   - 一次更新：采样 -> 判题 -> 旧策略对数概率（更新前权重、温度 1 全分布、no_grad）
     -> 组内优势 -> 逐份带梯度前向算 logp_new -> 裁剪损失 -> 加权反传
     -> 梯度范数裁剪（记录未裁剪范数）-> AdamW；第 1 步记录首次更新前 ratio 偏差；
   - 记录：steps.jsonl（每步训练信号 + 耗时 + 显存）、samples.jsonl（每份样本明细）、
     config.json / manifest.json / train_summary.json。

3. 检查点 / 恢复 / 限额：
   - 每 checkpoint_every 步与结束/中断时写 checkpoints/step-N/：
     adapter/（LoRA 权重）+ optimizer.pt + state.json（步数、计数、历史表、恢复期望）+ rng.pt；
   - --resume 从最新检查点续跑并核对（步数 / 下一块候选 / 随机状态指纹 / 历史表指纹 / 剩余预算）；
   - --stop-after N 模拟中断；--updates / --max-blocks / --max-minutes 任一先到即停。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from budget import config
from budget.data import CONFIGS_DIR, DATA_DIR, REPO_ROOT, DataError
from budget.judge import IsolatedJudge, load_tests_index, parse_candidate_code
from budget.policy import (
    EXPLORE_RATE,
    MODE_CUMULATIVE,
    MODE_FIXED,
    TaskHistory,
    choose_from_pair,
    draw_candidates,
    should_append,
    update_append,
    update_first_batch,
)
from budget.rollout import _first_int, build_prompt, completion_stats, derive_seed
from budget.sandbox import run_isolated_subprocess

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

TRAIN_RUNS_DIR = REPO_ROOT / "runs" / "real"
PROMPTS_TRAIN = DATA_DIR / "prompts" / "train.jsonl"

# 策略版本号（写进 manifest / steps；每臂一个）
STRATEGY_VERSION_E1 = "e1-v1"
STRATEGY_VERSIONS: dict[str, str] = {
    "E1": "e1-v1", "E2": "e2-v1", "E3": "e3-v1",
    "E4": "e4-v1", "E5": "e5-v1", "E6": "e6-v1",
}

# E1：每个预算块含两道独立题，每題四份
TASKS_PER_BLOCK_E1 = 2
SAMPLES_PER_VISIT = 4

# 阶段 3 的实验臂配置（文档 10 节）：
#   selection: uniform_block（E1/E2：均匀从题池抽 block_tasks 道题，每题 4 或 8 份）
#              A（E3/E4/E6：抽 4 候选→两对→choose_from_pair 按 mode 选）
#              uniform_pair（E5：候选对里等概率随机选，即 explore_rate=1.0 的 choose_from_pair）
#   mode:      A 选题的打分模式（fixed=initial/4；cumulative=passed/attempts）
#   append:    是否启用追加 B（首题首批全错且 recent>0 → 补 4 份成 8 份组）
#   history:   是否需要首轮历史（E3–E6 每题 4 份探针，成本计入该臂预算）
ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "E1": {"selection": "uniform_block", "mode": None, "append": False, "history": False, "block_tasks": 2},
    "E2": {"selection": "uniform_block", "mode": None, "append": False, "history": False, "block_tasks": 1},
    "E3": {"selection": "A", "mode": MODE_FIXED, "append": False, "history": True},
    "E4": {"selection": "A", "mode": MODE_CUMULATIVE, "append": False, "history": True},
    "E5": {"selection": "uniform_pair", "mode": MODE_CUMULATIVE, "append": True, "history": True},
    "E6": {"selection": "A", "mode": MODE_CUMULATIVE, "append": True, "history": True},
}

# --run-id 只允许安全字符，防止写到运行根目录之外
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


# ===========================================================================
# 1. 数学核心（纯 torch；函数内 import torch，保证没装 torch 也能 import 本模块）
# ===========================================================================


def compute_advantages(
    rewards: Sequence[float], group_ids: Sequence[str], *, eps: float = 1e-6
) -> "Any":
    """组内优势 A_i = (r_i - m) / (s + 1e-6)（文档 08 节）。

    - 同一道题同一次访问（同一 group_id）为一组：8 份补采只要 group_id 相同，
      就共用同一组的均值 m 和标准差 s（禁止按 4 份固定切组）；
    - s 为总体标准差（除以 n）；s == 0（全对或全错）时整组优势置零；
    - 返回 float32 张量，长度 = 样本数。
    """
    import torch

    r = torch.as_tensor(rewards, dtype=torch.float32)
    advantages = torch.zeros_like(r)
    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(group_ids):
        by_group.setdefault(str(g), []).append(i)
    for idx in by_group.values():
        rg = r[idx]
        m = rg.mean()
        s = rg.std(unbiased=False)          # 总体标准差（除以组内回答数 n）
        if float(s) == 0.0:
            continue                         # 同奖组：整组优势保持 0
        advantages[idx] = (rg - m) / (s + float(eps))
    return advantages


def token_level_loss(
    logp_new: "Any", logp_old: "Any", advantage: "Any", *, clip_eps: float = 0.2
) -> "Any":
    """token 级裁剪损失（最小化方向，文档 08 节）。

    ratio = exp(logp_new - logp_old)
    loss_token = -min(ratio * A, clip(ratio, 1 - clip_eps, 1 + clip_eps) * A)
    旧概率与优势都停止梯度（detach），梯度只流向 logp_new。
    """
    import torch

    logp_old = logp_old.detach()
    adv = advantage.detach() if torch.is_tensor(advantage) else torch.as_tensor(advantage, dtype=logp_new.dtype)
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -torch.minimum(unclipped, clipped)


def answer_loss(
    logp_new: "Any", logp_old: "Any", advantage: "Any", mask: "Any", *, clip_eps: float = 0.2
) -> "Any":
    """一份回答的策略损失：token 级损失只在有效生成位置上取均值（第一层均值）。

    mask 为 1/0（有效生成位置：回答的 token，含真实结束标记；不含提示与填充）。
    """
    import torch

    tok = token_level_loss(logp_new, logp_old, advantage, clip_eps=clip_eps)
    m = mask.to(tok.dtype)
    return (tok * m).sum() / m.sum().clamp(min=1.0)


def completion_mask(seq_len: int, prompt_len: int, completion_len: int) -> "Any":
    """「预测位置」的掩码（长度 seq_len - 1，对应被预测的第 1..seq_len-1 个 token）。

    logits 的第 i 个位置预测第 i+1 个 token：只有被预测 token 落在
    [prompt_len, prompt_len + completion_len) 的位置才是有效生成位置。
    掩码只由真实长度决定、不看 token id —— PAD 与 EOS 同号也不会出错。
    """
    import torch

    positions = torch.arange(1, seq_len)   # 每个标签位置的「被预测 token 下标」
    valid = (positions >= prompt_len) & (positions < prompt_len + completion_len)
    return valid.to(torch.float32)


def group_weights(group_ids: Sequence[str]) -> list[float]:
    """每份回答的分组权重 g_i = 1 / (G · n_g)（三层均值的后两层）。

    G = 本题组更新里的组数，n_g = 该组回答数；Σ_i g_i = 1。
    4 份组与 8 份组题组等权；分块反传时把每份回答的损失乘以 g_i 再 backward 即可。
    """
    counts = Counter(str(g) for g in group_ids)
    n_groups = len(counts)
    return [1.0 / (n_groups * counts[str(g)]) for g in group_ids]


def batch_loss(answer_losses: Sequence["Any"], group_ids: Sequence[str]) -> "Any":
    """按分组权重把每份回答的损失合成批损失（= Σ_i g_i · L_i，微批量=1 的等价整批形式）。"""
    import torch

    weights = group_weights(group_ids)
    total = None
    for loss, w in zip(answer_losses, weights):
        term = loss * w
        total = term if total is None else total + term
    if total is None:
        return torch.zeros(())
    return total


def has_signal(advantages: "Any") -> bool:
    """整批是否有训练信号：有任何优势非零才算有（全零 → 跳过优化器与学习率更新）。"""
    import torch

    t = advantages if torch.is_tensor(advantages) else torch.as_tensor(advantages)
    return bool((t.abs() > 0).any())


def train_sample_seed(seed: int, arm: str, step: int, block_idx: int, task_id: int, slot: int) -> int:
    """训练采样时一份样本的随机种子（按 步/块/题号/序号 派生，63 位）。"""
    return derive_seed(seed, "train", arm, step, block_idx, task_id, slot) % (1 << 63)


def sample_block_tasks(pool_ids: Sequence[int], rng: random.Random, k: int = TASKS_PER_BLOCK_E1) -> list[int]:
    """均匀选题：从题池等概率抽 k 道不同的题（不看历史）。E1 每块抽 2 道，E2 每块抽 1 道。"""
    pool = sorted(set(int(t) for t in pool_ids))
    if len(pool) < k:
        raise ValueError(f"题池只有 {len(pool)} 道题，不够每块抽 {k} 道")
    return rng.sample(pool, k)


def history_sample_seed(seed: int, task_id: int, slot: int) -> int:
    """首轮历史（每题 4 份探针）的样本种子：同 seed 下 E3–E6 各臂共享同一份首轮历史。"""
    return derive_seed(seed, "history", task_id, slot) % (1 << 63)


def arm_streams(seed: int, arm: str) -> dict[str, random.Random]:
    """各臂的随机流。

    - uniform_block 臂（E1/E2）：只要 sampler（均匀抽题）；
    - A / A+B 臂（E3–E6）：candidate（抽 4 候选）/ explore（探索）/ tie（平局）。
    E1 的 sampler 种子派生与阶段 2 完全一致（同 seed 可复现 smoke17 的取样）。
    """
    cfg = ARM_CONFIGS[arm]
    if cfg["selection"] == "uniform_block":
        return {"sampler": random.Random(derive_seed(seed, "train-sampler", arm))}
    return {
        name: random.Random(derive_seed(seed, "train-stream", arm, name))
        for name in ("candidate", "explore", "tie")
    }


def peek_next_block_tasks(
    arm_cfg: dict[str, Any], rngs: dict[str, random.Random], pool_ids: Sequence[int]
) -> list[int]:
    """不消耗随机流状态地看一眼「下一块会涉及哪些题」（恢复核对用）。

    uniform_block 臂：下一块要抽的 block_tasks 道题；A/B 臂：下一块的 4 道候选。
    """
    if arm_cfg["selection"] == "uniform_block":
        clone = random.Random()
        clone.setstate(rngs["sampler"].getstate())
        return sample_block_tasks(pool_ids, clone, int(arm_cfg["block_tasks"]))
    clone = random.Random()
    clone.setstate(rngs["candidate"].getstate())
    return draw_candidates(pool_ids, clone, 4)


def _histories_view(state: TrainState) -> dict[int, TaskHistory]:
    """state.histories（JSON 友好的字符串键字典）-> choose_from_pair 要的 int 键 TaskHistory 视图。"""
    return {int(k): TaskHistory(**v) for k, v in state.histories.items()}


def run_ab_block(
    *,
    arm_cfg: dict[str, Any],
    step: int,
    block_idx: int,
    hist_view: dict[int, TaskHistory],
    rngs: dict[str, random.Random],
    pool_ids: Sequence[int],
    run_visit: Any,
) -> dict[str, Any]:
    """A / A+B 臂的一个预算块（8 份）：候选 → 选首题 → 首批 4 → B 决策 → 追加或换题 → 更新历史。

    流程（文档 07 节）：
    1. 候选流抽 4 道不同的题，按序分两对 (c0,c1) / (c2,c3)；
    2. 第一对按 A（或 E5 的均匀随机）选首题 t1 → run_visit 生成并判题首批 4 份 → passes1；
    3. 若启用 B：should_append(旧历史, passes1)：
       追加 → 再 run_visit 4 份（同一次访问、同组，共 8 份），histories[t1] = update_append(update_first_batch(...))；
       不追加 / B 关闭 → 从第二对选 t2 → run_visit 4 份 → 两题各 update_first_batch；
       先读上次结果、再决定、最后更新历史（旧历史对象 old1/old2 先取出）；
    4. 返回 {"records"(8 份，已标 visit_id/group_id/sample_uid), "append", "decision_reason",
       "select_reason1", "select_reason2", "touched_tasks"}；hist_view 被原地更新。

    run_visit(task_id, n_slots, slot_offset) 由调用方提供：真实训练里做「生成 + 判题」，
    返回 (records, passes)；测试里可注入假实现（离线验证决策序列）。
    """
    selection = arm_cfg["selection"]
    mode = arm_cfg["mode"]
    append_enabled = bool(arm_cfg["append"])
    explore_rate = 1.0 if selection == "uniform_pair" else EXPLORE_RATE

    cands = draw_candidates(pool_ids, rngs["candidate"], 4)
    pair1, pair2 = (cands[0], cands[1]), (cands[2], cands[3])

    sel1 = choose_from_pair(
        pair1, hist_view, mode,
        explore_rng=rngs["explore"], tie_rng=rngs["tie"], explore_rate=explore_rate,
    )
    t1 = sel1.task_id
    old1 = hist_view[t1]                       # 先取旧历史（决策必须基于本轮之前的结果）
    visit1 = f"u{step:03d}-b{block_idx}-v0"
    recs1, passes1 = run_visit(t1, SAMPLES_PER_VISIT, 0)
    for rec in recs1:
        rec["visit_id"] = visit1
        rec["group_id"] = visit1
        rec["sample_uid"] = f"{visit1}-s{rec['slot']}"

    decision_reason = None
    if append_enabled:
        decision = should_append(old1, passes1)
        decision_reason = decision.reason
        if decision.append:
            # 补原题四份：同一次访问（同组）共 8 份
            recs_app, append_passes = run_visit(t1, SAMPLES_PER_VISIT, 4)
            for rec in recs_app:
                rec["visit_id"] = visit1
                rec["group_id"] = visit1
                rec["sample_uid"] = f"{visit1}-s{rec['slot']}"
            hist_view[t1] = update_append(update_first_batch(old1, passes1), append_passes)
            return {
                "records": recs1 + recs_app,
                "append": True,
                "decision_reason": decision_reason,
                "select_reason1": sel1.reason,
                "select_reason2": None,
                "touched_tasks": [t1],
            }

    # 换题：从第二对按同一选题规则再选一题，两个独立的四份组
    sel2 = choose_from_pair(
        pair2, hist_view, mode,
        explore_rng=rngs["explore"], tie_rng=rngs["tie"], explore_rate=explore_rate,
    )
    t2 = sel2.task_id
    old2 = hist_view[t2]
    visit2 = f"u{step:03d}-b{block_idx}-v1"
    recs2, passes2 = run_visit(t2, SAMPLES_PER_VISIT, 0)
    for rec in recs2:
        rec["visit_id"] = visit2
        rec["group_id"] = visit2
        rec["sample_uid"] = f"{visit2}-s{rec['slot']}"
    hist_view[t1] = update_first_batch(old1, passes1)
    hist_view[t2] = update_first_batch(old2, passes2)
    return {
        "records": recs1 + recs2,
        "append": False,
        "decision_reason": decision_reason,
        "select_reason1": sel1.reason,
        "select_reason2": sel2.reason,
        "touched_tasks": [t1, t2],
    }


# ===========================================================================
# 2. 状态 / 检查点（state.json 的部分与 torch 无关，可离线单测）
# ===========================================================================


@dataclass
class TrainState:
    """训练进度状态（写进检查点的 state.json）。

    字段:
        arm: 实验臂（E1–E6）
        seed: 训练种子
        updates_total: 目标更新步数（--updates）
        step: 已完成的更新步数
        blocks_total: 已采样的预算块数
        samples_total: 已生成的回答份数（只算预算块里的；首轮历史单列）
        skipped_no_signal: 整批无信号、跳过优化器的次数
        histories: 历史表（task_id 字符串 -> TaskHistory 字典）；E3–E6 由首轮历史起步
        history_done: 首轮历史是否已建（E3–E6；恢复时避免重复花这笔钱）
    """

    arm: str
    seed: int
    updates_total: int = 20
    step: int = 0
    blocks_total: int = 0
    samples_total: int = 0
    skipped_no_signal: int = 0
    histories: dict[str, dict[str, int]] = field(default_factory=dict)
    history_done: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainState":
        return cls(**data)


def histories_sha256(histories: dict[str, dict[str, int]]) -> str:
    """历史表的短指纹（恢复核对用）。"""
    payload = json.dumps(histories, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def sampler_fingerprint(rng: random.Random) -> str:
    """采样随机流状态的短指纹（恢复核对用）。"""
    return hashlib.sha256(repr(rng.getstate()).encode("utf-8")).hexdigest()[:16]


def peek_block_tasks(rng: random.Random, pool_ids: Sequence[int], k: int = TASKS_PER_BLOCK_E1) -> list[int]:
    """不消耗 rng 状态地看一眼「下一块会抽到哪几道题」（恢复核对用）。"""
    clone = random.Random()
    clone.setstate(rng.getstate())
    return sample_block_tasks(pool_ids, clone, k)


def save_state(ckpt_dir: str | Path, state: TrainState, expect: dict[str, Any] | None = None) -> None:
    """写检查点的 state.json：{"state":..., "expect": 恢复时期望看到的值}。"""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {"state": state.to_dict(), "expect": expect or {}}
    (ckpt_dir / "state.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_state_file(ckpt_dir: str | Path) -> tuple[TrainState, dict[str, Any]]:
    """读检查点的 state.json，返回 (TrainState, expect)。"""
    payload = json.loads((Path(ckpt_dir) / "state.json").read_text(encoding="utf-8"))
    return TrainState.from_dict(payload["state"]), payload.get("expect", {})


# ===========================================================================
# 3. 训练器（云端构造；torch / transformers / peft 延迟导入）
# ===========================================================================


def _load_task_inputs(prompts_train: str | Path = PROMPTS_TRAIN) -> dict[int, dict[str, str]]:
    """读训练题面：task_id -> {"prompt", "signature"}。"""
    path = Path(prompts_train)
    if not path.exists():
        raise DataError(f"找不到 {path}；先运行 python -m budget prepare")
    out: dict[int, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[int(rec["task_id"])] = {"prompt": rec["prompt"], "signature": rec["signature"]}
    return out


def disable_hub_kernels() -> None:
    """关闭 transformers v5 的 hub kernels 机制（官方环境变量开关）。

    默认启用：加载模型时把部分层（如 Qwen3.5 的 GatedDeltaNet）换成 hub 内核；
    训练模式下它会联网校验内核仓库的「发布者信任状态」，网络不通（或没走
    trust_remote_code）就直接 ValueError。置 USE_HUB_KERNELS=0 后 transformers
    在 from_pretrained 里把 use_kernels 强制为 False，退回参考 PyTorch 实现
    （慢一些但正确，和预实验看到的 fallback 警告一致）。
    """
    os.environ.setdefault("USE_HUB_KERNELS", "0")


def _build_policy(model_dir: str | Path, cfg: dict[str, Any], dtype_name: str, device: str):
    """加载基座 + LoRA，并做「只命中文本主干」的检查（文档 09 节）。

    步骤：冻结基座全部参数（含视觉塔与 mtp）→ 按 lora_target_modules 的**叶名**列出实际命中的
    Linear 模块 → 剔除/拒绝 visual、mtp 与文本主干以外的命中 → 用命中模块的完整名做精确
    regex 传给 peft → 挂完再复查所有 lora_* 模块名。
    返回 (tokenizer, peft_model, lora_report)。
    """
    disable_hub_kernels()  # 必须在第一次 import transformers / from_pretrained 之前
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from budget.rollout import _load_model  # 复用 Auto 类加载（ImageTextToText -> CausalLM 回退）

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    base = _load_model(transformers, str(model_dir), getattr(torch, dtype_name))
    base.to(device)
    for param in base.parameters():
        param.requires_grad_(False)          # 冻结基座（含视觉塔与 mtp）

    leaves = list(cfg["lora_target_modules"])
    leaf_set = set(leaves)
    matched = [
        name for name, mod in base.named_modules()
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in leaf_set
    ]
    excluded = [n for n in matched if ("visual" in n.split(".")) or ("mtp" in n.split("."))]
    targets = [n for n in matched if n not in excluded]
    outsiders = [n for n in targets if "language_model" not in n]
    if not targets:
        raise RuntimeError("LoRA 目标层一个都没命中：检查 configs/train.toml 的 lora_target_modules")
    if outsiders:
        raise RuntimeError(f"LoRA 目标层命中文本主干以外的模块，停止：{outsiders[:5]}")

    pattern = "^(" + "|".join(re.escape(n) for n in targets) + ")$"
    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=pattern,
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)

    # 双保险：挂完后再扫一遍 lora 模块名，视觉塔 / mtp 绝不允许出现
    lora_mods = [n for n, _ in model.named_modules() if "lora_" in n]
    bad = [n for n in lora_mods if ("visual" in n.split(".")) or ("mtp" in n.split("."))]
    if bad:
        raise RuntimeError(f"LoRA 命中了视觉塔 / mtp，停止：{bad[:5]}")

    gc_ok = False
    if bool(cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            model.enable_input_require_grads()
            gc_ok = True
        except Exception:
            gc_ok = False
    model.config.use_cache = False

    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    total_params = int(sum(p.numel() for p in model.parameters()))
    frozen_visual = int(sum(p.numel() for n, p in base.named_parameters() if "visual" in n.split(".")))
    frozen_mtp = int(sum(p.numel() for n, p in base.named_parameters() if "mtp" in n.split(".")))

    lora_report = {
        "target_modules_config": leaves,
        "matched_modules": len(targets),
        "matched_examples": targets[:3] + targets[-2:],
        "excluded_non_text_matches": excluded,
        "lora_module_count": len(lora_mods),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": round(trainable_params / total_params, 6),
        "frozen_visual_params": frozen_visual,
        "frozen_mtp_params": frozen_mtp,
        "gradient_checkpointing": gc_ok,
        "dtype": dtype_name,
        "device": device,
    }
    print(
        f"[train] LoRA 命中 {len(targets)} 个线性层（{', '.join(sorted({n.split('.')[-1] for n in targets}))}）；"
        f"可训练参数 {trainable_params:,} / 总 {total_params:,}（{lora_report['trainable_ratio']:.4%}）；"
        f"排除非文本命中 {len(excluded)} 个；冻结含视觉塔 {frozen_visual:,} + mtp {frozen_mtp:,} 参数",
        flush=True,
    )
    return tokenizer, model, lora_report


def _render_chat(tokenizer: Any, task_info: dict[str, str], enable_thinking: bool) -> str:
    """把一道题渲染成聊天模板文本（用户消息 = build_prompt 的三行）。"""
    messages = [{"role": "user", "content": build_prompt(task_info["prompt"], task_info["signature"])}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError as exc:
        raise RuntimeError("聊天模板不接受 enable_thinking 参数：请确认 Qwen3.5 模板与 transformers>=5") from exc


def _generate_one(
    model: Any,
    tokenizer: Any,
    chat_text: str,
    sample_seed: int,
    cfg: dict[str, Any],
    device: str,
    eos_id: int | None,
    pad_id: int | None,
) -> dict[str, Any]:
    """用当前权重生成一份样本（固定生成权重：采样期间不更新）。"""
    import torch

    torch.manual_seed(sample_seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(sample_seed)
    enc = tokenizer(chat_text, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    prompt_tokens = int(input_ids.shape[1])

    model.eval()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(cfg["max_new_tokens"]),
            do_sample=True,
            temperature=float(cfg["temperature"]),
            top_p=float(cfg["top_p"]),
            top_k=int(cfg["top_k"]),
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    completion_ids = out[0, prompt_tokens:].tolist()
    text = tokenizer.decode(completion_ids, skip_special_tokens=True)
    completion_tokens, truncated = completion_stats(completion_ids, eos_id, int(cfg["max_new_tokens"]))
    return {
        "prompt_ids": input_ids[0].tolist(),
        "completion_ids": completion_ids,
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "truncated": truncated,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _positions_logprobs(model: Any, input_ids: "Any", prompt_len: int, completion_len: int) -> "Any":
    """completion 每个 token 的对数概率（温度 1、全词表分布，文档 08 节「新旧概率同口径」）。

    用前一个位置的 logits 预测当前 token：取 logits[prompt_len-1 : prompt_len+completion_len-1]。
    是否带梯度由调用处（torch.no_grad / 正常前向）决定。
    """
    import torch

    logits = model(input_ids=input_ids, use_cache=False).logits[0]
    sel = logits[prompt_len - 1: prompt_len + completion_len - 1]
    targets = input_ids[0, prompt_len: prompt_len + completion_len]
    logz = torch.log_softmax(sel.float(), dim=-1)
    return logz.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def _latest_checkpoint_dir(resume_from: str | Path) -> Path:
    """--resume 给的可能是运行目录，也可能是某个 step-N 目录；返回要加载的检查点目录。"""
    path = Path(resume_from)
    if (path / "state.json").exists():
        return path
    ckpts = sorted(
        (path / "checkpoints").glob("step-*"),
        key=lambda d: int(d.name.split("-")[1]),
    )
    if not ckpts:
        raise FileNotFoundError(f"{path} 下没有找到检查点（checkpoints/step-*）")
    return ckpts[-1]


def _load_adapter_weights(model: Any, ckpt_dir: Path) -> None:
    """把检查点里的 LoRA adapter 权重灌进已挂好 LoRA 的模型。"""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_file = ckpt_dir / "adapter" / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"找不到 adapter 权重：{adapter_file}")
    set_peft_model_state_dict(model, load_file(str(adapter_file)))


# ---------------------------------------------------------------------------
# 训练主流程
# ---------------------------------------------------------------------------


def run_training(
    *,
    arm: str,
    seed: int,
    updates: int,
    run_id: str,
    model_dir: str | Path,
    out_dir: str | Path,
    cfg: dict[str, Any],
    resume_from: str | Path | None = None,
    stop_after: int | None = None,
    max_blocks: int | None = None,
    time_budget_minutes: float | None = None,
    judge: Any | None = None,
) -> dict[str, Any]:
    """跑一次 GRPO 训练（E1–E6）并维护检查点/日志，返回 {"state", "manifest", "summary"}。

    参数:
        arm:        实验臂：E1 均匀 2题×4；E2 均匀 1题×8；E3 A(fixed)；E4 A(cumulative)；
                    E5 均匀+B；E6 A(cumulative)+B。
        seed:       训练种子（17 / 29 / 43）。
        updates:    目标更新步数。
        run_id:     运行编号（写进 config/manifest）。
        model_dir:  Qwen3.5-2B 权重目录。
        out_dir:    输出目录（runs/real/<run-id>/）。
        cfg:        configs/train.toml 解析后的配置。
        resume_from: 从检查点恢复（运行目录或 step-N 目录）。
        stop_after: 跑完第 N 步后停下并写检查点（模拟中断）。
        max_blocks: 预算块上限（默认 cfg["max_blocks"]=60）。
        time_budget_minutes: 总时长预算 T（分钟）——端到端计时（含加载/首轮历史/采样/判题/更新），
                    到点即停在下一批之前，记录真实步数。
        judge:      判题后端（IsolatedJudge 接口）；默认受限子进程版（云端训练用）。
    """
    import torch

    if arm not in ARM_CONFIGS:
        raise ValueError(f"未知 arm={arm!r}；支持 {sorted(ARM_CONFIGS)}")
    arm_cfg = ARM_CONFIGS[arm]
    selection = arm_cfg["selection"]
    strategy_version = STRATEGY_VERSIONS[arm]
    if updates < 1:
        raise ValueError(f"updates 必须 >= 1，收到 {updates}")
    blocks_per_update = int(cfg["blocks_per_update"])
    samples_per_block = int(cfg["samples_per_block"])
    if blocks_per_update != 2 or samples_per_block != 8:
        raise ValueError("需要 blocks_per_update=2、samples_per_block=8（每步 16 份）")
    if judge is None:
        judge = IsolatedJudge(runner=run_isolated_subprocess)

    t_start = time.perf_counter()  # 端到端计时（§11：含加载/首轮历史/采样/判题/更新）
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_inputs = _load_task_inputs()
    tests_by_task, tests_version = load_tests_index()
    pool_ids = sorted(task_inputs)
    missing_tests = [t for t in pool_ids if t not in tests_by_task]
    if missing_tests:
        raise DataError(f"这些题在 tests 文件里没有判题记录：{missing_tests[:5]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_name = "bfloat16" if bool(cfg.get("bf16", True)) else "float32"
    load_t0 = time.perf_counter()
    tokenizer, model, lora_report = _build_policy(model_dir, cfg, dtype_name, device)
    load_s = time.perf_counter() - load_t0
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    eos_id = _first_int(getattr(tokenizer, "eos_token_id", None))
    if eos_id is None:
        eos_id = _first_int(getattr(model.config, "eos_token_id", None))
    pad_id = _first_int(getattr(tokenizer, "pad_token_id", None))
    if pad_id is None:
        pad_id = eos_id
    enable_thinking = bool(cfg.get("enable_thinking", False))

    state = TrainState(arm=arm, seed=seed, updates_total=updates)
    rngs = arm_streams(seed, arm)
    resumed_from: str | None = None

    # ---------------- 恢复：从最新检查点加载模型/优化器/状态/随机流 ----------------
    if resume_from is not None:
        ckpt_dir = _latest_checkpoint_dir(resume_from)
        _load_adapter_weights(model, ckpt_dir)
        optimizer.load_state_dict(
            torch.load(ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=False)
        )
        state, expect = load_state_file(ckpt_dir)
        rng_payload = torch.load(ckpt_dir / "rng.pt", map_location="cpu", weights_only=False)
        for name, rng in rngs.items():
            key = f"{name}_state"
            if key in rng_payload:
                rng.setstate(rng_payload[key])
        if "torch_cpu" in rng_payload:
            torch.set_rng_state(rng_payload["torch_cpu"])
        if device.startswith("cuda") and rng_payload.get("torch_cuda"):
            try:
                torch.cuda.set_rng_state_all(rng_payload["torch_cuda"])
            except Exception:
                pass
        resumed_from = str(ckpt_dir)
        # 恢复核对：步数 / 计数 / 随机流 / 历史表 / 下一块候选 必须与检查点一致
        actual = {
            "step": state.step,
            "samples_total": state.samples_total,
            "blocks_total": state.blocks_total,
            "histories_sha256": histories_sha256(state.histories),
            "streams": {name: sampler_fingerprint(rng) for name, rng in rngs.items()},
            "next_block_tasks": peek_next_block_tasks(arm_cfg, rngs, pool_ids),
        }
        mismatch = {k: {"expect": expect.get(k), "actual": v} for k, v in actual.items() if expect.get(k) != v}
        if mismatch:
            raise RuntimeError(f"恢复核对不一致：{mismatch}")
        print(
            f"[train] 已恢复 {ckpt_dir}：step={state.step} samples={state.samples_total} "
            f"blocks={state.blocks_total} 下一块候选={actual['next_block_tasks']} | 核对一致 ✓",
            flush=True,
        )

    max_blocks_cap = int(max_blocks) if max_blocks is not None else int(cfg["max_blocks"])
    checkpoint_every = int(cfg["checkpoint_every"])
    clip_eps = float(cfg["clip_eps"])
    adv_eps = float(cfg["advantage_eps"])

    # ---------------- 输出文件 ----------------
    steps_path = out_dir / "steps.jsonl"
    samples_path = out_dir / "samples.jsonl"
    if resume_from is None:
        steps_path.write_text("", encoding="utf-8")          # 全新运行：重写
        samples_path.write_text("", encoding="utf-8")
    config_doc = {
        "command": "train",
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "updates": updates,
        "max_blocks": max_blocks_cap,
        "time_budget_minutes": time_budget_minutes,
        "stop_after": stop_after,
        "resume_from": str(resume_from) if resume_from else None,
        "strategy_version": strategy_version,
        "arm_config": arm_cfg,
        "train_config": cfg,
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _expect_snapshot() -> dict[str, Any]:
        """给恢复核对用的期望值（在写检查点那一刻计算）。"""
        return {
            "step": state.step,
            "samples_total": state.samples_total,
            "blocks_total": state.blocks_total,
            "histories_sha256": histories_sha256(state.histories),
            "streams": {name: sampler_fingerprint(rng) for name, rng in rngs.items()},
            "next_block_tasks": peek_next_block_tasks(arm_cfg, rngs, pool_ids),
        }

    def _save_checkpoint(step: int) -> Path:
        ckpt = out_dir / "checkpoints" / f"step-{step}"
        ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt / "adapter"))          # LoRA adapter
        torch.save(optimizer.state_dict(), ckpt / "optimizer.pt")
        rng_payload: dict[str, Any] = {f"{name}_state": rng.getstate() for name, rng in rngs.items()}
        rng_payload["torch_cpu"] = torch.get_rng_state()
        if device.startswith("cuda") and torch.cuda.is_available():
            rng_payload["torch_cuda"] = torch.cuda.get_rng_state_all()
        torch.save(rng_payload, ckpt / "rng.pt")
        save_state(ckpt, state, expect=_expect_snapshot())
        return ckpt

    def _judge_record(rec: dict[str, Any]) -> None:
        """parse_candidate_code -> 隔离判题 -> 奖励；infra_error 立即停机报错。"""
        code, parse_mode = parse_candidate_code(rec["text"])
        rec["parse_mode"] = parse_mode
        if rec["truncated"]:
            # 首版：截断固定按失败计 0（保留实际生成长度，仍留在分母里）
            rec.update(status="truncated", reward=0.0, error_code="truncated", judge_elapsed_ms=0.0)
            return
        test_rec = tests_by_task[rec["task_id"]]
        res = judge.judge(code, test_rec["test_imports"], test_rec["test_list"])
        if res.status == "infra_error":
            # 文档 05 节：infra_error 不算模型失败，停止该批更新并排查；成本已发生
            raise RuntimeError(
                f"判题出现 infra_error（{res.error_code}：{res.detail}）：按文档停止该批更新并排查"
            )
        rec.update(
            status=res.status, reward=float(res.reward),
            error_code=res.error_code, judge_elapsed_ms=float(res.elapsed_ms),
        )

    # ---------------- 首轮历史（E3–E6）：每题 4 份探针，成本计入本臂 ----------------
    history_info: dict[str, Any] | None = None
    hist_gen_s = hist_judge_s = 0.0
    if arm_cfg["history"] and not state.history_done:
        print(
            f"[train] 首轮历史：{len(pool_ids)} 题 × {SAMPLES_PER_VISIT} 份探针"
            "（E3–E6 共享起点；成本从第一份起计入本臂预算）",
            flush=True,
        )
        hist_samples = hist_passes = 0
        for i, tid in enumerate(pool_ids):
            chat_text = _render_chat(tokenizer, task_inputs[tid], enable_thinking)
            rows_hist: list[dict[str, Any]] = []
            g_t0 = time.perf_counter()
            for slot in range(SAMPLES_PER_VISIT):
                sseed = history_sample_seed(seed, tid, slot)
                gen = _generate_one(model, tokenizer, chat_text, sseed, cfg, device, eos_id, pad_id)
                rows_hist.append({
                    "sample_uid": f"history-t{tid}-s{slot}", "stage": "history",
                    "step": 0, "block": -1, "visit_id": f"h-t{tid}", "group_id": f"h-t{tid}",
                    "task_id": tid, "slot": slot, "sample_seed": sseed,
                    "prompt_tokens": gen["prompt_tokens"], "completion_tokens": gen["completion_tokens"],
                    "truncated": gen["truncated"], "elapsed_ms": gen["elapsed_ms"],
                    "text": gen["text"], "prompt_ids": gen["prompt_ids"], "completion_ids": gen["completion_ids"],
                })
            hist_gen_s += time.perf_counter() - g_t0
            j_t0 = time.perf_counter()
            for rec in rows_hist:
                _judge_record(rec)
            hist_judge_s += time.perf_counter() - j_t0
            passes = sum(1 for r in rows_hist if r["reward"] == 1.0)
            state.histories[str(tid)] = asdict(update_first_batch(None, passes))
            hist_passes += passes
            hist_samples += len(rows_hist)
            _append_jsonl(samples_path, [
                {k: v for k, v in r.items() if k not in ("prompt_ids", "completion_ids")} for r in rows_hist
            ])
            if (i + 1) % 20 == 0 or (i + 1) == len(pool_ids):
                print(f"[train] 首轮历史 {i + 1}/{len(pool_ids)} 题完成", flush=True)
        state.history_done = True
        history_info = {
            "tasks": len(pool_ids), "samples": hist_samples, "passes": hist_passes,
            "pass_rate": round(hist_passes / hist_samples, 4) if hist_samples else None,
            "gen_s": round(hist_gen_s, 1), "judge_s": round(hist_judge_s, 1),
        }
        print(
            f"[train] 首轮历史完成：{hist_samples} 份，通过率 {history_info['pass_rate']:.1%}，"
            f"生成 {hist_gen_s:.0f}s 判题 {hist_judge_s:.0f}s",
            flush=True,
        )
        saved = _save_checkpoint(0)  # 历史建完先落个检查点：中断后不必重花这笔钱
        print(f"[train] 历史检查点已写：{saved}", flush=True)

    # ---------------- 主循环 ----------------
    tot_gen = 0.0   # 训练采样（不含首轮历史）
    tot_judge = 0.0
    tot_update = 0.0
    stop_reason: str | None = None
    steps_rows: list[dict[str, Any]] = []
    last_ckpt_step: int | None = None

    while state.step < updates:
        # 限额：在派发新一批之前检查（时长预算 T / 预算块上限）
        if time_budget_minutes is not None and (time.perf_counter() - t_start) >= time_budget_minutes * 60.0:
            stop_reason = "time_budget"
            break
        if state.blocks_total + blocks_per_update > max_blocks_cap:
            stop_reason = "max_blocks"
            break
        step = state.step + 1

        # (1) 采样 + 判题
        step_gen = 0.0
        step_judge = 0.0
        samples: list[dict[str, Any]] = []
        append_count = 0

        if selection == "uniform_block":
            g_t0 = time.perf_counter()
            for block_idx in range(blocks_per_update):
                tasks = sample_block_tasks(pool_ids, rngs["sampler"], int(arm_cfg["block_tasks"]))
                n_per_task = samples_per_block // len(tasks)
                for visit_idx, tid in enumerate(tasks):
                    visit_id = f"u{step:03d}-b{block_idx}-v{visit_idx}"
                    chat_text = _render_chat(tokenizer, task_inputs[tid], enable_thinking)
                    for slot in range(n_per_task):
                        sseed = train_sample_seed(seed, arm, step, block_idx, tid, slot)
                        gen = _generate_one(model, tokenizer, chat_text, sseed, cfg, device, eos_id, pad_id)
                        samples.append({
                            "sample_uid": f"{visit_id}-s{slot}", "stage": "train",
                            "step": step, "block": block_idx,
                            "visit_id": visit_id, "group_id": visit_id,
                            "task_id": tid, "slot": slot, "sample_seed": sseed,
                            "prompt_tokens": gen["prompt_tokens"], "completion_tokens": gen["completion_tokens"],
                            "truncated": gen["truncated"], "elapsed_ms": gen["elapsed_ms"],
                            "text": gen["text"], "prompt_ids": gen["prompt_ids"], "completion_ids": gen["completion_ids"],
                        })
            step_gen = time.perf_counter() - g_t0
            j_t0 = time.perf_counter()
            for rec in samples:
                _judge_record(rec)
            step_judge = time.perf_counter() - j_t0
        else:
            # A / A+B 臂：每块走 run_ab_block（生成与判题用真实回调 run_visit）
            for block_idx in range(blocks_per_update):
                hist_view = _histories_view(state)

                def _run_visit(tid: int, n_slots: int, slot_offset: int, *, _step=step, _block=block_idx):
                    nonlocal step_gen, step_judge
                    chat_text = _render_chat(tokenizer, task_inputs[tid], enable_thinking)
                    recs: list[dict[str, Any]] = []
                    g_t = time.perf_counter()
                    for j in range(n_slots):
                        slot = slot_offset + j
                        sseed = train_sample_seed(seed, arm, _step, _block, tid, slot)
                        gen = _generate_one(model, tokenizer, chat_text, sseed, cfg, device, eos_id, pad_id)
                        recs.append({
                            "sample_uid": "", "stage": "train", "step": _step, "block": _block,
                            "visit_id": "", "group_id": "", "task_id": tid, "slot": slot, "sample_seed": sseed,
                            "prompt_tokens": gen["prompt_tokens"], "completion_tokens": gen["completion_tokens"],
                            "truncated": gen["truncated"], "elapsed_ms": gen["elapsed_ms"],
                            "text": gen["text"], "prompt_ids": gen["prompt_ids"], "completion_ids": gen["completion_ids"],
                        })
                    step_gen += time.perf_counter() - g_t
                    j_t = time.perf_counter()
                    for rec in recs:
                        _judge_record(rec)
                    step_judge += time.perf_counter() - j_t
                    passes = sum(1 for r in recs if r["reward"] == 1.0)
                    return recs, passes

                block_result = run_ab_block(
                    arm_cfg=arm_cfg, step=step, block_idx=block_idx,
                    hist_view=hist_view, rngs=rngs, pool_ids=pool_ids, run_visit=_run_visit,
                )
                for tid in block_result["touched_tasks"]:
                    state.histories[str(tid)] = asdict(hist_view[tid])
                samples.extend(block_result["records"])
                if block_result["append"]:
                    append_count += 1

        tot_gen += step_gen
        tot_judge += step_judge

        # (2) 优势 + 更新
        rewards = [float(s["reward"]) for s in samples]
        group_ids = [s["group_id"] for s in samples]
        advantages = compute_advantages(rewards, group_ids, eps=adv_eps)
        signal = has_signal(advantages)
        skipped = not signal
        loss_val: float | None = None
        grad_norm: float | None = None
        ratio_dev_step1: float | None = None
        update_s = 0.0

        if not skipped:
            upd_t0 = time.perf_counter()
            # 旧策略对数概率：更新前的权重（= 生成时权重），no_grad、温度 1 全分布、eval 模式
            model.eval()
            old_logps: list[Any] = []
            for s in samples:
                ids = torch.tensor([s["prompt_ids"] + s["completion_ids"]], dtype=torch.long, device=device)
                with torch.no_grad():
                    old_logps.append(_positions_logprobs(model, ids, s["prompt_tokens"], s["completion_tokens"]))

            # 逐份回答前向（micro_batch_size=1）+ 加权反传（1/(G·n_g) 保持题组等权）
            model.train()
            optimizer.zero_grad(set_to_none=True)
            weights = group_weights(group_ids)
            total_loss = 0.0
            for i, s in enumerate(samples):
                ids = torch.tensor([s["prompt_ids"] + s["completion_ids"]], dtype=torch.long, device=device)
                logp_new = _positions_logprobs(model, ids, s["prompt_tokens"], s["completion_tokens"])
                if step == 1:
                    dev = float((torch.exp(logp_new.detach() - old_logps[i]) - 1.0).abs().max())
                    ratio_dev_step1 = dev if ratio_dev_step1 is None else max(ratio_dev_step1, dev)
                # 掩码按标签位置（长度 L-1）算，再取与 logp 对齐的那一段：
                # logp 对应的是被预测 token 的下标 [P, P+C)，即标签位置 [P-1, P+C-1)
                full_mask = completion_mask(
                    s["prompt_tokens"] + s["completion_tokens"], s["prompt_tokens"], s["completion_tokens"]
                )
                mask = full_mask[s["prompt_tokens"] - 1: s["prompt_tokens"] + s["completion_tokens"] - 1].to(device)
                l_i = answer_loss(logp_new, old_logps[i], advantages[i], mask, clip_eps=clip_eps)
                (l_i * weights[i]).backward()
                total_loss += float(l_i.detach()) * weights[i]
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(cfg["max_grad_norm"])))
            optimizer.step()
            loss_val = total_loss
            update_s = time.perf_counter() - upd_t0
            tot_update += update_s

        # (3) 记账：历史已在块内更新；这里做计数与训练信号
        state.step = step
        state.blocks_total += blocks_per_update
        state.samples_total += len(samples)
        if skipped:
            state.skipped_no_signal += 1

        # 每次访问的通过数（组长可能 4 或 8）
        group_passes: list[tuple[int, int]] = []
        for vid in dict.fromkeys(s["visit_id"] for s in samples):
            grp = [s for s in samples if s["visit_id"] == vid]
            group_passes.append((sum(1 for s in grp if s["reward"] == 1.0), len(grp)))
        mixed_groups = sum(1 for p, n in group_passes if 0 < p < n)
        all_same_groups = sum(1 for p, n in group_passes if p in (0, n))
        nonzero_adv = int((advantages.abs() > 0).sum())
        vram_peak = int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else 0
        elapsed_s = round(time.perf_counter() - t_start, 1)
        row = {
            "step": step,
            "strategy_version": strategy_version,
            "passes": int(sum(rewards)),
            "samples": len(samples),
            "reward_mean": round(sum(rewards) / len(samples), 4),
            "nonzero_adv_frac": round(nonzero_adv / len(samples), 4),
            "mixed_groups": mixed_groups,
            "all_same_groups": all_same_groups,
            "groups": len(group_passes),
            "mixed_groups_per_100_samples": round(100.0 * mixed_groups / len(samples), 2),
            "covered_tasks": len({s["task_id"] for s in samples}),
            "append_count": append_count,
            "truncated": sum(1 for s in samples if s["status"] == "truncated"),
            "timeouts": sum(1 for s in samples if s["status"] == "timeout"),
            "infra_errors": 0,
            "skipped_no_signal": bool(skipped),
            "loss": None if loss_val is None else round(loss_val, 6),
            "grad_norm_preclip": None if grad_norm is None else round(grad_norm, 6),
            "lr": float(cfg["learning_rate"]),
            "ratio_dev_step1": ratio_dev_step1,
            "gen_s": round(step_gen, 2),
            "judge_s": round(step_judge, 2),
            "update_s": round(update_s, 2),
            "elapsed_s": elapsed_s,
            "vram_peak_bytes": vram_peak,
            "samples_total": state.samples_total,
            "blocks_total": state.blocks_total,
            "skipped_total": state.skipped_no_signal,
        }
        steps_rows.append(row)
        _append_jsonl(steps_path, [row])
        public_samples = [
            {k: v for k, v in s.items() if k not in ("prompt_ids", "completion_ids")} for s in samples
        ]
        _append_jsonl(samples_path, public_samples)

        loss_str = "跳过" if skipped else f"{loss_val:.4f}"
        grad_str = "—" if grad_norm is None else f"{grad_norm:.3f}"
        print(
            f"[train] 第 {step:2d} 步 | 通过 {row['passes']}/{len(samples)} | 非零优势 {nonzero_adv}/{len(samples)}"
            f" | 混合组 {mixed_groups}/{len(group_passes)} | loss {loss_str} | 未裁剪梯度范数 {grad_str}"
            f" | 生成 {step_gen:.1f}s 判题 {step_judge:.1f}s 更新 {update_s:.1f}s | 显存 {vram_peak / 2**30:.2f}GB",
            flush=True,
        )
        if step == 1 and ratio_dev_step1 is not None:
            print(
                f"[train] 第 1 步检查：首次更新前 ratio 最大偏差 {ratio_dev_step1:.3e}（应接近 1）；"
                f"可训练参数 {lora_report['trainable_params']:,}",
                flush=True,
            )

        # ---- 检查点：每 checkpoint_every 步 / 最后一步 / 模拟中断点 ----
        need_ckpt = (
            step % checkpoint_every == 0
            or step >= updates
            or (stop_after is not None and step >= stop_after)
        )
        if need_ckpt:
            saved = _save_checkpoint(step)
            last_ckpt_step = step
            print(f"[train] 检查点已写：{saved}", flush=True)
        if stop_after is not None and step >= stop_after:
            stop_reason = "stop_after"
            break

    # ---------------- 收尾：写 manifest / train_summary ----------------
    if state.step > 0 and last_ckpt_step != state.step:
        saved = _save_checkpoint(state.step)  # 比如 time_budget 停在非 checkpoint_every 倍数的一步
        print(f"[train] 收尾检查点已写：{saved}", flush=True)
    wall_s = time.perf_counter() - t_start
    peak_vram = int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else 0
    expected_samples = state.step * blocks_per_update * samples_per_block
    manifest = {
        "format": "grpo_budget.run.manifest/1",
        "run_type": "train",
        "kind": "real",
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "strategy_version": strategy_version,
        "updates_target": updates,
        "updates_done": state.step,
        "blocks_total": state.blocks_total,
        "samples_total": state.samples_total,
        "optimizer_updates": state.step - state.skipped_no_signal,
        "skipped_no_signal": state.skipped_no_signal,
        "stop_reason": stop_reason,
        "time_budget_minutes": time_budget_minutes,
        "elapsed_s": round(wall_s, 1),
        "resumed_from": resumed_from,
        "data": {
            "prompts_train": "data/prompts/train.jsonl",
            "pool_size": len(pool_ids),
            "tests_version": tests_version,
        },
        "lora": lora_report,
        "history": history_info,
        "timings": {
            "load_s": round(load_s, 2),
            "history_gen_s": round(hist_gen_s, 1),
            "history_judge_s": round(hist_judge_s, 1),
            "gen_s": round(tot_gen, 1),
            "judge_s": round(tot_judge, 1),
            "update_s": round(tot_update, 1),
            "wall_s": round(wall_s, 1),
        },
        "peak_vram_bytes": peak_vram,
        "ledger": {
            "samples_total": state.samples_total,
            "samples_expected": expected_samples,
            "blocks_total": state.blocks_total,
            "history_samples": int(history_info["samples"]) if history_info else 0,
            "balanced": state.samples_total == expected_samples,
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "updates_done": state.step,
        "updates_target": updates,
        "stop_reason": stop_reason,
        "optimizer_updates": state.step - state.skipped_no_signal,
        "blocks_total": state.blocks_total,
        "samples_total": state.samples_total,
        "skipped_no_signal": state.skipped_no_signal,
        "elapsed_s": round(wall_s, 1),
        "pass_rate_last_steps": None,
    }
    if steps_rows:
        summary["pass_rate_last_steps"] = round(
            sum(r["passes"] for r in steps_rows) / sum(r["samples"] for r in steps_rows), 4
        )
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"state": state, "manifest": manifest, "summary": summary}


# ===========================================================================
# 4. CLI 入口：python -m budget train
# ===========================================================================


def cmd_train(args: argparse.Namespace) -> int:
    """`python -m budget train` 的入口（文档 09、10 节）。

    例：python -m budget train --arm E1 --seed 17 --updates 20 --run-id smoke17 --model-dir <权重目录>
    支持 E1–E6 六个臂；--time-budget-minutes T 为总时长预算（到点即停，记录真实步数）。
    参数非法、缺依赖、判题 infra_error 等：打印原因并返回 1。
    """
    try:
        cfg = config.load_config(CONFIGS_DIR / "train.toml")
        if args.arm not in ARM_CONFIGS:
            raise ValueError(f"未知 --arm {args.arm}；支持 {sorted(ARM_CONFIGS)}")
        updates = int(args.updates)
        if updates < 1:
            raise ValueError(f"--updates 必须 >= 1，收到 {updates}")
        if not args.run_id or not _RUN_ID_RE.fullmatch(args.run_id):
            raise ValueError(f"--run-id 只允许字母数字和 _.-：{args.run_id!r}")
        if not args.model_dir:
            raise ValueError("--model-dir 必填（Qwen3.5-2B 权重目录）")
        out_root = Path(args.out_root) if args.out_root else TRAIN_RUNS_DIR
        out_dir = out_root / args.run_id
        result = run_training(
            arm=args.arm,
            seed=int(args.seed),
            updates=updates,
            run_id=args.run_id,
            model_dir=args.model_dir,
            out_dir=out_dir,
            cfg=cfg,
            resume_from=args.resume,
            stop_after=args.stop_after,
            max_blocks=args.max_blocks,
            time_budget_minutes=args.time_budget_minutes,
        )
    except (config.ConfigError, DataError, ValueError, ImportError, RuntimeError, OSError) as exc:
        print(f"[train] 失败：{exc}", file=sys.stderr)
        return 1

    m = result["manifest"]
    t = m["timings"]
    print(
        f"[train] 完成：{m['arm']} step {m['updates_done']}/{m['updates_target']}（停止原因：{m['stop_reason']}）"
        f" | 块 {m['blocks_total']} | 份 {m['samples_total']} | 有效更新 {m['optimizer_updates']}"
        f" | 无信号跳过 {m['skipped_no_signal']}"
    )
    hist = m.get("history")
    hist_str = (
        f" | 首轮历史 {hist['samples']} 份（通过率 {hist['pass_rate']:.1%}）" if hist else ""
    )
    print(
        f"[train] 耗时：生成 {t['gen_s']}s 判题 {t['judge_s']}s 更新 {t['update_s']}s"
        f" 总 {t['wall_s']}s{hist_str}；峰值显存 {m['peak_vram_bytes'] / 2**30:.2f} GB"
    )
    print(f"[train] 产物目录：{out_dir}")
    return 0
