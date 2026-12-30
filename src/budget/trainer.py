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

2. 训练器在初始化 LoRA 前固定种子，按温度 1 的完整词表采样，记录实际采样概率。
   真实训练使用一次性断网容器判题。无信号批次只消耗采样预算，不计入更新目标。

3. recovery.pt 是同一运行最新的原子恢复点，独立的 cost.json 记录已花资源。
   checkpoints/step-N 保留按采样步编号的评测适配器和状态摘要。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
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
from budget.sandbox import require_isolation
from budget.run_store import (RunStore, adapter_digest, atomic_json, environment, seed_initialization,
                              signature, trainable_parameters)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

TRAIN_RUNS_DIR = REPO_ROOT / "runs" / "real"
PROMPTS_TRAIN = DATA_DIR / "prompts" / "train.jsonl"

# 策略版本号（写进 manifest / steps；每臂一个）
STRATEGY_VERSIONS = {f"E{i}": f"e{i}-v2" for i in range(1, 7)}

# E1：每个预算块含两道独立题，每題四份
TASKS_PER_BLOCK_E1 = 2
SAMPLES_PER_VISIT = 4

# 每步写入 steps.jsonl 的更新诊断字段（跳过无信号批次时保持同名字段为 None）
CLIP_FIELDS = ("clip_adv_tokens", "clip_clipped_tokens", "clip_frac",
               "clip_pos_tokens", "clip_pos_clipped", "clip_pos_frac",
               "clip_neg_tokens", "clip_neg_clipped", "clip_neg_frac")
LOGP_GAP_FIELDS = ("logp_gap_before", "logp_gap_after", "logp_gap_delta",
                   "logp_paired_gap_before", "logp_paired_gap_after", "logp_paired_gap_delta",
                   "logp_gap_groups", "logp_gap_correct", "logp_gap_wrong")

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


def masked_mean_logp(logp: "Any", mask: "Any") -> "Any":
    """一份回答在有效生成位置上的 token 平均对数概率。"""
    import torch

    m = mask.to(logp.dtype)
    return (logp * m).sum() / m.sum().clamp(min=1.0)


def clip_diagnostics(
    logp_new: "Any", logp_old: "Any", advantage: float | "Any", mask: "Any", *, clip_eps: float = 0.2
) -> dict[str, int]:
    """单份回答的裁剪计数：只在非零优势 token 上统计实际触发 clip 的方向。

    正优势且 ratio > 1 + clip_eps 或负优势且 ratio < 1 - clip_eps 时，PPO 裁剪项生效。
    零优势回答返回全零；不修改输入张量，也不产生梯度。
    """
    import torch

    counts = dict(adv_tokens=0, clipped=0, adv_pos_tokens=0, adv_pos_clipped=0,
                  adv_neg_tokens=0, adv_neg_clipped=0)
    if torch.is_tensor(advantage):
        advantage = float(advantage.detach().item())
    adv = float(advantage)
    valid = mask > 0
    n_valid = int(valid.sum().item())
    if n_valid == 0 or adv == 0.0:
        return counts
    ratio = torch.exp(logp_new.detach().float() - logp_old.detach().float())
    if adv > 0:
        hit = int(((ratio > 1.0 + clip_eps) & valid).sum().item())
        counts.update(adv_tokens=n_valid, clipped=hit, adv_pos_tokens=n_valid, adv_pos_clipped=hit)
    else:
        hit = int(((ratio < 1.0 - clip_eps) & valid).sum().item())
        counts.update(adv_tokens=n_valid, clipped=hit, adv_neg_tokens=n_valid, adv_neg_clipped=hit)
    return counts


def summarize_clip_diagnostics(counts: dict[str, int]) -> dict[str, Any]:
    """裁剪计数 -> steps.jsonl 字段（分母为零时比例记 None）。"""
    def frac(num: int, den: int) -> float | None:
        return num / den if den else None

    return {
        "clip_adv_tokens": counts["adv_tokens"],
        "clip_clipped_tokens": counts["clipped"],
        "clip_frac": frac(counts["clipped"], counts["adv_tokens"]),
        "clip_pos_tokens": counts["adv_pos_tokens"],
        "clip_pos_clipped": counts["adv_pos_clipped"],
        "clip_pos_frac": frac(counts["adv_pos_clipped"], counts["adv_pos_tokens"]),
        "clip_neg_tokens": counts["adv_neg_tokens"],
        "clip_neg_clipped": counts["adv_neg_clipped"],
        "clip_neg_frac": frac(counts["adv_neg_clipped"], counts["adv_neg_tokens"]),
    }


def reward_logp_gap(records: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """同批回答更新前后的正确-错误 token 平均对数概率差。

    records 每条含 group_id、reward、before、after（均为该回答的 token 平均 logp）。
    返回按回答汇总（pooled）与按题组配对（paired，同题内先配对再平均）的差值及 delta。
    """
    rows = [r for r in records if r.get("before") is not None and r.get("after") is not None]
    correct = [r for r in rows if float(r["reward"]) > 0]
    wrong = [r for r in rows if float(r["reward"]) <= 0]
    if not correct or not wrong:
        return None

    def mean(xs: list[float]) -> float:
        return math.fsum(xs) / len(xs)

    pooled_before = mean([r["before"] for r in correct]) - mean([r["before"] for r in wrong])
    pooled_after = mean([r["after"] for r in correct]) - mean([r["after"] for r in wrong])
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r["group_id"]), []).append(r)
    paired_before, paired_after = [], []
    for group in groups.values():
        c = [r for r in group if float(r["reward"]) > 0]
        w = [r for r in group if float(r["reward"]) <= 0]
        if c and w:
            paired_before.append(mean([r["before"] for r in c]) - mean([r["before"] for r in w]))
            paired_after.append(mean([r["after"] for r in c]) - mean([r["after"] for r in w]))
    paired_gap_before = mean(paired_before) if paired_before else None
    paired_gap_after = mean(paired_after) if paired_after else None
    return dict(
        logp_gap_before=pooled_before,
        logp_gap_after=pooled_after,
        logp_gap_delta=pooled_after - pooled_before,
        logp_paired_gap_before=paired_gap_before,
        logp_paired_gap_after=paired_gap_after,
        logp_paired_gap_delta=(paired_gap_after - paired_gap_before) if paired_before else None,
        logp_gap_groups=len(paired_before),
        logp_gap_correct=len(correct),
        logp_gap_wrong=len(wrong),
    )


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


def coverage_streams(seed: int, arm: str) -> dict[str, random.Random]:
    """首轮覆盖策略的随机流：sampler 与 E1 一致，另有候选/探索/平局流用于覆盖完成后。"""
    return {
        "sampler": random.Random(derive_seed(seed, "train-sampler", arm)),
        "candidate": random.Random(derive_seed(seed, "coverage-candidate", arm)),
        "explore": random.Random(derive_seed(seed, "coverage-explore", arm)),
        "tie": random.Random(derive_seed(seed, "coverage-tie", arm)),
    }


def coverage_order(seed: int, arm: str, pool: Sequence[int]) -> list[int]:
    """首轮覆盖用的打乱题序（同 seed/arm/题池确定，revisited 不改变顺序）。"""
    order = sorted({int(t) for t in pool})
    random.Random(derive_seed(seed, "coverage-order", arm)).shuffle(order)
    return order


def coverage_step_tasks(
    order: Sequence[int], seen: Sequence[int] | set[int], seed: int, step: int, count: int = 4
) -> tuple[list[int], set[int]]:
    """返回本采样步的 count 道题（未访问题优先，不足时从已访问题均匀补齐）。

    返回 (chosen, revisited)：revisited 是本步补入的已访问题集合。
    """
    seen_set = {int(t) for t in seen}
    unseen = [int(t) for t in order if int(t) not in seen_set]
    chosen = unseen[:count]
    revisited: set[int] = set()
    if len(chosen) < count:
        rest = [int(t) for t in order if int(t) not in chosen]
        rng = random.Random(derive_seed(seed, "coverage-fill", step))
        rng.shuffle(rest)
        fill = rest[:count - len(chosen)]
        revisited = set(fill)
        chosen.extend(fill)
    return chosen, revisited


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
    prior = {str(t): asdict(hist_view[t]) for t in cands}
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
                "candidates": cands, "prior": prior,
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
        "candidates": cands, "prior": prior,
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
        step: 完整采样步数，包含无信号批次
        optimizer_updates: 真实参数更新次数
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
    optimizer_updates: int = 0
    passes_total: int = 0
    history_samples: int = 0
    history_passes: int = 0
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


def _build_policy(model_dir: str | Path, cfg: dict[str, Any], dtype_name: str, device: str, seed: int):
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
    # 不继承权重目录可能附带的抑制词、强制输出和采样截断。
    base.generation_config = transformers.GenerationConfig()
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
    # 首次导入依赖或载入基座可能消耗随机数，适配器初始化前再次固定。
    seed_initialization(seed)
    model = get_peft_model(base, lora_cfg)
    if any("lora_" not in n for n in trainable_parameters(model)):
        raise RuntimeError("存在意外解冻的非 LoRA 参数")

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


def generation_settings(cfg, eos_id, pad_id):
    """显式选择温度 1、完整词表，禁止从模型目录继承截断或重复惩罚。"""
    if (cfg["temperature"], cfg["top_p"], cfg["top_k"]) != (1.0, 1.0, 0):
        raise ValueError("当前训练协议要求 temperature=1、top_p=1、top_k=0")
    return dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                num_beams=1, max_new_tokens=int(cfg["max_new_tokens"]), use_cache=True,
                pad_token_id=pad_id, eos_token_id=eos_id, return_dict_in_generate=True,
                output_scores=True)


def _generate_one(model, tokenizer, chat_text, sample_seed, settings, device):
    """取实际抽样分布的旧 logp。只留下选中 token 的概率，不保留整个词表。"""
    import torch

    torch.manual_seed(sample_seed)
    enc = tokenizer(chat_text, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    mask = enc.get("attention_mask")
    model.eval()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=mask.to(device) if mask is not None else None,
                             **settings)
        completion = out.sequences[0, ids.shape[1]:]
        if not len(completion) or len(out.scores) != len(completion):
            raise RuntimeError("生成 token 和采样概率长度不匹配")
        # scores[i] 是抽样前处理完的 [1, vocab] 分数。逐位置 gather，避免复制 [T, vocab]。
        logps = torch.stack([
            torch.log_softmax(scores[0].float(), dim=-1).gather(0, completion[i:i+1])[0]
            for i, scores in enumerate(out.scores)
        ])
        if not torch.isfinite(logps).all():
            raise RuntimeError("采样策略概率非有限")
        old = logps.tolist()
    result = completion.tolist()
    length, truncated = completion_stats(result, settings["eos_token_id"], settings["max_new_tokens"])
    return dict(prompt_ids=ids[0].tolist(), completion_ids=result, old_logps=old,
                text=tokenizer.decode(result, skip_special_tokens=True), prompt_tokens=ids.shape[1],
                completion_tokens=length, truncated=truncated,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2))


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


def _update(model, optimizer, samples, cfg, device, version):
    """同一策略的一批只做一次反传累积和一次优化。返回的计数按实际分组计算。"""
    import torch

    if (len(samples) != 16 or len({s["sample_uid"] for s in samples}) != 16
            or any(s["policy_version"] != version for s in samples)):
        raise RuntimeError("训练批样本缺失、重复或跨策略版本")
    gids = [s["group_id"] for s in samples]
    rewards = [s["reward"] for s in samples]
    adv = compute_advantages(rewards, gids, eps=cfg["advantage_eps"])
    weights = group_weights(gids)
    groups = Counter(gids)
    if any(n not in (4, 8) for n in groups.values()):
        raise RuntimeError("组长必须是 4 或 8")
    mixed = len({g for g, a in zip(gids, adv) if a != 0})
    info = dict(samples=len(samples), passes=int(sum(rewards)), reward_mean=sum(rewards)/len(samples),
                groups=len(groups), mixed_groups=mixed, all_same_groups=len(groups)-mixed,
                nonzero_adv_frac=float((adv != 0).float().mean()),
                mixed_groups_per_100_samples=100*mixed/len(samples),
                skipped_no_signal=not has_signal(adv), loss=None, grad_norm_preclip=None,
                ratio_dev_step1=None, ratio_dev_max=None, lr=optimizer.param_groups[0]["lr"],
                **{k: None for k in CLIP_FIELDS}, **{k: None for k in LOGP_GAP_FIELDS})
    for s, a, w in zip(samples, adv.tolist(), weights):
        s.update(advantage=a, answer_weight=w, group_size=groups[s["group_id"]])
    if info["skipped_no_signal"]:
        return info

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = max_dev = 0.
    clip_counts = dict(adv_tokens=0, clipped=0, adv_pos_tokens=0, adv_pos_clipped=0,
                       adv_neg_tokens=0, adv_neg_clipped=0)
    direction_rows = []
    for s in samples:
        p, c = s["prompt_tokens"], s["completion_tokens"]
        ids = torch.tensor([s["prompt_ids"] + s["completion_ids"]], device=device, dtype=torch.long)
        if p + c != ids.shape[1] or len(s["old_logps"]) != c or not p or not c:
            raise RuntimeError("采样序列、概率和掩码长度不匹配")
        # [P-1:P+C-1] 对应 [P:P+C]，不含提示和填充，保留真实 EOS。
        new = _positions_logprobs(model, ids, p, c)
        old = torch.tensor(s["old_logps"], device=device, dtype=torch.float32)
        dev = float((torch.exp(new.detach()-old) - 1).abs().max())
        if not math.isfinite(dev):
            raise RuntimeError("新旧概率比非有限，未执行更新")
        max_dev = max(max_dev, dev)
        mask = completion_mask(p + c, p, c)[p-1:p+c-1].to(device)
        loss = answer_loss(new, old, s["advantage"], mask, clip_eps=cfg["clip_eps"])
        (loss * s["answer_weight"]).backward()
        total_loss += float(loss.detach()) * s["answer_weight"]
        if s["advantage"] != 0:
            counts = clip_diagnostics(new, old, s["advantage"], mask, clip_eps=cfg["clip_eps"])
            for key, value in counts.items():
                clip_counts[key] += value
            direction_rows.append(dict(
                group_id=s["group_id"], reward=float(s["reward"]),
                before=float(masked_mean_logp(new.detach(), mask)), after=None,
                ids=ids, prompt_tokens=p, completion_tokens=c, mask=mask))
    norm = torch.nn.utils.clip_grad_norm_(trainable_parameters(model).values(), cfg["max_grad_norm"],
                                         error_if_nonfinite=True)
    if not version:
        # 即使首个采样步全同奖跳过，也必须检查真正的首次更新。
        info["ratio_dev_step1"] = max_dev
        print(f"[train] 首次有效更新前 max|ratio-1|={max_dev:.3e}，梯度范数={float(norm):.6g}")
        if max_dev > cfg["clip_eps"]:
            print("[train] 警告：首次更新前已有概率比超出裁剪范围，请检查缓存和精度差异", file=sys.stderr)
    optimizer.step()
    if direction_rows:
        # 更新后用同一组回答重新打分；只读前向，不改参数、优化器或随机状态。
        with torch.no_grad():
            for row in direction_rows:
                after = _positions_logprobs(model, row["ids"], row["prompt_tokens"], row["completion_tokens"])
                row["after"] = float(masked_mean_logp(after, row["mask"]))
    info.update(loss=total_loss, grad_norm_preclip=float(norm), ratio_dev_max=max_dev,
                **summarize_clip_diagnostics(clip_counts))
    gap = reward_logp_gap(direction_rows)
    if gap:
        info.update(gap)
    return info


def _archive(store, state, model, rngs, pool, arm_cfg):
    """仅在适配器和元数据全部写完后才发布评测目录。"""
    from tempfile import mkdtemp
    root = store.root / "checkpoints"
    root.mkdir(exist_ok=True)
    target = root / f"step-{state.step}"
    index = store.root / "checkpoint_times.json"
    times = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    if target.exists():
        if load_state_file(target)[0] != state:
            raise RuntimeError("已存在同名但状态不同的评测检查点")
        if str(state.step) not in times:
            # 目录已发布、时间索引尚未落盘时进程中断，恢复后按较晚时间记账。
            times[str(state.step)] = store.elapsed()
            atomic_json(index, times)
        return
    with store.measure("save_s"):
        tmp = Path(mkdtemp(prefix=".pending-", dir=root))
        model.save_pretrained(str(tmp / "adapter"))
        save_state(tmp, state, expect={
            "histories_sha256": histories_sha256(state.histories),
            "streams": {name: sampler_fingerprint(r) for name, r in rngs.items()},
            "next_block_tasks": peek_next_block_tasks(arm_cfg, rngs, pool),
            "adapter_sha256": adapter_digest(model),
        })
        tmp.rename(target)
    store.flush_cost()
    times[str(state.step)] = store.elapsed()
    atomic_json(index, times)


class _BudgetExpired(Exception):
    """在派发下一批前触及时间上限。"""


def judge_backend(judge):
    if judge is None or isinstance(judge, IsolatedJudge):
        return "isolated"
    return getattr(judge, "backend", "injected-test-only")


def grade_completion(sample, judge, test):
    """训练与固定观测使用同一套解析、截断和基础设施错误处理。"""
    code, sample["parse_mode"] = parse_candidate_code(sample["text"])
    if sample["truncated"]:
        sample.update(status="truncated", reward=0., error_code="truncated", judge_elapsed_ms=0.)
        return
    res = judge.judge(code, test["test_imports"], test["test_list"])
    if res.status == "infra_error" or res.reward not in (0, 1):
        raise RuntimeError(f"判题 infra_error，题 {sample['task_id']}，步 {sample['step']}，"
                           f"种子 {sample['sample_seed']}，{res.error_code}")
    sample.update(status=res.status, reward=float(res.reward),
                  error_code=res.error_code, judge_elapsed_ms=res.elapsed_ms)


class _Sampler:
    """训练与历史共用一套生成、判题、实际开销记录逻辑。"""

    def __init__(self, store, model, tokenizer, device, settings, judge, tasks, tests, thinking, minutes,
                 strategy="uniform"):
        self.store, self.model, self.tokenizer = store, model, tokenizer
        self.device, self.settings, self.judge = device, settings, judge
        self.tasks, self.tests = tasks, tests
        self.thinking = thinking
        self.strategy = strategy
        self.deadline = minutes * 60 if minutes is not None else math.inf

    def check_time(self):
        if self.store.elapsed() >= self.deadline:
            raise _BudgetExpired

    def visit(self, state, block, tid, size, offset=0):
        history = block == -1
        prefix = "history_" if history else ""
        step = 0 if history else state.step + 1
        chat = _render_chat(self.tokenizer, self.tasks[tid], self.thinking)
        batch = []
        for slot in range(offset, offset+size):
            self.check_time()
            seed = (history_sample_seed(state.seed, tid, slot) if history else
                    train_sample_seed(state.seed, state.arm, step, block, tid, slot))
            with self.store.measure(prefix + "gen_s"):
                sample = _generate_one(self.model, self.tokenizer, chat, seed, self.settings, self.device)
            self.store.cost["generated"] += 1
            self.store.cost["tokens"] += sample["completion_tokens"]
            self.store.flush_cost()
            sample.update(stage="history" if history else "train", step=step, block=block,
                          task_id=tid, slot=slot, sample_seed=seed, policy_version=state.optimizer_updates,
                          strategy_version=STRATEGY_VERSIONS[state.arm])
            with self.store.measure(prefix + "judge_s"):
                grade_completion(sample, self.judge, self.tests[tid])
            batch.append(sample)
        return batch, int(sum(s["reward"] for s in batch))

    def _collect_coverage(self, state, arm_cfg, rngs, pool):
        """首轮覆盖策略：打乱遍历每题一次并训练，覆盖完成后按策略选题。"""
        step = state.step + 1
        hist = _histories_view(state)
        samples = []
        seen = {int(k) for k in state.histories}
        if len(seen) < len(pool):
            order = coverage_order(state.seed, state.arm, pool)
            tasks, revisited = coverage_step_tasks(order, seen, state.seed, step)
            for idx, tid in enumerate(tasks):
                self.check_time()
                block = idx // 2
                if idx % 2 == 0:
                    self.store.cost["blocks_started"] += 1
                gid = f"u{step:03d}-b{block}-v{idx % 2}"
                group, passes = self.visit(state, block, tid, 4)
                reason = "coverage_revisit" if tid in revisited else "coverage_shuffle"
                for s in group:
                    s.update(sample_uid=f"{gid}-s{s['slot']}", group_id=gid, visit_id=gid,
                             candidates=tasks, select_reason=reason, append_reason="disabled")
                hist[tid] = update_first_batch(hist.get(tid), passes)
                samples.extend(group)
            return samples, 0, {str(t): asdict(h) for t, h in hist.items()}

        if self.strategy == "coverage_uniform":
            cfg2 = dict(arm_cfg, selection="uniform_pair", mode=MODE_CUMULATIVE, append=False, history=False)
        else:
            cfg2 = dict(arm_cfg, selection="A", mode=MODE_FIXED, append=False, history=False)
        appends = 0
        for block in range(2):
            self.check_time()
            self.store.cost["blocks_started"] += 1

            def visit(tid, size, offset):
                return self.visit(state, block, tid, size, offset)

            result = run_ab_block(arm_cfg=cfg2, step=step, block_idx=block, hist_view=hist,
                                  rngs=rngs, pool_ids=pool, run_visit=visit)
            appends += int(result["append"])
            for s in result["records"]:
                first = s["visit_id"].endswith("-v0")
                s.update(candidates=result["candidates"], prior=result["prior"],
                         select_reason=result["select_reason1" if first else "select_reason2"],
                         append_reason=result["decision_reason"] or "disabled")
                samples.append(s)
        return samples, appends, {str(t): asdict(h) for t, h in hist.items()}

    def collect(self, state, arm_cfg, rngs, pool):
        """历史更新先存在局部副本；若预算中途耗尽，不提交半个采样步。"""
        if self.strategy != "uniform":
            return self._collect_coverage(state, arm_cfg, rngs, pool)
        step = state.step + 1
        hist = _histories_view(state)
        samples, appends = [], 0
        for block in range(2):
            self.check_time()
            self.store.cost["blocks_started"] += 1
            if arm_cfg["selection"] == "uniform_block":
                tasks = sample_block_tasks(pool, rngs["sampler"], arm_cfg["block_tasks"])
                for i, t in enumerate(tasks):
                    gid = f"u{step:03d}-b{block}-v{i}"
                    group, _ = self.visit(state, block, t, 8//len(tasks))
                    for s in group:
                        s.update(sample_uid=f"{gid}-s{s['slot']}", group_id=gid, visit_id=gid,
                                 candidates=tasks, select_reason="uniform", append_reason="disabled")
                    samples.extend(group)
            else:
                def visit(tid, size, offset):
                    return self.visit(state, block, tid, size, offset)

                result = run_ab_block(arm_cfg=arm_cfg, step=step, block_idx=block, hist_view=hist,
                                      rngs=rngs, pool_ids=pool, run_visit=visit)
                appends += int(result["append"])
                for s in result["records"]:
                    first = s["visit_id"].endswith("-v0")
                    s.update(candidates=result["candidates"], prior=result["prior"],
                             select_reason=result["select_reason1" if first else "select_reason2"],
                             append_reason=result["decision_reason"] or "disabled")
                    samples.append(s)
        return samples, appends, {str(t): asdict(h) for t, h in hist.items()}


def _public_samples(samples):
    # 只在本地 runs/real 下存储。提示内容可由题号、模板和分词器还原。
    return [{k: v for k, v in row.items() if k != "prompt_ids"} for row in samples]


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
    branch_from: str | Path | None = None,
    stop_after: int | None = None,
    max_blocks: int | None = None,
    time_budget_minutes: float | None = None,
    learnability: bool = False,
    extended_total_minutes: float | None = None,
    pool_ids: Sequence[int] | None = None,
    selection_strategy: str = "uniform",
    judge: Any | None = None,
) -> dict[str, Any]:
    """运行 E1–E6。updates 只计 optimizer.step，stop_after 使用采样步编号。"""
    import torch
    start = time.perf_counter()
    if arm not in ARM_CONFIGS:
        raise ValueError(f"未知 arm={arm!r}")
    if selection_strategy not in ("uniform", "coverage_uniform", "coverage_fixed"):
        raise ValueError(f"未知 selection_strategy={selection_strategy!r}")
    if selection_strategy != "uniform" and arm != "E1":
        raise ValueError("首轮覆盖策略仅用于 E1")
    if learnability and (arm != "E1" or updates != 20):
        raise ValueError("--learnability 仅用于 E1 的 20 次更新诊断")
    arm_cfg = ARM_CONFIGS[arm]
    cap = int(max_blocks if max_blocks is not None else cfg["max_blocks"])
    interval = int(cfg["checkpoint_every"])
    if updates < 1 or cap < 1 or interval < 1 or (stop_after is not None and stop_after < 1):
        raise ValueError("更新次数、预算块数、检查点间隔和暂停步号必须为正数")
    if time_budget_minutes is not None and not (0 < time_budget_minutes < math.inf):
        raise ValueError("time_budget_minutes 必须为有限正数")
    # 单独记录获准延长的诊断运行。原协议、已用时间、块数上限和更新目标不能重设。
    effective_minutes = time_budget_minutes
    if extended_total_minutes is not None:
        if (not learnability or resume_from is None or time_budget_minutes is None
                or not time_budget_minutes < extended_total_minutes < math.inf):
            raise ValueError("延长总时限仅适用于已有时间预算的 E1 诊断续跑，须大于原累计分钟数")
        effective_minutes = extended_total_minutes
    if (cfg["blocks_per_update"], cfg["samples_per_block"], cfg["micro_batch_size"]) != (2, 8, 1):
        raise ValueError("当前协议要求每步 2 块、每块 8 份、每次反传 1 份")
    if cfg["lora_dropout"] != 0 or cfg["kl_coef"] != 0 or not 0 < cfg["learning_rate"] < math.inf:
        raise ValueError("当前协议要求 LoRA dropout 与 KL 系数为零，学习率为有限正数")
    generation_settings(cfg, None, None)
    out_dir = Path(out_dir)
    branch_dir = Path(branch_from) if branch_from is not None else None
    if branch_dir is not None and resume_from is not None:
        branch_dir = None  # 已创建分支的续跑：按普通 resume 恢复，不重复复制
    if resume_from is None and branch_dir is None:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("运行目录非空，请使用新 run-id 或 --resume，避免覆盖旧实验")
    elif resume_from is not None:
        if not (out_dir / "recovery.pt").is_file() or not (out_dir / "cost.json").is_file():
            raise ValueError("缺少新协议恢复点或资源账本，无法续跑")
        spent = json.loads((out_dir / "cost.json").read_text(encoding="utf-8"))
        if spent.get("budget_extensions"):
            previous_limit = spent["budget_extensions"][-1]["to_minutes"]
            if extended_total_minutes is None or extended_total_minutes < previous_limit:
                raise ValueError("请显式指定上次获准的累计时限或更高的已授权总时限")
        if effective_minutes is not None and spent["elapsed_s"] >= effective_minutes * 60:
            raise ValueError("累计时间预算已经耗尽，不再加载模型")
    if judge is None:
        require_isolation()
        judge = IsolatedJudge()

    tasks = _load_task_inputs()
    tests, tests_version = load_tests_index()
    pool = sorted(tasks)
    if pool_ids is not None:
        # 少量题重复训练诊断：只在给定题号子集里采样（配置/账本/观测计划随之改变）
        chosen = sorted({int(t) for t in pool_ids})
        if not chosen or not set(chosen) <= set(pool):
            raise ValueError("pool_ids 必须是训练题号的非空子集")
        pool = chosen
    if len(pool) < 4 or not set(pool) <= tests.keys():
        raise DataError("题池不足 4 题或缺少训练题判题记录")
    if learnability:
        from budget.probe import make_plan
        plan = make_plan(seed, pool)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "bfloat16" if cfg["bf16"] else "float32"
    seed_initialization(seed)
    load_start = time.perf_counter()
    tokenizer, model, lora = _build_policy(model_dir, cfg, dtype, device, seed)
    digest = adapter_digest(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model).values(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    load_s = time.perf_counter() - load_start
    eos = _first_int(getattr(tokenizer, "eos_token_id", None))
    if eos is None:
        eos = _first_int(getattr(model.config, "eos_token_id", None))
    if eos is None:
        raise ValueError("未找到 EOS 标记")
    pad = _first_int(getattr(tokenizer, "pad_token_id", None))
    settings = generation_settings(cfg, eos, eos if pad is None else pad)
    protocol = dict(format="grpo_budget.train/2", command="train", run_id=run_id, arm=arm, seed=seed,
                    updates=updates, max_blocks=cap, time_budget_minutes=time_budget_minutes,
                    arm_config=arm_cfg, strategy_version=STRATEGY_VERSIONS[arm], train_config=cfg,
                    generation=settings, initial_adapter_sha256=digest, environment=environment(),
                    model_dir=str(Path(model_dir).resolve()), tests_version=tests_version,
                    data_sha256=signature([tasks, {t: tests[t] for t in pool}]),
                    chat_template_sha256=signature(getattr(tokenizer, "chat_template", None)))
    if learnability:
        protocol["probe"] = plan
        protocol["judge"] = judge_backend(judge)
    if pool_ids is not None:
        protocol["pool_ids"] = pool
    if selection_strategy != "uniform":
        protocol["selection_strategy"] = selection_strategy
    branch_source = None
    if resume_from is not None:
        saved_cfg_path = out_dir / "config.json"
        if saved_cfg_path.is_file():
            saved_cfg = json.loads(saved_cfg_path.read_text(encoding="utf-8"))
            if saved_cfg.get("branch_from"):
                protocol["branch_from"] = saved_cfg["branch_from"]
                branch_source = saved_cfg["branch_from"]
    if branch_dir is not None:
        src = branch_dir.resolve()
        for name in ("config.json", "recovery.pt", "cost.json"):
            if not (src / name).is_file():
                raise ValueError(f"分支源缺少 {name}：{src}")
        src_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
        payload = torch.load(src / "recovery.pt", map_location="cpu", weights_only=True)
        src_state = payload.get("state", {})
        if len(src_state.get("histories", {})) != len(pool):
            raise ValueError("分支源尚未完成首轮覆盖（histories 未覆盖整个题池）")
        if int(src_state.get("step", 0)) < 1:
            raise ValueError("分支源没有已提交的采样步")
        for key in ("format", "arm", "seed", "model_dir", "data_sha256", "tests_version",
                    "chat_template_sha256", "initial_adapter_sha256", "train_config", "generation"):
            if src_cfg.get(key) != protocol.get(key):
                raise ValueError(f"分支源配置不匹配：{key}")
        if src_cfg.get("pool_ids") != protocol.get("pool_ids"):
            raise ValueError("分支源题池不匹配")
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("分支运行目录必须不存在或为空")
        shutil.copytree(src, out_dir)
        branch_source = {"source_run_id": src_cfg.get("run_id"),
                         "source_protocol": payload.get("protocol"),
                         "boundary_step": int(src_state["step"])}
        protocol["branch_from"] = branch_source
        new_key = signature(protocol)
        cost_data = json.loads((out_dir / "cost.json").read_text(encoding="utf-8"))
        cost_data["protocol"] = new_key
        atomic_json(out_dir / "cost.json", cost_data)
        payload["protocol"] = new_key
        tmp_recovery = out_dir / "recovery.pt.tmp"
        torch.save(payload, tmp_recovery)
        tmp_recovery.replace(out_dir / "recovery.pt")
        for stale in ("manifest.json", "train_summary.json"):
            if (out_dir / stale).exists():
                (out_dir / stale).unlink()
        atomic_json(out_dir / "config.json", protocol)
        resume_from = out_dir
        if cost_data.get("budget_extensions"):
            previous_limit = cost_data["budget_extensions"][-1]["to_minutes"]
            if extended_total_minutes is None or extended_total_minutes < previous_limit:
                raise ValueError("请显式指定上次获准的累计时限或更高的已授权总时限")
        if effective_minutes is not None and cost_data["elapsed_s"] >= effective_minutes * 60:
            raise ValueError("累计时间预算已经耗尽，不再加载模型")
    store = RunStore(out_dir, resume_from, protocol, start)
    cost = store.cost
    cost["load_s"] += load_s
    rngs = arm_streams(seed, arm) if selection_strategy == "uniform" else coverage_streams(seed, arm)
    sampler = _Sampler(store, model, tokenizer, device, settings, judge, tasks, tests,
                       cfg["enable_thinking"], effective_minutes, strategy=selection_strategy)
    if resume_from is not None:
        with store.measure("restore_s"):
            state = TrainState.from_dict(store.restore(model, optimizer, rngs))
        if extended_total_minutes is not None:
            extensions = cost.setdefault("budget_extensions", [])
            old_limit = extensions[-1]["to_minutes"] if extensions else time_budget_minutes
            if old_limit != effective_minutes:
                extensions.append(dict(session=cost["sessions"], from_minutes=old_limit,
                                       to_minutes=effective_minutes, elapsed_s=store.previous,
                                       step=state.step, optimizer_updates=state.optimizer_updates))
            print(f"[train] 原累计时限 {time_budget_minutes:g} 分钟，本次获准累计 {effective_minutes:g} 分钟")
        print(f"[train] 恢复采样步 {state.step}，已更新 {state.optimizer_updates} 次，前次已用 {store.previous:.1f}s")
    else:
        state = TrainState(arm=arm, seed=seed, updates_total=updates)
        atomic_json(out_dir / "config.json", protocol)
        store.commit(state, model, optimizer, rngs)
    print(f"[train] {arm} seed={seed} lr={cfg['learning_rate']:g} 初始化={digest[:16]} 生成={settings}", flush=True)
    store.flush_cost()
    reason = None
    session_step = state.step
    try:
        if learnability and state.optimizer_updates in plan["updates"]:
            # 同时覆盖刚提交恢复点、但还未来得及发布观测检查点的中断。
            _archive(store, state, model, rngs, pool, arm_cfg)
        if arm_cfg["history"] and not state.history_done:
            # 按已提交题号恢复首轮进度，不用未完成的四份回答参与选题。
            for tid in pool:
                if str(tid) in state.histories:
                    continue
                records, wins = sampler.visit(state, -1, tid, 4)
                for s in records:
                    gid = f"h-t{tid}"
                    s.update(sample_uid=f"history-t{tid}-s{s['slot']}", visit_id=gid, group_id=gid,
                             select_reason="initial_history", append_reason="disabled",
                             candidates=[tid], group_size=4)
                state.histories[str(tid)] = asdict(update_first_batch(None, wins))
                state.history_passes += wins
                state.history_samples += len(records)
                state.history_done = len(state.histories) == len(pool)
                store.append("samples.jsonl", _public_samples(records))
                store.commit(state, model, optimizer, rngs)
            _archive(store, state, model, rngs, pool, arm_cfg)

        while state.optimizer_updates < updates:
            if stop_after is not None and state.step >= stop_after:
                reason = "stop_after"
                break
            sampler.check_time()
            if cost["blocks_started"] + 2 > cap:
                reason = "max_blocks"
                break
            before = cost.copy()
            initial_streams = {k: v.getstate() for k, v in rngs.items()}
            try:
                samples, appends, histories = sampler.collect(state, arm_cfg, rngs, pool)
            except _BudgetExpired:
                for k, stream in rngs.items():
                    stream.setstate(initial_streams[k])
                raise
            version = state.optimizer_updates
            with store.measure("update_s"):
                info = _update(model, optimizer, samples, cfg, device, version)
            state.histories = histories
            state.step += 1
            state.blocks_total += 2
            state.samples_total += len(samples)
            state.passes_total += info["passes"]
            if info["skipped_no_signal"]:
                state.skipped_no_signal += 1
            else:
                state.optimizer_updates += 1
            if device == "cuda":
                cost["peak_vram_bytes"] = max(cost["peak_vram_bytes"], torch.cuda.max_memory_allocated())
            row = dict(info, step=state.step, strategy_version=STRATEGY_VERSIONS[arm],
                       policy_version=version, optimizer_updates=state.optimizer_updates,
                       samples_total=state.samples_total, blocks_total=state.blocks_total,
                       skipped_total=state.skipped_no_signal, append_count=appends,
                       covered_tasks=len({s["task_id"] for s in samples}),
                       truncated=sum(s["status"] == "truncated" for s in samples),
                       timeouts=sum(s["status"] == "timeout" for s in samples), infra_errors=0,
                       vram_peak_bytes=cost["peak_vram_bytes"], elapsed_s=store.elapsed(),
                       generated_tokens_total=cost["tokens"],
                       **{key: cost[key]-before[key] for key in ("gen_s", "judge_s", "update_s")})
            store.append("samples.jsonl", _public_samples(samples))
            store.append("steps.jsonl", [row])
            store.commit(state, model, optimizer, rngs)
            milestone = (learnability and not info["skipped_no_signal"]
                         and state.optimizer_updates in plan["updates"])
            if state.step % interval == 0 or milestone:
                _archive(store, state, model, rngs, pool, arm_cfg)
            print(f"[train] 采样步 {state.step} | 更新 {state.optimizer_updates}/{updates} | "
                  f"通过 {row['passes']}/16 | 混合组 {row['mixed_groups']}/{row['groups']} | "
                  f"梯度 {row['grad_norm_preclip']} | 累计 {store.elapsed():.1f}s", flush=True)
    except _BudgetExpired:
        reason = "time_budget"
    except BaseException as exc:
        store.flush_cost()
        store.append("interruptions.jsonl", [dict(session=cost["sessions"], error=type(exc).__name__,
                                                  detail=str(exc)[:300], elapsed_s=cost["elapsed_s"],
                                                  generated=cost["generated"])])
        raise
    if state.step:
        _archive(store, state, model, rngs, pool, arm_cfg)
    store.flush_cost()
    timing = {k: round(cost[k], 6) for k in ("load_s", "restore_s", "save_s", "history_gen_s",
                                             "history_judge_s", "gen_s", "judge_s", "update_s")}
    timing["wall_s"] = cost["elapsed_s"]
    committed = state.samples_total + state.history_samples
    summary = dict(updates_done=state.optimizer_updates, updates_target=updates, stop_reason=reason,
                   optimizer_updates=state.optimizer_updates, sampling_steps=state.step,
                   blocks_total=state.blocks_total, samples_total=state.samples_total,
                   skipped_no_signal=state.skipped_no_signal, elapsed_s=cost["elapsed_s"],
                   pass_rate_last_steps=state.passes_total/state.samples_total if state.samples_total else None)
    hist = None
    if arm_cfg["history"]:
        hist = dict(tasks=state.history_samples//4, samples=state.history_samples, passes=state.history_passes,
                    pass_rate=state.history_passes/state.history_samples if state.history_samples else None,
                    gen_s=timing["history_gen_s"], judge_s=timing["history_judge_s"], complete=state.history_done)
    manifest = dict(summary, format="grpo_budget.run.manifest/2", kind="real", run_type="train",
                    run_id=run_id, arm=arm, seed=seed, strategy_version=STRATEGY_VERSIONS[arm],
                    selection_strategy=selection_strategy,
                    initial_adapter_sha256=digest, final_adapter_sha256=adapter_digest(model),
                    environment=protocol["environment"], generation=settings, time_budget_minutes=effective_minutes,
                    resumed_from=str(resume_from) if resume_from else None, resumed_at_step=session_step,
                    sessions=cost["sessions"], lora=lora, history=hist, timings=timing,
                    data=dict(pool_size=len(pool), tests_version=tests_version, sha256=protocol["data_sha256"]),
                    peak_vram_bytes=cost["peak_vram_bytes"],
                    ledger=dict(samples_total=state.samples_total, samples_expected=state.step*16,
                                blocks_total=state.blocks_total, blocks_started=cost["blocks_started"],
                                history_samples=state.history_samples, generated=cost["generated"],
                                generated_tokens=cost["tokens"], uncommitted_samples=cost["generated"]-committed,
                                balanced=state.samples_total == state.step*16 and cost["generated"] >= committed))
    if cost.get("budget_extensions"):
        manifest.update(original_time_budget_minutes=time_budget_minutes,
                        budget_extensions=cost["budget_extensions"])
    if branch_source is not None:
        manifest["branch_from"] = branch_source
    atomic_json(out_dir / "manifest.json", manifest)
    atomic_json(out_dir / "train_summary.json", summary)
    return {"state": state, "manifest": manifest, "summary": summary}


def cmd_train(args: argparse.Namespace) -> int:
    """`python -m budget train` 的入口（文档 09、10 节）。

    例：python -m budget train --arm E1 --seed 17 --updates 20 --run-id smoke17 --model-dir <权重目录>
    支持 E1–E6 六个臂；--time-budget-minutes T 为总时长预算（到点即停，记录真实步数）。
    参数非法、缺依赖、判题 infra_error 等：打印原因并返回 1。
    """
    try:
        cfg = config.load_config(CONFIGS_DIR / "train.toml")
        if getattr(args, "learning_rate", None) is not None:
            cfg["learning_rate"] = args.learning_rate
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
            learnability=getattr(args, "learnability", False),
        )
    except (config.ConfigError, DataError, ValueError, ImportError, RuntimeError, OSError) as exc:
        print(f"[train] 失败：{exc}", file=sys.stderr)
        return 1

    m = result["manifest"]
    t = m["timings"]
    print(
        f"[train] 完成：{m['arm']} 采样 {m['sampling_steps']} 步，更新 {m['updates_done']}/{m['updates_target']}（停止原因：{m['stop_reason']}）"
        f" | 块 {m['blocks_total']} | 份 {m['samples_total']} | 有效更新 {m['optimizer_updates']}"
        f" | 无信号跳过 {m['skipped_no_signal']}"
    )
    hist = m.get("history")
    hist_str = (
        f" | 首轮历史 {hist['samples']} 份（通过率 {hist['pass_rate']:.1%}）" if hist and hist["samples"] else ""
    )
    print(
        f"[train] 耗时：生成 {t['gen_s']}s 判题 {t['judge_s']}s 更新 {t['update_s']}s"
        f" 总 {t['wall_s']}s{hist_str}；峰值显存 {m['peak_vram_bytes'] / 2**30:.2f} GB"
    )
    print(f"[train] 产物目录：{out_dir}")
    return 0
