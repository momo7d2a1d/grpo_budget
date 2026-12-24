"""无 GPU 的模拟闭环（文档 03/05/07/12 节；M4）。

把「抽候选 -> A 选题 -> mock 生成 -> mock 判题 -> B 追加/换题 -> 更新历史 -> 记账 -> 落盘」
串起来，用确定性的模拟世界验证策略、预算与账目：不加载模型、不出网、不需要 GPU。

模拟世界（mock world）：
- 每道题有一个隐藏通过率 p(task)（由 seed 与题号派生，落在 0.1..0.9）；
- 每份样本的对错由 (seed, tag, "outcome", 题号, 访问序号, 组内序号) 派生的随机流决定；
- 同一组输入（seed、blocks、tag）完全可复现；换 tag 相当于换一个模拟世界；
- 默认 tag = "mock-v779"：这是挑过的模拟世界标签——在 seed=1224、blocks=2 的默认演示里，
  两块正好走到文档 07 节的两条手算路径：第 1 块「全错且上次有成功 -> 补原题四份」
  （757：旧 1/4 -> 首批 0/4 -> 追加 1/4，得 1/8，累计 2/12、recent 归 0），
  第 2 块「上次和本轮都全错 -> 换题」（757 又 0/4 -> 换到 796 得 2/4）。

每次运行的产物（默认 runs/sim/<run_id>/；真实运行以后放 runs/real/，互不覆盖）：
- config.json    解析后的参数（seed / blocks / 模式 / 探索率 / 策略版本 / 模拟世界标签）
- manifest.json  题池大小、预算与账目、文件清单
- events.jsonl   每份样本一行：attempt_id、访问编号、策略版本、候选题、旧历史、
                 决策原因、组长、奖励、生成长度、耗时、错误码
- metrics.csv    每块一行：路径、首题/次题、首批通过数、追加与否、总通过数

账目约定：
- 本次运行的账只统计预算块里的样本：blocks 块 × 8 份 = 8*blocks 份；
- 首轮历史（每题 4 份探针）是各组共享的起点（文档 10 节「共同初始化」），另行记录、
  不计入本次预算；
- 「账目不平」——attempt_id 重复、每块不是 8 份、组长与份数对不上、状态与奖励矛盾、
  块内策略版本不一致——一律报错（LedgerError / 非零退出码）。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from budget.data import DATA_DIR, REPO_ROOT, DataError
from budget.judge import STATUS_INFRA_ERROR, JudgeResult, MockJudge
from budget.policy import (
    BLOCK_SIZE,
    CANDIDATES_PER_BLOCK,
    EXPLORE_RATE,
    FIRST_BATCH_SIZE,
    MODE_CUMULATIVE,
    PolicyError,
    TaskHistory,
    choose_from_pair,
    draw_candidates,
    should_append,
    update_append,
    update_first_batch,
)
from budget.rollout import MockRollout, RolloutSample, derive_seed

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 策略版本号：写进每条事件；同一预算块的 8 份必须是同一版本（文档 07 节）
STRATEGY_VERSION = "ab-v1"

# 默认的模拟世界标签（见模块说明：让 seed 1224、2 块正好覆盖两条手算路径）
MOCK_TAG = "mock-v779"

# 默认运行目录：runs/sim/（模拟）；真实运行以后放 runs/real/
RUNS_DIR = REPO_ROOT / "runs" / "sim"

# 训练题池：M2 prepare 的产出
POOL_FILE = DATA_DIR / "prompts" / "train.jsonl"

# metrics.csv 的列（每块一行）
METRIC_COLUMNS = [
    "block",
    "path",
    "first_task",
    "first_select_reason",
    "first_batch_passes",
    "append_decision",
    "append_passes",
    "second_task",
    "second_select_reason",
    "second_passes",
    "group_len",
    "samples",
    "total_passes",
]

# 状态 -> 期望奖励（账目核对用，来自文档 05 节表）
_EXPECTED_REWARD = {
    "passed": 1.0,
    "failed": 0.0,
    "timeout": 0.0,
    "truncated": 0.0,
    "infra_error": None,
}


class LedgerError(RuntimeError):
    """账目不平（份数、组长、奖励或 attempt_id 对不上）时抛出。"""


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def load_pool(pool_file: str | Path = POOL_FILE) -> list[int]:
    """读取训练题池的题号（data/prompts/train.jsonl 的 task_id 列）。"""
    pool_file = Path(pool_file)
    if not pool_file.exists():
        raise DataError(f"找不到题池 {pool_file}；先运行 python -m budget prepare")
    ids: list[int] = []
    for line in pool_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(int(json.loads(line)["task_id"]))
    return ids


def _make_streams(seed: int, tag: str) -> tuple[random.Random, random.Random, random.Random]:
    """三条独立的策略随机流：候选抽取 / 探索 / 平局（文档 07 节要求三者独立）。"""
    return (
        random.Random(derive_seed(seed, tag, "stream", "candidate")),
        random.Random(derive_seed(seed, tag, "stream", "explore")),
        random.Random(derive_seed(seed, tag, "stream", "tie")),
    )


def _collect_batch(
    rollout: MockRollout,
    judge: MockJudge,
    task_id: int,
    access_idx: dict[int, int],
) -> list[tuple[RolloutSample, JudgeResult]]:
    """给一道题生成一批 4 份并判题，访问序号 +1。

    返回 [(样本, 判题结果)] * 4（slot 0..3）。
    """
    idx = access_idx[task_id]
    out: list[tuple[RolloutSample, JudgeResult]] = []
    for slot in range(FIRST_BATCH_SIZE):
        sample = rollout.generate(task_id, idx, slot)
        out.append((sample, judge.judge(sample)))
    access_idx[task_id] = idx + 1
    return out


def _count_passes(batch: list[tuple[RolloutSample, JudgeResult]]) -> int:
    """一批样本里「通过」的份数（只有 passed 的奖励是 1.0）。"""
    return sum(1 for _sample, result in batch if result.reward == 1.0)


def _make_event(
    *,
    block: int,
    visit_id: str,
    slot: int,
    group_len: int,
    task_id: int,
    sample: RolloutSample,
    result: JudgeResult,
    old_history: TaskHistory,
    candidates: list[int],
    select_reason: str,
    append_decision: str | None,
    strategy_version: str,
) -> dict[str, Any]:
    """把一份样本的「决策依据 + 结果」整理成 events.jsonl 的一行。"""
    return {
        "attempt_id": f"{visit_id}-s{slot}",
        "block": block,
        "visit_id": visit_id,
        "task_id": task_id,
        "slot": slot,
        "group_len": group_len,                 # 组长：4 或 8（追加后合并成一组）
        "strategy_version": strategy_version,   # 策略版本（块内 8 份一致）
        "sample_seed": sample.sample_seed,      # 该份样本的派生种子
        "candidates": list(candidates),         # 本块的 4 道候选题
        "select_reason": select_reason,         # A 选题原因码
        "append_decision": append_decision,     # B 决策原因码（首题）；第二次访问为 None
        "old_history": asdict(old_history),     # 做决策时看到的旧历史（initial/recent/passed/attempts）
        "status": result.status,
        "reward": result.reward,
        "error_code": result.error_code,
        "completion_tokens": sample.completion_tokens,
        "elapsed_ms": round(sample.elapsed_ms + result.elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# 账目核对与事件读取
# ---------------------------------------------------------------------------


def verify_ledger(events: list[dict[str, Any]], blocks: int) -> list[str]:
    """核对账目：返回问题列表（空列表 = 账目平）。

    检查项：
    1. attempt_id 唯一（重复即不平）；
    2. 总份数 = blocks × 8，且每一块恰好 8 份，不出现预算外的块号；
    3. 每次访问（visit）的样本数 = 组长，组长 ∈ {4, 8}，块内组长之和 = 8；
    4. 同一块内策略版本一致（「块内八份回答必须使用同一策略版本」）；
    5. 状态与奖励一致：passed=1、failed/timeout/truncated=0、infra_error=None。
    """
    issues: list[str] = []

    counts = Counter(e["attempt_id"] for e in events)
    dup = sorted(k for k, c in counts.items() if c > 1)
    if dup:
        issues.append(f"attempt_id 重复：{dup[:5]}")

    expected_total = blocks * BLOCK_SIZE
    if len(events) != expected_total:
        issues.append(f"总份数 {len(events)} != blocks×8 = {expected_total}")

    by_block: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_block[e["block"]].append(e)
    extra_blocks = sorted(set(by_block) - set(range(1, blocks + 1)))
    if extra_blocks:
        issues.append(f"出现预算外的块号：{extra_blocks}")

    for b in range(1, blocks + 1):
        evs = by_block.get(b, [])
        if len(evs) != BLOCK_SIZE:
            issues.append(f"第 {b} 块有 {len(evs)} 份，应为 {BLOCK_SIZE}")
        versions = sorted({e["strategy_version"] for e in evs})
        if len(versions) > 1:
            issues.append(f"第 {b} 块策略版本不一致：{versions}")
        by_visit: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in evs:
            by_visit[e["visit_id"]].append(e)
        total_len = 0
        for vid, ve in by_visit.items():
            glens = sorted({e["group_len"] for e in ve})
            if len(glens) != 1:
                issues.append(f"{vid} 组长不一致：{glens}")
                continue
            glen = glens[0]
            if glen not in (FIRST_BATCH_SIZE, BLOCK_SIZE):
                issues.append(f"{vid} 非法组长 {glen}（只允许 4 或 8）")
            if len(ve) != glen:
                issues.append(f"{vid} 样本数 {len(ve)} != 组长 {glen}")
            total_len += glen
        if total_len != BLOCK_SIZE:
            issues.append(f"第 {b} 块组长之和 {total_len} != {BLOCK_SIZE}")

    for e in events:
        status = e.get("status")
        if status not in _EXPECTED_REWARD:
            issues.append(f"{e['attempt_id']} 未知状态 {status!r}")
            continue
        expected = _EXPECTED_REWARD[status]
        if expected is None:
            if e.get("reward") is not None:
                issues.append(f"{e['attempt_id']} infra_error 的奖励应为 None，实际 {e.get('reward')}")
        elif e.get("reward") != expected:
            issues.append(f"{e['attempt_id']} 状态 {status} 的奖励应为 {expected}，实际 {e.get('reward')}")
    return issues


def load_events(path: str | Path) -> list[dict[str, Any]]:
    """读 events.jsonl 并按 attempt_id 去重（同一 attempt_id 保留最后一条）。"""
    by_id: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        by_id[event["attempt_id"]] = event
    return list(by_id.values())


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------


def _write_outputs(
    out_dir: Path,
    *,
    config: dict[str, Any],
    manifest: dict[str, Any],
    events: list[dict[str, Any]],
    metric_rows: list[dict[str, Any]],
) -> None:
    """写 config.json / manifest.json / events.jsonl / metrics.csv（全部确定性内容，无时间戳）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [json.dumps(e, ensure_ascii=False) for e in events]
    (out_dir / "events.jsonl").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    with (out_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({k: row[k] for k in METRIC_COLUMNS})


# ---------------------------------------------------------------------------
# 模拟主循环
# ---------------------------------------------------------------------------


def run_simulation(
    seed: int = 1224,
    blocks: int = 2,
    out_dir: str | Path = RUNS_DIR / "s1224-b2",
    *,
    pool_file: str | Path = POOL_FILE,
    tag: str = MOCK_TAG,
    explore_rate: float = EXPLORE_RATE,
    mode: str = MODE_CUMULATIVE,
    strategy_version: str = STRATEGY_VERSION,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """跑一遍模拟闭环并把记录写到 out_dir，返回 {"events", "metric_rows", "config", "manifest"}。

    流程：
    1. 首轮历史（共享起点）：题池里每题 4 份探针，access_idx=0，建 TaskHistory；
    2. 逐块（1..blocks）：
       - 候选流抽 4 道不同的题，按序分两对；
       - A 选题：从第一对选首题；mock 生成并判题 4 份；
       - B 决策：should_append(旧历史, 首批通过数)；
         补采 -> 再生成 4 份、跳过第二对，8 份合并一组（group_len=8）；
         换题 -> 从第二对再选一题、生成 4 份，两个独立四份组（group_len=4）；
       - 最后更新历史（追加只累加 passed/attempts，不动 recent）；
    3. 核对账目（verify_ledger），不平则抛 LedgerError；
    4. 落盘 config / manifest / events / metrics，返回结果字典。

    参数:
        seed:      基准种子；所有随机流与样本结果都由它派生。
        blocks:    预算块数（每块 8 份），必须 >= 1。
        out_dir:   输出目录（模拟运行默认 runs/sim/<run_id>/）。
        pool_file: 训练题池文件（默认 data/prompts/train.jsonl）。
        tag:       模拟世界标签（换标签等于换一个模拟世界）。
    异常:
        ValueError: blocks < 1 等参数非法。
        DataError:  题池文件缺失。
        PolicyError: 题池不足 4 道等策略层错误。
        LedgerError: 账目不平。
    """
    if blocks < 1:
        raise ValueError(f"blocks 必须 >= 1，收到 {blocks}")

    pool = load_pool(pool_file)
    rollout = MockRollout(seed=seed, tag=tag, max_new_tokens=max_new_tokens)
    judge = MockJudge(seed=seed, tag=tag)

    # ---- 1) 首轮历史：每题 4 份探针（共享起点，不计入本次预算）----
    access_idx: dict[int, int] = {tid: 0 for tid in pool}
    histories: dict[int, TaskHistory] = {}
    for tid in pool:
        probe = _collect_batch(rollout, judge, tid, access_idx)
        if any(result.status == STATUS_INFRA_ERROR for _s, result in probe):
            raise LedgerError(f"首轮建历史时题 {tid} 出现 infra_error，模拟世界异常")
        histories[tid] = update_first_batch(None, _count_passes(probe))
    bootstrap_samples = len(pool) * FIRST_BATCH_SIZE

    # ---- 2) 预算块循环 ----
    cand_rng, explore_rng, tie_rng = _make_streams(seed, tag)
    events: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    for block in range(1, blocks + 1):
        cands = draw_candidates(pool, cand_rng)          # 4 道不同的题
        pair1, pair2 = (cands[0], cands[1]), (cands[2], cands[3])
        visit1 = f"b{block}-v1"

        # A 选题：第一对选首题
        sel = choose_from_pair(
            pair1, histories, mode,
            explore_rng=explore_rng, tie_rng=tie_rng, explore_rate=explore_rate,
        )
        task = sel.task_id
        old_history = histories[task]
        first_batch = _collect_batch(rollout, judge, task, access_idx)
        first_passes = _count_passes(first_batch)

        # B 决策：先读上次首批结果（old_history.recent），再决定是否追加
        decision = should_append(old_history, first_passes)

        if decision.append:
            # 补原题四份，跳过第二对；八份合并为一组
            append_batch = _collect_batch(rollout, judge, task, access_idx)
            append_passes = _count_passes(append_batch)
            for slot, (sample, result) in enumerate(first_batch + append_batch):
                events.append(_make_event(
                    block=block, visit_id=visit1, slot=slot, group_len=BLOCK_SIZE,
                    task_id=task, sample=sample, result=result, old_history=old_history,
                    candidates=cands, select_reason=sel.reason,
                    append_decision=decision.reason, strategy_version=strategy_version,
                ))
            # 最后更新历史：先记首批（recent=0），再记追加（只累加 passed/attempts）
            histories[task] = update_append(update_first_batch(old_history, first_passes), append_passes)
            metric_rows.append({
                "block": block, "path": "append",
                "first_task": task, "first_select_reason": sel.reason,
                "first_batch_passes": first_passes, "append_decision": decision.reason,
                "append_passes": append_passes,
                "second_task": "", "second_select_reason": "", "second_passes": "",
                "group_len": str(BLOCK_SIZE), "samples": BLOCK_SIZE,
                "total_passes": first_passes + append_passes,
            })
        else:
            # 换题：从第二对再选一题；两个独立的四份组
            sel2 = choose_from_pair(
                pair2, histories, mode,
                explore_rng=explore_rng, tie_rng=tie_rng, explore_rate=explore_rate,
            )
            task2 = sel2.task_id
            old_history2 = histories[task2]
            second_batch = _collect_batch(rollout, judge, task2, access_idx)
            second_passes = _count_passes(second_batch)
            for slot, (sample, result) in enumerate(first_batch):
                events.append(_make_event(
                    block=block, visit_id=visit1, slot=slot, group_len=FIRST_BATCH_SIZE,
                    task_id=task, sample=sample, result=result, old_history=old_history,
                    candidates=cands, select_reason=sel.reason,
                    append_decision=decision.reason, strategy_version=strategy_version,
                ))
            for slot, (sample, result) in enumerate(second_batch):
                events.append(_make_event(
                    block=block, visit_id=f"b{block}-v2", slot=slot, group_len=FIRST_BATCH_SIZE,
                    task_id=task2, sample=sample, result=result, old_history=old_history2,
                    candidates=cands, select_reason=sel2.reason,
                    append_decision=None, strategy_version=strategy_version,
                ))
            histories[task] = update_first_batch(old_history, first_passes)
            histories[task2] = update_first_batch(old_history2, second_passes)
            metric_rows.append({
                "block": block, "path": "switch",
                "first_task": task, "first_select_reason": sel.reason,
                "first_batch_passes": first_passes, "append_decision": decision.reason,
                "append_passes": "",
                "second_task": task2, "second_select_reason": sel2.reason,
                "second_passes": second_passes,
                "group_len": "4+4", "samples": BLOCK_SIZE,
                "total_passes": first_passes + second_passes,
            })

    # ---- 3) 账目核对（不平直接报错，不落盘成功状态）----
    issues = verify_ledger(events, blocks)
    if issues:
        raise LedgerError("账目不平：" + "；".join(issues))

    # ---- 4) 组装 config / manifest 并落盘 ----
    config: dict[str, Any] = {
        "command": "simulate",
        "seed": seed,
        "blocks": blocks,
        "mode": mode,
        "explore_rate": explore_rate,
        "strategy_version": strategy_version,
        "mock_tag": tag,
        "candidates_per_block": CANDIDATES_PER_BLOCK,
        "samples_per_block": BLOCK_SIZE,
        "max_new_tokens": max_new_tokens,
    }
    manifest: dict[str, Any] = {
        "format": "grpo_budget.run.manifest/1",
        "run_type": "simulate",
        "kind": "sim",
        "seed": seed,
        "blocks": blocks,
        "strategy_version": strategy_version,
        "pool": {"source": "data/prompts/train.jsonl", "size": len(pool)},
        "budget": {
            "samples_per_block": BLOCK_SIZE,
            "samples_in_ledger": len(events),
            "history_bootstrap_samples": bootstrap_samples,
            "history_bootstrap_in_ledger": False,
        },
        "ledger_balanced": True,
        "counts": {"events": len(events), "metrics": len(metric_rows)},
        "files": {"config": "config.json", "events": "events.jsonl", "metrics": "metrics.csv"},
    }
    out_dir = Path(out_dir)
    _write_outputs(out_dir, config=config, manifest=manifest, events=events, metric_rows=metric_rows)
    return {"events": events, "metric_rows": metric_rows, "config": config, "manifest": manifest}


# ---------------------------------------------------------------------------
# CLI 入口：python -m budget simulate
# ---------------------------------------------------------------------------


def cmd_simulate(args: argparse.Namespace) -> int:
    """`python -m budget simulate` 的入口：跑模拟闭环、打印明细、写 runs/sim/<run_id>/。

    参数非法或账目不平：打印原因并返回 1（非零退出码）。
    """
    try:
        seed = int(args.seed)
        blocks = int(args.blocks)
        if blocks < 1:
            raise ValueError(f"--blocks 必须 >= 1，收到 {blocks}")
        run_id = args.run_id or f"s{seed}-b{blocks}"
        out_root = Path(args.out_root) if args.out_root else RUNS_DIR
        out_dir = out_root / run_id
        result = run_simulation(seed=seed, blocks=blocks, out_dir=out_dir)
        # 兜底再核一次账目：不平就不报成功
        issues = verify_ledger(result["events"], blocks)
        if issues:
            raise LedgerError("账目不平：" + "；".join(issues))
    except (ValueError, DataError, LedgerError) as exc:
        print(f"[simulate] 失败：{exc}", file=sys.stderr)
        return 1

    print(f"[simulate] 运行 {run_id} -> {out_dir}（seed={seed}，blocks={blocks}）")
    # 每块的决策摘要
    for row in result["metric_rows"]:
        if row["path"] == "append":
            print(
                f"[simulate] 第 {row['block']} 块：补原题四份 | 首题 {row['first_task']}"
                f"（{row['first_select_reason']}）首批 {row['first_batch_passes']}/4 -> 追加 "
                f"{row['append_passes']}/4（{row['append_decision']}）| 组长 {row['group_len']}"
                f" | 通过 {row['total_passes']}/8"
            )
        else:
            print(
                f"[simulate] 第 {row['block']} 块：换题 | 首题 {row['first_task']}"
                f"（{row['first_select_reason']}）首批 {row['first_batch_passes']}/4"
                f"（{row['append_decision']}）-> 第二题 {row['second_task']}"
                f"（{row['second_select_reason']}）{row['second_passes']}/4 | 组长 {row['group_len']}"
                f" | 通过 {row['total_passes']}/8"
            )
    # 16 份样本明细
    for ev in result["events"]:
        print(
            f"  {ev['attempt_id']} task={ev['task_id']} {ev['status']} "
            f"reward={ev['reward']} tokens={ev['completion_tokens']} err={ev['error_code']}"
        )
    manifest = result["manifest"]
    print(
        f"[simulate] 账目：{manifest['budget']['samples_in_ledger']} 份 = {blocks} 块 × 8 份 ✓"
        f"（首轮历史 {manifest['budget']['history_bootstrap_samples']} 份单列，不计入）"
    )
    return 0
