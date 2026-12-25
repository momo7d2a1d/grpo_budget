"""独立评测与指标聚合（文档 11 节；M4 模拟诊断，S1-4 扩展到预实验运行）。

已实现：
- 模拟运行诊断（M4）：summarize_events 读 runs/sim/<run-id>/events.jsonl；
- 预实验运行诊断（S1-4）：读 runs/real/<run-id>/ 的 config / manifest / generations / judge：
  * 状态与通过率、截断率、解析方式、逐题逐批通过数表；
  * 文档 06 节两种分析：
    - 追加探查：第 2 批全错时第 3 批能否出现通过（按上次首批有无成功分层 + 报分母），
      并与「换题后形成混合组的概率」对照；
    - 选题回放：第 2 批只用选中题的结果更新历史，第 3 批比较固定难度 vs 动态难度
      （未选结果不参与决策）；
  * 扩量门槛（文档 06 节「什么情况下先不扩到 100 题」）：参考解 / 账目 / 服务异常 /
    截断率 <= 10% / 首批有对有错 >= 2 题；
  * 按 10 题实测外推 100 题（1,200 份）用时。

后续（阶段 1 之后）：验证 / 最终测试的贪心解码与逐题判定、同卡时曲线、配对比较等。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from budget.data import DATA_DIR, REPO_ROOT, DataError
from budget.judge import REAL_RUNS_DIR, IsolatedJudge, load_tests_index, parse_candidate_code
from budget.policy import (
    EXPLORE_RATE,
    FIRST_BATCH_SIZE,
    MODE_CUMULATIVE,
    MODE_FIXED,
    TaskHistory,
    choose_from_pair,
    update_first_batch,
)
from budget.rollout import _first_int, build_prompt, completion_stats, derive_seed
from budget.sandbox import require_isolation
from budget.simulate import RUNS_DIR, load_events
from budget.trainer import disable_hub_kernels


# ===========================================================================
# M4：模拟运行的诊断（runs/sim/<run-id>/events.jsonl）
# ===========================================================================


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """对一份事件流做统计，返回字典（纯函数，便于单测）。

    口径：
    - samples        事件条数（一份样本一条）；
    - status_counts  每种判题状态的份数；
    - rewards_valid  有奖励的份数（infra_error 无奖励，不计入）；
    - pass_rate      reward 之和 / 有奖励的份数（没有有效奖励时为 None）；
    - visits / group_sizes  访问次数与组长分布（4 或 8）；
    - decisions      追加决策原因码计数（只看首题访问）；
    - error_codes    错误码计数（passed 不计）。
    """
    status_counts = Counter(e["status"] for e in events)
    rewards = [e["reward"] for e in events if e["reward"] is not None]

    # 每次访问只取第一条事件来代表它（组长、决策原因在组内一致）
    visits: dict[str, dict[str, Any]] = {}
    for e in events:
        visits.setdefault(e["visit_id"], e)
    group_sizes = Counter(v["group_len"] for v in visits.values())
    decisions = Counter(
        v["append_decision"] for v in visits.values() if v.get("append_decision")
    )
    error_codes = Counter(e["error_code"] for e in events if e.get("error_code"))

    return {
        "samples": len(events),
        "status_counts": dict(sorted(status_counts.items())),
        "rewards_valid": len(rewards),
        "reward_sum": float(sum(rewards)),
        "pass_rate": (sum(rewards) / len(rewards)) if rewards else None,
        "visits": len(visits),
        "group_sizes": dict(sorted(group_sizes.items())),
        "decisions": dict(sorted(decisions.items())),
        "error_codes": dict(sorted(error_codes.items())),
        "strategy_versions": sorted({e["strategy_version"] for e in events}),
    }


# ===========================================================================
# S1-4：预实验运行的诊断（runs/real/<run-id>/）
# ===========================================================================


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pass_table(
    judge_rows: list[dict[str, Any]], batches_per_task: int, task_ids: list[int]
) -> dict[int, list[int]]:
    """逐题逐批通过数表：{task_id: [b1 通过数, b2 通过数, ...]}（每批 4 份里 reward==1 的份数）。"""
    table: dict[int, list[int]] = {int(tid): [0] * batches_per_task for tid in task_ids}
    for row in judge_rows:
        tid = int(row["task_id"])
        batch = int(row["batch"])
        if tid not in table or not 1 <= batch <= batches_per_task:
            continue
        if row.get("reward") is not None and float(row["reward"]) == 1.0:
            table[tid][batch - 1] += 1
    return table


def analyze_append_probe(pass_table: dict[int, list[int]]) -> dict[str, Any]:
    """文档 06 节第一项分析：第 2 批全错时，第 3 批能否出现通过？

    - 分层看「上次首批」（即第 1 批）有没有成功：
        prev_success   上次首批有成功（b1 > 0）
        prev_all_wrong 上次首批也全错（b1 == 0）
      分母是「第 2 批全错」（b2 == 0）的题数；第 3 批 >=1 份通过就算「出现通过」。
    - 对照 · 换题后成混合组的概率：所有 4 份批里「混合组」的比例
      （同一批既有通过又有失败：0 < passes < 4）；另按批号分开给一份。
    - 分母为 0 时 rate 为 None（如实报告，不补数）。
    """
    strata: dict[str, dict[str, int]] = {
        "prev_success": {"denominator": 0, "third_any_pass": 0},
        "prev_all_wrong": {"denominator": 0, "third_any_pass": 0},
    }
    mixed_total = 0
    batch_total = 0
    by_index: dict[str, dict[str, int]] = {}
    for passes in pass_table.values():
        for i, p in enumerate(passes):
            key = str(i + 1)
            slot = by_index.setdefault(key, {"mixed": 0, "batches": 0})
            slot["batches"] += 1
            batch_total += 1
            if 0 < p < FIRST_BATCH_SIZE:
                slot["mixed"] += 1
                mixed_total += 1
        b1, b2, b3 = passes[0], passes[1], passes[2]
        if b2 == 0:
            name = "prev_success" if b1 > 0 else "prev_all_wrong"
            strata[name]["denominator"] += 1
            if b3 > 0:
                strata[name]["third_any_pass"] += 1

    strata_out = {
        name: {**v, "rate": (v["third_any_pass"] / v["denominator"]) if v["denominator"] else None}
        for name, v in strata.items()
    }
    return {
        "strata": strata_out,
        "switch_reference": {
            "mixed_batches": mixed_total,
            "batches": batch_total,
            "rate": (mixed_total / batch_total) if batch_total else None,
            "definition": "4 份一批里既有通过又有失败（0 < passes < 4）的比例",
        },
        "mixed_by_batch_index": dict(sorted(by_index.items())),
    }


def _choose_all(
    pairs: list[tuple[int, int]],
    histories: dict[int, TaskHistory],
    mode: str,
    seed: int,
    tag: str,
    explore_rate: float,
):
    """对每一对候选调一次 choose_from_pair；同一 tag 下随机流种子相同（固定/动态可比）。"""
    explore_rng = random.Random(derive_seed(seed, "replay", tag, "explore"))
    tie_rng = random.Random(derive_seed(seed, "replay", tag, "tie"))
    return [
        choose_from_pair(
            pair, histories, mode,
            explore_rng=explore_rng, tie_rng=tie_rng, explore_rate=explore_rate,
        )
        for pair in pairs
    ]


def analyze_topic_replay(
    pass_table: dict[int, list[int]],
    seed: int = 1224,
    explore_rate: float = EXPLORE_RATE,
) -> dict[str, Any]:
    """文档 06 节第二项分析：选题回放（固定难度 vs 动态难度）。

    回放里没有真实抽样，按题号排序后两两配对（10 题 → 5 对）：
    1. 第 1 批结果建 initial 历史（每题 4 份）；
    2. 第 2 批选题：此时固定与动态看到的历史相同，用累计模式选一次；
       只把「选中题」的第 2 批观测结果更新进历史（update_first_batch），
       **未选中题的第 2 批结果不参与决策**（历史停在第一批之后）；
    3. 第 3 批选题：同一组随机流（同 tag，同种子）下，分别用固定难度（initial/4）
       与动态难度（passed/attempts）各选一次，比较每一对是否选了不同的题。
    """
    task_ids = sorted(pass_table)
    pairs: list[tuple[int, int]] = [
        (task_ids[i], task_ids[i + 1]) for i in range(0, len(task_ids) - 1, 2)
    ]

    # 1) 第 1 批建历史
    histories: dict[int, TaskHistory] = {}
    for tid in task_ids:
        p1 = pass_table[tid][0]
        histories[tid] = TaskHistory(
            initial=p1, recent=p1, passed=p1, attempts=FIRST_BATCH_SIZE
        )

    # 2) 第 2 批选题，只用选中题的第 2 批结果更新历史
    round2_choices = _choose_all(pairs, histories, MODE_CUMULATIVE, seed, "round2", explore_rate)
    round2: list[dict[str, Any]] = []
    for pair, sel in zip(pairs, round2_choices):
        round2.append({
            "pair": list(pair), "picked": sel.task_id,
            "reason": sel.reason, "score": round(sel.score, 4),
        })
        p2 = pass_table[sel.task_id][1]
        histories[sel.task_id] = update_first_batch(histories[sel.task_id], p2)

    # 3) 第 3 批：固定 vs 动态（相同随机流）
    fixed = _choose_all(pairs, histories, MODE_FIXED, seed, "round3", explore_rate)
    dynamic = _choose_all(pairs, histories, MODE_CUMULATIVE, seed, "round3", explore_rate)
    diffs = [
        {"pair": list(pair), "fixed": f.task_id, "dynamic": d.task_id}
        for pair, f, d in zip(pairs, fixed, dynamic)
        if f.task_id != d.task_id
    ]
    return {
        "pairs": [list(p) for p in pairs],
        "round2": round2,
        "round3_fixed": [
            {"pair": list(p), "picked": s.task_id, "reason": s.reason}
            for p, s in zip(pairs, fixed)
        ],
        "round3_dynamic": [
            {"pair": list(p), "picked": s.task_id, "reason": s.reason}
            for p, s in zip(pairs, dynamic)
        ],
        "diff_pairs": len(diffs),
        "diffs": diffs,
    }


def evaluate_gates(
    *,
    samples: int,
    status_counts: dict[str, int],
    pass_table: dict[int, list[int]],
    ledger_ok: bool,
    reference_check: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """文档 06 节「什么情况下先不扩到 100 题」的门槛检查。

    返回每项 {"name", "ok", "detail"}；ok：True 通过 / False 未通过（先别扩量）/
    None 无法判断（如没做参考解检查）。
    """
    gates: list[dict[str, Any]] = []

    # 1) 参考解（judge --backend isolated 时会写 judge_summary.reference_check）
    if reference_check is None:
        gates.append({"name": "参考解", "ok": None, "detail": "未做参考解检查（isolated 判题时会自动检查）"})
    else:
        failed = reference_check.get("failed") or []
        detail = f"检查 {reference_check.get('checked', 0)} 题，失败 {len(failed)} 题"
        if failed:
            detail += f"：{failed[:5]}"
        gates.append({"name": "参考解", "ok": not failed, "detail": detail})

    # 2) 账目
    gates.append({
        "name": "账目", "ok": bool(ledger_ok),
        "detail": "账目平" if ledger_ok else "账目不平，先修复",
    })

    # 3) 服务异常（infra_error：不算模型错误，出过就先查）
    infra = int(status_counts.get("infra_error", 0))
    gates.append({"name": "服务异常(infra_error)", "ok": infra == 0, "detail": f"{infra} 份"})

    # 4) 截断率：建议超过一成（10%）就排查长度
    trunc = int(status_counts.get("truncated", 0))
    trunc_rate = (trunc / samples) if samples else 0.0
    gates.append({
        "name": "截断率", "ok": trunc_rate <= 0.10,
        "detail": f"{trunc}/{samples} = {trunc_rate:.1%}（超过 10% 先排查长度）",
    })

    # 5) 首批有对有错的题数：少于 2 道先复核难度
    tricky = sum(1 for passes in pass_table.values() if 0 < passes[0] < FIRST_BATCH_SIZE)
    gates.append({
        "name": "首批有对有错题数", "ok": tricky >= 2,
        "detail": f"{tricky} 题（<2 先复核难度）",
    })
    return gates


def expand_decision(gates: list[dict[str, Any]]) -> dict[str, Any]:
    """由门槛结论给出「能不能扩到 100 题」：有任何 False 就拦下；None（未检查）仅列出。"""
    blocking = [g["name"] for g in gates if g["ok"] is False]
    unknown = [g["name"] for g in gates if g["ok"] is None]
    return {"can_expand": not blocking, "blocking": blocking, "unknown": unknown}


def extrapolate_100(
    manifest: dict[str, Any],
    judge_summary: dict[str, Any],
    tasks_done: int,
    target_tasks: int = 100,
) -> dict[str, Any]:
    """按已跑题的实测用时外推 100 题（1,200 份）用时。

    口径（文档 13 节）：一次加载 + scale 倍逐题总时长；scale = 100 / 已跑题数。
    生成、判题、写盘按比例线性放大；加载（模型初始化）只算一次。
    100 题实际生成 1,200 份；前 10 题与扩量样本重叠，统计时按题号去重。
    """
    scale = target_tasks / tasks_done
    timings = manifest.get("timings", {})
    budget = manifest.get("budget", {})
    per_task_samples = (int(budget.get("samples", 0)) / tasks_done) if tasks_done else 0.0
    load_s = round(float(timings.get("load_s", 0.0)), 3)
    generate_s = round(float(timings.get("generate_wall_s", 0.0)) * scale, 1)
    judge_s = round(float(judge_summary.get("elapsed_ms_sum", 0.0)) / 1000.0 * scale, 1)
    write_s = round(float(timings.get("write_s", 0.0)) * scale, 2)
    return {
        "target_tasks": target_tasks,
        "target_samples": int(round(target_tasks * per_task_samples)),
        "scale": scale,
        "load_s": load_s,
        "generate_s": generate_s,
        "judge_s": judge_s,
        "write_s": write_s,
        "total_s": round(load_s + generate_s + judge_s + write_s, 1),
        "note": "线性外推：一次加载 + scale 倍逐题时长；前 10 题与扩量样本重叠，统计时按题号去重",
    }


def build_pilot_report(run_dir: str | Path) -> dict[str, Any]:
    """读一个预实验运行目录（config/manifest/generations/judge），返回完整诊断字典。"""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    generations = _read_jsonl(run_dir / "generations.jsonl")
    judge_rows = _read_jsonl(run_dir / "judge.jsonl")
    summary_path = run_dir / "judge_summary.json"
    judge_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )

    batches = int(config["batches_per_task"])
    task_ids = [int(t) for t in config.get("task_ids", sorted({int(r["task_id"]) for r in judge_rows}))]
    pass_table = _pass_table(judge_rows, batches, task_ids)

    status_counts = dict(sorted(Counter(r["status"] for r in judge_rows).items()))
    valid_rewards = [r["reward"] for r in judge_rows if r["reward"] is not None]
    samples = len(judge_rows)
    trunc = int(status_counts.get("truncated", 0))

    # 账目一致性：generations 与 judge 一一对应，份数与 manifest 预算一致
    ledger_ok = (
        [r["attempt_id"] for r in generations] == [r["attempt_id"] for r in judge_rows]
        and bool(manifest.get("ledger_balanced", False))
        and samples == int(manifest.get("budget", {}).get("samples", -1))
        and bool(judge_summary.get("ledger_ok", True))
    )

    probe = analyze_append_probe(pass_table)
    replay = analyze_topic_replay(pass_table, seed=int(config.get("seed", 1224)))
    gates = evaluate_gates(
        samples=samples,
        status_counts=status_counts,
        pass_table=pass_table,
        ledger_ok=ledger_ok,
        reference_check=judge_summary.get("reference_check"),
    )
    return {
        "run_id": config.get("run_id", run_dir.name),
        "tasks": len(task_ids),
        "batches": len(task_ids) * batches,
        "samples": samples,
        "status_counts": status_counts,
        "rewards_valid": len(valid_rewards),
        "reward_sum": float(sum(valid_rewards)),
        "pass_rate": (float(sum(valid_rewards)) / len(valid_rewards)) if valid_rewards else None,
        "truncation_rate": (trunc / samples) if samples else 0.0,
        "parse_mode_counts": dict(sorted(Counter(r["parse_mode"] for r in judge_rows).items())),
        "pass_table": pass_table,
        "append_probe": probe,
        "replay": replay,
        "gates": gates,
        "expand": expand_decision(gates),
        "extrapolate_100": extrapolate_100(manifest, judge_summary, tasks_done=len(task_ids)),
    }


def _fmt_rate(numerator: int, denominator: int) -> str:
    if not denominator:
        return f"{numerator}/{denominator} = —"
    return f"{numerator}/{denominator} = {numerator / denominator:.1%}"


def _print_pilot_report(run_id: str, report: dict[str, Any]) -> None:
    """把预实验诊断打印成几段短行。"""
    print(f"[diagnose] 运行 {run_id}（pilot）：{report['tasks']} 题 / {report['batches']} 批 / {report['samples']} 份")
    print(f"[diagnose] 状态：{report['status_counts']}")
    if report["pass_rate"] is not None:
        print(f"[diagnose] 通过率：{report['reward_sum']:.0f}/{report['rewards_valid']} = {report['pass_rate']:.1%}")
    trunc = report["status_counts"].get("truncated", 0)
    print(f"[diagnose] 截断率：{trunc}/{report['samples']} = {report['truncation_rate']:.1%}；解析方式：{report['parse_mode_counts']}")
    rows = " | ".join(f"{tid}: {' '.join(str(p) for p in passes)}" for tid, passes in report["pass_table"].items())
    print(f"[diagnose] 逐题各批通过数：{rows}")

    probe = report["append_probe"]
    ps = probe["strata"]["prev_success"]
    pw = probe["strata"]["prev_all_wrong"]
    ref = probe["switch_reference"]
    print("[diagnose] 追加探查（第 2 批全错 -> 第 3 批有通过）：")
    print(f"    上次首批有成功：{_fmt_rate(ps['third_any_pass'], ps['denominator'])}")
    print(f"    上次首批也全错：{_fmt_rate(pw['third_any_pass'], pw['denominator'])}")
    print(f"    对照 · 换题混合组率：{_fmt_rate(ref['mixed_batches'], ref['batches'])}（4 份里既有通过又有失败）")

    rep = report["replay"]
    print(f"[diagnose] 选题回放（第 3 批 固定 vs 动态）：{len(rep['pairs'])} 对里不同 {rep['diff_pairs']} 对")
    for diff in rep["diffs"]:
        print(f"    对 {diff['pair']}：固定选 {diff['fixed']}，动态选 {diff['dynamic']}")

    print("[diagnose] 扩量门槛：")
    for gate in report["gates"]:
        mark = {True: "通过", False: "未通过", None: "未检查"}[gate["ok"]]
        print(f"    {gate['name']:<18}{mark:<6}{gate['detail']}")
    expand = report["expand"]
    if expand["can_expand"]:
        extra = f"（未检查：{expand['unknown']}）" if expand["unknown"] else ""
        print(f"[diagnose] 结论：门槛通过，可以扩到 100 题（1,200 份，按题号去重）{extra}")
    else:
        print(f"[diagnose] 结论：先别扩量——未通过：{expand['blocking']}")

    ext = report["extrapolate_100"]
    print(
        f"[diagnose] 外推 100 题（{ext['target_samples']} 份）：加载 {ext['load_s']}s + 生成 {ext['generate_s']}s"
        f" + 判题 {ext['judge_s']}s + 写盘 {ext['write_s']}s ≈ {ext['total_s']}s"
    )


# ===========================================================================
# CLI 入口：python -m budget diagnose
# ===========================================================================


def cmd_diagnose(args: argparse.Namespace) -> int:
    """`python -m budget diagnose`：模拟运行（runs/sim）或预实验运行（runs/real）的统计诊断。

    查找顺序：指定 --out-root 时只看该目录；否则依次找 runs/sim/<run-id> 与 runs/real/<run-id>。
    找不到运行、预实验还没判题、或目录不认识：打印原因并返回 1。
    """
    run_id = args.run_id
    out_root = getattr(args, "out_root", None)
    run_dir: Path | None = None
    if out_root:
        candidate = Path(out_root) / run_id
        if candidate.is_dir():
            run_dir = candidate
    else:
        for base in (RUNS_DIR, REAL_RUNS_DIR):
            candidate = base / run_id
            if candidate.is_dir():
                run_dir = candidate
                break
    if run_dir is None:
        print(
            f"[diagnose] 找不到运行 {run_id}（找过 runs/sim/ 与 runs/real/；可用 --out-root 指定）",
            file=sys.stderr,
        )
        return 1

    # ---- 模拟运行：events.jsonl ----
    if (run_dir / "events.jsonl").exists():
        events = load_events(run_dir / "events.jsonl")
        s = summarize_events(events)
        print(f"[diagnose] 运行 {run_id}：{s['samples']} 份，{s['visits']} 次访问")
        print(f"[diagnose] 状态：{s['status_counts']}")
        if s["pass_rate"] is not None:
            print(f"[diagnose] 通过率：{s['reward_sum']:.0f}/{s['rewards_valid']} = {s['pass_rate']:.1%}")
        print(f"[diagnose] 组长分布：{s['group_sizes']}")
        print(f"[diagnose] 追加决策：{s['decisions']}")
        if s["error_codes"]:
            print(f"[diagnose] 错误码：{s['error_codes']}")
        print(f"[diagnose] 策略版本：{s['strategy_versions']}")
        return 0

    # ---- 预实验运行：generations.jsonl + judge.jsonl ----
    if (run_dir / "generations.jsonl").exists():
        if not (run_dir / "judge.jsonl").exists():
            print(
                f"[diagnose] {run_id} 还没有 judge.jsonl："
                f"先运行 python -m budget judge --run-id {run_id} --backend isolated",
                file=sys.stderr,
            )
            return 1
        try:
            report = build_pilot_report(run_dir)
        except (KeyError, ValueError, OSError) as exc:
            print(f"[diagnose] 读取运行记录失败：{exc}", file=sys.stderr)
            return 1
        _print_pilot_report(run_id, report)
        return 0

    print(f"[diagnose] {run_dir} 既没有 events.jsonl 也没有 generations.jsonl：不认识的运行目录", file=sys.stderr)
    return 1


# ===========================================================================
# 阶段 3：评测（validation 42 题 / test 257 题；贪心、同模板、每题只计一次）
# ===========================================================================

EVAL_DIR = REPO_ROOT / "runs" / "eval"


def load_split(split: str) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """读一个评测划分的题面记录与判题记录（validation 42 题 / test 257 题）。"""
    prompts_path = DATA_DIR / "prompts" / f"{split}.jsonl"
    tests_path = DATA_DIR / "tests" / f"{split}.jsonl"
    for path in (prompts_path, tests_path):
        if not path.exists():
            raise DataError(f"找不到 {path}；先运行 python -m budget prepare")
    prompts = _read_jsonl(prompts_path)
    tests = {int(r["task_id"]): r for r in _read_jsonl(tests_path)}
    return prompts, tests


def pick_time_steps(
    steps_rows: list[dict[str, Any]],
    time_budget_minutes: float,
    fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
    available_steps: set[int] | list[int] | None = None,
) -> dict[str, int | None]:
    """按总时长预算 T 的 25/50/75/100% 时间点挑检查点（§11）。

    每个时间点取「累计 elapsed_s 不超过 f·T 的最后一步」（完整检查点）；
    没有任何一步满足时给 None（如实缺省，不拿预算上限当达标时间）。
    available_steps 给出「实际存了检查点的步号」时（检查点每 checkpoint_every 步才存），
    只在这些步里挑（§11：每个时间点选择未超过上限的最后一份**完整检查点**）。
    返回 {"25": step|None, "50": ..., "75": ..., "100": ...}（键是百分比）。
    """
    t_s = float(time_budget_minutes) * 60.0
    allowed = None if available_steps is None else {int(s) for s in available_steps}
    picks: dict[str, int | None] = {}
    for f in fractions:
        limit = f * t_s
        ok = [
            int(r["step"]) for r in steps_rows
            if float(r.get("elapsed_s", 0.0)) <= limit + 1e-9
            and (allowed is None or int(r["step"]) in allowed)
        ]
        picks[str(int(round(f * 100)))] = max(ok) if ok else None
    return picks


def timed_steps(run_dir: str | Path) -> list[dict[str, Any]]:
    """新运行使用已完成保存的时间。旧运行只有采样步耗时，保持原来的口径。"""
    root = Path(run_dir)
    steps = _read_jsonl(root / "steps.jsonl")
    index = root / "checkpoint_times.json"
    if index.is_file():
        times = json.loads(index.read_text(encoding="utf-8"))
        for row in steps:
            key = str(row["step"])
            row["archived"] = key in times
            if key in times:
                row["elapsed_s"] = times[key]
    return steps


def available_checkpoint_steps(run_dir: str | Path) -> list[int]:
    """运行目录下真正存了检查点（含 adapter/）的步号列表（升序）。"""
    ckpt_root = Path(run_dir) / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    out: list[int] = []
    for d in ckpt_root.glob("step-*"):
        if not (d / "adapter").exists():
            continue
        try:
            out.append(int(d.name.split("-")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(out)


def summarize_eval_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """评测逐题结果 -> 汇总（成绩 = 通过题数 / 有效题数；状态与错误码分布）。"""
    n = len(rows)
    passed = sum(1 for r in rows if r.get("reward") == 1.0)
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else None,
        "status_counts": dict(sorted(Counter(r["status"] for r in rows).items())),
        "error_codes": dict(sorted(Counter(r["error_code"] for r in rows if r.get("error_code")).items())),
    }


def _eval_chat_text(tokenizer: Any, row: dict[str, Any], enable_thinking: bool = False) -> str:
    messages = [{"role": "user", "content": build_prompt(row["prompt"], row["signature"])}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def run_eval(
    *,
    model_dir: str | Path,
    split: str,
    label: str,
    out_root: str | Path = EVAL_DIR,
    adapter_dir: str | Path | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 384,
    judge: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在 validation / test 划分上评测一次：贪心、同一提示模板、每题只计一次。

    - 模型：Qwen3.5-2B 基座（adapter_dir=None，即 E0）或 基座 + LoRA adapter；
    - 生成：do_sample=False（贪心）、max_new_tokens、关闭思考；贪心无随机，可批量生成提速（左填充）；
    - 判题：parse_candidate_code + 隔离判题后端（一次性 Docker 容器）；
    - 落盘：<out_root>/<label>--<split>.jsonl（逐题）与 .summary.json（汇总）。
    返回 summary 字典。
    """
    eval_start = time.perf_counter()
    if judge is None:
        require_isolation()
        judge = IsolatedJudge()
    disable_hub_kernels()  # 与训练一致：关掉 transformers v5 的 hub kernels 联网校验
    import torch
    import transformers
    from transformers import AutoTokenizer

    from budget.rollout import _load_model

    prompts, tests_by_task = load_split(split)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    base = _load_model(transformers, str(model_dir), torch.bfloat16)
    base.to(device)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, str(adapter_dir))
        model.to(device)
    else:
        model = base
    model.eval()
    eos_id = _first_int(getattr(tokenizer, "eos_token_id", None))
    if eos_id is None:
        eos_id = _first_int(getattr(model.config, "eos_token_id", None))
    pad_id = _first_int(getattr(tokenizer, "pad_token_id", None))
    if pad_id is None:
        pad_id = eos_id
    if tokenizer.pad_token_id is None and eos_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 解码器批量生成用左填充

    chat_texts = [_eval_chat_text(tokenizer, row) for row in prompts]
    rows: list[dict[str, Any]] = []
    for start in range(0, len(chat_texts), batch_size):
        chunk = chat_texts[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        width = int(input_ids.shape[1])
        for j in range(len(chunk)):
            comp = out[j, width:].tolist()
            # 批量生成会在较短序列的 EOS 之后补 PAD：截到第一个 EOS（含）为止
            if eos_id is not None and eos_id in comp:
                comp = comp[: comp.index(eos_id) + 1]
            text = tokenizer.decode(comp, skip_special_tokens=True)
            c_tok, truncated = completion_stats(comp, eos_id, int(max_new_tokens))
            tid = int(prompts[start + j]["task_id"])
            row: dict[str, Any] = {
                "task_id": tid, "text": text, "completion_tokens": c_tok, "truncated": truncated,
            }
            code, parse_mode = parse_candidate_code(text)
            row["parse_mode"] = parse_mode
            if truncated:
                row.update(status="truncated", reward=0.0, error_code="truncated")
            else:
                trec = tests_by_task[tid]
                res = judge.judge(code, trec["test_imports"], trec["test_list"])
                if res.status == "infra_error":
                    raise RuntimeError(f"评测判题出现 infra_error（{res.error_code}：{res.detail}）")
                row.update(status=res.status, reward=float(res.reward), error_code=res.error_code)
            rows.append(row)

    summary = summarize_eval_rows(rows)
    summary.update({
        "eval_wall_s": time.perf_counter() - eval_start,
        "label": label,
        "split": split,
        "max_new_tokens": int(max_new_tokens),
        "batch_size": int(batch_size),
        "adapter": str(adapter_dir) if adapter_dir is not None else None,
        "model_dir": str(model_dir),
    })
    if extra:
        summary.update(extra)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"{label}--{split}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    (out_root / f"{label}--{split}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def cmd_eval(args: argparse.Namespace) -> int:
    """`python -m budget eval` 的入口。

    三种用法：
    1) 基座 E0：`eval --split validation --model-dir M --label e0`
    2) 指定检查点：`eval --split validation --model-dir M --run-id e1-17 --step 30`
    3) 时间点：`eval --split validation --model-dir M --run-id e1-17 --time-points --time-budget-minutes 90`
       （按 T 的 25/50/75/100% 取「未超过上限的最后一步」各评一次）
    失败：打印原因返回 1。
    """
    try:
        out_root = Path(args.out_root) if args.out_root else EVAL_DIR
        batch_size = int(args.batch_size)
        max_new_tokens = int(args.max_new_tokens)

        if args.time_points:
            if not args.run_id or args.time_budget_minutes is None:
                raise ValueError("--time-points 需要 --run-id 与 --time-budget-minutes T")
            run_dir = REAL_RUNS_DIR / args.run_id
            steps_path = run_dir / "steps.jsonl"
            if not steps_path.exists():
                raise DataError(f"找不到 {steps_path}；先跑 train 再评测")
            # 检查点每 checkpoint_every 步才存：只在真正存了检查点的步里挑「未超过上限的最后一步」
            available = available_checkpoint_steps(run_dir)
            picks = pick_time_steps(
                [r for r in timed_steps(run_dir) if r.get("archived", True)],
                float(args.time_budget_minutes), available_steps=available,
            )
            print(
                f"[eval] {args.run_id} 时间点（T={args.time_budget_minutes} 分钟，"
                f"可用检查点 {len(available)} 个）-> 步：{picks}", flush=True,
            )
            for frac, step in picks.items():
                if step is None:
                    print(f"[eval] {frac}% 时间点：没有可用的完整检查点，跳过")
                    continue
                adapter = run_dir / "checkpoints" / f"step-{step}" / "adapter"
                if not adapter.exists():
                    raise DataError(f"找不到检查点 adapter：{adapter}")
                label = f"{args.run_id}-t{frac}"
                summary = run_eval(
                    model_dir=args.model_dir, split=args.split, label=label, out_root=out_root,
                    adapter_dir=adapter, batch_size=batch_size, max_new_tokens=max_new_tokens,
                    extra={"frac": frac, "step": int(step)},
                )
                print(
                    f"[eval] {label}: step-{step} {args.split} 通过 {summary['passed']}/{summary['n']}"
                    f" = {summary['pass_rate']:.1%}",
                    flush=True,
                )
            return 0

        if args.run_id and args.step is not None:
            adapter = REAL_RUNS_DIR / args.run_id / "checkpoints" / f"step-{args.step}" / "adapter"
            default_label = f"{args.run_id}-step{args.step}"
        elif args.adapter:
            adapter = Path(args.adapter)
            default_label = "eval"
        else:
            adapter = None                      # 基座（E0）
            default_label = "e0"
        if adapter is not None and not Path(adapter).exists():
            raise DataError(f"找不到 adapter 目录：{adapter}")
        label = args.label or default_label
        summary = run_eval(
            model_dir=args.model_dir, split=args.split, label=label, out_root=out_root,
            adapter_dir=adapter, batch_size=batch_size, max_new_tokens=max_new_tokens,
        )
    except (DataError, ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"[eval] 失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"[eval] {label}: {args.split} 通过 {summary['passed']}/{summary['n']} = {summary['pass_rate']:.1%}"
        f" | 状态 {summary['status_counts']} | 错误码 {summary['error_codes']}"
    )
    print(f"[eval] 已写 {out_root / f'{label}--{args.split}.jsonl'}")
    return 0
