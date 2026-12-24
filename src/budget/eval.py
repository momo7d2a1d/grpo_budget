"""独立评测与指标聚合（文档 11 节；M4 先实现模拟运行的诊断）。

已实现（M4）：
- summarize_events：对 events.jsonl 的事件流做统计（状态分布、通过率、组长分布、
  追加决策计数、错误码、策略版本）；
- cmd_diagnose：`python -m budget diagnose --run-id <id>` 的入口，读
  runs/sim/<run-id>/events.jsonl 并打印统计（先支持模拟运行）。

后续（阶段 1 起）：
- 验证 / 最终测试的贪心解码与逐题判定（同一提示模板，贪心一次，每题只计一次）；
- aggregate_metrics / paired_compare：对照表、同卡时曲线、达标时间、失败样例索引；
- 训练信号：每百份混合组数、非零优势回答占比、覆盖题数、补采次数、全同奖组占比。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from budget.simulate import RUNS_DIR, load_events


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


def cmd_diagnose(args: argparse.Namespace) -> int:
    """`python -m budget diagnose`：读 runs/sim/<run-id>/events.jsonl 并打印统计。

    找不到运行目录或事件文件时打印原因并返回 1。
    """
    out_root = Path(args.out_root) if getattr(args, "out_root", None) else RUNS_DIR
    ev_path = Path(out_root) / args.run_id / "events.jsonl"
    if not ev_path.exists():
        print(
            f"[diagnose] 找不到 {ev_path}（M4 的 diagnose 只支持模拟运行 runs/sim/<run-id>/）",
            file=sys.stderr,
        )
        return 1

    events = load_events(ev_path)
    s = summarize_events(events)
    print(f"[diagnose] 运行 {args.run_id}：{s['samples']} 份，{s['visits']} 次访问")
    print(f"[diagnose] 状态：{s['status_counts']}")
    if s["pass_rate"] is not None:
        print(f"[diagnose] 通过率：{s['reward_sum']:.0f}/{s['rewards_valid']} = {s['pass_rate']:.1%}")
    print(f"[diagnose] 组长分布：{s['group_sizes']}")
    print(f"[diagnose] 追加决策：{s['decisions']}")
    if s["error_codes"]:
        print(f"[diagnose] 错误码：{s['error_codes']}")
    print(f"[diagnose] 策略版本：{s['strategy_versions']}")
    return 0
