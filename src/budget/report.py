"""阶段 3/4 汇总报告：同卡时曲线、达标用时与资源总账（文档 11 节）。

用法（本机，读云端拷回的 runs/real/<run-id>/ 与 runs/eval/）：
    python -m budget report --run-ids e1-s17,e2-s17,e3-s17,e4-s17,e5-s17,e6-s17 \
        --time-budget-minutes 90 --threshold 0.6 --baseline e1-s17

口径：
- 主指标：同一总时长预算 T 下，验证集时间点（25/50/75/100%）的贪心一次通过率；
  每个时间点取「累计 elapsed_s 不超过 f·T 的最后一步」，该步没有评测产物就如实记 None；
- 曲线数据：每步的累计生成 token（首轮历史 + 到该步的训练样本，按 completion_tokens 求和）、
  elapsed 小时、混合组占比（每百份）、追加次数；
- 次指标：按共同评测时间点找首次达到验证阈值（--threshold，如 0.6）的时间点；
  两组都达标才给节约比例 = 1 − 实验组用时 / 基线组用时（--baseline 指定基线 run-id）；
- 资源总账：端到端时长、token、更新/跳过、追加次数、峰值显存。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from budget.data import DataError
from budget.eval import EVAL_DIR, _read_jsonl, pick_time_steps, timed_steps
from budget.judge import REAL_RUNS_DIR

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
FRAC_KEYS = tuple(str(int(round(f * 100))) for f in FRACTIONS)


def load_eval_summary(
    eval_root: str | Path, label: str, split: str = "validation"
) -> dict[str, Any] | None:
    """读一份评测汇总（runs/eval/<label>--<split>.summary.json）；不存在返回 None。"""
    path = Path(eval_root) / f"{label}--{split}.summary.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = {
        "label": label,
        "n": doc.get("n"),
        "passed": doc.get("passed"),
        "pass_rate": doc.get("pass_rate"),
    }
    if doc.get("step") is not None:
        out["step"] = int(doc["step"])        # 时间点评测产物会记录实际评测的步号
    if doc.get("frac") is not None:
        out["frac"] = str(doc["frac"])
    if doc.get("eval_wall_s") is not None:
        out["eval_wall_s"] = float(doc["eval_wall_s"])
    return out


def _signal_summary(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """训练信号汇总（逐步骤行的均值/合计）。"""
    if not steps:
        return {
            "mean_mixed_per_100": None, "mean_nonzero_adv_frac": None, "append_total": 0,
            "mean_covered_tasks": None, "truncated_total": 0, "timeouts_total": 0,
            "skipped_no_signal": 0,
        }
    n = len(steps)

    def mean(key: str) -> float:
        return round(sum(float(r.get(key) or 0.0) for r in steps) / n, 2)

    return {
        "mean_mixed_per_100": mean("mixed_groups_per_100_samples"),
        "mean_nonzero_adv_frac": mean("nonzero_adv_frac"),
        "append_total": int(sum(int(r.get("append_count") or 0) for r in steps)),
        "mean_covered_tasks": mean("covered_tasks"),
        "truncated_total": int(sum(int(r.get("truncated") or 0) for r in steps)),
        "timeouts_total": int(sum(int(r.get("timeouts") or 0) for r in steps)),
        "skipped_no_signal": int(sum(1 for r in steps if r.get("skipped_no_signal"))),
    }


def build_run_report(
    run_id: str,
    *,
    runs_root: str | Path = REAL_RUNS_DIR,
    eval_root: str | Path = EVAL_DIR,
    split: str = "validation",
    time_budget_minutes: float = 90.0,
) -> dict[str, Any]:
    """汇总一次训练运行：时间点成绩 + 曲线数据 + 资源总账。"""
    run_dir = Path(runs_root) / run_id
    if not run_dir.is_dir():
        raise DataError(f"找不到运行目录 {run_dir}")
    steps_path = run_dir / "steps.jsonl"
    if not steps_path.exists():
        raise DataError(f"找不到 {steps_path}")
    config = (
        json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if (run_dir / "config.json").exists() else {}
    )
    manifest = (
        json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if (run_dir / "manifest.json").exists() else {}
    )
    steps = timed_steps(run_dir)
    if config.get("format") == "grpo_budget.train/2":
        ledger_path = run_dir / "cost.json"
        cost = json.loads(ledger_path.read_text(encoding="utf-8"))
        if (cost["sessions"] != manifest.get("sessions") or len(steps) != manifest.get("sampling_steps")
                or cost["elapsed_s"] != manifest.get("elapsed_s")):
            raise DataError(f"{run_id} 仍在运行或上次异常中断，请先从恢复点续跑再汇总")
    samples = _read_jsonl(run_dir / "samples.jsonl") if (run_dir / "samples.jsonl").exists() else []

    t_budget = float(time_budget_minutes)
    picks = pick_time_steps([s for s in steps if s.get("archived", True)], t_budget)

    # 生成 token：首轮历史（stage=history）单列；训练样本按步累加 completion_tokens
    hist_tokens = 0
    by_step: dict[int, int] = defaultdict(int)
    for s in samples:
        tok = int(s.get("completion_tokens") or 0)
        if s.get("stage") == "history":
            hist_tokens += tok
        elif s.get("stage") == "train":
            by_step[int(s["step"])] += tok

    curve: list[dict[str, Any]] = []
    cum_at_step: dict[int, int] = {}
    cum = hist_tokens
    by_step_row = {int(r["step"]): r for r in steps}
    for r in sorted(steps, key=lambda x: int(x["step"])):
        st = int(r["step"])
        cum = int(r.get("generated_tokens_total", cum + by_step.get(st, 0)))
        cum_at_step[st] = cum
        es = float(r.get("elapsed_s") or 0.0)
        curve.append({
            "step": st,
            "elapsed_s": es,
            "hours": round(es / 3600.0, 3),
            "cum_tokens": cum,
            "mixed_per_100": r.get("mixed_groups_per_100_samples"),
            "batch_pass_rate": r.get("reward_mean"),
            "append_count": int(r.get("append_count") or 0),
            "skipped_no_signal": bool(r.get("skipped_no_signal")),
        })
    train_tokens = sum(by_step.values())

    time_points: list[dict[str, Any]] = []
    for key in FRAC_KEYS:
        ev = load_eval_summary(eval_root, f"{run_id}-t{key}", split)
        # 检查点每 checkpoint_every 步才存：评测产物里记的 step 才是真正评测的完整检查点；
        # 没有评测产物时退回到「未超过上限的最后一步」的估算（仅用于展示）。
        if ev is not None and ev.get("step") is not None:
            step: int | None = int(ev["step"])
            if (run_dir / "checkpoint_times.json").exists() and step != picks.get(key):
                raise DataError(f"{run_id} 的 {key}% 评测步号与当前时间预算不匹配")
        else:
            step = picks.get(key)
        if step is None:
            time_points.append({"frac": key, "step": None, "hours": None, "cum_tokens": None, "eval": ev})
            continue
        row = by_step_row.get(step, {})
        es = float(row.get("elapsed_s") or 0.0)
        time_points.append({
            "frac": key,
            "step": step,
            "elapsed_s": es,
            "hours": round(es / 3600.0, 3),
            "cum_tokens": cum_at_step.get(step),
            "eval": ev,
        })

    elapsed_s = float(manifest.get("elapsed_s") or (curve[-1]["elapsed_s"] if curve else 0.0))
    hours = elapsed_s / 3600.0 if elapsed_s else 0.0
    total_tokens = manifest.get("ledger", {}).get("generated_tokens", hist_tokens + train_tokens)
    token_report = {
        "history": hist_tokens, "train": train_tokens, "total": total_tokens,
        "per_hour": round(total_tokens / hours) if hours > 0 else None,
    }
    if total_tokens != hist_tokens + train_tokens:
        token_report["uncommitted"] = total_tokens - hist_tokens - train_tokens
    effective = sum(not r.get("skipped_no_signal") for r in steps)
    # 只合并有耗时证据的独立时间点评测，旧结果不按零成本处理。
    evaluated = [tp["eval"] for tp in time_points if tp["eval"]]
    validation_s = None
    if evaluated and all("eval_wall_s" in ev for ev in evaluated):
        validation_s = sum(ev["eval_wall_s"] for ev in evaluated)
    return {
        "run_id": run_id,
        "arm": config.get("arm"),
        "seed": config.get("seed"),
        "strategy_version": config.get("strategy_version") or manifest.get("strategy_version"),
        "split": split,
        "time_budget_minutes": t_budget,
        "updates_done": effective,
        "sampling_steps": len(steps),
        "stop_reason": manifest.get("stop_reason"),
        "elapsed_s": round(elapsed_s, 1),
        "timepoint_eval_s": validation_s,
        "training_plus_eval_s": elapsed_s + validation_s if validation_s is not None else None,
        "hours": round(hours, 3),
        "optimizer_updates": manifest.get("optimizer_updates"),
        "skipped_no_signal": manifest.get("skipped_no_signal"),
        "blocks_total": manifest.get("blocks_total"),
        "samples_total": manifest.get("samples_total"),
        "history": manifest.get("history"),
        "timings": manifest.get("timings"),
        "peak_vram_gb": round(int(manifest.get("peak_vram_bytes") or 0) / (2 ** 30), 2),
        "signal": _signal_summary(steps),
        "tokens": token_report,
        "time_points": time_points,
        "curve": curve,
    }


def first_hit(time_points: list[dict[str, Any]], threshold: float) -> dict[str, Any] | None:
    """按共同评测时间点找首次达标：第一个 pass_rate >= threshold 且评过的时间点。"""
    for tp in time_points:
        ev = tp.get("eval")
        if ev and ev.get("pass_rate") is not None and float(ev["pass_rate"]) >= threshold:
            return tp
    return None


def threshold_summary(
    runs: list[dict[str, Any]], threshold: float, baseline_run_id: str | None = None
) -> dict[str, Any]:
    """次指标：各运行首次达标的时间点与用时；有基线时给节约比例（两组都达标才有定义）。"""
    out_runs: dict[str, Any] = {}
    base_minutes: float | None = None
    for rep in runs:
        hit = first_hit(rep["time_points"], threshold)
        frac = hit["frac"] if hit else None
        minutes = (
            None if frac is None
            else round(float(rep["time_budget_minutes"]) * (int(frac) / 100.0), 1)
        )
        out_runs[rep["run_id"]] = {
            "hit": hit is not None,
            "frac": frac,
            "step": None if hit is None else hit["step"],
            "minutes": minutes,
        }
        if baseline_run_id is not None and rep["run_id"] == baseline_run_id:
            base_minutes = minutes
    if baseline_run_id is not None:
        for rep in runs:
            rid = rep["run_id"]
            if rid == baseline_run_id:
                continue
            m = out_runs[rid]["minutes"]
            out_runs[rid]["savings_vs_baseline"] = (
                round(1.0 - m / base_minutes, 4) if (m is not None and base_minutes) else None
            )
    return {"threshold": float(threshold), "baseline": baseline_run_id, "runs": out_runs}


def build_report(
    run_ids: list[str],
    *,
    runs_root: str | Path = REAL_RUNS_DIR,
    eval_root: str | Path = EVAL_DIR,
    split: str = "validation",
    time_budget_minutes: float = 90.0,
    threshold: float | None = None,
    baseline: str | None = None,
) -> dict[str, Any]:
    """汇总多个运行（E0 基座 + 各臂）为一份报告字典。"""
    runs = [
        build_run_report(
            rid, runs_root=runs_root, eval_root=eval_root, split=split,
            time_budget_minutes=time_budget_minutes,
        )
        for rid in run_ids
    ]
    report: dict[str, Any] = {
        "split": split,
        "time_budget_minutes": float(time_budget_minutes),
        "e0": load_eval_summary(eval_root, "e0", split),
        "runs": runs,
    }
    if threshold is not None:
        report["threshold"] = threshold_summary(runs, float(threshold), baseline)
    return report


def _fmt_rate(ev: dict[str, Any] | None, tp: dict[str, Any]) -> str:
    if tp.get("step") is None:
        return "—"
    if not ev or ev.get("pass_rate") is None:
        return "未评"
    return f"{float(ev['pass_rate']) * 100:.1f}%"


def format_report(report: dict[str, Any]) -> str:
    """把报告字典排成可读的文本表（主指标表 + 次指标 + 资源总账）。"""
    t = report["time_budget_minutes"]
    lines: list[str] = []
    lines.append(f"== 同卡时验证成绩（T={t:g} 分钟，{report['split']}，贪心一次通过率，每题只计一次）==")
    e0 = report.get("e0")
    if e0:
        lines.append(
            f"E0 基座: {e0['passed']}/{e0['n']} = {float(e0['pass_rate']) * 100:.1f}%"
        )
    else:
        lines.append("E0 基座: （未找到 runs/eval/e0--" + report["split"] + ".summary.json）")
    header = (
        f"{'run_id':<10} {'arm':<4} {'seed':<4} {'采样步':>4} {'停止':<12} {'用时h':>6} "
        f"{'25%':>7} {'50%':>7} {'75%':>7} {'100%':>7} {'混合组/百份':>9} {'追加':>4} {'跳过':>4}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for rep in report["runs"]:
        tps = {tp["frac"]: tp for tp in rep["time_points"]}
        cells = [_fmt_rate(tps[k].get("eval"), tps[k]) for k in FRAC_KEYS]
        lines.append(
            f"{rep['run_id']:<10} {str(rep['arm']):<4} {str(rep['seed']):<4} {rep['sampling_steps']:>4} "
            f"{str(rep['stop_reason']):<12} {rep['hours']:>6.2f} "
            f"{cells[0]:>7} {cells[1]:>7} {cells[2]:>7} {cells[3]:>7} "
            f"{rep['signal']['mean_mixed_per_100']:>9} {rep['signal']['append_total']:>4} "
            f"{rep['signal']['skipped_no_signal']:>4}"
        )
    thr = report.get("threshold")
    if thr:
        lines.append("")
        lines.append(f"-- 次指标：验证通过率 >= {float(thr['threshold']) * 100:.1f}% 的首次达标时间点 --")
        for rid, info in thr["runs"].items():
            if not info["hit"]:
                lines.append(f"{rid:<10} 未达标")
                continue
            s = f"{rid:<10} 首次达标于 {info['frac']}% 时间点（step {info['step']}，用时 {info['minutes']:g} 分钟）"
            if info.get("savings_vs_baseline") is not None:
                s += f" | 相对基线节约 {info['savings_vs_baseline'] * 100:.1f}%"
            lines.append(s)
    lines.append("")
    lines.append("-- 资源总账 --")
    res_header = (
        f"{'run_id':<10} {'训练秒':>7} {'评测秒':>7} {'合计秒':>7} {'history份/通过率':>16} {'生成token':>18} {'token/h':>9} "
        f"{'有效更新':>5} {'峰值显存GB':>7}"
    )
    lines.append(res_header)
    for rep in report["runs"]:
        h = rep.get("history")
        hist_str = f"{h['samples']}/{float(h['pass_rate']) * 100:.1f}%" if h and h["samples"] else "-"
        ev_s = rep.get("timepoint_eval_s")
        duration = f"{ev_s:>8.1f} {rep['training_plus_eval_s']:>8.1f}" if ev_s is not None else "       —        —"
        lines.append(
            f"{rep['run_id']:<10} {rep['elapsed_s']:>8.0f} {duration} {hist_str:>16} "
            f"{str(rep['tokens']['total']):>18} {str(rep['tokens']['per_hour']):>9} "
            f"{str(rep['optimizer_updates']):>5} {rep['peak_vram_gb']:>7.2f}"
        )
    return "\n".join(lines)


def cmd_report(args: argparse.Namespace) -> int:
    """`python -m budget report` 的入口（读本机 runs/real 与 runs/eval，不加载模型）。"""
    try:
        run_ids = [x.strip() for x in str(args.run_ids).split(",") if x.strip()]
        if not run_ids:
            raise ValueError("--run-ids 不能为空")
        if float(args.time_budget_minutes) <= 0:
            raise ValueError("--time-budget-minutes 必须 > 0")
        runs_root = Path(args.runs_root) if args.runs_root else REAL_RUNS_DIR
        eval_root = Path(args.eval_root) if args.eval_root else EVAL_DIR
        report = build_report(
            run_ids, runs_root=runs_root, eval_root=eval_root, split=args.split,
            time_budget_minutes=float(args.time_budget_minutes),
            threshold=args.threshold, baseline=args.baseline,
        )
    except (DataError, ValueError, OSError) as exc:
        print(f"[report] 失败：{exc}", file=sys.stderr)
        return 1
    print(format_report(report))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n[report] 已写 {args.json_out}")
    return 0
