"""阶段 3：report 子命令的离线测试（读本机 runs/real 与 runs/eval，不加载模型）。

覆盖：
- build_run_report：时间点挑步、累计 token 曲线（首轮历史 + 训练步）、评测汇总查找、信号均值；
- threshold_summary：首次达标时间点与相对基线节约比例（未达标/基线未达标 → None）；
- format_report：表格里出现各臂、通过率、未达标字样；
- cmd_report：运行不存在返回 1。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from budget.__main__ import main
from budget.report import (
    build_report,
    build_run_report,
    first_hit,
    format_report,
    threshold_summary,
)


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _make_run(
    root: Path,
    run_id: str,
    *,
    arm: str = "E4",
    seed: int = 17,
    elapsed: list[float] | None = None,
    eval_rates: dict[str, float] | None = None,
    with_history: bool = True,
) -> None:
    """造一个训练运行目录（steps/samples/manifest/config）与对应的 runs/eval 产物。"""
    run_dir = root / "real" / run_id
    elapsed = elapsed or [1800.0, 2400.0, 3000.0, 3600.0, 4200.0, 5400.0]
    steps = []
    for i, es in enumerate(elapsed, start=1):
        steps.append({
            "step": i, "elapsed_s": es, "passes": 8, "samples": 16, "reward_mean": 0.5,
            "mixed_groups_per_100_samples": 25.0, "nonzero_adv_frac": 0.5,
            "covered_tasks": 2, "append_count": 1 if i % 2 == 0 else 0,
            "truncated": 0, "timeouts": 0, "skipped_no_signal": (i == 3),
        })
    _write_jsonl(run_dir / "steps.jsonl", steps)
    samples = []
    if with_history:
        for j in range(4):
            samples.append({"stage": "history", "step": 0, "completion_tokens": 100})
    for i in range(1, len(steps) + 1):
        for j in range(16):
            samples.append({"stage": "train", "step": i, "completion_tokens": 50})
    _write_jsonl(run_dir / "samples.jsonl", samples)
    _write_json(run_dir / "config.json", {"arm": arm, "seed": seed, "strategy_version": f"{arm.lower()}-v1"})
    _write_json(run_dir / "manifest.json", {
        "stop_reason": "time_budget", "elapsed_s": elapsed[-1], "optimizer_updates": len(steps) - 1,
        "skipped_no_signal": 1, "blocks_total": 2 * len(steps), "samples_total": 16 * len(steps),
        "history": {"tasks": 1, "samples": 4, "passes": 2, "pass_rate": 0.5} if with_history else None,
        "peak_vram_bytes": 5 * 2 ** 30,
    })
    for frac, rate in (eval_rates or {}).items():
        passed = int(round(rate * 42))
        _write_json(root / "eval" / f"{run_id}-t{frac}--validation.summary.json", {
            "n": 42, "passed": passed, "pass_rate": passed / 42,
            "label": f"{run_id}-t{frac}", "split": "validation",
        })


def test_build_run_report_time_points_tokens_and_evals(tmp_path):
    _make_run(tmp_path, "e4-s17", elapsed=[1800.0, 2400.0, 3000.0, 3600.0, 4200.0, 5400.0],
              eval_rates={"50": 0.5, "75": 0.6, "100": 0.7})
    rep = build_run_report(
        "e4-s17", runs_root=tmp_path / "real", eval_root=tmp_path / "eval",
        time_budget_minutes=90.0,
    )
    # T=5400s：25%=1350 < 1800 → None；50%=2700 → 第2步；75%=4050 → 第4步（4200 已超）；100%=5400 → 第6步
    picks = {tp["frac"]: tp["step"] for tp in rep["time_points"]}
    assert picks == {"25": None, "50": 2, "75": 4, "100": 6}
    tp = {x["frac"]: x for x in rep["time_points"]}
    assert tp["25"]["eval"] is None and tp["25"]["cum_tokens"] is None
    assert tp["50"]["eval"]["label"] == "e4-s17-t50"
    assert tp["50"]["eval"]["pass_rate"] == pytest.approx(21 / 42)
    # token：历史 4×100=400；第 2 步累计 400 + 2×16×50 = 2000；第 4 步 3600；第 6 步 400 + 6×800 = 5200
    assert tp["50"]["cum_tokens"] == 2000
    assert tp["75"]["cum_tokens"] == 3600
    assert tp["100"]["cum_tokens"] == 5200
    assert rep["tokens"] == {
        "history": 400, "train": 4800, "total": 5200, "per_hour": round(5200 / (5400 / 3600)),
    }
    # 曲线长度 = 步数；混合组均值 25.0；追加次数 3（第 2/4/6 步）；跳过 1
    assert len(rep["curve"]) == 6
    assert rep["signal"]["mean_mixed_per_100"] == 25.0
    assert rep["signal"]["append_total"] == 3
    assert rep["signal"]["skipped_no_signal"] == 1
    assert rep["arm"] == "E4" and rep["seed"] == 17 and rep["stop_reason"] == "time_budget"


def test_build_run_report_missing_run_raises(tmp_path):
    from budget.data import DataError

    with pytest.raises(DataError):
        build_run_report("no-such", runs_root=tmp_path / "real", eval_root=tmp_path / "eval")


def test_use_completed_save_time_and_skip_unarchived_steps(tmp_path):
    _make_run(tmp_path, "e4", elapsed=[100, 140, 145, 301])
    _write_json(tmp_path / "real/e4/checkpoint_times.json", {"1": 110, "3": 155, "4": 312})
    rep = build_run_report("e4", runs_root=tmp_path / "real", eval_root=tmp_path / "eval",
                           time_budget_minutes=10)
    assert [(p["step"], p["elapsed_s"]) for p in rep["time_points"]] == [
        (1, 110), (3, 155), (4, 312), (4, 312)]


def test_report_prefers_eval_step_over_pick(tmp_path):
    # 检查点每 checkpoint_every 步才存：评测产物里的 step 才是真正评测的完整检查点
    _make_run(tmp_path, "e4-s17", eval_rates={"50": 0.5})
    p = tmp_path / "eval" / "e4-s17-t50--validation.summary.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["step"] = 1
    doc["frac"] = "50"
    p.write_text(json.dumps(doc), encoding="utf-8")
    rep = build_run_report(
        "e4-s17", runs_root=tmp_path / "real", eval_root=tmp_path / "eval", time_budget_minutes=90.0,
    )
    tp = {x["frac"]: x for x in rep["time_points"]}
    assert tp["50"]["step"] == 1 and tp["50"]["eval"]["step"] == 1
    assert tp["50"]["cum_tokens"] == 400 + 16 * 50       # 第 1 步的累计 token（历史 400）


def test_threshold_first_hit_and_savings(tmp_path):
    # 基线 E1：50% 时间点达标；E4：75% 时间点才达标 → 节约 = 1 − 67.5/45 = −0.5（更慢）
    _make_run(tmp_path, "e1-s17", arm="E1", with_history=False,
              eval_rates={"25": 0.4, "50": 0.62, "75": 0.65, "100": 0.7})
    _make_run(tmp_path, "e4-s17", arm="E4",
              eval_rates={"50": 0.55, "75": 0.66, "100": 0.7})
    rep = build_report(
        ["e1-s17", "e4-s17"], runs_root=tmp_path / "real", eval_root=tmp_path / "eval",
        time_budget_minutes=90.0, threshold=0.6, baseline="e1-s17",
    )
    thr = rep["threshold"]
    assert thr["runs"]["e1-s17"]["hit"] is True and thr["runs"]["e1-s17"]["frac"] == "50"
    assert thr["runs"]["e1-s17"]["minutes"] == 45.0
    assert thr["runs"]["e4-s17"]["frac"] == "75" and thr["runs"]["e4-s17"]["minutes"] == 67.5
    assert thr["runs"]["e4-s17"]["savings_vs_baseline"] == pytest.approx(-0.5)
    # E1 无首轮历史：token 只有训练部分
    e1 = next(r for r in rep["runs"] if r["run_id"] == "e1-s17")
    assert e1["tokens"]["history"] == 0 and e1["tokens"]["total"] == 6 * 16 * 50


def test_eval_time_separate_and_unknown_for_legacy_runs(tmp_path):
    _make_run(tmp_path, "a", eval_rates={"50": 0.5, "75": 0.55})
    paths = dict(runs_root=tmp_path / "real", eval_root=tmp_path / "eval")
    assert build_run_report("a", **paths)["training_plus_eval_s"] is None
    for path in paths["eval_root"].glob("*.summary.json"):
        _write_json(path, dict(json.loads(path.read_text()), eval_wall_s=7.5))
    report = build_report(["a"], **paths)
    assert report["runs"][0]["timepoint_eval_s"] == 15
    assert report["runs"][0]["training_plus_eval_s"] == 5415
    assert "5415.0" in format_report(report)


def test_threshold_not_reached_and_missing_eval(tmp_path):
    _make_run(tmp_path, "e4-s17", eval_rates={"50": 0.52})
    rep = build_run_report("e4-s17", runs_root=tmp_path / "real", eval_root=tmp_path / "eval",
                           time_budget_minutes=90.0)
    assert first_hit(rep["time_points"], 0.6) is None
    thr = threshold_summary([rep], 0.6, baseline_run_id="e4-s17")
    assert thr["runs"]["e4-s17"] == {"hit": False, "frac": None, "step": None, "minutes": None}


def test_format_report_renders_table(tmp_path):
    _make_run(tmp_path, "e1-s17", arm="E1", with_history=False,
              eval_rates={"50": 0.62, "75": 0.65})       # 100% 未评测 → 记「未评」
    _write_json(tmp_path / "eval" / "e0--validation.summary.json",
                {"n": 42, "passed": 21, "pass_rate": 0.5})
    rep = build_report(["e1-s17"], runs_root=tmp_path / "real", eval_root=tmp_path / "eval",
                       time_budget_minutes=90.0, threshold=0.6, baseline="e1-s17")
    text = format_report(rep)
    assert "E0 基座: 21/42 = 50.0%" in text
    assert "e1-s17" in text
    assert "61.9%" in text and "64.3%" in text           # 26/42、27/42（按 42 题取整后重算比例）
    assert "—" in text and "未评" in text                # 25% 无可选步；100% 有步但没评测产物
    assert "首次达标于 50% 时间点" in text
    assert "资源总账" in text


def test_cmd_report_missing_run_returns_1(tmp_path, capsys):
    code = main([
        "report", "--run-ids", "no-such-run", "--time-budget-minutes", "90",
        "--runs-root", str(tmp_path / "real"), "--eval-root", str(tmp_path / "eval"),
    ])
    assert code == 1
    assert "找不到" in capsys.readouterr().err
