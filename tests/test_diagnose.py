"""预实验诊断（S1-4）的离线测试：追加探查、选题回放、扩量门槛、外推与 CLI。

不需要 Docker / 模型：用一份手工构造的 10 题 × 3 批 × 4 份运行目录（PASS_TABLE）验证全部口径。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from budget.__main__ import main
from budget.eval import (
    analyze_append_probe,
    analyze_topic_replay,
    build_pilot_report,
    evaluate_gates,
    expand_decision,
    extrapolate_100,
)

# 10 道题的逐批通过数（每批 4 份里的通过数）：手工可算
TASK_IDS = [786, 602, 626, 773, 754, 627, 728, 611, 765, 766]
PASS_TABLE = {
    786: [2, 0, 1],
    602: [2, 0, 0],
    626: [0, 0, 1],
    773: [0, 0, 0],
    754: [4, 1, 4],
    627: [1, 2, 0],
    728: [3, 3, 3],
    611: [1, 1, 1],
    765: [0, 2, 2],
    766: [2, 4, 2],
}


def _write_synthetic_run(
    run_dir: Path,
    pass_table: dict[int, list[int]] = PASS_TABLE,
    *,
    ledger_ok: bool = True,
    reference_check: dict | None = None,
) -> Path:
    """按逐批通过数表写一份最小的预实验运行目录（config/manifest/generations/judge）。"""
    if reference_check is None:
        reference_check = {"checked": len(pass_table), "passed": len(pass_table), "failed": []}
    run_dir.mkdir(parents=True, exist_ok=True)
    task_ids = list(pass_table)
    generations, judge_rows = [], []
    status_counts = Counter()
    for tid in task_ids:
        passes = pass_table[tid]
        for batch in range(1, len(passes) + 1):
            for slot in range(4):
                aid = f"t{tid}-b{batch}-s{slot}"
                generations.append({
                    "attempt_id": aid, "task_id": tid, "batch": batch, "slot": slot,
                    "text": "def f(x):\n    return x", "truncated": False,
                    "completion_tokens": 10, "elapsed_ms": 1.0, "sample_seed": 1, "prompt_tokens": 5,
                })
                passed = slot < passes[batch - 1]
                status = "passed" if passed else "failed"
                status_counts[status] += 1
                judge_rows.append({
                    "attempt_id": aid, "task_id": tid, "batch": batch, "slot": slot,
                    "status": status, "reward": 1.0 if passed else 0.0,
                    "error_code": None if passed else "wrong_answer",
                    "elapsed_ms": 5.0, "parse_mode": "raw",
                })
    samples = len(judge_rows)

    (run_dir / "config.json").write_text(json.dumps({
        "command": "pilot", "run_id": run_dir.name, "tasks": len(task_ids), "task_ids": task_ids,
        "batches_per_task": 3, "copies_per_batch": 4, "seed": 1224,
    }, ensure_ascii=False), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_type": "pilot", "kind": "real", "task_ids": task_ids,
        "budget": {
            "batches": len(task_ids) * 3, "samples": samples,
            "max_tokens_cap": samples * 384, "actual_tokens": samples * 10, "truncated": 0,
        },
        "timings": {"load_s": 10.0, "generate_wall_s": 100.0, "write_s": 1.0},
        "ledger_balanced": ledger_ok,
    }, ensure_ascii=False), encoding="utf-8")
    (run_dir / "generations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in generations) + "\n", encoding="utf-8"
    )
    (run_dir / "judge.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in judge_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "run_id": run_dir.name, "backend": "isolated", "tests_version": "mbpp-sanitized@test",
        "samples": samples, "status_counts": dict(sorted(status_counts.items())),
        "reward_sum": float(sum(r["reward"] for r in judge_rows)), "rewards_valid": samples,
        "pass_rate": sum(r["reward"] for r in judge_rows) / samples,
        "parse_mode_counts": {"raw": samples}, "error_codes": {},
        "elapsed_ms_sum": samples * 5.0, "ledger_ok": ledger_ok,
        "reference_check": reference_check,
    }
    (run_dir / "judge_summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# 追加探查
# ---------------------------------------------------------------------------


def test_append_probe_hand_values():
    probe = analyze_append_probe(PASS_TABLE)
    # 第 2 批全错的 4 题：786(上次有成功, 第3批 1>0 有通过)、602(上次有成功, 第3批 0)、
    # 626(上次全错, 第3批 1>0 有通过)、773(上次全错, 第3批 0)
    success = probe["strata"]["prev_success"]
    assert (success["denominator"], success["third_any_pass"], success["rate"]) == (2, 1, 0.5)
    all_wrong = probe["strata"]["prev_all_wrong"]
    assert (all_wrong["denominator"], all_wrong["third_any_pass"], all_wrong["rate"]) == (2, 1, 0.5)

    # 对照组：全部 30 个 4 份批里混合组（0<passes<4）17 个；按批号分别 6 / 5 / 6
    ref = probe["switch_reference"]
    assert (ref["mixed_batches"], ref["batches"]) == (17, 30)
    assert abs(ref["rate"] - 17 / 30) < 1e-9
    assert probe["mixed_by_batch_index"]["1"] == {"mixed": 6, "batches": 10}
    assert probe["mixed_by_batch_index"]["2"] == {"mixed": 5, "batches": 10}
    assert probe["mixed_by_batch_index"]["3"] == {"mixed": 6, "batches": 10}


def test_append_probe_reports_empty_denominators_honestly():
    probe = analyze_append_probe({1: [4, 4, 4], 2: [1, 2, 3]})  # 没有「第 2 批全错」的题
    assert probe["strata"]["prev_success"]["denominator"] == 0
    assert probe["strata"]["prev_success"]["rate"] is None
    assert probe["strata"]["prev_all_wrong"]["rate"] is None


# ---------------------------------------------------------------------------
# 选题回放（固定 vs 动态）
# ---------------------------------------------------------------------------


def test_topic_replay_compares_fixed_and_dynamic_after_selected_updates():
    # 两题首批都是 2/4 → 第 2 批平局，平局流选出一道 P
    probe = analyze_topic_replay({1: [2, 0, 0], 2: [2, 0, 0]}, seed=1224, explore_rate=0.0)
    picked = probe["round2"][0]["picked"]
    other = 2 if picked == 1 else 1
    # 只有选中题 P 的第 2 批被用：0/4 → P 动态分数变 2/8=0.25；另一道未选，停在 2/4（0.5）
    table = {picked: [2, 0, 0], other: [2, 2, 2]}
    rep = analyze_topic_replay(table, seed=1224, explore_rate=0.0)
    assert rep["pairs"] == [[1, 2]]
    assert rep["round2"][0]["picked"] == picked
    # 第 3 批：固定难度仍平局 → 同一条平局流仍选 P；动态难度 0.25 < 0.5 → 改选另一道
    assert rep["diff_pairs"] == 1
    assert rep["diffs"] == [{"pair": [1, 2], "fixed": picked, "dynamic": other}]
    # 同种子可复现
    assert analyze_topic_replay(table, seed=1224, explore_rate=0.0) == rep


def test_topic_replay_ignores_unselected_second_batch_results():
    # 同一份表，只改「未被选中题」第 2、3 批的观测值 → 第 3 批的选择必须完全相同
    probe = analyze_topic_replay({1: [2, 0, 0], 2: [2, 0, 0]}, seed=1224, explore_rate=0.0)
    picked = probe["round2"][0]["picked"]
    other = 2 if picked == 1 else 1
    table_a = {picked: [2, 0, 0], other: [2, 0, 0]}
    table_b = {picked: [2, 0, 0], other: [2, 4, 4]}   # 未选中的题变成全对也不得影响决策
    ra = analyze_topic_replay(table_a, seed=1224, explore_rate=0.0)
    rb = analyze_topic_replay(table_b, seed=1224, explore_rate=0.0)
    assert ra["round3_fixed"] == rb["round3_fixed"]
    assert ra["round3_dynamic"] == rb["round3_dynamic"]


# ---------------------------------------------------------------------------
# 扩量门槛与外推
# ---------------------------------------------------------------------------


def test_evaluate_gates_and_decision():
    gates = evaluate_gates(
        samples=120, status_counts={"passed": 30, "failed": 90}, pass_table=PASS_TABLE,
        ledger_ok=True, reference_check={"checked": 10, "passed": 10, "failed": []},
    )
    assert all(g["ok"] is True for g in gates)
    assert expand_decision(gates) == {"can_expand": True, "blocking": [], "unknown": []}

    # 五道门槛同时不过：参考解失败、账目不平、有 infra_error、截断 13/120>10%、首批有对有错 1 题
    bad = evaluate_gates(
        samples=120,
        status_counts={"passed": 30, "failed": 76, "truncated": 13, "infra_error": 1},
        pass_table={1: [0, 0, 0], 2: [4, 4, 4], 3: [1, 1, 1]},
        ledger_ok=False,
        reference_check={"checked": 3, "passed": 2, "failed": [2]},
    )
    by_name = {g["name"]: g["ok"] for g in bad}
    assert by_name == {
        "参考解": False, "账目": False, "服务异常(infra_error)": False,
        "截断率": False, "首批有对有错题数": False,
    }
    decision = expand_decision(bad)
    assert decision["can_expand"] is False and len(decision["blocking"]) == 5

    # 没做参考解检查 → 记为 None（不拦，但列在 unknown）
    unknown = evaluate_gates(
        samples=12, status_counts={"passed": 5, "failed": 7},
        pass_table={1: [2, 2, 2], 2: [2, 2, 2]}, ledger_ok=True, reference_check=None,
    )
    assert {g["name"]: g["ok"] for g in unknown}["参考解"] is None
    assert expand_decision(unknown)["unknown"] == ["参考解"]
    assert expand_decision(unknown)["can_expand"] is True


def test_extrapolate_100_from_manifest():
    manifest = {"budget": {"samples": 120},
                "timings": {"load_s": 10.0, "generate_wall_s": 100.0, "write_s": 1.0}}
    ext = extrapolate_100(manifest, {"elapsed_ms_sum": 50000.0}, tasks_done=10)
    assert ext["target_tasks"] == 100 and ext["target_samples"] == 1200
    assert ext["scale"] == 10.0
    assert ext["load_s"] == 10.0          # 加载只算一次
    assert ext["generate_s"] == 1000.0    # 逐题部分 × 10
    assert ext["judge_s"] == 500.0
    assert ext["write_s"] == 10.0
    assert ext["total_s"] == 1520.0


# ---------------------------------------------------------------------------
# 报告与 diagnose CLI
# ---------------------------------------------------------------------------


def test_build_pilot_report_and_cli_diagnose(tmp_path, capsys):
    run_dir = _write_synthetic_run(tmp_path / "pilot10", PASS_TABLE)
    report = build_pilot_report(run_dir)
    assert (report["tasks"], report["batches"], report["samples"]) == (10, 30, 120)
    assert report["pass_table"] == PASS_TABLE
    assert report["append_probe"]["strata"]["prev_success"]["denominator"] == 2
    assert report["expand"]["can_expand"] is True
    assert report["extrapolate_100"]["target_samples"] == 1200
    assert report["truncation_rate"] == 0.0

    code = main(["diagnose", "--run-id", "pilot10", "--out-root", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "追加探查" in out and "选题回放" in out and "扩量门槛" in out
    assert "可以扩到 100 题" in out and "外推 100 题" in out
    assert "786: 2 0 1" in out
    assert "上次首批有成功：1/2 = 50.0%" in out


def test_diagnose_pilot_requires_judge_and_reports_blocked_expand(tmp_path, capsys):
    # 没判题：提示先跑 judge，并返回 1
    run_dir = _write_synthetic_run(tmp_path / "p1", PASS_TABLE)
    (run_dir / "judge.jsonl").unlink()
    assert main(["diagnose", "--run-id", "p1", "--out-root", str(tmp_path)]) == 1
    assert "judge" in capsys.readouterr().err

    # 门槛不通过（参考解失败 + 账目不平）→ 结论「先别扩量」
    _write_synthetic_run(
        tmp_path / "p2", PASS_TABLE, ledger_ok=False,
        reference_check={"checked": 10, "passed": 9, "failed": [786]},
    )
    assert main(["diagnose", "--run-id", "p2", "--out-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "先别扩量" in out and "参考解" in out and "账目" in out


def test_diagnose_default_search_finds_committed_sim_run(capsys):
    # 不带 --out-root 时默认先在 runs/sim/ 找（仓库里有 s1224-b2）
    assert main(["diagnose", "--run-id", "s1224-b2"]) == 0
    out = capsys.readouterr().out
    assert "16 份" in out and "组长分布" in out
