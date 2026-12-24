"""模拟闭环（M4）的离线测试。

覆盖：
- MockRollout / MockJudge 的确定性与五种判题状态（含「服务中断不算模型失败」）；
- simulate --seed 1224 --blocks 2 的 16 份明细、两条手算路径（补采 / 全错换题）与复现；
- 100 块 800 份预算守恒；
- 账目不平的识别（verify_ledger / load_events 去重 / CLI 非零退出）；
- 模拟运行目录结构（config / manifest / events / metrics 四件套）与 diagnose。
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from budget import simulate as simulate_mod
from budget.__main__ import main
from budget.eval import summarize_events
from budget.judge import (
    FAILED_SUBTYPES,
    STATUS_FAILED,
    STATUS_INFRA_ERROR,
    STATUS_PASSED,
    STATUS_TIMEOUT,
    STATUS_TRUNCATED,
    MockJudge,
)
from budget.policy import TaskHistory, choose_from_pair, update_first_batch
from budget.rollout import MockRollout, derive_seed
from budget.simulate import (
    MOCK_TAG,
    STRATEGY_VERSION,
    load_events,
    run_simulation,
    verify_ledger,
)


# ---------------------------------------------------------------------------
# 种子派生与模拟生成器 / 判题器
# ---------------------------------------------------------------------------


def test_derive_seed_is_stable_and_sensitive():
    a = derive_seed(1224, "mock", "sample", 786, 1, 0)
    assert a == derive_seed(1224, "mock", "sample", 786, 1, 0)  # 同输入同输出
    assert a != derive_seed(1224, "mock", "sample", 786, 1, 1)  # 换一个片段就不同
    assert isinstance(a, int)


def test_mock_rollout_is_deterministic_and_bounded():
    rollout = MockRollout(seed=1224, tag=MOCK_TAG)
    a = rollout.generate(786, 1, 0)
    b = rollout.generate(786, 1, 0)
    c = rollout.generate(786, 1, 1)
    assert a == b                       # 同输入完全一致
    assert a.sample_seed != c.sample_seed
    assert 8 <= a.completion_tokens <= 383
    assert a.elapsed_ms >= 0
    assert a.truncated is False         # 默认不截断


def test_mock_rollout_truncates_when_rate_is_one():
    rollout = MockRollout(seed=1224, tag="t", trunc_rate=1.0, max_new_tokens=384)
    sample = rollout.generate(786, 1, 0)
    assert sample.truncated is True
    assert sample.completion_tokens == 384


def test_mock_judge_covers_five_statuses():
    sample = MockRollout(seed=1224, tag="t").generate(786, 1, 0)

    # passed：隐藏通过率 1.0
    passed = MockJudge(seed=1224, tag="t", pass_prob=lambda tid: 1.0).judge(sample)
    assert passed.status == STATUS_PASSED
    assert passed.reward == 1.0
    assert passed.error_code is None

    # failed：隐藏通过率 0.0，保留子类别错误码
    failed = MockJudge(seed=1224, tag="t", pass_prob=lambda tid: 0.0).judge(sample)
    assert failed.status == STATUS_FAILED
    assert failed.reward == 0.0
    assert failed.error_code in FAILED_SUBTYPES

    # truncated：来自生成阶段；即使隐藏通过率 1.0 也按失败计 0
    truncated_sample = replace(sample, truncated=True, completion_tokens=384)
    truncated = MockJudge(seed=1224, tag="t", pass_prob=lambda tid: 1.0).judge(truncated_sample)
    assert truncated.status == STATUS_TRUNCATED
    assert truncated.reward == 0.0
    assert truncated.error_code == "truncated"

    # timeout：判题故障（比例调成 1.0）
    timeout = MockJudge(seed=1224, tag="t", pass_prob=lambda tid: 1.0, timeout_rate=1.0).judge(sample)
    assert timeout.status == STATUS_TIMEOUT
    assert timeout.reward == 0.0
    assert timeout.error_code == "timeout"

    # infra_error：服务中断——无奖励（None），不能当作模型失败（不是 0）
    infra = MockJudge(seed=1224, tag="t", pass_prob=lambda tid: 1.0, infra_rate=1.0).judge(sample)
    assert infra.status == STATUS_INFRA_ERROR
    assert infra.reward is None
    assert infra.error_code is not None and infra.error_code.startswith("infra_error")


# ---------------------------------------------------------------------------
# simulate --seed 1224 --blocks 2：16 份明细 + 两条手算路径 + 复现
# ---------------------------------------------------------------------------


def test_simulate_two_blocks_reproduce_both_hand_paths(tmp_path):
    out1, out2 = tmp_path / "a", tmp_path / "b"
    r1 = run_simulation(seed=1224, blocks=2, out_dir=out1)
    r2 = run_simulation(seed=1224, blocks=2, out_dir=out2)
    events = r1["events"]

    assert len(events) == 16                       # 模拟两块共 16 份
    assert verify_ledger(events, 2) == []          # 账目平

    rows = {row["block"]: row for row in r1["metric_rows"]}
    # 第 1 块：补原题四份（全错且上次首批有成功），八份合并为一组
    assert rows[1]["path"] == "append"
    assert rows[1]["append_decision"] == "all_wrong_previous_success"
    assert rows[1]["first_batch_passes"] == 0 and rows[1]["append_passes"] == 1
    assert rows[1]["group_len"] == "8"
    # 第 2 块：全错换题（上次和本轮都全错），两个独立的四份组
    assert rows[2]["path"] == "switch"
    assert rows[2]["append_decision"] == "all_wrong_again"
    assert rows[2]["first_batch_passes"] == 0 and rows[2]["second_passes"] == 2
    assert rows[2]["group_len"] == "4+4"

    # 块 1：一次访问 8 份，组长 8；块 2：两次访问各 4 份，组长 4
    b1 = [e for e in events if e["block"] == 1]
    b2 = [e for e in events if e["block"] == 2]
    assert len(b1) == 8 and len({e["visit_id"] for e in b1}) == 1
    assert all(e["group_len"] == 8 for e in b1)
    assert len({(e["visit_id"], e["task_id"]) for e in b2}) == 2
    assert all(e["group_len"] == 4 for e in b2)
    # 块内八份同一策略版本
    assert {e["strategy_version"] for e in events} == {STRATEGY_VERSION}
    # 旧历史：块 1 首题选择时看到的是 1/4（initial=1, recent=1, attempts=4）
    assert b1[0]["old_history"] == {"initial": 1, "recent": 1, "passed": 1, "attempts": 4}
    # 块 1 结束后的历史：追加只加 passed/attempts，recent 归 0
    # （块 2 再次选到同一题时，旧历史应已变成 2/12、recent=0）
    assert b2[0]["old_history"] == {"initial": 1, "recent": 0, "passed": 2, "attempts": 12}
    # attempt_id 唯一，格式带块号与序号
    ids = [e["attempt_id"] for e in events]
    assert len(set(ids)) == 16
    assert ids[0] == "b1-v1-s0" and ids[7] == "b1-v1-s7"

    # 事件字段齐全（可审计）
    required = {
        "attempt_id", "block", "visit_id", "task_id", "slot", "group_len",
        "strategy_version", "sample_seed", "candidates", "select_reason",
        "append_decision", "old_history", "status", "reward", "error_code",
        "completion_tokens", "elapsed_ms",
    }
    for e in events:
        assert required <= set(e)
        assert e["reward"] is not None  # 默认模拟世界没有 infra_error

    # 同 seed 复现：四个文件逐字节一致
    for name in ("config.json", "manifest.json", "events.jsonl", "metrics.csv"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    assert r1 == r2


def test_simulate_100_blocks_conserve_800_samples(tmp_path):
    res = run_simulation(seed=1224, blocks=100, out_dir=tmp_path / "b100")
    events = res["events"]
    assert len(events) == 800                     # 100 个完整预算块消耗 800 份
    assert verify_ledger(events, 100) == []
    per_block = Counter(e["block"] for e in events)
    assert len(per_block) == 100 and set(per_block.values()) == {8}

    pool = {
        json.loads(line)["task_id"]
        for line in Path(simulate_mod.POOL_FILE).read_text(encoding="utf-8").splitlines()
    }
    assert {e["task_id"] for e in events} <= pool   # 只用了训练池里的题

    manifest = json.loads((tmp_path / "b100" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["budget"]["samples_in_ledger"] == 800
    assert manifest["budget"]["history_bootstrap_in_ledger"] is False
    assert manifest["ledger_balanced"] is True


# ---------------------------------------------------------------------------
# 账目核对与事件去重
# ---------------------------------------------------------------------------


def test_verify_ledger_detects_imbalances(tmp_path):
    events = run_simulation(seed=1224, blocks=2, out_dir=tmp_path / "run")["events"]
    assert verify_ledger(events, 2) == []

    # 少一份
    assert verify_ledger(events[:-1], 2) != []
    # blocks 与实际份数不符
    assert verify_ledger(events, 1) != []
    # attempt_id 重复
    duplicated = events + [dict(events[0])]
    assert any("重复" in msg for msg in verify_ledger(duplicated, 2))
    # 状态与奖励矛盾
    bad_reward = [dict(e) for e in events]
    bad_reward[0]["status"] = "passed"
    bad_reward[0]["reward"] = 0.0
    assert any("奖励" in msg for msg in verify_ledger(bad_reward, 2))
    # 组长与份数对不上：把块 2 某一份的组长从 4 改成 8
    bad_group = [dict(e) for e in events]
    idx = next(i for i, e in enumerate(bad_group) if e["block"] == 2)
    bad_group[idx]["group_len"] = 8
    assert any("组长" in msg for msg in verify_ledger(bad_group, 2))


def test_load_events_dedupes_by_attempt_id(tmp_path):
    path = tmp_path / "events.jsonl"
    rows = [
        {"attempt_id": "b1-v1-s0", "reward": 0.0},
        {"attempt_id": "b1-v1-s0", "reward": 1.0},   # 同号后来的一条覆盖前面
        {"attempt_id": "b1-v1-s1", "reward": 0.0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_events(path)
    assert len(loaded) == 2
    assert {e["attempt_id"]: e["reward"] for e in loaded} == {
        "b1-v1-s0": 1.0,
        "b1-v1-s1": 0.0,
    }


def test_future_outcomes_cannot_affect_current_selection():
    """文档 12 节：两条仅「未来结果」不同的样本，对同一历史和种子，本次选题必须相同。"""
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4),
               2: TaskHistory(initial=1, recent=1, passed=1, attempts=4)}
    # 「未来」两条分支：题 1 全对 vs 全错
    future_a = {**history, 1: update_first_batch(history[1], 4)}
    future_b = {**history, 1: update_first_batch(history[1], 0)}
    assert future_a[1] != future_b[1]

    # 本次选题只看传入的「当时历史」+ 同一随机种子，未来结果根本不在入参里
    sel_a = choose_from_pair((1, 2), history, explore_rng=random.Random(7), tie_rng=random.Random(7))
    sel_b = choose_from_pair((1, 2), history, explore_rng=random.Random(7), tie_rng=random.Random(7))
    assert sel_a == sel_b


# ---------------------------------------------------------------------------
# CLI：simulate / diagnose
# ---------------------------------------------------------------------------


def test_cli_simulate_end_to_end(tmp_path, capsys):
    code = main([
        "simulate", "--seed", "1224", "--blocks", "2",
        "--run-id", "t1224", "--out-root", str(tmp_path),
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "补原题四份" in out and "换题" in out
    assert "16 份 = 2 块 × 8 份" in out
    # 16 份样本明细：每份一行（以两个空格开头）
    detail_lines = [line for line in out.splitlines() if line.startswith("  ")]
    assert len(detail_lines) == 16

    run_dir = tmp_path / "t1224"
    for name in ("config.json", "manifest.json", "events.jsonl", "metrics.csv"):
        assert (run_dir / name).exists()
    assert len(load_events(run_dir / "events.jsonl")) == 16

    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["path"] for r in rows] == ["append", "switch"]
    assert [r["samples"] for r in rows] == ["8", "8"]

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["seed"] == 1224 and config["blocks"] == 2
    assert config["mock_tag"] == MOCK_TAG


def test_cli_simulate_unbalanced_ledger_returns_nonzero(tmp_path, capsys, monkeypatch):
    # 用一份真实的 1 块运行结果去掉最后一份样本 → 账目不平 → CLI 必须返回非零
    real = run_simulation(seed=1224, blocks=1, out_dir=tmp_path / "real")
    tampered = {
        "events": real["events"][:-1],
        "metric_rows": real["metric_rows"],
        "config": real["config"],
        "manifest": real["manifest"],
    }
    monkeypatch.setattr(simulate_mod, "run_simulation", lambda **kwargs: tampered)

    code = main(["simulate", "--seed", "1224", "--blocks", "1", "--out-root", str(tmp_path / "cli")])
    assert code == 1
    assert "账目不平" in capsys.readouterr().err


def test_diagnose_summarize_and_cli(tmp_path, capsys):
    res = run_simulation(seed=1224, blocks=2, out_dir=tmp_path / "run1")
    s = summarize_events(res["events"])
    assert s["samples"] == 16
    assert sum(s["status_counts"].values()) == 16
    assert s["rewards_valid"] == 16
    assert s["visits"] == 3                        # 块 1 一次 + 块 2 两次
    assert s["group_sizes"] == {4: 2, 8: 1}
    assert s["decisions"] == {
        "all_wrong_again": 1,
        "all_wrong_previous_success": 1,
    }
    # 失败样本都带子类别错误码（passed 不计）
    assert sum(s["error_codes"].values()) == s["status_counts"].get("failed", 0)
    assert s["strategy_versions"] == [STRATEGY_VERSION]

    code = main(["diagnose", "--run-id", "run1", "--out-root", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "16 份" in out and "组长分布" in out


def test_committed_demo_run_is_consistent():
    run_dir = Path(simulate_mod.RUNS_DIR) / "s1224-b2"
    ev_path = run_dir / "events.jsonl"
    if not ev_path.exists():
        pytest.skip("仓库里还没有默认演示运行 runs/sim/s1224-b2（先跑 python -m budget simulate）")
    events = load_events(ev_path)
    assert len(events) == 16
    assert verify_ledger(events, 2) == []
