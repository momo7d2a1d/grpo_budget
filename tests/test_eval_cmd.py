"""阶段 3：eval 子命令的离线测试（不加载模型）。

- load_split：validation 42 / test 257，题面与判题记录对齐；
- pick_time_steps：25/50/75/100% 时间点取「未超过上限的最后一步」；
- summarize_eval_rows：通过率 = 通过题数 / 有效题数；
- cmd_eval 的参数/路径错误返回 1（不进入真实模型加载）。
"""

from __future__ import annotations

import pytest

from budget.__main__ import main
from budget.eval import available_checkpoint_steps, load_split, pick_time_steps, summarize_eval_rows


def test_load_split_counts_and_alignment():
    prompts, tests = load_split("validation")
    assert len(prompts) == 42 and len(tests) == 42
    assert {int(p["task_id"]) for p in prompts} == set(tests)
    assert set(prompts[0]) == {"task_id", "prompt", "signature"}

    prompts_t, tests_t = load_split("test")
    assert len(prompts_t) == 257 and len(tests_t) == 257
    assert {int(p["task_id"]) for p in prompts_t} == set(tests_t)
    # 验证 / 测试 / 训练互不重叠
    train_p, _ = load_split("test")
    assert not ({int(p["task_id"]) for p in prompts} & {int(p["task_id"]) for p in train_p})


def test_pick_time_steps_last_checkpoint_not_exceeding():
    # T=10 分钟 = 600s；步 elapsed 120/250/400/560/590
    rows = [{"step": s, "elapsed_s": e} for s, e in zip([1, 2, 3, 4, 5], [120, 250, 400, 560, 590])]
    picks = pick_time_steps(rows, 10.0)
    # 25%=150 → 第1步；50%=300 → 第2步；75%=450 → 第3步；100%=600 → 第5步
    assert picks == {"25": 1, "50": 2, "75": 3, "100": 5}


def test_pick_time_steps_reports_none_when_nothing_before_limit():
    rows = [{"step": 1, "elapsed_s": 500.0}]
    picks = pick_time_steps(rows, 10.0)          # 25%=150s、50%=300s、75%=450s 都早于 500s → None
    assert picks["25"] is None and picks["50"] is None and picks["75"] is None
    assert picks["100"] == 1                     # 100%=600s ≥ 500s → 第1步


def test_pick_time_steps_with_large_history_time():
    # elapsed_s 是端到端累计（含首轮历史约 1740s）：25% 时间点可能整段都在建历史
    rows = [{"step": 1, "elapsed_s": 1800.0}, {"step": 2, "elapsed_s": 1870.0},
            {"step": 3, "elapsed_s": 1940.0}, {"step": 4, "elapsed_s": 2010.0}]
    picks = pick_time_steps(rows, 90.0)          # T=5400s：25%=1350 < 1800 → None
    assert picks["25"] is None
    assert picks["50"] == 4 and picks["75"] == 4 and picks["100"] == 4


def test_pick_time_steps_with_available_checkpoints():
    # 检查点每 5 步才存（step-5,10,...）：时间点只能在真正存了检查点的步里挑
    rows = [{"step": s, "elapsed_s": s * 72.2} for s in range(1, 76)]   # 75 步共 5415s（像 E1 的 5408s）
    # T=90min=5400s：全步里是 19/38/56/74，可用检查点里只能是 15/35/55/70（75 已超 5400）
    picks = pick_time_steps(rows, 90.0, available_steps=set(range(5, 76, 5)))
    assert picks == {"25": 15, "50": 35, "75": 55, "100": 70}
    # 可用步里没有满足上限的 → None（不拿超限的检查点凑数）
    picks2 = pick_time_steps([{"step": 10, "elapsed_s": 722.0}], 10.0, available_steps=[10])
    assert all(v is None for v in picks2.values())
    picks3 = pick_time_steps(
        [{"step": 10, "elapsed_s": 722.0}, {"step": 11, "elapsed_s": 800.0}], 15.0, available_steps=[10],
    )                                   # T=900s：25/50/75% 都早于 722s → None；100%=900 ≥ 722 → 10
    assert picks3 == {"25": None, "50": None, "75": None, "100": 10}


def test_available_checkpoint_steps(tmp_path):
    for name, has_adapter in [("step-5", True), ("step-10", True), ("step-7", False)]:
        d = tmp_path / "checkpoints" / name
        if has_adapter:
            (d / "adapter").mkdir(parents=True)
        else:
            d.mkdir(parents=True)
    assert available_checkpoint_steps(tmp_path) == [5, 10]
    assert available_checkpoint_steps(tmp_path / "nonexistent") == []


def test_summarize_eval_rows():
    rows = [
        {"status": "passed", "reward": 1.0, "error_code": None},
        {"status": "failed", "reward": 0.0, "error_code": "wrong_answer"},
        {"status": "truncated", "reward": 0.0, "error_code": "truncated"},
        {"status": "failed", "reward": 0.0, "error_code": "wrong_answer"},
    ]
    s = summarize_eval_rows(rows)
    assert s["n"] == 4 and s["passed"] == 1 and s["pass_rate"] == 0.25
    assert s["status_counts"] == {"failed": 2, "passed": 1, "truncated": 1}
    assert s["error_codes"] == {"truncated": 1, "wrong_answer": 2}


def test_cmd_eval_argument_and_path_errors(tmp_path, capsys):
    # 缺 --model-dir（argparse 必需参数）
    with pytest.raises(SystemExit) as ei:
        main(["eval", "--split", "validation"])
    assert ei.value.code == 2

    # --time-points 缺 --run-id / --time-budget-minutes
    assert main(["eval", "--split", "validation", "--model-dir", "M", "--time-points"]) == 1
    assert "--run-id" in capsys.readouterr().err

    # run 不存在 / adapter 不存在
    assert main(["eval", "--split", "validation", "--model-dir", "M",
                 "--run-id", "no-such-run", "--step", "1"]) == 1
    assert "找不到" in capsys.readouterr().err

    # --time-points 时 steps.jsonl 不存在
    assert main(["eval", "--split", "validation", "--model-dir", "M",
                 "--run-id", "no-such-run", "--time-points",
                 "--time-budget-minutes", "90"]) == 1
    assert "找不到" in capsys.readouterr().err

def test_load_external_split_counts_and_disjoint():
    prompts, tests = load_split("external")
    assert len(prompts) == len(tests) == 128
    assert {int(p["task_id"]) for p in prompts} == set(tests)
    for p in prompts:
        assert set(p) == {"task_id", "prompt", "signature"}
        assert p["signature"].startswith("def ")
    for t in tests.values():
        assert set(t) == {"task_id", "code", "test_imports", "test_list", "tests_version"}
        assert t["tests_version"].startswith("mbpp-full-external@")
    existing: set[int] = set()
    for split in ("train", "validation", "test"):
        ps, _ = load_split(split)
        existing |= {int(p["task_id"]) for p in ps}
    assert not (existing & set(tests))
