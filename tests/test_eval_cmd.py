"""阶段 3：eval 子命令的离线测试（不加载模型）。

- load_split：validation 42 / test 257，题面与判题记录对齐；
- pick_time_steps：25/50/75/100% 时间点取「未超过上限的最后一步」；
- summarize_eval_rows：通过率 = 通过题数 / 有效题数；
- cmd_eval 的参数/路径错误返回 1（不进入真实模型加载）。
"""

from __future__ import annotations

import pytest

from budget.__main__ import main
from budget.eval import load_split, pick_time_steps, summarize_eval_rows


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
