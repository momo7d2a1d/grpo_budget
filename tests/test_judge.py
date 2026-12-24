"""判题侧（S1-3）的离线测试：解析器、隔离后端映射、自检用例、批量判题（mock 后端）。

不需要 Docker：真实容器由 `python -m budget judge --self-test --backend isolated`
在装好 Docker 的机器上验证。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from budget import judge as judge_mod
from budget.__main__ import main
from budget.config import load_config
from budget.data import CONFIGS_DIR
from budget.judge import (
    FAILED_SUBTYPES,
    SELF_TEST_CASES,
    SELF_TEST_TESTS,
    STATUS_FAILED,
    STATUS_PASSED,
    STATUS_TRUNCATED,
    IsolatedJudge,
    JudgeResult,
    check_reference_solutions,
    judge_generations,
    load_tests_index,
    parse_candidate_code,
    run_self_test,
)
from budget.pilot import load_prompt_rows, run_pilot
from budget.rollout import MockRollout, build_prompt
from budget.sandbox import SandboxOutcome
from budget.sandbox_runner import run_case


class FakeRollout:
    """RealRollout 的替身（封装 MockRollout），用来造一份假的 pilot 运行。"""

    def __init__(self, model_dir, task_inputs, *, seed, **kwargs):
        self._inner = MockRollout(seed=seed, tag="judge-fake")
        self.task_inputs = task_inputs

    def generate(self, task_id, batch_idx, slot):
        return self._inner.generate(task_id, batch_idx, slot)

    def render_chat_text(self, task_id):
        info = self.task_inputs[task_id]
        return build_prompt(info["prompt"], info["signature"])

    def describe(self):
        return {"eos_token_id": 248044}

    def peak_vram_bytes(self):
        return 0


def _make_pilot_run(out_root: Path, run_id: str = "smoke1") -> Path:
    cfg = load_config(CONFIGS_DIR / "pilot.toml")
    rows = load_prompt_rows()[:1]
    task_inputs = {int(r["task_id"]): {"prompt": r["prompt"], "signature": r["signature"]} for r in rows}
    rollout = FakeRollout("fake", task_inputs, seed=cfg["base_seed"])
    out_dir = out_root / run_id
    run_pilot(rollout, rows, cfg, out_dir, run_id=run_id)
    return out_dir


def _fake_runner(code, test_imports, test_list, *, image):
    """用 sandbox_runner.run_case 在进程内模拟容器执行（注入 IsolatedJudge 用）。"""
    res = run_case({"code": code, "test_imports": list(test_imports), "test_list": list(test_list)})
    return SandboxOutcome(res["status"], res["error_code"], res["detail"], 1.0)


# ---------------------------------------------------------------------------
# 代码解析器（预先约定，正式评分只用它）
# ---------------------------------------------------------------------------


def test_parse_candidate_code_strips_single_complete_fence():
    code = "def f(x):\n    return x"
    assert parse_candidate_code(code) == (code, "raw")
    assert parse_candidate_code("```python\n" + code + "\n```") == (code, "fenced_stripped")
    assert parse_candidate_code("```\n" + code + "\n```") == (code, "fenced_stripped")
    # 夹带说明文字 / 半截围栏 / 多段围栏 → 原样使用
    assert parse_candidate_code("Here:\n```python\n" + code + "\n```")[1] == "raw"
    assert parse_candidate_code("```python\n" + code)[1] == "raw"
    assert parse_candidate_code("```python\n" + code + "\n```\n```python\nx = 1\n```")[1] == "raw"
    # 围栏内部又出现 ``` → 不算单层完整围栏，不剥
    assert parse_candidate_code("```python\n" + code + "\n```\nmore\n```")[1] == "raw"


# ---------------------------------------------------------------------------
# 自建样例（文档 05）：夹具本身 + 自检流程
# ---------------------------------------------------------------------------


def test_self_test_fixtures_behave_as_expected():
    """不靠容器、直接在进程里执行四个自检用例，确认夹具本身是对的。"""
    outcomes: dict[str, str] = {}
    for name, code, _status in SELF_TEST_CASES:
        ns: dict = {}
        exec(compile(code, "<case>", "exec"), ns)
        try:
            for test in SELF_TEST_TESTS:
                exec(compile(test, "<test>", "exec"), ns)
            outcomes[name] = "passed"
        except (AssertionError, NameError):
            outcomes[name] = "failed"
    assert outcomes["correct"] == "passed"
    for name in ("always_minus_one", "wrong_name", "excludes_zero"):
        assert outcomes[name] == "failed"
    assert {name: status for name, _c, status in SELF_TEST_CASES} == {
        "correct": STATUS_PASSED,
        "always_minus_one": STATUS_FAILED,
        "wrong_name": STATUS_FAILED,
        "excludes_zero": STATUS_FAILED,
    }


def test_run_self_test_passes_with_in_process_runner():
    ok, cases = run_self_test(IsolatedJudge(runner=_fake_runner))
    assert ok is True
    by_case = {c["case"]: c for c in cases}
    assert by_case["correct"]["status"] == STATUS_PASSED and by_case["correct"]["reward"] == 1.0
    assert by_case["always_minus_one"]["status"] == STATUS_FAILED
    assert by_case["always_minus_one"]["error_code"] == "wrong_answer"
    assert by_case["wrong_name"]["status"] == STATUS_FAILED
    assert by_case["wrong_name"]["error_code"] == "missing_entry"
    assert by_case["excludes_zero"]["status"] == STATUS_FAILED
    assert by_case["excludes_zero"]["error_code"] == "wrong_answer"
    assert by_case["fenced_correct"]["status"] == STATUS_PASSED
    assert by_case["fenced_correct"]["parse_mode"] == "fenced_stripped"
    assert all(c["ok"] for c in cases)


# ---------------------------------------------------------------------------
# IsolatedJudge：沙箱结果 -> 判题结果（状态与奖励的映射）
# ---------------------------------------------------------------------------


def test_isolated_judge_maps_sandbox_outcomes():
    class FakeRunner:
        def __init__(self):
            self.outcome = SandboxOutcome("passed", None, None, 12.5)

        def __call__(self, code, test_imports, test_list, *, image):
            return self.outcome

    runner = FakeRunner()
    judge = IsolatedJudge(runner=runner)
    res = judge.judge("code", [], ["assert f(1) == 1"])
    assert (res.status, res.reward, res.error_code, res.elapsed_ms) == ("passed", 1.0, None, 12.5)
    assert res.detail is None
    for status, reward in (("failed", 0.0), ("timeout", 0.0), ("infra_error", None)):
        runner.outcome = SandboxOutcome(status, "x", "d", 5.0)
        res = judge.judge("code", [], [])
        assert res.status == status and res.reward == reward
        assert res.detail == "d"


# ---------------------------------------------------------------------------
# 批量判题（mock 后端走通 CLI；截断样本不进后端）
# ---------------------------------------------------------------------------


def test_load_tests_index():
    by_task, version = load_tests_index()
    assert len(by_task) == 119
    assert version.startswith("mbpp-sanitized@")
    assert isinstance(by_task[786]["test_imports"], list)
    assert isinstance(by_task[786]["test_list"], list) and by_task[786]["test_list"]


def test_judge_generations_with_mock_backend_cli(tmp_path, capsys):
    out_root = tmp_path / "real"
    _make_pilot_run(out_root)
    code = main(["judge", "--run-id", "smoke1", "--backend", "mock", "--out-root", str(out_root)])
    assert code == 0
    out = capsys.readouterr().out
    assert "12 份" in out and "judge.jsonl" in out

    rows = [
        json.loads(line)
        for line in (out_root / "smoke1" / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 12
    for r in rows:
        assert set(r) == {
            "attempt_id", "task_id", "batch", "slot", "status",
            "reward", "error_code", "elapsed_ms", "parse_mode",
        }
        assert r["parse_mode"] in ("raw", "fenced_stripped")
        if r["status"] == "passed":
            assert r["reward"] == 1.0 and r["error_code"] is None
        elif r["status"] == "failed":
            assert r["reward"] == 0.0 and r["error_code"] in FAILED_SUBTYPES
        else:
            assert r["status"] == "truncated" and r["reward"] == 0.0

    summary = json.loads((out_root / "smoke1" / "judge_summary.json").read_text(encoding="utf-8"))
    assert summary["samples"] == 12 and summary["backend"] == "mock"
    assert sum(summary["status_counts"].values()) == 12
    assert summary["ledger_ok"] is True
    assert summary["tests_version"].startswith("mbpp-sanitized@")
    assert summary["elapsed_ms_sum"] >= 0
    assert summary["reference_check"] is None          # mock 后端不做参考解检查


def test_check_reference_solutions_flags_failed_reference():
    class FakeIsolated:
        def judge(self, code, test_imports, test_list):
            if "def" in code:
                return JudgeResult(STATUS_PASSED, 1.0, None, 2.0)
            return JudgeResult(STATUS_FAILED, 0.0, "wrong_answer", 2.0)

    by_task = {
        1: {"code": "def f(x):\n    return x", "test_imports": [], "test_list": ["assert f(1) == 1"]},
        2: {"code": "broken", "test_imports": [], "test_list": ["assert g(1) == 1"]},
    }
    res = check_reference_solutions(by_task, [1, 2], FakeIsolated())
    assert res["checked"] == 2 and res["passed"] == 1
    assert res["failed"] == [2]
    assert res["errors"] == [{"task_id": 2, "status": "failed", "error_code": "wrong_answer"}]


def test_judge_marks_truncated_without_calling_backend():
    class Exploding:
        def judge(self, *args, **kwargs):
            raise AssertionError("截断的样本不应进容器")

    rec = {
        "attempt_id": "t1-b1-s0", "task_id": 786, "batch": 1, "slot": 0,
        "text": "def f(x):\n    return x", "truncated": True, "completion_tokens": 384,
        "elapsed_ms": 1.0, "sample_seed": 1, "prompt_tokens": 10,
    }
    tests_by_task = {786: {"test_imports": [], "test_list": ["assert f(1) == 1"], "tests_version": "v"}}
    rows = judge_generations([rec], tests_by_task, isolated=Exploding())
    assert rows[0]["status"] == STATUS_TRUNCATED
    assert rows[0]["reward"] == 0.0
    assert rows[0]["error_code"] == "truncated"


def test_judge_generations_requires_exactly_one_backend():
    with pytest.raises(ValueError):
        judge_generations([], {})
    with pytest.raises(ValueError):
        judge_generations([], {}, isolated=IsolatedJudge(runner=_fake_runner), mock_judge=object())


def test_cmd_judge_arguments_and_errors(tmp_path, capsys):
    assert main(["judge"]) == 1
    assert "--run-id" in capsys.readouterr().err
    assert main(["judge", "--self-test", "--backend", "mock"]) == 1
    assert "isolated" in capsys.readouterr().err
    assert main(["judge", "--run-id", "nope", "--backend", "mock", "--out-root", str(tmp_path)]) == 1
    assert "找不到" in capsys.readouterr().err


def test_cmd_judge_self_test_with_fake_isolated(monkeypatch, capsys):
    class FakeIsolated:
        def __init__(self, *args, **kwargs):
            self._inner = IsolatedJudge(runner=_fake_runner)

        def judge(self, code, test_imports, test_list):
            return self._inner.judge(code, test_imports, test_list)

    monkeypatch.setattr(judge_mod, "IsolatedJudge", FakeIsolated)
    assert main(["judge", "--self-test", "--backend", "isolated"]) == 0
    out = capsys.readouterr().out
    assert "自检通过" in out and "fenced_correct" in out
