"""4.0 第二阶段（APPS 采样/测速）离线测试：抽样计划、统计、SSH 判题协议、判题封装。"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stage2_apps_v4 as st2  # noqa: E402
from budget import apps_judge, ssh_judge  # noqa: E402
from budget.judge import JudgeResult  # noqa: E402
from budget.sandbox import SandboxOutcome  # noqa: E402


def test_plan_is_deterministic_and_stratified_on_frozen_train():
    prompts = apps_judge.load_prompts("train")
    plan = st2.build_plan(prompts, st2.SEED)
    again = st2.build_plan(prompts, st2.SEED)
    assert plan["subset24"] == again["subset24"] and plan["subset120"] == again["subset120"]
    assert len(plan["subset24"]) == 24 and len(plan["subset120"]) == 120
    assert set(plan["subset24"]) <= set(plan["subset120"])
    assert len(set(plan["subset120"])) == 120
    s24 = st2.Counter(plan["strata"][t] for t in plan["subset24"])
    s120 = st2.Counter(plan["strata"][t] for t in plan["subset120"])
    assert s24 == {"short": 8, "medium": 8, "long": 8}
    assert s120 == {"short": 40, "medium": 40, "long": 40}
    assert set(plan["subset120"]) <= set(prompts)


def _rec(tid, slot, status, error=None, gen_ms=1000.0, judge_ms=200.0, trunc=False, tokens=50):
    return {"task_id": tid, "slot": slot, "status": status, "error_code": error,
            "gen_ms": gen_ms, "judge_ms": judge_ms, "truncated": trunc, "completion_tokens": tokens}


def test_summarize_sample_records_classes_and_speed():
    recs = []
    # t1 全错；t2 混合（1 过 3 错）；t3 全对（4 过）
    for s in range(4):
        recs.append(_rec("apps-tr-100", s, "failed", "wrong_answer"))
        recs.append(_rec("apps-tr-101", s, "passed" if s == 0 else "failed", None if s == 0 else "wrong_answer"))
        recs.append(_rec("apps-tr-102", s, "passed", trunc=(s == 0)))
    latest = st2.dedup_records(recs)
    sm = st2.summarize_sample_records(latest, load_sec=12.3, peak_vram_gib=5.5)
    assert sm["tasks_complete"] == 3 and sm["tasks_incomplete"] == 0
    assert sm["classes"] == {"all_fail": 1, "mixed": 1, "all_pass": 1}
    assert sm["samples_total"] == 12 and sm["samples_passed"] == 5
    assert sm["mixed_groups"] == 1
    # 12 份 × (1000ms 生成 + 200ms 判题) = 14.4s = 0.24 min
    assert abs(sm["gen_plus_judge_minutes"] - 0.24) < 1e-9
    assert abs(sm["mixed_groups_per_minute"] - round(1 / 0.24, 4)) < 1e-9
    assert sm["truncation_rate"] == round(1 / 12, 4)
    assert sm["error_hist"] == {"wrong_answer": 7, "passed": 5}
    assert sm["load_sec"] == 12.3 and sm["peak_vram_gib"] == 5.5


def test_dedup_keeps_last_record_for_same_task_slot():
    recs = [_rec("t", 0, "infra_error"), _rec("t", 0, "passed")]
    latest = st2.dedup_records(recs)
    assert latest[("t", 0)]["status"] == "passed"


def test_summarize_greedy_records():
    recs = [
        {"task_id": "a", "status": "passed", "error_code": None, "truncated": False,
         "completion_tokens": 40, "judge_ms": 100.0},
        {"task_id": "b", "status": "failed", "error_code": "syntax_error", "truncated": True,
         "completion_tokens": 384, "judge_ms": 50.0},
    ]
    sm = st2.summarize_greedy_records(recs, gen_seconds=3.0)
    assert sm["n"] == 2 and sm["passed"] == 1 and sm["pass_rate"] == 0.5
    assert sm["error_hist"] == {"passed": 1, "syntax_error": 1}
    assert sm["truncation_rate"] == 0.5 and sm["judge_seconds"] == 0.15


def test_compare_restricts_to_common_tasks_and_counts_transitions():
    a, b = [], []
    # X：2B 全错 → 4B 混合；Y：2B 混合 → 4B 全对；Z 只有 A 有
    for s in range(4):
        a.append(_rec("apps-tr-1", s, "failed", "wrong_answer"))
        b.append(_rec("apps-tr-1", s, "passed" if s == 0 else "failed", "wrong_answer"))
        a.append(_rec("apps-tr-2", s, "passed" if s == 0 else "failed", "wrong_answer"))
        b.append(_rec("apps-tr-2", s, "passed"))
        a.append(_rec("apps-tr-3", s, "failed", "wrong_answer"))
    cmp = st2.compare_sample_records(a, b)
    assert cmp["common_tasks"] == 2 and cmp["only_a_tasks"] == 1 and cmp["only_b_tasks"] == 0
    assert cmp["a"]["classes"] == {"all_fail": 1, "mixed": 1, "all_pass": 0}
    assert cmp["b"]["classes"] == {"all_fail": 0, "mixed": 1, "all_pass": 1}
    tr = cmp["transitions"]
    assert tr["all_fail_to_mixed"] == 1 and tr["mixed_to_all_pass"] == 1
    assert tr["matrix"]["all_fail"]["mixed"] == 1 and tr["matrix"]["mixed"]["all_pass"] == 1
    # 共同题 A 共 1+1=2 混合组，B 共 1+0=1 混合组，时间口径按共同题统计
    assert cmp["a"]["mixed_groups"] == 1 and cmp["b"]["mixed_groups"] == 1


def test_apps_record_payload_and_whitelist():
    tests = apps_judge.load_apps_tests("train")
    assert len(tests) == 1200
    rec = next(iter(tests.values()))
    payload = apps_judge.record_payload(rec)
    assert payload["kind"] == "function" and payload["fn_name"] == rec["fn_name"]
    assert apps_judge.record_signature(rec) == apps_judge.record_signature(rec)
    allowed = apps_judge.approved_apps_tests()
    assert apps_judge.record_signature(rec) in allowed
    stdin_rec = {"kind": "stdin", "cases": [{"input": "1\n", "output": "1\n"}]}
    assert apps_judge.record_payload(stdin_rec) == {"kind": "stdin", "cases": stdin_rec["cases"]}


def test_apps_judge_maps_sandbox_outcome_to_judge_result():
    calls = []

    def fake_runner(code, fn_name, cases, *, dict_int_keys=False, exec_timeout_s=None,
                    container_timeout_s=None, image=None):
        calls.append((code, fn_name, cases, dict_int_keys))
        return SandboxOutcome("passed", None, None, 5.0)

    judge = apps_judge.AppsJudge(function_runner=fake_runner)
    rec = {"kind": "function", "fn_name": "f", "cases": [{"args": [1], "expected": 1}],
           "dict_int_keys": True}
    out = judge.judge_record("def f(x): return x", rec)
    assert out.status == "passed" and out.reward == 1.0 and out.error_code is None
    assert calls == [("def f(x): return x", "f", rec["cases"], True)]

    def failing(code, fn_name, cases, **kw):
        return SandboxOutcome("failed", "wrong_answer", "case 0", 3.0)

    out2 = apps_judge.AppsJudge(function_runner=failing).judge_record("x", rec)
    assert out2.status == "failed" and out2.reward == 0.0 and out2.error_code == "wrong_answer"


def test_ssh_respond_dispatches_apps_protocol_and_rejects_unknown():
    tests = apps_judge.load_apps_tests("validation")
    rec = next(iter(tests.values()))
    sig = apps_judge.record_signature(rec)
    allowed = {sig: rec}

    class FakeJudge:
        def judge_apps(self, code, entry):
            assert code == "def f(): pass" and entry["task_id"] == rec["task_id"]
            return JudgeResult("passed", 1.0, None, 12.5, "ok")

    line = ssh_judge.PREFIX + json.dumps({"protocol": "apps-v4", "code": "def f(): pass", "tests": sig})
    reply = json.loads(ssh_judge.respond(line, allowed, FakeJudge()))
    assert reply == {"status": "passed", "error_code": None, "detail": "ok", "elapsed_ms": 12.5}
    bad = ssh_judge.PREFIX + json.dumps({"protocol": "apps-v4", "code": "x", "tests": "unknown"})
    import pytest
    with pytest.raises(ValueError, match="已知"):
        ssh_judge.respond(bad, allowed, FakeJudge())


def test_stdio_judge_apps_roundtrip_sends_signature_and_reads_detail():
    tests = apps_judge.load_apps_tests("validation")
    rec = next(iter(tests.values()))
    reply = json.dumps({"status": "failed", "error_code": "wrong_answer",
                        "detail": "case 0", "elapsed_ms": 33.0}) + "\n"
    writer = io.StringIO()
    judge = ssh_judge.StdioJudge(io.StringIO(reply), writer)
    res = judge.judge_apps("def f(): pass", rec)
    assert res.status == "failed" and res.reward == 0.0 and res.error_code == "wrong_answer"
    assert res.elapsed_ms == 33.0 and res.detail == "case 0"
    sent = writer.getvalue()
    assert sent.startswith(ssh_judge.PREFIX)
    payload = json.loads(sent[len(ssh_judge.PREFIX):])
    assert payload == {"protocol": "apps-v4", "code": "def f(): pass",
                       "tests": apps_judge.record_signature(rec)}


def test_cmd_sample_offline_with_fakes_and_resume(tmp_path, monkeypatch):
    prompts = apps_judge.load_prompts("train")
    ids = sorted(prompts, key=st2.task_num)[:2]
    plan = {"strata": {t: "short" for t in ids}, "subset24": ids, "subset120": ids}
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")

    calls = {"gen": 0}

    class FakeJudge:
        def judge_record(self, code, record):
            calls["gen"] += 1
            ok = calls["gen"] % 2 == 0
            return JudgeResult("passed" if ok else "failed", 1.0 if ok else 0.0,
                               None if ok else "wrong_answer", 20.0, "detail")

    class FakeTok:
        eos_token_id = 248044
        pad_token_id = None
        eos_token = "<eos>"
        pad_token = None

    def fake_bundle(model_dir):
        spec = {"name": "Qwen3.5-2B", "vocab_size": 248320, "eos_token_id": 248044}
        return spec, FakeTok(), object(), 1.23, 4.5

    def fake_gen(model, tok, chat_text, seed, max_new_tokens, eos_id):
        return {"prompt_tokens": 10, "completion_tokens": 5, "truncated": False,
                "gen_ms": 100.0, "text": "def f():\n    return 1"}

    monkeypatch.setattr(st2, "_load_model_bundle", fake_bundle)
    monkeypatch.setattr(st2, "_make_judge", lambda args: FakeJudge())
    monkeypatch.setattr(st2, "_render_chat", lambda tok, rec: "chat")
    monkeypatch.setattr(st2, "_generate_one_sample", fake_gen)

    out_dir = tmp_path / "out"
    rc = st2.main(["sample", "--subset", "24", "--out-dir", str(out_dir),
                   "--plan-file", str(plan_file), "--max-new-tokens", "384"])
    assert rc == 0
    run_dir = out_dir / "Qwen3.5-2B-subset24-tok384"
    recs = [json.loads(l) for l in (run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 2 * 4 == 8
    assert all(r["sample_seed"] == st2._sample_seed(st2.SEED, r["task_id"], r["slot"]) for r in recs)
    sm = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert sm["tasks_complete"] == 2 and sm["samples_total"] == 8
    assert sm["load_sec"] == 1.23 and sm["peak_vram_gib"] == 4.5
    assert sm["gen_plus_judge_minutes"] > 0 and sm["mixed_groups"] >= 0

    # 续跑：全部已完成 → 不再生成，结果不重复
    before = calls["gen"]
    assert st2.main(["sample", "--subset", "24", "--out-dir", str(out_dir),
                     "--plan-file", str(plan_file), "--max-new-tokens", "384"]) == 0
    assert calls["gen"] == before
    assert len((run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()) == 8

    # 续跑配置不一致要报错
    import pytest
    with pytest.raises(RuntimeError, match="不一致"):
        st2.main(["sample", "--subset", "24", "--out-dir", str(out_dir),
                  "--plan-file", str(plan_file), "--max-new-tokens", "768",
                  "--label", "Qwen3.5-2B-subset24-tok384"])


def test_cmd_validate_offline_with_fakes(tmp_path, monkeypatch):
    class FakeJudge:
        def judge_record(self, code, record):
            return JudgeResult("passed", 1.0, None, 15.0, None)

    class FakeTok:
        eos_token_id = 248044
        pad_token_id = None
        eos_token = "<eos>"
        pad_token = None

    def fake_bundle(model_dir):
        return {"name": "Qwen3.5-4B", "vocab_size": 248320, "eos_token_id": 248044}, FakeTok(), object(), 2.0, 9.0

    def fake_greedy(model, tok, chat_texts, max_new_tokens, eos_id, pad_id, batch_size):
        return ([{"completion_tokens": 30, "truncated": False, "text": "def f(): return 1"}
                 for _ in chat_texts], 5000.0)

    monkeypatch.setattr(st2, "_load_model_bundle", fake_bundle)
    monkeypatch.setattr(st2, "_make_judge", lambda args: FakeJudge())
    monkeypatch.setattr(st2, "_render_chat", lambda tok, rec: "chat")
    monkeypatch.setattr(st2, "_generate_greedy_batch", fake_greedy)

    out_dir = tmp_path / "out"
    assert st2.main(["validate", "--out-dir", str(out_dir)]) == 0
    run_dir = out_dir / "Qwen3.5-4B-validation-greedy-tok384"
    sm = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert sm["n"] == 175 and sm["passed"] == 175 and sm["pass_rate"] == 1.0
    assert sm["gen_seconds"] == 5.0 and sm["judge_seconds"] == round(175 * 15.0 / 1000, 2)


def test_approved_apps_tests_loads_under_default_int_limit_subprocess():
    """复核回归：默认 4300 位整数限制下冷启动读取冻结测试白名单不能崩（旧 bug）。"""
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONINTMAXSTRDIGITS"}
    env["PYTHONPATH"] = "src"
    code = "from budget.apps_judge import approved_apps_tests; print(len(approved_apps_tests()))"
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo), env=env,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    # train 1200 + validation 175 + test 400 + test_func 150 = 1925 条记录；
    # 其中 2 对 train 题测试完全同构 → 指纹去重后 1923 个不同指纹
    assert int(proc.stdout.strip()) == 1923
