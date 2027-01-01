"""4.0 第三阶段训练器（v4_trainer.py）离线测试：策略公式、选题逻辑、共同起点/分支/续跑流程（假模型/假判题）。"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from budget import v4_trainer as v4  # noqa: E402
from budget.judge import JudgeResult  # noqa: E402


def test_dataset_and_common_draw():
    tasks, tests, version = v4.load_v4_dataset()
    assert len(tasks) == 1200 and set(tasks) == set(tests)
    assert version == "apps-v4-20270101b"
    pool = sorted(tasks, key=v4.task_num)
    plan = v4.draw_common_tasks(17, pool, 32)
    assert len(plan) == 32 and len(set(plan)) == 32 and set(plan) <= set(pool)
    assert plan == v4.draw_common_tasks(17, pool, 32)
    assert plan != v4.draw_common_tasks(29, pool, 32)


def test_difficulty_formula():
    assert v4.est_p_first(2) == pytest.approx(0.5)
    assert v4.difficulty_weight(0.5) == pytest.approx(0.875)
    assert v4.difficulty_weight(0.0) == pytest.approx(0.0)
    assert v4.difficulty_weight(1.0) == pytest.approx(0.0)
    assert v4.est_p_recent([1, 2, 3]) == pytest.approx((6 + 1) / 14)
    # B 用首次 4 答；C 用最近至多 3 组
    assert v4.history_p("B", {"first_passes": 0, "recent_groups": [4, 4, 4]}) == pytest.approx(1 / 6)
    assert v4.history_p("C", {"first_passes": 0, "recent_groups": [4, 4, 4]}) == pytest.approx(13 / 14)


def test_record_group_keeps_first_and_last3():
    h: dict = {}
    v4.record_group(h, "t1", 1)
    assert h["t1"] == {"visits": 1, "first_passes": 1, "recent_groups": [1]}
    for p in (2, 3, 4, 0):
        v4.record_group(h, "t1", p)
    assert h["t1"]["visits"] == 5 and h["t1"]["first_passes"] == 1
    assert h["t1"]["recent_groups"] == [3, 4, 0]  # 只留最近 3 组


def test_select_A_uniform_distinct_and_deterministic():
    pool = [f"apps-tr-{i}" for i in range(1, 21)]
    r1 = v4.select_tasks("A", random.Random(7), pool, {})
    r2 = v4.select_tasks("A", random.Random(7), pool, {})
    assert r1 == r2 and len(r1) == 4 and len(set(r1)) == 4
    assert set(r1) <= set(pool)


def test_select_B_uses_fixed_history_and_respects_explore_rate(monkeypatch):
    pool = [f"apps-tr-{i}" for i in range(1, 11)]
    hist = {t: {"visits": 1, "first_passes": 2, "recent_groups": [2]} for t in pool[:5]}
    # 探索率置 0：只能从已见题里按权重抽
    monkeypatch.setattr(v4, "EXPLORE_RATE", 0.0)
    rng = random.Random(3)
    picked = [v4.select_tasks("B", rng, pool, hist) for _ in range(20)]
    flat = [t for row in picked for t in row]
    assert set(flat) <= set(pool[:5])  # 不碰未见题
    assert all(len(set(row)) == 4 for row in picked)  # 单批不重复
    # 探索率置 1：全从 5 道未见题里抽
    monkeypatch.setattr(v4, "EXPLORE_RATE", 1.0)
    rng = random.Random(3)
    picked = [v4.select_tasks("B", rng, pool, hist) for _ in range(10)]
    assert {t for row in picked for t in row} <= set(pool[5:])


def test_select_C_uses_recent_groups_and_differs_from_B(monkeypatch):
    # 8 题已见：t1 首答差但最近全变好（B 权重 0.517，C 权重 0.255）
    pool = [f"apps-tr-{i}" for i in range(1, 9)]
    hist = {
        "apps-tr-1": {"visits": 4, "first_passes": 0, "recent_groups": [4, 4, 4]},
        "apps-tr-2": {"visits": 4, "first_passes": 0, "recent_groups": [0, 0, 0]},
        "apps-tr-3": {"visits": 1, "first_passes": 2, "recent_groups": [2]},
        "apps-tr-4": {"visits": 1, "first_passes": 4, "recent_groups": [4]},
        "apps-tr-5": {"visits": 1, "first_passes": 0, "recent_groups": [0]},
        "apps-tr-6": {"visits": 1, "first_passes": 2, "recent_groups": [2]},
        "apps-tr-7": {"visits": 1, "first_passes": 2, "recent_groups": [2]},
        "apps-tr-8": {"visits": 1, "first_passes": 2, "recent_groups": [2]},
    }
    monkeypatch.setattr(v4, "EXPLORE_RATE", 0.0)
    rows_b = [v4.select_tasks("B", random.Random(100 + i), pool, hist) for i in range(1500)]
    rows_c = [v4.select_tasks("C", random.Random(100 + i), pool, hist) for i in range(1500)]
    cnt = lambda rows, t: sum(t in row for row in rows)
    # C 用最近 3 组：t1 最近全对(13/14) 与 t2 最近全错(1/14) 的权重都从 0.517 降到 0.255
    assert cnt(rows_b, "apps-tr-1") > cnt(rows_c, "apps-tr-1")
    assert cnt(rows_b, "apps-tr-2") > cnt(rows_c, "apps-tr-2")
    assert cnt(rows_c, "apps-tr-6") > cnt(rows_b, "apps-tr-6")  # 竞争者被降权后，中难度题被选得更多
    assert all(len(set(row)) == 4 for row in rows_b + rows_c)


def test_grade_truncated_and_infra_handling():
    class J:
        def judge_record(self, code, rec):
            return JudgeResult("passed", 1.0, None, 3.0, None)

    s = {"text": "```python\ndef f():\n    return 1\n```", "truncated": False, "task_id": "t", "step": 1}
    v4.grade_v4_completion(s, J(), {"kind": "function"})
    assert s["status"] == "passed" and s["reward"] == 1.0 and s["parse_mode"] == "fenced_stripped"
    t = {"text": "incomplete", "truncated": True, "task_id": "t", "step": 1}
    v4.grade_v4_completion(t, J(), {"kind": "function"})
    assert t["status"] == "truncated" and t["reward"] == 0.0

    class BadJ:
        def judge_record(self, code, rec):
            return JudgeResult("infra_error", None, "container_timeout", 1.0, None)

    s2 = {"text": "def f(): pass", "truncated": False, "task_id": "t", "step": 1}
    with pytest.raises(RuntimeError, match="infra_error"):
        v4.grade_v4_completion(s2, BadJ(), {"kind": "function"})


# ---------------------------------------------------------------------------
# 流程测试：假模型 / 假生成 / 假更新 / 假判题（不加载真实权重，不启 Docker）
# ---------------------------------------------------------------------------


class _FakeTok:
    eos_token_id = 248046
    pad_token_id = 248044
    chat_template = "fake-template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        return "CHAT:" + messages[0]["content"][:20]


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(2))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "adapter_dummy.txt").write_text("ok", encoding="utf-8")


class _FakeOpt:
    def __init__(self):
        self.state = {"step": 0}

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, sd):
        self.state = dict(sd)


class _FakeJudge:
    def __init__(self):
        self.backend = "fake"

    def judge_record(self, code, record):
        ok = "PASS" in code
        return JudgeResult("passed" if ok else "failed", 1.0 if ok else 0.0,
                           None if ok else "wrong_answer", 1.0, "fake")


def _install_fakes(monkeypatch, fail_all=False):
    def fake_build(model_dir, cfg, dtype, device, seed):
        return _FakeTok(), _FakeModel(), {"fake": True}

    def fake_gen(model, tok, chat_text, seed, settings, device):
        # 由种子决定是否通过：约一半通过，保证有混合组
        text = "PASS" if (seed % 2 == 0) else "FAIL"
        return {"prompt_ids": [1, 2, 3], "completion_ids": [4, 5], "old_logps": [-0.1, -0.2],
                "text": text, "prompt_tokens": 3, "completion_tokens": 2,
                "truncated": False, "elapsed_ms": 1.0}

    def fake_update(model, opt, samples, cfg, device, version):
        groups = {}
        for s in samples:
            groups.setdefault(s["group_id"], []).append(int(s["reward"]))
        passes = sum(sum(v) for v in groups.values())
        mixed = sum(1 for v in groups.values() if 0 < sum(v) < 4)
        skipped = all(sum(v) in (0, 4) for v in groups.values())
        if not skipped:
            opt.state["step"] = opt.state.get("step", 0) + 1
        return {"passes": passes, "groups": len(groups), "mixed_groups": mixed,
                "skipped_no_signal": skipped, "reward_mean": passes / len(samples),
                "grad_norm_preclip": 1.0, "loss": 0.1}

    monkeypatch.setattr(v4, "build_policy", fake_build)
    monkeypatch.setattr(v4, "generate_one", fake_gen)
    monkeypatch.setattr(v4, "update_step", fake_update)
    monkeypatch.setattr(v4, "adapter_digest_fn", lambda model: "fakedigest")
    monkeypatch.setattr(v4, "make_optimizer", lambda model, cfg: _FakeOpt())


def _rows(run_dir: Path, name: str):
    return [json.loads(s) for s in (run_dir / name).read_text(encoding="utf-8").splitlines() if s.strip()]


def test_common_branch_resume_flow_with_fakes(tmp_path, monkeypatch):
    _install_fakes(monkeypatch)
    out = tmp_path / "runs"
    cfg = v4.config_for_v4(learning_rate=5e-5)
    cfg["checkpoint_every"] = 1
    # 1) common：4 题 = 1 步
    common_dir = out / "seed17-common"
    res = v4.run_v4_training(mode="common", strategy=None, seed=17, run_id="seed17-common",
                             model_dir=str(tmp_path / "m"), out_dir=common_dir, cfg=cfg,
                             common_tasks=4, judge=_FakeJudge())
    m = res["manifest"]
    assert m["sampling_steps"] == 1 and m["samples_total"] == 16 and m["stop_reason"] == "common_done"
    assert len(m["common_plan"]) == 4 and m["covered_tasks"] == 4
    steps = _rows(common_dir, "steps.jsonl")
    assert len(steps) == 1 and steps[0]["tasks"] == m["common_plan"]
    assert (common_dir / "checkpoints" / "step-1" / "adapter").is_dir()
    state = torch.load(common_dir / "recovery.pt", map_location="cpu", weights_only=True)
    assert set(state["state"]["histories"]) == set(m["common_plan"])
    assert state["state"]["histories"][m["common_plan"][0]]["visits"] == 1

    # 2) branch A：从 common 复制，继续 2 步（step 2、3）
    br_a = out / "seed17-A"
    res_a = v4.run_v4_training(mode="branch", strategy="A", seed=17, run_id="seed17-A",
                               model_dir=str(tmp_path / "m"), out_dir=br_a, cfg=cfg,
                               branch_from=common_dir, stop_after=3, judge=_FakeJudge())
    ma = res_a["manifest"]
    assert ma["sampling_steps"] == 3 and ma["stop_reason"] == "stop_after"
    assert ma["branch_from"]["source_run_id"] == "seed17-common"
    samples = _rows(br_a, "samples.jsonl")
    assert len(samples) == 3 * 16
    assert samples[0]["stage"] == "common" and samples[16]["stage"] == "A"
    steps_a = _rows(br_a, "steps.jsonl")
    assert all(s["strategy"] == "A" for s in steps_a[1:]) and len(steps_a) == 3
    assert all(len(set(s["tasks"])) == 4 for s in steps_a)
    assert all(all(t.startswith("apps-tr-") for t in s["tasks"]) for s in steps_a)

    # 3) 续跑 A 到 step 4
    res_a2 = v4.run_v4_training(mode="branch", strategy="A", seed=17, run_id="seed17-A",
                                model_dir=str(tmp_path / "m"), out_dir=br_a, cfg=cfg,
                                resume_from=br_a, stop_after=4, judge=_FakeJudge())
    assert res_a2["manifest"]["sampling_steps"] == 4
    assert len(_rows(br_a, "steps.jsonl")) == 4

    # 4) branch B 从同一 common 出发：探索 20% 的题里会出现未见题；已见题来自 common 的 4 题
    br_b = out / "seed17-B"
    res_b = v4.run_v4_training(mode="branch", strategy="B", seed=17, run_id="seed17-B",
                               model_dir=str(tmp_path / "m"), out_dir=br_b, cfg=cfg,
                               branch_from=common_dir, stop_after=3, judge=_FakeJudge())
    assert res_b["manifest"]["sampling_steps"] == 3
    steps_b = _rows(br_b, "steps.jsonl")
    seen_after = set(m["common_plan"]) | {t for s in steps_b[1:] for t in s["tasks"]}
    assert len(seen_after) >= 4
    assert all(s["strategy"] == "B" for s in steps_b[1:])


def test_branch_rejects_mismatched_source_and_time_budget_counts_common(tmp_path, monkeypatch):
    _install_fakes(monkeypatch)
    out = tmp_path / "runs"
    cfg = v4.config_for_v4(learning_rate=5e-5)
    common_dir = out / "c"
    v4.run_v4_training(mode="common", strategy=None, seed=17, run_id="c",
                       model_dir=str(tmp_path / "m"), out_dir=common_dir, cfg=cfg,
                       common_tasks=4, judge=_FakeJudge())
    # 不同 seed 分支必须拒绝
    with pytest.raises(ValueError, match="不匹配"):
        v4.run_v4_training(mode="branch", strategy="A", seed=29, run_id="bad",
                           model_dir=str(tmp_path / "m"), out_dir=out / "bad", cfg=cfg,
                           branch_from=common_dir, stop_after=2, judge=_FakeJudge())
    # 时间预算已被 common 耗尽：branch 直接拒绝
    with pytest.raises(ValueError, match="耗尽"):
        v4.run_v4_training(mode="branch", strategy="A", seed=17, run_id="late",
                           model_dir=str(tmp_path / "m"), out_dir=out / "late", cfg=cfg,
                           branch_from=common_dir, time_budget_minutes=0.0001, judge=_FakeJudge())
