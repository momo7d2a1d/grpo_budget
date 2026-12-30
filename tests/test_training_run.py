"""用可反传的微型 CPU 语言模型覆盖完整采样、优化、日志、断点和异常流程。"""
import json
from types import SimpleNamespace

import pytest
from budget import config, run_store, trainer as tr
from budget.data import DataError
from budget.judge import JudgeResult
from budget.report import build_run_report

torch = pytest.importorskip("torch")


def read_rows(root, name="samples"):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


class Tokenizer:
    eos_token_id = pad_token_id = 4

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[0, 1]])}

    def decode(self, tokens, **kwargs):
        return str(tokens[0])


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transition = torch.nn.Parameter(torch.randn(5, 5) * 0.1)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.transition[input_ids])

    def generate(self, input_ids, **kwargs):
        assert kwargs["temperature"] == kwargs["top_p"] == kwargs["repetition_penalty"] == 1
        assert kwargs["top_k"] == 0 and kwargs["output_scores"]
        first = self(input_ids).logits[:, -1]
        token = torch.randint(0, 4, (1, 1))
        second = self(token).logits[:, -1]
        result = torch.cat((input_ids, token, torch.tensor([[4]])), 1)
        return SimpleNamespace(sequences=result, scores=(first, second))

    def save_pretrained(self, path):
        from pathlib import Path
        Path(path).mkdir()
        torch.save(self.state_dict(), Path(path) / "weights.pt")


class PatternJudge:
    def __init__(self, skip=0, fail=None, append=False):
        self.count, self.skip, self.fail, self.append = 0, skip, fail, append

    def judge(self, code, imports, tests):
        self.count += 1
        if self.count == self.fail:
            return JudgeResult("infra_error", None, "backend_offline", 1.)
        win = self.count > self.skip and self.count % 4 == 1
        if self.append and 17 <= self.count <= 20:
            win = False
        return JudgeResult("passed" if win else "failed", float(win), None, 1.)


@pytest.fixture
def run(tmp_path, monkeypatch):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tasks = {t: {"prompt": str(t), "signature": "def answer():"} for t in range(4)}
    tests = {t: {"test_imports": [], "test_list": ["assert True"]} for t in tasks}
    monkeypatch.setattr(tr, "_load_task_inputs", lambda: tasks)
    monkeypatch.setattr(tr, "load_tests_index", lambda: (tests, "tiny"))
    monkeypatch.setattr(tr, "_build_policy", lambda *args: (Tokenizer(), TinyPolicy(), {}))

    def execute(name="trial", **kwargs):
        cfg = config.load_config(tr.CONFIGS_DIR / "train.toml")
        cfg.update(learning_rate=0.01, checkpoint_every=2)
        params = dict(arm="E1", seed=17, run_id=name, updates=2, out_dir=tmp_path / name,
                      cfg=cfg, model_dir="offline", judge=PatternJudge())
        params.update(kwargs)
        return tr.run_training(**params)["manifest"]

    yield execute
    torch.set_num_threads(old)


def test_first_skip_and_actual_target(run, tmp_path):
    result = run(judge=PatternJudge(skip=16))
    assert result["sampling_steps"] == 3 and result["updates_done"] == result["optimizer_updates"] == 2
    assert result["initial_adapter_sha256"] != result["final_adapter_sha256"]
    root = tmp_path / "trial"
    steps = read_rows(root, "steps")
    assert [s["policy_version"] for s in steps] == [0, 0, 1]
    assert steps[0]["ratio_dev_step1"] is None and steps[1]["ratio_dev_step1"] == 0
    assert steps[0]["clip_adv_tokens"] is None and steps[0]["logp_gap_delta"] is None
    assert steps[1]["grad_norm_preclip"] > 0
    assert steps[1]["clip_adv_tokens"] == 32          # 16 份 × 2 个生成 token，全部非零优势
    assert steps[1]["clip_pos_tokens"] + steps[1]["clip_neg_tokens"] == 32
    assert steps[1]["clip_frac"] == 0.0
    assert steps[1]["logp_gap_groups"] == 4
    assert steps[1]["logp_gap_correct"] == 4 and steps[1]["logp_gap_wrong"] == 12
    assert len({r["sample_uid"] for r in read_rows(root)}) == 48
    for r in read_rows(root):
        assert len(r["old_logps"]) == len(r["completion_ids"]) == 2
        assert r["policy_version"] == steps[r["step"]-1]["policy_version"]
    report = build_run_report("trial", runs_root=tmp_path, eval_root=tmp_path)
    assert report["updates_done"] == 2 and report["sampling_steps"] == 3


@pytest.mark.parametrize("arm", ["E1", "E2", "E3", "E4", "E5", "E6"])
def test_resume_matches_continuous_training(run, tmp_path, arm):
    full = run("full", arm=arm)
    half = run(arm=arm, stop_after=1)
    root = tmp_path / "trial"
    assert half["stop_reason"] == "stop_after"
    after = run(arm=arm, resume_from=root / "checkpoints" / "step-1")
    assert after["initial_adapter_sha256"] == full["initial_adapter_sha256"]
    assert after["final_adapter_sha256"] == full["final_adapter_sha256"]
    assert after["elapsed_s"] > half["elapsed_s"]
    assert after["timings"]["load_s"] >= half["timings"]["load_s"]
    assert after["timings"]["restore_s"] > 0
    assert after["history"] is None or after["history"]["samples"] == 16
    assert after["ledger"]["uncommitted_samples"] == 0
    assert after["sessions"] == 2
    left = read_rows(root)
    right = read_rows(tmp_path / "full")
    assert len(left) == len(right) == (32 if arm in ("E1", "E2") else 48)
    assert len(set(r["sample_uid"] for r in left)) == len(left)
    for x, y in zip(left, right):
        assert x["select_reason"] and x["candidates"] and x["append_reason"]
        assert {k:v for k,v in x.items() if k != "elapsed_ms"} == {k:v for k,v in y.items() if k != "elapsed_ms"}
    for name in ("full", "trial"):
        state, _ = tr.load_state_file(tmp_path / name / "checkpoints" / "step-2")
        assert state.optimizer_updates == 2
        if name == "full":
            expected = state
        else:
            assert state == expected
    # 更新诊断字段在连续训练与中断续跑之间逐项一致
    full_steps = read_rows(tmp_path / "full", "steps")
    trial_steps = read_rows(root, "steps")
    diag_keys = tr.CLIP_FIELDS + tr.LOGP_GAP_FIELDS
    assert len(trial_steps) == len(full_steps)
    for x, y in zip(trial_steps, full_steps):
        assert [x[k] for k in diag_keys] == [y[k] for k in diag_keys]


def test_append_visibility_and_single_group(run, tmp_path):
    run(arm="E6", judge=PatternJudge(append=True), updates=1)
    group = read_rows(tmp_path / "trial")[16:24]
    assert len({s["group_id"] for s in group}) == 1
    assert all(s["group_size"] == 8 and len(s["candidates"]) == 4 for s in group)
    assert all(s["append_reason"] == "all_wrong_previous_success" for s in group)
    assert all(s["prior"][str(s["task_id"])]["recent"] == 1 for s in group)
    assert sum(s["reward"] for s in group) == 1


def test_ledger_survives_crash_before_publish_and_trims_uncommitted_tail(run, tmp_path, monkeypatch):
    full = run("full")
    root = tmp_path / "trial"
    orig = run_store.RunStore.commit

    def crash(store, state, *args):
        if state.step == 2:
            raise OSError("simulated disk interruption")
        return orig(store, state, *args)

    with monkeypatch.context() as m:
        m.setattr(run_store.RunStore, "commit", crash)
        with pytest.raises(OSError, match="disk"):
            run()
    assert not (root / "checkpoints" / "step-2").exists()
    with pytest.raises(DataError, match="中断"):
        build_run_report("trial", runs_root=tmp_path, eval_root=tmp_path)
    resumed = run(resume_from=root)
    assert resumed["ledger"]["uncommitted_samples"] == 16
    assert resumed["ledger"]["generated"] == 48
    assert resumed["final_adapter_sha256"] == full["final_adapter_sha256"]
    assert [s["step"] for s in read_rows(root, "steps")] == [1, 2]
    assert len(read_rows(root)) == len(set(r["sample_uid"] for r in read_rows(root))) == 32
    result = build_run_report("trial", runs_root=tmp_path, eval_root=tmp_path)
    assert result["tokens"] == dict(history=0, train=64, uncommitted=32, total=96,
                                     per_hour=result["tokens"]["per_hour"])


def test_resume_partial_history_after_judge_failure(run, tmp_path):
    root = tmp_path / "trial"
    with pytest.raises(RuntimeError, match="infra_error"):
        run(arm="E4", judge=PatternJudge(fail=6))
    assert len(read_rows(root)) == 4 and not read_rows(root, "steps")
    after = run(arm="E4", resume_from=root)
    assert after["history"]["samples"] == 16
    assert after["ledger"]["uncommitted_samples"] == 2
    assert len(read_rows(root)) == 48
    assert len(read_rows(root, "interruptions")) == 1


def test_skip_cannot_bypass_block_cap(run):
    result = run(judge=PatternJudge(skip=99), max_blocks=4)
    assert result["stop_reason"] == "max_blocks"
    assert result["sampling_steps"] == 2 and result["optimizer_updates"] == 0
    assert result["initial_adapter_sha256"] == result["final_adapter_sha256"]


def test_no_new_time_budget_on_resume(run, tmp_path, monkeypatch):
    # 每份生成推进模拟时钟 1 秒，暂停期间的日历时间不计入训练。
    now = [0.]
    clock = SimpleNamespace(perf_counter=lambda: now[0])
    monkeypatch.setattr(tr, "time", clock)
    monkeypatch.setattr(run_store, "time", clock)
    generate = tr._generate_one

    def timed(*args):
        now[0] += 1
        return generate(*args)

    monkeypatch.setattr(tr, "_generate_one", timed)
    run(time_budget_minutes=20/60, stop_after=1)
    now[0] += 500
    root = tmp_path / "trial"
    after = run(time_budget_minutes=20/60, resume_from=root)
    assert after["stop_reason"] == "time_budget"
    assert after["optimizer_updates"] == 1 and after["ledger"]["generated"] == 20
    assert after["ledger"]["uncommitted_samples"] == 4
    assert after["timings"]["wall_s"] == after["timings"]["gen_s"] == 20
    assert len(read_rows(root)) == 16


def test_resume_protocol_and_existing_files_protected(run, tmp_path):
    run(stop_after=1)
    root = tmp_path / "trial"
    before = {p.name:p.read_bytes() for p in root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="非空"):
        run()
    for kwargs in [dict(seed=29), dict(arm="E2"), dict(time_budget_minutes=40.)]:
        with pytest.raises(ValueError, match="不一致"):
            run(resume_from=root, **kwargs)
    assert before == {p.name:p.read_bytes() for p in root.iterdir() if p.is_file()}
    assert run("other", seed=29)["initial_adapter_sha256"] != json.loads(before["config.json"])["initial_adapter_sha256"]


def test_reject_mixed_versions_or_duplicate_samples():
    records = [dict(sample_uid=i, policy_version=0) for i in range(16)]
    for change in ({"policy_version": 1}, {"sample_uid": 0}):
        with pytest.raises(RuntimeError, match="重复或跨策略"):
            tr._update(None, None, records[:-1]+[dict(records[-1], **change)], {}, "cpu", 0)


def test_coverage_strategies_cover_and_switch(run, tmp_path):
    for strategy, allowed in (
        ("coverage_fixed", {"exploit_higher_score", "explore_random", "exploit_tie_random"}),
        ("coverage_uniform", {"explore_random"}),
    ):
        name = f"cov-{strategy}"
        full = run(name, selection_strategy=strategy)
        root = tmp_path / name
        samples = read_rows(root)
        first = [s for s in samples if s["step"] == 1]
        assert {s["task_id"] for s in first} == {0, 1, 2, 3}
        assert all(s["select_reason"] == "coverage_shuffle" for s in first)
        second = [s for s in samples if s["step"] == 2]
        assert all(s["select_reason"] in allowed for s in second)
        state, _ = tr.load_state_file(root / "checkpoints" / "step-2")
        assert set(state.histories) == {"0", "1", "2", "3"}
        half = run(f"{name}-split", selection_strategy=strategy, stop_after=1)
        split_root = tmp_path / f"{name}-split"
        after = run(f"{name}-split", selection_strategy=strategy, resume_from=split_root)
        assert full["final_adapter_sha256"] == after["final_adapter_sha256"]
        assert half["sampling_steps"] == 1 and after["optimizer_updates"] == 2


def test_branch_from_coverage_boundary(run, tmp_path):
    src = run("covsrc", selection_strategy="coverage_uniform", stop_after=1)
    src_root = tmp_path / "covsrc"
    assert src["optimizer_updates"] == 1
    fixed = run("covfixed", selection_strategy="coverage_fixed", branch_from=src_root)
    fixed_root = tmp_path / "covfixed"
    assert fixed["optimizer_updates"] == 2
    assert fixed["branch_from"]["boundary_step"] == 1
    assert fixed["branch_from"]["source_run_id"] == "covsrc"
    assert [s["step"] for s in read_rows(fixed_root, "steps")] == [1, 2]
    samples = read_rows(fixed_root)
    assert {s["task_id"] for s in samples if s["step"] == 1} == {0, 1, 2, 3}
    assert all(s["select_reason"] in {"exploit_higher_score", "explore_random", "exploit_tie_random"}
               for s in samples if s["step"] == 2)
    uni = run("covuni", selection_strategy="coverage_uniform", branch_from=src_root)
    assert uni["optimizer_updates"] == 2
    # 分支运行自身也能按普通 --resume 续跑（协议里保留 branch_from 字段）
    half = run("covresume", selection_strategy="coverage_fixed", branch_from=src_root,
               updates=3, stop_after=2)
    assert half["optimizer_updates"] == 2 and half["stop_reason"] == "stop_after"
    cont = run("covresume", selection_strategy="coverage_fixed",
               resume_from=tmp_path / "covresume", updates=3)
    assert cont["optimizer_updates"] == 3 and cont["branch_from"]["boundary_step"] == 1
    run("unisrc", selection_strategy="uniform", stop_after=1)
    with pytest.raises(ValueError, match="首轮覆盖"):
        run("baduni", selection_strategy="coverage_fixed", branch_from=tmp_path / "unisrc")
    with pytest.raises(ValueError, match="缺少"):
        run("missing", selection_strategy="coverage_fixed", branch_from=tmp_path / "missing")


def test_reject_truncated_sampling_config():
    with pytest.raises(ValueError, match="top_k"):
        tr.generation_settings(dict(temperature=0.8, top_p=0.95, top_k=20), 1, 1)


def test_preflight_before_loading_model(run, monkeypatch, tmp_path):
    from budget import eval as evaluation
    def unavailable():
        raise RuntimeError("isolation not available")
    monkeypatch.setattr(tr, "require_isolation", unavailable)
    monkeypatch.setattr(evaluation, "require_isolation", unavailable)
    monkeypatch.setattr(tr, "_build_policy", lambda *args: pytest.fail("提前加载模型"))
    with pytest.raises(RuntimeError, match="isolation"):
        run(judge=None)
    with pytest.raises(RuntimeError, match="isolation"):
        evaluation.run_eval(model_dir="fake", split="validation", out_root=tmp_path, label="mock")
    assert not list(tmp_path.iterdir())


def test_no_dispatch_after_time_cap_during_history(run, tmp_path, monkeypatch):
    now = [0.]
    clock = SimpleNamespace(perf_counter=lambda: now[0])
    monkeypatch.setattr(tr, "time", clock)
    monkeypatch.setattr(run_store, "time", clock)
    class SlowJudge(PatternJudge):
        def judge(self, *args):
            now[0] += 1
            return super().judge(*args)
    after = run(arm="E4", judge=SlowJudge(), time_budget_minutes=5/60)
    assert after["ledger"]["generated"] == 5
    assert after["history"]["samples"] == 4 and not after["history"]["complete"]
    assert after["stop_reason"] == "time_budget" and after["sampling_steps"] == 0
    assert not read_rows(tmp_path / "trial", "steps")


@pytest.fixture
def e1_probe(run, tmp_path, monkeypatch):
    from budget import probe
    tasks = {t: {"prompt": str(t), "signature": "def f():"} for t in range(20)}
    tests = {t: {"test_imports": [], "test_list": ["assert True"]} for t in tasks}
    monkeypatch.setattr(tr, "_load_task_inputs", lambda: tasks)
    monkeypatch.setattr(tr, "load_tests_index", lambda: (tests, "tiny"))

    def load_policy(cfg, directory, mark):
        model = TinyPolicy()
        model.load_state_dict(torch.load(directory / "weights.pt", weights_only=True))
        assert run_store.adapter_digest(model) == mark["adapter_sha256"]
        return model, Tokenizer(), "cpu", {"w": model.transition.detach()}

    def decode(model, tokenizer, device, cfg, prompt, job):
        return dict(text="def f(): pass", completion_tokens=1, truncated=False, elapsed_ms=1.)

    monkeypatch.setattr(probe, "_load_adapter", load_policy)
    monkeypatch.setattr(probe, "_decode", decode)
    root = tmp_path / "trial"

    def train(**kwargs):
        return run(learnability=True, updates=20, **kwargs)

    return train, root, probe


def test_e1_skips_and_recovers_missing_milestone(e1_probe, monkeypatch):
    train, root, probe = e1_probe
    original = tr._archive

    def crash(store, state, *args):
        if state.optimizer_updates == 10:
            raise RuntimeError("interrupted")
        return original(store, state, *args)

    monkeypatch.setattr(tr, "_archive", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        train(judge=PatternJudge(skip=16))
    assert not (root / "checkpoints" / "step-11").exists()
    monkeypatch.setattr(tr, "_archive", original)
    result = train(resume_from=root)
    assert result["sampling_steps"] == 21
    report = probe.run_probe(root, judge=PatternJudge())
    assert [p["step"] for p in report["points"]] == [0, 11, 21]
    assert all(p["train"]["regressed"] == [] for p in report["points"])
    assert report["generated"] == 270 and report["generated_tokens"] == 270
    assert result["ledger"]["generated"] == 336
    assert report["total_s"] == report["training_s"] + report["eval_s"]


def test_probe_partial_does_not_feed_back_or_repay(e1_probe):
    train, root, probe = e1_probe
    train(stop_after=1)
    with pytest.raises(RuntimeError, match="infra_error"):
        probe.run_probe(root, judge=PatternJudge(fail=2))
    partial = probe.run_probe(root, judge=PatternJudge())
    assert partial["stop_reason"] == "waiting_for_updates"
    assert partial["generated"] == 91 and len(partial["points"]) == 1
    train(resume_from=root)
    final = probe.run_probe(root, judge=PatternJudge())
    assert final["generated"] == 271 and final["stop_reason"] is None
    assert final["points"][0] == partial["points"][0]
    samples = read_rows(root)
    assert len(samples) == 320 and all(r["stage"] == "train" for r in samples)


def test_probe_budget_and_isolation(e1_probe, monkeypatch):
    train, root, probe = e1_probe
    train(stop_after=1)

    def unavailable():
        raise RuntimeError("offline")

    monkeypatch.setattr(probe, "require_isolation", unavailable)
    with pytest.raises(ValueError, match="判题后端"):
        probe.run_probe(root)
    monkeypatch.setattr(tr, "judge_backend", lambda judge: "injected-test-only")
    with pytest.raises(RuntimeError, match="offline"):
        probe.run_probe(root)
    assert not (root / "probe").exists()
    now = [0.]
    monkeypatch.setattr(probe, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    class Slow(PatternJudge):
        def judge(self, *args):
            now[0] += 1
            return super().judge(*args)

    partial = probe.run_probe(root, judge=Slow(), time_budget_minutes=2/60)
    assert partial["generated"] == 2 and partial["points"] == []
    assert partial["stop_reason"] == "time_budget"
    with pytest.raises(ValueError, match="耗尽"):
        probe.run_probe(root, judge=Slow(), time_budget_minutes=2/60)
    with pytest.raises(ValueError, match="不能混用"):
        probe.run_probe(root, judge=Slow())


def test_probe_overlap_failure_not_scored_and_resumes(e1_probe):
    train, root, probe = e1_probe
    train(stop_after=1)
    with pytest.raises(RuntimeError, match="infra_error"):
        probe.run_probe(root, judge=PatternJudge(fail=3), overlap_judge=True)
    assert len(list((root / "probe/update-0").glob("*.json"))) == 2
    assert not (root / "probe/summary.json").exists()
    with pytest.raises(ValueError, match="不能混用"):
        probe.run_probe(root, judge=PatternJudge())
    result = probe.run_probe(root, judge=PatternJudge(), overlap_judge=True)
    assert result["points"][0]["validation"]["n"] == 42
    assert result["generated"] in (91, 92)
    assert len(list((root / "probe/update-0").glob("*.json"))) == 90


def test_probe_only_for_e1_and_does_not_change_training(run, e1_probe, tmp_path):
    train, root, probe = e1_probe
    with pytest.raises(ValueError, match="E1"):
        train(arm="E3")
    with pytest.raises(ValueError, match="E1"):
        run(learnability=True)
    planned = train(stop_after=2)
    normal = run("normal", updates=20, stop_after=2)
    assert normal["final_adapter_sha256"] == planned["final_adapter_sha256"]
    def without_time(directory):
        return [{k: v for k, v in r.items() if k != "elapsed_ms"} for r in read_rows(directory)]
    assert without_time(root) == without_time(tmp_path / "normal")
    with pytest.raises(ValueError, match="learnability"):
        probe.run_probe(tmp_path / "normal", judge=PatternJudge())
    with pytest.raises(ValueError, match="协议"):
        run(resume_from=root, updates=20)


def test_e1_explicit_extension_preserves_protocol_and_cost(e1_probe, monkeypatch):
    train, root, probe = e1_probe
    now = [0.]
    clock = SimpleNamespace(perf_counter=lambda: now[0])
    monkeypatch.setattr(tr, "time", clock)
    monkeypatch.setattr(run_store, "time", clock)
    generate = tr._generate_one

    def timed(*args):
        now[0] += 1
        return generate(*args)

    monkeypatch.setattr(tr, "_generate_one", timed)
    base = dict(time_budget_minutes=20/60)
    with pytest.raises(ValueError, match="续跑"):
        train(**base, extended_total_minutes=1)
    first = train(**base)
    assert first["stop_reason"] == "time_budget" and first["elapsed_s"] == 20
    initial = (root / "config.json").read_bytes()
    with pytest.raises(ValueError, match="耗尽"):
        train(**base, resume_from=root)
    with pytest.raises(ValueError, match="协议"):
        train(time_budget_minutes=1, resume_from=root)
    extra = dict(**base, resume_from=root, extended_total_minutes=40/60)
    second = train(**extra, stop_after=2)
    assert second["elapsed_s"] == 36 and second["optimizer_updates"] == 2
    assert second["budget_extensions"][0]["elapsed_s"] == 20
    with pytest.raises(ValueError, match="显式"):
        train(**base, resume_from=root)
    final = train(**extra)
    assert final["elapsed_s"] == 40 and final["ledger"]["generated"] == 40
    assert final["original_time_budget_minutes"] == 20/60
    assert final["time_budget_minutes"] == 40/60 and len(final["budget_extensions"]) == 1
    assert final["ledger"]["uncommitted_samples"] == 8
    assert (root / "config.json").read_bytes() == initial
    assert probe.run_probe(root, judge=PatternJudge())["training_s"] == 40
