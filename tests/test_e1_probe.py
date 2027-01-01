"""第二阶段命令、观测计划和 SSH 标准输入输出协议的离线测试。"""
import io
import json
import runpy
import shlex
from pathlib import Path

import pytest

from budget import probe, ssh_judge, trainer
from budget.__main__ import main
from budget.judge import JudgeResult

launcher = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "e1.py"))


def test_plan_and_matching_seeds(capsys):
    assert main(["probe", "--plan", "--seed", "17"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["train_ids"] == [612, 765, 775, 767, 611, 640, 783, 754, 735, 617, 753, 725]
    jobs = list(probe._jobs(plan))
    assert len(jobs) == 90 and plan["total_answers"] == 270
    assert len({j["sample_seed"] for j in jobs[:48]}) == 48
    assert all(j["sample_seed"] is None and j["split"] == "validation" for j in jobs[48:])
    assert jobs == list(probe._jobs(probe.make_plan(17, list(reversed(trainer._load_task_inputs())))))
    with pytest.raises(SystemExit):
        main(["probe", "--plan", "--split", "test"])


def test_paired_equal_scores_capture_different_tasks():
    def scores(passed):
        return [dict(task_id=t, split="validation", reward=float(t == passed), status="ok",
                     error_code=None) for t in [1, 2]]
    before = probe._aggregate(scores(1), None, {})
    after = probe._aggregate(scores(2), before, {})
    assert after["validation"]["improved"] == [2]
    assert after["validation"]["regressed"] == [1]


def test_ssh_only_allows_known_tests_and_uses_local_records():
    allowed = ssh_judge.approved_tests()
    writer = io.StringIO()
    judge = ssh_judge.StdioJudge(io.StringIO('{"status":"failed","error_code":"wrong_answer"}\n'), writer)
    assert judge.judge(*ssh_judge.PROBE).reward == 0
    assert "assert probe()" not in writer.getvalue()

    class Local:
        def judge(self, *args):
            assert args == ssh_judge.PROBE
            return JudgeResult("passed", 1., None, 0.)

    result = json.loads(ssh_judge.respond(writer.getvalue(), allowed, Local()))
    assert result["status"] == "passed"
    with pytest.raises(ValueError, match="已知"):
        ssh_judge.respond(ssh_judge.PREFIX + '{"code":"pass","tests":"other"}', allowed, Local())
    with pytest.raises(RuntimeError, match="中断"):
        judge.judge(*ssh_judge.PROBE)


def test_ssh_transport_quotes_paths_and_validates_budget():
    parse = launcher["parse_args"]
    args = parse(["train", "--resume", "--minutes", "90", "--ssh", "user@host", "--port", "2222",
                  "--remote-dir", "/tmp/with space", "--model-dir", "/tmp/check model"])
    cmd = launcher["ssh_command"](args)
    assert "-T" in cmd and "user@host" in cmd and "2222" in cmd
    words = shlex.split(cmd[-1])
    assert words[:4] == ["cd", "--", "/tmp/with space", "&&"]
    assert "--stdio" in words and "--resume" in words and "/tmp/check model" in words
    extra = parse(["train", "--minutes", "41", "--resume", "--extended-total-minutes", "70", "--ssh", "gpu"])
    assert shlex.split(launcher["ssh_command"](extra)[-1])[-2:] == ["--extended-total-minutes", "70.0"]
    with pytest.raises(SystemExit):
        parse(["train", "--minutes", "41", "--extended-total-minutes", "70"])
    with pytest.raises(SystemExit):
        parse(["train", "--minutes", "41", "--resume", "--extended-total-minutes", "40"])
    for params in (["train"], ["smoke", "--minutes", "-1"], ["probe", "--minutes", "nan"],
                   ["check", "--ssh=-option"], ["check", "--run-id", "../outside"]):
        with pytest.raises(SystemExit):
            parse(params)


def test_update_diagnostics_aggregates_clip_and_direction():
    steps = [
        dict(skipped_no_signal=True),
        dict(skipped_no_signal=False, clip_adv_tokens=10, clip_clipped_tokens=2,
             clip_pos_tokens=6, clip_pos_clipped=2, clip_neg_tokens=4, clip_neg_clipped=0,
             logp_gap_before=1.0, logp_gap_after=1.5, logp_gap_delta=0.5,
             logp_paired_gap_before=1.2, logp_paired_gap_after=1.7, logp_paired_gap_delta=0.5),
        dict(skipped_no_signal=False, clip_adv_tokens=30, clip_clipped_tokens=0,
             clip_pos_tokens=20, clip_pos_clipped=0, clip_neg_tokens=10, clip_neg_clipped=0,
             logp_gap_before=2.0, logp_gap_after=1.8, logp_gap_delta=-0.2,
             logp_paired_gap_before=2.2, logp_paired_gap_after=2.0, logp_paired_gap_delta=-0.2),
    ]
    diag = probe.update_diagnostics(steps)
    assert diag["updates"] == 2
    clip = diag["clip"]
    assert clip["updates"] == 2 and clip["updates_with_clip"] == 1
    assert clip["adv_tokens"] == 40 and clip["clipped_tokens"] == 2
    assert clip["frac"] == 0.05
    assert clip["pos_tokens"] == 26 and clip["pos_clipped"] == 2
    assert clip["pos_frac"] == pytest.approx(2 / 26)
    assert clip["neg_tokens"] == 14 and clip["neg_clipped"] == 0 and clip["neg_frac"] == 0.0
    direction = diag["direction"]
    assert direction["updates"] == 2
    assert direction["gap_delta_mean"] == pytest.approx(0.15)
    assert direction["paired_gap_delta_mean"] == pytest.approx(0.15)
    assert direction["positive_updates"] == 1 and direction["paired_positive_updates"] == 1
    empty = probe.update_diagnostics([])
    assert empty == dict(updates=0, clip=None, direction=None)
    old = probe.update_diagnostics([dict(skipped_no_signal=False)])
    assert old == dict(updates=1, clip=None, direction=None)


def test_logp_stats_gap_and_paired_tasks():
    rows = [
        dict(task_id=1, reward=1.0, mean_logp=-1.0),
        dict(task_id=1, reward=0.0, mean_logp=-3.0),
        dict(task_id=2, reward=0.0, mean_logp=-2.0),
    ]
    stats = probe._logp_stats(rows)
    assert stats["n"] == 3
    assert stats["correct_mean"] == -1.0 and stats["wrong_mean"] == -2.5
    assert stats["gap"] == 1.5 and stats["paired_gap"] == 2.0 and stats["paired_tasks"] == 1
    assert probe._logp_stats([dict(task_id=1, reward=1.0)]) is None


def test_stage3_cli_options():
    parse = launcher["parse_args"]
    a = parse(["train", "--minutes", "150", "--run-id", "s3", "--no-probe", "--updates", "1000",
               "--stop-after", "45", "--max-blocks", "90", "--learning-rate", "5e-5",
               "--strategy", "coverage_fixed", "--branch-from", "covbase"])
    assert a.no_probe and a.updates == 1000 and a.stop_after == 45 and a.max_blocks == 90
    assert a.strategy == "coverage_fixed" and a.branch_from == "covbase"
    a = parse(["eval", "--run-id", "s3", "--step", "45"])
    assert a.action == "eval" and a.step == 45
    a = parse(["eval", "--run-id", "s3", "--split", "test", "--base"])
    assert a.split == "test" and a.base and a.step is None
    for bad in (["eval", "--run-id", "s3"], ["probe", "--minutes", "10", "--strategy", "coverage_fixed"],
                ["train", "--minutes", "10", "--updates", "0"],
                ["eval", "--run-id", "s3", "--base", "--step", "5"]):
        with pytest.raises(SystemExit):
            parse(bad)


def test_weight_preflight_checks_index(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    import torch
    check = launcher["check_weights"]
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=dict(num_hidden_layers=24, vocab_size=248320, hidden_size=2048, eos_token_id=248044))))
    (tmp_path / "tokenizer.json").write_text("{}")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps(dict(weight_map=dict(a="part.safetensors"))))
    with pytest.raises(ValueError, match="缺失"):
        check(tmp_path)
    save_file({"b": torch.zeros(1)}, tmp_path / "part.safetensors")
    with pytest.raises(ValueError, match="不完整"):
        check(tmp_path)
    save_file({"a": torch.zeros(1)}, tmp_path / "part.safetensors")
    assert check(tmp_path) == 1

def test_external_split_cli_and_ssh_whitelist():
    parse = launcher["parse_args"]
    a = parse(["eval", "--run-id", "s3", "--step", "5", "--split", "external"])
    assert a.split == "external" and a.step == 5
    from budget.eval import load_split
    from budget.run_store import signature
    _, external = load_split("external")
    rec = next(iter(external.values()))
    assert signature([rec["test_imports"], rec["test_list"]]) in ssh_judge.approved_tests()
