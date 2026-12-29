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


def test_weight_preflight_checks_index(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    import torch
    check = launcher["check_weights"]
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", text_config=dict(num_hidden_layers=24))))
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
