"""10 题预实验（S1-2）的离线测试。

不加载真实模型：用 FakeRollout 当 RealRollout 的替身（内部封装 MockRollout，
补上 describe / render_chat_text / peak_vram_bytes），验证题面选择、预算、dry-run 输出、
逐题逐批落盘、账目校验和 CLI 分支。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from budget import pilot as pilot_mod
from budget.__main__ import main
from budget.config import load_config
from budget.data import CONFIGS_DIR, DATA_DIR
from budget.pilot import (
    environment_report,
    load_prompt_rows,
    plan_budget,
    run_pilot,
    validate_pilot_generations,
)
from budget.rollout import MockRollout, build_prompt


class FakeRollout:
    """RealRollout 的测试替身：封装 MockRollout，接口一致（不碰 torch）。"""

    def __init__(
        self, model_dir, task_inputs, *, seed, max_new_tokens=384, temperature=0.8,
        top_p=0.95, top_k=20, dtype="bfloat16", enable_thinking=False,
    ):
        self._inner = MockRollout(seed=seed, tag="pilot-fake", max_new_tokens=max_new_tokens)
        self.task_inputs = task_inputs
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.dtype = dtype
        self.enable_thinking = enable_thinking

    def generate(self, task_id, batch_idx, slot):
        return self._inner.generate(task_id, batch_idx, slot)

    def render_chat_text(self, task_id):
        info = self.task_inputs[task_id]
        return build_prompt(info["prompt"], info["signature"])

    def describe(self):
        return {
            "dtype": self.dtype, "device": "fake", "enable_thinking": self.enable_thinking,
            "eos_token_id": 248044, "pad_token_id": 248044,
            "temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "chat_template_sha256": "0" * 64, "chat_template_chars": 0,
        }

    def peak_vram_bytes(self):
        return 0


def _cfg():
    return load_config(CONFIGS_DIR / "pilot.toml")


def _task_inputs(rows):
    return {int(r["task_id"]): {"prompt": r["prompt"], "signature": r["signature"]} for r in rows}


# ---------------------------------------------------------------------------
# 题面选择、预算、环境检查
# ---------------------------------------------------------------------------


def test_load_prompt_rows_and_first_ten_match_pipeline_check_ids():
    rows = load_prompt_rows()
    assert len(rows) == 119
    ids = [int(r["task_id"]) for r in rows[:10]]
    data_manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert ids == data_manifest["pipeline_check_ids"]
    assert set(rows[0]) == {"task_id", "prompt", "signature"}


def test_plan_budget_matches_doc_numbers():
    cfg = _cfg()
    assert plan_budget(10, cfg) == {"tasks": 10, "batches": 30, "samples": 120, "max_tokens": 46080}
    assert plan_budget(1, cfg) == {"tasks": 1, "batches": 3, "samples": 12, "max_tokens": 4608}


def test_environment_report_handles_missing_model_dir(tmp_path):
    rep = {i["item"]: i for i in environment_report(str(tmp_path / "no_model"))}
    assert rep["model_dir"]["status"] == "missing"
    assert rep["python"]["status"] == "ok"
    # 不指定模型目录时只提示 info，不算失败
    assert {i["item"]: i for i in environment_report(None)}["model_dir"]["status"] == "info"


# ---------------------------------------------------------------------------
# dry-run 与参数校验
# ---------------------------------------------------------------------------


def test_dry_run_prints_tasks_budget_environment(capsys):
    assert main(["pilot", "--tasks", "10", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "题号" in out and "786" in out          # 第一道流程检查题
    assert "120 份" in out and "46,080" in out
    assert "环境" in out and "python" in out and "torch" in out
    assert "Qwen/Qwen3.5-2B" in out


def test_dry_run_rejects_bad_tasks(capsys):
    assert main(["pilot", "--tasks", "0", "--dry-run"]) == 1
    assert main(["pilot", "--tasks", "120", "--dry-run"]) == 1
    assert "失败" in capsys.readouterr().err


def test_execute_requires_run_id_and_model_dir(tmp_path, capsys):
    assert main(["pilot", "--tasks", "1", "--execute", "--out-root", str(tmp_path)]) == 1
    assert "--run-id" in capsys.readouterr().err
    assert main(["pilot", "--tasks", "1", "--execute", "--run-id", "x", "--out-root", str(tmp_path)]) == 1
    assert "--model-dir" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# run_pilot：落盘、账目校验
# ---------------------------------------------------------------------------


def test_run_pilot_with_fake_rollout_writes_expected_files(tmp_path):
    cfg = _cfg()
    rows = load_prompt_rows()[:2]
    rollout = FakeRollout("fake", _task_inputs(rows), seed=cfg["base_seed"])
    out_dir = tmp_path / "run1"
    result = run_pilot(rollout, rows, cfg, out_dir, run_id="run1", timings={"load_s": 0.5})

    for name in ("config.json", "manifest.json", "generations.jsonl", "metrics.csv"):
        assert (out_dir / name).exists()

    records = result["records"]
    assert len(records) == 24              # 2 题 × 3 批 × 4 份
    assert len({r["attempt_id"] for r in records}) == 24
    assert {r["batch"] for r in records} == {1, 2, 3}
    assert {r["slot"] for r in records} == {0, 1, 2, 3}
    for r in records:
        assert r["attempt_id"] == f"t{r['task_id']}-b{r['batch']}-s{r['slot']}"
        assert r["stop_reason"] in ("eos", "max_new_tokens")

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["budget"]["samples"] == 24
    assert manifest["budget"]["max_tokens_cap"] == 24 * 384
    assert manifest["budget"]["actual_tokens"] == sum(r["completion_tokens"] for r in records)
    assert manifest["ledger_balanced"] is True
    assert manifest["task_ids"] == [int(r["task_id"]) for r in rows]
    assert manifest["timings"]["load_s"] == 0.5
    assert "generate_wall_s" in manifest["timings"] and "write_s" in manifest["timings"]
    assert manifest["generation"]["eos_token_id"] == 248044
    assert manifest["prompt_sample"]["task_id"] == manifest["task_ids"][0]
    assert "exact signature" in manifest["prompt_sample"]["chat_text"]
    assert manifest["data"]["dataset_revision"]    # 数据版本记进来了

    config_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config_doc["command"] == "pilot" and config_doc["tasks"] == 2
    assert config_doc["max_new_tokens"] == 384 and config_doc["seed"] == 1224
    assert config_doc["model"]["revision"].startswith("a134f7ae")

    with (out_dir / "metrics.csv").open(encoding="utf-8", newline="") as f:
        rows_csv = list(csv.DictReader(f))
    assert len(rows_csv) == 6                       # 2 题 × 3 批
    assert all(row["samples"] == "4" for row in rows_csv)
    assert sum(int(row["total_tokens"]) for row in rows_csv) == manifest["budget"]["actual_tokens"]


def test_validate_pilot_generations_detects_gaps(tmp_path):
    cfg = _cfg()
    rows = load_prompt_rows()[:2]
    rollout = FakeRollout("fake", _task_inputs(rows), seed=cfg["base_seed"])
    records = run_pilot(rollout, rows, cfg, tmp_path / "run1", run_id="run1")["records"]
    task_ids = [int(r["task_id"]) for r in rows]
    assert validate_pilot_generations(records, task_ids, 3, 4) == []

    # 少一份 → 总额与序号不平
    assert validate_pilot_generations(records[:-1], task_ids, 3, 4) != []
    # attempt_id 重复
    dup = records + [dict(records[0])]
    assert any("重复" in msg for msg in validate_pilot_generations(dup, task_ids, 3, 4))
    # 改批号 → 批次不完整
    bad = [dict(r) for r in records]
    bad[0]["batch"] = 9
    assert any("批次" in msg for msg in validate_pilot_generations(bad, task_ids, 3, 4))
    # 混入题号以外的记录
    stray = records + [dict(records[0], task_id=99999, attempt_id="stray")]
    assert any("题号以外" in msg for msg in validate_pilot_generations(stray, task_ids, 3, 4))


# ---------------------------------------------------------------------------
# --execute 的 CLI 路径（用 FakeRollout 替换 RealRollout，无需真模型）
# ---------------------------------------------------------------------------


def test_execute_cli_with_patched_real_rollout(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pilot_mod, "RealRollout", FakeRollout)
    code = main([
        "pilot", "--tasks", "1", "--run-id", "smoke1", "--execute",
        "--model-dir", str(tmp_path / "model"), "--out-root", str(tmp_path / "real"),
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "12 份" in out and "smoke1" in out
    run_dir = tmp_path / "real" / "smoke1"
    gens = [json.loads(l) for l in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(gens) == 12
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["budget"]["samples"] == 12 and manifest["budget"]["batches"] == 3
    assert manifest["timings"]["load_s"] >= 0
