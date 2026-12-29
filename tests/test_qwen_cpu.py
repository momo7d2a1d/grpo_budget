"""可选集成测试。随机初始化两层 Qwen3.5，无远程权重、GPU 或候选代码执行。"""
import json

import pytest

from budget import config, trainer as tr
from budget.judge import JudgeResult


@pytest.fixture
def tiny_qwen(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(783)
        model_dir = tmp_path / "tiny"
        model_config = Qwen3_5Config(
            text_config=dict(vocab_size=8, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             layer_types=["linear_attention", "full_attention"], head_dim=16,
                             num_attention_heads=2, num_key_value_heads=1, linear_key_head_dim=8,
                             linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
                             rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                                              "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25},
                             bos_token_id=1, eos_token_id=2, pad_token_id=0),
            vision_config=dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=48, out_hidden_size=32),
        )
        base = Qwen3_5ForConditionalGeneration(model_config)
        # 故意设一个不同的生成分布，验证训练加载函数不受目录默认值影响。
        base.generation_config.do_sample = True
        base.generation_config.top_k = 1
        base.generation_config.repetition_penalty = 1.5
        base.save_pretrained(model_dir)
        vocab = {word: i for i, word in enumerate("PAD BOS EOS UNK a b c d".split())}
        tok = Tokenizer(WordLevel(vocab, unk_token="UNK"))
        tok.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="BOS", eos_token="EOS",
                                           pad_token="PAD", unk_token="UNK")
        tokenizer.chat_template = "{{ 'BOS a b' }}"
        tokenizer.save_pretrained(model_dir)

        class Judge:
            # 测试只区分到达 EOS 和长度截断，完全不执行生成代码。
            def judge(self, *args):
                return JudgeResult("passed", 1., None, 0.)

        cfg = config.load_config(tr.CONFIGS_DIR / "train.toml")
        cfg.update(bf16=False, lora_r=2, max_new_tokens=4, learning_rate=0.001)
        yield model_dir, base, cfg, Judge()
    finally:
        torch.set_num_threads(previous)


def test_tiny_qwen_lora_round_trip(tmp_path, tiny_qwen):
    model_dir, base, cfg, judge = tiny_qwen

    def run(label, **kw):
        return tr.run_training(arm="E1", seed=17, updates=2, run_id=label, out_dir=tmp_path / label,
                               model_dir=model_dir, cfg=cfg, judge=judge, **kw)["manifest"]

    full = run("full")
    first = run("split", stop_after=1)
    resumed = run("split", resume_from=tmp_path / "split")
    assert full["lora"]["matched_modules"] == 9
    assert full["optimizer_updates"] == 2
    assert full["initial_adapter_sha256"] == first["initial_adapter_sha256"]
    assert full["final_adapter_sha256"] != full["initial_adapter_sha256"]
    assert full["final_adapter_sha256"] == resumed["final_adapter_sha256"]
    rows = [json.loads(s) for s in (tmp_path / "full" / "steps.jsonl").read_text().splitlines()]
    assert max(r["ratio_dev_max"] for r in rows if not r["skipped_no_signal"]) < 1e-4
    updated = [r for r in rows if not r["skipped_no_signal"]]
    assert updated and all(r["clip_adv_tokens"] and r["clip_adv_tokens"] > 0 for r in updated)
    assert all(r["clip_frac"] is not None and r["logp_gap_delta"] is not None for r in updated)
    assert all(r["logp_gap_groups"] >= 1 for r in updated)
    split_rows = [json.loads(s) for s in (tmp_path / "split" / "steps.jsonl").read_text().splitlines()]
    assert len(split_rows) == len(rows)
    diag_keys = tr.CLIP_FIELDS + tr.LOGP_GAP_FIELDS
    for x, y in zip(split_rows, rows):
        assert [x[k] for k in diag_keys] == [y[k] for k in diag_keys]
    # 外部评测走 PEFT 的 adapter 目录，核对与原子续跑点的张量一致。
    from peft import PeftModel
    saved = tmp_path / "full" / "checkpoints" / f"step-{full['sampling_steps']}" / "adapter"
    reloaded = PeftModel.from_pretrained(base, saved, is_trainable=True)
    assert tr.adapter_digest(reloaded) == full["final_adapter_sha256"]


def test_tiny_qwen_twenty_updates_and_probes(tmp_path, tiny_qwen):
    """奖励只检测是否生成 EOS。这里的计数不能作为 MBPP 得分。"""
    from budget.probe import run_probe

    model_dir, _, cfg, judge = tiny_qwen
    root = tmp_path / "tiny-e1"
    tr.run_training(arm="E1", seed=17, updates=20, run_id=root.name, out_dir=root,
                    model_dir=model_dir, cfg=cfg, judge=judge, learnability=True)
    snapshot = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    result = run_probe(root, judge=judge)
    assert result["judge"] == "injected-test-only" and result["stop_reason"] is None
    assert result["generated"] == 270
    before, middle, after = result["points"]
    assert [p["updates"] for p in result["points"]] == [0, 10, 20]
    assert before["delta_l2"] == 0 < middle["delta_l2"]
    assert after["delta_l2"] > 0 and after["zero_gradients"] == 0
    assert all(p["train"]["n"] == 48 and p["validation"]["n"] == 42 for p in result["points"])
    assert all(n > 0 for n in middle["train"]["training_visits"].values())
    assert before["update_diagnostics"] == dict(updates=0, clip=None, direction=None)
    assert middle["update_diagnostics"]["updates"] == 10
    assert middle["update_diagnostics"]["clip"]["adv_tokens"] > 0
    assert middle["update_diagnostics"]["direction"]["updates"] == 10
    assert after["update_diagnostics"]["updates"] == 20
    assert all(p["train"]["logp"]["n"] == 48 and p["validation"]["logp"]["n"] == 42
               for p in result["points"])
    assert run_probe(root, judge=judge) == result
    assert snapshot == {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    # 对照同一组磁盘权重和固定种子。逐份比较 270 条，不只比较总分。
    import shutil
    second = tmp_path / "concurrent"
    shutil.copytree(root, second, ignore=shutil.ignore_patterns("probe"))
    concurrent = run_probe(second, judge=judge, overlap_judge=True)
    assert concurrent["points"] == result["points"]
    assert concurrent["generated_tokens"] == result["generated_tokens"]
    for item in (root / "probe").glob("update-*/*.json"):
        a = json.loads(item.read_text(encoding="utf-8"))
        b = json.loads((second / item.relative_to(root)).read_text(encoding="utf-8"))
        for key in ("sample_seed", "task_id", "slot", "text", "completion_tokens", "status", "reward"):
            assert a[key] == b[key]
