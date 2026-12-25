"""可选集成测试。随机初始化两层 Qwen3.5，无远程权重、GPU 或候选代码执行。"""
import json

import pytest

from budget import config, trainer as tr
from budget.judge import JudgeResult


def test_tiny_qwen_lora_round_trip(tmp_path, monkeypatch):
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
        def run(label, **kw):
            return tr.run_training(arm="E1", seed=17, updates=2, run_id=label, out_dir=tmp_path / label,
                                   model_dir=model_dir, cfg=cfg, judge=Judge(), **kw)["manifest"]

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
        # 外部评测走 PEFT 的 adapter 目录，核对与原子续跑点的张量一致。
        from peft import PeftModel
        saved = tmp_path / "full" / "checkpoints" / f"step-{full['sampling_steps']}" / "adapter"
        reloaded = PeftModel.from_pretrained(base, saved, is_trainable=True)
        assert tr.adapter_digest(reloaded) == full["final_adapter_sha256"]
    finally:
        torch.set_num_threads(previous)
