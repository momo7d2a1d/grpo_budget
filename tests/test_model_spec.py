"""模型规格核验（model_spec.py）离线测试：用合成 config.json，不加载权重。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from budget import model_spec


def _write_config(folder, **overrides):
    cfg = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 24, "vocab_size": 248320,
            "hidden_size": 2048, "eos_token_id": 248044,
        },
    }
    cfg.update(overrides)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_identify_2b_and_4b(tmp_path):
    _write_config(tmp_path)
    assert model_spec.identify_model(tmp_path)["name"] == "Qwen3.5-2B"

    _write_config(tmp_path, text_config={
        "num_hidden_layers": 32, "vocab_size": 248320,
        "hidden_size": 2560, "eos_token_id": 248044,
    })
    spec = model_spec.identify_model(tmp_path)
    assert spec["name"] == "Qwen3.5-4B" and spec["num_hidden_layers"] == 32


@pytest.mark.parametrize("override", [
    {"model_type": "qwen2"},
    {"architectures": ["Qwen3_5Model"]},
    {"text_config": {"num_hidden_layers": 28, "vocab_size": 248320, "hidden_size": 2048, "eos_token_id": 248044}},
    {"text_config": {"num_hidden_layers": 32, "vocab_size": 151936, "hidden_size": 2560, "eos_token_id": 248044}},
    {"text_config": {"num_hidden_layers": 32, "vocab_size": 248320, "hidden_size": 2048, "eos_token_id": 248044}},
    {"text_config": {"num_hidden_layers": 24, "vocab_size": 248320, "hidden_size": 2048, "eos_token_id": 1}},
])
def test_rejects_unverified_config(tmp_path, override):
    _write_config(tmp_path, **override)
    with pytest.raises(ValueError):
        model_spec.identify_model(tmp_path)


# ---------------------------------------------------------------------------
# 分词器 / 聊天模板核验（复核修订：配置 248320/248044 与真实分词器 248077/248046 是两套数）
# ---------------------------------------------------------------------------

from budget import model_spec as ms  # noqa: E402


class _FakeTok:
    def __init__(self, spec):
        self.eos_token = spec["tokenizer_eos_token"]
        self.eos_token_id = int(spec["tokenizer_eos_token_id"])
        self.pad_token = spec["pad_token"]
        self.pad_token_id = int(spec["pad_token_id"])
        n = int(spec["tokenizer_len"])
        tokens = {i: f"t{i}" for i in range(n)}
        tokens[self.eos_token_id] = self.eos_token
        tokens[self.pad_token_id] = self.pad_token
        self._vocab = {name: i for i, name in tokens.items()}

    def get_vocab(self):
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token)

    def __len__(self):
        return max(self._vocab.values()) + 1


def _spec_for(layers):
    return ms.MODEL_SPECS[layers]


def test_verify_tokenizer_accepts_matching_and_rejects_mismatch():
    spec = _spec_for(24)
    tok = _FakeTok(spec)
    info = ms.verify_tokenizer(tok, spec)
    assert info["len"] == 248077 and info["max_id"] == 248076
    assert info["eos_token_id"] == 248046 and info["pad_token_id"] == 248044

    bad = _FakeTok(spec)
    changed = dict(bad.get_vocab()); changed["fake_extra"] = 248500
    bad.get_vocab = lambda: changed
    with pytest.raises(ValueError):
        ms.verify_tokenizer(bad, spec)  # 编号超出模型词表容量

    bad2 = _FakeTok(spec); bad2.eos_token_id = 248044
    with pytest.raises(ValueError, match="EOS"):
        ms.verify_tokenizer(bad2, spec)

    bad3 = _FakeTok(spec); bad3.pad_token = "<|im_end|>"
    with pytest.raises(ValueError, match="pad"):
        ms.verify_tokenizer(bad3, spec)

    bad4 = _FakeTok(spec)
    bad4._vocab.pop("t0")
    with pytest.raises(ValueError, match="词表大小"):
        ms.verify_tokenizer(bad4, spec)


class _FakeChatTok:
    def __init__(self, text="<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 ids=(1, 2, 3, 271), accept_kw=True, eos_tail=False):
        self.text, self.ids, self.accept_kw, self.eos_tail = text, list(ids), accept_kw, eos_tail

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None):
        if not self.accept_kw:
            raise TypeError("unexpected keyword enable_thinking")
        return self.text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.ids}


def test_verify_chat_template_accepts_and_rejects():
    spec = _spec_for(32)
    info = ms.verify_chat_template(_FakeChatTok(), spec)
    assert info["prompt_tokens"] == 4
    with pytest.raises(ValueError, match="enable_thinking"):
        ms.verify_chat_template(_FakeChatTok(accept_kw=False), spec)
    with pytest.raises(ValueError, match="标记"):
        ms.verify_chat_template(_FakeChatTok(text="<|im_start|>user hi"), spec)
    with pytest.raises(ValueError, match="越出"):
        ms.verify_chat_template(_FakeChatTok(ids=(1, 248500)), spec)
    with pytest.raises(ValueError, match="EOS"):
        ms.verify_chat_template(_FakeChatTok(ids=(1, 248046)), spec)


def test_real_tokenizer_files_regression_without_transformers():
    """用真实 2B / 4B 官方分词器文件（_scratch 本地副本）做无 GPU 回归；缺文件或 tokenizers 库则跳过。"""
    pytest.importorskip("tokenizers")
    root = Path(__file__).resolve().parents[2]
    dirs = {
        24: root / "_scratch" / "apps_raw" / "qwen2b_tokenizer",
        32: root / "_scratch" / "review_preparation_0101" / "qwen4b_tokenizer",
    }
    for layers, folder in dirs.items():
        if not (folder / "tokenizer.json").is_file():
            pytest.skip(f"缺少真实分词器文件：{folder}")
        view = ms.tokenizer_file_view(folder)
        info = ms.verify_tokenizer(view, ms.MODEL_SPECS[layers])
        assert info["len"] == 248077 and info["max_id"] == 248076
        assert info["eos_token_id"] == 248046 and info["eos_token"] == "<|im_end|>"
        assert info["pad_token_id"] == 248044 and info["pad_token"] == "<|endoftext|>"
        assert info["model_vocab_size"] == 248320
        # 用错误期望值核验：真实文件必须被拒绝（不能拿错配置蒙混过关）
        wrong = dict(ms.MODEL_SPECS[layers], tokenizer_eos_token_id=248044)
        with pytest.raises(ValueError):
            ms.verify_tokenizer(view, wrong)
