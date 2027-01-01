"""模型规格核验（model_spec.py）离线测试：用合成 config.json，不加载权重。"""

from __future__ import annotations

import json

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
