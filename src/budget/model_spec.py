"""Qwen3.5 2B / 4B 模型配置核验（4.0 起两款模型共用）。

按各自官方 config.json 固定 model_type、文本层数、词表与 hidden_size；
再核对 tokenizer 文件与 safetensors 分片完整性。写死规格是为了在加载前
拦住「目录指错模型 / 下载残缺 / 配置被改」的情况。
"""

from __future__ import annotations

import json
from pathlib import Path

# 官方 config.json（2027-01-01 从 ModelScope Qwen/Qwen3.5-{2B,4B} master 读取）
MODEL_SPECS: dict[int, dict[str, object]] = {
    24: {"name": "Qwen3.5-2B", "num_hidden_layers": 24, "vocab_size": 248320,
         "hidden_size": 2048, "eos_token_id": 248044, "shards": 1},
    32: {"name": "Qwen3.5-4B", "num_hidden_layers": 32, "vocab_size": 248320,
         "hidden_size": 2560, "eos_token_id": 248044, "shards": 2},
}


def identify_model(folder: str | Path) -> dict:
    """读 config.json 并返回已核验的模型规格；任何不符直接抛 ValueError。"""
    folder = Path(folder)
    info = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if info.get("model_type") != "qwen3_5":
        raise ValueError(f"model_type={info.get('model_type')!r}，不是已核验的 qwen3_5")
    if info.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError(f"architectures={info.get('architectures')!r} 不在已核验范围")
    tc = info.get("text_config") or {}
    layers = tc.get("num_hidden_layers")
    spec = MODEL_SPECS.get(layers)
    if spec is None:
        raise ValueError(f"文本层数 {layers!r} 不在已核验清单 {sorted(MODEL_SPECS)}")
    if tc.get("vocab_size") != spec["vocab_size"]:
        raise ValueError(f"vocab_size={tc.get('vocab_size')!r}，{spec['name']} 应为 {spec['vocab_size']}")
    if tc.get("hidden_size") != spec["hidden_size"]:
        raise ValueError(f"hidden_size={tc.get('hidden_size')!r}，{spec['name']} 应为 {spec['hidden_size']}")
    if tc.get("eos_token_id") != spec["eos_token_id"]:
        raise ValueError(f"eos_token_id={tc.get('eos_token_id')!r}，{spec['name']} 应为 {spec['eos_token_id']}")
    return dict(spec, model_dir=str(folder))


def check_weight_shards(folder: str | Path) -> int:
    """核对 config/tokenizer 与 safetensors 分片齐全且能打开；返回分片数。"""
    from safetensors import safe_open

    folder = Path(folder)
    identify_model(folder)
    if not (folder / "tokenizer.json").is_file():
        raise ValueError("缺少 tokenizer.json")
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        expected = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(expected.values()))
    else:
        expected = {}
        shards = ["model.safetensors"]
    if not shards:
        raise ValueError("权重索引为空")
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors") or not (folder / name).is_file():
            raise ValueError(f"缺失或非法权重分片：{name}")
        with safe_open(str(folder / name), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if not keys or any(k not in keys for k, v in expected.items() if v == name):
                raise ValueError(f"权重分片不完整：{name}")
    return len(shards)
