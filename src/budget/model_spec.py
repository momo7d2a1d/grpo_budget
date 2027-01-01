"""Qwen3.5 2B / 4B 模型配置与分词器核验（4.0 起两款模型共用）。

按各自官方 config.json 固定 model_type、文本层数、词表与 hidden_size；
模型配置与分词器分开校验：
- 模型配置：vocab_size=248320（词表容量）、eos_token_id=248044（<|endoftext|>）；
- 真实分词器（2027-01-01 用官方 2B / 4B 文件实测，Transformers 5.3.0/5.27.0 一致）：
  len=248077、最大 id=248076、eos_token=<|im_end|>（248046，生成停止标记）、
  pad_token=<|endoftext|>（248044，与模型配置 eos_token_id 相同）；
  即「config 词表容量 248320」大于「分词器实际 248077」，两者不是同一套数字。
"""

from __future__ import annotations

import json
from pathlib import Path

# 官方文件（2027-01-01 从 ModelScope Qwen/Qwen3.5-{2B,4B} master 与 HF 4B tokenizer 核对）
MODEL_SPECS: dict[int, dict[str, object]] = {
    24: {"name": "Qwen3.5-2B", "num_hidden_layers": 24, "vocab_size": 248320,
         "hidden_size": 2048, "config_eos_token_id": 248044, "shards": 1,
         "tokenizer_len": 248077, "tokenizer_eos_token_id": 248046,
         "tokenizer_eos_token": "<|im_end|>", "pad_token_id": 248044,
         "pad_token": "<|endoftext|>"},
    32: {"name": "Qwen3.5-4B", "num_hidden_layers": 32, "vocab_size": 248320,
         "hidden_size": 2560, "config_eos_token_id": 248044, "shards": 2,
         "tokenizer_len": 248077, "tokenizer_eos_token_id": 248046,
         "tokenizer_eos_token": "<|im_end|>", "pad_token_id": 248044,
         "pad_token": "<|endoftext|>"},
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
    if tc.get("eos_token_id") != spec["config_eos_token_id"]:
        raise ValueError(
            f"eos_token_id={tc.get('eos_token_id')!r}，{spec['name']} 应为 {spec['config_eos_token_id']}")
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


# ---------------------------------------------------------------------------
# 分词器与聊天模板核验（preflight_model_v4.py / stage2_apps_v4.py 共用）
# ---------------------------------------------------------------------------


def verify_tokenizer(tok, spec: dict) -> dict:
    """校验真实分词器：编号都在模型词表容量内；聊天结束标记 ↔ EOS、pad ↔ config eos 映射。

    tok 只需提供 get_vocab / convert_tokens_to_ids / eos_token / eos_token_id /
    pad_token / pad_token_id 与可选 __len__（AutoTokenizer 或 tokenizer_file_view 都满足）。
    """
    vocab = tok.get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("分词器词表为空")
    n_vocab = len(vocab)
    max_id = max(int(v) for v in vocab.values())
    if n_vocab != int(spec["tokenizer_len"]):
        raise ValueError(f"分词器词表大小 {n_vocab} 与已核验值 {spec['tokenizer_len']} 不符")
    if max_id >= int(spec["vocab_size"]) or n_vocab > int(spec["vocab_size"]):
        raise ValueError(f"分词器最大 id {max_id} 超出模型词表容量 {spec['vocab_size']}")
    try:
        n_len = len(tok)
    except TypeError:
        n_len = n_vocab
    if n_len > int(spec["vocab_size"]):
        raise ValueError(f"分词器长度 {n_len} 超出模型词表容量 {spec['vocab_size']}")

    eos_token = tok.eos_token
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else -1
    pad_token = tok.pad_token
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else -1
    if eos_token != spec["tokenizer_eos_token"] or eos_id != int(spec["tokenizer_eos_token_id"]):
        raise ValueError(f"EOS 映射不符：eos_token={eos_token!r} eos_id={eos_id}，"
                         f"应为 {spec['tokenizer_eos_token']!r}/{spec['tokenizer_eos_token_id']}")
    if pad_token != spec["pad_token"] or pad_id != int(spec["pad_token_id"]):
        raise ValueError(f"pad 映射不符：pad_token={pad_token!r} pad_id={pad_id}，"
                         f"应为 {spec['pad_token']!r}/{spec['pad_token_id']}")
    if int(tok.convert_tokens_to_ids(spec["tokenizer_eos_token"])) != eos_id:
        raise ValueError("聊天结束标记 <|im_end|> 的 id 与 eos_token_id 不一致")
    if int(tok.convert_tokens_to_ids(spec["pad_token"])) != pad_id:
        raise ValueError("pad 标记 <|endoftext|> 的 id 与 pad_token_id 不一致")
    if pad_id != int(spec["config_eos_token_id"]):
        raise ValueError(f"pad_token_id={pad_id} 与模型配置 eos_token_id={spec['config_eos_token_id']} 不一致")
    return {"len": int(n_len), "vocab": n_vocab, "max_id": max_id,
            "eos_token": eos_token, "eos_token_id": eos_id,
            "pad_token": pad_token, "pad_token_id": pad_id,
            "model_vocab_size": int(spec["vocab_size"])}


def verify_chat_template(tok, spec: dict) -> dict:
    """校验聊天模板（关闭思考）：能渲染出助手起始标记、token 编号不越界、提示尾不是 EOS。"""
    messages = [{"role": "user", "content": "Write a Python 3 function. Return only code, including any imports.\n"
                                             "return 1\nUse this exact signature: def f():"}]
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError as exc:
        raise ValueError("聊天模板不接受 enable_thinking=False") from exc
    if not isinstance(text, str) or "<|im_start|>assistant" not in text or "<|im_end|>" not in text:
        raise ValueError("聊天模板渲染结果缺少助手起始/结束标记")
    enc = tok(text, add_special_tokens=False)
    ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids")
    ids = [int(i) for i in ids]
    if not ids:
        raise ValueError("聊天模板渲染结果为空")
    if any(i < 0 or i >= int(spec["vocab_size"]) for i in ids):
        raise ValueError("聊天模板渲染出的 token id 越出模型词表容量")
    if ids[-1] == int(spec["tokenizer_eos_token_id"]):
        raise ValueError("生成提示尾部不应是 EOS 标记")
    return {"chars": len(text), "prompt_tokens": len(ids)}


class _TokenizerFileView:
    """不依赖 transformers 的轻量分词器视图：只读 tokenizer.json + tokenizer_config.json。"""

    def __init__(self, vocab: dict[str, int], eos_token: str, pad_token: str, tok):
        self._vocab = vocab
        self._tok = tok
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.eos_token_id = int(vocab[eos_token])
        self.pad_token_id = int(vocab[pad_token])

    def get_vocab(self):
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token):
        if token in self._vocab:
            return int(self._vocab[token])
        return int(self._tok.token_to_id(token)) if self._tok.token_to_id(token) is not None else None

    def __len__(self):
        return max(int(v) for v in self._vocab.values()) + 1


def tokenizer_file_view(folder: str | Path) -> _TokenizerFileView:
    """用 tokenizers 库直接读 tokenizer.json + tokenizer_config.json（无 transformers 的离线回归用）。

    tokenizers 的基础词表是 0..248069，tokenizer_config 的 added_tokens_decoder 再把
    248044..248076 的 26 个标记写回/补上（含 248070..248076 的 7 个音频标记），
    合并后与 AutoTokenizer 的 len=248077 / 最大 id=248076 一致。
    """
    from tokenizers import Tokenizer

    folder = Path(folder)
    tk = Tokenizer.from_file(str(folder / "tokenizer.json"))
    cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokens = {int(i): str(name) for name, i in tk.get_vocab().items()}
    for k, v in (cfg.get("added_tokens_decoder") or {}).items():
        tokens[int(k)] = v["content"] if isinstance(v, dict) else str(v)
    vocab = {name: i for i, name in tokens.items()}
    return _TokenizerFileView(vocab, cfg["eos_token"], cfg["pad_token"], tk)
