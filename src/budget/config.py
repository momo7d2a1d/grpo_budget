"""配置文件加载与严格校验（文档 03 节：configs/ 遇到未知字段报错）。

设计：
- 配置用 TOML：Python 3.11 起标准库 tomllib 可直接读取，且支持注释，
  适合在每个参数旁写清来历与取值依据；
- 每类配置允许出现的字段登记在下面的 *_KEYS 字典里（键 -> 含义）。
  加载时若出现未登记的字段，抛出 ConfigError 并点名该字段，
  避免拼写错误被静默忽略；
- 本模块只负责「读 + 校验字段名」；取值是否合法由各使用方（M2 起）校验。
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 三类配置的字段表：键 -> 中文含义。
# 字段的默认值写在 configs/*.toml 里，这里只登记「允许什么」。
# ---------------------------------------------------------------------------

# 预实验配置（文档 06 节）
PILOT_KEYS: dict[str, str] = {
    "model_id": "生成所用模型",
    "model_revision": "固定的模型提交版本（ModelScope 上 Qwen/Qwen3.5-2B 的 revision）",
    "dtype": "生成精度（bfloat16）",
    "tasks": "参与预实验的题数",
    "batches_per_task": "每题批数",
    "copies_per_batch": "每批生成份数",
    "max_new_tokens": "每份最多生成的新 token 数",
    "enable_thinking": "是否开启思考模式（预实验为 False）",
    "temperature": "采样温度",
    "top_p": "核采样阈值",
    "top_k": "top-k 截断",
    "base_seed": "基准随机种子",
}

# 训练配置（文档 08、09 节）
TRAIN_KEYS: dict[str, str] = {
    "model_id": "训练所用模型",
    "model_revision": "固定的模型提交版本",
    "blocks_per_update": "一次更新收集的预算块数",
    "samples_per_block": "每个预算块的回答份数",
    "advantage_eps": "组内优势归一化的数值稳定项",
    "clip_eps": "GRPO 裁剪系数",
    "kl_coef": "KL 系数（首版为 0）",
    "enable_thinking": "生成是否开启思考模式（训练采样为 False）",
    "temperature": "采样温度",
    "top_p": "核采样阈值",
    "top_k": "top-k 截断",
    "lora_r": "LoRA 秩",
    "lora_alpha": "LoRA 缩放系数",
    "lora_dropout": "LoRA dropout",
    "lora_target_modules": "LoRA 目标层名列表（文本主干：q/k/v/o_proj + linear_attn 投影）",
    "learning_rate": "AdamW 学习率（固定）",
    "weight_decay": "AdamW 权重衰减",
    "max_grad_norm": "梯度范数裁剪阈值",
    "micro_batch_size": "训练微批量",
    "max_new_tokens": "每份最多生成的新 token 数",
    "bf16": "是否使用 BF16",
    "gradient_checkpointing": "是否启用梯度检查点",
    "max_blocks": "预算块数上限（与 --updates 任一先到即停）",
    "checkpoint_every": "每多少步写一次检查点",
}

# 评测配置（文档 11 节）
EVAL_KEYS: dict[str, str] = {
    "model_id": "评测所用模型",
    "do_sample": "是否采样（评测为 False，即贪心解码）",
    "max_new_tokens": "每份最多生成的新 token 数",
    "checkpoint_fracs": "按总时长留存检查点的时间点比例",
}

# 数据获取配置（文档 04 节）
DATA_KEYS: dict[str, str] = {
    "dataset": "数据集仓库名（google-research-datasets/mbpp）",
    "config": "数据集配置名（sanitized）",
    "revision": "固定的数据集提交版本",
    "source": "原始数据下载来源（modelscope 镜像）",
}

# 配置类型（文件名主干）-> 字段表
SCHEMAS: dict[str, dict[str, str]] = {
    "pilot": PILOT_KEYS,
    "train": TRAIN_KEYS,
    "eval": EVAL_KEYS,
    "data": DATA_KEYS,
}


class ConfigError(ValueError):
    """配置不合法（未知配置类型、未知字段或 TOML 语法错误）时抛出。"""


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 TOML 配置并按文件名主干（pilot/train/eval）校验字段名。

    参数:
        path: 配置文件路径，如 configs/pilot.toml。
    返回:
        解析后的配置字典（只含文件里实际写出的字段）。
    异常:
        ConfigError: 配置类型未知、TOML 语法错误或出现未登记字段。
    """
    path = Path(path)
    kind = path.stem  # 例：pilot.toml -> "pilot"
    if kind not in SCHEMAS:
        raise ConfigError(f"未知配置类型 {kind!r}：只支持 {sorted(SCHEMAS)}")
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        # 语法错误统一转成 ConfigError，调用方只需要捕获一种异常
        raise ConfigError(f"{path} 不是合法的 TOML：{exc}") from exc
    unknown = sorted(set(data) - set(SCHEMAS[kind]))
    if unknown:
        raise ConfigError(f"{path} 含未登记字段：{unknown}")
    return data
