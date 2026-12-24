"""配置加载与严格校验的测试（M1）。

覆盖：
- 仓库自带的 pilot / train / eval 三份配置能通过加载，关键起点值与文档一致；
- 出现未登记字段时抛 ConfigError 并点名字段；
- 未知配置类型（文件名主干不认识）抛 ConfigError；
- TOML 语法错误也统一成 ConfigError。
"""

from pathlib import Path

import pytest

from budget.config import ConfigError, load_config

# tests/ 的上一级是仓库根目录，直接对随仓库发布的配置做验收
CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_pilot_config_loads_with_documented_defaults():
    cfg = load_config(CONFIGS_DIR / "pilot.toml")
    assert cfg["model_id"] == "Qwen/Qwen3.5-2B"
    # 模型提交版本固定为 40 位提交哈希，不能是 master 之类的浮动值
    assert len(cfg["model_revision"]) == 40
    assert all(c in "0123456789abcdef" for c in cfg["model_revision"])
    assert cfg["dtype"] == "bfloat16"
    assert cfg["batches_per_task"] == 3
    assert cfg["copies_per_batch"] == 4
    assert cfg["max_new_tokens"] == 384
    assert cfg["enable_thinking"] is False
    assert cfg["temperature"] == 0.8
    assert cfg["top_p"] == 0.95
    assert cfg["top_k"] == 20
    assert cfg["base_seed"] == 1224


def test_train_config_loads_with_documented_defaults():
    cfg = load_config(CONFIGS_DIR / "train.toml")
    assert cfg["blocks_per_update"] == 2
    assert cfg["samples_per_block"] == 8
    assert cfg["clip_eps"] == 0.2
    assert cfg["kl_coef"] == 0.0
    assert cfg["advantage_eps"] == 1e-6
    assert cfg["lora_r"] == 8
    assert cfg["lora_alpha"] == 16
    assert cfg["learning_rate"] == 1e-6
    assert cfg["max_grad_norm"] == 1.0
    assert cfg["micro_batch_size"] == 1
    # 阶段 2 新增：采样参数 / 上限 / 检查点间隔 / 文本主干目标层
    assert cfg["temperature"] == 0.8 and cfg["top_p"] == 0.95 and cfg["top_k"] == 20
    assert cfg["enable_thinking"] is False
    assert cfg["max_blocks"] == 60 and cfg["checkpoint_every"] == 5
    targets = set(cfg["lora_target_modules"])
    assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= targets
    assert {"in_proj_qkv", "in_proj_z", "out_proj"} <= targets


def test_eval_config_loads_with_documented_defaults():
    cfg = load_config(CONFIGS_DIR / "eval.toml")
    assert cfg["do_sample"] is False
    assert cfg["checkpoint_fracs"] == [0.25, 0.5, 0.75, 1.0]


def test_data_config_loads_with_pinned_revision():
    cfg = load_config(CONFIGS_DIR / "data.toml")
    assert cfg["dataset"] == "google-research-datasets/mbpp"
    assert cfg["config"] == "sanitized"
    # revision 必须是固定下来的 40 位提交哈希，不能是 master 之类的浮动值
    assert len(cfg["revision"]) == 40
    assert all(c in "0123456789abcdef" for c in cfg["revision"])


def test_unknown_field_is_rejected(tmp_path):
    bad = tmp_path / "pilot.toml"
    # 故意把 learning_rate 拼错：这类错误必须被拒绝而不是静默忽略
    bad.write_text("tasks = 10\nlearnig_rate = 1e-6\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="learnig_rate"):
        load_config(bad)


def test_unknown_config_kind_is_rejected(tmp_path):
    bad = tmp_path / "mystery.toml"
    bad.write_text("a = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mystery"):
        load_config(bad)


def test_invalid_toml_is_reported_as_config_error(tmp_path):
    bad = tmp_path / "eval.toml"
    bad.write_text("do_sample = \n", encoding="utf-8")  # 缺值，TOML 语法错误
    with pytest.raises(ConfigError):
        load_config(bad)
