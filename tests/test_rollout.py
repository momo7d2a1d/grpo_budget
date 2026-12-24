"""真实生成侧的离线测试（S1-1）。

不依赖 torch / transformers：只测提示模板、截断判定和种子派生这些纯函数；
真实模型加载与逐份生成在云端 smoke 步骤里验证。
"""

from __future__ import annotations

import json

from budget.data import DATA_DIR
from budget.rollout import (
    PROMPT_HEADER,
    RolloutSample,
    build_prompt,
    completion_stats,
    derive_seed,
    sample_seed_for,
)

PROMPTS_TRAIN = DATA_DIR / "prompts" / "train.jsonl"


def test_build_prompt_matches_doc_template():
    # 文档 05 节自建样例的三行
    text = build_prompt(
        "Return the last index of a nonnegative element, or -1 if none exists.",
        "def last_nonnegative(xs):",
    )
    assert text.splitlines() == [
        "Write a Python 3 function. Return only code, including any imports.",
        "Return the last index of a nonnegative element, or -1 if none exists.",
        "Use this exact signature: def last_nonnegative(xs):",
    ]
    assert PROMPT_HEADER == "Write a Python 3 function. Return only code, including any imports."


def test_build_prompt_fits_every_train_task():
    rows = [json.loads(line) for line in PROMPTS_TRAIN.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 119
    for row in rows:
        text = build_prompt(row["prompt"], row["signature"])
        lines = text.splitlines()
        assert lines[0] == PROMPT_HEADER
        assert lines[-1] == f"Use this exact signature: {row['signature']}"
        # 题意只来自题面记录；提示里不出现断言等判题信息
        assert row["prompt"].strip() in text
        assert "assert " not in text


def test_completion_stats_marks_truncation_by_eos():
    eos = 248044
    # 见到 EOS：模型自己收尾，不算截断
    assert completion_stats([11, 22, eos], eos, 384) == (3, False)
    # 顶到 384 没见 EOS：截断
    assert completion_stats([11] * 384, eos, 384) == (384, True)
    # 没有 eos_token_id 时一律视为未正常收尾
    assert completion_stats([11, 22], None, 384) == (2, True)


def test_sample_seed_for_is_deterministic_and_distinct():
    a = sample_seed_for(1224, 786, 0, 0)
    assert a == sample_seed_for(1224, 786, 0, 0)      # 同输入同输出
    assert 0 <= a < 2**63                             # 落在 torch.manual_seed 的安全范围
    assert a != sample_seed_for(1224, 786, 0, 1)      # 换序号
    assert a != sample_seed_for(1224, 786, 1, 0)      # 换批号
    assert a != sample_seed_for(1224, 602, 0, 0)      # 换题号
    assert a != sample_seed_for(1225, 786, 0, 0)      # 换基准种子
    # 与 derive_seed 的关系：同一个派生规则，取 63 位
    assert a == derive_seed(1224, "pilot", 786, 0, 0) % (1 << 63)


def test_rollout_sample_prompt_tokens_defaults_zero():
    sample = RolloutSample(
        task_id=1, access_idx=0, slot=0, sample_seed=1, text="x",
        completion_tokens=3, truncated=False, elapsed_ms=1.0,
    )
    assert sample.prompt_tokens == 0
