"""阶段 2 训练器（数学核心 + 状态/检查点）的离线测试（本机 CPU torch，无 GPU）。

覆盖文档 12 节「奖励与优势」「梯度与权重」「恢复与限额」里可离线判定的部分：
- 全对 / 全错组优势为 0；[0,1,0,1] -> 约 [-1,1,-1,1]；八份补采用同一组均值；
- token 级裁剪损失手算对齐；旧概率与优势停止梯度；提示与填充零损失贡献；
- 四份 / 八份组与微批量切分前后 loss 与参数更新一致；无信号判定；
- 检查点状态（步数 / 历史表 / 随机状态 / 下一块候选）保存与读取。
"""

from __future__ import annotations

import math
import os
import random

import pytest
torch = pytest.importorskip("torch", reason="完整训练器测试需要安装 .[test]")

from budget.trainer import (
    TrainState,
    answer_loss,
    batch_loss,
    clip_diagnostics,
    completion_mask,
    compute_advantages,
    disable_hub_kernels,
    group_weights,
    has_signal,
    histories_sha256,
    load_state_file,
    masked_mean_logp,
    peek_block_tasks,
    reward_logp_gap,
    sample_block_tasks,
    sampler_fingerprint,
    save_state,
    summarize_clip_diagnostics,
    token_level_loss,
    train_sample_seed,
)


# ---------------------------------------------------------------------------
# 组内优势（文档 12 节：奖励与优势）
# ---------------------------------------------------------------------------


def test_advantages_same_reward_groups_are_zero():
    # 全对、全错组（s=0）→ 整组优势为 0
    adv = compute_advantages([1, 1, 1, 1, 0, 0, 0, 0], ["g1"] * 4 + ["g2"] * 4)
    assert torch.all(adv == 0)


def test_advantages_hand_example_0_1_0_1():
    # 奖励 [0,1,0,1] → 优势约为 [-1,1,-1,1]：m=0.5, s=0.5 → (r-m)/(s+1e-6)
    adv = compute_advantages([0, 1, 0, 1], ["g"] * 4)
    expected = torch.tensor([-0.5, 0.5, -0.5, 0.5]) / (0.5 + 1e-6)
    assert torch.allclose(adv, expected, atol=1e-6)
    assert abs(float(adv[0]) + 1.0) < 1e-4 and abs(float(adv[1]) - 1.0) < 1e-4


def test_advantages_group_of_eight_uses_one_mean():
    # 八份补采必须用同一组均值：8 份同组 vs 错切成两个 4 份组，结果不同
    r8 = [1, 1, 1, 0, 0, 0, 0, 0]
    adv8 = compute_advantages(r8, ["g"] * 8)
    m = 3 / 8
    s = math.sqrt((3 * (5 / 8) ** 2 + 5 * (3 / 8) ** 2) / 8)
    assert torch.allclose(adv8[:3], torch.full((3,), (1 - m) / (s + 1e-6), dtype=torch.float32), atol=1e-5)
    assert torch.allclose(adv8[3:], torch.full((5,), (0 - m) / (s + 1e-6), dtype=torch.float32), atol=1e-5)

    split = torch.cat([
        compute_advantages(r8[:4], ["a"] * 4),
        compute_advantages(r8[4:], ["b"] * 4),
    ])
    assert not torch.allclose(adv8, split)


def test_has_signal_only_when_some_advantage_nonzero():
    assert has_signal(torch.zeros(16)) is False
    assert has_signal(compute_advantages([0, 1, 0, 1], ["g"] * 4)) is True


# ---------------------------------------------------------------------------
# 更新诊断：非零优势 token 的裁剪计数与正确-错误 logp 差
# ---------------------------------------------------------------------------


def test_clip_diagnostics_counts_only_triggered_nonzero_advantage_tokens():
    old = torch.zeros(6)
    mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])  # 最后一个位置无效
    pos_new = torch.log(torch.tensor([1.5, 1.0, 0.5, 1.19, 1.25, 10.0]))
    pos = clip_diagnostics(pos_new, old, 1.0, mask)
    assert pos == dict(adv_tokens=5, clipped=2, adv_pos_tokens=5, adv_pos_clipped=2,
                       adv_neg_tokens=0, adv_neg_clipped=0)
    neg_new = torch.log(torch.tensor([0.5, 0.79, 0.81, 1.5, 1.0, 0.1]))
    neg = clip_diagnostics(neg_new, old, -1.0, mask)
    assert neg == dict(adv_tokens=5, clipped=2, adv_pos_tokens=0, adv_pos_clipped=0,
                       adv_neg_tokens=5, adv_neg_clipped=2)
    assert sum(clip_diagnostics(pos_new, old, 0.0, mask).values()) == 0

    summary = summarize_clip_diagnostics(pos)
    assert summary["clip_adv_tokens"] == 5 and summary["clip_clipped_tokens"] == 2
    assert summary["clip_frac"] == pytest.approx(2 / 5)
    assert summary["clip_pos_frac"] == pytest.approx(2 / 5)
    assert summary["clip_neg_tokens"] == 0 and summary["clip_neg_frac"] is None
    empty = summarize_clip_diagnostics(dict(adv_tokens=0, clipped=0, adv_pos_tokens=0,
                                            adv_pos_clipped=0, adv_neg_tokens=0, adv_neg_clipped=0))
    assert empty["clip_frac"] is None and empty["clip_pos_frac"] is None and empty["clip_neg_frac"] is None


def test_masked_mean_logp_ignores_invalid_positions():
    logp = torch.tensor([100.0, -1.0, -3.0, -100.0])
    mask = torch.tensor([0.0, 1.0, 1.0, 0.0])
    assert float(masked_mean_logp(logp, mask)) == pytest.approx(-2.0)


def test_reward_logp_gap_pooled_and_paired_per_group():
    records = [
        dict(group_id="g1", reward=1.0, before=-2.0, after=-1.5),
        dict(group_id="g1", reward=1.0, before=-1.0, after=-0.5),
        dict(group_id="g1", reward=0.0, before=-3.0, after=-3.5),
        dict(group_id="g1", reward=0.0, before=-4.0, after=-4.5),
        dict(group_id="g2", reward=1.0, before=-1.0, after=-1.0),
        dict(group_id="g2", reward=0.0, before=-2.0, after=-2.0),
        dict(group_id="g2", reward=0.0, before=-2.0, after=-2.0),
        dict(group_id="g2", reward=0.0, before=-2.0, after=-2.0),
    ]
    gap = reward_logp_gap(records)
    assert gap["logp_gap_before"] == pytest.approx(1.2666667, abs=1e-6)
    assert gap["logp_gap_after"] == pytest.approx(1.8, abs=1e-6)
    assert gap["logp_gap_delta"] == pytest.approx(0.5333333, abs=1e-6)
    assert gap["logp_paired_gap_before"] == pytest.approx(1.5)
    assert gap["logp_paired_gap_after"] == pytest.approx(2.0)
    assert gap["logp_paired_gap_delta"] == pytest.approx(0.5)
    assert gap["logp_gap_groups"] == 2
    assert gap["logp_gap_correct"] == 3 and gap["logp_gap_wrong"] == 5
    same_reward = [dict(group_id="g", reward=1.0, before=-1.0, after=-0.5)]
    assert reward_logp_gap(same_reward) is None


# ---------------------------------------------------------------------------
# token 级裁剪损失（手算对齐）
# ---------------------------------------------------------------------------


def test_token_level_loss_hand_values():
    old = torch.zeros(1)
    # ratio=1（logp_new == logp_old）→ loss = -A
    assert token_level_loss(torch.zeros(1), old, 2.0).item() == pytest.approx(-2.0)
    # ratio 1.1 未超裁剪 → loss = -A*1.1
    assert token_level_loss(torch.tensor([math.log(1.1)]), old, 2.0).item() == pytest.approx(-2.2, rel=1e-6)
    # ratio 1.5 且 A>0 → 取裁剪项 1.2 → loss = -2.4
    assert token_level_loss(torch.tensor([math.log(1.5)]), old, 2.0).item() == pytest.approx(-2.4, rel=1e-6)
    # ratio 1.5 且 A<0 → min 取未裁剪项 → loss = +1.5
    assert token_level_loss(torch.tensor([math.log(1.5)]), old, -1.0).item() == pytest.approx(1.5, rel=1e-6)
    # ratio 0.5 且 A=2 → min(1.0, 1.6) = 1.0 → loss = -1.0
    assert token_level_loss(torch.tensor([math.log(0.5)]), old, 2.0).item() == pytest.approx(-1.0, rel=1e-6)


def test_old_logp_and_advantage_stop_gradient():
    # 旧概率、优势都停止梯度：梯度只流向 logp_new
    logp_old = torch.zeros(3, requires_grad=True)
    logp_new = torch.full((3,), 0.1, requires_grad=True)
    adv = torch.tensor(1.0, requires_grad=True)
    loss = token_level_loss(logp_new, logp_old, adv).sum()
    loss.backward()
    assert logp_old.grad is None
    assert adv.grad is None
    assert logp_new.grad is not None
    # d/d logp_new (-ratio*A) = -A * exp(0.1)
    assert torch.allclose(logp_new.grad, torch.full((3,), -math.exp(0.1)), atol=1e-6)


def test_answer_loss_averages_over_valid_positions_only():
    old = torch.zeros(4)
    new = torch.zeros(4)                       # ratio 1 → 每个有效位置 token 损失 = -2
    mask = torch.tensor([0.0, 1.0, 1.0, 0.0])  # 只有 2 个有效位置
    assert answer_loss(new, old, 2.0, mask).item() == pytest.approx(-2.0)
    # 只改无效位置（提示 / 填充）→ 损失不变
    pert = new.clone()
    pert[0] = 5.0
    pert[3] = -5.0
    assert answer_loss(pert, old, 2.0, mask).item() == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# 掩码（提示与填充零贡献；PAD 与 EOS 同号也不出错）
# ---------------------------------------------------------------------------


def test_completion_mask_depends_on_lengths_only():
    # seq_len=5（提示 3 + 回答 2）：logits 位置 0..3 预测 token 1..4；
    # 有效 = 被预测 token ∈ [3,5) → 位置 2、3
    assert completion_mask(5, 3, 2).tolist() == [0.0, 0.0, 1.0, 1.0]
    # 末尾再补 2 个填充 token → 预测填充的位置必须是 0
    assert completion_mask(7, 3, 2).tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    # 掩码只由真实长度决定（函数没有 pad id 入参）：PAD 与 EOS 同号也不会错


def test_completion_mask_slice_aligns_with_completion_logprobs():
    # 训练里 logp 向量长度 = C（只算回答 token）：把标签位置掩码取 [P-1 : P+C-1] 这一段与之对齐
    assert completion_mask(5, 3, 2)[3 - 1: 3 + 2 - 1].tolist() == [1.0, 1.0]
    assert completion_mask(7, 3, 2)[3 - 1: 3 + 2 - 1].tolist() == [1.0, 1.0]


# ---------------------------------------------------------------------------
# 三层聚合与微批量切分（题组等权）
# ---------------------------------------------------------------------------


def test_group_weights_equal_factor_across_group_sizes():
    gids = ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 8
    w = group_weights(gids)
    assert sum(w) == pytest.approx(1.0)                       # Σ_i g_i = 1
    assert all(abs(x - 1 / (3 * 4)) < 1e-12 for x in w[:8])   # 4 份组：1/(G·4)
    assert all(abs(x - 1 / (3 * 8)) < 1e-12 for x in w[8:])   # 8 份组：1/(G·8)
    # 一个题组的总权重 = 1/G，与组大小无关
    assert sum(w[:4]) == pytest.approx(1 / 3) and sum(w[8:]) == pytest.approx(1 / 3)


def test_microbatch_split_matches_full_batch_loss_and_updated_weights():
    torch.manual_seed(0)
    rewards = [0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1]
    gids = ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 8          # 四份组 + 四份组 + 八份组
    adv = compute_advantages(rewards, gids)
    weights = group_weights(gids)
    old_rows = [torch.zeros(3) for _ in range(16)]       # 旧概率固定为 0
    mask_rows = [torch.tensor([1.0, 1.0, 1.0]) for _ in range(16)]
    init = torch.randn(16, 3) * 0.05                     # 16 份回答，每份 3 个 token 的 logp

    # 整批一次 backward + SGD
    w_full = init.clone().requires_grad_(True)
    losses_full = [answer_loss(w_full[i], old_rows[i], adv[i], mask_rows[i]) for i in range(16)]
    loss_full = batch_loss(losses_full, gids)
    loss_full.backward()
    grad_full = w_full.grad.clone()
    torch.optim.SGD([w_full], lr=0.1).step()
    after_full = w_full.detach().clone()

    # 分块反传（micro_batch_size=1）：逐份 backward（乘 g_i）+ 同一个 SGD
    w_micro = init.clone().requires_grad_(True)
    total = 0.0
    for i in range(16):
        l_i = answer_loss(w_micro[i], old_rows[i], adv[i], mask_rows[i])
        (l_i * weights[i]).backward()
        total += float(l_i.detach()) * weights[i]
    torch.optim.SGD([w_micro], lr=0.1).step()
    after_micro = w_micro.detach().clone()

    # float32 累加顺序不同会差 ~1e-5 相对量级，容差放到 1e-4
    assert total == pytest.approx(float(loss_full.detach()), rel=1e-4)
    assert torch.allclose(w_micro.grad, grad_full, atol=1e-6)
    assert torch.allclose(after_micro, after_full, atol=1e-7)   # 切分前后更新后的权重一致


# ---------------------------------------------------------------------------
# 采样器与种子派生
# ---------------------------------------------------------------------------


def test_sample_block_tasks_uniform_distinct_and_seeded():
    pool = list(range(601, 620))
    rng_a = random.Random(1224)
    rng_b = random.Random(1224)
    first_a = sample_block_tasks(pool, rng_a)
    first_b = sample_block_tasks(pool, rng_b)
    assert first_a == first_b                          # 同种子同输入
    assert len(first_a) == 2 and len(set(first_a)) == 2
    assert set(first_a) <= set(pool)
    assert sample_block_tasks(pool, rng_a) == sample_block_tasks(pool, rng_b)  # 下一块也一致
    with pytest.raises(ValueError):
        sample_block_tasks([1], random.Random(0))


def test_train_sample_seed_is_deterministic_and_distinct():
    s = train_sample_seed(1224, "E1", 1, 0, 786, 0)
    assert s == train_sample_seed(1224, "E1", 1, 0, 786, 0)
    assert 0 <= s < 2**63
    assert s != train_sample_seed(1224, "E1", 1, 0, 786, 1)     # 换序号
    assert s != train_sample_seed(1224, "E1", 1, 1, 786, 0)     # 换块
    assert s != train_sample_seed(1224, "E1", 2, 0, 786, 0)     # 换步
    assert s != train_sample_seed(1224, "E1", 1, 0, 602, 0)     # 换题


# ---------------------------------------------------------------------------
# 状态 / 检查点（恢复核对用的字段）
# ---------------------------------------------------------------------------


def test_state_save_load_roundtrip_and_peek_does_not_consume_rng(tmp_path):
    state = TrainState(
        arm="E1", seed=17, updates_total=20, step=5, blocks_total=10,
        samples_total=160, skipped_no_signal=1,
        histories={"786": {"initial": 2, "recent": 2, "passed": 2, "attempts": 4}},
    )
    rng = random.Random(1234)
    rng.random()                                        # 消耗一点状态，模拟一直在用
    pool = list(range(601, 620))
    fp_before = sampler_fingerprint(rng)
    next_tasks = peek_block_tasks(rng, pool, 2)         # 看一眼下一块，但不能消耗 rng
    assert sampler_fingerprint(rng) == fp_before

    expect = {
        "step": 5, "samples_total": 160, "blocks_total": 10,
        "histories_sha256": histories_sha256(state.histories),
        "sampler_sha256": fp_before,
        "next_block_tasks": next_tasks,
    }
    ckpt = tmp_path / "step-5"
    save_state(ckpt, state, expect=expect)
    loaded, loaded_expect = load_state_file(ckpt)
    assert loaded == state
    assert loaded_expect == expect

    # 随机状态原样塞回另一个 Random：指纹一致（恢复时 setstate 后能对上）
    rng2 = random.Random()
    rng2.setstate(rng.getstate())
    assert sampler_fingerprint(rng2) == expect["sampler_sha256"]
    assert histories_sha256(loaded.histories) == expect["histories_sha256"]


def test_disable_hub_kernels_sets_official_env_var(monkeypatch):
    # transformers v5 的 hub kernels 默认开启，训练模式会联网校验内核信任 → 必须关掉
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    disable_hub_kernels()
    assert os.environ["USE_HUB_KERNELS"] == "0"
    # 已显式设置过就不覆盖（setdefault）
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    disable_hub_kernels()
    assert os.environ["USE_HUB_KERNELS"] == "1"
