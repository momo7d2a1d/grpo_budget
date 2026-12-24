"""按指定权重生成候选（文档 05 节；M4 实现模拟生成器，阶段 1 接真实模型）。

本模块提供：
- derive_seed(...)：把若干片段（种子、标签、题号、序号…）稳定派生为一个整数种子
  （用 sha256，跨进程可复现；内置 hash() 受 PYTHONHASHSEED 影响，不能用）；
- RolloutSample：一份生成结果的结构（模拟与真实共用，按文档 05 节保留种子/长度/耗时）；
- MockRollout：确定性的模拟生成器——不加载模型、不出网，按
  (seed, 标签, 题号, 访问序号, 组内序号) 派生随机流，只决定「形态」（长度、是否截断、耗时），
  不决定「对错」（对错由 judge 负责）。

真实生成（阶段 1 起）：RealRollout 按同一接口调用 Qwen3.5-2B（非思考模式、
temperature 0.8 / top-p 0.95 / top-k 20、max_new_tokens 384，见 configs/pilot.toml），
并用同一套 derive_seed 规则派生每份样本的种子（文档 06 节：按批次和题号派生，
不同批次不复用同一随机流）。
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

# 模拟生成器的默认参数（只用于模拟世界，不代表真实模型行为）
MOCK_MIN_TOKENS = 8      # 模拟回答的最短 token 数
MOCK_MAX_TOKENS = 360    # 模拟回答的最长 token 数（截断时取 max_new_tokens）
MOCK_TRUNC_RATE = 0.0    # 默认不截断；测试里调成 1.0 覆盖 truncated 状态


def derive_seed(*parts: object) -> int:
    """把若干片段（种子、标签、题号、序号……）稳定派生为一个 64 位整数种子。

    用 sha256 而不是内置 hash()：后者受 PYTHONHASHSEED 影响，跨进程不可复现。
    """
    payload = ":".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True)
class RolloutSample:
    """一份生成结果（模拟与真实共用这个结构）。

    字段:
        task_id:           题号
        access_idx:        该题第几次被访问（0 是首轮建历史，之后每批 +1）
        slot:              该批 4 份里的序号 0..3
        sample_seed:       该份样本的派生随机种子（写进 events 便于追溯）
        text:              生成内容（模拟为占位文本，不含真实代码）
        completion_tokens: 生成长度（新生成的 token 数）
        truncated:         是否达到 max_new_tokens 被截断
        elapsed_ms:        生成耗时（模拟为确定值；真实为实测）
    """

    task_id: int
    access_idx: int
    slot: int
    sample_seed: int
    text: str
    completion_tokens: int
    truncated: bool
    elapsed_ms: float


class MockRollout:
    """确定性的模拟生成器：同一组输入永远得到同一份样本。

    用它在没有 GPU 的机器上把「选题 -> 生成 -> 判题 -> 记账」的闭环跑通。
    """

    def __init__(
        self,
        seed: int,
        tag: str = "mock",
        trunc_rate: float = MOCK_TRUNC_RATE,
        max_new_tokens: int = 384,
        min_tokens: int = MOCK_MIN_TOKENS,
        max_tokens: int = MOCK_MAX_TOKENS,
    ) -> None:
        self.seed = seed
        self.tag = tag
        self.trunc_rate = trunc_rate
        self.max_new_tokens = max_new_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    def generate(self, task_id: int, access_idx: int, slot: int) -> RolloutSample:
        """生成一份模拟回答。同一 (seed, tag, task_id, access_idx, slot) 永远一致。"""
        sample_seed = derive_seed(self.seed, self.tag, "sample", task_id, access_idx, slot)
        rng = random.Random(sample_seed)
        truncated = rng.random() < self.trunc_rate
        if truncated:
            # 截断：长度正好顶到上限
            tokens = self.max_new_tokens
        else:
            tokens = rng.randint(self.min_tokens, min(self.max_tokens, self.max_new_tokens - 1))
        elapsed_ms = round(tokens * 0.05 * (0.8 + 0.4 * rng.random()), 2)
        text = f"<mock completion task={task_id} access={access_idx} slot={slot}>"
        return RolloutSample(
            task_id=task_id,
            access_idx=access_idx,
            slot=slot,
            sample_seed=sample_seed,
            text=text,
            completion_tokens=tokens,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )
