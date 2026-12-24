"""判题后端（文档 05 节；M4 实现模拟判题，阶段 1 实现隔离判题）。

状态 -> 奖励（文档 05 节表）：
- passed        1   同一函数通过全部断言；记录测试版本与时长
- failed        0   断言失败 / 运行异常 / 语法错误 / 入口缺失（子类别记为错误码）
- timeout       0   超过执行时限
- truncated     0   首版按失败计 0，保留实际生成长度（不能把它从分母里删掉）
- infra_error   无  容器启动失败 / 判题服务失联等：不算模型失败，保留成本并停止该批更新

M4 只实现 MockJudge：不执行任何生成代码，用「题的隐藏通过率 + 派生随机流」模拟五种状态；
IsolatedJudge（真实隔离判题）在阶段 1 落地，届时只替换后端、不改调用方。
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Callable

from budget.rollout import RolloutSample, derive_seed

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_TIMEOUT = "timeout"
STATUS_TRUNCATED = "truncated"
STATUS_INFRA_ERROR = "infra_error"

STATUSES = (STATUS_PASSED, STATUS_FAILED, STATUS_TIMEOUT, STATUS_TRUNCATED, STATUS_INFRA_ERROR)

# 状态 -> 奖励（None 表示「无奖励」：不计入分子分母，且要停止该批更新并排查）
REWARD_BY_STATUS: dict[str, float | None] = {
    STATUS_PASSED: 1.0,
    STATUS_FAILED: 0.0,
    STATUS_TIMEOUT: 0.0,
    STATUS_TRUNCATED: 0.0,
    STATUS_INFRA_ERROR: None,
}

# failed 的子类别（模拟「保留原始失败原因子类别」）
FAILED_SUBTYPES = ("wrong_answer", "exception", "syntax_error", "missing_entry")


def _u01(text: str) -> float:
    """由字符串稳定派生 [0, 1) 的浮点数（sha256 前 4 字节 / 2^32）。"""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


def mock_pass_prob(seed: int, task_id: int) -> float:
    """模拟世界里一道题的隐藏通过率：由 (seed, 题号) 稳定派生，落在 0.1..0.9。

    「隐藏」是指策略和模型都看不到它——它只决定 mock 判题给通过还是失败。
    """
    return 0.1 + 0.8 * _u01(f"{seed}:prob:{task_id}")


@dataclass(frozen=True)
class JudgeResult:
    """一次判题的结果。

    字段:
        status:     五种状态之一（见 STATUS_*）
        reward:     passed=1.0；failed/timeout/truncated=0.0；infra_error=None（无奖励）
        error_code: 可定位的错误码；passed 时为 None
        elapsed_ms: 判题耗时（模拟为确定值，真实为实测）
    """

    status: str
    reward: float | None
    error_code: str | None
    elapsed_ms: float


class MockJudge:
    """模拟判题：不执行生成代码，按「隐藏通过率 + 派生随机流」给出状态与奖励。

    infra_rate / timeout_rate 是「判题故障」的触发比例，默认都是 0，不影响正常演示；
    单元测试把对应比例调成 1.0 来覆盖每条故障路径。
    """

    def __init__(
        self,
        seed: int,
        tag: str = "mock",
        pass_prob: Callable[[int], float] | None = None,
        infra_rate: float = 0.0,
        timeout_rate: float = 0.0,
    ) -> None:
        self.seed = seed
        self.tag = tag
        # 隐藏通过率函数：题号 -> 0..1；默认由 (seed, 题号) 派生
        self.pass_prob = pass_prob or (lambda tid: mock_pass_prob(seed, tid))
        self.infra_rate = infra_rate
        self.timeout_rate = timeout_rate

    def judge(self, sample: RolloutSample) -> JudgeResult:
        """判一份样本，返回 JudgeResult。"""
        # 1) 生成阶段已经截断的样本：直接按 truncated 记（首版按失败计 0）
        if sample.truncated:
            return JudgeResult(STATUS_TRUNCATED, REWARD_BY_STATUS[STATUS_TRUNCATED], "truncated", 0.0)

        # 2) 判题阶段故障：用独立派生流；默认比例为 0，不影响下面的结果流
        err_rng = random.Random(
            derive_seed(self.seed, self.tag, "judge_error", sample.task_id, sample.access_idx, sample.slot)
        )
        e = err_rng.random()
        if e < self.infra_rate:
            # 服务中断：不算模型失败，奖励为 None，调用方要停这一批并排查
            return JudgeResult(
                STATUS_INFRA_ERROR, REWARD_BY_STATUS[STATUS_INFRA_ERROR], "infra_error:mock_service_down", 0.0
            )
        if e < self.infra_rate + self.timeout_rate:
            return JudgeResult(STATUS_TIMEOUT, REWARD_BY_STATUS[STATUS_TIMEOUT], "timeout", 3000.0)

        # 3) 通过与否：结果流第一抽 < 隐藏通过率 即通过
        out_rng = random.Random(
            derive_seed(self.seed, self.tag, "outcome", sample.task_id, sample.access_idx, sample.slot)
        )
        elapsed_ms = round(0.5 + 0.01 * sample.completion_tokens, 2)
        if out_rng.random() < self.pass_prob(sample.task_id):
            return JudgeResult(STATUS_PASSED, REWARD_BY_STATUS[STATUS_PASSED], None, elapsed_ms)
        subtype = FAILED_SUBTYPES[int(out_rng.random() * len(FAILED_SUBTYPES)) % len(FAILED_SUBTYPES)]
        return JudgeResult(STATUS_FAILED, REWARD_BY_STATUS[STATUS_FAILED], subtype, elapsed_ms)
