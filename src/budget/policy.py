"""选题策略 A 与追加策略 B（文档 07 节）。

规则摘要（每 8 份回答为一个预算块）：
- 每块预抽 4 道不同的题，按序分成两对：(c0, c1) 与 (c2, c3)；
- A 选题：从一对候选中选 1 道。
    p = passed / attempts，score = min(p, 1 - p)（通过率越接近 50% 得分越高）；
    八成概率选高分题；两成随机二选一；平局随机；
    固定难度组（E3）只用初次通过率：p = initial / 4；
    候选、探索、平局各自用独立的随机流（三个 random.Random）；
- 首题首批 4 份生成后，B 决定是否补：
    本轮全错 且 上次首批有成功（recent > 0）→ 补原题 4 份、跳过第二对，八份合并为一组；
    本轮全错 且 上次首批也全错（recent == 0）→ 换第二对的题，两个独立的四份组；
    本轮已有通过（含全对）→ 换第二对的题，两个独立的四份组；
    只允许首题追加一次；先读上次首批结果，再决定追加，最后更新历史；
- 历史 TaskHistory：
    initial  初次首批四份的通过数（0..4）
    recent   最近一次首批四份的通过数（0..4，追加的四份不改变它）
    passed   累计通过数（含追加回答）
    attempts 累计生成份数（含追加回答）

纯函数约定：
- 决策只看「候选 + 可见历史 + 随机流」，不接收候选答案、后四份奖励或独立测试集；
- 决策函数不修改传入的历史（TaskHistory 不可变），更新只能通过 update_* 拿到新对象；
- 候选缺失历史时抛 PolicyError（「历史缺失先排查，不把未知当全错」）。

一次预算块的典型调用顺序（M4 的模拟器会按此组合）：
    1. draw_candidates(...) -> [c0, c1, c2, c3]
    2. choose_from_pair((c0, c1), ...) -> sel
    3. 采集 sel 的首批 4 份 -> first_passes
    4. should_append(历史[sel], first_passes) -> dec
       dec.append 为真：再采 4 份 -> update_first_batch(c0历史, first_passes) -> update_append(..., append_passes)
       dec.append 为假：choose_from_pair((c2, c3), ...) -> sel2 -> 采 4 份 -> 两道题各自 update_first_batch
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 常量（文档 07 节）
# ---------------------------------------------------------------------------

# 每块 8 份回答：先给首题生成 4 份，再把余下 4 份分给原题或另一题
FIRST_BATCH_SIZE = 4       # 首批四份
BLOCK_SIZE = 8             # 每块的回答份数
CANDIDATES_PER_BLOCK = 4   # 每块预抽四道不同的题，按序分成两对

# 探索率：八成概率选高分题，另两成随机二选一
EXPLORE_RATE = 0.2

# 选题模式：累计更新难度（A / E4） vs 首轮难度固定（E3，只用 initial / 4）
MODE_CUMULATIVE = "cumulative"
MODE_FIXED = "fixed"

# 选题原因码（写进 events.jsonl，便于审计「为什么选了这道题」）
SELECT_REASON_EXPLOIT = "exploit_higher_score"   # 利用：高分题胜出
SELECT_REASON_EXPLORE = "explore_random"         # 探索：两成概率的随机二选一
SELECT_REASON_TIE = "exploit_tie_random"         # 平分：交给平局流随机

# 追加决策原因码（对应文档 07 节的三行规则表）
APPEND_REASON_YES = "all_wrong_previous_success"          # 本轮全错且上次首批有成功 -> 补原题
APPEND_REASON_ALL_WRONG_AGAIN = "all_wrong_again"         # 本轮全错且上次也全错 -> 换题
APPEND_REASON_HAS_PASS = "has_pass"                       # 本轮已有通过（含全对）-> 换题


class PolicyError(ValueError):
    """策略入参不合法（缺历史、候选非法、题池不足等）时抛出。"""


# ---------------------------------------------------------------------------
# 历史记录
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskHistory:
    """一道题的可见历史（全部字段都是「看到的结果」，不含任何答案内容）。

    字段:
        initial:  初次首批四份的通过数（0..4），固定难度组只用它
        recent:   最近一次首批四份的通过数（0..4）；追加的四份不改变 recent
        passed:   累计通过数（含追加回答）
        attempts: 累计生成份数（含追加回答），总是 4 的倍数
    """

    initial: int
    recent: int
    passed: int
    attempts: int

    def __post_init__(self) -> None:
        # 不变量检查：把「非法历史」拦在创建时刻，避免算分时悄悄算错
        if not 0 <= self.initial <= FIRST_BATCH_SIZE:
            raise ValueError(f"initial 必须在 0..{FIRST_BATCH_SIZE}，收到 {self.initial}")
        if not 0 <= self.recent <= FIRST_BATCH_SIZE:
            raise ValueError(f"recent 必须在 0..{FIRST_BATCH_SIZE}，收到 {self.recent}")
        if self.attempts < FIRST_BATCH_SIZE or self.attempts % FIRST_BATCH_SIZE != 0:
            raise ValueError(f"attempts 必须是 4 的正倍数，收到 {self.attempts}")
        if not 0 <= self.passed <= self.attempts:
            raise ValueError(f"passed={self.passed} 不在 0..attempts={self.attempts} 内")


@dataclass(frozen=True)
class Selection:
    """A 选题的结果：选了哪道题、它的得分、原因码。"""

    task_id: int
    score: float
    reason: str


@dataclass(frozen=True)
class AppendDecision:
    """B 追加决策的结果：是否补原题四份 + 原因码。"""

    append: bool
    reason: str


# ---------------------------------------------------------------------------
# A 选题：打分与二选一
# ---------------------------------------------------------------------------


def topic_score(passed: int, attempts: int) -> float:
    """A 的评分：p = passed / attempts，score = min(p, 1 - p)。

    越接近 50% 通过率得分越高；全对（p=1）与全错（p=0）得分都是 0。
    """
    if attempts <= 0:
        raise ValueError(f"attempts 必须为正数，收到 {attempts}")
    if not 0 <= passed <= attempts:
        raise ValueError(f"passed={passed} 不在 0..attempts={attempts} 内")
    p = passed / attempts
    return min(p, 1.0 - p)


def difficulty_score(history: TaskHistory, mode: str = MODE_CUMULATIVE) -> float:
    """按选题模式给一道题打分。

    - cumulative（A / E4）：累计通过率 p = passed / attempts（含追加回答）；
    - fixed（E3 固定难度组）：只用初次通过率 p = initial / 4。
    """
    if mode == MODE_CUMULATIVE:
        return topic_score(history.passed, history.attempts)
    if mode == MODE_FIXED:
        return topic_score(history.initial, FIRST_BATCH_SIZE)
    raise PolicyError(f"未知的选题模式 {mode!r}：只支持 {MODE_CUMULATIVE!r} 和 {MODE_FIXED!r}")


def _require_history(history: Mapping[int, TaskHistory], task_id: int) -> TaskHistory:
    """取某道题的历史；缺失直接报错（「历史缺失先排查，不把未知当全错」）。"""
    try:
        return history[task_id]
    except KeyError:
        raise PolicyError(f"题 {task_id} 历史缺失：先排查，不把未知当全错") from None


def choose_from_pair(
    pair: Sequence[int],
    history: Mapping[int, TaskHistory],
    mode: str = MODE_CUMULATIVE,
    *,
    explore_rng: random.Random,
    tie_rng: random.Random,
    explore_rate: float = EXPLORE_RATE,
) -> Selection:
    """A 选题：从一对候选（两道不同的题）里按规则选 1 道。

    随机流分工（文档 07 节要求三者独立）：
    - explore_rng：先抽一个数，小于 explore_rate 就走探索（两成随机二选一），
      探索时再抽一个数决定选哪道；
    - tie_rng：利用分支里两道题得分相等（平局）时，抽一个数决定选哪道；
    - 候选题本身的抽取由 draw_candidates 用另一条流完成，不在这里。

    参数:
        pair:         长度为 2 且互不相同的题号序列。
        history:      task_id -> TaskHistory；两道题都必须有历史。
        mode:         MODE_CUMULATIVE（累计）或 MODE_FIXED（固定难度）。
        explore_rng:  探索随机流。
        tie_rng:      平局随机流。
        explore_rate: 探索概率，默认 0.2；传 0.0 即「关闭探索」。
    返回:
        Selection(task_id, score, reason)。
    """
    if len(pair) != 2 or pair[0] == pair[1]:
        raise PolicyError(f"一对候选必须是两道不同的题，收到 {tuple(pair)}")
    if not 0.0 <= explore_rate <= 1.0:
        raise ValueError(f"explore_rate 必须在 [0, 1] 内，收到 {explore_rate}")
    a, b = int(pair[0]), int(pair[1])
    ha = _require_history(history, a)
    hb = _require_history(history, b)

    # 1) 探索流：小于 explore_rate 就随机二选一（默认两成概率）
    if explore_rng.random() < explore_rate:
        chosen = a if explore_rng.random() < 0.5 else b
        return Selection(
            task_id=chosen,
            score=difficulty_score(ha if chosen == a else hb, mode),
            reason=SELECT_REASON_EXPLORE,
        )

    # 2) 利用：高分题胜出；两道题得分相等时交给平局流
    sa = difficulty_score(ha, mode)
    sb = difficulty_score(hb, mode)
    if sa > sb:
        return Selection(task_id=a, score=sa, reason=SELECT_REASON_EXPLOIT)
    if sb > sa:
        return Selection(task_id=b, score=sb, reason=SELECT_REASON_EXPLOIT)
    chosen = a if tie_rng.random() < 0.5 else b
    return Selection(task_id=chosen, score=sa, reason=SELECT_REASON_TIE)


# ---------------------------------------------------------------------------
# B 追加：三行规则表
# ---------------------------------------------------------------------------


def should_append(history: TaskHistory, first_batch_passed: int) -> AppendDecision:
    """B 追加决策（文档 07 节的三行规则表）。

    第一道题首题首批 4 份的结果 -> 下一步动作：
    - 本轮全错 且 上次首批有成功（recent > 0）-> 补原题四份（append=True）；
    - 本轮全错 且 上次也全错（recent == 0）  -> 换题（append=False）；
    - 本轮已有通过（含全对）                  -> 换题（append=False）。

    参数:
        history:            选中的首题在「本轮之前」的历史（先读上次首批结果）。
        first_batch_passed: 本轮首批四份的通过数（0..4）。
    """
    if not 0 <= first_batch_passed <= FIRST_BATCH_SIZE:
        raise ValueError(f"首批通过数必须在 0..{FIRST_BATCH_SIZE}，收到 {first_batch_passed}")
    if first_batch_passed == 0:
        if history.recent > 0:
            return AppendDecision(append=True, reason=APPEND_REASON_YES)
        return AppendDecision(append=False, reason=APPEND_REASON_ALL_WRONG_AGAIN)
    return AppendDecision(append=False, reason=APPEND_REASON_HAS_PASS)


# ---------------------------------------------------------------------------
# 历史更新（Decision 之后才调用；顺序：先读上次结果 -> 决定追加 -> 最后更新历史）
# ---------------------------------------------------------------------------


def _validate_passes(passes: int) -> None:
    if not 0 <= passes <= FIRST_BATCH_SIZE:
        raise ValueError(f"四份的通过数必须在 0..{FIRST_BATCH_SIZE}，收到 {passes}")


def update_first_batch(history: TaskHistory | None, passes: int) -> TaskHistory:
    """记入一批「首批四份」的结果。

    - history 为 None（新题，如首轮建历史）：initial = recent = passes，passed = passes，attempts = 4；
    - 已有历史：initial 不变，recent = 本次通过数，passed / attempts 累加 4 份。
    """
    _validate_passes(passes)
    if history is None:
        return TaskHistory(
            initial=passes, recent=passes, passed=passes, attempts=FIRST_BATCH_SIZE
        )
    return TaskHistory(
        initial=history.initial,
        recent=passes,
        passed=history.passed + passes,
        attempts=history.attempts + FIRST_BATCH_SIZE,
    )


def update_append(history: TaskHistory, passes: int) -> TaskHistory:
    """记入一批「追加四份」的结果：只累加 passed / attempts，不动 initial 和 recent。"""
    _validate_passes(passes)
    return TaskHistory(
        initial=history.initial,
        recent=history.recent,
        passed=history.passed + passes,
        attempts=history.attempts + FIRST_BATCH_SIZE,
    )


# ---------------------------------------------------------------------------
# 候选抽取
# ---------------------------------------------------------------------------


def draw_candidates(
    pool_ids: Iterable[int],
    rng: random.Random,
    k: int = CANDIDATES_PER_BLOCK,
) -> list[int]:
    """用候选随机流从题池里预抽 k 道不同的题（默认 4 道，按序分成两对）。

    先排序去重再 sample，保证同一 rng 状态下结果可复现且与输入顺序无关。
    """
    pool = sorted(set(int(t) for t in pool_ids))
    if len(pool) < k:
        raise PolicyError(f"题池只有 {len(pool)} 道题，不够每块预抽 {k} 道不同的题")
    return rng.sample(pool, k)
