"""判题后端（文档 05 节；M4 实现模拟判题，S1-3 实现真实隔离判题链路）。

状态 -> 奖励（文档 05 节表）：
- passed        1   同一函数通过全部断言；记录测试版本与时长
- failed        0   断言失败 / 运行异常 / 语法错误 / 入口缺失（子类别记为错误码）
- timeout       0   超过执行时限
- truncated     0   首版按失败计 0，保留实际生成长度（不能把它从分母里删掉）
- infra_error   无  容器启动失败 / 判题服务失联等：不算模型失败，保留成本并停止该批更新

M4 实现 MockJudge：不执行任何生成代码，用「题的隐藏通过率 + 派生随机流」模拟五种状态。
S1-3 起实现真实判题链路：
- parse_candidate_code：预先约定的代码解析器（只剥单层完整 Markdown 代码围栏）；
- IsolatedJudge：把 (候选代码, test_imports, test_list) 交给 sandbox.run_isolated
  （一次性 Docker 容器执行，见 budget/sandbox.py）；
- run_self_test：文档 05 节 last_nonnegative 自检（正确解=1，恒 -1 / 写错函数名 / 排除 0 = 0）；
- judge_generations / cmd_judge：批量判题，写 judge.jsonl 与 judge_summary.json。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from budget.data import DATA_DIR, REPO_ROOT, DataError
from budget.rollout import RolloutSample, derive_seed
from budget.sandbox import SANDBOX_IMAGE, SandboxOutcome, docker_available, image_present, run_isolated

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
        detail:     简短说明（断言文本、异常信息、容器/子进程错误等），排查用；可为 None
    """

    status: str
    reward: float | None
    error_code: str | None
    elapsed_ms: float
    detail: str | None = None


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


# ---------------------------------------------------------------------------
# 预实验判题（S1-3）：代码解析器、隔离后端、自检与批量判题
# ---------------------------------------------------------------------------

REAL_RUNS_DIR = REPO_ROOT / "runs" / "real"
TESTS_TRAIN = DATA_DIR / "tests" / "train.jsonl"


def parse_candidate_code(raw_text: str) -> tuple[str, str]:
    """预先约定的代码解析器（文档 05 节；正式评分只用它）。

    规则：把回答去掉首尾空白后，如果它「整体恰好是一个完整的 Markdown 代码围栏」
    （首行以 ``` 开头、末行是 ```，且围栏内部没有别的 ``` 行），只去掉这一层围栏；
    其余情况（没有围栏、半截围栏、多段围栏、夹带说明文字）一律原样使用。

    返回 (code, parse_mode)，parse_mode ∈ {"fenced_stripped", "raw"}。
    """
    text = raw_text.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
        inner = lines[1:-1]
        if all(not line.lstrip().startswith("```") for line in inner):
            return "\n".join(inner).strip("\n"), "fenced_stripped"
    return text, "raw"


def load_tests_index(path: str | Path = TESTS_TRAIN) -> tuple[dict[int, dict[str, Any]], str]:
    """读判题文件 data/tests/train.jsonl，返回 ({task_id: 判题记录}, tests_version)。

    判题记录含 test_imports / test_list / tests_version；版本必须唯一，混版本直接报错。
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"找不到 {path}；先运行 python -m budget prepare")
    by_task: dict[int, dict[str, Any]] = {}
    versions: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        by_task[int(rec["task_id"])] = rec
        versions.add(str(rec["tests_version"]))
    if len(versions) != 1:
        raise DataError(f"tests 文件的 tests_version 不唯一：{sorted(versions)}")
    return by_task, next(iter(versions))


class IsolatedJudge:
    """真实隔离判题：每份候选调用一次 sandbox.run_isolated（一次性 Docker 容器）。

    输入是「判题三元组」：候选代码（已按约定解析器处理）+ test_imports + test_list。
    状态 → 奖励沿用 REWARD_BY_STATUS：passed=1；failed/timeout=0；infra_error=None。
    runner 参数可替换（单元测试注入假执行器，不依赖 Docker）。
    """

    def __init__(
        self, image: str = SANDBOX_IMAGE, runner: Callable[..., SandboxOutcome] = run_isolated
    ) -> None:
        self.image = image
        self._runner = runner

    def judge(self, code: str, test_imports: Sequence[str], test_list: Sequence[str]) -> JudgeResult:
        outcome = self._runner(code, test_imports, test_list, image=self.image)
        if outcome.status not in REWARD_BY_STATUS:
            raise ValueError(f"沙箱返回了未知状态：{outcome.status!r}")
        return JudgeResult(
            status=outcome.status,
            reward=REWARD_BY_STATUS[outcome.status],
            error_code=outcome.error_code,
            elapsed_ms=outcome.elapsed_ms,
            detail=outcome.detail,
        )


# ---- 文档 05 节自建样例：返回列表中最后一个非负元素的下标，若不存在则返回 -1 ----

SELF_TEST_PROMPT = "Return the last index of a nonnegative element, or -1 if none exists."
SELF_TEST_SIGNATURE = "def last_nonnegative(xs):"
SELF_TEST_TESTS = [
    "assert last_nonnegative([]) == -1",
    "assert last_nonnegative([-2, -1]) == -1",
    "assert last_nonnegative([0, -1]) == 0",
    "assert last_nonnegative([3, -2, 0]) == 2",
]

_SELF_TEST_CORRECT = (
    "def last_nonnegative(xs):\n"
    "    ans = -1\n"
    "    for i, x in enumerate(xs):\n"
    "        if x >= 0:\n"
    "            ans = i\n"
    "    return ans\n"
)

# (用例名, 候选代码, 期望状态)：正确解应得 1；三种错解得 0
SELF_TEST_CASES = [
    ("correct", _SELF_TEST_CORRECT, STATUS_PASSED),
    ("always_minus_one", "def last_nonnegative(xs):\n    return -1\n", STATUS_FAILED),
    (
        "wrong_name",
        "def last_nonneg(xs):\n    ans = -1\n    for i, x in enumerate(xs):\n"
        "        if x >= 0:\n            ans = i\n    return ans\n",
        STATUS_FAILED,
    ),
    (
        "excludes_zero",
        "def last_nonnegative(xs):\n    ans = -1\n    for i, x in enumerate(xs):\n"
        "        if x > 0:\n            ans = i\n    return ans\n",
        STATUS_FAILED,
    ),
]


def run_self_test(isolated: IsolatedJudge | None = None) -> tuple[bool, list[dict[str, Any]]]:
    """文档 05 节自建样例自检：正确解得 1；恒 -1 / 写错函数名 / 排除 0 都应得 0。

    另验证文档 05 的解析器对比：把正确解整体包一层 ```python 围栏后，
    约定解析器（parse_candidate_code）剥掉围栏，判题仍应通过。

    返回 (是否全部符合预期, 每个用例的明细)。
    """
    judge_obj = isolated or IsolatedJudge()
    cases: list[dict[str, Any]] = []
    all_ok = True
    for name, code, expected_status in SELF_TEST_CASES:
        result = judge_obj.judge(code, [], SELF_TEST_TESTS)
        ok = result.status == expected_status
        all_ok &= ok
        cases.append({
            "case": name, "status": result.status, "reward": result.reward,
            "error_code": result.error_code, "expect_status": expected_status,
            "parse_mode": "raw", "ok": ok, "elapsed_ms": result.elapsed_ms,
        })
    fenced = "```python\n" + _SELF_TEST_CORRECT + "```"
    code, mode = parse_candidate_code(fenced)
    result = judge_obj.judge(code, [], SELF_TEST_TESTS)
    ok = result.status == STATUS_PASSED and mode == "fenced_stripped"
    all_ok &= ok
    cases.append({
        "case": "fenced_correct", "status": result.status, "reward": result.reward,
        "error_code": result.error_code, "expect_status": STATUS_PASSED,
        "parse_mode": mode, "ok": ok, "elapsed_ms": result.elapsed_ms,
    })
    return all_ok, cases


def judge_generations(
    records: list[dict[str, Any]],
    tests_by_task: Mapping[int, dict[str, Any]],
    *,
    isolated: IsolatedJudge | None = None,
    mock_judge: MockJudge | None = None,
) -> list[dict[str, Any]]:
    """对预实验生成记录逐条判题，返回 judge.jsonl 的行（与 records 同序、一一对应）。

    规则：
    - 生成阶段已截断（truncated）的样本：直接记 truncated / 奖励 0，不进容器；
    - 其余样本：parse_candidate_code 得到 (code, parse_mode)，交后端判题；
      isolated 走一次性容器（IsolatedJudge）；mock 用 MockJudge 的隐藏通过率世界（离线测试用）。
    - isolated 与 mock_judge 必须且只能给一个。

    每行字段：attempt_id, task_id, batch, slot, status, reward, error_code,
    elapsed_ms, parse_mode。
    """
    if (isolated is None) == (mock_judge is None):
        raise ValueError("judge_generations 需要且只能给 isolated / mock_judge 之一")
    rows: list[dict[str, Any]] = []
    for rec in records:
        tid = int(rec["task_id"])
        test_rec = tests_by_task.get(tid)
        if test_rec is None:
            raise DataError(f"题 {tid} 在 tests 文件里找不到判题记录")
        code, parse_mode = parse_candidate_code(rec["text"])
        if rec.get("truncated"):
            # 首版：截断固定按失败计 0，保留实际生成长度（不进容器）
            result = JudgeResult(STATUS_TRUNCATED, REWARD_BY_STATUS[STATUS_TRUNCATED], "truncated", 0.0)
        elif isolated is not None:
            result = isolated.judge(code, test_rec["test_imports"], test_rec["test_list"])
            if result.status == "infra_error":
                raise RuntimeError(f"题 {tid} 隔离判题失败，停止本批。{result.error_code} {result.detail}")
        else:
            # mock 后端：把生成记录还原成 RolloutSample 交给 MockJudge
            sample = RolloutSample(
                task_id=tid,
                access_idx=int(rec["batch"]) - 1,      # 记录里的 batch 从 1 起
                slot=int(rec["slot"]),
                sample_seed=int(rec.get("sample_seed", 0)),
                text=rec["text"],
                completion_tokens=int(rec["completion_tokens"]),
                truncated=bool(rec["truncated"]),
                elapsed_ms=float(rec["elapsed_ms"]),
                prompt_tokens=int(rec.get("prompt_tokens", 0)),
            )
            result = mock_judge.judge(sample)
        rows.append({
            "attempt_id": rec["attempt_id"],
            "task_id": tid,
            "batch": int(rec["batch"]),
            "slot": int(rec["slot"]),
            "status": result.status,
            "reward": result.reward,
            "error_code": result.error_code,
            "elapsed_ms": round(float(result.elapsed_ms), 2),
            "parse_mode": parse_mode,
        })
    return rows


def check_reference_solutions(
    tests_by_task: Mapping[int, dict[str, Any]],
    task_ids: Sequence[int],
    judge: IsolatedJudge,
) -> dict[str, Any]:
    """对给定题号逐题判参考解（tests 记录里的 code 字段）——参考解必须全部通过。

    文档 05 节要求「先运行参考解和故意错误的实现」；这是参考解那一半的例行检查：
    `judge --backend isolated` 判完候选后会顺带跑一遍，结果写进
    judge_summary.reference_check，扩量门槛会看它。
    """
    failed: list[int] = []
    errors: list[dict[str, Any]] = []
    elapsed = 0.0
    for tid in task_ids:
        rec = tests_by_task[int(tid)]
        result = judge.judge(rec["code"], rec["test_imports"], rec["test_list"])
        if result.status == "infra_error":
            raise RuntimeError(f"题 {tid} 参考解判题设施异常，停止本批。{result.error_code}")
        elapsed += float(result.elapsed_ms)
        if result.status != STATUS_PASSED:
            failed.append(int(tid))
            errors.append({"task_id": int(tid), "status": result.status, "error_code": result.error_code})
    return {
        "checked": len(task_ids),
        "passed": len(task_ids) - len(failed),
        "failed": failed,
        "errors": errors,
        "elapsed_ms": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# CLI 入口：python -m budget judge
# ---------------------------------------------------------------------------


def cmd_judge(args: argparse.Namespace) -> int:
    """`python -m budget judge` 的入口：批量判题（--run-id）或自检（--self-test）。

    - `--self-test --backend isolated`：跑文档 05 节的 last_nonnegative 自检；
    - `--run-id pilot10 --backend isolated`：读 runs/real/<run-id>/generations.jsonl，
      逐份隔离判题，写 judge.jsonl 与 judge_summary.json；
    - `--backend mock`：不启动容器（离线测试用，按 MockJudge 的隐藏通过率世界判）。
    失败（缺 run-id、Docker 不可用、缺镜像、运行目录不存在等）：打印原因并返回 1。
    """
    try:
        if args.self_test:
            if args.backend != "isolated":
                raise ValueError("--self-test 只支持 --backend isolated（mock 不执行代码，无法自检）")
            ok, cases = run_self_test()
            for item in cases:
                print(
                    f"[judge] 自检 {item['case']:<18} {item['status']:<9} reward={item['reward']} "
                    f"err={item['error_code']} parse={item['parse_mode']} "
                    f"{'ok' if item['ok'] else '不符合预期'}"
                )
            if not ok:
                print("[judge] 自检未通过：上面有不符合预期的用例", file=sys.stderr)
                return 1
            print("[judge] 自检通过：正确解得 1；恒 -1 / 写错函数名 / 排除 0 均得 0；围栏可被剥离")
            return 0

        if not args.run_id:
            raise ValueError("批量判题需要 --run-id（或用 --self-test 跑自检）")
        out_root = Path(args.out_root) if args.out_root else REAL_RUNS_DIR
        run_dir = out_root / args.run_id
        gen_path = run_dir / "generations.jsonl"
        if not gen_path.exists():
            raise DataError(f"找不到 {gen_path}；先运行 python -m budget pilot --execute")
        records = [
            json.loads(line)
            for line in gen_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tests_by_task, tests_version = load_tests_index()

        if args.backend == "isolated":
            ok, msg = docker_available()
            if not ok:
                raise RuntimeError(f"Docker 不可用（{msg}）：先启动 Docker Desktop 再判题")
            if not image_present(SANDBOX_IMAGE):
                raise RuntimeError(f"缺少判题镜像 {SANDBOX_IMAGE}：先执行 docker pull {SANDBOX_IMAGE}")
            isolated_judge = IsolatedJudge()
            rows = judge_generations(records, tests_by_task, isolated=isolated_judge)
            # 例行检查：这批题的参考解在隔离环境里必须全部通过
            reference_check: dict[str, Any] | None = check_reference_solutions(
                tests_by_task, sorted({int(r["task_id"]) for r in records}), isolated_judge
            )
        else:
            seed = 1224
            cfg_path = run_dir / "config.json"
            if cfg_path.exists():
                seed = int(json.loads(cfg_path.read_text(encoding="utf-8")).get("seed", 1224))
            rows = judge_generations(records, tests_by_task, mock_judge=MockJudge(seed=seed, tag="judge-mock"))
            reference_check = None
    except (DataError, ValueError, RuntimeError) as exc:
        print(f"[judge] 失败：{exc}", file=sys.stderr)
        return 1

    # ---- 写 judge.jsonl 与 judge_summary.json ----
    judge_path = run_dir / "judge.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    judge_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    status_counts = Counter(r["status"] for r in rows)
    parse_counts = Counter(r["parse_mode"] for r in rows)
    valid_rewards = [r["reward"] for r in rows if r["reward"] is not None]
    error_codes = Counter(r["error_code"] for r in rows if r["error_code"])
    summary: dict[str, Any] = {
        "run_id": args.run_id,
        "backend": args.backend,
        "tests_version": tests_version,
        "samples": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "reward_sum": float(sum(valid_rewards)),
        "rewards_valid": len(valid_rewards),
        "pass_rate": (float(sum(valid_rewards)) / len(valid_rewards)) if valid_rewards else None,
        "parse_mode_counts": dict(sorted(parse_counts.items())),
        "error_codes": dict(sorted(error_codes.items())),
        "ledger_ok": len(rows) == len(records),
        "elapsed_ms_sum": round(sum(float(r["elapsed_ms"]) for r in rows), 1),
        "reference_check": reference_check,
    }
    (run_dir / "judge_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[judge] 运行 {args.run_id}：{len(rows)} 份（backend={args.backend}，tests {tests_version[:12]}）")
    print(f"[judge] 状态：{summary['status_counts']}")
    if summary["pass_rate"] is not None:
        print(f"[judge] 通过率：{summary['reward_sum']:.0f}/{summary['rewards_valid']} = {summary['pass_rate']:.1%}")
    print(f"[judge] 解析：{summary['parse_mode_counts']}；错误码：{summary['error_codes']}")
    if reference_check is not None:
        print(f"[judge] 参考解检查：{reference_check['passed']}/{reference_check['checked']} 通过")
        if reference_check["failed"]:
            print(
                f"[judge] 参考解未通过：{reference_check['failed']}"
                "（判题环境或测试有问题，先排查再信判题结果）",
                file=sys.stderr,
            )
    if status_counts.get(STATUS_INFRA_ERROR, 0):
        print(
            f"[judge] 注意：有 {status_counts[STATUS_INFRA_ERROR]} 份 infra_error（服务类失败，不算模型错误）"
            "——该批更新应停止并排查，成本照记"
        )
    print(f"[judge] 已写 {judge_path}")
    print(f"[judge] 下一步：python -m budget diagnose --run-id {args.run_id}")
    return 0
