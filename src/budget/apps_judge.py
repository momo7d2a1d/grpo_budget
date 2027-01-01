"""APPS 4.0 判题封装：function / stdin 两种冻结测试记录 → JudgeResult。

- record_payload / record_signature：判题记录（不含题面/答案）的规范化形式与指纹；
- approved_apps_tests：本机冻结测试（data/apps/tests/*.jsonl）的「指纹 → 记录」白名单，
  供 ssh_judge 在经 SSH 收到云端判题请求时核对（云端拿不到也伪造不了未知用例）；
- AppsJudge：调用 sandbox.run_isolated_cases / run_isolated_stdin（一次性 Docker 容器），
  超时与第一阶段回放一致（function 6s / stdin 10s / 内存 256m）。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from budget.data import DATA_DIR
from budget.int_limits import limit_int_digits
from budget.judge import REWARD_BY_STATUS, JudgeResult
from budget.sandbox import (
    SANDBOX_IMAGE,
    SandboxOutcome,
    run_isolated_cases,
    run_isolated_stdin,
)

# 冻结测试里有 9,131 / 56,130 位的大整数：导入本模块（含 ssh_judge、remote_v3 入口）即启用有限上限
limit_int_digits()

APPS_DIR = DATA_DIR / "apps"
APPS_FUNCTION_TIMEOUT_S = 6.0
APPS_STDIN_TIMEOUT_S = 10.0
APPROVED_SPLITS = ("train", "validation", "test", "test_func")


def record_payload(record: dict[str, Any]) -> dict[str, Any]:
    """判题记录的规范化形式（只含判题必需字段；LCB 的 functional 与 APPS function 同协议）。"""
    kind = record["kind"]
    if kind in ("function", "functional"):
        return {
            "kind": "function",
            "fn_name": record["fn_name"],
            "cases": record["cases"],
            "dict_int_keys": bool(record.get("dict_int_keys", False)),
        }
    if kind == "stdin":
        return {"kind": "stdin", "cases": record["cases"]}
    raise ValueError(f"未知判题类别：{kind!r}")


def record_signature(record: dict[str, Any]) -> str:
    """记录指纹：规范化 JSON 的 sha256（不用 run_store.signature 是因为 APPS 用例含 inf/nan 浮点）。"""
    data = json.dumps(record_payload(record), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def _iter_test_lines(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def _load_tests_path(path: Path) -> dict[str, dict[str, Any]]:
    return {str(rec["task_id"]): rec for rec in _iter_test_lines(path)}


def load_apps_tests(split: str) -> dict[str, dict[str, Any]]:
    """读 data/apps/tests/<split>.jsonl（或 .jsonl.gz），返回 {task_id: 记录}。

    LCB 测试体积大不入库：split="lcb" 时从环境变量 V4_LCB_TESTS 指定路径读取，
    否则尝试 data/apps/tests/lcb.jsonl(.gz)。
    """
    if split == "lcb":
        cands = []
        env = os.environ.get("V4_LCB_TESTS")
        if env:
            cands.append(Path(env))
        cands += [APPS_DIR / "tests" / "lcb.jsonl", APPS_DIR / "tests" / "lcb.jsonl.gz"]
        for path in cands:
            if path.is_file():
                return _load_tests_path(path)
        raise FileNotFoundError(f"找不到 LCB 测试文件（候选 {cands}）")
    for path in (APPS_DIR / "tests" / f"{split}.jsonl", APPS_DIR / "tests" / f"{split}.jsonl.gz"):
        if path.is_file():
            return _load_tests_path(path)
    raise FileNotFoundError(f"找不到 {APPS_DIR / 'tests' / (split + '.jsonl')}；缺少 4.0 第一阶段冻结测试")


def approved_apps_tests() -> dict[str, dict[str, Any]]:
    """冻结测试白名单：{记录指纹: 记录}。若有 V4_LCB_TESTS 环境变量，一并纳入 LCB 测试。"""
    out: dict[str, dict[str, Any]] = {}
    for split in APPROVED_SPLITS:
        for path in (APPS_DIR / "tests" / f"{split}.jsonl", APPS_DIR / "tests" / f"{split}.jsonl.gz"):
            if path.is_file():
                for rec in _iter_test_lines(path):
                    out[record_signature(rec)] = rec
    env = os.environ.get("V4_LCB_TESTS")
    if env and Path(env).is_file():
        for rec in _iter_test_lines(Path(env)):
            out[record_signature(rec)] = rec
    return out


class AppsJudge:
    """真实 APPS 判题：每条判题请求起一个一次性隔离 Docker 容器。"""

    def __init__(
        self,
        image: str = SANDBOX_IMAGE,
        function_runner=run_isolated_cases,
        stdin_runner=run_isolated_stdin,
    ) -> None:
        self.image = image
        self._function_runner = function_runner
        self._stdin_runner = stdin_runner

    def _wrap(self, outcome: SandboxOutcome) -> JudgeResult:
        if outcome.status not in REWARD_BY_STATUS:
            raise ValueError(f"沙箱返回了未知状态：{outcome.status!r}")
        return JudgeResult(
            status=outcome.status,
            reward=REWARD_BY_STATUS[outcome.status],
            error_code=outcome.error_code if outcome.status != "passed" else None,
            elapsed_ms=outcome.elapsed_ms,
            detail=outcome.detail,
        )

    def judge_record(self, code: str, record: dict[str, Any]) -> JudgeResult:
        payload = record_payload(record)
        if payload["kind"] == "function":
            outcome = self._function_runner(
                code, payload["fn_name"], payload["cases"],
                dict_int_keys=payload["dict_int_keys"],
                exec_timeout_s=APPS_FUNCTION_TIMEOUT_S,
                container_timeout_s=APPS_FUNCTION_TIMEOUT_S + 20,
                image=self.image,
            )
        else:
            outcome = self._stdin_runner(
                code, payload["cases"],
                exec_timeout_s=APPS_STDIN_TIMEOUT_S,
                container_timeout_s=APPS_STDIN_TIMEOUT_S + 20,
                image=self.image,
            )
        return self._wrap(outcome)


def record_for_task(split: str, task_id: str) -> dict[str, Any]:
    tests = load_apps_tests(split)
    if task_id not in tests:
        raise KeyError(f"{split} 里没有题目 {task_id}")
    return tests[task_id]


def load_prompts(split: str) -> dict[str, dict[str, Any]]:
    """读 data/apps/prompts/<split>.jsonl，返回 {task_id: 题面记录}。"""
    path = APPS_DIR / "prompts" / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["task_id"])] = rec
    return out
