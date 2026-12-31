"""把云端候选通过现有 SSH 标准输入输出交给电脑上的一次性 Docker 容器。

没有监听端口，不转发 Docker socket。电脑只接受代码文本和已知判题用例的指纹。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from budget.data import DATA_DIR
from budget.eval import load_split
from budget.judge import IsolatedJudge, JudgeResult, load_tests_index
from budget.run_store import signature
from budget.sandbox import require_isolation

PREFIX = "grpo-e1/1 "
MAX_LINE = 131072
PROBE = ("def probe(): return 7", [], ["assert probe() == 7"])


def approved_tests():
    train, _ = load_tests_index()
    _, valid = load_split("validation")
    _, test = load_split("test")
    pairs = [(r["test_imports"], r["test_list"]) for r in [*train.values(), *valid.values(), *test.values()]]
    if (DATA_DIR / "tests" / "external.jsonl").exists():
        _, external = load_split("external")
        pairs.extend((r["test_imports"], r["test_list"]) for r in external.values())
    pairs.append(PROBE[1:])
    return {signature(pair): pair for pair in pairs}


def respond(line, allowed, judge):
    if len(line) > MAX_LINE or not line.startswith(PREFIX):
        raise ValueError("收到无效判题请求")
    request = json.loads(line[len(PREFIX):])
    if (set(request) != {"code", "tests"} or not isinstance(request["code"], str)
            or request["tests"] not in allowed):
        raise ValueError("仅允许本机已知的训练、验证和自检用例")
    imports, tests = allowed[request["tests"]]
    result = judge.judge(request["code"], imports, tests)
    return json.dumps(dict(status=result.status, error_code=result.error_code)) + "\n"


class StdioJudge:
    """仅在云端运行。标准输出保留给请求，普通训练日志走标准错误。"""
    backend = "ssh-isolated"

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    def judge(self, code, test_imports, test_list):
        started = time.perf_counter()
        payload = dict(code=code, tests=signature([test_imports, test_list]))
        line = PREFIX + json.dumps(payload) + "\n"
        if len(line) > MAX_LINE:
            raise ValueError("候选内容超出传输上限")
        self.writer.write(line)
        self.writer.flush()
        reply = self.reader.readline(4096)
        if not reply or not reply.endswith("\n"):
            raise RuntimeError("SSH 判题连接中断，未判为模型失败")
        result = json.loads(reply)
        status = result["status"]
        if status not in {"passed", "failed", "timeout", "infra_error"}:
            raise RuntimeError("无法识别的隔离判题状态")
        reward = None if status == "infra_error" else float(status == "passed")
        return JudgeResult(status, reward, result["error_code"], (time.perf_counter() - started)*1000)


def serve(command):
    """本机发起 SSH 连接。传输中断即终止本次进程，已提交状态由训练账本恢复。"""
    require_isolation()
    allowed, judge = approved_tests(), IsolatedJudge()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as child:
        try:
            while True:
                line = child.stdout.readline(MAX_LINE + 1)
                if not line:
                    return child.wait()
                if not line.startswith(PREFIX):
                    print(line.rstrip(), file=sys.stderr)
                    continue
                child.stdin.write(respond(line, allowed, judge))
                child.stdin.flush()
        except BaseException:
            child.terminate()
            raise
