"""在隔离容器内通过 python -I -B -c 启动，只使用标准库。

标准输入
    {"code": 候选代码字符串, "test_imports": [...], "test_list": [...]}

输出：往 stdout 打一行 JSON（候选代码自己的 print 会被重定向丢弃）：
    {"status": "passed"|"failed", "error_code": ...|null, "detail": ...|null}

失败子类别（对应文档 05 节 failed 一行的「记录子类别」）：
- syntax_error   候选代码语法错误 / 编译失败
- exception      候选代码或测试运行时抛出非断言异常（运行异常、导入失败等）
- missing_entry  测试要调用的函数在候选代码里没定义（写错函数名 / 入口缺失）
- wrong_answer   断言失败（至少一条断言不成立）
- passed         全部断言通过

超时不在本文件处理：外面用 `timeout -k 1 3 python -I -B -c ...` 包住，
超时退出码 124 由宿主识别为 timeout 状态。
"""

import ast
import contextlib
import io
import json
import os
import re
import socket
import sys
from pathlib import Path


_NAME_ERROR_RE = re.compile(r"name '([A-Za-z_][A-Za-z0-9_]*)' is not defined")


def _names_called_in_tests(test_list):
    """测试里以裸名字调用过的函数名（如 assert f(1) == 1 里的 f）。"""
    names = set()
    for test in test_list:
        try:
            tree = ast.parse(test)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                names.add(node.func.id)
    return names


def run_case(payload):
    """执行候选代码 + 跑全部测试，返回 {"status", "error_code", "detail"}。"""
    code = payload["code"]
    test_imports = list(payload.get("test_imports") or [])
    test_list = list(payload.get("test_list") or [])
    called = _names_called_in_tests(test_list)

    # 1) 执行候选代码（模块顶层）
    ns = {"__name__": "__candidate__"}
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
    except SyntaxError as exc:
        return {"status": "failed", "error_code": "syntax_error", "detail": str(exc)[:200]}
    except SystemExit as exc:  # 候选代码里 sys.exit() 之类：按运行异常记，不算基础设施故障
        return {"status": "failed", "error_code": "exception", "detail": f"SystemExit: {exc}"[:200]}
    except Exception as exc:  # 模块顶层就抛异常（导入失败、调用出错等）
        return {"status": "failed", "error_code": "exception", "detail": f"{type(exc).__name__}: {exc}"[:200]}

    # 2) 执行判题所需导入（如 import math）
    for stmt in test_imports:
        try:
            exec(compile(stmt, "<test_imports>", "exec"), ns)
        except Exception as exc:
            return {"status": "failed", "error_code": "exception",
                    "detail": f"test_imports: {type(exc).__name__}: {exc}"[:200]}

    # 3) 逐条运行测试
    for test in test_list:
        try:
            exec(compile(test, "<test>", "exec"), ns)
        except AssertionError:
            return {"status": "failed", "error_code": "wrong_answer", "detail": test[:200]}
        except NameError as exc:
            match = _NAME_ERROR_RE.search(str(exc))
            # 测试要调用的函数在命名空间里找不到 → 入口缺失 / 写错函数名
            if match and match.group(1) in called and match.group(1) not in ns:
                return {"status": "failed", "error_code": "missing_entry", "detail": str(exc)[:200]}
            return {"status": "failed", "error_code": "exception",
                    "detail": f"{type(exc).__name__}: {exc}"[:200]}
        except SystemExit as exc:
            return {"status": "failed", "error_code": "exception", "detail": f"SystemExit: {exc}"[:200]}
        except Exception as exc:
            return {"status": "failed", "error_code": "exception",
                    "detail": f"{type(exc).__name__}: {exc}"[:200]}
    return {"status": "passed", "error_code": None, "detail": None}


def isolation_ready():
    """每一次容器内执行前检查内核实际报告的约束，任何检查异常均停止。"""
    try:
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines()
                      if ":" in line)
        return (os.geteuid() == os.getegid() == 65534
                and not set(os.getgroups()) - {65534}
                and bool(os.statvfs("/").f_flag & os.ST_RDONLY)
                and {name for _, name in socket.if_nameindex()} == {"lo"}
                and int(status["NoNewPrivs"]) == 1
                and int(status["CapEff"], 16) == 0)
    except (OSError, AttributeError, KeyError, ValueError):
        return False


def main():
    if not isolation_ready():
        print(json.dumps({"status": "infra_error", "detail": "isolation check failed"}))
        return
    payload = json.load(sys.stdin)
    sink = io.StringIO()
    # 候选代码的 print 全部进 sink，不污染最后那一行结果 JSON
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        result = run_case(payload)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
