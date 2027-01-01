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
import math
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
    """执行候选代码 + 跑全部测试，返回 {"status", "error_code", "detail"}。

    两种协议（按 payload 字段区分）：
    - MBPP 断言协议：test_imports + test_list（assert 语句字符串）；
    - APPS 函数调用协议：fn_name + cases = [{"args": [...], "expected": ...}]；
    - APPS 标准输入输出协议：stdin_cases = [{"input": "...", "output": "..."}]。
    """
    if "cases" in payload:
        return _run_cases(payload)
    if "stdin_cases" in payload:
        return _run_stdin_cases(payload)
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


# ---------------------------------------------------------------------------
# APPS 函数调用协议（fn_name + cases）：
# 比较规则（写死在这里，判题与回放共用同一实现）：
# - 输出里的 tuple 一律按 list 比较（参考解常返回 tuple）；
# - bool / None 类型严格（True 不能顶替 1）；整数精确；浮点数用
#   math.isclose(rel_tol=1e-6, abs_tol=1e-6)；list 逐元素递归；dict 键值递归；
# - 兼容 APPS 官方「期望值多包了一层 list」的写法：输出等于 expected，
#   或 expected 非空且输出等于 expected[0]，都算通过。
# ---------------------------------------------------------------------------


def _normalize_out(value):
    if isinstance(value, tuple):
        return [_normalize_out(v) for v in value]
    if isinstance(value, list):
        return [_normalize_out(v) for v in value]
    return value


def _deep_eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_deep_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_eq(a[k], b[k]) for k in a)
    return a == b


def _matches(actual, expected):
    actual = _normalize_out(actual)
    expected = _normalize_out(expected)
    if _deep_eq(actual, expected):
        return True
    if isinstance(expected, list) and expected and _deep_eq(actual, expected[0]):
        return True
    return False


def _resolve_entry(ns, fn_name):
    """取入口：顶层同名函数优先；否则 class Solution 的同名方法（实例化调用）。"""
    obj = ns.get(fn_name)
    if callable(obj):
        return obj, None
    cls = ns.get("Solution")
    if isinstance(cls, type):
        method = getattr(cls, fn_name, None)
        if callable(method):
            try:
                inst = cls()
            except Exception as exc:  # noqa: BLE001
                return None, ("exception", f"Solution(): {type(exc).__name__}: {exc}")
            return getattr(inst, fn_name), None
    return None, ("missing_entry", f"entry function {fn_name!r} not defined")


def _int_key_map(d):
    """JSON 只能存字符串键；APPS 官方口径：键全是整数字串的 dict 还原成 int 键。"""
    try:
        return {int(k): v for k, v in d.items()}
    except (ValueError, TypeError, AttributeError):
        return d


def _restore_dict_int(args, expected):
    args2 = [_int_key_map(a) if isinstance(a, dict) else a for a in args]
    if isinstance(expected, dict):
        expected2 = _int_key_map(expected)
    elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
        expected2 = [_int_key_map(expected[0])]
    else:
        expected2 = expected
    return args2, expected2


def _run_cases(payload):
    code = payload["code"]
    fn_name = payload["fn_name"]
    cases = list(payload.get("cases") or [])
    dict_int_keys = bool(payload.get("dict_int_keys"))
    ns = {"__name__": "__candidate__"}
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
    except SyntaxError as exc:
        return {"status": "failed", "error_code": "syntax_error", "detail": str(exc)[:200]}
    except SystemExit as exc:
        return {"status": "failed", "error_code": "exception", "detail": f"SystemExit: {exc}"[:200]}
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "error_code": "exception",
                "detail": f"{type(exc).__name__}: {exc}"[:200]}
    fn, err = _resolve_entry(ns, fn_name)
    if err is not None:
        return {"status": "failed", "error_code": err[0], "detail": err[1][:200]}
    for idx, case in enumerate(cases):
        args = case.get("args") or []
        expected = case.get("expected")
        if dict_int_keys:
            args, expected = _restore_dict_int(args, expected)
        try:
            out = fn(*args)
        except SystemExit as exc:
            return {"status": "failed", "error_code": "exception",
                    "detail": f"case {idx}: SystemExit: {exc}"[:200]}
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error_code": "exception",
                    "detail": f"case {idx}: {type(exc).__name__}: {exc}"[:200]}
        if not _matches(out, expected):
            return {"status": "failed", "error_code": "wrong_answer",
                    "detail": f"case {idx}: got {repr(out)[:90]} expected {repr(expected)[:90]}"[:300]}
    return {"status": "passed", "error_code": None, "detail": None}


# ---------------------------------------------------------------------------
# APPS 标准输入输出协议（stdin_cases）：
# - 每个用例把 input 作为 sys.stdin、以 __name__ == "__main__" 重新执行候选代码，
#   收集 stdout 与 output 比较（双方按空白拆 token：忽略行尾空格与空行差异）；
# - token 不相同但个数相同且都能解析为数字时，按 isclose(1e-6) 比较（浮点输出）；
# - SystemExit(0/None) 视为正常结束；非零退出码记 exception。
# ---------------------------------------------------------------------------


_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")


def _stdout_match(got, expected):
    """stdout 与期望输出比较：token 完全相同直接过；否则只有当「期望 token 不是整数
    字面量」时才允许按浮点容差比较（整数输出必须逐字符精确，例如 1000000 ≠ 1000001）。"""
    a = got.split()
    b = expected.split()
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        if _INT_TOKEN_RE.match(y):
            return False  # 期望是整数 token：必须精确相等
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if not math.isclose(fx, fy, rel_tol=1e-6, abs_tol=1e-6):
            return False
    return True


def _run_stdin_cases(payload):
    code = payload["code"]
    cases = list(payload.get("stdin_cases") or [])
    try:
        code_obj = compile(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return {"status": "failed", "error_code": "syntax_error", "detail": str(exc)[:200]}
    for idx, case in enumerate(cases):
        stdin = io.StringIO(case.get("input", ""))
        stdout = io.StringIO()
        ns = {"__name__": "__main__"}
        old_stdin = sys.stdin
        try:
            sys.stdin = stdin
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                exec(code_obj, ns)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                return {"status": "failed", "error_code": "exception",
                        "detail": f"case {idx}: SystemExit: {exc}"[:200]}
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error_code": "exception",
                    "detail": f"case {idx}: {type(exc).__name__}: {exc}"[:200]}
        finally:
            sys.stdin = old_stdin
        got = stdout.getvalue()
        if not _stdout_match(got, case.get("output", "")):
            return {"status": "failed", "error_code": "wrong_answer",
                    "detail": f"case {idx}: got {repr(got)[:90]} expected {repr(case.get('output', ''))[:90]}"[:300]}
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
    if hasattr(sys, "set_int_max_str_digits"):
        # 有限上限（= 宿主 budget.int_limits.MAX_INT_DIGITS）：已知最大 56,130 位整数，默认 4300 位会 ValueError
        sys.set_int_max_str_digits(200000)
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
