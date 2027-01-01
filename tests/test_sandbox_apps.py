"""APPS 函数调用协议（sandbox_runner 的 cases 分支）离线测试：不起 Docker。"""

from __future__ import annotations

from budget.sandbox_runner import run_case


def _run(code, fn_name, cases):
    return run_case({"code": code, "fn_name": fn_name, "cases": cases})


def test_simple_function_passes():
    res = _run("def add(a, b):\n    return a + b\n", "add",
               [{"args": [1, 2], "expected": 3}, {"args": [0, 0], "expected": 0}])
    assert res["status"] == "passed"


def test_class_solution_method_supported():
    code = "class Solution:\n    def twoSum(self, nums, target):\n        return [0, 1]\n"
    res = _run(code, "twoSum", [{"args": [[2, 7], 9], "expected": [0, 1]}])
    assert res["status"] == "passed"


def test_missing_entry_and_syntax_error():
    res = _run("def other(): return 1\n", "add", [{"args": [1], "expected": 1}])
    assert res == {"status": "failed", "error_code": "missing_entry", "detail": res["detail"]}
    res = _run("def add(a:\n", "add", [{"args": [1], "expected": 1}])
    assert res["status"] == "failed" and res["error_code"] == "syntax_error"


def test_call_exception_marked_exception_with_case_index():
    res = _run("def f(x):\n    return 1 / x\n", "f",
               [{"args": [1], "expected": 1}, {"args": [0], "expected": 0}])
    assert res["status"] == "failed" and res["error_code"] == "exception"
    assert res["detail"].startswith("case 1:")


def test_wrong_answer_bool_is_not_int():
    # 类型严格：返回 1 不能顶替 True
    res = _run("def f():\n    return 1\n", "f", [{"args": [], "expected": True}])
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"
    # 但 True == True 通过
    res = _run("def f():\n    return True\n", "f", [{"args": [], "expected": True}])
    assert res["status"] == "passed"


def test_float_tolerance_and_tuple_as_list():
    res = _run("def f(x):\n    return (x / 3.0,)\n", "f",
               [{"args": [1], "expected": [[0.3333333333]]}])
    assert res["status"] == "passed", res
    res = _run("def f():\n    return 0.1 + 0.2\n", "f", [{"args": [], "expected": 0.3}])
    assert res["status"] == "passed"


def test_expected_wrapped_in_single_element_list_also_matches():
    # APPS 官方口径：expected 多包一层 list 时比较 expected[0]
    res = _run("def f(s):\n    return s.upper()\n", "f", [{"args": ["a"], "expected": ["A"]}])
    assert res["status"] == "passed"
    # 未包裹的原样比较也通过
    res = _run("def f(s):\n    return s.upper()\n", "f", [{"args": ["a"], "expected": "A"}])
    assert res["status"] == "passed"


def test_none_and_nested_structures():
    code = "def f(x):\n    return {'a': [1, 2], 'b': None} if x else None\n"
    res = _run(code, "f", [
        {"args": [1], "expected": {"a": [1, 2], "b": None}},
        {"args": [0], "expected": None},
    ])
    assert res["status"] == "passed"
    res = _run(code, "f", [{"args": [1], "expected": {"a": [1, 2], "b": 0}}])
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"


# ---------------------------------------------------------------------------
# 标准输入输出协议（stdin_cases）
# ---------------------------------------------------------------------------

def _run_stdin(code, cases):
    return run_case({"code": code, "stdin_cases": cases})


def test_stdin_echo_tokens_ignore_trailing_spaces_and_blank_lines():
    code = "a, b = map(int, input().split())\nprint(a + b)\nprint('')\n"
    res = _run_stdin(code, [{"input": "1 2\n", "output": "3  \n\n"},
                            {"input": "10 20\n", "output": "30\n"}])
    assert res["status"] == "passed", res


def test_stdin_main_guard_executes():
    code = "def main():\n    import sys\n    print(sys.stdin.read().strip()[::-1])\n\nif __name__ == '__main__':\n    main()\n"
    res = _run_stdin(code, [{"input": "abc\n", "output": "cba"}])
    assert res["status"] == "passed", res


def test_stdin_float_tolerance_and_wrong_answer():
    code = "n = int(input())\nprint(n / 3)\n"
    res = _run_stdin(code, [{"input": "1\n", "output": "0.3333333333"}])
    assert res["status"] == "passed", res
    res = _run_stdin(code, [{"input": "1\n", "output": "0.5"}])
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"


def test_stdin_exception_and_syntax_error_and_sys_exit():
    res = _run_stdin("raise ValueError('x')\n", [{"input": "", "output": ""}])
    assert res["status"] == "failed" and res["error_code"] == "exception"
    assert res["detail"].startswith("case 0:")
    res = _run_stdin("def f(:\n", [{"input": "", "output": ""}])
    assert res["error_code"] == "syntax_error"
    res = _run_stdin("import sys\nprint('ok')\nsys.exit(0)\n", [{"input": "", "output": "ok"}])
    assert res["status"] == "passed"
    res = _run_stdin("import sys\nsys.exit(3)\n", [{"input": "", "output": ""}])
    assert res["status"] == "failed" and res["error_code"] == "exception"


def test_stdin_each_case_reruns_code_with_fresh_state():
    code = "x = input().strip()\nprint(x)\n"
    res = _run_stdin(code, [{"input": "a\n", "output": "a"}, {"input": "b\n", "output": "b"}])
    assert res["status"] == "passed", res


def test_dict_int_keys_flag_restores_int_keys_in_container():
    code = "def f(d):\n    return {int(k) + 1: v for k, v in d.items()}\n"
    cases = [{"args": [{"1": "a"}], "expected": {"2": "a"}}]
    res = run_case({"code": code, "fn_name": "f", "cases": cases, "dict_int_keys": False})
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"
    res = run_case({"code": code, "fn_name": "f", "cases": cases, "dict_int_keys": True})
    assert res["status"] == "passed", res


def test_stdin_integer_output_requires_exact_match_float_still_tolerant():
    # 复核修复：期望输出是整数时不能按浮点容差蒙混过关
    res = _run_stdin("print(1000001)\n", [{"input": "", "output": "1000000"}])
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"
    res = _run_stdin("print(1000000)\n", [{"input": "", "output": "1000000"}])
    assert res["status"] == "passed"
    # 期望整数、实际打印小数形式 → 不算通过
    res = _run_stdin("print('5.0')\n", [{"input": "", "output": "5"}])
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"
    # 期望是浮点字面量时仍保留容差
    res = _run_stdin("print(0.3333333333)\n", [{"input": "", "output": "0.3333333"}])
    assert res["status"] == "passed"
    res = _run_stdin("print(0.3333333333)\n", [{"input": "", "output": "0.25"}])
    assert res["status"] == "failed" and res["error_code"] == "wrong_answer"
