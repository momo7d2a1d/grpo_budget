"""4.0 第一阶段数据脚本离线测试：静态筛选辅助、回放适配、去重与冻结逻辑（不联网不起容器）。"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import finalize_apps_v4 as fin  # noqa: E402
import prepare_apps_v4 as prep  # noqa: E402
import replay_apps_v4 as rep  # noqa: E402


def test_parse_signatures_and_arity():
    sigs = prep.parse_signatures("def f(a, b=0):\n\t\n")
    assert sigs == [("f", ["a", "b=0"])]
    assert prep.call_arity_ok(["a", "b=0"], 1) and prep.call_arity_ok(["a", "b=0"], 2)
    assert not prep.call_arity_ok(["a", "b=0"], 3) and not prep.call_arity_ok(["a", "b=0"], 0)
    # self 被剥掉；*args 任意参数个数都可调用
    assert prep.call_arity_ok(["self", "x"], 1)
    assert prep.call_arity_ok(["a", "*rest"], 5)
    assert not prep.signature_matches([("other", ["a"])], "f", {1})
    assert prep.signature_matches([("f", ["a", "b=0"])], "f", {1, 2})


def test_adapt_arg_modes():
    assert rep._adapt_arg('"abba"', "strip_quotes") == "abba"
    assert rep._adapt_arg("2\n", "strip_quotes") == "2\n"
    assert rep._adapt_arg("abc", "strip_quotes") == "abc"
    assert rep._adapt_arg("2\n", "json_str") == 2
    assert rep._adapt_arg("true", "json_str") is True
    assert rep._adapt_arg("abc", "json_str") == "abc"
    assert rep._adapt_arg('"abba"', "direct") == '"abba"'
    assert rep._adapt_arg(7, "json_str") == 7


def test_build_cases_two_kinds():
    cand_fn = {"kind": "function", "inputs": [['"abba"', 2]], "outputs": [True]}
    assert rep.build_cases(cand_fn, "strip_quotes") == [
        {"args": ["abba", 2], "expected": True}]
    cand_stdin = {"kind": "stdin", "inputs": ["1 2\n"], "outputs": ["3\n"]}
    assert rep.build_cases(cand_stdin, "stdin") == [{"input": "1 2\n", "output": "3\n"}]


def test_norm_text_and_jaccard():
    assert fin.norm_text("Hello,  World!") == "hello world"
    a = fin.tok_set("write a function to add two numbers")
    b = fin.tok_set("write a function to add two numbers together")
    assert fin.jaccard(a, b) > 0.7
    assert fin.jaccard(set(), a) == 0.0


def test_families_cross_split_removes_train_side():
    txt = "write a function that returns the sum of all elements in the given list"
    pools = {
        "apps_train": [
            {"key": "apps_tr-1", "source": "apps", "split": "train", "id": 1,
             "text": txt, "url": "u1", "code": "def f(x): return sum(x)", "fn_name": "f"},
            {"key": "apps_tr-2", "source": "apps", "split": "train", "id": 2,
             "text": "a completely unrelated problem about strings and counts",
             "url": "u2", "code": "def g(s): return len(s)", "fn_name": "g"},
        ],
        "apps_test": [
            {"key": "apps_te-9", "source": "apps", "split": "test", "id": 9,
             "text": txt + " please", "url": "u9",
             "code": "def h(x): return sum(x)", "fn_name": "h"},
        ],
        "mbpp": [],
        "lcb": [],
    }
    families, removals = fin.build_duplicate_families(pools)
    assert 1 in removals and 2 not in removals
    assert removals[1]["reason"] == "cross_split_near_duplicate"
    assert len(families) == 1
    members = {m["key"] for m in families[0]["members"]}
    assert members == {"apps_tr-1", "apps_te-9"}


def test_families_within_train_no_removal():
    txt = "write a function that returns the maximum value in a list of integers"
    pools = {
        "apps_train": [
            {"key": "apps_tr-1", "source": "apps", "split": "train", "id": 1, "text": txt,
             "url": "u1", "code": "def f(x): return max(x)", "fn_name": "f"},
            {"key": "apps_tr-2", "source": "apps", "split": "train", "id": 2, "text": txt + " fast",
             "url": "u2", "code": "def g(x): return max(x)", "fn_name": "g"},
        ],
        "apps_test": [], "mbpp": [], "lcb": [],
    }
    families, removals = fin.build_duplicate_families(pools)
    assert removals == {}
    assert len(families) == 1 and families[0]["pools"] == ["apps_train"]


def test_dict_int_mode_adapts_strings_host_side_and_flags_runner():
    # dict 整数键在容器内还原（JSON 只能存字符串键），宿主侧只做字符串引号解码
    cand = {"kind": "function", "inputs": [[{"1": "Arsenal"}, '"abba"']],
            "outputs": [{"1": "Arsenal"}]}
    cases = rep.build_cases(cand, "strip_quotes_dict_int")
    assert cases == [{"args": [{"1": "Arsenal"}, "abba"], "expected": {"1": "Arsenal"}}]
    # 普通模式不做引号之外的改动
    assert rep.build_cases({"kind": "function", "inputs": [["2\n"]], "outputs": [[1]]},
                           "strip_quotes") == [{"args": ["2\n"], "expected": [1]}]
