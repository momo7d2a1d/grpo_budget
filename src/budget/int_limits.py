"""APPS 4.0 大整数位数上限（有限值，不关闭保护）。

已知输入里最大的整数是 56,130 位（冻结测试 train 的期望输出；apps-tr-3028 是
9,131 位），Python 默认 4,300 位会直接 ValueError。这里统一用有限上限
200,000 位：容得下全部已知输入，同时保留超大整数转换的 DoS 保护。
"""

from __future__ import annotations

import sys

MAX_INT_DIGITS = 200_000


def limit_int_digits(limit: int = MAX_INT_DIGITS) -> int:
    """把当前进程的 int↔str 位数上限设为有限值（Python 3.11+ 才有该接口）。"""
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(int(limit))
    return int(limit)
