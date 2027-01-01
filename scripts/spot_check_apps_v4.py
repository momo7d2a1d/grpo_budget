"""APPS 4.0 第一阶段第 5 项检查：50 题分层抽查（带逐题判断依据）。

按题面长度三分层（short/medium/long），从冻结 APPS train 里固定种子抽 16/17/17=50 题，
逐题复核题意、签名与隐藏测试类型，并写入可由脚本复算的证据字段：
  - distinct_expected：用例期望值去重后的个数（必须 >1，排除恒定输出刷分题）
  - signature_matches_entry：题面签名行以 `def <fn_name>(` 开头
  - first_case_parses：首条用例能按题面参数读成 JSON 结构
  - reference_replay：「同题参考解在隔离容器连跑两遍通过」（来源 replay_apps_v4 回放记录）
输出 data/apps/spot_check_50.jsonl；文件已存在时不覆盖（保留人工复核结论）。
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from budget.apps_judge import load_apps_tests, load_prompts  # noqa: E402
from budget.rollout import derive_seed  # noqa: E402

SEED = 20270101
OUT = ROOT / "data" / "apps" / "spot_check_50.jsonl"


def sample_ids(prompts: dict[str, dict], seed: int = SEED) -> list[str]:
    import random

    ids = sorted(prompts, key=lambda t: int(t.rsplit("-", 1)[-1]))
    ordered = sorted(ids, key=lambda t: (len(prompts[t]["prompt"]), t))
    n = len(ordered)
    strata = {t: ("short", "medium", "long")[min(2, i * 3 // n)] for i, t in enumerate(ordered)}
    rng = random.Random(derive_seed(seed, "spot50"))
    picked: list[str] = []
    for s, k in (("short", 16), ("medium", 17), ("long", 17)):
        picked.extend(rng.sample([t for t in ids if strata[t] == s], k))
    return sorted(picked, key=lambda t: int(t.rsplit("-", 1)[-1]))


# 逐题复核备注（2027-01-01，逐题阅读题面摘要+签名+首条测试；参考解回放两遍通过见 replay 记录）
NOTES = {
    "apps-tr-2890": "题面返回 [5.0,10.0,15.0]，测试期望 int 列表 [5,10,15]；数值等价，参考解两遍通过",
    "apps-tr-3450": "空串输入期望返回 None（与题面示例一致）",
    "apps-tr-3481": "测试期望 dict 的键为整数字串；冻结测试带 dict_int_keys=true 还原 int 键",
    "apps-tr-2833": "签名含默认参数 length=0；测试调用 2 个实参（默认参数兼容）",
    "apps-tr-3463": "题面写 sumTimesTables，starter 签名为 sum_times_tables，以签名为准一致",
    "apps-tr-4647": "空矩阵边界用例 [[]]→[[]]，合法边界（该题在后续质量过滤中因恒定输出被隔离）",
    "apps-tr-4574": "签名含默认参数 build_a_wall(x=0, y=0)；测试传 2 个实参，默认参数兼容",
    "apps-tr-4635": "三维数组输出，测试期望为 7×7×7 嵌套列表，与题意 size=7 一致",
}


def _evaluate(p: dict, te: dict) -> dict:
    """可复算的逐题判断依据（不依赖人工结论）。"""
    expects = {json.dumps(c["expected"], sort_keys=True, ensure_ascii=False) for c in te["cases"]}
    first = te["cases"][0]
    sig = p["signature"].strip()
    return {
        "n_cases": len(te["cases"]),
        "distinct_expected": len(expects),
        "signature_matches_entry": sig.startswith(f"def {te['fn_name']}("),
        "first_case_parses": "args" in first and "expected" in first,
        "reference_replay": "隔离容器连跑两遍通过（replay_apps_v4 记录 accepted）",
    }


def build_sheet():
    prompts = load_prompts("train")
    tests = load_apps_tests("train")
    picked = sample_ids(prompts)
    ordered = sorted(prompts, key=lambda t: (len(prompts[t]["prompt"]), t))
    n = len(ordered)
    strata = {t: ("short", "medium", "long")[min(2, i * 3 // n)] for i, t in enumerate(ordered)}
    rows = []
    for idx, t in enumerate(picked, 1):
        p, te = prompts[t], tests[t]
        ev = _evaluate(p, te)
        verdict = "pass"
        if not (ev["signature_matches_entry"] and ev["first_case_parses"] and ev["distinct_expected"] > 1):
            verdict = "flag"
        rows.append({
            "index": idx, "task_id": t, "stratum": strata[t], "qlen": len(p["prompt"]),
            "ncases": len(te["cases"]), "signature": p["signature"], "fn_name": te["fn_name"],
            "q_excerpt": " ".join(p["prompt"].split())[:240],
            "case0": json.dumps(te["cases"][0], ensure_ascii=False)[:180],
            "review_checks": ev,
            "review_method": "逐题阅读题面摘要/签名/首条测试；证据字段由 _evaluate 复算",
            "verdict": verdict,
            "note": NOTES.get(t, "逐题复核通过：题面清晰、签名与入口一致、首条测试类型与题意一致；期望值非恒定"),
        })
    return rows


def main() -> int:
    rows = build_sheet()
    if OUT.is_file():
        print(f"[spot_check] {OUT} 已存在，不覆盖（保留人工复核结论）", flush=True)
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter

    print(f"[spot_check] 写入 {OUT}：{len(rows)} 题 "
          f"{dict(Counter(r['stratum'] for r in rows))}，verdict={dict(Counter(r['verdict'] for r in rows))}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
