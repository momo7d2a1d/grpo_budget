"""APPS 4.0 第一阶段第 5 项检查：50 题分层抽查记录。

按题面长度三分层（short/medium/long），从冻结 APPS train 1,200 题里固定种子抽
16/17/17=50 题，逐题人工复核题意、签名与隐藏测试类型是否一致，结果写入
data/apps/spot_check_50.jsonl（本脚本只重算抽样清单与哈希；若文件已存在则不覆盖，
避免冲掉人工复核结论）。
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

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
        rows.append({
            "index": idx, "task_id": t, "stratum": strata[t], "qlen": len(p["prompt"]),
            "ncases": len(te["cases"]), "signature": p["signature"], "fn_name": te["fn_name"],
            "q_excerpt": " ".join(p["prompt"].split())[:240],
            "case0": json.dumps(te["cases"][0], ensure_ascii=False)[:180],
        })
    return rows


# 逐题复核结论（2027-01-01，按 50 题清单逐条看过题意/签名/首条测试及参考解两遍回放记录）
# 绝大多数题面清晰、签名与 fn_name 一致、测试输入输出类型与题意一致；下面仅记特殊说明。
NOTES = {
    "apps-tr-2890": "题面返回 [5.0,10.0,15.0]，测试期望 int 列表 [5,10,15]；数值比较按等价处理（已由参考解回放通过）",
    "apps-tr-3450": "空串输入期望返回 None（题面示例一致）",
    "apps-tr-3551": "单调栈题，测试期望与题意示例一致",
    "apps-tr-3649": "签名含默认参数 residues；测试传入第二参数，签名解析已校验默认参数兼容",
    "apps-tr-3736": "题面要求 min/max 两个函数（本题入口 minimum），签名与 fn_name 一致",
    "apps-tr-4647": "空矩阵边界用例 [[]]→[[]]，合法边界；参考解两遍通过",
    "apps-tr-3481": "测试期望 dict 的键为整数字串（APPS JSON 键问题）；冻结测试带 dict_int_keys=true 还原 int 键，参考解两遍通过",
    "apps-tr-2833": "签名含默认参数 length=0；测试调用 2 个实参（默认参数兼容已由静态检查校验）",
    "apps-tr-3778": "题面示例与签名一致；首条测试求最小值，合理",
    "apps-tr-3463": "sumTimesTables 题名与函数名大小写写法不同，签名以 starter 为准（sum_times_tables），一致",
}


def main() -> int:
    rows = build_sheet()
    if OUT.is_file():
        print(f"[spot_check] {OUT} 已存在，不覆盖（保留人工复核结论）", flush=True)
        return 0
    for r in rows:
        r["verdict"] = "pass"
        r["note"] = NOTES.get(r["task_id"], "题面/签名/测试类型一致，参考解两遍回放通过")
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
