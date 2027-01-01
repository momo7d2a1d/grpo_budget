"""4.0 预备工作一键核对（复核修订版）：只读检查 data/apps 冻结产物与 manifest 是否自洽。

用法（仓库根目录）：
    PYTHONPATH=src .venv/Scripts/python.exe scripts/verify_v4_stage1.py

任何一项不符直接 AssertionError；全部通过打印 PASS 汇总。
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPS = ROOT / "data" / "apps"


def jl(path: Path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def distinct_expected(test_rec: dict) -> int:
    vals = set()
    for c in test_rec["cases"]:
        v = c["expected"] if "expected" in c else c["output"]
        vals.add(json.dumps(v, sort_keys=True, ensure_ascii=False))
    return len(vals)


def main() -> int:
    checks = []

    def ok(name, cond):
        assert cond, f"检查失败：{name}"
        checks.append(name)

    manifest = json.loads((APPS / "manifest.json").read_text(encoding="utf-8"))
    raw = json.loads((APPS / "raw_manifest.json").read_text(encoding="utf-8"))
    static = json.loads((APPS / "static_report.json").read_text(encoding="utf-8"))
    replay = json.loads((APPS / "replay_report.json").read_text(encoding="utf-8"))
    splits = json.loads((APPS / "splits.json").read_text(encoding="utf-8"))
    fam = json.loads((APPS / "duplicate_families.json").read_text(encoding="utf-8"))
    plan = json.loads((APPS / "stage2_plan.json").read_text(encoding="utf-8"))

    # 1) 原始数据哈希固定
    ok("raw_manifest 哈希与固定值一致", all(v["sha256_matches_pin"] for v in raw["raw_files"].values()))
    ok("raw_manifest 含 train/test 两个文件", set(raw["raw_files"]) == {"train", "test"})

    # 2) 静态筛选步骤与清单一致
    ok("train 静态筛选 2639→1923", static["splits"]["train"]["steps"]["introductory"] == 2639
       and static["splits"]["train"]["steps"]["function_s4_final"] == 1923)
    ok("test 静态筛选 function7 + stdin617",
       static["splits"]["test"]["steps"]["function_s4_final"] == 7
       and static["splits"]["test"]["steps"]["stdin_s4_final"] == 617)

    # 3) 回放计数与清单一致
    ok("train 回放 accepted 1915 / rejected 8",
       replay["train"]["by_status"]["accepted"] == 1915 and replay["train"]["by_status"]["rejected"] == 8)
    ok("test 回放 accepted 553 / rejected 71",
       replay["test"]["by_status"]["accepted"] == 553 and replay["test"]["by_status"]["rejected"] == 71)
    ok("train 回放模式含 dict_int 7 题",
       replay["train"]["accepted_by_mode"].get("strip_quotes_dict_int") == 7)
    ok("manifest 回放数字与 replay_report 一致",
       manifest["replay"]["train"]["accepted"] == 1915 and manifest["replay"]["test"]["accepted"] == 553)

    # 4) 逐题排除表（静态 1092 + 回放 79 + 质量隔离 16 = 1187）
    ex = list(csv.DictReader(open(APPS / "exclusions.csv", encoding="utf-8")))
    ok("排除表共 1187 条", len(ex) == manifest["exclusions"]["total"] == 1187)
    ok("排除表 by_stage 与 manifest 一致",
       dict(Counter(r["stage"] for r in ex)) == manifest["exclusions"]["by_stage"])
    ok("排除表 by_reason 与 manifest 一致",
       dict(Counter(r["reason"] for r in ex)) == manifest["exclusions"]["by_reason"])
    ok("静态排除 1092 = 1090 + 1 + 1",
       manifest["exclusions"]["by_stage"].get("static_S2") == 1090
       and manifest["exclusions"]["by_stage"].get("static_S3") == 1
       and manifest["exclusions"]["by_stage"].get("static_S4") == 1)
    ok("回放排除 = train8 + test71 = 79", sum(1 for r in ex if r["stage"] == "replay") == 79)
    ok("质量隔离 16 题全部是恒定期望输出",
       manifest["exclusions"]["by_reason"].get("constant_expected_outputs") == 16
       and sum(1 for r in ex if r["reason"] == "constant_expected_outputs") == 16)

    # 5) 冻结题面/测试文件
    expect_n = {"train": 1200, "validation": 175, "test": 400, "test_func": 150}
    allowed_prompt_keys = {"task_id", "apps_id", "kind", "prompt", "signature"}
    for sp, n in expect_n.items():
        prompts = jl(APPS / "prompts" / f"{sp}.jsonl")
        tests = jl(APPS / "tests" / f"{sp}.jsonl")
        ok(f"{sp} prompts 条数 {n}", len(prompts) == n)
        ok(f"{sp} tests 条数 {n}", len(tests) == n)
        ok(f"{sp} prompts/tests 题号一一对应",
           [p["task_id"] for p in prompts] == [t["task_id"] for t in tests])
        ok(f"{sp} prompts 字段白名单（无答案/测试泄漏）",
           all(set(p) == allowed_prompt_keys for p in prompts))
        ok(f"{sp} tests_version 一致（{manifest['tests_version']}）",
           {t["tests_version"] for t in tests} == {manifest["tests_version"]})
        for t in tests:
            if t["kind"] == "function":
                assert t["fn_name"] and t["cases"] and "args" in t["cases"][0] and "expected" in t["cases"][0]
            else:
                assert t["kind"] == "stdin" and t["cases"] and "input" in t["cases"][0] and "output" in t["cases"][0]
        ok(f"{sp} 测试记录结构合法", True)
        ok(f"{sp} 无恒定期望输出题（期望值去重 >1）", all(distinct_expected(t) > 1 for t in tests))
        for rel in (f"prompts/{sp}.jsonl", f"tests/{sp}.jsonl"):
            info = manifest["files"][rel]
            p = APPS / rel
            ok(f"{rel} sha256/字节数与 manifest 一致",
               sha256_file(p) == info["sha256"] and p.stat().st_size == info["bytes"])
    lcb_p = jl(APPS / "prompts" / "lcb.jsonl")
    ok("LCB prompts 175 条", len(lcb_p) == 175)
    ok("LCB prompts 无 cases/solutions 字段",
       all("cases" not in p and "solutions" not in p for p in lcb_p))
    ok("LCB prompts 哈希与 manifest 一致",
       sha256_file(APPS / "prompts" / "lcb.jsonl") == manifest["files"]["prompts/lcb.jsonl"]["sha256"])

    # 6) 划分题号集合
    for key, n in (("train", 1200), ("validation", 175), ("test", 400), ("test_func", 150), ("lcb", 175)):
        ok(f"splits.{key} 长度 {n}", len(splits[key]) == n)
    s_tr, s_va, s_te = set(splits["train"]), set(splits["validation"]), set(splits["test"])
    s_tf = set(splits["test_func"])
    for a, b, name in ((s_tr, s_va, "train/validation"), (s_tr, s_te, "train/test"),
                       (s_va, s_te, "validation/test"), (s_tr, s_tf, "train/test_func"),
                       (s_va, s_tf, "validation/test_func"), (s_te, s_tf, "test/test_func")):
        ok(f"{name} 不相交", not (a & b))
    reserve = {f"apps-rs-{i}" for i in splits["reserve_apps_ids"]}
    ok("reserve 374 且与 train/validation/test_func 不相交",
       len(reserve) == 374 and not (reserve & s_tr) and not (reserve & s_va) and not (reserve & s_tf))
    ok("splits.test 与 prompts/test.jsonl 一致",
       s_te == {p["task_id"] for p in jl(APPS / "prompts" / "test.jsonl")})
    ok("splits.test_func 与 prompts/test_func.jsonl 一致",
       s_tf == {p["task_id"] for p in jl(APPS / "prompts" / "test_func.jsonl")})

    # 7) 题族：36 族全在单池、apps_train 的题族不跨 train/validation/reserve/test_func
    fams = fam["families"]
    ok("题族 36 个", len(fams) == manifest["dedup"]["families"] == 36)
    ok("所有题族都只在单一池内（无跨池）", all(len(f["pools"]) == 1 for f in fams))
    reserve_num = set(splits["reserve_apps_ids"])
    for f in fams:
        train_members = [m for m in f["members"] if m["pool"] == "apps_train"]
        if not train_members:
            continue
        locs = set()
        for m in train_members:
            if f"apps-tr-{m['id']}" in s_tr:
                locs.add("train")
            elif f"apps-va-{m['id']}" in s_va:
                locs.add("validation")
            elif f"apps-tf-{m['id']}" in s_tf:
                locs.add("test_func")
            elif m["id"] in reserve_num:
                locs.add("reserve")
        ok(f"题族 {f['family_id']} 不跨划分", len(locs) <= 1)

    # 8) 第二阶段抽样计划：subset24 ⊂ subset120 ⊂ train；无恒定输出题
    ok("stage2 subset24=24, subset120=120",
       len(plan["subset24"]) == 24 and len(plan["subset120"]) == 120)
    ok("subset24 ⊂ subset120", set(plan["subset24"]) <= set(plan["subset120"]))
    ok("subset120 ⊂ train 划分", set(plan["subset120"]) <= s_tr)
    ok("分层每层 8/40",
       Counter(plan["strata"][t] for t in plan["subset24"]) == {"short": 8, "medium": 8, "long": 8}
       and Counter(plan["strata"][t] for t in plan["subset120"]) == {"short": 40, "medium": 40, "long": 40})
    digest = hashlib.sha256(json.dumps([plan["subset24"], plan["subset120"]]).encode()).hexdigest()
    ok("plan_sha256 可复算", digest == plan["plan_sha256"])
    train_tests = {t["task_id"]: t for t in jl(APPS / "tests" / "train.jsonl")}
    ok("subset120 不含恒定期望输出题", all(distinct_expected(train_tests[t]) > 1 for t in plan["subset120"]))
    ok("apps-tr-3027 已不在 train 与 plan",
       "apps-tr-3027" not in s_tr and "apps-tr-3027" not in set(plan["subset120"]))

    # 9) 50 题抽查记录（带逐题判断依据）
    spot = jl(APPS / "spot_check_50.jsonl")
    ok("抽查 50 条且全部 pass", len(spot) == 50 and all(r["verdict"] == "pass" for r in spot))
    ok("抽查 50 题都属于 train 划分", {r["task_id"] for r in spot} <= s_tr)
    ok("抽查分层 16/17/17",
       Counter(r["stratum"] for r in spot) == {"short": 16, "medium": 17, "long": 17})
    ok("抽查每条带逐题证据字段且通过",
       all(r["review_checks"]["signature_matches_entry"] and r["review_checks"]["first_case_parses"]
           and r["review_checks"]["distinct_expected"] > 1 and r["review_checks"]["n_cases"] >= 3
           for r in spot))

    print(f"V4 STAGE1 VERIFY PASSED：{len(checks)} 项检查全部通过")
    print("  划分：train 1200 / validation 175 / reserve 374 / test 400 / test_func 150 / lcb 175")
    print("  回放：train 1915/1923、test 553/624；排除表 1187 条（静态 1092 + 回放 79 + 质量隔离 16）；"
          "题族 36 个（无跨池）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
