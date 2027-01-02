"""4.0 第三/四阶段离线分析：评测结果汇总 + 按题族配对 bootstrap。

读取 runs/v4_stage3_evals/<split>-<run>/results.jsonl（base 或 s{seed}-{arm}），
输出每个 split 的各 run 成绩、逐种子差值、修好/退步题数、按题族有放回重采样的
95% 区间（每次保留三个种子的对应结果，对种子平均）。不依赖 GPU，不联网。

用法：python scripts/analyze_v4_stage3.py [--out docs/v4_stage3_analysis.json]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO / "runs" / "v4_stage3_evals"
APPS = REPO / "data" / "apps"
SEEDS = (17, 29, 43)
ARMS = ("A", "B", "C")
SPLITS = ("validation", "test", "test_func", "lcb")
SPLIT_PREFIX = {"validation": "apps-va-", "test": "apps-te-", "test_func": "apps-tf-"}
BOOT_SEED = 20261231
BOOT_ROUNDS = 50000


def load_split_tasks(split: str) -> list[str]:
    path = APPS / "prompts" / f"{split}.jsonl"
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(str(json.loads(line)["task_id"]))
    return out


def load_family_map(split: str, task_ids: list[str]) -> dict[str, str]:
    """task_id -> 题族 id（同一题族一起重采样）；不属于任何近似族的题单独成族。"""
    fam_path = APPS / "duplicate_families.json"
    fam_map: dict[str, str] = {}
    if split in SPLIT_PREFIX:
        prefix = SPLIT_PREFIX[split]
        by_apps_id = {t[len(prefix):]: t for t in task_ids if t.startswith(prefix)}
        if fam_path.is_file():
            for fam in json.loads(fam_path.read_text(encoding="utf-8"))["families"]:
                pool = "apps_test" if split == "test" else "apps_train"
                if fam["pools"] != [pool]:
                    continue
                for m in fam["members"]:
                    aid = str(m["id"])
                    if aid in by_apps_id:
                        fam_map[by_apps_id[aid]] = fam["family_id"]
    # 其余（含 LCB 或题族外的题）按单题成族
    for t in task_ids:
        fam_map.setdefault(t, f"single:{t}")
    return fam_map


def load_results(split: str, run: str) -> dict[str, int] | None:
    path = EVAL_DIR / f"{split}-{run}" / "results.jsonl"
    if not path.is_file():
        return None
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["task_id"])] = 1 if r["status"] == "passed" else 0
    return out


def bootstrap_family_ci(diff_by_family: dict[str, dict[int, float]], n_fam: int,
                        rounds: int = BOOT_ROUNDS, seed: int = BOOT_SEED):
    """diff_by_family[family][seed] = 该族内按种子的平均题差；重采样题族后对种子再平均。"""
    fams = sorted(diff_by_family)
    if not fams:
        return None
    import numpy as np

    # 每族先对三个种子取平均（题族内长度不同，用族内平均题差；最后对抽到的族取平均）
    vals = np.array([np.mean([diff_by_family[f][s] for s in SEEDS]) for f in fams], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fams), size=(rounds, len(fams)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(means.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def analyze_split(split: str) -> dict | None:
    task_ids = load_split_tasks(split)
    fam_map = load_family_map(split, task_ids)
    results = {run: load_results(split, run) for run in
               ["base"] + [f"s{s}-{a}" for s in SEEDS for a in ARMS]}
    if results["base"] is None:
        return None
    present = {k: v for k, v in results.items() if v is not None}
    n = len(task_ids)
    per_run = {}
    for run, res in present.items():
        passed = sum(res.get(t, 0) for t in task_ids)
        per_run[run] = {"passed": passed, "n": n, "pass_rate": round(passed / n, 4)}
    # 差值比较：每个 (runA, runB) 表示 A - B
    comparisons = {}
    pairs = [("C", "A"), ("B", "A"), ("C", "B"), ("A", "base"), ("B", "base"), ("C", "base")]
    for hi_name, lo_name in pairs:
        hi_runs = [f"s{s}-{hi_name}" for s in SEEDS] if hi_name != "base" else ["base"]
        lo_runs = [f"s{s}-{lo_name}" for s in SEEDS] if lo_name != "base" else ["base"]
        # 逐种子配对（base 对每个种子重复使用同一份基座成绩）
        seed_diffs = {}
        ok = True
        for s in SEEDS:
            hi = present.get(f"s{s}-{hi_name}") if hi_name != "base" else present.get("base")
            lo = present.get(f"s{s}-{lo_name}") if lo_name != "base" else present.get("base")
            if hi is None or lo is None:
                ok = False
                break
            d = sum(hi.get(t, 0) - lo.get(t, 0) for t in task_ids)
            seed_diffs[s] = {"diff_questions": d, "diff_pp": round(100.0 * d / n, 2),
                             "repaired": sum(1 for t in task_ids if hi.get(t, 0) and not lo.get(t, 0)),
                             "regressed": sum(1 for t in task_ids if lo.get(t, 0) and not hi.get(t, 0))}
        if not ok:
            continue
        # 按题族 bootstrap
        by_fam: dict[str, dict[int, float]] = defaultdict(dict)
        for s in SEEDS:
            hi = present.get(f"s{s}-{hi_name}") if hi_name != "base" else present.get("base")
            lo = present.get(f"s{s}-{lo_name}") if lo_name != "base" else present.get("base")
            fam_vals: dict[str, list[int]] = defaultdict(list)
            for t in task_ids:
                fam_vals[fam_map[t]].append(hi.get(t, 0) - lo.get(t, 0))
            for f, v in fam_vals.items():
                by_fam[f][s] = sum(v) / len(v)
        ci = bootstrap_family_ci(by_fam, len(by_fam))
        diffs = [seed_diffs[s]["diff_questions"] for s in SEEDS]
        comparisons[f"{hi_name}-{lo_name}"] = {
            "per_seed": seed_diffs,
            "mean_diff_questions": round(sum(diffs) / len(diffs), 4),
            "mean_diff_pp": round(100.0 * sum(diffs) / len(diffs) / n, 3),
            "range_questions": [min(diffs), max(diffs)],
            "all_same_sign": all(d > 0 for d in diffs) or all(d < 0 for d in diffs),
            "bootstrap_by_family": ci,
        }
    out = {"split": split, "n": n, "runs": per_run, "comparisons": comparisons,
           "missing_runs": [k for k, v in results.items() if v is None]}
    if split == "lcb":
        # 跨库报告要求：按来源平台与难度分项
        meta = {}
        for line in (APPS / "prompts" / "lcb.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                meta[str(rec["task_id"])] = {"platform": rec.get("platform"),
                                             "difficulty": rec.get("difficulty")}
        for field in ("platform", "difficulty"):
            table = {}
            for run, res in present.items():
                groups = defaultdict(lambda: [0, 0])
                for t in task_ids:
                    key = meta.get(t, {}).get(field)
                    if key is None:
                        continue
                    g = groups[key]
                    g[0] += res.get(t, 0)
                    g[1] += 1
                table[run] = {k: {"passed": v[0], "n": v[1],
                                  "pass_rate": round(v[0] / v[1], 4) if v[1] else None}
                              for k, v in sorted(groups.items())}
            out[f"breakdown_by_{field}"] = table
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs" / "v4_stage3_analysis.json"))
    args = ap.parse_args()
    out = {"generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "bootstrap": {"seed": BOOT_SEED, "rounds": BOOT_ROUNDS, "unit": "题族(近似题族，其余单题成族)，保留三个种子对应结果后对种子平均"},
           "splits": {}}
    for split in SPLITS:
        res = analyze_split(split)
        if res is not None:
            out["splits"][split] = res
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 打印简表
    for split, res in out["splits"].items():
        print(f"== {split} n={res['n']} missing={res['missing_runs']}")
        for run in ["base"] + [f"s{s}-{a}" for s in SEEDS for a in ARMS]:
            if run in res["runs"]:
                r = res["runs"][run]
                print(f"  {run:8s} {r['passed']:3d}/{r['n']} = {r['pass_rate']*100:.1f}%")
        for k, v in res["comparisons"].items():
            ci = v["bootstrap_by_family"]["ci95"]
            print(f"  {k:8s} mean {v['mean_diff_questions']:+.2f} 题 ({v['mean_diff_pp']:+.2f}pp) "
                  f"seeds {v['range_questions']} same_sign={v['all_same_sign']} CI95 [{ci[0]:+.3f},{ci[1]:+.3f}]")
    print("wrote", args.out)


if __name__ == "__main__":
    raise SystemExit(main())
