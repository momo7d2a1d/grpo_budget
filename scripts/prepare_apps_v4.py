"""APPS 4.0 第一阶段：原始文件登记 + 静态筛选 + 候选导出。

只做静态检查，不运行任何题目的代码（运行复核在 replay_apps_v4.py 里用隔离容器做）。

两类题（APPS 的 input_output 天然分成两种协议）：
- function：带 fn_name 的函数调用题（训练候选来自这一类）；
- stdin：标准输入输出题（APPS 官方测试集入门级 99% 是这一类，需 stdin 适配器）。

静态筛选口径（逐层叠加，逐题记录排除原因）：
  S1 入门级：difficulty == "introductory"
  S2 function：input_output 可解析且 fn_name 非空；solutions 非空；inputs/outputs 等长 >=3
     stdin：input_output 可解析且无 fn_name；solutions 非空；inputs/outputs 等长 >=3
  S3 至少 3 组不同输入，同一输入的期望输出一致（按规范化 JSON 去重输入）
  S4 function：fn_name 是合法标识符；starter_code 定义了同名入口且参数个数与默认值
       允许全部测试调用；至少一份参考解定义了同名入口
     stdin：至少一份参考解语法可解析（ast.parse 通过）
"""

from __future__ import annotations

import sys
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import argparse
import ast
import datetime as _dt
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "apps"
DEFAULT_WORK = REPO_ROOT.parent / "_scratch" / "apps_work"

HF_REPO = "codeparrot/apps"
HF_REVISION = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
SOURCE_URLS = {
    "train": "https://huggingface.co/datasets/codeparrot/apps/resolve/main/train.jsonl",
    "test": "https://huggingface.co/datasets/codeparrot/apps/resolve/main/test.jsonl",
}
EXPECTED_SHA256 = {
    "train.jsonl": "45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae",
    "test.jsonl": "5b003a65ac40feb47dd5eaec267a767a6fc435bdcfa68ff715fe869f948e760c",
}

# 文档（计划 4.0）里给出的静态筛选数字，用于核对与报告差异
DOC_STATIC_NUMBERS = {"introductory_train": 2639, "s2": 1922, "s3": 1921, "s4": 1917}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_raw_file(path: Path) -> dict:
    """一次扫描统计行数与难度分布，并核对 sha256。"""
    counts: dict[str, int] = {}
    rows = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows += 1
            d = json.loads(line)
            counts[d.get("difficulty", "?")] = counts.get(d.get("difficulty", "?"), 0) + 1
    return {"bytes": path.stat().st_size, "rows": rows, "difficulty": counts,
            "sha256": sha256_file(path)}


# ---------------------------------------------------------------------------
# 签名解析（静态检查用：默认参数/可变参数/self 均按 Python 语义判断可调用性）
# ---------------------------------------------------------------------------


def _split_top(text: str, sep: str) -> list[str]:
    out, cur, depth = [], "", 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def parse_signatures(source: str) -> list[tuple[str, list[str]]]:
    """用正则提取源码里的所有 def 签名：[(name, [param, ...]), ...]（不做语法解析，
    starter_code 常常只有一行不完整函数头，ast 解析不了）。"""
    result = []
    for m in re.finditer(r"def\s+(\w+)\s*\(", source or ""):
        name = m.group(1)
        i = m.end()
        depth, j = 1, i
        while j < len(source) and depth > 0:
            if source[j] == "(":
                depth += 1
            elif source[j] == ")":
                depth -= 1
            j += 1
        raw = source[i:j - 1]
        params = [p.strip() for p in _split_top(raw, ",") if p.strip()]
        result.append((name, params))
    return result


def call_arity_ok(params: list[str], n_args: int) -> bool:
    """测试传 n_args 个实参时，这个签名能否被合法调用。"""
    ps = list(params)
    if ps and ps[0].split(":")[0].split("=")[0].strip() in ("self", "cls"):
        ps = ps[1:]
    required = 0
    total = 0
    for p in ps:
        core = p.split(":")[0].split("=")[0].strip()
        if core in ("*", "/"):
            continue
        if core.startswith("*"):
            return True
        total += 1
        if "=" not in p:
            required += 1
    return required <= n_args <= total


def signature_matches(signatures: list[tuple[str, list[str]]], fn_name: str, arg_counts: set[int]) -> bool:
    return any(name == fn_name and all(call_arity_ok(params, k) for k in arg_counts)
               for name, params in signatures)


def _ast_ok(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


# ---------------------------------------------------------------------------
# 静态筛选
# ---------------------------------------------------------------------------


def screen_split(rows_iter, split: str, kinds: tuple[str, ...] = ("function",)) -> dict:
    """对某划分逐行做静态筛选，返回计数、候选与排除记录。"""
    steps: dict[str, int] = {"total": 0, "introductory": 0}
    for k in kinds:
        steps[f"{k}_s2"] = 0
        steps[f"{k}_s3_consistent_inputs"] = 0
        steps[f"{k}_s4_final"] = 0
    candidates: list[dict] = []
    exclusions: list[dict] = []

    def exclude(rid, url, kind, step, reason, detail="-"):
        exclusions.append({"apps_id": rid, "split": split, "kind": kind,
                           "step": step, "reason": reason, "detail": str(detail)[:200]})

    for line in rows_iter:
        steps["total"] += 1
        row = json.loads(line)
        if row.get("difficulty") != "introductory":
            continue
        steps["introductory"] += 1
        rid = int(row["id"])
        url = row.get("url", "")

        try:
            io = json.loads(row.get("input_output") or "")
        except (ValueError, TypeError):
            exclude(rid, url, "?", "S2", "input_output_invalid_json")
            continue
        if not isinstance(io, dict):
            exclude(rid, url, "?", "S2", "input_output_not_object")
            continue
        fn_name = io.get("fn_name")
        kind = "function" if isinstance(fn_name, str) and fn_name.strip() else "stdin"
        if kind not in kinds:
            exclude(rid, url, kind, "S2", "kind_out_of_scope", f"kind={kind}")
            continue
        if kind == "function" and not (isinstance(fn_name, str) and fn_name.strip()):
            exclude(rid, url, kind, "S2", "no_fn_name")
            continue

        try:
            sols = json.loads(row.get("solutions") or "")
        except (ValueError, TypeError):
            exclude(rid, url, kind, "S2", "solutions_invalid_json")
            continue
        if not isinstance(sols, list) or not sols or not all(isinstance(s, str) and s.strip() for s in sols):
            exclude(rid, url, kind, "S2", "no_reference_solution")
            continue
        ins, outs = io.get("inputs"), io.get("outputs")
        if not isinstance(ins, list) or not isinstance(outs, list):
            exclude(rid, url, kind, "S2", "inputs_outputs_not_lists")
            continue
        if len(ins) != len(outs) or len(ins) < 3:
            exclude(rid, url, kind, "S2", "fewer_than_3_pairs", f"inputs={len(ins)} outputs={len(outs)}")
            continue
        steps[f"{kind}_s2"] += 1

        # --- S3: 至少 3 组不同输入，同输入输出一致 ---
        bad = None
        seen: dict[str, str] = {}
        for args, expected in zip(ins, outs):
            if kind == "function":
                if not isinstance(args, list):
                    bad = ("input_not_arg_list", f"case type={type(args).__name__}")
                    break
            else:
                if not isinstance(args, str) or not isinstance(expected, str):
                    bad = ("stdin_case_not_str", f"input={type(args).__name__} output={type(expected).__name__}")
                    break
            key = json.dumps(args, sort_keys=True, ensure_ascii=False)
            val = json.dumps(expected, sort_keys=True, ensure_ascii=False)
            if key in seen and seen[key] != val:
                bad = ("conflicting_outputs", f"input={key[:60]} out1={seen[key][:40]} out2={val[:40]}")
                break
            seen[key] = val
        if bad is not None:
            exclude(rid, url, kind, "S3", *bad)
            continue
        if len(seen) < 3:
            exclude(rid, url, kind, "S3", "distinct_inputs_lt_3", f"distinct={len(seen)} pairs={len(ins)}")
            continue
        steps[f"{kind}_s3_consistent_inputs"] += 1

        # --- S4: 入口/参考解 ---
        if kind == "function":
            fn_name = fn_name.strip()
            if not fn_name.isidentifier():
                exclude(rid, url, kind, "S4", "fn_name_not_identifier", fn_name)
                continue
            arg_counts = {len(a) for a in ins}
            starter_sigs = parse_signatures(row.get("starter_code") or "")
            if not signature_matches(starter_sigs, fn_name, arg_counts):
                exclude(rid, url, kind, "S4", "starter_signature_mismatch",
                        f"fn={fn_name} argc={sorted(arg_counts)} sigs={starter_sigs[:3]}")
                continue
            defining = [i for i, s in enumerate(sols)
                        if signature_matches(parse_signatures(s), fn_name, arg_counts)]
            if not defining:
                exclude(rid, url, kind, "S4", "no_reference_defines_entry", fn_name)
                continue
            first_ref = defining[0]
        else:
            fn_name = ""
            compiling = [i for i, s in enumerate(sols) if _ast_ok(s)]
            if not compiling:
                exclude(rid, url, kind, "S4", "no_compilable_reference_solution")
                continue
            first_ref = compiling[0]
        steps[f"{kind}_s4_final"] += 1

        candidates.append({
            "apps_id": rid,
            "split": split,
            "kind": kind,
            "url": url,
            "fn_name": fn_name,
            "question": row.get("question", ""),
            "starter_code": row.get("starter_code", ""),
            "inputs": ins,
            "outputs": outs,
            "solutions": sols,
            "first_reference": first_ref,
        })

    return {"steps": steps, "candidates": candidates, "exclusions": exclusions}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--test-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    report = {"generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
              "dataset": HF_REPO, "hf_revision_sha": HF_REVISION,
              "doc_static_numbers": DOC_STATIC_NUMBERS, "splits": {}}
    raw_files = {}
    for name, path in (("train", args.train_jsonl), ("test", args.test_jsonl)):
        path = Path(path)
        if not path.is_file():
            print(f"[prepare_apps] 缺少原始文件 {path}", file=sys.stderr)
            return 2
        info = scan_raw_file(path)
        raw_files[name] = {"file": path.name, **info,
                           "source_url": SOURCE_URLS[name],
                           "sha256_matches_pin": info["sha256"] == EXPECTED_SHA256[path.name]}
        if not raw_files[name]["sha256_matches_pin"]:
            print(f"[prepare_apps] 警告：{path.name} 的 sha256 与固定值不一致", file=sys.stderr)

    # 训练划分只收 function 类候选（文档口径）；测试划分收 function + stdin 两类
    plan = {"train": ("train", ("function",)), "test": ("test", ("function", "stdin"))}
    for name, (fname, kinds) in plan.items():
        path = args.train_jsonl if fname == "train" else args.test_jsonl
        with open(path, encoding="utf-8") as f:
            res = screen_split(f, name, kinds)
        report["splits"][name] = {"steps": res["steps"], "exclusions": res["exclusions"]}
        out_path = args.work_dir / f"candidates_{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for c in res["candidates"]:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"[prepare_apps] {name}: {res['steps']} -> {out_path.name} ({len(res['candidates'])} 题)")

    manifest = {
        "generated_at": report["generated_at"],
        "dataset": HF_REPO,
        "hf_revision_sha": HF_REVISION,
        "license": "MIT (APPS dataset card)",
        "paper": "https://arxiv.org/abs/2105.09938",
        "homepage": "https://github.com/hendrycks/apps",
        "retrieved_at": _dt.date.today().isoformat(),
        "raw_files": raw_files,
        "raw_note": "原始 jsonl 体积大（train 107MB / test 1.29GB），不入库；按 sha256 固定，"
                    "可用 source_url 重新下载（huggingface.co 需走 IPv4）。",
        "screening_script": "scripts/prepare_apps_v4.py",
    }
    (args.out_dir / "raw_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "static_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_apps] 写出 {args.out_dir / 'raw_manifest.json'}")
    print(f"[prepare_apps] 写出 {args.out_dir / 'static_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
