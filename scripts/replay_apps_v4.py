"""APPS 4.0 第一阶段：隔离容器回放（参考解连跑两次全过才入选）。

- function 类：在一次性 Docker 容器里逐条调用 fn_name(*args)，按 sandbox_runner 的
  比较规则比对 expected；参数编码依次尝试三种适配方式：
    strip_quotes（只解码首尾带双引号的 JSON 字符串）→ json_str（所有字符串尝试
    json.loads）→ direct（原样传入）。
- stdin 类：逐用例喂 stdin、收集 stdout 与期望输出比较（token 比较 + 浮点容差）。
- 每个候选按顺序尝试前 --max-sols 份定义入口/可编译的参考解；第一遍通过后再跑
  第二遍，两遍都 passed 才 accepted。第一遍失败换下一份/下一模式。
- 结果逐题追加写 JSONL（可断点续跑，按 apps_id 跳过已记录的）。
"""

from __future__ import annotations

import sys
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import argparse
import datetime as _dt
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from budget.sandbox import run_isolated_cases, run_isolated_stdin  # noqa: E402
from prepare_apps_v4 import parse_signatures, signature_matches  # noqa: E402

REPO_ROOT = HERE.parent
DEFAULT_WORK = REPO_ROOT.parent / "_scratch" / "apps_work"
FUNCTION_MODES = ("strip_quotes", "json_str", "direct", "strip_quotes_dict_int")


def _adapt_arg(arg, mode):
    if not isinstance(arg, str) or mode == "direct":
        return arg
    if mode in ("strip_quotes", "strip_quotes_dict_int"):
        if len(arg) >= 2 and arg[0] == '"' and arg[-1] == '"':
            try:
                return json.loads(arg)
            except ValueError:
                return arg
        return arg
    if mode == "json_str":
        try:
            return json.loads(arg)
        except ValueError:
            return arg
    raise ValueError(f"未知模式 {mode}")


def build_cases(cand, mode):
    if cand["kind"] == "stdin":
        return [{"input": i, "output": o} for i, o in zip(cand["inputs"], cand["outputs"])]
    base_mode = "strip_quotes" if mode == "strip_quotes_dict_int" else mode
    return [{"args": [_adapt_arg(a, base_mode) for a in args], "expected": out}
            for args, out in zip(cand["inputs"], cand["outputs"])]


def reference_indices(cand):
    """按原始顺序返回可用作参考解的 solutions 下标。"""
    if cand["kind"] == "stdin":
        return [i for i, s in enumerate(cand["solutions"]) if _compiles(s)]
    arg_counts = {len(a) for a in cand["inputs"]}
    return [i for i, s in enumerate(cand["solutions"])
            if signature_matches(parse_signatures(s), cand["fn_name"], arg_counts)]


def _compiles(code):
    import ast
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def judge_once(kind, code, cand, mode, args):
    if kind == "stdin":
        return run_isolated_stdin(code, build_cases(cand, "stdin"),
                                  exec_timeout_s=args.stdin_timeout,
                                  container_timeout_s=args.stdin_timeout + 20)
    return run_isolated_cases(code, cand["fn_name"], build_cases(cand, mode),
                              dict_int_keys=(mode == "strip_quotes_dict_int"),
                              exec_timeout_s=args.function_timeout,
                              container_timeout_s=args.function_timeout + 20)


def replay_one(cand, args):
    """返回 (result_record)。"""
    t0 = time.perf_counter()
    rid = int(cand["apps_id"])
    kind = cand["kind"]
    if args.io_cap_chars > 0:
        io_chars = (len(json.dumps(cand["inputs"], ensure_ascii=False))
                    + len(json.dumps(cand["outputs"], ensure_ascii=False)))
        if io_chars > args.io_cap_chars:
            return {"apps_id": rid, "split": cand["split"], "kind": kind,
                    "status": "rejected", "reason": "io_exceeds_cap",
                    "detail": f"io_chars={io_chars} cap={args.io_cap_chars}",
                    "runs": [], "elapsed_s": 0.0}
    runs = []
    modes = ("stdin",) if kind == "stdin" else FUNCTION_MODES
    refs = reference_indices(cand)
    last_error = None

    def record(mode, si, outcome):
        runs.append({"mode": mode, "solution_index": si, "status": outcome.status,
                     "error_code": outcome.error_code, "detail": (outcome.detail or "")[:160],
                     "ms": outcome.elapsed_ms})

    for mode in modes:
        for si in refs[: args.max_sols]:
            code = cand["solutions"][si]
            # 第一次
            out1 = judge_once(kind, code, cand, mode, args)
            retries = 0
            while out1.status == "infra_error" and retries < args.infra_retries:
                retries += 1
                out1 = judge_once(kind, code, cand, mode, args)
            if out1.status == "infra_error":
                return {"apps_id": rid, "split": cand["split"], "kind": kind,
                        "status": "infra_error", "reason": "infra_error",
                        "detail": out1.detail, "runs": runs,
                        "elapsed_s": round(time.perf_counter() - t0, 2)}
            record(mode, si, out1)
            if out1.status != "passed":
                last_error = out1.error_code
                continue  # 换下一份参考解 / 下一个模式
            # 第二次：同一份代码再跑一遍，确认稳定
            out2 = judge_once(kind, code, cand, mode, args)
            retries = 0
            while out2.status == "infra_error" and retries < args.infra_retries:
                retries += 1
                out2 = judge_once(kind, code, cand, mode, args)
            if out2.status == "infra_error":
                return {"apps_id": rid, "split": cand["split"], "kind": kind,
                        "status": "infra_error", "reason": "infra_error_second_run",
                        "detail": out2.detail, "runs": runs,
                        "elapsed_s": round(time.perf_counter() - t0, 2)}
            record(mode, si, out2)
            if out2.status == "passed":
                return {"apps_id": rid, "split": cand["split"], "kind": kind,
                        "status": "accepted", "reason": "reference_passed_twice",
                        "mode": mode, "solution_index": si, "runs": runs,
                        "elapsed_s": round(time.perf_counter() - t0, 2)}
            # 两遍结果不一致：不稳定题，隔离
            return {"apps_id": rid, "split": cand["split"], "kind": kind,
                    "status": "rejected", "reason": "unstable_reference",
                    "mode": mode, "solution_index": si, "runs": runs,
                    "elapsed_s": round(time.perf_counter() - t0, 2)}

    return {"apps_id": rid, "split": cand["split"], "kind": kind,
            "status": "rejected", "reason": "no_reference_passed",
            "last_error": last_error, "runs": runs,
            "elapsed_s": round(time.perf_counter() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-sols", type=int, default=3)
    ap.add_argument("--function-timeout", type=float, default=6.0)
    ap.add_argument("--stdin-timeout", type=float, default=10.0)
    ap.add_argument("--infra-retries", type=int, default=2)
    ap.add_argument("--io-cap-chars", type=int, default=0,
                    help=">0 时超过该 I/O 字符数的候选直接记 rejected:io_exceeds_cap，不进容器")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（试跑用）")
    ap.add_argument("--redo-not-accepted", action="store_true",
                    help="保留已 accepted 的记录，重跑之前被拒/基础设施错误的题（新结果追加在文件末尾，后写覆盖先写）")
    args = ap.parse_args()

    cand_path = args.work_dir / f"candidates_{args.split}.jsonl"
    out_dir = args.work_dir / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}.jsonl"

    done = set()
    if out_path.is_file():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                rid = int(rec["apps_id"])
                if args.redo_not_accepted:
                    if rec.get("status") == "accepted":
                        done.add(rid)
                    else:
                        done.discard(rid)
                else:
                    done.add(rid)

    cands = []
    with open(cand_path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if int(c["apps_id"]) in done:
                continue
            cands.append(c)
            if args.limit and len(cands) >= args.limit:
                break

    total = len(cands)
    print(f"[replay] split={args.split} 待跑 {total} 题（已存在 {len(done)} 条），workers={args.workers}",
          flush=True)
    lock = threading.Lock()
    counts: dict[str, int] = {}
    t0 = time.perf_counter()
    with open(out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(replay_one, c, args): c for c in cands}
        for n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                key = rec["status"] + (":" + rec.get("reason", "") if rec["status"] != "accepted" else "")
                counts[key] = counts.get(key, 0) + 1
            if n % 25 == 0 or n == total:
                el = time.perf_counter() - t0
                print(f"[replay] {n}/{total} 用时 {el:.0f}s  {counts}", flush=True)

    print(f"[replay] 完成 split={args.split} 用时 {time.perf_counter()-t0:.0f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
