"""4.0 第三阶段驱动：common 共同起点 / branch 策略 A|B|C 训练 / eval 贪心评测。

在云端 GPU 机器运行；--stdio 时判题经 stdin/stdout 发回本机 Docker（remote_v3.py 桥接）。
动作：
  common   从 APPS train 1,200 题抽 32 题（可 --common-tasks 覆盖，仅冒烟）跑 4题×4答/步 的共同起点
  branch   --strategy A|B|C --branch-from <common 目录> --minutes T（common 耗时计入 T）
  eval     --split validation|test|test_func [--adapter-dir <checkpoint>/adapter] 贪心 1 答/题
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from budget import model_spec, v4_trainer  # noqa: E402
from budget.apps_judge import load_apps_tests, load_prompts  # noqa: E402
from budget.judge import parse_candidate_code  # noqa: E402

DEFAULT_MODEL = "/root/autodl-tmp/models/Qwen3.5-4B"
DEFAULT_OUT = "runs/v4_stage3"
STDIN_HEADER = ("Write a Python 3 program. Read input from standard input (stdin) and write output "
                "to standard output (stdout). Return only code, including any imports.")


def _make_judge(args):
    if args.stdio:
        from budget.ssh_judge import StdioJudge

        judge = StdioJudge(sys.stdin, sys.stdout)
        sys.stdout = sys.stderr
        return judge
    from budget.apps_judge import AppsJudge
    from budget.sandbox import require_isolation

    require_isolation()
    return AppsJudge()


def _validate_model(model_dir: str):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"
    spec = model_spec.identify_model(model_dir)
    shards = model_spec.check_weight_shards(model_dir)
    print(f"[v4] 模型规格通过：{spec['name']}，{shards} 份权重", flush=True)
    return spec


def cmd_common(args) -> int:
    judge = _make_judge(args)
    _validate_model(args.model_dir)
    cfg = v4_trainer.config_for_v4(learning_rate=args.learning_rate,
                                   max_new_tokens=args.max_new_tokens)
    out_dir = Path(args.out_dir) / args.run_id
    res = v4_trainer.run_v4_training(
        mode=v4_trainer.MODE_COMMON, strategy=None, seed=args.seed, run_id=args.run_id,
        model_dir=args.model_dir, out_dir=out_dir, cfg=cfg,
        time_budget_minutes=args.minutes, common_tasks=args.common_tasks,
        stop_after=args.stop_after, resume_from=out_dir if args.resume else None, judge=judge,
    )
    m = res["manifest"]
    print(f"[v4] common 完成：step={m['sampling_steps']} 更新={m['optimizer_updates']} "
          f"已耗 {m['elapsed_s']:.1f}s 停止={m['stop_reason']} 目录={out_dir}", flush=True)
    return 0


def cmd_branch(args) -> int:
    judge = _make_judge(args)
    _validate_model(args.model_dir)
    cfg = v4_trainer.config_for_v4(learning_rate=args.learning_rate,
                                   max_new_tokens=args.max_new_tokens)
    out_dir = Path(args.out_dir) / args.run_id
    branch_from = None
    if args.branch_from and not args.resume:
        branch_from = Path(args.branch_from)
    res = v4_trainer.run_v4_training(
        mode="branch", strategy=args.strategy, seed=args.seed, run_id=args.run_id,
        model_dir=args.model_dir, out_dir=out_dir, cfg=cfg,
        time_budget_minutes=args.minutes, common_tasks=args.common_tasks,
        branch_from=branch_from, resume_from=out_dir if args.resume else None,
        stop_after=args.stop_after, judge=judge,
    )
    m = res["manifest"]
    print(f"[v4] branch {args.strategy} 完成：步={m['sampling_steps']} 更新={m['optimizer_updates']} "
          f"跳过={m['skipped_no_signal']} 通过={m['passes_total']}/{m['samples_total']} "
          f"覆盖题={m['covered_tasks']} 已耗={m['elapsed_s']:.1f}s 停止={m['stop_reason']}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# eval：APPS validation / test / test_func 贪心评测（可选 adapter）
# ---------------------------------------------------------------------------


def _eval_user_content(rec: dict) -> str:
    from budget.rollout import build_prompt

    if rec.get("kind") in ("function", "functional"):
        return build_prompt(rec["prompt"], rec.get("signature") or "")
    if rec.get("kind") == "stdin":
        return f"{STDIN_HEADER}\n{rec['prompt'].strip()}\nUse standard input format."
    raise ValueError(f"未知题型 {rec.get('kind')!r}")


def _render_chat(tok, rec: dict) -> str:
    return tok.apply_chat_template([{"role": "user", "content": _eval_user_content(rec)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def cmd_eval(args) -> int:
    import torch
    import transformers
    from transformers import AutoTokenizer

    from budget.rollout import _load_model, completion_stats

    judge = _make_judge(args)
    prompts = load_prompts(args.split)
    tests = load_apps_tests(args.split)

    def _order_key(tid: str):
        last = str(tid).rsplit("-", 1)[-1]
        return (0, int(last), tid) if last.isdigit() else (1, 0, tid)

    ids = sorted(prompts, key=_order_key)
    if set(prompts) != set(tests):
        raise RuntimeError("题面与判题记录题号不一致")
    if args.task_ids_file:
        keep = {str(x) for x in json.loads(Path(args.task_ids_file).read_text(encoding="utf-8"))}
        ids = [t for t in ids if t in keep]
    spec = _validate_model(args.model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("评测需要 GPU")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model_spec.verify_tokenizer(tokenizer, spec)
    model_spec.verify_chat_template(tokenizer, spec)
    base = _load_model(transformers, args.model_dir, torch.bfloat16)
    base.generation_config = transformers.GenerationConfig()
    base.to(device)
    if args.adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, str(args.adapter_dir))
        model.to(device)
    else:
        model = base
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    label = args.label or (f"{spec['name']}-{args.split}" +
                           (f"-{Path(args.adapter_dir).parent.name}" if args.adapter_dir else "-base"))
    run_dir = Path(args.out_dir) / label
    run_dir.mkdir(parents=True, exist_ok=True)
    chat_texts = [_render_chat(tokenizer, prompts[t]) for t in ids]
    outs, gen_ms = [], 0.0
    for start in range(0, len(chat_texts), args.batch_size):
        chunk = chat_texts[start:start + args.batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(input_ids=input_ids, attention_mask=attn,
                                 max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
        torch.cuda.synchronize()
        gen_ms += (time.perf_counter() - ts) * 1000.0
        width = int(input_ids.shape[1])
        for j in range(len(chunk)):
            comp = out[j, width:].tolist()
            if eos_id in comp:
                comp = comp[:comp.index(eos_id) + 1]
            length, truncated = completion_stats(comp, eos_id, args.max_new_tokens)
            outs.append({"completion_tokens": int(length), "truncated": bool(truncated),
                         "text": tokenizer.decode(comp, skip_special_tokens=True)})
    records = []
    judge_ms = 0.0
    for tid, gen in zip(ids, outs):
        code, parse_mode = parse_candidate_code(gen["text"])
        if gen["truncated"]:
            st, er, rw, js, detail = "truncated", "truncated", 0.0, 0.0, ""
        else:
            res = v4_trainer.judge_record(judge, code, tests[tid])
            if res.status == "infra_error":
                raise RuntimeError(f"判题 infra_error：{tid} {res.error_code}")
            st, er, rw, js, detail = res.status, res.error_code, float(res.reward or 0.0), res.elapsed_ms, (res.detail or "")[:160]
        judge_ms += js
        records.append({"task_id": tid, "status": st, "error_code": er, "reward": rw,
                        "judge_ms": round(js, 2), "detail": detail, "parse_mode": parse_mode,
                        "completion_tokens": gen["completion_tokens"], "truncated": gen["truncated"],
                        "text": gen["text"]})
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    passed = sum(1 for r in records if r["status"] == "passed")
    errors = Counter("passed" if r["status"] == "passed" else (r["error_code"] or r["status"]) for r in records)
    summary = {
        "label": label, "model": spec["name"], "model_dir": args.model_dir,
        "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "split": args.split, "n": len(records), "passed": passed,
        "pass_rate": round(passed / len(records), 4) if records else None,
        "error_hist": dict(errors),
        "truncation_rate": round(sum(r["truncated"] for r in records) / len(records), 4) if records else None,
        "gen_seconds": round(gen_ms / 1000.0, 2), "judge_seconds": round(judge_ms / 1000.0, 2),
        "load_sec": load_s, "max_new_tokens": args.max_new_tokens,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "end_to_end_seconds": round(time.perf_counter() - t0, 1),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "config.json").write_text(json.dumps({
        "stage": "v4-stage3-eval", "label": label, "split": args.split,
        "model_dir": args.model_dir, "adapter_dir": summary["adapter_dir"],
        "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"[v4] eval {label}：通过 {passed}/{len(records)} = {summary['pass_rate']:.1%} "
          f"（生成 {summary['gen_seconds']:.0f}s 判题 {summary['judge_seconds']:.0f}s）", flush=True)
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["common", "branch", "eval"])
    ap.add_argument("--stdio", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--minutes", type=float, default=None,
                    help="累计时间预算（含 common 已耗时间）；common 不传则不限时")
    ap.add_argument("--common-tasks", type=int, default=v4_trainer.COMMON_TASKS)
    ap.add_argument("--stop-after", type=int, default=None, help="采样步上限（冒烟用）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--strategy", choices=list(v4_trainer.STRATEGIES))
    ap.add_argument("--branch-from", default=None)
    ap.add_argument("--split", choices=["validation", "test", "test_func", "lcb"], default="validation")
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--label", default=None)
    ap.add_argument("--task-ids-file", default=None)
    a = ap.parse_args(argv)
    if a.action in ("common", "branch") and not a.run_id:
        ap.error("common/branch 需要 --run-id")
    if a.action == "branch" and not a.resume and not a.branch_from:
        ap.error("branch 需要 --branch-from <common 目录>（或 --resume）")
    if a.action == "branch" and not a.strategy and not a.resume:
        ap.error("branch 需要 --strategy A|B|C")
    if a.action == "branch" and a.resume and not a.strategy:
        ap.error("branch --resume 仍需 --strategy 以保持协议一致")
    if a.action in ("common", "branch") and (a.minutes is not None and not 0 < a.minutes < float("inf")):
        ap.error("--minutes 必须为有限正数")
    if a.max_new_tokens < 1 or a.batch_size < 1:
        ap.error("--max-new-tokens/--batch-size 必须为正整数")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.action == "common":
        return cmd_common(a)
    if a.action == "branch":
        return cmd_branch(a)
    return cmd_eval(a)


if __name__ == "__main__":
    raise SystemExit(main())
