"""4.0 第二阶段（小规模试跑）：APPS 训练/验证题采样与测速，2B / 4B 通用。

动作：
  plan      本机生成固定抽样计划（data/apps/stage2_plan.json）：
            24 题 = 题面长度三分层每层 8 题；120 题 = 每层 40 题（含前 24）。
  sample    在 GPU 上对 24/120 题各采样 4 份答案（温度 1.0、top-p 1、top-k 0、
            max_new_tokens 384、关闭思考、同题序同随机种子），逐份送隔离判题，
            产出 samples.jsonl + summary.json（全错/混合/全对、每分钟混合组数、耗时）。
  validate  在 APPS validation 上贪心解码每题 1 次（验证通过率）。
  compare   比较两款模型的 sample 目录：共同题上的混合组/速度 + 全错→混合、混合→全对
            转移计数 + 验证通过率与决策提示。

判题：--stdio 时经 stdin/stdout 把候选与冻结测试指纹交给本机 Docker（remote_v3.py 桥接）；
本地直接跑时需 Docker 与 python:3.11-slim 镜像（require_isolation 自检）。

本机（云端不需要本机 GPU）：
  python scripts/stage2_apps_v4.py plan
  python scripts/remote_v3.py --host <host> --port <port> --key <key> --remote-dir <云端目录> \\
      --model-dir /root/autodl-tmp/models/Qwen3.5-2B --script scripts/stage2_apps_v4.py \\
      sample --subset 24 --out-dir runs/v4_stage2
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SEED = 20270101
PLAN_PATH = ROOT / "data" / "apps" / "stage2_plan.json"
DEFAULT_OUT = ROOT / "runs" / "v4_stage2"
STRATA = ("short", "medium", "long")
PLAN_24_PER_STRATUM = 8
PLAN_120_PER_STRATUM = 40
N_SAMPLES = 4
DEFAULT_MAX_NEW_TOKENS = 384
CLASSES = ("all_fail", "mixed", "all_pass")


# ---------------------------------------------------------------------------
# 纯函数：抽样计划与统计（离线可测）
# ---------------------------------------------------------------------------


def task_num(task_id) -> int:
    return int(str(task_id).rsplit("-", 1)[-1])


def length_strata(prompts: dict[str, dict]) -> dict[str, str]:
    """按题面字符长度排序后三等分（short/medium/long），同长度按 task_id 排。"""
    ordered = sorted(prompts.values(), key=lambda r: (len(r["prompt"]), task_num(r["task_id"])))
    n = len(ordered)
    out: dict[str, str] = {}
    for i, rec in enumerate(ordered):
        third = min(2, i * 3 // n) if n else 0
        out[str(rec["task_id"])] = STRATA[third]
    return out


def build_plan(prompts: dict[str, dict], seed: int = SEED) -> dict:
    """分层固定抽样：24 = 每层 8；120 = 每层 40 且包含 24。"""
    from budget.rollout import derive_seed

    strata = length_strata(prompts)
    by = {s: sorted((t for t, v in strata.items() if v == s), key=task_num) for s in STRATA}
    rng24 = random.Random(derive_seed(seed, "stage2", "subset24"))
    sel24: list[str] = []
    for s in STRATA:
        ids = by[s]
        sel24.extend(rng24.sample(ids, min(PLAN_24_PER_STRATUM, len(ids))))
    set24 = set(sel24)
    rng120 = random.Random(derive_seed(seed, "stage2", "subset120"))
    sel120: list[str] = []
    for s in STRATA:
        ids = by[s]
        already = [t for t in ids if t in set24]
        remaining = [t for t in ids if t not in set24]
        need = min(PLAN_120_PER_STRATUM - len(already), len(remaining))
        sel120.extend(already + rng120.sample(remaining, max(0, need)))
    subset24 = sorted(set(sel24), key=task_num)
    subset120 = sorted(set(sel120), key=task_num)
    digest = hashlib.sha256(json.dumps([subset24, subset120]).encode()).hexdigest()
    return {
        "seed": seed,
        "source": "data/apps/prompts/train.jsonl",
        "source_records": len(prompts),
        "stratify": "题面字符长度排序三等分（short/medium/long）",
        "rule": "subset24 = 每层 8 题；subset120 = 每层 40 题（含 subset24）",
        "strata": strata,
        "subset24": subset24,
        "subset120": subset120,
        "plan_sha256": digest,
    }


def task_class(passes: int, n_samples: int = N_SAMPLES) -> str:
    if passes <= 0:
        return "all_fail"
    if passes >= n_samples:
        return "all_pass"
    return "mixed"


def _err_key(rec: dict) -> str:
    if rec.get("status") == "passed":
        return "passed"
    return str(rec.get("error_code") or rec.get("status"))


def dedup_records(records: list[dict]) -> dict[tuple[str, int], dict]:
    """同一 (task_id, slot) 以最后一条为准（续跑时新记录追加在后面）。"""
    latest: dict[tuple[str, int], dict] = {}
    for r in records:
        latest[(str(r["task_id"]), int(r["slot"]))] = r
    return latest


def summarize_sample_records(latest: dict[tuple[str, int], dict], *, load_sec=None,
                             peak_vram_gib=None, n_samples: int = N_SAMPLES) -> dict:
    by_task: dict[str, dict[int, dict]] = defaultdict(dict)
    for (tid, slot), rec in latest.items():
        by_task[tid][slot] = rec
    complete = {t: s for t, s in by_task.items() if len(s) == n_samples}
    classes: Counter = Counter()
    errors: Counter = Counter()
    passed = total = trunc = tokens = 0
    gen_ms = judge_ms = 0.0
    for s in complete.values():
        p = sum(1 for x in s.values() if x.get("status") == "passed")
        classes[task_class(p, n_samples)] += 1
        for x in s.values():
            total += 1
            passed += int(x.get("status") == "passed")
            errors[_err_key(x)] += 1
            trunc += int(bool(x.get("truncated")))
            tokens += int(x.get("completion_tokens") or 0)
            gen_ms += float(x.get("gen_ms") or 0.0)
            judge_ms += float(x.get("judge_ms") or 0.0)
    gen_s = gen_ms / 1000.0
    judge_s = judge_ms / 1000.0
    minutes = (gen_s + judge_s) / 60.0
    mixed = classes.get("mixed", 0)
    return {
        "tasks_total": len(by_task),
        "tasks_complete": len(complete),
        "tasks_incomplete": len(by_task) - len(complete),
        "samples_total": total,
        "samples_passed": passed,
        "pass_rate": round(passed / total, 4) if total else None,
        "classes": {c: classes.get(c, 0) for c in CLASSES},
        "mixed_groups": mixed,
        "gen_seconds": round(gen_s, 2),
        "judge_seconds": round(judge_s, 2),
        "gen_plus_judge_minutes": round(minutes, 3),
        "mixed_groups_per_minute": round(mixed / minutes, 4) if minutes > 0 else None,
        "truncated_samples": trunc,
        "truncation_rate": round(trunc / total, 4) if total else None,
        "completion_tokens": tokens,
        "gen_tokens_per_second": round(tokens / gen_s, 2) if gen_s > 0 else None,
        "error_hist": dict(errors),
        "load_sec": load_sec,
        "peak_vram_gib": peak_vram_gib,
    }


def summarize_greedy_records(records: list[dict], *, gen_seconds: float, load_sec=None,
                             peak_vram_gib=None) -> dict:
    errors: Counter = Counter()
    passed = trunc = tokens = 0
    judge_ms = 0.0
    for r in records:
        passed += int(r.get("status") == "passed")
        errors[_err_key(r)] += 1
        trunc += int(bool(r.get("truncated")))
        tokens += int(r.get("completion_tokens") or 0)
        judge_ms += float(r.get("judge_ms") or 0.0)
    n = len(records)
    judge_s = judge_ms / 1000.0
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else None,
        "error_hist": dict(errors),
        "truncation_rate": round(trunc / n, 4) if n else None,
        "completion_tokens": tokens,
        "gen_seconds": round(gen_seconds, 2),
        "judge_seconds": round(judge_s, 2),
        "combined_minutes": round((gen_seconds + judge_s) / 60.0, 3),
        "load_sec": load_sec,
        "peak_vram_gib": peak_vram_gib,
    }


def _per_task(records: dict[tuple[str, int], dict], n_samples: int = N_SAMPLES):
    by_task: dict[str, dict[int, dict]] = defaultdict(dict)
    for (tid, slot), rec in records.items():
        by_task[tid][slot] = rec
    out = {}
    for tid, s in by_task.items():
        if len(s) != n_samples:
            continue
        p = sum(1 for x in s.values() if x.get("status") == "passed")
        out[tid] = {
            "passes": p,
            "class": task_class(p, n_samples),
            "gen_s": sum(float(x.get("gen_ms") or 0) for x in s.values()) / 1000.0,
            "judge_s": sum(float(x.get("judge_ms") or 0) for x in s.values()) / 1000.0,
        }
    return out


def compare_sample_records(rec_a: list[dict], rec_b: list[dict],
                           n_samples: int = N_SAMPLES) -> dict:
    """在「两款模型都完成的同一批题」上比较（文档口径：每分钟混合组数只统计共同题）。"""
    a = _per_task(dedup_records(rec_a), n_samples)
    b = _per_task(dedup_records(rec_b), n_samples)
    common = sorted(set(a) & set(b), key=task_num)

    def agg(per):
        classes: Counter = Counter()
        passed = 0
        gen_s = judge_s = 0.0
        for t in common:
            classes[per[t]["class"]] += 1
            passed += per[t]["passes"]
            gen_s += per[t]["gen_s"]
            judge_s += per[t]["judge_s"]
        minutes = (gen_s + judge_s) / 60.0
        mixed = classes.get("mixed", 0)
        return {
            "classes": {c: classes.get(c, 0) for c in CLASSES},
            "samples_passed": passed,
            "samples_total": len(common) * n_samples,
            "gen_plus_judge_minutes": round(minutes, 3),
            "mixed_groups": mixed,
            "mixed_groups_per_minute": round(mixed / minutes, 4) if minutes > 0 else None,
        }

    matrix = {c: {d: 0 for d in CLASSES} for c in CLASSES}
    for t in common:
        matrix[a[t]["class"]][b[t]["class"]] += 1
    return {
        "common_tasks": len(common),
        "only_a_tasks": len(set(a) - set(b)),
        "only_b_tasks": len(set(b) - set(a)),
        "a": agg(a),
        "b": agg(b),
        "transitions": {
            "all_fail_to_mixed": matrix["all_fail"]["mixed"],
            "mixed_to_all_pass": matrix["mixed"]["all_pass"],
            "all_fail_to_all_pass": matrix["all_fail"]["all_pass"],
            "mixed_to_all_fail": matrix["mixed"]["all_fail"],
            "all_pass_to_mixed": matrix["all_pass"]["mixed"],
            "all_pass_to_all_fail": matrix["all_pass"]["all_fail"],
            "all_fail_to_all_fail": matrix["all_fail"]["all_fail"],
            "mixed_to_mixed": matrix["mixed"]["mixed"],
            "all_pass_to_all_pass": matrix["all_pass"]["all_pass"],
            "matrix": matrix,
        },
        "common_task_ids": common,
    }


# ---------------------------------------------------------------------------
# 文件读写
# ---------------------------------------------------------------------------


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# GPU 侧：加载模型 / 生成 / 判题
# ---------------------------------------------------------------------------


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


def _load_model_bundle(model_dir: str):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"
    from budget import model_spec, trainer as tr

    spec = model_spec.identify_model(model_dir)
    shards = model_spec.check_weight_shards(model_dir)
    tr.disable_hub_kernels()
    import torch
    import transformers
    from transformers import AutoTokenizer

    from budget.rollout import _load_model

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 不可用（torch {torch.__version__}）")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU 不支持 BF16")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tok_info = model_spec.verify_tokenizer(tok, spec)
    chat_info = model_spec.verify_chat_template(tok, spec)
    model = _load_model(transformers, model_dir, torch.bfloat16)
    model.generation_config = transformers.GenerationConfig()
    model.to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_sec = round(time.perf_counter() - t0, 2)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(f"[stage2] 模型 {spec['name']}（{shards} 片）加载 {load_sec}s，加载后峰值显存 {peak} GiB；"
          f"分词器 len={tok_info['len']} eos={tok_info['eos_token_id']}({tok_info['eos_token']}) "
          f"pad={tok_info['pad_token_id']}、聊天模板 {chat_info['prompt_tokens']} tokens", flush=True)
    return spec, tok, model, load_sec, peak


def _cuda_peak_gib():
    """整段运行（加载 + 生成 + 判题等待）以来的显存峰值；无 CUDA 时返回 None。"""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:  # noqa: BLE001
        pass
    return None


def _render_chat(tok, rec: dict) -> str:
    from budget.rollout import build_prompt

    messages = [{"role": "user", "content": build_prompt(rec["prompt"], rec["signature"])}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _sample_seed(seed: int, task_id: str, slot: int) -> int:
    from budget.rollout import derive_seed

    return derive_seed(seed, "v4-stage2", task_id, slot) % (1 << 63)


def _generate_one_sample(model, tok, chat_text: str, seed: int, max_new_tokens: int, eos_id: int):
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    enc = tok(chat_text, return_tensors="pt")
    ids = enc["input_ids"].to("cuda")
    attn = enc["attention_mask"].to("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=ids, attention_mask=attn,
            do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
            num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
            pad_token_id=eos_id, eos_token_id=eos_id,
        )
    torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - t0) * 1000.0
    comp = out[0, ids.shape[1]:].tolist()
    if eos_id in comp:
        comp = comp[:comp.index(eos_id) + 1]
    from budget.rollout import completion_stats

    length, truncated = completion_stats(comp, eos_id, max_new_tokens)
    return {
        "prompt_tokens": int(ids.shape[1]),
        "completion_tokens": int(length),
        "truncated": bool(truncated),
        "gen_ms": round(gen_ms, 2),
        "text": tok.decode(comp, skip_special_tokens=True),
    }


def _generate_greedy_batch(model, tok, chat_texts: list[str], max_new_tokens: int,
                           eos_id: int, pad_id: int, batch_size: int):
    import torch

    from budget.rollout import completion_stats

    tok.padding_side = "left"
    results = []
    total_ms = 0.0
    for start in range(0, len(chat_texts), batch_size):
        chunk = chat_texts[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to("cuda")
        attention_mask = enc["attention_mask"].to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True,
            )
        torch.cuda.synchronize()
        total_ms += (time.perf_counter() - t0) * 1000.0
        width = int(input_ids.shape[1])
        for j in range(len(chunk)):
            comp = out[j, width:].tolist()
            if eos_id in comp:
                comp = comp[:comp.index(eos_id) + 1]
            length, truncated = completion_stats(comp, eos_id, max_new_tokens)
            results.append({
                "completion_tokens": int(length), "truncated": bool(truncated),
                "text": tok.decode(comp, skip_special_tokens=True),
            })
    return results, total_ms


# ---------------------------------------------------------------------------
# 动作实现
# ---------------------------------------------------------------------------


def cmd_plan(args) -> int:
    from budget.apps_judge import load_prompts

    prompts = load_prompts("train")
    plan = build_plan(prompts, args.seed)
    _write_json(PLAN_PATH, plan)
    print(f"[stage2] 计划写入 {PLAN_PATH}：subset24={len(plan['subset24'])} subset120={len(plan['subset120'])} "
          f"sha256={plan['plan_sha256'][:12]}", flush=True)
    return 0


def _judge_setup(args):
    return _make_judge(args)


def _load_judge_records(tests: dict, task_id: str):
    if task_id not in tests:
        raise KeyError(f"tests 缺少 {task_id}")
    return tests[task_id]


def cmd_sample(args) -> int:
    from budget.apps_judge import load_apps_tests, load_prompts

    t_cmd0 = time.perf_counter()
    judge = _judge_setup(args)
    if args.task_ids_file:
        ids = [str(x) for x in json.loads(Path(args.task_ids_file).read_text(encoding="utf-8"))]
        subset_label = f"custom{len(ids)}"
        strata = {}
    else:
        plan = json.loads(Path(args.plan_file).read_text(encoding="utf-8"))
        ids = [str(x) for x in plan[f"subset{args.subset}"]]
        subset_label = str(args.subset)
        strata = plan.get("strata", {})

    prompts = load_prompts("train")
    tests = load_apps_tests("train")
    missing = [t for t in ids if t not in prompts or t not in tests]
    if missing:
        raise KeyError(f"训练题面/测试缺少：{missing[:5]}")
    ids = sorted(ids, key=task_num)

    spec, tok, model, load_sec, peak_vram = _load_model_bundle(args.model_dir)
    eos_id = int(tok.eos_token_id)
    label = args.label or f"{spec['name']}-subset{subset_label}-tok{args.max_new_tokens}"
    run_dir = Path(args.out_dir) / label
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "stage": "v4-stage2-sample", "label": label, "model": spec["name"], "model_dir": args.model_dir,
        "subset": subset_label, "task_ids": ids, "n_samples": args.n_samples, "seed": args.seed,
        "max_new_tokens": args.max_new_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
        "enable_thinking": False, "load_sec": load_sec, "peak_vram_at_load_gib": peak_vram,
        "eos_token_id": eos_id,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k in ("task_ids", "n_samples", "seed", "max_new_tokens", "model"):
            if old.get(k) != config[k]:
                raise RuntimeError(f"续跑配置不一致：{k}（原 {old.get(k)!r} vs 新 {config[k]!r}）")
    else:
        _write_json(cfg_path, config)

    out_path = run_dir / "samples.jsonl"
    existing = _read_jsonl(out_path)
    done = {(str(r["task_id"]), int(r["slot"])) for r in existing if r.get("status") != "infra_error"}
    print(f"[stage2] {label}：{len(ids)} 题 × {args.n_samples} 份，已有 {len(done)} 份，"
          f"load {load_sec}s", flush=True)
    t_start = time.perf_counter()
    new_count = 0
    for tid in ids:
        rec = prompts[tid]
        chat_text = _render_chat(tok, rec)
        for slot in range(args.n_samples):
            if (tid, slot) in done:
                continue
            s_seed = _sample_seed(args.seed, tid, slot)
            gen = _generate_one_sample(model, tok, chat_text, s_seed, args.max_new_tokens, eos_id)
            from budget.judge import parse_candidate_code

            code, parse_mode = parse_candidate_code(gen["text"])
            result = judge.judge_apps(code, tests[tid]) if hasattr(judge, "judge_apps") \
                else judge.judge_record(code, tests[tid])
            out_rec = {
                "model": spec["name"], "task_id": tid, "slot": slot, "stratum": strata.get(tid),
                "sample_seed": s_seed, "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"], "truncated": gen["truncated"],
                "parse_mode": parse_mode, "status": result.status, "error_code": result.error_code,
                "reward": result.reward, "judge_ms": round(result.elapsed_ms, 2),
                "detail": (result.detail or "")[:160],
                "gen_ms": gen["gen_ms"], "text": gen["text"],
            }
            _append_jsonl(out_path, out_rec)
            new_count += 1
            if new_count % 10 == 0 or new_count == 1:
                print(f"[stage2] {tid} slot{slot} -> {result.status} {result.error_code or ''} "
                      f"（新增 {new_count}，累计 {time.perf_counter()-t_start:.0f}s）", flush=True)

    all_records = _read_jsonl(out_path)
    latest = dedup_records(all_records)
    final_peak = _cuda_peak_gib()
    summary = summarize_sample_records(latest, load_sec=load_sec,
                                       peak_vram_gib=(final_peak if final_peak is not None else peak_vram),
                                       n_samples=args.n_samples)
    summary.update({"label": label, "model": spec["name"], "subset": subset_label,
                    "seed": args.seed, "max_new_tokens": args.max_new_tokens,
                    "peak_vram_at_load_gib": peak_vram,
                    "end_to_end_seconds": round(time.perf_counter() - t_cmd0, 1),
                    "judge_seconds_source": "host_reply_elapsed_ms（--stdio）或本地容器 elapsed_ms",
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "wall_seconds_this_invocation": round(time.perf_counter() - t_start, 1)})
    _write_json(run_dir / "summary.json", summary)
    print(f"[stage2] 汇总 {label}：{json.dumps(summary, ensure_ascii=False)}", flush=True)
    infra = sum(1 for r in latest.values() if r.get("status") == "infra_error")
    return 2 if infra else 0


def cmd_validate(args) -> int:
    from budget.apps_judge import load_apps_tests, load_prompts

    t_cmd0 = time.perf_counter()
    judge = _judge_setup(args)
    prompts = load_prompts("validation")
    tests = load_apps_tests("validation")
    ids = sorted(prompts, key=task_num)
    for tid in ids:
        if prompts[tid].get("kind") != "function":
            raise RuntimeError(f"validation 出现非函数题：{tid}")
    spec, tok, model, load_sec, peak_vram = _load_model_bundle(args.model_dir)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else eos_id
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
        pad_id = eos_id
    label = args.label or f"{spec['name']}-validation-greedy-tok{args.max_new_tokens}"
    run_dir = Path(args.out_dir) / label
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.json", {
        "stage": "v4-stage2-validation-greedy", "label": label, "model": spec["name"],
        "model_dir": args.model_dir, "split": "validation", "n": len(ids),
        "max_new_tokens": args.max_new_tokens, "seed": args.seed, "batch_size": args.batch_size,
        "temperature": 0.0, "load_sec": load_sec, "peak_vram_at_load_gib": peak_vram,
        "eos_token_id": eos_id, "pad_token_id": pad_id,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    chat_texts = [_render_chat(tok, prompts[t]) for t in ids]
    outs, gen_ms = _generate_greedy_batch(model, tok, chat_texts, args.max_new_tokens,
                                           eos_id, pad_id, args.batch_size)
    from budget.judge import parse_candidate_code

    records = []
    for tid, gen in zip(ids, outs):
        code, parse_mode = parse_candidate_code(gen["text"])
        result = judge.judge_apps(code, tests[tid]) if hasattr(judge, "judge_apps") \
            else judge.judge_record(code, tests[tid])
        records.append({
            "model": spec["name"], "task_id": tid, "status": result.status,
            "error_code": result.error_code, "reward": result.reward,
            "judge_ms": round(result.elapsed_ms, 2), "detail": (result.detail or "")[:160],
            "completion_tokens": gen["completion_tokens"], "truncated": gen["truncated"],
            "parse_mode": parse_mode, "text": gen["text"],
        })
    out_path = run_dir / "results.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    final_peak = _cuda_peak_gib()
    summary = summarize_greedy_records(records, gen_seconds=gen_ms / 1000.0,
                                       load_sec=load_sec,
                                       peak_vram_gib=(final_peak if final_peak is not None else peak_vram))
    summary.update({"label": label, "model": spec["name"], "max_new_tokens": args.max_new_tokens,
                    "peak_vram_at_load_gib": peak_vram,
                    "end_to_end_seconds": round(time.perf_counter() - t_cmd0, 1),
                    "judge_seconds_source": "host_reply_elapsed_ms（--stdio）或本地容器 elapsed_ms",
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    _write_json(run_dir / "summary.json", summary)
    print(f"[stage2] 验证 {label}：通过 {summary['passed']}/{summary['n']} = {summary['pass_rate']:.1%}", flush=True)
    return 0


def cmd_compare(args) -> int:
    dir_a, dir_b = Path(args.a), Path(args.b)
    rec_a = _read_jsonl(dir_a / "samples.jsonl")
    rec_b = _read_jsonl(dir_b / "samples.jsonl")
    cmp = compare_sample_records(rec_a, rec_b)
    sa = json.loads((dir_a / "summary.json").read_text(encoding="utf-8")) if (dir_a / "summary.json").is_file() else {}
    sb = json.loads((dir_b / "summary.json").read_text(encoding="utf-8")) if (dir_b / "summary.json").is_file() else {}
    cmp["a_meta"] = {"label": sa.get("label", dir_a.name), "model": sa.get("model"),
                     "load_sec": sa.get("load_sec"), "validation": None}
    cmp["b_meta"] = {"label": sb.get("label", dir_b.name), "model": sb.get("model"),
                     "load_sec": sb.get("load_sec"), "validation": None}
    for key, path in (("a_meta", args.val_a), ("b_meta", args.val_b)):
        if path:
            vs = json.loads(Path(path).read_text(encoding="utf-8"))
            cmp[key]["validation"] = {"passed": vs.get("passed"), "n": vs.get("n"),
                                      "pass_rate": vs.get("pass_rate"), "file": str(path)}
    va, vb = cmp["a_meta"]["validation"], cmp["b_meta"]["validation"]
    if va and vb and va.get("pass_rate") is not None and vb.get("pass_rate") is not None:
        mixed_a = cmp["a"].get("mixed_groups_per_minute") or 0.0
        mixed_b = cmp["b"].get("mixed_groups_per_minute") or 0.0
        vr_higher = vb["pass_rate"] > va["pass_rate"]
        mixed_higher = mixed_b >= mixed_a
        if vr_higher and mixed_higher:
            hint = "4B 验证成绩更高且每分钟混合组数不低于 2B：优先试 4B"
        elif vr_higher != mixed_higher:
            hint = "两项指标冲突：各跑一段等时短训，按验证净增题数和成本选择"
        else:
            hint = "差距不明确或 2B 更优：保留成本较低的可行配置（2B）"
        cmp["decision_hint"] = hint
    out = Path(args.out) if args.out else (Path(args.a).parent / f"compare-{dir_a.name}-vs-{dir_b.name}.json")
    _write_json(out, cmp)
    print(f"[stage2] compare -> {out}", flush=True)
    print(json.dumps({k: cmp[k] for k in ("common_tasks", "a", "b", "transitions") if k != "transitions"},
                     ensure_ascii=False, indent=1))
    print("[stage2] transitions:", json.dumps(cmp["transitions"], ensure_ascii=False), flush=True)
    if "decision_hint" in cmp:
        print("[stage2] 决策提示：", cmp["decision_hint"], flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["plan", "sample", "validate", "compare"])
    ap.add_argument("--stdio", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model-dir", default="/root/autodl-tmp/models/Qwen3.5-2B")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--n-samples", type=int, default=N_SAMPLES)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--plan-file", default=str(PLAN_PATH))
    ap.add_argument("--subset", type=int, choices=[24, 120], default=120)
    ap.add_argument("--task-ids-file", help="自定义题号清单（JSON 数组；长度/截断诊断用）")
    ap.add_argument("--label", help="自定义输出目录名")
    ap.add_argument("--a", help="compare：A 模型 sample 目录（例如 2B）")
    ap.add_argument("--b", help="compare：B 模型 sample 目录（例如 4B）")
    ap.add_argument("--val-a", help="compare：A 模型 validation summary.json")
    ap.add_argument("--val-b", help="compare：B 模型 validation summary.json")
    ap.add_argument("--out", help="compare：输出 JSON 路径")
    a = ap.parse_args(argv)
    if a.action == "compare" and (not a.a or not a.b):
        ap.error("compare 需要 --a 与 --b")
    if a.max_new_tokens < 1 or a.n_samples < 1 or a.batch_size < 1:
        ap.error("--max-new-tokens/--n-samples/--batch-size 必须为正整数")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.action == "plan":
        return cmd_plan(a)
    if a.action == "sample":
        return cmd_sample(a)
    if a.action == "validate":
        return cmd_validate(a)
    return cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
