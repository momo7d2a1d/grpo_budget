"""独立的 E1 可学习性观测。只读训练日志和已发布的适配器，不回写选题历史。"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from budget import trainer as tr
from budget.data import DataError
from budget.eval import _read_jsonl, load_split, summarize_eval_rows
from budget.judge import IsolatedJudge
from budget.rollout import _load_model, derive_seed
from budget.run_store import adapter_digest, atomic_json, environment, signature, trainable_parameters
from budget.sandbox import require_isolation


def make_plan(seed, pool):
    """独立回放 E1 选题流，在知道奖励之前锁定最先访问的 12 道不同训练题。"""
    pool = sorted(set(pool))
    if len(pool) < 12:
        raise DataError("E1 观测至少需要 12 道不同训练题")
    rng = tr.arm_streams(seed, "E1")["sampler"]
    ids = []
    while len(ids) < 12:
        for tid in tr.sample_block_tasks(pool, rng):
            if tid not in ids:
                ids.append(tid)
    validation, tests = load_split("validation")
    valid_ids = [int(p["task_id"]) for p in validation]
    if (len(valid_ids) != 42 or len(set(valid_ids)) != 42 or set(valid_ids) != tests.keys()
            or set(pool).intersection(valid_ids)):
        raise DataError("要求验证集为 42 道独立题，题面与判题一一对应且与训练集不重叠")
    return dict(format="grpo_budget.probe/1", arm="E1", seed=seed, updates=[0, 10, 20],
                train_ids=ids[:12], samples_per_task=4, validation_ids=valid_ids,
                validation_sha256=signature([validation, tests]),
                answers_per_checkpoint=12*4 + len(valid_ids), total_answers=3*(12*4 + len(valid_ids)))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _frac(num, den):
    return num / den if den else None


def _logp_stats(part):
    """观测回答在生成策略下的 token 平均 logp；有正误混合时给出正确-错误差。"""
    data = [r for r in part if isinstance(r.get("mean_logp"), (int, float))]
    if not data:
        return None
    correct = [r["mean_logp"] for r in data if r.get("reward") == 1.0]
    wrong = [r["mean_logp"] for r in data if r.get("reward") != 1.0]
    by_task = {}
    for r in data:
        by_task.setdefault(str(r["task_id"]), []).append(r)
    paired = []
    for rows in by_task.values():
        c = [r["mean_logp"] for r in rows if r.get("reward") == 1.0]
        w = [r["mean_logp"] for r in rows if r.get("reward") != 1.0]
        if c and w:
            paired.append(_mean(c) - _mean(w))
    return dict(
        n=len(data), mean=_mean([r["mean_logp"] for r in data]),
        correct_mean=_mean(correct), wrong_mean=_mean(wrong),
        gap=(_mean(correct) - _mean(wrong)) if correct and wrong else None,
        paired_gap=_mean(paired), paired_tasks=len(paired),
    )


def update_diagnostics(steps):
    """汇总 steps.jsonl 里非零优势 token 的裁剪计数与更新方向差。"""
    updates = [s for s in steps if not s.get("skipped_no_signal")]
    clip_rows = [s for s in updates if s.get("clip_adv_tokens") is not None]
    if clip_rows:
        adv = sum(s["clip_adv_tokens"] for s in clip_rows)
        clipped = sum(s["clip_clipped_tokens"] for s in clip_rows)
        pos = sum(s["clip_pos_tokens"] for s in clip_rows)
        pos_clipped = sum(s["clip_pos_clipped"] for s in clip_rows)
        neg = sum(s["clip_neg_tokens"] for s in clip_rows)
        neg_clipped = sum(s["clip_neg_clipped"] for s in clip_rows)
        clip = dict(updates=len(clip_rows),
                    updates_with_clip=sum(1 for s in clip_rows if s["clip_clipped_tokens"] > 0),
                    adv_tokens=adv, clipped_tokens=clipped, frac=_frac(clipped, adv),
                    pos_tokens=pos, pos_clipped=pos_clipped, pos_frac=_frac(pos_clipped, pos),
                    neg_tokens=neg, neg_clipped=neg_clipped, neg_frac=_frac(neg_clipped, neg))
    else:
        clip = None
    direction_rows = [s for s in updates if s.get("logp_gap_delta") is not None]
    if direction_rows:
        def avg(key):
            return _mean([s[key] for s in direction_rows if s.get(key) is not None])
        direction = dict(
            updates=len(direction_rows),
            gap_before_mean=avg("logp_gap_before"), gap_after_mean=avg("logp_gap_after"),
            gap_delta_mean=avg("logp_gap_delta"),
            paired_gap_before_mean=avg("logp_paired_gap_before"),
            paired_gap_after_mean=avg("logp_paired_gap_after"),
            paired_gap_delta_mean=avg("logp_paired_gap_delta"),
            positive_updates=sum(1 for s in direction_rows if s["logp_gap_delta"] > 0),
            paired_positive_updates=sum(1 for s in direction_rows
                                        if (s.get("logp_paired_gap_delta") or 0) > 0),
        )
    else:
        direction = None
    return dict(updates=len(updates), clip=clip, direction=direction)


def checkpoints(root, cfg, steps):
    """只能使用第一次达到目标的采样步。跳过更新、暂停等都不会把里程碑推后。"""
    targets = cfg["probe"]["updates"]
    found = {0: 0}
    updates = 0
    for i, row in enumerate(steps, 1):
        if row["step"] != i or row["policy_version"] != updates:
            raise ValueError("训练记录步号或策略版本不连续")
        updates += int(not row["skipped_no_signal"])
        if row["optimizer_updates"] != updates:
            raise ValueError("训练记录的有效更新计数有误")
        if updates in targets:
            found.setdefault(updates, i)
    marks = []
    for count, step in found.items():
        path = root / "checkpoints" / f"step-{step}"
        state, expect = tr.load_state_file(path)
        if ((state.arm, state.seed, state.step, state.optimizer_updates) != ("E1", cfg["seed"], step, count)
                or not (path / "adapter").is_dir()):
            raise ValueError(f"第 {count} 次更新的检查点缺失或状态不匹配")
        digest = expect["adapter_sha256"]
        if count == 0 and digest != cfg["initial_adapter_sha256"]:
            raise ValueError("初始适配器指纹不一致")
        marks.append(dict(updates=count, step=step, adapter_sha256=digest))
    return marks


def _load_adapter(cfg, directory, mark):
    """从磁盘重新加载待评测权重，核验张量后只做推理。"""
    tr.disable_hub_kernels()
    import torch
    import transformers
    from peft import PeftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if cfg["train_config"]["bf16"] else torch.float32
    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg["model_dir"])
    if signature(getattr(tokenizer, "chat_template", None)) != cfg["chat_template_sha256"]:
        raise ValueError("聊天模板已经改变")
    base = _load_model(transformers, cfg["model_dir"], dtype)
    base.generation_config = transformers.GenerationConfig()
    base.to(device)
    model = PeftModel.from_pretrained(base, str(directory), is_trainable=True)
    model.to(device)
    if adapter_digest(model) != mark["adapter_sha256"]:
        raise ValueError("重载的 LoRA 权重与训练时的指纹不一致")
    weights = {k: p.detach().cpu().float().clone() for k, p in trainable_parameters(model).items()}
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer, device, weights


def _delta(weights, initial):
    if not weights or weights.keys() != initial.keys():
        raise ValueError("适配器参数集合不一致")
    squared = 0.
    for name, w in weights.items():
        if w.shape != initial[name].shape:
            raise ValueError(f"适配器形状不一致：{name}")
        squared += (w.double() - initial[name].double()).square().sum().item()
    if not math.isfinite(squared):
        raise ValueError("适配器权重含非有限值")
    return math.sqrt(squared)


def _jobs(plan):
    for tid in plan["train_ids"]:
        for slot in range(plan["samples_per_task"]):
            seed = derive_seed(plan["seed"], "e1-probe", tid, slot) % (1 << 63)
            yield dict(split="train", task_id=tid, slot=slot, sample_seed=seed)
    for tid in plan["validation_ids"]:
        yield dict(split="validation", task_id=tid, slot=0, sample_seed=None)


def _decode(model, tokenizer, device, cfg, prompt, job):
    settings = cfg["generation"].copy()
    if job["split"] == "validation":
        settings["do_sample"] = False
        for key in ("temperature", "top_p", "top_k"):
            settings.pop(key)
    chat = tr._render_chat(tokenizer, prompt, cfg["train_config"]["enable_thinking"])
    item = tr._generate_one(model, tokenizer, chat, job["sample_seed"] or 0, settings, device)
    out = {k: item[k] for k in ("text", "completion_tokens", "truncated", "elapsed_ms")}
    out["mean_logp"] = sum(item["old_logps"]) / len(item["old_logps"])
    return out


def _aggregate(rows, baseline, exposures):
    result = {}
    for split in ("train", "validation"):
        part = [row for row in rows if row["split"] == split]
        wins = Counter()
        for row in part:
            wins[str(row["task_id"])] += int(row["reward"])
        reference = baseline[split]["passes_by_task"] if baseline else wins
        result[split] = dict(summarize_eval_rows(part), passes_by_task=dict(wins),
                             logp=_logp_stats(part),
                             improved=sorted(int(t) for t in wins if wins[t] > reference[t]),
                             regressed=sorted(int(t) for t in wins if wins[t] < reference[t]))
    result["train"]["training_visits"] = {t: exposures[int(t)] for t in result["train"]["passes_by_task"]}
    return result


class _TimeLimit(Exception):
    pass


def _evaluate(root, cfg, mark, initial, tasks, tests, judge, cost, save_cost, check_time, worker):
    """每份判题完成即独立落盘。重试复用相同协议、权重、题号和槽位的已完成记录。"""
    output = root / "probe" / f"update-{mark['updates']}"
    output.mkdir(exist_ok=True)
    path = root / "checkpoints" / f"step-{mark['step']}" / "adapter"
    check_time()
    model, tokenizer, device, weights = _load_adapter(cfg, path, mark)
    if initial is None:
        initial = weights
    delta = _delta(weights, initial)
    rows = []
    pending = None

    def grade_and_save(item, destination):
        tr.grade_completion(item, judge, tests[item["task_id"]])
        atomic_json(destination, item)

    for i, job in enumerate(_jobs(cfg["probe"])):
        if pending is not None and pending.done():
            pending.result()
            pending = None
        target = output / f"{i:03d}.json"
        key = dict(job, **mark, protocol=cost["protocol"])
        if target.exists():
            row = _read(target)
            if (any(row.get(k) != v for k, v in key.items()) or row["reward"] not in (0, 1)
                    or row["status"] == "infra_error"):
                raise ValueError(f"已有观测记录不匹配：{target}")
        else:
            check_time()
            tid = job["task_id"]
            row = dict(key, **_decode(model, tokenizer, device, cfg, tasks[tid], job))
            cost["generated"] += 1
            cost["tokens"] += row["completion_tokens"]
            save_cost()
            if worker is None:
                grade_and_save(row, target)
                save_cost()
            else:
                # 只预生成下一份。串行判题，每次仅一个线程使用 SSH 请求和响应流。
                if pending is not None:
                    pending.result()
                pending = worker.submit(grade_and_save, row, target)
        rows.append(row)
    if pending is not None:
        pending.result()
    save_cost()
    return initial, delta, rows


def run_probe(run_dir, *, time_budget_minutes=None, judge=None, overlap_judge=False):
    """训练暂停或结束后独立运行，对已达到的观测点逐个评测。"""
    start = time.perf_counter()
    if time_budget_minutes is not None and not 0 < time_budget_minutes < math.inf:
        raise ValueError("评测预算必须为有限正数")
    root = Path(run_dir)
    cfg = _read(root / "config.json")
    if cfg.get("arm") != "E1" or "probe" not in cfg or cfg.get("format") != "grpo_budget.train/2":
        raise ValueError("只支持启用了 --learnability 的新协议 E1 运行")
    train_cost = _read(root / "cost.json")
    if train_cost["protocol"] != signature(cfg):
        raise ValueError("训练配置与账本不匹配")
    tasks = tr._load_task_inputs().copy()
    tests, _ = tr.load_tests_index()
    tests = tests.copy()
    pool = sorted(cfg.get("pool_ids") or tasks)
    if not set(pool) <= set(tasks):
        raise ValueError("训练题池配置非法")
    if cfg["data_sha256"] != signature([tasks, {t: tests[t] for t in pool}]):
        raise ValueError("训练数据已改变")
    if cfg["probe"] != make_plan(cfg["seed"], pool):
        raise ValueError("观测计划或验证数据已改变")
    validation, valid_tests = load_split("validation")
    tasks.update({int(p["task_id"]): p for p in validation})
    tests.update(valid_tests)

    steps = _read_jsonl(root / "steps.jsonl")
    training = _read(root / "manifest.json")
    if (training["sampling_steps"] != len(steps) or training["elapsed_s"] != train_cost["elapsed_s"]):
        raise ValueError("请在训练正常暂停或结束后再评测")
    marks = checkpoints(root, cfg, steps)
    visits = [(s["step"], s["task_id"]) for s in _read_jsonl(root / "samples.jsonl") if s["slot"] == 0]
    if len(visits) != len(steps)*4:
        raise ValueError("训练访问记录不完整")
    output = root / "probe"
    backend = tr.judge_backend(judge)
    if cfg["judge"] != backend:
        raise ValueError("评测和训练必须使用相同的隔离判题后端")
    protocol = [cfg, backend, environment(), time_budget_minutes]
    if overlap_judge:
        protocol.append("overlap-judge/1")
    key = signature(protocol)
    path = output / "cost.json"
    cost = _read(path) if path.exists() else dict(protocol=key, elapsed_s=0., generated=0, tokens=0)
    if cost["protocol"] != key:
        raise ValueError("评测配置、预算、环境或判题后端已改变，不能混用结果")
    summary_path = output / "summary.json"
    if summary_path.exists():
        saved = _read(summary_path)
        if (saved["protocol"] == key and saved["marks"] == marks and saved["training_s"] == train_cost["elapsed_s"]
                and saved["stop_reason"] != "time_budget"):
            return saved

    previous = cost["elapsed_s"]
    limit = math.inf if time_budget_minutes is None else 60 * time_budget_minutes
    if previous >= limit:
        raise ValueError("累计评测时间预算已耗尽")

    def save_cost():
        cost["elapsed_s"] = previous + time.perf_counter() - start
        atomic_json(path, cost)

    def check_time():
        if previous + time.perf_counter() - start >= limit:
            raise _TimeLimit

    if judge is None:
        require_isolation()
        judge = IsolatedJudge()
    output.mkdir(exist_ok=True)
    save_cost()
    initial, points = None, []
    reason = None if marks[-1]["updates"] == 20 else "waiting_for_updates"
    try:
        for mark in marks:
            with (ThreadPoolExecutor(max_workers=1) if overlap_judge else nullcontext()) as worker:
                initial, delta, rows = _evaluate(root, cfg, mark, initial, tasks, tests, judge,
                                                 cost, save_cost, check_time, worker)
            exposures = Counter(t for step, t in visits if step <= mark["step"])
            paired = _aggregate(rows, points[0] if points else None, exposures)
            grads = [s["grad_norm_preclip"] for s in steps[:mark["step"]] if not s["skipped_no_signal"]]
            point = dict(mark, **paired, delta_l2=delta, zero_gradients=grads.count(0.),
                         max_grad_norm=max(grads, default=None), skipped=mark["step"]-mark["updates"],
                         update_diagnostics=update_diagnostics(steps[:mark["step"]]))
            points.append(point)
            print(f"[probe] 更新 {mark['updates']}，采样步 {mark['step']}，LoRA Δ={delta:.6g}，"
                  f"训练题 {point['train']['passed']}/48，验证 {point['validation']['passed']}/42", flush=True)
            gc.collect()
    except _TimeLimit:
        reason = "time_budget"
    finally:
        save_cost()
    report = dict(run_id=cfg["run_id"], protocol=key, judge=backend, marks=marks, points=points,
                  stop_reason=reason, training_s=train_cost["elapsed_s"], eval_s=cost["elapsed_s"],
                  total_s=train_cost["elapsed_s"] + cost["elapsed_s"], time_budget_minutes=time_budget_minutes,
                  generated=cost["generated"], generated_tokens=cost["tokens"], overlap_judge=overlap_judge)
    atomic_json(summary_path, report)
    return report


def cmd_probe(args):
    try:
        if args.plan:
            plan = make_plan(17 if args.seed is None else args.seed, tr._load_task_inputs())
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        if args.seed is not None:
            raise ValueError("--seed 仅用于 --plan，实际评测必须复用训练配置")
        report = run_probe(args.run_dir, time_budget_minutes=args.time_budget_minutes)
        print(f"[probe] 完成 {len(report['points'])}/3 个观测点，训练 {report['training_s']:.1f}s，"
              f"评测 {report['eval_s']:.1f}s，停止原因 {report['stop_reason']}，"
              f"结果见 {Path(args.run_dir) / 'probe' / 'summary.json'}")
        return 0 if report["stop_reason"] is None else 1
    except (DataError, ValueError, ImportError, RuntimeError, OSError, KeyError) as exc:
        print(f"[probe] 失败：{exc}", file=sys.stderr)
        return 1
