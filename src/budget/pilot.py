"""10 题预实验（文档 06 节；S1-2 实现）。

首轮只测生成、判题和成本，不更新权重。两条命令：

1. `python -m budget pilot --tasks 10 --dry-run`
   只输出题号、预算和环境检查（不联网、不加载模型），本机也能跑；
2. `python -m budget pilot --tasks 10 --run-id pilot10 --execute`
   真实生成：用 RealRollout 逐题逐批生成，写入 runs/real/<run-id>/：
   - config.json        解析后的参数（题号、批数/份数、解码参数、模型 id/revision）
   - manifest.json      预算与实测（token 数、截断数）、生成配置（模板 hash、eos）、
                        提示样例、数据版本、加载/生成/写盘耗时、峰值显存
   - generations.jsonl  每份样本一行：attempt_id、题号、批号（1..3）、序号（0..3）、
                        sample_seed、prompt_tokens、completion_tokens、truncated、
                        stop_reason、elapsed_ms、text（原始生成，不入库）
   - metrics.csv        每（题, 批）一行：份数、截断数、token 数、生成耗时

账目口径（validate_pilot_generations）：
- 每题恰有 batches_per_task 批，批号 1..B 完整且无重复；
- 每批的 slot 恰是 0..copies_per_batch-1；attempt_id 唯一；
- 总份数 = 题数 × 批数 × 份数；没有题号以外的记录。
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from budget import config
from budget.data import CONFIGS_DIR, DATA_DIR, REPO_ROOT, DataError
from budget.rollout import RealRollout

# 真实运行目录：runs/real/<run-id>/（模拟运行在 runs/sim/，两者互不覆盖）
REAL_RUNS_DIR = REPO_ROOT / "runs" / "real"

# 训练题面（prepare 的产出；文件顺序 = seed 1224 打乱后的训练顺序）
PROMPTS_TRAIN = DATA_DIR / "prompts" / "train.jsonl"

# --run-id 只允许安全字符，防止写到运行根目录之外
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

# metrics.csv 的列（每（题, 批）一行）
METRIC_COLUMNS = ["task_id", "batch", "samples", "truncated", "total_tokens", "gen_ms_sum"]


# ---------------------------------------------------------------------------
# 题面、预算、环境检查（dry-run 用）
# ---------------------------------------------------------------------------


def load_prompt_rows(prompts_train: str | Path = PROMPTS_TRAIN) -> list[dict[str, Any]]:
    """读训练题面记录（task_id / prompt / signature），保持文件中的打乱顺序。"""
    path = Path(prompts_train)
    if not path.exists():
        raise DataError(f"找不到 {path}；先运行 python -m budget prepare")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def plan_budget(tasks: int, cfg: dict[str, Any]) -> dict[str, int]:
    """按配置算预实验预算：批数、份数、生成 token 上限（文档 06 节）。"""
    batches = tasks * int(cfg["batches_per_task"])
    samples = batches * int(cfg["copies_per_batch"])
    max_tokens = samples * int(cfg["max_new_tokens"])
    return {"tasks": tasks, "batches": batches, "samples": samples, "max_tokens": max_tokens}


def environment_report(model_dir: str | Path | None = None) -> list[dict[str, str]]:
    """dry-run 的环境检查：python / torch / cuda / transformers / 模型目录。

    只做检查、不加载模型；本机没装 torch 时如实报告 missing（不影响 dry-run 退出码）。
    返回 [{"item", "status", "detail"}, ...]。
    """
    report: list[dict[str, str]] = []
    report.append({"item": "python", "status": "ok", "detail": platform.python_version()})

    if importlib.util.find_spec("torch") is None:
        report.append({
            "item": "torch", "status": "missing",
            "detail": '未安装（云端需 python -m pip install -e ".[train]"）',
        })
        report.append({"item": "cuda", "status": "unknown", "detail": "取决于 torch"})
    else:
        import torch  # 只有真装了才导入查询
        report.append({"item": "torch", "status": "ok", "detail": str(torch.__version__)})
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
            report.append({"item": "cuda", "status": "ok", "detail": f"{name}，{total_gb:.1f} GB"})
        else:
            report.append({"item": "cuda", "status": "missing", "detail": "torch.cuda.is_available() 为 False"})

    if importlib.util.find_spec("transformers") is None:
        report.append({"item": "transformers", "status": "missing", "detail": "未安装（Qwen3.5 需要 v5）"})
    else:
        report.append({
            "item": "transformers", "status": "ok",
            "detail": importlib.metadata.version("transformers"),
        })

    if model_dir is None:
        report.append({"item": "model_dir", "status": "info", "detail": "未指定 --model-dir"})
    else:
        path = Path(model_dir)
        if not path.exists():
            report.append({"item": "model_dir", "status": "missing", "detail": f"{path} 不存在"})
        else:
            weights = sorted(path.glob("*.safetensors"))
            missing = [name for name in ("config.json", "tokenizer.json") if not (path / name).exists()]
            if missing or not weights:
                need = missing + ([] if weights else ["*.safetensors"])
                report.append({"item": "model_dir", "status": "missing", "detail": f"缺文件：{need}"})
            else:
                size_gb = sum(f.stat().st_size for f in weights) / 2**30
                report.append({"item": "model_dir", "status": "ok", "detail": f"{path}，权重 {size_gb:.2f} GB"})
    return report


def _data_summary() -> dict[str, Any]:
    """从 data/manifest.json 摘出数据版本，写进预实验 manifest（没有就返回空）。"""
    path = DATA_DIR / "manifest.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    dataset = data.get("dataset", {})
    files = data.get("files", {})
    return {
        "dataset_revision": dataset.get("revision"),
        "raw_sha256": dataset.get("raw_sha256"),
        "prompts_train_sha256": (files.get("prompts/train.jsonl") or {}).get("sha256"),
    }


# ---------------------------------------------------------------------------
# 账目核对
# ---------------------------------------------------------------------------


def validate_pilot_generations(
    records: list[dict[str, Any]],
    task_ids: list[int],
    batches_per_task: int,
    copies_per_batch: int,
) -> list[str]:
    """核对预实验账目：返回问题列表（空列表 = 账目平）。

    检查项：
    1. attempt_id 唯一；
    2. 总份数 = 题数 × 批数 × 份数，且不出现题号以外的记录；
    3. 每题恰有 batches_per_task 批，批号 1..B 完整且无重复；
    4. 每批的 slot 恰是 0..copies_per_batch-1（批内不重不漏）。
    """
    issues: list[str] = []

    counts = Counter(r["attempt_id"] for r in records)
    dup = sorted(k for k, c in counts.items() if c > 1)
    if dup:
        issues.append(f"attempt_id 重复：{dup[:5]}")

    expected_total = len(task_ids) * batches_per_task * copies_per_batch
    if len(records) != expected_total:
        issues.append(f"总份数 {len(records)} != 题数×批数×份数 = {expected_total}")

    extra = sorted({r["task_id"] for r in records} - set(task_ids))
    if extra:
        issues.append(f"出现题号以外的记录：{extra[:5]}")

    by_task: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_task[r["task_id"]].append(r)
    for tid in task_ids:
        recs = by_task.get(tid, [])
        batches = sorted({r["batch"] for r in recs})
        if batches != list(range(1, batches_per_task + 1)):
            issues.append(f"题 {tid} 批次编号不完整或重复：{batches}")
        for b in range(1, batches_per_task + 1):
            slots = sorted(r["slot"] for r in recs if r["batch"] == b)
            if slots != list(range(copies_per_batch)):
                issues.append(f"题 {tid} 第 {b} 批的序号不完整：{slots}")
    return issues


# ---------------------------------------------------------------------------
# 预实验生成主循环（rollout 可替换，便于离线测试）
# ---------------------------------------------------------------------------


def run_pilot(
    rollout: Any,
    task_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    out_dir: str | Path,
    *,
    run_id: str,
    timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    """跑预实验的生成环节并落盘（不加载模型：rollout 由调用方给出）。

    参数:
        rollout:   生成器对象（RealRollout 或测试替身），需有 generate(task_id, batch_idx0, slot)。
        task_rows: 参与本次预实验的题面记录（task_id / prompt / signature）。
        cfg:       configs/pilot.toml 解析后的配置。
        out_dir:   本次运行的输出目录（runs/real/<run-id>/）。
        run_id:    运行编号（写进 config/manifest）。
        timings:   调用方测好的耗时（如 {"load_s": ...}），会与生成/写盘耗时合并。

    返回 {"records", "metric_rows", "config", "manifest"}。
    异常: ValueError——账目不平（缺批、重复、超 token 上限等）。
    """
    task_ids = [int(r["task_id"]) for r in task_rows]
    batches_per_task = int(cfg["batches_per_task"])
    copies = int(cfg["copies_per_batch"])
    max_new_tokens = int(cfg["max_new_tokens"])
    seed = int(cfg["base_seed"])

    # ---- 逐题 -> 逐批 -> 逐份生成 ----
    records: list[dict[str, Any]] = []
    gen_wall_start = time.perf_counter()
    for row in task_rows:
        tid = int(row["task_id"])
        truncated_n = 0
        for batch_idx in range(batches_per_task):          # 0 起：用于派生种子
            for slot in range(copies):
                sample = rollout.generate(tid, batch_idx, slot)
                if sample.truncated:
                    truncated_n += 1
                records.append({
                    "attempt_id": f"t{tid}-b{batch_idx + 1}-s{slot}",
                    "task_id": tid,
                    "batch": batch_idx + 1,                # 1..3（人类可读）；种子用 0 起的 batch_idx
                    "slot": slot,                          # 0..3 批内序号
                    "sample_seed": sample.sample_seed,
                    "prompt_tokens": sample.prompt_tokens,
                    "completion_tokens": sample.completion_tokens,
                    "truncated": sample.truncated,
                    "stop_reason": "max_new_tokens" if sample.truncated else "eos",
                    "elapsed_ms": sample.elapsed_ms,
                    "text": sample.text,                   # 原始生成：只在 runs/real 落盘，不入库
                })
        print(
            f"[pilot] 题 {tid}：{batches_per_task} 批 × {copies} 份完成（截断 {truncated_n}）",
            flush=True,
        )
    gen_wall_s = time.perf_counter() - gen_wall_start

    # ---- 账目核对（不平直接报错，不写成功产物）----
    issues = validate_pilot_generations(records, task_ids, batches_per_task, copies)
    if any(int(r["completion_tokens"]) > max_new_tokens for r in records):
        issues.append(f"有样本的生成长度超过上限 {max_new_tokens}")
    if issues:
        raise ValueError("预实验账目不平：" + "；".join(issues))

    # ---- 每（题, 批）汇总 ----
    metric_rows: list[dict[str, Any]] = []
    for tid in task_ids:
        for b in range(1, batches_per_task + 1):
            recs = [r for r in records if r["task_id"] == tid and r["batch"] == b]
            metric_rows.append({
                "task_id": tid,
                "batch": b,
                "samples": len(recs),
                "truncated": sum(1 for r in recs if r["truncated"]),
                "total_tokens": sum(int(r["completion_tokens"]) for r in recs),
                "gen_ms_sum": round(sum(float(r["elapsed_ms"]) for r in recs), 2),
            })

    total_tokens = sum(int(r["completion_tokens"]) for r in records)
    truncated_total = sum(1 for r in records if r["truncated"])

    # ---- 组装 config / manifest ----
    budget_plan = plan_budget(len(task_rows), cfg)
    config_doc: dict[str, Any] = {
        "command": "pilot",
        "run_id": run_id,
        "tasks": len(task_rows),
        "task_ids": task_ids,
        "batches_per_task": batches_per_task,
        "copies_per_batch": copies,
        "max_new_tokens": max_new_tokens,
        "temperature": float(cfg["temperature"]),
        "top_p": float(cfg["top_p"]),
        "top_k": int(cfg["top_k"]),
        "enable_thinking": bool(cfg["enable_thinking"]),
        "seed": seed,
        "model": {
            "id": cfg["model_id"],
            "revision": cfg["model_revision"],
            "dtype": cfg["dtype"],
        },
    }

    generation_desc: dict[str, Any] = rollout.describe() if hasattr(rollout, "describe") else {}
    prompt_sample: dict[str, Any] | None = None
    if hasattr(rollout, "render_chat_text") and task_rows:
        first_id = task_ids[0]
        prompt_sample = {"task_id": first_id, "chat_text": rollout.render_chat_text(first_id)}
    peak_vram = int(rollout.peak_vram_bytes()) if hasattr(rollout, "peak_vram_bytes") else 0

    merged_timings: dict[str, float] = {**(timings or {}), "generate_wall_s": round(gen_wall_s, 3)}
    manifest: dict[str, Any] = {
        "format": "grpo_budget.run.manifest/1",
        "run_type": "pilot",
        "kind": "real",
        "run_id": run_id,
        "task_ids": task_ids,
        "data": _data_summary(),
        "budget": {
            "batches": budget_plan["batches"],
            "samples": budget_plan["samples"],
            "max_tokens_cap": budget_plan["max_tokens"],
            "actual_tokens": total_tokens,
            "truncated": truncated_total,
        },
        "generation": generation_desc,
        "prompt_sample": prompt_sample,
        "timings": merged_timings,
        "peak_vram_bytes": peak_vram,
        "ledger_balanced": True,
        "counts": {"generations": len(records), "metric_rows": len(metric_rows)},
        "files": {
            "config": "config.json",
            "generations": "generations.jsonl",
            "metrics": "metrics.csv",
        },
    }

    # ---- 写盘 ----
    write_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(config_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    (out_dir / "generations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in metric_rows:
            writer.writerow(row)
    write_s = time.perf_counter() - write_start
    manifest["timings"]["write_s"] = round(write_s, 3)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"records": records, "metric_rows": metric_rows, "config": config_doc, "manifest": manifest}


# ---------------------------------------------------------------------------
# CLI 入口：python -m budget pilot
# ---------------------------------------------------------------------------


def cmd_pilot(args: argparse.Namespace) -> int:
    """`python -m budget pilot` 的入口。

    --dry-run：只打印题号、预算和环境检查（不联网、不加载模型）。
    --execute：真实生成，写入 runs/real/<run-id>/（需要 --model-dir 与 GPU 环境）。
    参数非法、缺依赖/缺模型或账目不平：打印原因并返回 1。
    """
    try:
        cfg = config.load_config(CONFIGS_DIR / "pilot.toml")
        tasks = int(args.tasks)
        if tasks < 1:
            raise ValueError(f"--tasks 必须 >= 1，收到 {tasks}")
        rows = load_prompt_rows()
        if tasks > len(rows):
            raise ValueError(f"--tasks {tasks} 超过训练题数 {len(rows)}")
        task_rows = rows[:tasks]
        budget_plan = plan_budget(tasks, cfg)

        if args.dry_run:
            print(f"[pilot] dry-run：预实验 {tasks} 题（不加载模型、不生成）")
            print(f"[pilot] 题号：{[int(r['task_id']) for r in task_rows]}")
            print(
                f"[pilot] 预算：{tasks} 题 × {cfg['batches_per_task']} 批 × {cfg['copies_per_batch']} 份"
                f" = {budget_plan['samples']} 份；生成 token 上限 {budget_plan['max_tokens']:,}"
            )
            print(
                f"[pilot] 参数：model={cfg['model_id']}@{cfg['model_revision'][:12]}"
                f" dtype={cfg['dtype']} thinking={cfg['enable_thinking']}"
                f" temp={cfg['temperature']} top_p={cfg['top_p']} top_k={cfg['top_k']}"
                f" max_new_tokens={cfg['max_new_tokens']} seed={cfg['base_seed']}"
            )
            print("[pilot] 环境：")
            for item in environment_report(args.model_dir):
                print(f"  {item['item']:<14}{item['status']:<9}{item['detail']}")
            return 0

        # ---- execute：真实生成 ----
        if not args.run_id:
            raise ValueError("--execute 需要 --run-id（如 pilot10）")
        if not _RUN_ID_RE.fullmatch(args.run_id):
            raise ValueError(f"--run-id 只允许字母数字和 _.-：{args.run_id!r}")
        if not args.model_dir:
            raise ValueError("--execute 需要 --model-dir（Qwen3.5-2B 权重目录）")
        out_root = Path(args.out_root) if args.out_root else REAL_RUNS_DIR
        out_dir = out_root / args.run_id
        task_inputs = {
            int(r["task_id"]): {"prompt": r["prompt"], "signature": r["signature"]}
            for r in task_rows
        }
        # 加载模型（耗时单独记）
        load_start = time.perf_counter()
        rollout = RealRollout(
            args.model_dir,
            task_inputs,
            seed=int(cfg["base_seed"]),
            max_new_tokens=int(cfg["max_new_tokens"]),
            temperature=float(cfg["temperature"]),
            top_p=float(cfg["top_p"]),
            top_k=int(cfg["top_k"]),
            dtype=cfg["dtype"],
            enable_thinking=bool(cfg["enable_thinking"]),
        )
        load_s = time.perf_counter() - load_start
        result = run_pilot(
            rollout, task_rows, cfg, out_dir,
            run_id=args.run_id, timings={"load_s": round(load_s, 3)},
        )
    except (config.ConfigError, DataError, ValueError, ImportError, RuntimeError) as exc:
        print(f"[pilot] 失败：{exc}", file=sys.stderr)
        return 1

    m = result["manifest"]
    b = m["budget"]
    t = m["timings"]
    print(f"[pilot] 完成：{tasks} 题 / {b['batches']} 批 / {b['samples']} 份 -> {out_dir}")
    print(f"[pilot] token：实际 {b['actual_tokens']:,} / 上限 {b['max_tokens_cap']:,}；截断 {b['truncated']} 份")
    print(
        f"[pilot] 耗时：加载 {t.get('load_s', 0.0):.1f} s，生成 {t['generate_wall_s']:.1f} s，"
        f"写盘 {t['write_s']:.2f} s；峰值显存 {m['peak_vram_bytes'] / 2**30:.2f} GB"
    )
    print(f"[pilot] 下一步：python -m budget judge --run-id {args.run_id} --backend isolated")
    return 0
