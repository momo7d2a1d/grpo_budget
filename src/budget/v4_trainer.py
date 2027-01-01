"""4.0 第三阶段训练器：APPS 题池 + 共同起点 + 三种选题策略（A 均匀 / B 固定难度 / C 动态难度）。

与 V3 trainer 的关系：复用其 LoRA 构建（_build_policy）、单份生成（_generate_one）、
组内优势/裁剪更新（_update）、RunStore 恢复点与资源账本；本模块只新增 4.0 的数据
（data/apps 冻结题单，task_id 为字符串 apps-tr-<id>）、选题策略与共同起点/分支流程。

流程（计划 4.0 第三阶段）：
- common：从训练池 1,200 题随机抽 32 题（seed 派生），按 4 题/步 × 4 答 训练 8 步，
  三组共用这一份起始状态（权重、优化器、历史、已耗时间）。
- branch：复制 common 的状态后按策略继续到累计时间预算 T（common 已耗时间计入 T）：
  A 均匀：每步从全池等概率抽 4 题（单批不重复，跨批可重复）；
  B 固定难度：每题每次 20% 概率探索未见题，否则按首次 4 答的 p=(k+1)/(n+2) 权重
    w=1−p⁴−(1−p)⁴ 加权抽已见题；
  C 动态难度：探索同 B；用该题最近至多 3 组答案（≤12 答）重估 p 并加权。
  四题全部无奖励差异的批次保留耗时记录、跳过参数更新（与 V3 相同）。
- 每题每组 4 份、全部测试通过得 1 分；生成种子由 (seed, 阶段, 步, 题号, slot) 派生。
"""

from __future__ import annotations

import copy
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

from budget import config, trainer as tr
from budget.apps_judge import load_apps_tests, load_prompts
from budget.data import CONFIGS_DIR, DataError, REPO_ROOT
from budget.judge import parse_candidate_code
from budget.rollout import derive_seed
from budget.run_store import RunStore, adapter_digest, atomic_json, environment, seed_initialization, signature

V4_RUNS_DIR = REPO_ROOT / "runs" / "real"
MODE_COMMON = "common"
STRATEGIES = ("A", "B", "C")
COMMON_TASKS = 32
TASKS_PER_STEP = 4
SAMPLES_PER_TASK = 4
STEP_SAMPLES = TASKS_PER_STEP * SAMPLES_PER_TASK
EXPLORE_RATE = 0.2
RECENT_GROUPS = 3
STRATEGY_LABELS = {"A": "uniform", "B": "fixed_difficulty", "C": "dynamic_difficulty"}

# 便于离线单测替换的薄包装（默认直接用 V3 trainer 的实现）
build_policy = tr._build_policy
generate_one = tr._generate_one
update_step = tr._update
adapter_digest_fn = adapter_digest
make_optimizer = None  # None → torch.optim.AdamW


def task_num(task_id) -> int:
    return int(str(task_id).rsplit("-", 1)[-1])


def load_v4_dataset() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]], str]:
    """返回 (tasks, tests, tests_version)；tasks[tid] 与 V3 的 task_info 同形（prompt/signature）。"""
    prompts = load_prompts("train")
    tests = load_apps_tests("train")
    if set(prompts) != set(tests):
        raise DataError("APPS train 题面与判题记录题号不一致")
    if len(prompts) < TASKS_PER_STEP:
        raise DataError("APPS train 题池不足 4 题")
    versions = {t.get("tests_version") for t in tests.values()}
    if len(versions) != 1:
        raise DataError(f"tests_version 不唯一：{versions}")
    tasks = {tid: {"prompt": r["prompt"], "signature": r["signature"], "kind": r["kind"]}
             for tid, r in prompts.items()}
    return tasks, tests, str(next(iter(versions)))


# ---------------------------------------------------------------------------
# 难度模型（计划 4.0 拟采用的难度计算规则）
# ---------------------------------------------------------------------------


def est_p_first(first_passes: int) -> float:
    """首次 4 答的通过率估计 p=(k+1)/(n+2)，n=4。"""
    return (int(first_passes) + 1) / 6.0


def est_p_recent(groups: list[int]) -> float:
    """最近至多 3 组（每组 4 答）的估计 p=(k+1)/(n+2)。"""
    n = SAMPLES_PER_TASK * len(groups)
    return (sum(groups) + 1) / (n + 2) if n else 0.5


def difficulty_weight(p: float) -> float:
    """权重 1 − p⁴ − (1−p)⁴：p=0.5 时最大（0.875），全对/全错为 0。"""
    return 1.0 - p ** 4 - (1.0 - p) ** 4


def history_p(strategy: str, hist: dict[str, Any]) -> float:
    if strategy == "B":
        return est_p_first(hist["first_passes"])
    if strategy == "C":
        return est_p_recent(hist["recent_groups"])
    raise ValueError(f"策略 {strategy!r} 没有难度模型")


def record_group(histories: dict[str, dict[str, Any]], tid: str, passes: int) -> None:
    """记录一次 4 答组的结果：首次通过数（B 固定用）+ 最近至多 3 组（C 动态用）。"""
    h = histories.get(tid)
    if h is None:
        h = {"visits": 0, "first_passes": int(passes), "recent_groups": []}
        histories[tid] = h
    h["visits"] += 1
    h["recent_groups"] = (list(h["recent_groups"]) + [int(passes)])[-RECENT_GROUPS:]


def draw_common_tasks(seed: int, pool: list[str], k: int = COMMON_TASKS) -> list[str]:
    """从训练池随机抽 k 道不同的起始题（题号排序后抽，结果可复算）。"""
    if k > len(pool) or k <= 0:
        raise ValueError("common_tasks 超出题池大小")
    rng = random.Random(derive_seed(seed, "v4-stage3", "common", k))
    return rng.sample(sorted(pool, key=task_num), k)


def _weighted_pick(rng: random.Random, items: list[str], weights: list[float]) -> str:
    total = sum(weights)
    if total <= 0:
        return items[rng.randrange(len(items))]
    x = rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if x < acc:
            return item
    return items[-1]


def select_tasks(strategy: str, rng: random.Random, pool: list[str],
                 histories: dict[str, dict[str, Any]]) -> list[str]:
    """按策略抽一批 4 道不同的题（单批不重复）。"""
    pool_sorted = sorted(pool, key=task_num)
    if strategy == "A":
        return rng.sample(pool_sorted, TASKS_PER_STEP)
    if strategy not in ("B", "C"):
        raise ValueError(f"未知策略 {strategy!r}")
    unseen = [t for t in pool_sorted if t not in histories]
    seen = [t for t in pool_sorted if t in histories]
    chosen: list[str] = []
    for _ in range(TASKS_PER_STEP):
        avail_unseen = [t for t in unseen if t not in chosen]
        avail_seen = [t for t in seen if t not in chosen]
        if rng.random() < EXPLORE_RATE and avail_unseen:
            pick = avail_unseen[rng.randrange(len(avail_unseen))]
        elif avail_seen:
            weights = [difficulty_weight(history_p(strategy, histories[t])) for t in avail_seen]
            pick = _weighted_pick(rng, avail_seen, weights)
        elif avail_unseen:
            pick = avail_unseen[rng.randrange(len(avail_unseen))]
        else:
            raise RuntimeError("题池已耗尽，无法再抽题")
        chosen.append(pick)
    return chosen


def sample_seed_for(seed: int, phase: str, step: int, tid: str, slot: int) -> int:
    return derive_seed(seed, "v4-stage3-gen", phase, step, tid, slot) % (1 << 63)


# ---------------------------------------------------------------------------
# 判题（APPS 冻结测试记录）
# ---------------------------------------------------------------------------


def judge_record(judge, code: str, record: dict[str, Any]):
    if hasattr(judge, "judge_apps"):
        return judge.judge_apps(code, record)
    if hasattr(judge, "judge_record"):
        return judge.judge_record(code, record)
    raise TypeError(f"判题后端不支持 APPS 记录：{type(judge).__name__}")


def grade_v4_completion(sample: dict[str, Any], judge, test_record: dict[str, Any]) -> None:
    code, sample["parse_mode"] = parse_candidate_code(sample["text"])
    if sample["truncated"]:
        sample.update(status="truncated", reward=0.0, error_code="truncated", judge_elapsed_ms=0.0)
        return
    res = judge_record(judge, code, test_record)
    if res.status == "infra_error" or res.reward not in (0, 1):
        raise RuntimeError(f"判题 infra_error，题 {sample.get('task_id')}，步 {sample.get('step')}，"
                           f"种子 {sample.get('sample_seed')}，{res.error_code}")
    sample.update(status=res.status, reward=float(res.reward),
                  error_code=res.error_code, judge_elapsed_ms=res.elapsed_ms)


class _BudgetExpired(Exception):
    pass


def _public(samples):
    return [{k: v for k, v in row.items() if k != "prompt_ids"} for row in samples]


def _rng_for(seed: int, phase: str) -> random.Random:
    return random.Random(derive_seed(seed, "v4-stage3-select", phase))


def _archive_v4(store, state, model, rngs, expect_extra: dict[str, Any]):
    from tempfile import mkdtemp

    root = store.root / "checkpoints"
    root.mkdir(exist_ok=True)
    target = root / f"step-{state.step}"
    if target.exists():
        return
    with store.measure("save_s"):
        tmp = Path(mkdtemp(prefix=".pending-", dir=root))
        model.save_pretrained(str(tmp / "adapter"))
        payload = {"state": state.to_dict(),
                   "expect": {"histories_sha256": tr.histories_sha256(state.histories),
                              "streams": {k: tr.sampler_fingerprint(r) for k, r in rngs.items()},
                              "adapter_sha256": adapter_digest_fn(model), **expect_extra}}
        (tmp / "state.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
        tmp.rename(target)
    store.flush_cost()


def run_v4_training(
    *,
    mode: str,
    strategy: str | None,
    seed: int,
    run_id: str,
    model_dir: str | Path,
    out_dir: str | Path,
    cfg: dict[str, Any],
    time_budget_minutes: float | None = None,
    common_tasks: int = COMMON_TASKS,
    branch_from: str | Path | None = None,
    resume_from: str | Path | None = None,
    stop_after: int | None = None,
    judge: Any | None = None,
) -> dict[str, Any]:
    import torch

    start = time.perf_counter()
    if mode not in (MODE_COMMON, "branch"):
        raise ValueError(f"未知 mode={mode!r}")
    if mode == "branch":
        if strategy not in STRATEGIES:
            raise ValueError(f"branch 需要 strategy ∈ {STRATEGIES}")
    elif strategy is not None:
        raise ValueError("common 模式不接受 strategy")
    if common_tasks % TASKS_PER_STEP != 0 or common_tasks < TASKS_PER_STEP:
        raise ValueError("common_tasks 必须是 4 的正整数倍")
    if (cfg["blocks_per_update"], cfg["samples_per_block"], cfg["micro_batch_size"]) != (2, 8, 1):
        raise ValueError("当前协议要求每步 2 块、每块 8 份、每次反传 1 份")
    if cfg["lora_dropout"] != 0 or cfg["kl_coef"] != 0 or not 0 < cfg["learning_rate"] < math.inf:
        raise ValueError("当前协议要求 LoRA dropout 与 KL 系数为零，学习率为有限正数")
    if time_budget_minutes is not None and not (0 < time_budget_minutes < math.inf):
        raise ValueError("time_budget_minutes 必须为有限正数")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after 必须为正整数")
    tr.generation_settings(cfg, None, None)  # 校验温度/top-p/top-k

    out_dir = Path(out_dir)
    branch_dir = Path(branch_from) if branch_from is not None else None
    if resume_from is not None and branch_dir is not None:
        branch_dir = None
    if resume_from is None and branch_dir is None:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("运行目录非空，请使用新 run-id 或 --resume，避免覆盖旧实验")

    if judge is None:
        from budget.sandbox import require_isolation
        from budget.apps_judge import AppsJudge

        require_isolation()
        judge = AppsJudge()

    tasks, tests, tests_version = load_v4_dataset()
    pool = sorted(tasks, key=task_num)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "bfloat16" if cfg["bf16"] else "float32"
    seed_initialization(seed)
    load_start = time.perf_counter()
    tokenizer, model, lora = build_policy(model_dir, cfg, dtype, device, seed)
    digest = adapter_digest_fn(model)
    if make_optimizer is not None:
        optimizer = make_optimizer(model, cfg)
    else:
        optimizer = torch.optim.AdamW(tr.trainable_parameters(model).values(), lr=cfg["learning_rate"],
                                      weight_decay=cfg["weight_decay"])
    load_s = time.perf_counter() - load_start
    eos = tr._first_int(getattr(tokenizer, "eos_token_id", None))
    if eos is None:
        eos = tr._first_int(getattr(model.config, "eos_token_id", None))
    if eos is None:
        raise ValueError("未找到 EOS 标记")
    pad = tr._first_int(getattr(tokenizer, "pad_token_id", None))
    settings = tr.generation_settings(cfg, eos, eos if pad is None else pad)

    phase = MODE_COMMON if mode == MODE_COMMON else str(strategy)
    common_plan = draw_common_tasks(seed, pool, common_tasks) if mode == MODE_COMMON else None
    protocol: dict[str, Any] = dict(
        format="grpo_budget_v4.train/1", mode=mode, strategy=strategy, run_id=run_id, seed=seed,
        common_tasks=common_tasks, time_budget_minutes=time_budget_minutes,
        train_config=cfg, generation=settings, initial_adapter_sha256=digest, environment=environment(),
        model_dir=str(Path(model_dir).resolve()), tests_version=tests_version,
        data_sha256=signature([sorted(tasks), tests_version, {t: tasks[t]["prompt"] for t in sorted(tasks)}]),
        chat_template_sha256=signature(getattr(tokenizer, "chat_template", None)),
    )
    if common_plan is not None:
        protocol["common_plan"] = {"tasks": common_plan}

    # ---- 分支：复制 common 状态并按新协议写入恢复点 ----
    branch_source = None
    if branch_dir is not None:
        src = branch_dir.resolve()
        for name in ("config.json", "recovery.pt", "cost.json"):
            if not (src / name).is_file():
                raise ValueError(f"分支源缺少 {name}：{src}")
        src_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
        if src_cfg.get("mode") != MODE_COMMON:
            raise ValueError("branch_from 必须指向 common 运行目录")
        protocol["common_plan"] = src_cfg.get("common_plan")
        protocol["common_tasks"] = src_cfg.get("common_tasks", protocol["common_tasks"])
        payload = torch.load(src / "recovery.pt", map_location="cpu", weights_only=True)
        src_state = payload.get("state", {})
        expected_steps = (src_cfg.get("common_tasks", COMMON_TASKS)) // TASKS_PER_STEP
        if int(src_state.get("step", 0)) != expected_steps:
            raise ValueError(f"分支源共同起点未完成：step={src_state.get('step')}，期望 {expected_steps}")
        for key in ("format", "seed", "model_dir", "data_sha256", "tests_version",
                    "chat_template_sha256", "train_config", "generation"):
            if src_cfg.get(key) != protocol.get(key):
                raise ValueError(f"分支源配置不匹配：{key}")
        if src_cfg.get("common_plan") != protocol.get("common_plan"):
            raise ValueError("分支源共同题单不匹配")
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("分支运行目录必须不存在或为空")
        shutil.copytree(src, out_dir)
        branch_source = {"source_run_id": src_cfg.get("run_id"),
                         "source_protocol": payload.get("protocol"),
                         "boundary_step": int(src_state["step"])}
        protocol["branch_from"] = branch_source
        new_key = signature(protocol)
        # 重写 recovery 的协议键并把策略随机流重置为本策略的初始状态
        branch_rngs = {"sampler": _rng_for(seed, phase)}
        payload["protocol"] = new_key
        payload["rngs"] = {k: r.getstate() for k, r in branch_rngs.items()}
        tmp_rec = out_dir / "recovery.pt.tmp"
        torch.save(payload, tmp_rec)
        tmp_rec.replace(out_dir / "recovery.pt")
        cost_data = json.loads((out_dir / "cost.json").read_text(encoding="utf-8"))
        cost_data["protocol"] = new_key
        atomic_json(out_dir / "cost.json", cost_data)
        for stale in ("manifest.json", "train_summary.json"):
            if (out_dir / stale).exists():
                (out_dir / stale).unlink()
        atomic_json(out_dir / "config.json", protocol)
        resume_from = out_dir
        if time_budget_minutes is not None and cost_data.get("elapsed_s", 0) >= time_budget_minutes * 60:
            raise ValueError("累计时间预算已被 common 阶段耗尽（common 耗时计入每组预算）")
        print(f"[v4] 分支 {strategy}({STRATEGY_LABELS[strategy]}) 自 {branch_source['source_run_id']} "
              f"step={branch_source['boundary_step']}，已耗 {cost_data.get('elapsed_s', 0):.1f}s", flush=True)

    if resume_from is not None:
        if not (out_dir / "recovery.pt").is_file() or not (out_dir / "cost.json").is_file():
            raise ValueError("缺少恢复点或资源账本，无法续跑")
        saved_cfg_path = out_dir / "config.json"
        if saved_cfg_path.is_file():
            saved_cfg = json.loads(saved_cfg_path.read_text(encoding="utf-8"))
            if saved_cfg.get("branch_from"):
                protocol["branch_from"] = saved_cfg["branch_from"]
            if protocol.get("common_plan") is None and saved_cfg.get("common_plan"):
                protocol["common_plan"] = saved_cfg["common_plan"]
                protocol["common_tasks"] = saved_cfg.get("common_tasks", protocol["common_tasks"])
        spent = json.loads((out_dir / "cost.json").read_text(encoding="utf-8"))
        if time_budget_minutes is not None and spent.get("elapsed_s", 0) >= time_budget_minutes * 60:
            raise ValueError("累计时间预算已经耗尽，不再加载模型")

    deadline = time_budget_minutes * 60 if time_budget_minutes is not None else math.inf
    store = RunStore(out_dir, resume_from, protocol, start)
    store.cost["load_s"] += load_s
    rngs = {"sampler": _rng_for(seed, phase)}
    common_step_limit = common_tasks // TASKS_PER_STEP if mode == MODE_COMMON else None

    if resume_from is not None:
        with store.measure("restore_s"):
            state = tr.TrainState.from_dict(store.restore(model, optimizer, rngs))
        print(f"[v4] 恢复 step={state.step} 更新={state.optimizer_updates} 已耗 {store.elapsed():.1f}s", flush=True)
    else:
        state = tr.TrainState(arm=f"v4-{phase}", seed=seed, updates_total=0)
        state.histories = {}
        state.history_done = True
        if mode == "branch":
            state.history_done = True
        atomic_json(out_dir / "config.json", protocol)
        store.commit(state, model, optimizer, rngs)
    store.flush_cost()
    print(f"[v4] {phase} seed={seed} lr={cfg['learning_rate']:g} 初始化={digest[:16]} 生成={settings}", flush=True)

    reason = None
    session_step = state.step

    def check_time():
        if store.elapsed() >= deadline:
            raise _BudgetExpired

    try:
        while True:
            if stop_after is not None and state.step >= stop_after:
                reason = "stop_after"
                break
            if common_step_limit is not None and state.step >= common_step_limit:
                reason = "common_done"
                break
            check_time()
            step = state.step + 1
            if mode == MODE_COMMON:
                order = protocol["common_plan"]["tasks"]
                step_tasks = order[(step - 1) * TASKS_PER_STEP: step * TASKS_PER_STEP]
            else:
                step_tasks = select_tasks(str(strategy), rngs["sampler"], pool, state.histories)
            initial_state = rngs["sampler"].getstate()
            samples: list[dict[str, Any]] = []
            try:
                for i, tid in enumerate(step_tasks):
                    chat_text = tr._render_chat(tokenizer, tasks[tid], bool(cfg["enable_thinking"]))
                    gid = f"v4-{phase}-s{step:03d}-t{i}"
                    for slot in range(SAMPLES_PER_TASK):
                        check_time()
                        seed_s = sample_seed_for(seed, phase, step, tid, slot)
                        with store.measure("gen_s"):
                            sample = generate_one(model, tokenizer, chat_text, seed_s, settings, device)
                        store.cost["generated"] += 1
                        store.cost["tokens"] += sample["completion_tokens"]
                        store.flush_cost()
                        sample.update(stage=phase, step=step, task_id=tid, slot=slot, sample_seed=seed_s,
                                      policy_version=state.optimizer_updates,
                                      sample_uid=f"{gid}-s{slot}", group_id=gid, visit_id=gid,
                                      select_reason=("common_start" if mode == MODE_COMMON
                                                     else STRATEGY_LABELS[str(strategy)]),
                                      append_reason="disabled", candidates=step_tasks)
                        with store.measure("judge_s"):
                            grade_v4_completion(sample, judge, tests[tid])
                        samples.append(sample)
            except _BudgetExpired:
                rngs["sampler"].setstate(initial_state)
                raise
            # 本步四题的历史与更新
            histories = copy.deepcopy(state.histories)
            passes_by_task = {}
            for i, tid in enumerate(step_tasks):
                group = [s for s in samples if s["task_id"] == tid]
                passes = int(sum(s["reward"] for s in group))
                passes_by_task[tid] = passes
                record_group(histories, tid, passes)
            before = store.cost.copy()
            version = state.optimizer_updates
            with store.measure("update_s"):
                info = update_step(model, optimizer, samples, cfg, device, version)
            state.histories = histories
            state.step += 1
            state.blocks_total += 2
            state.samples_total += len(samples)
            state.passes_total += int(info["passes"])
            if info["skipped_no_signal"]:
                state.skipped_no_signal += 1
            else:
                state.optimizer_updates += 1
            if device == "cuda":
                store.cost["peak_vram_bytes"] = max(store.cost["peak_vram_bytes"],
                                                    torch.cuda.max_memory_allocated())
            row = dict(
                step=state.step, phase=phase, mode=mode, strategy=strategy,
                tasks=step_tasks, passes_by_task=passes_by_task,
                optimizer_updates=state.optimizer_updates, skipped_total=state.skipped_no_signal,
                action=("training_step" if info["skipped_no_signal"] else "optimizer_updated"),
                samples=len(samples), passes=int(info["passes"]), groups=int(info.get("groups", 4)),
                mixed_groups=int(info.get("mixed_groups", 0)),
                reward_mean=info.get("reward_mean"), grad_norm_preclip=info.get("grad_norm_preclip"),
                loss=info.get("loss"),
                elapsed_s=store.elapsed(),
                **{k: store.cost[k] - before[k] for k in ("gen_s", "judge_s", "update_s")},
                histories_size=len(state.histories),
            )
            info.update(step=state.step, strategy_version=f"v4-{STRATEGY_LABELS.get(str(strategy), 'common')}",
                        policy_version=version)
            store.append("samples.jsonl", _public(samples))
            store.append("steps.jsonl", [row])
            store.commit(state, model, optimizer, rngs)
            if state.step % int(cfg["checkpoint_every"]) == 0:
                _archive_v4(store, state, model, rngs, {"mode": mode, "strategy": strategy})
            print(f"[v4] {phase} 采样步 {state.step} | 更新 {state.optimizer_updates} | "
                  f"通过 {row['passes']}/16 | 混合组 {row['mixed_groups']}/4 | "
                  f"累计 {store.elapsed():.1f}s | 题 {step_tasks}", flush=True)
    except _BudgetExpired:
        reason = "time_budget"
    except BaseException as exc:  # noqa: BLE001
        store.flush_cost()
        store.append("interruptions.jsonl", [dict(session=store.cost["sessions"], error=type(exc).__name__,
                                                  detail=str(exc)[:300], elapsed_s=store.cost["elapsed_s"],
                                                  generated=store.cost["generated"])])
        raise

    if state.step:
        _archive_v4(store, state, model, rngs, {"mode": mode, "strategy": strategy})
    store.flush_cost()
    timing = {k: round(store.cost[k], 6) for k in ("load_s", "restore_s", "save_s", "gen_s", "judge_s", "update_s")}
    timing["wall_s"] = store.cost["elapsed_s"]
    summary = dict(
        mode=mode, strategy=strategy, strategy_label=STRATEGY_LABELS.get(str(strategy), "common"),
        phase=phase, run_id=run_id, seed=seed, stop_reason=reason,
        sampling_steps=state.step, optimizer_updates=state.optimizer_updates,
        skipped_no_signal=state.skipped_no_signal,
        samples_total=state.samples_total, passes_total=state.passes_total,
        pass_rate=(state.passes_total / state.samples_total) if state.samples_total else None,
        covered_tasks=len(state.histories),
        mixed_groups_last=None,
        elapsed_s=store.cost["elapsed_s"],
        time_budget_minutes=time_budget_minutes,
        peak_vram_bytes=store.cost["peak_vram_bytes"],
        timings=timing,
        common_tasks=common_tasks,
        common_plan=(protocol.get("common_plan") or {}).get("tasks"),
        branch_from=branch_source,
    )
    manifest = dict(summary, format="grpo_budget_v4.run.manifest/1", kind="real", run_type="train",
                    run_id=run_id, initial_adapter_sha256=digest,
                    final_adapter_sha256=adapter_digest_fn(model),
                    environment=protocol["environment"], generation=settings, lora=lora,
                    tests_version=tests_version, data_sha256=protocol["data_sha256"],
                    ledger=dict(generated=store.cost["generated"], tokens=store.cost["tokens"],
                                samples_total=state.samples_total,
                                uncommitted_samples=store.cost["generated"] - state.samples_total))
    atomic_json(out_dir / "manifest.json", manifest)
    atomic_json(out_dir / "train_summary.json", summary)
    return {"state": state, "manifest": manifest, "summary": summary}


def config_for_v4(model_dir: str | Path | None = None, learning_rate: float | None = None,
                  max_new_tokens: int | None = None) -> dict[str, Any]:
    """读 train.toml 并套用 4.0 第三阶段固定项（lr 5e-5、384 token 等可显式覆盖）。"""
    cfg = config.load_config(CONFIGS_DIR / "train.toml")
    if learning_rate is not None:
        cfg["learning_rate"] = float(learning_rate)
    if max_new_tokens is not None:
        cfg["max_new_tokens"] = int(max_new_tokens)
    cfg["enable_thinking"] = False
    return cfg
