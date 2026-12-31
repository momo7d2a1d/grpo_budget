"""V3 第二阶段。可直接在 GPU 主机运行，也可由本机通过 SSH 启动并承担隔离判题。"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from budget import config, trainer as tr
from budget.data import DataError
from budget.probe import make_plan, run_probe
from budget.sandbox import require_isolation
from budget.ssh_judge import PROBE, StdioJudge, serve


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "smoke", "train", "probe", "eval"])
    p.add_argument("--model-dir", default="/root/autodl-tmp/models/Qwen3.5-2B")
    p.add_argument("--run-id", default="v3-e1-s17")
    p.add_argument("--seed", type=int, default=17, help="训练与观测随机种子（默认 17；probe 读取运行配置）")
    p.add_argument("--minutes", type=float, help="累计训练或独立评测分钟数，续跑保持原值")
    p.add_argument("--resume", action="store_true", help="续跑原训练目录")
    p.add_argument("--updates", type=int, default=20, help="目标优化器更新次数（默认 20；第三阶段用大值配合 --stop-after）")
    p.add_argument("--stop-after", type=int, help="达到第 N 个采样步后停止（包含无信号步）")
    p.add_argument("--max-blocks", type=int, help="预算块上限（默认取 train.toml）")
    p.add_argument("--no-probe", action="store_true", help="关闭 20 次更新的可学习性观测（第三阶段/长跑用）")
    p.add_argument("--branch-from", help="从已完成首轮覆盖的运行目录分支（可传 run-id 或绝对路径）")
    p.add_argument("--step", type=int, help="eval 动作要评测的检查点采样步")
    p.add_argument("--split", choices=["validation", "test", "external"], default="validation",
                   help="eval 动作的评测划分（默认 validation）")
    p.add_argument("--base", action="store_true", help="eval 动作评测基座（不加载 adapter）")
    p.add_argument("--overlap-judge", action="store_true", help="评测期间在判题时生成下一份，仍逐份隔离判题")
    p.add_argument("--extended-total-minutes", type=float,
                   help="获准延长训练时显式设置新的累计分钟数，保留 --minutes 原值和历史耗时")
    p.add_argument("--pool-ids", help="仅诊断：逗号分隔的训练题号子集（少量题重复训练）；采样、配置与观测都只用这些题")
    p.add_argument("--learning-rate", type=float, help="覆盖 train.toml 的 learning_rate（单列实验，写入生效配置）")
    p.add_argument("--strategy", choices=["uniform", "coverage_uniform", "coverage_fixed"], default="uniform",
                   help="选题策略：uniform（默认）/ coverage_uniform / coverage_fixed")
    p.add_argument("--ssh", help="由本机发起连接，例如 root@host 或 SSH 配置别名")
    p.add_argument("--port", type=int, help="SSH 端口，默认使用 SSH 配置")
    p.add_argument("--remote-dir", default="/root/autodl-tmp/grpo_budget_v3")
    p.add_argument("--remote-python", default="python")
    p.add_argument("--stdio", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.action in {"smoke", "train", "probe"} and (a.minutes is None or not 0 < a.minutes < float("inf")):
        p.error("请通过 --minutes 指定本次阶段的累计时间上限")
    if a.resume and a.action not in {"train", "smoke"}:
        p.error("--resume 只用于训练和试跑")
    if a.overlap_judge and a.action != "probe":
        p.error("--overlap-judge 仅用于独立评测")
    if a.extended_total_minutes is not None:
        if a.action != "train" or not a.resume or not a.minutes < a.extended_total_minutes < float("inf"):
            p.error("扩展总时间仅用于 train --resume 且需大于原 --minutes")
    if a.pool_ids and a.action not in {"train", "smoke"}:
        p.error("--pool-ids 仅用于 train/smoke 诊断")
    if a.learning_rate is not None and (a.action not in {"train", "smoke"} or not 0 < a.learning_rate < float("inf")):
        p.error("--learning-rate 仅用于 train/smoke 且必须为有限正数")
    if a.seed < 0:
        p.error("--seed 必须为非负整数")
    if a.strategy != "uniform" and a.action not in {"train", "smoke"}:
        p.error("--strategy 仅用于 train/smoke")
    if a.updates < 1 or (a.stop_after is not None and a.stop_after < 1) or (a.max_blocks is not None and a.max_blocks < 1):
        p.error("--updates/--stop-after/--max-blocks 必须为正整数")
    if a.no_probe and a.action not in {"train", "smoke"}:
        p.error("--no-probe 仅用于 train/smoke")
    if a.branch_from and a.action not in {"train", "smoke"}:
        p.error("--branch-from 仅用于 train/smoke")
    if a.split != "validation" and a.action != "eval":
        p.error("--split 仅用于 eval")
    if a.base and a.action != "eval":
        p.error("--base 仅用于 eval")
    if a.action == "eval" and not a.base and (a.step is None or a.step < 1):
        p.error("eval 需要正整数 --step（或 --base）")
    if a.action == "eval" and a.base and a.step is not None:
        p.error("--base 不能与 --step 同时使用")
    if a.step is not None and a.action != "eval":
        p.error("--step 仅用于 eval")
    if not tr._RUN_ID_RE.fullmatch(a.run_id):
        p.error("无效的运行编号")
    if a.ssh and (a.stdio or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", a.ssh)):
        p.error("无效的 SSH 主机或参数冲突")
    if a.port is not None and (not a.ssh or not 1 <= a.port <= 65535):
        p.error("请配合 --ssh 指定有效端口")
    return a


def ssh_command(a):
    remote = [a.remote_python, "-u", "scripts/e1.py", a.action, "--stdio",
              "--model-dir", a.model_dir, "--run-id", a.run_id]
    if a.minutes is not None:
        remote.extend(["--minutes", str(a.minutes)])
    if a.resume:
        remote.append("--resume")
    if a.overlap_judge:
        remote.append("--overlap-judge")
    if a.extended_total_minutes is not None:
        remote.extend(["--extended-total-minutes", str(a.extended_total_minutes)])
    if a.pool_ids:
        remote.extend(["--pool-ids", a.pool_ids])
    if a.learning_rate is not None:
        remote.extend(["--learning-rate", str(a.learning_rate)])
    command = ["ssh", "-T", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    if a.port:
        command.extend(["-p", str(a.port)])
    return [*command, a.ssh, "cd -- " + shlex.quote(a.remote_dir) + " && " + shlex.join(remote)]


def check_weights(folder):
    """离线检查配置、分词器和 safetensors 文件，防止误用空目录或残缺分片。"""
    from safetensors import safe_open
    info = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if info.get("model_type") != "qwen3_5" or info.get("text_config", {}).get("num_hidden_layers") != 24:
        raise ValueError("请核对 Qwen3.5-2B 模型配置及文本层数")
    if not (folder / "tokenizer.json").is_file():
        raise ValueError("缺少 tokenizer.json")
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        expected = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(expected.values()))
    else:
        expected = {}
        shards = ["model.safetensors"]
    if not shards:
        raise ValueError("权重索引为空")
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors") or not (folder / name).is_file():
            raise ValueError(f"缺失或非法权重分片：{name}")
        with safe_open(str(folder / name), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if not keys or any(k not in keys for k, v in expected.items() if v == name):
                raise ValueError(f"权重分片不完整：{name}")
    return len(shards)


def preflight(model_dir, judge):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 不可用，当前 torch {torch.__version__}，不能开始正式训练")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU 环境不支持本轮 BF16 配置")
    free, total = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(ROOT).free
    print(f"[check] {torch.cuda.get_device_name()}，空闲显存 {free/2**30:.1f}/{total/2**30:.1f} GiB，"
          f"可用磁盘 {disk/2**30:.1f} GiB，torch {torch.__version__}，CUDA {torch.version.cuda}")
    if judge is None:
        require_isolation()
    elif judge.judge(*PROBE).status != "passed":
        raise RuntimeError("本地 Docker 连接探针失败")
    tr.disable_hub_kernels()
    import peft
    import transformers
    import accelerate
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration  # noqa: F401
    print(f"[check] transformers {transformers.__version__}, peft {peft.__version__}, accelerate {accelerate.__version__}")
    shards = check_weights(Path(model_dir))
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tasks = tr._load_task_inputs()
    tests, _ = tr.load_tests_index()
    if len(tasks) != 119 or tasks.keys() != tests.keys():
        raise DataError("训练题面和判题文件必须覆盖相同的 119 题")
    plan = make_plan(17, tasks)
    tr._render_chat(tok, tasks[plan["train_ids"][0]], False)
    print(f"[check] {shards} 份权重文件、分词模板、隔离判题和数据检查通过，观测题 {plan['train_ids']}")


def main(argv=None):
    a = parse_args(argv)
    if a.ssh:
        return serve(ssh_command(a))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"
    judge = None
    if a.stdio:
        judge = StdioJudge(sys.stdin, sys.stdout)
        sys.stdout = sys.stderr
    root = tr.TRAIN_RUNS_DIR / a.run_id
    if a.action in {"probe", "eval"}:
        saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
        a.model_dir = saved["model_dir"]
    preflight(a.model_dir, judge)
    if a.action == "check":
        return 0
    if a.action == "eval":
        from budget.eval import run_eval
        saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if a.base:
            adapter = None
            label = f"e0-{a.split}"
        else:
            adapter = root / "checkpoints" / f"step-{a.step}" / "adapter"
            label = f"{a.run_id}-step{a.step}"
        summary = run_eval(model_dir=a.model_dir, split=a.split, label=label,
                           out_root=root / "eval", adapter_dir=adapter, judge=judge,
                           max_new_tokens=int(saved["train_config"]["max_new_tokens"]))
        print(f"[eval] {label}: {a.split} 通过 {summary['passed']}/{summary['n']} = {summary['pass_rate']:.1%}")
        return 0
    if a.action == "probe":
        report = run_probe(root, time_budget_minutes=a.minutes, judge=judge, overlap_judge=a.overlap_judge)
        print(f"[probe] {len(report['points'])}/3，停止原因 {report['stop_reason']}，详见 {root / 'probe/summary.json'}")
        return int(report["stop_reason"] is not None)
    cfg = config.load_config(tr.CONFIGS_DIR / "train.toml")
    if a.learning_rate is not None:
        cfg["learning_rate"] = a.learning_rate
    branch_from = None
    if a.branch_from and not a.resume:
        branch_from = Path(a.branch_from)
        if not branch_from.is_absolute():
            branch_from = tr.TRAIN_RUNS_DIR / a.branch_from
    result = tr.run_training(arm="E1", seed=a.seed, updates=a.updates, run_id=a.run_id, out_dir=root,
                             model_dir=a.model_dir, cfg=cfg, learnability=not a.no_probe, judge=judge,
                             stop_after=1 if a.action == "smoke" else a.stop_after,
                             max_blocks=a.max_blocks, resume_from=root if a.resume else None,
                             branch_from=branch_from, time_budget_minutes=a.minutes,
                             extended_total_minutes=a.extended_total_minutes,
                             pool_ids=[int(x) for x in a.pool_ids.split(",") if x.strip()] if a.pool_ids else None,
                             selection_strategy=a.strategy)
    m = result["manifest"]
    print(f"[E1] {m['optimizer_updates']}/{m['updates_target']}，停止原因 {m['stop_reason']}，"
          f"峰值显存 {m['peak_vram_bytes']/2**30:.2f} GiB，累计 {m['elapsed_s']:.1f}s")
    return int(m["stop_reason"] not in (None, "stop_after"))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, DataError, RuntimeError, OSError, ImportError, KeyError) as exc:
        print(f"[E1] 未完成：{exc}", file=sys.stderr)
        sys.exit(1)
