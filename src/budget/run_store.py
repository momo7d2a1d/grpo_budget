"""训练运行的事务边界。已提交的参数与日志一起恢复，已经花掉的资源单独累计。"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def environment():
    import torch
    deps = {}
    for name in ("torch", "transformers", "peft", "accelerate", "safetensors"):
        try:
            deps[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            deps[name] = None
    return {"python": platform.python_version(), "packages": deps, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def seed_initialization(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trainable_parameters(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def adapter_digest(model):
    """只取可训练张量，用原始字节保留 BF16 精度。"""
    import torch
    digest = hashlib.sha256()
    for name, p in sorted(trainable_parameters(model).items()):
        digest.update(f"{name}|{p.dtype}|{tuple(p.shape)}|".encode())
        digest.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def signature(payload):
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class RunStore:
    """同一 run-id 原地续跑。恢复点发布之前，日志新增部分均为未提交记录。"""

    logs = ("steps.jsonl", "samples.jsonl")

    def __init__(self, root, resume_from, protocol, start):
        self.root = Path(root)
        self.recovery = self.root / "recovery.pt"
        self.cost_path = self.root / "cost.json"
        self.start = start
        self.key = signature(protocol)
        self.explicit_step = None
        if resume_from is not None:
            src = Path(resume_from).resolve()
            if src != self.root.resolve():
                if (src.parent != (self.root / "checkpoints").resolve()
                        or not src.name.startswith("step-") or not (src / "state.json").is_file()):
                    raise ValueError("--resume 只支持同一运行目录或其中最新的完整检查点")
                self.explicit_step = int(src.name[5:])
            if not self.recovery.is_file() or not self.cost_path.is_file():
                raise ValueError("缺少新协议恢复点或资源账本，请保留旧记录并使用新的 run-id")
            self.cost = json.loads(self.cost_path.read_text(encoding="utf-8"))
            if self.cost["protocol"] != self.key:
                raise ValueError("恢复协议不一致，请核对 arm、种子、数据、模型、训练配置和预算")
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            if any(self.root.iterdir()):
                raise ValueError("运行目录非空，请使用新 run-id 或 --resume，避免覆盖旧实验")
            for name in self.logs:
                (self.root / name).touch(exist_ok=False)
            self.cost = dict(protocol=self.key, elapsed_s=0., load_s=0., restore_s=0.,
                             gen_s=0., judge_s=0., update_s=0., save_s=0.,
                             history_gen_s=0., history_judge_s=0., peak_vram_bytes=0,
                             generated=0, tokens=0, blocks_started=0, sessions=0)
        self.previous = self.cost["elapsed_s"]
        self.cost["sessions"] += 1

    def elapsed(self):
        return self.previous + time.perf_counter() - self.start

    def flush_cost(self):
        self.cost["elapsed_s"] = self.elapsed()
        atomic_json(self.cost_path, self.cost)

    @contextmanager
    def measure(self, field):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.cost[field] += time.perf_counter() - start

    def append(self, name, records):
        with (self.root / name).open("ab") as f:
            for row in records:
                f.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())

    def commit(self, state, model, optimizer, rngs):
        """每个采样步都更新唯一恢复点。评测适配器可按较稀疏的间隔另外保存。"""
        import torch
        with self.measure("save_s"):
            payload = {
                "protocol": self.key, "state": state.to_dict(),
                "offsets": {name: (self.root / name).stat().st_size for name in self.logs},
                "rngs": {k: r.getstate() for k, r in rngs.items()},
                "python": random.getstate(), "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "optimizer": optimizer.state_dict(),
                # 首轮历史期间模型从未更新，恢复时已验证初始化指纹，无需反复写权重。
                "trainable": {k: v.detach() for k, v in trainable_parameters(model).items()}
                             if state.optimizer_updates else {},
            }
            tmp = self.recovery.with_suffix(".pt.tmp")
            with tmp.open("wb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            self.flush_cost()
            tmp.replace(self.recovery)
        self.flush_cost()

    def restore(self, model, optimizer, rngs):
        import torch
        payload = torch.load(self.recovery, map_location="cpu", weights_only=True)
        state = payload["state"]
        if payload["protocol"] != self.key or set(payload["rngs"]) != set(rngs):
            raise ValueError("恢复点与运行配置不匹配")
        if self.explicit_step is not None and self.explicit_step != state["step"]:
            raise ValueError("所选检查点已过期，不能回滚同一运行的已提交更新")
        if (state["step"] != state["optimizer_updates"] + state["skipped_no_signal"]
                or state["samples_total"] != state["step"] * 16
                or state["blocks_total"] != state["step"] * 2):
            raise ValueError("恢复点采样与更新计数不一致")
        params = trainable_parameters(model)
        if state["optimizer_updates"]:
            if set(params) != set(payload["trainable"]):
                raise ValueError("恢复点适配器名称不匹配")
            with torch.no_grad():
                for name, param in params.items():
                    value = payload["trainable"][name]
                    if value.shape != param.shape or value.dtype != param.dtype:
                        raise ValueError(f"恢复点张量不匹配 {name}")
                    param.copy_(value)
        optimizer.load_state_dict(payload["optimizer"])
        for name, rng in rngs.items():
            rng.setstate(payload["rngs"][name])
        random.setstate(payload["python"])
        torch.set_rng_state(payload["cpu"])
        if payload["cuda"]:
            torch.cuda.set_rng_state_all(payload["cuda"])
        # 先校验全部文件，再只裁去本运行上次异常退出时尚未提交的尾部。
        for name in self.logs:
            if not 0 <= payload["offsets"][name] <= (self.root / name).stat().st_size:
                raise ValueError(f"已提交日志缺失 {name}")
        for name in self.logs:
            with (self.root / name).open("r+b") as f:
                f.truncate(payload["offsets"][name])
        return state
