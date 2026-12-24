"""隔离判题容器执行器（文档 05 节；S1-3）。

每份候选代码各起一个一次性 Docker 容器执行（专用、可销毁的隔离工作机）：

| 参数 | 作用 |
|---|---|
| `--network none` | 关闭网络 |
| `--read-only` | 只读根文件系统；输入目录以只读方式挂到 /work |
| `--user 65534:65534` | 非特权用户（nobody） |
| `--memory 256m --memory-swap 256m` | 内存上限（起始值，按参考解校准）；禁用 swap |
| `--cpus 1` | 1 核 |
| `--pids-limit 64` | 限制进程数 |
| `--cap-drop ALL --security-opt no-new-privileges` | 去掉能力、禁止提权 |
| `--tmpfs /tmp:rw,nosuid,size=16m` | 给 python 一个可写 /tmp（HOME=/tmp）；输入目录仍只读 |

执行时限 3 秒：容器里用 `timeout -k 1 3 python /work/sandbox_runner.py` 包住——
超时退出码 124 → **timeout 状态**（代码执行超时）。
宿主侧 subprocess 再用 20 秒兜底（TimeoutExpired）→ **infra_error**（容器启动/调度超时），
两者分开记，符合文档要求「区分容器启动超时和代码执行超时」。

宿主只认容器 stdout 里的最后一行 JSON（sandbox_runner.py 的输出）：
- `{"status": "passed"|"failed", ...}` → 原样映射（failed 带 error_code 子类别）；
- 退出码 124 → timeout；退出码 137 → failed / memory_limit_exceeded（容器被 OOM 杀掉）；
- 解析不到结果行（Docker 报错、镜像缺失、daemon 未启动等）→ infra_error。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# 判题镜像（python:3.11-slim：带 python 和 coreutils 的 timeout）
SANDBOX_IMAGE = "python:3.11-slim"

# 资源与时限起始值（文档 05 节；按参考解测量校准后再调）
EXEC_TIMEOUT_S = 3            # 代码执行时限（容器内 timeout 包住）
CONTAINER_TIMEOUT_S = 20.0    # 宿主兜底：超过即判容器启动/调度超时（infra_error）
MEMORY_LIMIT = "256m"         # 内存上限
MEMORY_SWAP_LIMIT = "256m"    # 与内存相同 = 禁用 swap
CPUS = "1"                    # CPU 核数
PIDS_LIMIT = "64"             # 进程数上限
TMPFS_SIZE = "16m"            # /tmp 大小

# 容器内运行的判题脚本（本包内的文件，运行时拷进临时目录挂载到 /work）
_RUNNER_SRC = Path(__file__).with_name("sandbox_runner.py")


@dataclass(frozen=True)
class SandboxOutcome:
    """一次隔离执行的结果（宿主视角）。

    字段:
        status:     passed / failed / timeout / infra_error
        error_code: failed 的子类别（wrong_answer/exception/syntax_error/missing_entry/
                    memory_limit_exceeded）或 timeout / infra_error:*；passed 为 None
        detail:     简短说明（断言文本、异常信息等，最长 300 字符）
        elapsed_ms: 从起容器到拿回结果的总耗时（毫秒）
    """

    status: str
    error_code: str | None
    detail: str | None
    elapsed_ms: float


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def docker_available(docker: str = "docker") -> tuple[bool, str]:
    """检查 Docker CLI 与 daemon 是否可用。返回 (可用?, 说明)。"""
    try:
        proc = subprocess.run(
            [docker, "version", "--format", "{{.Server.Version}}"],
            capture_output=True, text=True, timeout=15,
        )
    except FileNotFoundError:
        return False, "找不到 docker 命令"
    except subprocess.TimeoutExpired:
        return False, "docker version 超时（Docker Desktop 没启动？）"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "docker 返回非零").strip()
        return False, detail.splitlines()[-1][:200] if detail else "docker 返回非零"
    return True, proc.stdout.strip()


def image_present(image: str = SANDBOX_IMAGE, docker: str = "docker") -> bool:
    """本地是否已有判题镜像。"""
    try:
        proc = subprocess.run(
            [docker, "image", "inspect", image], capture_output=True, text=True, timeout=15
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def _parse_last_json(stdout: str) -> dict[str, Any] | None:
    """从 stdout 里取最后一行能解析成 JSON 对象的行（runner 的输出）。"""
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def run_isolated(
    code: str,
    test_imports: Sequence[str],
    test_list: Sequence[str],
    *,
    image: str = SANDBOX_IMAGE,
    exec_timeout_s: float = EXEC_TIMEOUT_S,
    container_timeout_s: float = CONTAINER_TIMEOUT_S,
    docker: str = "docker",
) -> SandboxOutcome:
    """在一次性容器里执行一份候选代码并跑测试，返回 SandboxOutcome。

    参数:
        code:              候选代码（已按约定解析器处理）
        test_imports:      判题前要导入的语句（data/tests/*.jsonl 的 test_imports）
        test_list:         断言列表（data/tests/*.jsonl 的 test_list）
        image:             判题镜像（默认 python:3.11-slim）
        exec_timeout_s:    代码执行时限（秒），容器内 timeout 包住
        container_timeout_s: 宿主兜底超时（秒），超时记 infra_error
        docker:            docker 命令名
    """
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="grpo_sandbox_") as tmp:
        work = Path(tmp)
        payload = {"code": code, "test_imports": list(test_imports), "test_list": list(test_list)}
        (work / "input.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        shutil.copyfile(_RUNNER_SRC, work / "sandbox_runner.py")

        cmd = [
            docker, "run", "--rm",
            "--network", "none",
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "--memory", MEMORY_LIMIT,
            "--memory-swap", MEMORY_SWAP_LIMIT,
            "--cpus", CPUS,
            "--pids-limit", PIDS_LIMIT,
            "--tmpfs", f"/tmp:rw,nosuid,size={TMPFS_SIZE}",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "HOME=/tmp",
            "-v", f"{work}:/work:ro",
            "-w", "/work",
            image,
            "timeout", "-k", "1", str(exec_timeout_s), "python", "/work/sandbox_runner.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=container_timeout_s)
        except subprocess.TimeoutExpired:
            return SandboxOutcome(
                "infra_error", "container_timeout",
                f"容器超时（>{container_timeout_s}s）：启动/调度失败，不是代码本身的问题",
                _elapsed_ms(start),
            )
        except FileNotFoundError:
            return SandboxOutcome("infra_error", "docker_missing", "找不到 docker 命令", _elapsed_ms(start))

    elapsed = _elapsed_ms(start)
    # 容器内的 timeout 超时：退出码 124 → 代码执行超时
    if proc.returncode == 124:
        return SandboxOutcome("timeout", "timeout", f"代码执行超过 {exec_timeout_s} 秒", elapsed)
    # 容器被内存上限杀掉（OOM）
    if proc.returncode == 137:
        return SandboxOutcome(
            "failed", "memory_limit_exceeded",
            f"容器被杀（退出码 137，疑似超过内存上限 {MEMORY_LIMIT}）", elapsed,
        )
    result = _parse_last_json(proc.stdout)
    if result is None:
        detail = (proc.stderr or proc.stdout or "").strip()[-300:]
        return SandboxOutcome(
            "infra_error", "sandbox_no_result",
            f"docker 退出码 {proc.returncode}：{detail}", elapsed,
        )
    status = result.get("status")
    if status not in ("passed", "failed"):
        return SandboxOutcome(
            "infra_error", "sandbox_bad_result", f"runner 返回未知状态 {status!r}", elapsed,
        )
    return SandboxOutcome(status, result.get("error_code"), result.get("detail"), elapsed)
