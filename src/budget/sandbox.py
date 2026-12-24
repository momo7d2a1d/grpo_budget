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
import os
import shutil
import subprocess
import sys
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


# ---------------------------------------------------------------------------
# 云端训练用的受限子进程版（阶段 2；AutoDL 容器里开不了嵌套 Docker）
# ---------------------------------------------------------------------------

# unshare 可用性缓存（None = 还没检测过）；单元测试可 monkeypatch 成 False
_UNSHARE_AVAILABLE: bool | None = None


def _unshare_available() -> bool:
    """检查能否用 `unshare -n` 给子进程断网（需要内核 / 容器允许）。"""
    global _UNSHARE_AVAILABLE
    if _UNSHARE_AVAILABLE is None:
        ok = False
        if sys.platform.startswith("linux") and shutil.which("unshare"):
            try:
                ok = (
                    subprocess.run(["unshare", "-n", "true"], capture_output=True, timeout=10).returncode
                    == 0
                )
            except Exception:
                ok = False
        _UNSHARE_AVAILABLE = ok
    return _UNSHARE_AVAILABLE


def subprocess_sandbox_capabilities() -> dict[str, bool]:
    """受限子进程判题器在本机的隔离能力（打印 / 记录用）。"""
    is_linux = sys.platform.startswith("linux")
    return {
        "unshare_network": _unshare_available(),
        "setpriv_drop_user": is_linux and bool(shutil.which("setpriv")),
        "timeout_binary": is_linux and bool(shutil.which("timeout")),
        "root": (not hasattr(os, "geteuid")) or os.geteuid() == 0,
    }


def _pick_runner_python() -> str:
    """判题子进程用哪个解释器。

    优先系统 /usr/bin/python3（world-executable，降权到 nobody 后仍能运行）；
    没有时退回 sys.executable（注意：若它在 /root 下，nobody 会读不到——云端 AutoDL 的
    conda python 就是这种情况，所以必须优先用系统 python）。
    runner 只用标准库，任何 python3 都行。
    """
    for cand in ("/usr/bin/python3", "/usr/local/bin/python3"):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return sys.executable


def run_isolated_subprocess(
    code: str,
    test_imports: Sequence[str],
    test_list: Sequence[str],
    *,
    image: str | None = None,          # 与 run_isolated 接口对齐（子进程版不用镜像）
    exec_timeout_s: float = EXEC_TIMEOUT_S,
    container_timeout_s: float = CONTAINER_TIMEOUT_S,
    memory_mb: int = 256,
) -> SandboxOutcome:
    """用「受限子进程」执行一份候选（云端训练时的判题后端；与 Docker 版同一套 runner）。

    隔离等级低于 Docker，但在「专用、可销毁」的租卡容器里是可用的折中：
    - 复用同一个 sandbox_runner.py，在一次性临时目录里跑（工作目录与文件可被 nobody 读）；
    - 降权到 nobody（65534）：能 unshare 时用 setpriv 链式降权，否则用 subprocess 的 user/group；
    - resource.setrlimit：地址空间 memory_mb、CPU exec_timeout_s+1；
    - Linux 下用 coreutils 的 timeout 包住执行（退出码 124 → timeout 状态）；
    - 断网：能 `unshare -n` 就加在最前面，不能就如实退化（能力见 subprocess_sandbox_capabilities）。
    """
    start = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="grpo_sb_"))
    try:
        payload = {"code": code, "test_imports": list(test_imports), "test_list": list(test_list)}
        (work / "input.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        shutil.copyfile(_RUNNER_SRC, work / "sandbox_runner.py")
        # 让降权后的 nobody 也能读（目录可进入、文件可读）
        try:
            os.chmod(work, 0o755)
            os.chmod(work / "input.json", 0o644)
            os.chmod(work / "sandbox_runner.py", 0o644)
        except OSError:
            pass

        is_linux = sys.platform.startswith("linux")
        unshare = _unshare_available()
        has_timeout = is_linux and bool(shutil.which("timeout"))
        has_setpriv = is_linux and bool(shutil.which("setpriv"))

        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        cmd: list[str] = []
        if unshare:
            cmd += ["unshare", "-n"]
        dropped_via_setpriv = False
        if has_setpriv and is_root:
            # 用 setpriv 降权到 nobody（AutoDL 容器里 subprocess 的 user=/setuid 路径
            # 对 /root 下可执行文件会 EACCES，setpriv 与 su 的降权路径正常）
            cmd += ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups"]
            dropped_via_setpriv = True
        if has_timeout:
            cmd += ["timeout", "-k", "1", str(exec_timeout_s)]
        cmd += [_pick_runner_python(), str(work / "sandbox_runner.py")]

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "HOME": str(work),
        }
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": container_timeout_s,
            "cwd": str(work),
            "env": env,
        }
        # 没有 setpriv 时的兜底降权：subprocess 的 user/group（需要 root）
        if (not dropped_via_setpriv) and (not unshare) and is_root:
            kwargs["user"] = 65534
            kwargs["group"] = 65534

        # 先在父进程导入 resource：降权后的子进程里再 import 会读不到 /root 下的标准库，
        # 导致 preexec_fn 抛异常（"Exception occurred in preexec_fn"）。fork 后直接用已加载的模块。
        resource_mod = None
        if is_linux:
            try:
                import resource as resource_mod
            except ImportError:
                resource_mod = None

        def _limits() -> None:  # preexec_fn：内存 / CPU 上限（用父进程已导入的 resource）
            mem = memory_mb * 1024 * 1024
            resource_mod.setrlimit(resource_mod.RLIMIT_AS, (mem, mem))
            cpu = int(exec_timeout_s) + 1
            resource_mod.setrlimit(resource_mod.RLIMIT_CPU, (cpu, cpu + 1))

        if resource_mod is not None:
            kwargs["preexec_fn"] = _limits

        try:
            proc = subprocess.run(cmd, **kwargs)
        except subprocess.TimeoutExpired:
            return SandboxOutcome(
                "infra_error", "process_timeout",
                f"子进程超时（>{container_timeout_s}s）：启动/调度失败", _elapsed_ms(start),
            )
        except FileNotFoundError:
            return SandboxOutcome(
                "infra_error", "sandbox_missing", "找不到 python / timeout 可执行文件", _elapsed_ms(start),
            )

        elapsed = _elapsed_ms(start)
        if proc.returncode == 124:
            return SandboxOutcome("timeout", "timeout", f"代码执行超过 {exec_timeout_s} 秒", elapsed)
        result = _parse_last_json(proc.stdout)
        if result is None:
            if proc.returncode is not None and proc.returncode < 0:
                return SandboxOutcome(
                    "failed", "process_killed", f"子进程被信号杀死（{proc.returncode}）", elapsed,
                )
            detail = (proc.stderr or proc.stdout or "").strip()[-300:]
            return SandboxOutcome(
                "infra_error", "sandbox_no_result",
                f"子进程退出码 {proc.returncode}：{detail}", elapsed,
            )
        status = result.get("status")
        if status not in ("passed", "failed"):
            return SandboxOutcome(
                "infra_error", "sandbox_bad_result", f"runner 返回未知状态 {status!r}", elapsed,
            )
        return SandboxOutcome(status, result.get("error_code"), result.get("detail"), elapsed)
    finally:
        shutil.rmtree(work, ignore_errors=True)
