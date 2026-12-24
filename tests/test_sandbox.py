"""隔离判题执行器（sandbox.py）的离线测试：不启动 Docker，用假 subprocess 验证状态映射。"""

from __future__ import annotations

import subprocess

from budget import sandbox as sb


class FakeProc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _patch(monkeypatch, proc=None, exc=None):
    """把 sandbox.subprocess.run 换成假实现。"""
    def fake_run(cmd, **kwargs):
        if exc is not None:
            raise exc
        return proc

    monkeypatch.setattr(sb.subprocess, "run", fake_run)


def test_runner_json_passed_and_failed(monkeypatch):
    _patch(monkeypatch, FakeProc(0, '{"status": "passed", "error_code": null, "detail": null}\n'))
    out = sb.run_isolated("pass", [], ["assert True"])
    assert out.status == "passed" and out.error_code is None

    # 前面有噪声行时取最后一行 JSON
    _patch(monkeypatch, FakeProc(0, 'noise\n{"status": "failed", "error_code": "wrong_answer", "detail": "x"}\n'))
    out = sb.run_isolated("pass", [], ["assert False"])
    assert out.status == "failed" and out.error_code == "wrong_answer"


def test_exec_timeout_returncode_124(monkeypatch):
    # 容器内 timeout 超时 → 退出码 124 → timeout 状态（代码执行超时）
    _patch(monkeypatch, FakeProc(124, "", ""))
    out = sb.run_isolated("while True: pass", [], [])
    assert out.status == "timeout" and out.error_code == "timeout"


def test_oom_returncode_137_is_failed_not_infra(monkeypatch):
    _patch(monkeypatch, FakeProc(137, "", ""))
    out = sb.run_isolated("x = [0] * 10**9", [], [])
    assert out.status == "failed" and out.error_code == "memory_limit_exceeded"


def test_container_timeout_is_infra_error_not_exec_timeout(monkeypatch):
    # 宿主兜底超时 → 容器启动/调度问题，记 infra_error（与代码执行超时区分开）
    _patch(monkeypatch, exc=subprocess.TimeoutExpired(cmd="docker", timeout=20))
    out = sb.run_isolated("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "container_timeout"


def test_missing_docker_is_infra_error(monkeypatch):
    _patch(monkeypatch, exc=FileNotFoundError("docker"))
    out = sb.run_isolated("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "docker_missing"


def test_unparseable_or_bad_output_is_infra_error(monkeypatch):
    # Docker 自身报错（退出码 125，无结果行）
    _patch(monkeypatch, FakeProc(125, "", "Unable to find image locally"))
    out = sb.run_isolated("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "sandbox_no_result"

    # runner 返回未知状态
    _patch(monkeypatch, FakeProc(0, '{"status": "weird"}'))
    out = sb.run_isolated("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "sandbox_bad_result"


# ---------------------------------------------------------------------------
# 受限子进程版（阶段 2，云端训练判题用）：同样用假 subprocess 验证状态映射
# ---------------------------------------------------------------------------


def _patch_subprocess_runner(monkeypatch, proc=None, exc=None):
    """把 sandbox.subprocess.run 换成假实现，并关闭 unshare 探测。"""
    def fake_run(cmd, **kwargs):
        if exc is not None:
            raise exc
        return proc

    monkeypatch.setattr(sb.subprocess, "run", fake_run)
    monkeypatch.setattr(sb, "_UNSHARE_AVAILABLE", False)


def test_subprocess_runner_json_passed_and_failed(monkeypatch):
    _patch_subprocess_runner(monkeypatch, FakeProc(0, '{"status": "passed", "error_code": null, "detail": null}\n'))
    out = sb.run_isolated_subprocess("pass", [], ["assert True"])
    assert out.status == "passed" and out.error_code is None

    _patch_subprocess_runner(monkeypatch, FakeProc(0, '{"status": "failed", "error_code": "wrong_answer", "detail": "x"}\n'))
    out = sb.run_isolated_subprocess("pass", [], ["assert False"])
    assert out.status == "failed" and out.error_code == "wrong_answer"


def test_subprocess_runner_timeout_and_failure_mapping(monkeypatch):
    # coreutils timeout 超时 → 退出码 124 → timeout
    _patch_subprocess_runner(monkeypatch, FakeProc(124, "", ""))
    out = sb.run_isolated_subprocess("while True: pass", [], [])
    assert out.status == "timeout" and out.error_code == "timeout"

    # 子进程被信号杀（例如 OOM/RLIMIT）→ failed（不是 infra）
    _patch_subprocess_runner(monkeypatch, FakeProc(-9, "", ""))
    out = sb.run_isolated_subprocess("x", [], [])
    assert out.status == "failed" and out.error_code == "process_killed"

    # 宿主兜底超时 → infra_error
    _patch_subprocess_runner(monkeypatch, exc=subprocess.TimeoutExpired(cmd="python", timeout=20))
    out = sb.run_isolated_subprocess("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "process_timeout"

    # 找不到解释器 → infra_error
    _patch_subprocess_runner(monkeypatch, exc=FileNotFoundError("python"))
    out = sb.run_isolated_subprocess("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "sandbox_missing"

    # 起了但没输出结果行 → infra_error
    _patch_subprocess_runner(monkeypatch, FakeProc(1, "", "boom"))
    out = sb.run_isolated_subprocess("pass", [], [])
    assert out.status == "infra_error" and out.error_code == "sandbox_no_result"


def test_subprocess_sandbox_capabilities_shape(monkeypatch):
    monkeypatch.setattr(sb, "_UNSHARE_AVAILABLE", False)
    caps = sb.subprocess_sandbox_capabilities()
    assert set(caps) == {"unshare_network", "setpriv_drop_user", "timeout_binary", "root"}
    assert caps["unshare_network"] is False


def test_pick_runner_python_falls_back_to_sys_executable(monkeypatch):
    # 没有系统 /usr/bin/python3 时退回当前解释器
    monkeypatch.setattr(sb.os.path, "exists", lambda path: False)
    assert sb._pick_runner_python() == sb.sys.executable
