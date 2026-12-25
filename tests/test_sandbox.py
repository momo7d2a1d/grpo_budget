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


def test_only_stdin_carries_candidate_and_docker_restrictions_are_mandatory(monkeypatch):
    import json
    def fake(cmd, **kwargs):
        for option, value in {
            "--network": "none", "--user": "65534:65534", "--cap-drop": "ALL",
            "--security-opt": "no-new-privileges", "--pids-limit": "64",
        }.items():
            assert cmd[cmd.index(option)+1] == value
        assert "--read-only" in cmd and "--pull=never" in cmd
        assert "-v" not in cmd and "--mount" not in cmd
        assert "candidate_marker" not in " ".join(cmd)
        assert json.loads(kwargs["input"])["code"] == "candidate_marker"
        return FakeProc(0, '{"status":"passed"}')
    monkeypatch.setattr(sb.subprocess, "run", fake)
    assert sb.run_isolated("candidate_marker", [], ["assert True"]).status == "passed"


def test_unavailable_daemon_image_or_probe_aborts(monkeypatch):
    import pytest
    for daemon, image in [(False, True), (True, False), (True, True)]:
        monkeypatch.setattr(sb, "docker_available", lambda: (daemon, "daemon"))
        monkeypatch.setattr(sb, "image_present", lambda: image)
        _patch(monkeypatch, FakeProc(0, '{"status":"infra_error"}'))
        with pytest.raises(RuntimeError, match="判题"):
            sb.require_isolation()


def test_candidate_never_runs_when_isolation_check_fails(monkeypatch, capsys):
    from budget import sandbox_runner
    monkeypatch.setattr(sandbox_runner, "isolation_ready", lambda: False)
    monkeypatch.setattr(sandbox_runner, "run_case", lambda payload: 1/0)
    sandbox_runner.main()
    assert "infra_error" in capsys.readouterr().out


def test_runner_checks_readonly_uid_network_and_privileges(monkeypatch):
    from types import SimpleNamespace
    from budget import sandbox_runner as sr
    # 独立替换 runner 的 os，避免修改宿主进程权限或读取 /proc。
    fake = SimpleNamespace(geteuid=lambda: 65534, getegid=lambda: 65534, getgroups=lambda: [],
                           statvfs=lambda _: SimpleNamespace(f_flag=1), ST_RDONLY=1)
    monkeypatch.setattr(sr, "os", fake)
    monkeypatch.setattr(sr, "Path", lambda p: SimpleNamespace(read_text=lambda: "NoNewPrivs: 1\nCapEff: 0"))
    monkeypatch.setattr(sr.socket, "if_nameindex", lambda: [(1, "lo")])
    assert sr.isolation_ready()
    for k, value in [("geteuid", lambda: 0), ("getgroups", lambda: [0]),
                     ("statvfs", lambda _: SimpleNamespace(f_flag=0))]:
        with monkeypatch.context() as m:
            m.setattr(fake, k, value)
            assert not sr.isolation_ready()
    monkeypatch.setattr(sr.socket, "if_nameindex", lambda: [(1, "lo"), (2, "eth0")])
    assert not sr.isolation_ready()


def test_nonzero_exit_does_not_trust_success_json(monkeypatch):
    _patch(monkeypatch, FakeProc(125, '{"status":"passed"}'))
    assert sb.run_isolated("pass", [], []).status == "infra_error"
