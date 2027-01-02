"""经 SSH 驱动云端 V3 的 e1.py，并把判题请求经 stdio 交给本机 Docker 隔离判题器。

用法示例：
    python scripts/remote_v3.py --host <host> --port <port> --key <私钥路径> \\
        --known-hosts <known_hosts 文件> --remote-dir /root/autodl-tmp/grpo_v3_1229_e1 \\
        --model-dir /root/autodl-tmp/models/Qwen3.5-2B \\
        eval --run-id s3-cov-fixed-s17-1230 --step 54 --split external

    python scripts/remote_v3.py --host <host> --port <port> --key <私钥路径> \\
        --remote-dir /root/autodl-tmp/grpo_v3_1229_e1 raw "nvidia-smi"

说明：本机需要 Docker 与 python:3.11-slim 镜像；云端不接触 Docker socket，只通过
SSH stdio 传候选代码与已知测试用例指纹。`--known-hosts` 不提供时沿用本机 SSH 配置。
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from budget.ssh_judge import serve  # noqa: E402


def build_ssh_command(args: argparse.Namespace, remote_command: str) -> list[str]:
    cmd = [
        "ssh", "-T",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=9",
    ]
    if args.known_hosts:
        cmd += ["-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={args.known_hosts}"]
    if args.key:
        cmd += ["-i", args.key, "-o", "IdentitiesOnly=yes"]
    cmd += ["-p", str(args.port), f"{args.user}@{args.host}", remote_command]
    return cmd


def build_remote_command(args: argparse.Namespace) -> str:
    if args.action == "raw":
        if not args.rest:
            raise SystemExit("raw 需要提供远端 shell 命令")
        return " ".join(args.rest)
    remote_python = args.remote_python or f"{args.remote_dir}/.venv/bin/python"
    parts = [
        "cd", shlex.quote(args.remote_dir), "&&",
        shlex.quote(remote_python), "-u", shlex.quote(args.script), args.action, "--stdio",
        "--model-dir", shlex.quote(args.model_dir),
        *args.rest,
    ]
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="云端 SSH 主机名或 IP")
    ap.add_argument("--port", type=int, default=22, help="SSH 端口")
    ap.add_argument("--user", default="root", help="SSH 用户，默认 root")
    ap.add_argument("--key", default=None, help="SSH 私钥文件；不提供时使用 SSH agent/config")
    ap.add_argument("--known-hosts", default=None, help="known_hosts 文件；提供时启用严格主机校验")
    ap.add_argument("--remote-dir", required=True, help="云端 V3 仓库目录")
    ap.add_argument("--remote-python", default=None, help="云端 Python，默认 <remote-dir>/.venv/bin/python")
    ap.add_argument("--model-dir", default="/root/autodl-tmp/models/Qwen3.5-2B", help="云端模型目录")
    ap.add_argument("--script", default="scripts/e1.py",
                    help="云端脚本（默认 scripts/e1.py；4.0 第二阶段用 scripts/stage2_apps_v4.py）")
    ap.add_argument("action", help="e1.py 动作（check/smoke/train/probe/eval）或 raw")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="传给 e1.py 的其余参数，或 raw 的远端命令")
    args = ap.parse_args(argv)
    remote_command = build_remote_command(args)
    print("[remote_v3] remote:", remote_command, flush=True)
    return serve(build_ssh_command(args, remote_command))


if __name__ == "__main__":
    raise SystemExit(main())
