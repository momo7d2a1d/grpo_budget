"""`python -m budget` 的命令分发入口（文档 03 节）。

子命令与实现里程碑：
- prepare  (M2 已实现) 获取 MBPP、划分去重、提取签名、分离题面与判题文件
- simulate (M4 已实现) 无 GPU 模拟闭环：选题 -> 补采 -> 判题 -> 记账
- diagnose (M4 已实现) 对运行目录做统计诊断（模拟 + 预实验）
- pilot    (S1-2 已实现) 10 题预实验：dry-run 检查 / 真实生成落盘（--execute 需 GPU）
- judge    (S1-3 已实现) 批量判题（mock / isolated 容器）与 last_nonnegative 自检
- train    (阶段 2 已实现) 单卡 GRPO 训练（E1 基线；需 GPU 与 --model-dir）

参数错误由 argparse 以退出码 2 结束；各子命令的失败返回 1。
"""

from __future__ import annotations

import argparse
import sys

from budget import __version__
from budget.data import cmd_prepare
from budget.eval import cmd_diagnose
from budget.judge import cmd_judge
from budget.pilot import cmd_pilot
from budget.simulate import cmd_simulate
from budget.trainer import cmd_train


def build_parser() -> argparse.ArgumentParser:
    """构建命令行解析器：全部子命令与参数在此声明（契约先行）。"""
    parser = argparse.ArgumentParser(
        prog="budget",
        description="GRPO 自适应采样与训练效率优化（单卡 Qwen3.5-2B，MBPP 函数生成）",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<子命令>")

    # ---- prepare（M2 已实现）：文档 04 节 ----
    p = sub.add_parser("prepare", help="获取数据、划分去重、分离题面与判题")
    p.add_argument("--dataset", default="mbpp", help="数据集名（默认 mbpp）")
    p.add_argument("--config", default="sanitized", help="数据配置名（默认 sanitized）")
    p.add_argument("--seed", type=int, default=1224, help="打乱训练题的种子（默认 1224）")
    p.set_defaults(handler=cmd_prepare)

    # ---- simulate（M4 已实现）：文档 07、12 节 ----
    p = sub.add_parser("simulate", help="模拟闭环：选题、补采、判题、记账（无 GPU）")
    p.add_argument("--seed", type=int, default=1224, help="模拟随机种子（默认 1224）")
    p.add_argument("--blocks", type=int, default=2, help="模拟的预算块数（默认 2）")
    p.add_argument("--run-id", default=None, help="运行编号（默认 s<seed>-b<blocks>）")
    p.add_argument("--out-root", default=None, help="运行根目录（默认仓库 runs/sim）")
    p.set_defaults(handler=cmd_simulate)

    # ---- diagnose（M4 已实现）：文档 06 节 ----
    p = sub.add_parser("diagnose", help="对运行目录做统计诊断（目前支持模拟运行）")
    p.add_argument("--run-id", required=True, help="运行编号（对应 runs/sim/<run-id>/）")
    p.add_argument("--out-root", default=None, help="运行根目录（默认仓库 runs/sim）")
    p.set_defaults(handler=cmd_diagnose)

    # ---- pilot（S1-2 已实现）：文档 06 节 ----
    p = sub.add_parser("pilot", help="10 题预实验：只测生成、判题与成本（--execute 需 GPU）")
    p.add_argument("--tasks", type=int, default=10, help="参与预实验的题数（默认 10）")
    p.add_argument("--run-id", default=None, help="运行编号；--execute 时必填")
    p.add_argument("--model-dir", default=None, help="Qwen3.5-2B 权重目录；--execute 时必填")
    p.add_argument("--out-root", default=None, help="运行根目录（默认仓库 runs/real）")
    # 必须二选一：--dry-run 只检查，--execute 才真实运行
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="只输出题号、预算和环境检查")
    mode.add_argument("--execute", action="store_true", help="真实运行并写入独立目录")
    p.set_defaults(handler=cmd_pilot)

    # ---- judge（S1-3 已实现）：文档 05 节 ----
    p = sub.add_parser("judge", help="批量判题（isolated 容器 / mock）或跑 last_nonnegative 自检")
    p.add_argument("--run-id", default=None, help="运行编号（批量判题时必填；对应 runs/real/<run-id>/）")
    p.add_argument("--backend", choices=["mock", "isolated"], default="mock",
                   help="判题后端（默认 mock；真实判题用 isolated）")
    p.add_argument("--self-test", action="store_true", help="跑文档 05 节自检（需 --backend isolated）")
    p.add_argument("--out-root", default=None, help="运行根目录（默认仓库 runs/real）")
    p.set_defaults(handler=cmd_judge)

    # ---- train（阶段 2 已实现）：文档 08、09 节 ----
    p = sub.add_parser("train", help="单卡 GRPO 训练（E1 基线；需 GPU 与 --model-dir）")
    p.add_argument("--arm", required=True, help="实验编号（目前支持 E1）")
    p.add_argument("--seed", type=int, default=17, help="训练种子（默认 17）")
    p.add_argument("--updates", type=int, default=20, help="目标更新步数（默认 20）")
    p.add_argument("--run-id", required=True, help="运行编号")
    p.add_argument("--model-dir", default=None, help="Qwen3.5-2B 权重目录（必填）")
    p.add_argument("--out-root", default=None, help="运行根目录（默认仓库 runs/real）")
    p.add_argument("--resume", default=None, help="从检查点恢复：运行目录或 checkpoints/step-N 目录")
    p.add_argument("--stop-after", type=int, default=None, help="跑完第 N 步后停下（模拟中断并写检查点）")
    p.add_argument("--max-blocks", type=int, default=None, help="预算块上限（默认取 configs/train.toml 的 max_blocks）")
    p.add_argument("--max-minutes", type=float, default=None, help="时长上限（分钟）；与 --updates/--max-blocks 任一先到即停")
    p.set_defaults(handler=cmd_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    """命令入口：解析参数并分发到子命令处理器，返回进程退出码。

    argv 为 None 时取 sys.argv[1:]（正常命令行调用）；
    测试可直接传入列表，便于离线断言。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        # 不带子命令：打印帮助并用非零退出码提示用法不完整
        parser.print_help()
        return 2
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
