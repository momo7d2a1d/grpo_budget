"""`python -m budget` 的命令分发入口（文档 03 节）。

子命令与实现里程碑：
- prepare  (M2 已实现) 获取 MBPP、划分去重、提取签名、分离题面与判题文件
- simulate (M4 已实现) 无 GPU 模拟闭环：选题 -> 补采 -> 判题 -> 记账
- diagnose (M4 已实现) 对运行目录做统计诊断（模拟 + 预实验）
- pilot    (S1-2 已实现) 10 题预实验：dry-run 检查 / 真实生成落盘（--execute 需 GPU）
- judge    (S1-3 已实现) 批量判题（mock / isolated 容器）与 last_nonnegative 自检
- train    (阶段 2/3 已实现) 单卡 GRPO 训练（E1–E6 多臂；--time-budget-minutes 同卡时）
- probe    E1 独立观测固定训练题与验证集的变化
- eval     (阶段 3 已实现) 基座/检查点评测：贪心、同模板、每题一次（validation / test）
- report   (阶段 3 已实现) 同卡时汇总：时间点成绩、达标用时、资源总账（读 runs/real 与 runs/eval）

参数错误由 argparse 以退出码 2 结束；各子命令的失败返回 1。
"""

from __future__ import annotations

import argparse
import sys

from budget import __version__
from budget.data import cmd_prepare
from budget.eval import cmd_diagnose, cmd_eval
from budget.judge import cmd_judge
from budget.pilot import cmd_pilot
from budget.probe import cmd_probe
from budget.report import cmd_report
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

    # ---- train（阶段 2/3 已实现）：文档 08–10 节 ----
    p = sub.add_parser("train", help="单卡 GRPO 训练（E1–E6 多臂；需 GPU 与 --model-dir）")
    p.add_argument("--arm", required=True, help="实验臂：E1–E6")
    p.add_argument("--seed", type=int, default=17, help="训练种子（默认 17）")
    p.add_argument("--updates", type=int, default=20, help="目标优化器更新次数，不含无信号跳过（默认 20）")
    p.add_argument("--learning-rate", type=float, help="覆盖 train.toml 学习率，写入生效配置")
    p.add_argument("--learnability", action="store_true", help="E1 专用，固定观测题并保存 0、10、20 次有效更新的适配器")
    p.add_argument("--run-id", required=True, help="运行编号")
    p.add_argument("--model-dir", default=None, help="Qwen3.5-2B 权重目录（必填）")
    p.add_argument("--out-root", default=None, help="运行根目录（默认仓库 runs/real）")
    p.add_argument("--resume", default=None, help="从检查点恢复：运行目录或 checkpoints/step-N 目录")
    p.add_argument("--stop-after", type=int, default=None, help="第 N 个采样步后暂停并写检查点（包含跳过步）")
    p.add_argument("--max-blocks", type=int, default=None, help="预算块上限（默认取 configs/train.toml 的 max_blocks）")
    p.add_argument("--time-budget-minutes", type=float, default=None,
                   help="累计训练分钟数（含加载、恢复、首轮历史、保存）。到时不派发新批次")
    p.set_defaults(handler=cmd_train)

    p = sub.add_parser("probe", help="E1 可学习性诊断，独立比较固定训练题和验证集")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", action="store_true", help="仅打印预设题号和工作量，不加载模型")
    source.add_argument("--run-dir", help="启用 --learnability 的训练目录，评测结果单独写入其 probe 子目录")
    p.add_argument("--seed", type=int, help="只用于 --plan，默认 17。评测从训练配置读取")
    p.add_argument("--time-budget-minutes", type=float, help="独立的累计评测分钟数上限")
    p.set_defaults(handler=cmd_probe)

    # ---- eval（阶段 3 已实现）：文档 11 节 ----
    p = sub.add_parser("eval", help="基座/检查点评测：贪心、同模板、每题一次（需 GPU）")
    p.add_argument("--split", choices=["validation", "test"], required=True, help="评测划分")
    p.add_argument("--model-dir", required=True, help="Qwen3.5-2B 权重目录")
    p.add_argument("--run-id", default=None, help="配合 --step / --time-points 使用（runs/real/<run-id>）")
    p.add_argument("--step", type=int, default=None, help="评测 runs/real/<run-id>/checkpoints/step-N 的 adapter")
    p.add_argument("--adapter", default=None, help="直接指定 adapter 目录（不预设 run-id/--step 时）")
    p.add_argument("--time-points", action="store_true",
                   help="按 T 的 25/50/75/100% 时间点各取「未超过上限的最后一步」评测（需 --run-id 与 --time-budget-minutes）")
    p.add_argument("--time-budget-minutes", type=float, default=None, help="总时长预算 T（分钟），配合 --time-points")
    p.add_argument("--label", default=None, help="输出文件标签（默认按 run/step 自动起）")
    p.add_argument("--batch-size", type=int, default=8, help="批量生成大小（贪心无随机，可批量提速；默认 8）")
    p.add_argument("--max-new-tokens", type=int, default=384, help="每题最多生成的新 token 数（默认 384）")
    p.add_argument("--out-root", default=None, help="评测输出根目录（默认仓库 runs/eval）")
    p.set_defaults(handler=cmd_eval)

    # ---- report（阶段 3 已实现）：文档 11 节 ----
    p = sub.add_parser("report", help="同卡时汇总：时间点成绩、达标用时、资源总账（读 runs/real 与 runs/eval）")
    p.add_argument("--run-ids", required=True, help="逗号分隔的运行编号（如 e1-s17,e2-s17,...）")
    p.add_argument("--time-budget-minutes", type=float, default=90.0, help="总时长预算 T（分钟；默认 90）")
    p.add_argument("--split", choices=["validation", "test"], default="validation", help="评测划分（默认 validation）")
    p.add_argument("--threshold", type=float, default=None, help="次指标验证通过率阈值（如 0.6）；给出才计算首次达标时间")
    p.add_argument("--baseline", default=None, help="达标节约比例的基线 run-id（需 --threshold）")
    p.add_argument("--runs-root", default=None, help="训练运行根目录（默认仓库 runs/real）")
    p.add_argument("--eval-root", default=None, help="评测输出根目录（默认仓库 runs/eval）")
    p.add_argument("--json-out", default=None, help="把完整报告另存为 JSON 路径")
    p.set_defaults(handler=cmd_report)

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
