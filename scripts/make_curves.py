"""阶段 4：由本机 runs/ 生成三张曲线（文档 11/13 节）。

输出到 docs/figs/：
- fig1_val_vs_gpu_hours.png  验证通过率随 GPU 小时（6 臂时间点 + E0 基线）
- fig2_val_vs_tokens.png     验证通过率随生成 token
- fig3_mixed_vs_step.png     混合组/百份随更新步

用法：python scripts/make_curves.py
依赖：pip install -e ".[plot]"（matplotlib）
数据：runs/real/e1..e6-s17 + runs/eval/（已从云端拉回本机；不入库）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 中文字体：Windows 用微软雅黑/黑体，Linux/macOS 回退到常见中文字体，最后才是 DejaVu Sans
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from budget.report import build_report  # noqa: E402

RUN_IDS = ["e1-s17", "e2-s17", "e3-s17", "e4-s17", "e5-s17", "e6-s17"]
ARM_LABELS = {
    "e1-s17": "E1 均匀 2题×4",
    "e2-s17": "E2 均匀 1题×8",
    "e3-s17": "E3 A(fixed)",
    "e4-s17": "E4 A(cumulative)",
    "e5-s17": "E5 均匀+B",
    "e6-s17": "E6 A(cum)+B",
}
FIG_DIR = ROOT / "docs" / "figs"


def _points(run: dict, x_key: str) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for tp in run["time_points"]:
        ev = tp.get("eval")
        if tp.get("step") is not None and ev and ev.get("pass_rate") is not None:
            xs.append(float(tp[x_key]))
            ys.append(float(ev["pass_rate"]) * 100.0)
    return xs, ys


def fig_val_vs(rep: dict, *, x_key: str, xlabel: str, title: str, out: Path) -> None:
    e0 = float(rep["e0"]["pass_rate"]) * 100.0 if rep.get("e0") else None
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for run in rep["runs"]:
        xs, ys = _points(run, x_key)
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=1.4, label=ARM_LABELS.get(run["run_id"], run["run_id"]))
    if e0 is not None:
        ax.axhline(e0, linestyle="--", color="gray", linewidth=1.2, label=f"E0 基座 {e0:.1f}%（21/42）")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("验证集通过率 %（42 题，贪心，每题只计一次）")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(35, 65)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _rolling_mean(ys: list[float], window: int = 8) -> list[float]:
    out: list[float] = []
    for i in range(len(ys)):
        lo = max(0, i - window + 1)
        seg = ys[lo:i + 1]
        out.append(sum(seg) / len(seg))
    return out


def fig_mixed(rep: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for run in rep["runs"]:
        curve = run["curve"]
        xs = [c["step"] for c in curve]
        ys = [c["mixed_per_100"] for c in curve]
        ax.plot(xs, _rolling_mean(ys), linewidth=1.6, alpha=0.9, label=ARM_LABELS.get(run["run_id"], run["run_id"]))
    ax.set_xlabel("更新步（step）")
    ax.set_ylabel("混合组 / 百份样本（8 步滑动平均；原始值步长 6.25）")
    ax.set_title("图 3 混合组占比随更新步（seed 17；E3–E6 首轮历史不计入步数）", fontsize=10)
    ax.set_ylim(0, 25)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    rep = build_report(
        RUN_IDS, time_budget_minutes=90.0, threshold=0.6, baseline="e1-s17",
    )
    fig_val_vs(
        rep, x_key="hours",
        xlabel="GPU 小时（端到端 elapsed_s，含首轮历史/判题/更新；T=90 分钟）",
        title="图 1 验证通过率随 GPU 小时（seed 17；各点落在 25/50/75/100% 时间点的已存检查点）",
        out=FIG_DIR / "fig1_val_vs_gpu_hours.png",
    )
    fig_val_vs(
        rep, x_key="cum_tokens",
        xlabel="累计生成 token（completion_tokens 求和：首轮历史 + 到该步的训练样本）",
        title="图 2 验证通过率随生成 token（seed 17）",
        out=FIG_DIR / "fig2_val_vs_tokens.png",
    )
    fig_mixed(rep, FIG_DIR / "fig3_mixed_vs_step.png")
    for name in ("fig1_val_vs_gpu_hours.png", "fig2_val_vs_tokens.png", "fig3_mixed_vs_step.png"):
        print("wrote", FIG_DIR / name)


if __name__ == "__main__":
    main()
