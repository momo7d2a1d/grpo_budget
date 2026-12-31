"""由第三阶段全池日志与 E7 时间点评测生成三张最终曲线（缺失点留空，不插值）。

- fig1_val_vs_gpu_hours.png : 验证通过率 vs GPU 小时（检查点步累计 elapsed_s）
- fig2_val_vs_tokens.png     : 验证通过率 vs 累计生成 token（steps.jsonl generated_tokens_total）
- fig3_mixed_vs_step.png     : 混合组占比（混合组数 / 总组数）随更新步（8 步滑动平均）

数据：runs/real/s3-* 与各 run 的 eval/*--validation.summary.json。
运行：python scripts/make_curves.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from budget.eval import available_checkpoint_steps, pick_time_steps, timed_steps  # noqa: E402

RUNS_DIR = ROOT / "runs" / "real"
FIG_DIR = ROOT / "docs" / "figs"
SEEDS = (17, 29, 43)
ARMS = {
    "uniform": "全程均匀",
    "cov_uniform": "覆盖后均匀",
    "cov_fixed": "覆盖后固定难度",
    "cov_base": "首轮覆盖 base（30 步）",
}
COLORS = {"uniform": "#1f77b4", "cov_uniform": "#ff7f0e", "cov_fixed": "#2ca02c", "cov_base": "#9467bd"}
MARKERS = {"uniform": "o", "cov_uniform": "s", "cov_fixed": "D", "cov_base": "^"}
RUN_PAT = {
    "uniform": "s3-e1-s{seed}-1230",
    "cov_uniform": "s3-cov-uniform-s{seed}-1230",
    "cov_fixed": "s3-cov-fixed-s{seed}-1230",
    "cov_base": "s3-cov-base-s{seed}-1230",
}


def _read_steps(run_dir: Path) -> dict[int, dict]:
    return {
        int(r["step"]): r
        for r in (json.loads(line) for line in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    }


def _eval_summaries(run_dir: Path, split: str = "validation") -> dict[int, dict]:
    out: dict[int, dict] = {}
    for path in sorted((run_dir / "eval").glob(f"*--{split}.summary.json")):
        m = re.search(r"-step(\d+)--", path.name)
        if not m:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        out[int(m.group(1))] = {
            "passed": int(data["passed"]),
            "n": int(data.get("n") or data.get("total")),
            "pass_rate": float(data["passed"]) / int(data.get("n") or data.get("total")),
        }
    return out


def _all_run_data() -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    for arm, pat in RUN_PAT.items():
        data[arm] = {}
        for seed in SEEDS:
            rid = pat.format(seed=seed)
            rd = RUNS_DIR / rid
            steps = _read_steps(rd)
            avail = available_checkpoint_steps(rd)
            evals = _eval_summaries(rd)
            data[arm][seed] = {"rid": rid, "dir": rd, "steps": steps, "avail": avail, "evals": evals}
    return data


def _time_points(arm: str, info: dict, fractions=(0.25, 0.5, 0.75, 1.0), T=100.0) -> list[dict]:
    if arm in {"cov_base", "cov_fixed"}:
        # 这两个臂只有最终验证点：不补中间点
        final_step = max(info["steps"])
        ev = info["evals"].get(final_step)
        if ev is None:
            return []
        rec = info["steps"][final_step]
        return [{"fraction": None, "step": final_step, "elapsed_h": rec["elapsed_s"] / 3600.0,
                 "tokens": rec["generated_tokens_total"], **ev}]
    picks = pick_time_steps(
        [r for r in timed_steps(info["dir"]) if r.get("archived", True)],
        T,
        available_steps=info["avail"],
        fractions=fractions,
    )
    pts = []
    for key in ("25", "50", "75", "100"):
        step = picks.get(key)
        if step is None:
            pts.append({"fraction": key, "step": None, "elapsed_h": None, "tokens": None, "passed": None, "n": None, "pass_rate": None})
            continue
        rec = info["steps"][int(step)]
        ev = info["evals"].get(int(step))
        if ev is None:
            pts.append({"fraction": key, "step": int(step), "elapsed_h": rec["elapsed_s"] / 3600.0,
                        "tokens": rec["generated_tokens_total"], "passed": None, "n": None, "pass_rate": None})
            continue
        pts.append({"fraction": key, "step": int(step), "elapsed_h": rec["elapsed_s"] / 3600.0,
                    "tokens": rec["generated_tokens_total"], **ev})
    return pts


def _e0_validation_rate() -> tuple[float, int, int]:
    p = ROOT / "runs" / "eval" / "e0--validation.summary.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    n = int(d.get("n") or d.get("total"))
    return d["passed"] / n, int(d["passed"]), n


def fig_val_vs(data: dict, x_key: str, xlabel: str, fname: str) -> None:
    e0_rate, e0_pass, e0_n = _e0_validation_rate()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        for arm in ("uniform", "cov_uniform"):
            pts = [p for p in _time_points(arm, data[arm][seed]) if p.get(x_key) is not None and p.get("pass_rate") is not None]
            if not pts:
                continue
            xs = [p[x_key] for p in pts]
            ys = [p["pass_rate"] * 100.0 for p in pts]
            ax.plot(xs, ys, marker=MARKERS[arm], color=COLORS[arm], linewidth=1.5, markersize=5, label=ARMS[arm])
        for arm in ("cov_base", "cov_fixed"):
            pts = [p for p in _time_points(arm, data[arm][seed]) if p.get(x_key) is not None and p.get("pass_rate") is not None]
            for p in pts:
                ax.scatter([p[x_key]], [p["pass_rate"] * 100.0], marker=MARKERS[arm], color=COLORS[arm], s=55,
                           zorder=5, label=ARMS[arm] if p is pts[0] else None)
        ax.axhline(e0_rate * 100.0, linestyle="--", color="gray", linewidth=1.0)
        ax.set_title(f"seed {seed}", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.set_ylim(40, 70)
    axes[0].set_ylabel("验证集通过率 %（42 题贪心）")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="gray", linestyle="--", linewidth=1.0))
    labels.append(f"E0 基座 {e0_rate*100:.1f}%（{e0_pass}/{e0_n}）")
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("验证通过率随成本变化（仅画已评检查点；缺测点留空；base/fixed 仅有一个评测点）", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    out = FIG_DIR / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def _rolling_mean(ys: list[float], window: int = 8) -> list[float]:
    out = []
    for i in range(len(ys)):
        seg = ys[max(0, i - window + 1): i + 1]
        out.append(sum(seg) / len(seg))
    return out


def fig_mixed(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for arm in ("uniform", "cov_uniform", "cov_fixed", "cov_base"):
        by_step: dict[int, list[float]] = {}
        for seed in SEEDS:
            for step, rec in data[arm][seed]["steps"].items():
                ratio = rec["mixed_groups"] / (rec["samples"] / 4.0) * 100.0 if rec.get("samples") else 0.0
                by_step.setdefault(step, []).append(ratio)
        xs = sorted(by_step)
        ys = [sum(by_step[s]) / len(by_step[s]) for s in xs]
        ax.plot(xs, _rolling_mean(ys), linewidth=1.8, color=COLORS[arm], label=f"{ARMS[arm]}（3 seed 均值）")
    ax.set_xlabel("更新/采样步（step）")
    ax.set_ylabel("混合组占比 %（混合组数 / 组数；8 步滑动平均）")
    ax.set_title("图 3 混合组占比随更新步（119 题全池 3 seed；缺失后段不补点）", fontsize=10)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = FIG_DIR / "fig3_mixed_vs_step.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def main() -> None:
    data = _all_run_data()
    fig_val_vs(data, "elapsed_h", "GPU 小时（检查点累计 elapsed_s / 3600）", "fig1_val_vs_gpu_hours.png")
    fig_val_vs(data, "tokens", "累计生成 token（completion tokens）", "fig2_val_vs_tokens.png")
    fig_mixed(data)
    # 同时输出 E7 时间点表，便于核对
    rows = []
    for arm in ("uniform", "cov_uniform"):
        for seed in SEEDS:
            for p in _time_points(arm, data[arm][seed]):
                rows.append({"arm": arm, "seed": seed, **p})
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
