"""A：seed17 本机离线诊断（不加载模型、不花卡时）。

读 runs/real/e<1..6>-s17/{steps,samples}.jsonl 与 runs/eval/*：
1. 每臂总览：步/份/有效更新/跳过/追加/混合组/覆盖；
2. 访问级重建：选择事件（首批）与追加事件，先验难度分数（选题前累计通过率）、
   实际通过率、混合率；对比 A 臂（E3–E6）与均匀臂（E1/E2）的选题是否偏向「接近 50%」；
3. 轨迹：按步四分位看 prior score / 首批通过率 / 混合率的变化；
4. 评估侧配对比较：各臂各时间点 vs E0（文本变化数、由错变对、由对变错、题号）。

用法：python scripts/diag_seed17.py（本机，读 runs/real 与 runs/eval，不加载模型）
"""
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ARMS = ["e1-s17", "e2-s17", "e3-s17", "e4-s17", "e5-s17", "e6-s17"]
UNIFORM = {"e1-s17", "e2-s17"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def summarize_steps(arm):
    rows = load_jsonl(os.path.join(ROOT, "runs", "real", arm, "steps.jsonl"))
    n = len(rows)

    def rng(a, b):
        seg = rows[a:b]
        return sum(r["passes"] for r in seg) / sum(r["samples"] for r in seg)

    def mean(key, a, b):
        seg = rows[a:b]
        return sum(r[key] for r in seg) / len(seg)

    k = max(1, n // 4)
    return {
        "steps": n,
        "pass_all": rng(0, n),
        "pass_q1": rng(0, k), "pass_q4": rng(n - k, n),
        "mixed_q1": mean("mixed_groups_per_100_samples", 0, k),
        "mixed_q4": mean("mixed_groups_per_100_samples", n - k, n),
        "skipped": sum(1 for r in rows if r["skipped_no_signal"]),
        "append_total": sum(r["append_count"] for r in rows),
        "covered_mean": mean("covered_tasks", 0, n),
        "truncated": sum(r["truncated"] for r in rows),
    }


def reconstruction(arm):
    """按时间序重建选择/追加事件；返回 events 与按步趋势。"""
    rows = load_jsonl(os.path.join(ROOT, "runs", "real", arm, "samples.jsonl"))
    # 初始历史（E3–E6 的 stage=history；每组 4 份探针）
    init_by_task = defaultdict(lambda: [0, 0])
    for r in rows:
        if r.get("stage") == "history":
            init_by_task[int(r["task_id"])][1] += 1
            if r["reward"] == 1.0:
                init_by_task[int(r["task_id"])][0] += 1

    # 访问分组
    vis = {}
    for r in rows:
        if r.get("stage") != "train":
            continue
        vid = r["visit_id"]
        if vid not in vis:
            vis[vid] = {"vid": vid, "step": int(r["step"]), "block": int(r["block"]),
                        "task": int(r["task_id"]), "rows": []}
        vis[vid]["rows"].append(r)

    def vkey(v):
        return (v["step"], v["block"], int(v["vid"].rsplit("-v", 1)[1]))

    uniform = arm in UNIFORM
    events = []
    # 每题的累计统计（含 history 探针）用于算"先验难度分数"
    cum = {t: [p, a] for t, (p, a) in init_by_task.items()}

    for v in sorted(vis.values(), key=vkey):
        rs = sorted(v["rows"], key=lambda x: int(x["slot"]))
        tid = v["task"]
        if tid in cum and cum[tid][1] > 0:
            p = cum[tid][0] / cum[tid][1]
            prior = {"p": p, "score": min(p, 1.0 - p), "attempts": cum[tid][1]}
        else:
            prior = None
        if uniform:
            passes = sum(1 for x in rs if x["reward"] == 1.0)
            n = len(rs)
            ev = {"step": v["step"], "task": tid, "kind": "uniform", "n": n, "passes": passes,
                  "pass_rate": passes / n, "mixed": 0 < passes < n, "prior": prior,
                  "append_passes": None}
            events.append(ev)
            c = cum.setdefault(tid, [0, 0])
            c[0] += passes
            c[1] += n
        else:
            first = sum(1 for x in rs[:4] if x["reward"] == 1.0)
            app = sum(1 for x in rs[4:] if x["reward"] == 1.0) if len(rs) > 4 else None
            ev = {"step": v["step"], "task": tid, "kind": "sel", "n": 4, "passes": first,
                  "pass_rate": first / 4.0, "mixed": 0 < first < 4, "prior": prior,
                  "append_passes": app}
            events.append(ev)
            c = cum.setdefault(tid, [0, 0])
            c[0] += first
            c[1] += 4
            if app is not None:
                c[0] += app
                c[1] += 4
    return events


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def fmt(x, pct=False):
    if x is None:
        return "  -  "
    return f"{x * 100:5.1f}%" if pct else f"{x:5.2f}"


def analyze_arm(arm, events):
    sels = [e for e in events if e["kind"] == "sel"] if arm not in UNIFORM else events
    with_prior = [e for e in sels if e["prior"] is not None]
    bins = {"p=0": 0, "p<0.25": 0, "0.25-0.5": 0, "0.5": 0, "0.5-0.75": 0, "p>0.75": 0, "p=1": 0}
    for e in with_prior:
        p = e["prior"]["p"]
        if p == 0:
            bins["p=0"] += 1
        elif p == 1:
            bins["p=1"] += 1
        elif p == 0.5:
            bins["0.5"] += 1
        elif p < 0.25:
            bins["p<0.25"] += 1
        elif p < 0.5:
            bins["0.25-0.5"] += 1
        elif p < 0.75:
            bins["0.5-0.75"] += 1
        else:
            bins["p>0.75"] += 1
    # 按步四分位
    steps = sorted({e["step"] for e in sels})
    q = max(1, len(steps) // 4)
    out = {}
    for name, ss in (("q1", set(steps[:q])), ("q2", set(steps[q:2 * q])), ("q3", set(steps[2 * q:3 * q])),
                     ("q4", set(steps[-q:]))):
        seg = [e for e in sels if e["step"] in ss]
        wp = [e for e in seg if e["prior"] is not None]
        out[name] = {
            "pass": mean(e["pass_rate"] for e in seg),
            "mixed": mean(1.0 if e["mixed"] else 0.0 for e in seg),
            "prior_score": mean(e["prior"]["score"] for e in wp),
            "n": len(seg),
        }
    apps = [e for e in events if e.get("append_passes") is not None]
    app_pass = mean(e["append_passes"] / 4.0 for e in apps) if apps else None
    return {
        "n_sel": len(sels), "pass_sel": mean(e["pass_rate"] for e in sels),
        "mixed_sel": mean(1.0 if e["mixed"] else 0.0 for e in sels),
        "n_with_prior": len(with_prior),
        "prior_score": mean(e["prior"]["score"] for e in with_prior),
        "prior_p": mean(e["prior"]["p"] for e in with_prior),
        "bins": bins,
        "n_append": len(apps), "pass_append": app_pass,
        "trend": out,
    }


def eval_compare(arm):
    base = {r["task_id"]: r for r in load_jsonl(os.path.join(ROOT, "runs", "eval", "e0--validation.jsonl"))}
    out = []
    evdir = os.path.join(ROOT, "runs", "eval")
    for fn in sorted(os.listdir(evdir)):
        if fn.startswith(arm + "-t") and fn.endswith("--validation.jsonl"):
            frac = fn.split("-t")[1].split("--")[0]
            rows = {r["task_id"]: r for r in load_jsonl(os.path.join(evdir, fn))}
            up = [t for t in base if base[t]["reward"] != 1.0 and rows[t]["reward"] == 1.0]
            down = [t for t in base if base[t]["reward"] == 1.0 and rows[t]["reward"] != 1.0]
            txtchanged = [t for t in base if base[t]["text"] != rows[t]["text"]]
            out.append({"frac": frac, "text_changed": len(txtchanged), "up": up, "down": down,
                        "pass": sum(1 for t in base if rows[t]["reward"] == 1.0)})
    return out


def main():
    all_ev = {}
    print("== 1) 每臂总览（steps.jsonl）==")
    for arm in ARMS:
        s = summarize_steps(arm)
        print(f"{arm}: steps={s['steps']} pass_all={fmt(s['pass_all'], True)} q1={fmt(s['pass_q1'], True)} q4={fmt(s['pass_q4'], True)} "
              f"mixed_q1={fmt(s['mixed_q1'])} mixed_q4={fmt(s['mixed_q4'])} skipped={s['skipped']} append={s['append_total']} "
              f"covered/step={fmt(s['covered_mean'])} truncated={s['truncated']}")

    print("\n== 2) 选择事件（首批）与先验难度 ==")
    for arm in ARMS:
        ev = reconstruction(arm)
        all_ev[arm] = ev
        a = analyze_arm(arm, ev)
        print(f"{arm}: n_sel={a['n_sel']} pass={fmt(a['pass_sel'], True)} mixed={fmt(a['mixed_sel'], True)} "
              f"n_prior={a['n_with_prior']} prior_p={fmt(a['prior_p'], True)} prior_score={fmt(a['prior_score'])} "
              f"| append n={a['n_append']} pass={fmt(a['pass_append'], True)}")
        print("    prior p bins:", a["bins"])
        for k in ("q1", "q2", "q3", "q4"):
            t = a["trend"][k]
            print(f"    {k}: n={t['n']:3d} pass={fmt(t['pass'], True)} mixed={fmt(t['mixed'], True)} prior_score={fmt(t['prior_score'])}")

    print("\n== 3) 预测校准：先验 p 与实际首批通过率（A 臂合并 E3–E6，按先验 p 分箱）==")
    merged = [e for arm in ("e3-s17", "e4-s17", "e5-s17", "e6-s17") for e in all_ev[arm]
              if e["kind"] == "sel" and e["prior"] is not None]
    groups = {"p=0": [], "p=0.25": [], "p=0.5": [], "p=0.75": [], "p=1": []}
    for e in merged:
        p = e["prior"]["p"]
        key = min(groups, key=lambda k: abs(float(k.split("=")[1]) - p))
        groups[key].append(e["pass_rate"])
    for k, v in groups.items():
        print(f"  prior {k}: n={len(v)} 实际首批通过率={fmt(mean(v), True)}")

    print("\n== 4) 评估配对比较（各时间点 vs E0，42 题）==")
    for arm in ARMS:
        for row in eval_compare(arm):
            print(f"{arm} t{row['frac']}: pass={row['pass']}/42 text_changed={row['text_changed']} "
                  f"up={row['up']} down={row['down']}")


if __name__ == "__main__":
    main()
