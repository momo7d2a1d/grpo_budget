"""复算 E7 覆盖消融与 E8 同源去重扩展评测统计（读本机 runs/real 产物，需 numpy）。"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budget.eval import available_checkpoint_steps, pick_time_steps, timed_steps

REPO = ROOT
RUNS = REPO / "runs" / "real"
SEEDS = (17, 29, 43)
RID = {
    "uniform": lambda s: f"s3-e1-s{s}-1230",
    "cov_uniform": lambda s: f"s3-cov-uniform-s{s}-1230",
    "cov_fixed": lambda s: f"s3-cov-fixed-s{s}-1230",
    "cov_base": lambda s: f"s3-cov-base-s{s}-1230",
}

def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def summaries(rid, split="validation"):
    rd_ = RUNS / rid
    out = {}
    for p in (rd_ / "eval").glob(f"*--{split}.summary.json"):
        m = re.search(r"-step(\d+)--", p.name)
        if m:
            d = rd(p)
            out[int(m.group(1))] = {"passed": int(d["passed"]), "n": int(d.get("n") or d.get("total")), "wall_s": d.get("eval_wall_s")}
        elif p.name == f"e0-{split}.summary.json":
            d = rd(p); out["e0"] = {"passed": int(d["passed"]), "n": int(d.get("n") or d.get("total")), "wall_s": d.get("eval_wall_s")}
    return out

# ---------------- E7 ----------------
T = 100.0
e7 = {}
for arm in ("uniform", "cov_uniform"):
    for s in SEEDS:
        rid = RID[arm](s); rd_ = RUNS / rid
        steps = {int(r["step"]): r for r in jl(rd_ / "steps.jsonl")}
        picks = pick_time_steps([r for r in timed_steps(rd_) if r.get("archived", True)], T,
                                available_steps=available_checkpoint_steps(rd_))
        ev = summaries(rid, "validation") if (rd_ / "eval").exists() else {}
        e7[(arm, s)] = {}
        for key in ("25", "50", "75", "100"):
            st = picks[key]; rec = steps[st]
            evs = ev.get(st)
            e7[(arm, s)][key] = {
                "step": st, "elapsed_s": rec["elapsed_s"], "elapsed_min": rec["elapsed_s"] / 60.0,
                "tokens": rec["generated_tokens_total"],
                "passed": evs["passed"] if evs else None, "n": evs["n"] if evs else None,
                "pass_rate": evs["passed"] / evs["n"] if evs else None,
            }
print("== E7 ==")
for key in ("25", "50", "75", "100"):
    for arm in ("uniform", "cov_uniform"):
        vals = [e7[(arm, s)][key] for s in SEEDS]
        ok = [v["passed"] for v in vals]
        print(key, arm, "pass", ok, "mean", round(sum(ok)/3, 2), "rate", round(sum(ok)/3/42*100, 1),
              "mean_min", round(np.mean([v["elapsed_min"] for v in vals]), 1),
              "mean_tokens", round(np.mean([v["tokens"] for v in vals])))
    ps_u = [e7[("uniform", s)][key]["passed"] for s in SEEDS]
    ps_c = [e7[("cov_uniform", s)][key]["passed"] for s in SEEDS]
    print(" diff cov-uniform:", [c - u for c, u in zip(ps_c, ps_u)], "mean", round(np.mean(ps_c)-np.mean(ps_u), 2))
# threshold analysis
print("-- threshold 60% (>=26/42) --")
for key in ("25", "50", "75", "100"):
    reach = {}
    for arm in ("uniform", "cov_uniform"):
        per_seed = {s: e7[(arm, s)][key]["passed"] >= 26 for s in SEEDS}
        mean_reach = np.mean([e7[(arm, s)][key]["passed"] for s in SEEDS]) >= 25.2
        reach[arm] = {"per_seed": per_seed, "mean": bool(mean_reach)}
    print(key, reach)
# first time each arm reaches 60% (>=25.2/42 => >=26); compute saving only if both arms ever reach
order = ("25", "50", "75", "100")
def first_reach(val_fn):
    for key in order:
        if val_fn(key) / 42.0 >= 0.6:
            return key
    return None
saving_mean = None; saving_seed = {}
mean_first = {}
for arm in ("uniform", "cov_uniform"):
    fk = first_reach(lambda k, arm=arm: float(np.mean([e7[(arm, s)][k]["passed"] for s in SEEDS])))
    mean_first[arm] = fk
    if fk is not None:
        mean_first[arm + "_t"] = float(np.mean([e7[(arm, s)][fk]["elapsed_s"] for s in SEEDS]))
if mean_first.get("uniform") and mean_first.get("cov_uniform"):
    tu = mean_first["uniform_t"]; tc = mean_first["cov_uniform_t"]
    saving_mean = {"uniform_fraction": mean_first["uniform"], "cov_fraction": mean_first["cov_uniform"],
                   "uniform_min": tu/60, "cov_min": tc/60, "saving_pct": (tu-tc)/tu*100}
seed_first = {}
for s in SEEDS:
    fu = first_reach(lambda k, s=s: e7[("uniform", s)][k]["passed"])
    fc = first_reach(lambda k, s=s: e7[("cov_uniform", s)][k]["passed"])
    seed_first[s] = {"uniform": fu, "cov_uniform": fc}
    if fu and fc:
        tu = e7[("uniform", s)][fu]["elapsed_s"]; tc = e7[("cov_uniform", s)][fc]["elapsed_s"]
        saving_seed[s] = {"uniform_fraction": fu, "cov_fraction": fc,
                          "uniform_min": tu/60, "cov_min": tc/60, "saving_pct": (tu-tc)/tu*100}
print("first_reach_mean", mean_first)
print("first_reach_seed", seed_first)
print("saving_mean", saving_mean, "saving_seed", saving_seed)

# ---------------- E8 ----------------
def arm_ext_rows(arm, s):
    rid = RID[arm](s)
    if arm == "cov_base":
        p = RUNS / rid / "eval" / "e0-external--external.jsonl"
    else:
        # find step
        steps = jl(RUNS / rid / "steps.jsonl"); step = int(steps[-1]["step"])
        p = RUNS / rid / "eval" / f"{rid}-step{step}--external.jsonl"
    if not p.exists():
        return None, None, None
    rows = {int(r["task_id"]): r for r in jl(p)}
    return rows, p, rid
e8 = {}
for arm in ("cov_fixed", "cov_uniform", "uniform"):
    for s in SEEDS:
        rows, p, rid = arm_ext_rows(arm, s)
        if rows is None:
            print("MISSING E8", arm, s); continue
        e8[(arm, s)] = rows
# E0
e0_rows, e0_p, e0_rid = arm_ext_rows("cov_base", 17)
ext_prompts = jl(REPO / "data" / "prompts" / "external.jsonl")
n_ext = len(ext_prompts); ext_ids = [int(r["task_id"]) for r in ext_prompts]
if e0_rows is not None:
    assert set(e0_rows) == set(ext_ids), "external E0 ids mismatch"
    e0_pass = {t: int(e0_rows[t]["reward"]) for t in ext_ids}
    print("E0 external", sum(e0_pass.values()), "/", n_ext, f"= {sum(e0_pass.values())/n_ext:.1%}")
    for arm in ("cov_fixed", "cov_uniform", "uniform"):
        per = {}
        for s in SEEDS:
            if (arm, s) not in e8: continue
            rows = e8[(arm, s)]
            assert set(rows) == set(ext_ids)
            rew = {t: int(rows[t]["reward"]) for t in ext_ids}
            new = [t for t in ext_ids if rew[t] == 1 and e0_pass[t] == 0]
            reg = [t for t in ext_ids if rew[t] == 0 and e0_pass[t] == 1]
            per[s] = (sum(rew.values()), len(new), len(reg), rows)
        print(arm, {s: per[s][:3] for s in per})
        if len(per) == len(SEEDS):
            mean_pass = np.mean([per[s][0] for s in SEEDS])
            print("  mean", mean_pass, "/", n_ext, f"= {mean_pass/n_ext:.1%}")
            # paired bootstrap helper
            def boot(diff_fn, seed=20261231, B=50000):
                rng = np.random.default_rng(seed)
                idx = rng.integers(0, n_ext, size=(B, n_ext))
                draws = diff_fn[idx].mean(axis=1)
                lo = np.percentile(draws, 2.5); hi = np.percentile(draws, 97.5)
                return float(diff_fn.mean()*100), float(lo*100), float(hi*100)
            def vec_vs(arm2):
                if arm2 == "e0":
                    return np.array([np.mean([int(e8[(arm, s)][t]["reward"]) - e0_pass[t] for s in SEEDS]) for t in ext_ids])
                return np.array([np.mean([int(e8[(arm, s)][t]["reward"]) - int(e8[(arm2, s)][t]["reward"]) for s in SEEDS]) for t in ext_ids])
            for other in ("uniform", "cov_uniform", "e0"):
                if other == arm:
                    continue
                if other != "e0" and (other, SEEDS[0]) not in e8:
                    continue
                d = vec_vs(other)
                print("  diff vs", other, boot(d))
