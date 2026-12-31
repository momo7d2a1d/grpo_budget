from __future__ import annotations

import json
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from urllib.parse import unquote, urlparse
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree as ET

import argparse  # noqa: E402

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "src"))
from budget.eval import available_checkpoint_steps, pick_time_steps, timed_steps  # noqa: E402

_ap = argparse.ArgumentParser(description="由仓库日志/评测结果生成最终 Word 报告")
_ap.add_argument("--out", default=str(repo / "docs" / "项目二_GRPO最终报告.docx"), help="输出 docx 路径")
_ap.add_argument("--copy-to", action="append", default=[], help="额外复制到的路径（可多次）")
_args = _ap.parse_args()
dest = Path(_args.out)
D = Document()
D.core_properties.title = "项目二 GRPO 自适应采样与训练效率优化 最终报告"
D.core_properties.author = "项目二研究记录"
D.core_properties.subject = "Qwen3.5-2B 在 MBPP 上的可学习性诊断与三阶段采样策略对照"
sec = D.sections[0]
sec.page_width = Inches(8.5)
sec.page_height = Inches(11)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
sec.header_distance = Inches(.46)
sec.footer_distance = Inches(.47)


def node(tag, **kw):
    x = OxmlElement("w:" + tag)
    for k, v in kw.items():
        x.set(qn("w:" + k), str(v))
    return x


def font(x, size=12, bold=False, color="16212A", east=None):
    x.font.name = "Times New Roman"
    x.font.size = Pt(size)
    x.font.bold = bold
    x.font.color.rgb = RGBColor.from_string(color)
    el = x._element.get_or_add_rPr().find(qn("w:rFonts"))
    for att in list(el.attrib):
        if "theme" in att.lower():
            del el.attrib[att]
    el.set(qn("w:eastAsia"), east or ("微软雅黑" if bold else "宋体"))
    el.set(qn("w:cs"), "Times New Roman")
    return x


for name, size, b in [("Normal", 12, False), ("Heading 1", 15, True), ("Heading 2", 13, True),
                      ("Title", 18, True), ("Footer", 10, False), ("Header", 10, False)]:
    sty = D.styles[name]
    font(sty, size, b, "000000" if b else "16212A")
    f = sty.paragraph_format
    f.space_before = Pt(11 if name.startswith("Heading") else 0)
    f.space_after = Pt(6)
    f.line_spacing = 1.1
    f.widow_control = True
    for x in sty.element.xpath("./w:pPr/w:pBdr|./w:rPr/w:spacing"):
        x.getparent().remove(x)
    if b:
        f.keep_with_next = True
foot = sec.footer.paragraphs[0]
foot.alignment = Align.CENTER
font(foot.add_run("项目二　GRPO 自适应采样研究　　　"), 10, color="526373")
foot._p.append(node("fldSimple", instr=" PAGE "))


def para(s, lead="", space=6):
    p = D.add_paragraph()
    p.paragraph_format.space_after = Pt(space)
    if lead:
        font(p.add_run(lead), 12, True, "101D29")
    p.add_run(s)
    return p


def head(t, first=False):
    p = D.add_paragraph(t, "Heading 1")
    if first:
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)
    return p


def note(t, *links):
    p = D.add_paragraph()
    f = p.paragraph_format
    f.space_before = Pt(3)
    f.space_after = Pt(5)
    f.line_spacing = 1.08
    font(p.add_run(t), 10.5, color="435969")
    for i, (label, path) in enumerate(links):
        assert path.is_file(), path
        if i:
            font(p.add_run("　"), 10.5)
        lk = p.part.relate_to(path.as_uri(), RT.HYPERLINK, is_external=True)
        h = OxmlElement("w:hyperlink")
        h.set(qn("r:id"), lk)
        run = font(p.add_run(label), 10.5, False, "145C77")
        run.underline = True
        h.append(run._r)
        p._p.append(h)
    return p


def table(headers, rows, widths, nums=(), pad=4, sz=11, label=True, wrap=False):
    assert abs(sum(widths) - 6.5) < .001
    tab = D.add_table(rows=0, cols=len(widths))
    tab.autofit = False
    for c, w in zip(tab.columns, widths):
        c.width = Inches(w)
    pr = tab._tbl.tblPr
    borders = node("tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(node(edge, val="single", sz=5, color="D9D9D9"))
    pr.append(borders)
    margins = node("tblCellMar")
    for edge in ("left", "right"):
        margins.append(node(edge, w=90, type="dxa"))
    for edge in ("top", "bottom"):
        margins.append(node(edge, w=int(20 * pad), type="dxa"))
    pr.append(margins)
    for i, data in enumerate([headers] + rows):
        assert len(data) == len(widths)
        row = tab.add_row()
        rp = row._tr.get_or_add_trPr()
        rp.append(node("cantSplit"))
        if not i:
            rp.append(node("tblHeader"))
        for j, (cell, w, txt) in enumerate(zip(row.cells, widths, data)):
            cell.width = Inches(w)
            cell.vertical_alignment = VA.TOP if (wrap and i) else VA.CENTER
            cell._tc.get_or_add_tcPr().append(
                node("shd", fill="284A60" if not i else ("F0F5F8" if i % 2 == 0 else "FFFFFF")))
            p = cell.paragraphs[0]
            f = p.paragraph_format
            f.space_before = Pt(0)
            f.space_after = Pt(0)
            f.line_spacing = 1.09
            f.keep_with_next = not i
            if j in nums:
                p.alignment = Align.RIGHT
            font(p.add_run(txt), sz, not i or (j == 0 and label), "FFFFFF" if not i else "122938")
    return tab


def jl(path):
    return [json.loads(s) for s in Path(path).read_text("utf-8").splitlines() if s.strip()]


def rd(path):
    return json.loads(Path(path).read_text("utf-8"))


runs = repo / "runs" / "real"
seeds = [17, 29, 43]
steps = {
    "base": {17: 30, 29: 30, 43: 30},
    "cov_fixed": {17: 54, 29: 48, 43: 41},
    "cov_uniform": {17: 54, 29: 47, 43: 40},
    "uniform": {17: 52, 29: 49, 43: 56},
}
rid_of = {
    "base": lambda s: f"s3-cov-base-s{s}-1230",
    "cov_fixed": lambda s: f"s3-cov-fixed-s{s}-1230",
    "cov_uniform": lambda s: f"s3-cov-uniform-s{s}-1230",
    "uniform": lambda s: f"s3-e1-s{s}-1230",
}
arm_names = {"base": "首轮覆盖检查点", "cov_fixed": "覆盖后固定难度",
             "cov_uniform": "覆盖后均匀", "uniform": "均匀基线"}


def eval_summary(arm, seed, split="validation"):
    rid = rid_of[arm](seed)
    label = f"{rid}-step{steps[arm][seed]}"
    return rd(runs / rid / "eval" / f"{label}--{split}.summary.json"), rid


def val_score(arm, seed):
    s, _ = eval_summary(arm, seed)
    assert s["split"] == "validation" and s["n"] == 42
    return int(s["passed"])


def test_score(arm, seed):
    s, _ = eval_summary(arm, seed, "test")
    assert s["split"] == "test" and s["n"] == 257
    return int(s["passed"])


val_scores = {a: {s: val_score(a, s) for s in seeds} for a in arm_names}
expected_val = {
    "base": {17: 24, 29: 27, 43: 29},
    "cov_fixed": {17: 26, 29: 26, 43: 27},
    "cov_uniform": {17: 22, 29: 28, 43: 29},
    "uniform": {17: 24, 29: 24, 43: 25},
}
assert val_scores == expected_val, val_scores
test_scores = {a: {s: test_score(a, s) for s in seeds} for a in ("cov_fixed", "uniform")}

e0_test_path = runs / "s3-cov-base-s17-1230" / "eval" / "e0-test--test.summary.json"
e0_test = rd(e0_test_path)
assert e0_test["n"] == 257
e0_rows = {int(r["task_id"]): int(r["reward"]) for r in jl(
    runs / "s3-cov-base-s17-1230" / "eval" / "e0-test--test.jsonl")}
assert len(e0_rows) == 257 and sum(e0_rows.values()) == int(e0_test["passed"])
e0_test_passed = int(e0_test["passed"])

e0_val = {int(r["task_id"]): int(r["reward"]) for r in jl(repo / "runs" / "eval" / "e0--validation.jsonl")}
assert len(e0_val) == 42 and sum(e0_val.values()) == 21


# ---- E7：uniform vs coverage_uniform，25/50/75/100% 时间点 ----
def _e7_points(arm, seed):
    rid = rid_of[arm](seed)
    root = runs / rid
    rows = jl(root / "steps.jsonl")
    by = {int(r["step"]): r for r in rows}
    picks = pick_time_steps(
        [r for r in timed_steps(root) if r.get("archived", True)], 100.0,
        available_steps=available_checkpoint_steps(root),
    )
    out = {}
    for key in ("25", "50", "75", "100"):
        st = int(picks[key])
        ev = rd(root / "eval" / f"{rid}-step{st}--validation.summary.json")
        out[key] = dict(step=st, passed=int(ev["passed"]), n=int(ev["n"]),
                        elapsed_min=by[st]["elapsed_s"] / 60.0, tokens=int(by[st]["generated_tokens_total"]))
    return out


e7 = {a: {s: _e7_points(a, s) for s in seeds} for a in ("uniform", "cov_uniform")}
E7_FR = ("25", "50", "75", "100")


def e7_mean(arm, key, field):
    return sum(e7[arm][s][key][field] for s in seeds) / 3.0


def e7_first_reach(arm, seed=None, field="passed"):
    for key in E7_FR:
        val = e7[arm][seed][key][field] if seed is not None else e7_mean(arm, key, field)
        if val / 42.0 >= 0.6:
            return key
    return None


e7_first = {a: {s: e7_first_reach(a, s) for s in seeds} for a in ("uniform", "cov_uniform")}
e7_first_mean = {a: e7_first_reach(a) for a in ("uniform", "cov_uniform")}
e7_saving_seed = {}
for s in seeds:
    fu, fc = e7_first["uniform"][s], e7_first["cov_uniform"][s]
    if fu and fc:
        tu = e7["uniform"][s][fu]["elapsed_min"]
        tc = e7["cov_uniform"][s][fc]["elapsed_min"]
        e7_saving_seed[s] = dict(uniform_fraction=fu, cov_fraction=fc, uniform_min=tu, cov_min=tc,
                                 saving_pct=(tu - tc) / tu * 100.0)
assert set(e7_saving_seed) == {43}, e7_saving_seed


# ---- E8：同源去重扩展题集（128 题，固定抽样 seed 20261231）----
ext_manifest = rd(repo / "data" / "external_manifest.json")
ext_ids = [int(t) for t in ext_manifest["sample_task_ids"]]
assert ext_manifest["sample_size"] == len(ext_ids) == 128 and ext_manifest["reference_valid"] == 509
e0_ext_path = runs / "s3-cov-base-s17-1230" / "eval" / "e0-external--external.summary.json"
e0_ext = rd(e0_ext_path)
e0_ext_rows = {int(r["task_id"]): int(r["reward"]) for r in jl(
    runs / "s3-cov-base-s17-1230" / "eval" / "e0-external--external.jsonl")}
assert len(e0_ext_rows) == 128 and sum(e0_ext_rows.values()) == int(e0_ext["passed"])

ext_methods = {"cov_fixed": "覆盖后固定难度", "cov_uniform": "覆盖后均匀", "uniform": "全程均匀"}
ext_rows = {}
ext_scores = {}
ext_changes = {}
for a in ext_methods:
    ext_rows[a] = {}
    ext_scores[a] = {}
    ext_changes[a] = {}
    for s in seeds:
        rid = rid_of[a](s)
        label = f"{rid}-step{steps[a][s]}"
        rows = {int(r["task_id"]): int(r["reward"]) for r in jl(runs / rid / "eval" / f"{label}--external.jsonl")}
        assert set(rows) == set(ext_ids)
        ext_rows[a][s] = rows
        ext_scores[a][s] = sum(rows.values())
        ext_changes[a][s] = (
            sum(1 for t in ext_ids if rows[t] == 1 and e0_ext_rows[t] == 0),
            sum(1 for t in ext_ids if rows[t] == 0 and e0_ext_rows[t] == 1),
        )
ext_mean = {a: sum(ext_scores[a].values()) / 3.0 for a in ext_methods}
e0_ext_passed = int(e0_ext["passed"])


def ext_vec(arm, other):
    if other == "e0":
        return np.array([np.mean([ext_rows[arm][s][t] - e0_ext_rows[t] for s in seeds]) for t in ext_ids])
    return np.array([np.mean([ext_rows[arm][s][t] - ext_rows[other][s][t] for s in seeds]) for t in ext_ids])


_BOOT_IDX = np.random.default_rng(20261231).integers(0, len(ext_ids), size=(50000, len(ext_ids)))


def boot_pp(vec):
    mean = float(vec.mean() * 100.0)
    draws = vec[_BOOT_IDX].mean(axis=1)
    return mean, float(np.percentile(draws, 2.5) * 100.0), float(np.percentile(draws, 97.5) * 100.0)


ext_boot = {}
for a in ext_methods:
    for other in ("e0", "uniform", "cov_uniform"):
        if other == a:
            continue
        if other != "e0" and other not in ext_methods:
            continue
        ext_boot[(a, other)] = boot_pp(ext_vec(a, other))


# ---- 成本与评测耗时 ----
def cost_row(arm, seed):
    rid = rid_of[arm](seed)
    c = rd(runs / rid / "cost.json")
    return c


costs = {a: {s: cost_row(a, s) for s in seeds} for a in arm_names}
unique_train_s = 0.0
for a in arm_names:
    for s in seeds:
        c = costs[a][s]
        if a == "base":
            unique_train_s += c["elapsed_s"]
        elif a in ("cov_fixed", "cov_uniform"):
            unique_train_s += c["elapsed_s"] - costs["base"][s]["elapsed_s"]
        else:
            unique_train_s += c["elapsed_s"]
unique_train_h = unique_train_s / 3600.0


def change_counts(arm, seed, split):
    rid = rid_of[arm](seed)
    label = f"{rid}-step{steps[arm][seed]}"
    rows = {int(r["task_id"]): int(r["reward"]) for r in jl(runs / rid / "eval" / f"{label}--{split}.jsonl")}
    ref = e0_val if split == "validation" else e0_rows
    return sum(1 for t in rows if rows[t] > ref[t]), sum(1 for t in rows if rows[t] < ref[t])


val_changes = {a: {s: change_counts(a, s, "validation") for s in seeds} for a in arm_names}
test_changes = {a: {s: change_counts(a, s, "test") for s in seeds} for a in ("cov_fixed", "uniform")}


def diag_stats(seed):
    root = runs / f"v3-e1-diag12-lr5e5-s{seed}-1229"
    ev = rd(root / "probe" / "summary.json")
    pts = ev["points"]
    assert [p["updates"] for p in pts] == [0, 10, 20]
    steps_rows = jl(root / "steps.jsonl")
    d = [s["logp_gap_delta"] for s in steps_rows if s.get("logp_gap_delta") is not None]
    adv = sum(s.get("clip_adv_tokens") or 0 for s in steps_rows)
    hit = sum(s.get("clip_clipped_tokens") or 0 for s in steps_rows)
    return dict(train=[p["train"]["passed"] for p in pts], val=[p["validation"]["passed"] for p in pts],
                l2=pts[-1]["delta_l2"], dmean=sum(d)/len(d), dpos=sum(x > 0 for x in d),
                clip=hit / adv if adv else 0.0)


diag = {s: diag_stats(s) for s in seeds}
assert diag[17]["train"] == [20, 23, 32] and diag[17]["val"] == [21, 24, 25]
assert diag[29]["train"] == [16, 26, 27] and diag[29]["val"] == [21, 22, 25]
assert diag[43]["train"] == [17, 22, 30] and diag[43]["val"] == [21, 23, 26]


def full_stats(arm, seed):
    root = runs / rid_of[arm](seed)
    m = rd(root / "manifest.json")
    steps_rows = jl(root / "steps.jsonl")
    samples = jl(root / "samples.jsonl")
    d = [s["logp_gap_delta"] for s in steps_rows if s.get("logp_gap_delta") is not None]
    return dict(steps=m["sampling_steps"], updates=m["optimizer_updates"], skipped=m["skipped_no_signal"],
                minutes=m["elapsed_s"] / 60,
                train_pass=sum(s["passes"] for s in steps_rows), train_n=sum(s["samples"] for s in steps_rows),
                mixed=sum(s["mixed_groups"] for s in steps_rows), groups=sum(s["groups"] for s in steps_rows),
                truncated=sum(s["truncated"] for s in steps_rows), timeouts=sum(s["timeouts"] for s in steps_rows),
                tokens=m["ledger"]["generated_tokens"], unique_tasks=len({s["task_id"] for s in samples}),
                dmean=sum(d) / len(d) if d else 0.0, dpos=sum(x > 0 for x in d), dn=len(d),
                clip_hit=sum(s.get("clip_clipped_tokens") or 0 for s in steps_rows),
                clip_adv=sum(s.get("clip_adv_tokens") or 0 for s in steps_rows))


fstats = {a: {s: full_stats(a, s) for s in seeds} for a in arm_names}


def mean3(d):
    return sum(d.values()) / 3


def pct(x, n):
    return f"{x}/{n} = {x / n:.1%}"


D.add_paragraph("项目二　GRPO 自适应采样与训练效率优化", "Title")
note("2026 年 12 月 31 日　　Qwen3.5-2B　　MBPP 代码生成　　最终报告（含 E7 覆盖消融与 E8 同源去重扩展评测）")

cf_mean_test = mean3(test_scores["cov_fixed"])
un_mean_test = mean3(test_scores["uniform"])
para(
    f"在本轮模型、题池与 20 次更新的限制下，较小学习率（1e-6、1e-5）未带来可重复的验证改善；学习率提高到 5e-5 后，"
    f"12 题诊断池三个 seed 全部复现训练与验证提升（验证 25/25/26，初始 21/42）。119 题全池三 seed 对照：首轮覆盖检查点"
    f"耗时 58–71 分钟，验证均值 {mean3(val_scores['base']):.2f}/42（{mean3(val_scores['base'])/42:.1%}）；"
    f"约 100 分钟同卡时下，覆盖后固定难度与覆盖后均匀均为 {mean3(val_scores['cov_fixed']):.2f}/42"
    f"（{mean3(val_scores['cov_fixed'])/42:.1%}），全程均匀基线为 {mean3(val_scores['uniform']):.2f}/42"
    f"（{mean3(val_scores['uniform'])/42:.1%}）。",
    "核心结论　"
)
para(
    f"E7 覆盖消融（只改变首轮是否覆盖全部 119 题，后续都固定为均匀采样，T=100 分钟，三 seed，25/50/75/100% 时间点）："
    f"三 seed 均值上覆盖后均匀 {e7_mean('cov_uniform','25','passed'):.2f}/{e7_mean('cov_uniform','50','passed'):.2f}/"
    f"{e7_mean('cov_uniform','75','passed'):.2f}/{e7_mean('cov_uniform','100','passed'):.2f} vs 全程均匀 "
    f"{e7_mean('uniform','25','passed'):.2f}/{e7_mean('uniform','50','passed'):.2f}/{e7_mean('uniform','75','passed'):.2f}/"
    f"{e7_mean('uniform','100','passed'):.2f}（42 题）。75% 点覆盖后均匀首次达到 60%（{e7_mean('cov_uniform','75','passed')/42:.1%}），"
    f"全程均匀到 100% 点仍为 {e7_mean('uniform','100','passed')/42:.1%} 未达 60%，因此三 seed 平均节时比例不可计算；"
    f"只有 seed 43 两臂在已评点上都达到 60%（覆盖 50% 点 27/42、43.35 分钟；均匀 100% 点 26/42、99.19 分钟），"
    f"按 25% 网格检查点粗估节时约 56.3%，仅单 seed 且网格很粗，不能作为稳定节时证据。固定历史难度选择（coverage_fixed，按首轮固定历史难度）与补采没有并入 E7 归因；真正按最新历史更新的动态选题本轮未实现。"
)
para(
    f"257 题测试集按锁定协议一次性评测：基座 E0 为 {pct(e0_test_passed, 257)}，覆盖后固定难度三 seed 均值 "
    f"{cf_mean_test:.1f}/257（{cf_mean_test / 257:.1%}），均匀基线三 seed 均值 {un_mean_test:.1f}/257（{un_mean_test / 257:.1%}）；"
    f"固定难度略高于 E0、全程均匀略低于 E0，配对 95% 区间均跨零，验证集收益未在测试集复现。E8 同源去重扩展评测（MBPP full 去重 509 题，"
    f"固定抽样 128 题）：E0 {e0_ext_passed}/128 = {e0_ext_passed/128:.1%}；覆盖后固定难度均值 {ext_mean['cov_fixed']:.2f}/128 = "
    f"{ext_mean['cov_fixed']/128:.1%}，覆盖后均匀 {ext_mean['cov_uniform']:.2f}/128 = {ext_mean['cov_uniform']/128:.1%}，"
    f"全程均匀 {ext_mean['uniform']:.2f}/128 = {ext_mean['uniform']/128:.1%}；三种训练方法均值均略高于 E0，但所有配对 95% 区间都跨零，"
    f"同源去重扩展题集同样不足以确认稳定泛化提升。已用过的 257 题测试集继续与调参隔离。"
)
note("本轮代码与文档已提交并推送；本机完整测试与数值来自本机 runs/real、runs/eval 与 data/external_manifest.json 归档。",
     ("进度记录", repo / "PROJECT_STATUS.md"), ("运行说明", repo / "README.md"))

head("一、实验设置")
para("项目比较同卡时下不同采样策略能否提高 Qwen3.5-2B 在 MBPP 代码生成上的验证通过率。数据固定为 MBPP sanitized："
     "train 119 题、validation 42 题、test 257 题，三划分题号无交叉；E8 同源去重扩展评测另由 MBPP full 与现有划分去重后固定抽样。"
     "所有生成与评测使用同一提示模板、关闭思考模式；训练采样为温度 1、top-p 1、top-k 0、重复惩罚 1（完整词表分布），"
     "最大生成 384 token；隔离判题由本机 Docker 一次性容器承担。")
table(["项目", "锁定设置"], [
    ["基座与精度", "Qwen3.5-2B（bf16），关闭思考"],
    ["适配器", "LoRA r=8 / alpha=16 / dropout=0；114 个文本线性层，3,691,008 参数（0.1665%）；适配器权重为 FP32"],
    ["优化器", "AdamW，lr=5e-5，weight_decay=0，max_grad_norm=1.0，bf16 梯度检查点"],
    ["训练结构", "每采样步 2 块 × 2 题 × 4 份 = 16 份；组内优势 (r−m)/(s+1e-6)，PPO clip_eps=0.2，无 KL"],
    ["第二阶段诊断池", "12 题：616,633,726,730,732,744,754,760,767,770,778,779；20 次有效更新；检查点 0/10/20 各评 48 份固定训练题 + 42 题验证"],
    ["第三阶段全池协议", "119 题；首轮覆盖 30 个采样步（120 题次：119 题各一次 + 1 次回访）由共享 base 承担；"
     "两覆盖分支从 step-30 复制权重/优化器/RNG/历史/日志续跑到同卡时 T=100 分钟；均匀基线从零跑 100 分钟；"
     "最终检查点做 42 题验证集贪心 1 次/题"],
    ["E7 覆盖消融", "复用全池已有检查点；只比较全程均匀与首轮覆盖后均匀；在 T=100 分钟的 25/50/75/100% 时间点取不超过上限的最后完整检查点评 validation 42 题；60% 门槛 ≥26/42"],
    ["E8 同源去重扩展评测", "MBPP full 974 行 → 排除现有 418 题与 9 条排除项 → 去重去 38 题 → 509 题参考解全部通过 Docker 判题 → seed 20261231 固定抽 128 题；E0 + 3 方法 × 3 seed 共 10 组评测"],
    ["评测与判题", "validation/test/external 均为贪心、每题一次、同一提示模板、max_new_tokens=384；本机 Docker 隔离判题器同一套；白名单覆盖 train/validation/test/external/自检探针"],
    ["硬件", "第二阶段与 E7/E8 评测 RTX 4080 SUPER 32G vGPU；第三阶段训练 RTX 3090 24G；E7 大部分时间点在 3090 评测，云端自动关机后缺失的 7 个点在 4080S vGPU 补跑；E8 全部 10 组在 4080S vGPU 完成"],
], [1.25, 5.25], pad=3.2, sz=10.5, wrap=True)

head("二、第二阶段：可学习性诊断与学习率扫描")
para("早期 E1 与 A2 的学习率为 1e-6，A3 为 1e-5；三组更新 20 次后均通过 21/42 道验证题。A2 的 12 题池反复训练"
     "也没有增加有效反馈；A3 的权重变化约为基线的 11 倍，仍无新增通过题。本地核查 320 份训练回答：掩码/logp/长度"
     "不变量 0 错，优势重算 20 步完全一致且符号正确；228 个 LoRA 张量为 FP32，优化器状态 FP32，最大单参数变化约 20×lr，"
     "排除 bf16 舍入与实现缺陷，瓶颈是有效更新步长。")
table(["seed 17, lr", "采样步/更新", "诊断题 48 份", "验证 42 题", "最终 ΔL2", "方向 delta 均值（正步）", "实际裁剪"], [
    ["1e-6", "20/20", "20→20→21", "21→21→21", "0.0101", "+0.00054（12/20）", "0.052%"],
    ["1e-5", "20/20", "20→19→19", "21→21→21", "0.1085", "−0.00042（9/20）", "0.082%"],
    ["5e-5", "21/20（1 跳过）", "20→23→32", "21→24→25", "0.5480", "+0.00678（20/20）", "0.006%"],
], [.72, 1.0, 1.18, 1.02, .78, 1.3, .5], (0, 1, 2, 3, 4, 5, 6), pad=2.6, sz=10.5)
para("lr=1e-5 的权重变化约为 1e-6 的 10.7 倍但方向差没有放大；lr=5e-5 首次出现明确信号：方向差几乎每步为正，"
     "检查点 20 诊断题 32/48、验证 25/42。三个独立 seed 在相同 12 题协议下全部复现：", "学习率扫描结果　")
table(["种子", "诊断题 0→10→20 /48", "验证 0→10→20 /42", "最终 ΔL2", "方向 delta 均值（正步）", "实际裁剪"],
      [[str(s), "→".join(map(str, diag[s]["train"])), "→".join(map(str, diag[s]["val"])),
        f"{diag[s]['l2']:.3f}", f"{diag[s]['dmean']:+.5f}（{diag[s]['dpos']}/20）",
        f"{diag[s]['clip']:.3%}"] for s in seeds],
      [.55, 1.45, 1.4, .8, 1.55, .75], (0, 1, 2, 3, 4, 5), pad=2.6, sz=10.5)
para("诊断结论：训练反馈足够（混合组 60–61/80）、实际裁剪可忽略（<0.1%）、权重与优化器链路正常；"
     "lr=1e-6 与 1e-5 的有效步长不足以在 20 次更新内改变行为，lr=5e-5 越过可测阈值。")

head("三、第三阶段：119 题全池三 seed 策略对照与 E7 覆盖消融")
para("首轮覆盖：打乱 119 题后每题访问一次（4 份），共 120 题次、30 个采样步；两覆盖分支共享同一 step-30 检查点并复制日志续跑。"
     "均匀基线从零按原均匀采样跑同卡时 T=100 分钟。所有运行 lr=5e-5，最终检查点评 42 题验证集（贪心）。")
rows = []
for label, a in [("首轮覆盖 base（约 58–71 分钟）", "base"), ("覆盖后固定难度（100 分钟）", "cov_fixed"),
                 ("覆盖后均匀（100 分钟）", "cov_uniform"), ("均匀基线（100 分钟）", "uniform")]:
    rows.append([label] + [str(val_scores[a][s]) for s in seeds] +
                [f"{mean3(val_scores[a]):.2f}/42 = {mean3(val_scores[a])/42:.1%}"])
table(["策略", "seed 17", "seed 29", "seed 43", "三 seed 均值"], rows,
      [2.1, .8, .8, .8, 2.0], (1, 2, 3, 4), pad=2.8, sz=10.5)
para("训练量：首轮覆盖 base 为 30 步（29–30 次有效更新，58–71 分钟，覆盖 119/119 题）；覆盖后固定难度 41–54 步"
     "（38–54 次更新，覆盖 119/119）；覆盖后均匀 40–54 步（37–50 次更新，覆盖 119/119）；均匀基线 49–56 步"
     "（46–52 次更新，只访问 97–103/119 题）。各臂每步方向差均值约 +0.006～+0.011、多数步为正；实际 token 裁剪 "
     "<0.1%；覆盖后分支仍有正方向（seed17 24/24 与 20/20、seed29 16/18 与 16/17、seed43 9/9 与 8/8）。", "训练与信号　")
para("相对 E0 的验证集变化（改进题数 / 退步题数）："
     + "；".join(f"{arm_names[a]} " + "/".join(f"{val_changes[a][s][0]}/{val_changes[a][s][1]}" for s in seeds) for a in arm_names)
     + "。三 seed 均值：首轮覆盖 26.67/42（63.5%），覆盖后固定 26.33/42（62.7%），覆盖后均匀 26.33/42（62.7%），"
       "均匀基线 24.33/42（57.9%）。")
para("全池最终点判断：首轮覆盖检查点耗时 58–71 分钟，验证均值 63.5%；约 100 分钟时两种覆盖策略均为 62.7%，全程均匀为 57.9%。"
     "覆盖策略的独立贡献由 E7 检验；固定难度与覆盖后均匀均值相同，没有证据支持固定难度优于覆盖后均匀。")

para("E7 使用同一批检查点做覆盖单因素消融：只比较全程均匀（uniform）与首轮覆盖后均匀（coverage_uniform），后续都固定为均匀规则；"
     "T=100 分钟、3 seed，在 25/50/75/100% 时间点取不超过上限的最后完整检查点，评 validation 42 题；不插值、缺失点留空。", "E7 覆盖消融　")
e7_rows = []
for key in E7_FR:
    u = [e7["uniform"][s][key]["passed"] for s in seeds]
    c = [e7["cov_uniform"][s][key]["passed"] for s in seeds]
    e7_rows.append([f"{key}%", "/".join(map(str, u)), f"{e7_mean('uniform', key, 'passed'):.2f}/42 = {e7_mean('uniform', key, 'passed')/42:.1%}",
                    "/".join(map(str, c)), f"{e7_mean('cov_uniform', key, 'passed'):.2f}/42 = {e7_mean('cov_uniform', key, 'passed')/42:.1%}",
                    f"{e7_mean('cov_uniform', key, 'passed') - e7_mean('uniform', key, 'passed'):+.2f} 题"])
table(["预算点", "均匀 seed17/29/43", "均匀均值", "覆盖后均匀 seed17/29/43", "覆盖后均匀均值", "覆盖−均匀"], e7_rows,
      [.62, .95, 1.35, 1.05, 1.45, 1.08], (1, 2, 3, 4, 5), pad=2.4, sz=9.8)
para("检查点步号：均匀 seed17 10/25/35/50、seed29 10/20/35/45、seed43 10/25/40/55；覆盖后均匀 seed17 10/25/35/50、"
     "seed29 10/20/35/45、seed43 10/20/30/40。三 seed 平均检查点耗时约 21.2/45.9/70.7/95.3 分钟（均匀）与 20.6/44.3/70.8/95.6 分钟（覆盖）；"
     "平均生成 token 约 15,307/32,457/50,916/67,920 vs 13,838/30,842/51,728/71,700（检查点粒度使实际时间略偏离名义预算点）。")
para("逐 seed：75% 点覆盖−均匀为 +2/+3/+4 题（三 seed 全正），100% 点为 −1/+3/+3 题；均值差 75% 点 +3.00 题、100% 点 +1.67 题；"
     "42 题 1 题 = 2.4 个百分点、3 seed 仍只有 3 个样本，不能视为稳定收益。60% 门槛（≥26/42）：三 seed 均值上覆盖后均匀在 75% 点首次达标"
     "（64.3%），全程均匀到 100% 仍为 59.5% 未达标，按规则平均节时比例不可计算。逐 seed 中 seed17 两臂均未达标；seed29 仅覆盖臂在 50% 点达标；"
     "只有 seed43 两臂都达标（覆盖 50% 点 27/42、43.35 分钟；均匀 100% 点 26/42、99.19 分钟），按 25% 网格检查点粗估节时 56.3%，"
     "真实达标时间只能落在 25% 网格区间内（覆盖 25–50%、均匀 75–100%），仅单 seed 现象，不能当作稳定节时证据。")
para("解释边界：E7 只检验首轮覆盖效应；coverage_fixed 是覆盖后固定历史难度（沿用首轮 30 步历史难度、不随训练更新），不是动态更新难度；固定历史难度选择与补采（append）未并入 E7 归因；真正按最新历史动态更新的选题与补采臂本轮未实施，需另做独立对照。"
     "E7 大部分时间点在 RTX 3090 评测，云端自动关机后缺失 7 个点在 4080 SUPER 32G vGPU 补跑；同一权重/贪心/判题协议，跨 GPU 极少数 bf16 数值差异未单独量化。")

head("四、257 题测试集一次性评测")
para("在验证集上完成方案比较并锁定协议（lr=5e-5、T=100 分钟、119 题池、上述各臂定义）后，对从未访问的 257 题测试集"
     "做一次性贪心评测（同提示模板、每题一次、隔离判题）。测试集只用于最终报告，不回写任何调参或选择。")
trows = []
for s in seeds:
    trows.append([f"seed {s}", str(e0_test_passed),
                  pct(test_scores["cov_fixed"][s], 257), f"+{test_changes['cov_fixed'][s][0]} / −{test_changes['cov_fixed'][s][1]}",
                  pct(test_scores["uniform"][s], 257), f"+{test_changes['uniform'][s][0]} / −{test_changes['uniform'][s][1]}"])
trows.append(["三 seed 均值", pct(e0_test_passed, 257),
              f"{cf_mean_test:.1f}/257 = {cf_mean_test/257:.1%}",
              f"+{sum(test_changes['cov_fixed'][s][0] for s in seeds)/3:.1f} / −{sum(test_changes['cov_fixed'][s][1] for s in seeds)/3:.1f}",
              f"{un_mean_test:.1f}/257 = {un_mean_test/257:.1%}",
              f"+{sum(test_changes['uniform'][s][0] for s in seeds)/3:.1f} / −{sum(test_changes['uniform'][s][1] for s in seeds)/3:.1f}"])
table(["seed", "E0 基座", "覆盖后固定难度", "相对 E0 新对/退步", "均匀基线", "相对 E0 新对/退步"], trows,
      [.82, .9, 1.25, 1.25, 1.08, 1.2], (1, 2, 3, 4, 5), pad=2.5, sz=10)
para(f"测试集上 E0 基座通过 {pct(e0_test_passed, 257)}。覆盖后固定难度三 seed 通过 "
     f"{'/'.join(str(test_scores['cov_fixed'][s]) for s in seeds)}（均值 {cf_mean_test:.1f}/257 = {cf_mean_test/257:.1%}）；"
     f"均匀基线三 seed 通过 {'/'.join(str(test_scores['uniform'][s]) for s in seeds)}"
     f"（均值 {un_mean_test:.1f}/257 = {un_mean_test/257:.1%}）。覆盖后固定难度为 {cf_mean_test/257:.1%}，略高于基座的 "
     f"{e0_test_passed/257:.1%}；全程均匀为 {un_mean_test/257:.1%}，低于基座。固定难度相对均匀基线的均值差为 "
     f"{cf_mean_test - un_mean_test:+.2f} 题（+1.43 个百分点），相对 E0 为 {cf_mean_test - e0_test_passed:+.2f} 题"
     f"（+0.39 个百分点）；按题配对重抽 50,000 轮（seed 20261231）的 95% 区间分别为 −1.43 至 +4.28 与 −3.11 至 +4.02，"
     f"均跨零，现有证据不足以确认稳定提升。测试集每题为 0.39 个百分点，表中的新通过与退步按题统计（相对 E0）。")
note("测试集结果文件　", ("E0 test 汇总", e0_test_path),
     ("coverage_fixed seed17 test", runs / "s3-cov-fixed-s17-1230" / "eval" / "s3-cov-fixed-s17-1230-step54--test.summary.json"),
     ("uniform seed17 test", runs / "s3-e1-s17-1230" / "eval" / "s3-e1-s17-1230-step52--test.summary.json"))

head("五、E8 同源去重扩展评测")
para("同源去重扩展题集来自 ModelScope MBPP full（同一 revision，974 行）：排除现有 train/validation/test 418 题与 9 条排除项后，"
     "再按规范化题面 / 参考解 AST 精确重复与题面 Jaccard≥0.85 近似重复去重，排除含 test_setup_code 的 2 题，余 509 题；"
     "参考解经本机 Docker 隔离判题 509/509 通过；在评测模型之前以固定种子 20261231 抽取 128 题（每题 0.78 个百分点）。"
     "已用过的 257 题测试集不参与同源去重扩展题集筛选、抽样或调参；扩展评测使用同一贪心解码、提示模板、384 token 上限与隔离判题器（白名单增加 external）。")
ext_table = [["E0 基座", "45/128", "45/128", "45/128", f"{e0_ext_passed}/128 = {e0_ext_passed/128:.1%}", "—"]]
for a in ("cov_fixed", "cov_uniform", "uniform"):
    ch = "、".join(f"+{ext_changes[a][s][0]}/−{ext_changes[a][s][1]}" for s in seeds)
    ext_table.append([ext_methods[a]] + [f"{ext_scores[a][s]}/128" for s in seeds] +
                     [f"{ext_mean[a]:.2f}/128 = {ext_mean[a]/128:.1%}", ch])
table(["方法", "seed 17", "seed 29", "seed 43", "三 seed 均值", "相对 E0 新对/退步（逐 seed）"], ext_table,
      [1.12, .72, .72, .72, 1.42, 1.8], (1, 2, 3, 4), pad=2.3, sz=9.8)
boot_rows = []
for (a, other), (mean, lo, hi) in [
    (("cov_fixed", "e0"), ext_boot[("cov_fixed", "e0")]),
    (("cov_fixed", "uniform"), ext_boot[("cov_fixed", "uniform")]),
    (("cov_uniform", "e0"), ext_boot[("cov_uniform", "e0")]),
    (("cov_uniform", "uniform"), ext_boot[("cov_uniform", "uniform")]),
    (("cov_fixed", "cov_uniform"), ext_boot[("cov_fixed", "cov_uniform")]),
    (("uniform", "e0"), ext_boot[("uniform", "e0")]),
]:
    label = f"{ext_methods.get(a, 'E0')} − {ext_methods.get(other, 'E0')}"
    boot_rows.append([label, f"{mean:+.2f}", f"{lo:+.2f} 至 {hi:+.2f}"])
table(["比较", "均值差（百分点）", "95% 区间（百分点）"], boot_rows, [2.8, 1.5, 2.2], (1, 2), pad=2.5, sz=10)
para("同源去重扩展题集上 E0 为 35.2%，明显低于 257 题测试集的 49.8%，说明 MBPP full 剩余题难度分布不同；只能比较同一扩展题集内的相对差异。"
     "三个训练方法三 seed 均值都略高于 E0（+1.8 至 +3.4 个百分点），覆盖两臂略高于全程均匀（+1.3 至 +1.6 个百分点），方向与 257 题测试集固定难度略高一致；"
     "但所有配对 95% 区间都跨零，128 题子集抽样误差较大，同源去重扩展评测同样不足以确认稳定泛化提升。本评测明确为同源去重扩展评测：题集由 MBPP full 与 sanitized 划分去重得到，仍属 MBPP 同源题，"
     "不是全新独立基准；后续应在真正独立的新基准上复核。")
note("同源去重扩展题集文件　", ("external_manifest.json", repo / "data" / "external_manifest.json"),
     ("E0 external 汇总", e0_ext_path),
     ("固定难度 seed17 external", runs / "s3-cov-fixed-s17-1230" / "eval" / "s3-cov-fixed-s17-1230-step54--external.summary.json"))

head("六、曲线、成本、退步案例与复现")
para("按第三阶段日志与 E7 时间点评测绘制三张曲线；缺失点留空，不插值。base 与 fixed 只有最终一个验证点，只画单点；"
     "uniform/cov_uniform 画 25/50/75/100% 时间点；脚本 scripts/make_curves.py。", "三张曲线　")
for fig_name, caption in [
    ("fig1_val_vs_gpu_hours.png", "图 1　验证通过率随 GPU 小时（检查点累计 elapsed_s/3600；三 seed 分面；虚线为 E0 21/42=50.0%）。"),
    ("fig2_val_vs_tokens.png", "图 2　验证通过率随累计生成 token（steps.jsonl generated_tokens_total，completion tokens 累计）。"),
    ("fig3_mixed_vs_step.png", "图 3　混合组占比（混合组数/组数；3 seed 均值；8 步滑动平均）随更新/采样步；缺失后段不补点。"),
]:
    fig_path = repo / "docs" / "figs" / fig_name
    assert fig_path.is_file(), fig_path
    D.add_picture(str(fig_path), width=Inches(6.5))
    D.paragraphs[-1].alignment = Align.CENTER
    p_cap = para(caption)
    p_cap.runs[0].font.size = Pt(9.5)

para("第三阶段 12 条全池运行的实测耗时与生成量（覆盖分支账本含共享首轮；实际计费按共享首轮去重）。", "实测耗时与成本　")
crow = []
for a, label in [("base", "首轮覆盖 base"), ("cov_fixed", "覆盖后固定难度"), ("cov_uniform", "覆盖后均匀"), ("uniform", "全程均匀")]:
    for s in seeds:
        st = fstats[a][s]
        c = costs[a][s]
        crow.append([label, str(s), f"{st['steps']} / {st['updates']} ({st['skipped']})",
                     f"{c['elapsed_s']/60:.1f}", f"{c['gen_s']/60:.1f} / {c['judge_s']/60:.1f} / {c['update_s']/60:.1f}",
                     f"{c['tokens']:,}"])
table(["策略", "seed", "采样步 / 更新（跳过）", "总耗时 min", "gen / judge / update min", "生成 token"], crow,
      [1.15, .45, 1.45, .75, 1.55, 1.15], (1, 2, 3, 4, 5), pad=2.2, sz=9.2)
para(f"训练实际卡时（共享首轮去重）：{unique_train_h:.2f} GPU·h（12 条运行账本简单相加 18.19 h 会重复计入共享首轮）。"
     "评测卡时按实际占卡墙钟计，不把并行任务耗时直接相加：最终 validation 12 次顺序评测合计 0.22 GPU·h（单次 51–88 秒，3090）；"
     "E7 旧 3090 并行批次（15:20:17–15:28:25）约 0.14 GPU·h，另前置单点 step10 59 秒，合计约 0.15 GPU·h；"
     "缺失 7 点在 4080S 上 15:53:03–15:57:54 约 0.08 GPU·h；257 题测试 7 次分三段（E0 9.9 分钟 + 3 路并行 wave1 18.9 分钟 + wave2 15.2 分钟，"
     "占卡约 44.0 分钟 = 0.73 GPU·h，3090；每路单次约 880 秒是任务耗时，并行墙钟不叠加）；E8 同源去重扩展评测 10 次在 4080S 上 4 路并行"
     "（16:01:38–16:20:07）约 18.5 分钟 = 0.31 GPU·h。评测合计约 1.50 GPU·h（旧 3090 约 1.10 h、新 4080S 约 0.39 h）；"
     "训练+本轮全部评测约 13.4 GPU·h（不含第二阶段诊断与开机空闲；此前把并行任务耗时相加得到的 3.47 h 评测数已废弃）。"
     "费用只记录实测 GPU·h，未记录平台总金额（控制台显示 3090 按量约 ¥1.48/小时；4080S vGPU 单价未核实），不虚构金额。")
para("257 题测试集相对 E0 的退步：覆盖后固定难度三 seed 共 48 题（wrong_answer 36、exception 10、syntax_error 1、missing_entry 1），"
     "全程均匀共 38 题（wrong_answer 31、exception 6、truncated 1）。例：固定 seed17 #12 矩阵排序错、#56 回文公式写成 rev==n−1（应为 n==2*rev−1）、"
     "#88 使用 Counter 未 from collections import Counter；均匀 seed17 #57 数字列表直接 join 导致 TypeError。"
     "验证集同题表现差异（seed29 覆盖后固定难度 26/42、全程均匀 24/42）：覆盖后固定难度通过 591 但未过 578，全程均匀通过 578 但未过 591，E0 两题均未通过；两臂分数不同且在不同题上各有得失，只看总分不足以反映逐题变化。", "失败与退步案例　")
para("复现入口全部在仓库内：重画曲线 python scripts/make_curves.py；重建 E8 同源去重扩展题集 python scripts/prepare_external_e8.py --out-dir data"
     "（需 pyarrow+Docker）；单次 external 评测 python scripts/remote_v3.py --host <host> --port <port> --key <key> --remote-dir <云端仓库> "
     "eval --run-id <rid> --step <N> --split external（基座用 --base；需本机 Docker 与 python:3.11-slim）；"
     "统计复算 python scripts/analyze_e7_e8.py（需 numpy）；生成 Word 报告 python scripts/build_report_docx.py --out <docx>（需 python-docx/numpy）。"
     "新增/修改文件：scripts/e1.py（--split external）、src/budget/ssh_judge.py（external 白名单）、scripts/make_curves.py、"
     "scripts/prepare_external_e8.py、scripts/remote_v3.py、scripts/analyze_e7_e8.py、scripts/build_report_docx.py、"
     "data/prompts/external.jsonl、data/tests/external.jsonl、data/external_manifest.json、tests/test_eval_cmd.py、tests/test_e1_probe.py；"
     "运行产物在 runs/real/、runs/eval/（按 .gitignore 不入库），本机另有体积较大的压缩归档。", "复现入口　")
note("详细记录　", ("PROJECT_STATUS.md", repo / "PROJECT_STATUS.md"), ("README.md", repo / "README.md"),
     ("全池 seed17 base 汇总", runs / "s3-cov-base-s17-1230" / "manifest.json"))

head("七、结论、局限与下一步")
para("项目完成“先验证可学习性、再做同卡时策略对照、E7 覆盖消融、E8 同源去重扩展评测与一次性测试集评测”的闭环。最终可报告结论："
     "① 在本轮模型、题池与 20 次更新的限制下，较小学习率（1e-6、1e-5）未带来可重复的验证改善；5e-5 后三 seed 在 12 题诊断池复现训练/验证提升；"
     "② 119 题全池三 seed 同卡时对照中，约 100 分钟时覆盖后固定与覆盖后均匀验证均值均为 62.7%，全程均匀 57.9%；"
     "③ E7 覆盖消融中，75% 点覆盖后均匀 64.3% vs 全程均匀 57.1%（+3 题），100% 点 63.5% vs 59.5%（+1.67 题）；"
     "全程均匀均值未达 60%，平均节时不可计算；只有 seed43 两臂达标、25% 网格粗估节时 56.3%，不能确认稳定节时；"
     "④ 257 题测试集：固定难度 50.2% 略高于 E0 49.8%，全程均匀 48.8% 低于 E0，配对 95% 区间跨零，验证集收益未复现；"
     "⑤ E8 外部 128 题：三种训练方法均值 37.0%–38.5% 略高于 E0 35.2%，覆盖两臂略高于全程均匀，但所有配对 95% 区间跨零，不能确认稳定泛化提升。", "结论　")
para("局限：① 第三阶段是单一学习率（5e-5）与单一预算（T=100 分钟）；42 题验证集 1 题=2.4pp、3 seed 均值仅 3 个样本；"
     "② 覆盖分支共享首轮导致不同 seed 后续步数不同（10–24 步），100% 时间点检查点与最终步可差 1 步（seed43 均匀 100% 点 26/42 vs 最终 25/42），E7 以预注册时间点检查点为准；"
     "③ E7 缺测 7 点在 4080S vGPU 补跑，其余在 3090，跨 GPU 极少数 bf16 数值差异未单独量化；"
     "④ E8 明确为同源去重扩展评测：题集由 MBPP full 与 sanitized 划分去重得到，不是全新独立基准；仅固定抽样 128 题（1 题=0.78pp）；"
     "⑤ 固定历史难度选择（coverage_fixed，固定使用首轮历史难度、不动态更新）与按需补采（append）未拆成独立单因素对照；真正按最新历史动态更新难度的选题与补采臂均未实施；"
     "⑥ 费用只给实测 GPU·h 不含平台单价与开机空闲；257 题测试集已使用一次，不再用于后续调参；部分验证题存在题面/断言歧义（574、590）但保留原始判分。", "局限　")
para("下一步：在获得新预算后，优先把固定历史难度选择、补采与真正按最新历史更新的动态选题分别做成独立单因素臂（同一覆盖首轮/同一 T/同一 3 seed），并扩大 validation 或采用真正独立的新基准复核；"
     "若继续当前结论，应把 E8 同源去重扩展评测扩展到完整 509 题（或全部参考解可判题）以缩小 128 题抽样误差。", "后续计划　")

dest.parent.mkdir(parents=True, exist_ok=True)
D.save(dest)
with ZipFile(dest) as z:
    assert z.testzip() is None
    root = ET.fromstring(z.read("word/document.xml"))
    rels = {el.get("Id"): el.get("Target") for el in ET.fromstring(z.read("word/_rels/document.xml.rels"))}
    for link in root.iter(qn("w:hyperlink")):
        target = Path(unquote(urlparse(rels[link.get(qn("r:id"))]).path).lstrip("/"))
        assert target.exists(), target
        print("".join(link.itertext()), target.name)
for target in _args.copy_to:
    target_path = Path(target)
    target_path.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dest, target_path / dest.name)
print(dest, dest.stat().st_size)
