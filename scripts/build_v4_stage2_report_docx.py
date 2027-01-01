"""由第二阶段上机产物生成《项目二 GRPO 4.0 第二阶段试跑报告》docx。

用系统 anaconda python 运行（已装 python-docx / lxml）：
    D:/anaconda3/python.exe scripts/build_v4_stage2_report_docx.py \
        --out docs/项目二_GRPO_4.0_第二阶段试跑报告.docx \
        --copy-to C:/Users/ZhangYihao/Desktop/项目二_GRPO_4.0_第二阶段试跑报告.docx
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)

import argparse
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "docs" / "v4_stage2_results"
RUNS = REPO / "runs" / "v4_stage2"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "docs" / "项目二_GRPO_4.0_第二阶段试跑报告.docx"))
ap.add_argument("--copy-to", action="append", default=[])
args = ap.parse_args()


def _git(*cmd):
    try:
        return subprocess.run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


HEAD_SHORT = _git("rev-parse", "--short", "HEAD") or "?"

# ---------------------------------------------------------------------------
# 数据（数字全部来自产物，先断言再排版）
# ---------------------------------------------------------------------------


def R(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


pre2, pre4 = R("preflight_2b.json"), R("preflight_4b.json")
s2_24 = R("Qwen3.5-2B-subset24-tok384/summary.json")
s4_24 = R("Qwen3.5-4B-subset24-tok384/summary.json")
s2_120 = R("Qwen3.5-2B-subset120-tok384/summary.json")
s4_120 = R("Qwen3.5-4B-subset120-tok384/summary.json")
v2 = R("Qwen3.5-2B-validation-greedy-tok384/summary.json")
v4 = R("Qwen3.5-4B-validation-greedy-tok384/summary.json")
c24, c120 = R("compare-24.json"), R("compare-120.json")
plan = json.loads((REPO / "data" / "apps" / "stage2_plan.json").read_text(encoding="utf-8"))

assert pre2["ok"] and pre4["ok"]
assert s2_24["samples_passed"] == 10 and s4_24["samples_passed"] == 25
assert s2_120["samples_passed"] == 57 and s4_120["samples_passed"] == 162
assert s2_120["classes"] == {"all_fail": 90, "mixed": 27, "all_pass": 3}
assert s4_120["classes"] == {"all_fail": 59, "mixed": 43, "all_pass": 18}
assert v2["passed"] == 36 and v2["n"] == 175 and v4["passed"] == 88 and v4["n"] == 175
assert c120["transitions"]["all_fail_to_mixed"] == 28 and c120["transitions"]["mixed_to_all_pass"] == 8
assert "优先试 4B" in c120["decision_hint"]


def load_samples(dirname):
    path = RUNS / dirname / "samples.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["task_id"], r["slot"])] = r
    return out


samp2 = load_samples("Qwen3.5-2B-subset120-tok384")
samp4 = load_samples("Qwen3.5-4B-subset120-tok384")
assert len(samp2) == 480 and len(samp4) == 480


def per_task(samples):
    by = defaultdict(list)
    for (tid, slot), r in samples.items():
        by[tid].append(r)
    out = {}
    for tid, rs in by.items():
        p = sum(1 for r in rs if r["status"] == "passed")
        out[tid] = {"passes": p, "class": "all_fail" if p == 0 else ("all_pass" if p == 4 else "mixed")}
    return out


pt2, pt4 = per_task(samp2), per_task(samp4)
assert len(pt2) == 120 and len(pt4) == 120
trans_ids = defaultdict(list)
for tid in sorted(pt2, key=lambda t: int(t.rsplit("-", 1)[-1])):
    trans_ids[f"{pt2[tid]['class']}->{pt4[tid]['class']}"].append(int(tid.rsplit("-", 1)[-1]))
# 与 compare-120 的转移计数对齐
for a in ("all_fail", "mixed", "all_pass"):
    for b in ("all_fail", "mixed", "all_pass"):
        assert len(trans_ids.get(f"{a}->{b}", [])) == c120["transitions"]["matrix"][a][b], (a, b)

# ---------------------------------------------------------------------------
# Word 样式
# ---------------------------------------------------------------------------
D = Document()
D.core_properties.title = "项目二 GRPO 4.0 第二阶段试跑报告"
D.core_properties.author = "项目二研究记录"
D.core_properties.subject = "2B vs 4B：24/120 题 APPS 采样测速与验证集对照（RTX 3090 24GB）"
sec = D.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
sec.header_distance = sec.footer_distance = Inches(0.46)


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
font(foot.add_run("项目二　GRPO 4.0 第二阶段试跑（2B vs 4B）　　　"), 10, color="526373")
foot._p.append(node("fldSimple", instr=" PAGE "))


def para(s, lead="", space=6, size=12):
    p = D.add_paragraph()
    p.paragraph_format.space_after = Pt(space)
    if lead:
        font(p.add_run(lead), size, True, "101D29")
    font(p.add_run(s), size)
    return p


def bullet(s, lead=""):
    p = D.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.12
    if lead:
        font(p.add_run(lead), 11.5, True, "101D29")
    font(p.add_run(s), 11.5)
    return p


def head(t, first=False):
    p = D.add_paragraph(t, "Heading 1")
    if first:
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)
    return p


def sub(t):
    return D.add_paragraph(t, "Heading 2")


def table(headers, rows, widths, sz=10.5, wrap=True, nums=()):
    assert abs(sum(widths) - 6.5) < 1e-6, widths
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
        margins.append(node(edge, w=80, type="dxa"))
    for edge in ("top", "bottom"):
        margins.append(node(edge, w=45, type="dxa"))
    pr.append(margins)
    for i, data in enumerate([headers] + rows):
        assert len(data) == len(widths), data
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
            f.line_spacing = 1.08
            if j in nums:
                p.alignment = Align.RIGHT
            font(p.add_run(str(txt)), sz, not i or j == 0, "FFFFFF" if not i else "122938")
    D.add_paragraph().paragraph_format.space_after = Pt(2)
    return tab


def code(lines):
    tab = D.add_table(rows=1, cols=1)
    tab.autofit = False
    tab.columns[0].width = Inches(6.5)
    cell = tab.cell(0, 0)
    cell.width = Inches(6.5)
    cell._tc.get_or_add_tcPr().append(node("shd", fill="F2F4F6"))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.12
    for i, line in enumerate(lines):
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor.from_string("1B2A36")
        if i != len(lines) - 1:
            r.add_break()
    D.add_paragraph().paragraph_format.space_after = Pt(2)


def pct(x):
    return f"{x*100:.1f}%"


def ids_str(ids):
    return "、".join(str(x) for x in ids) if ids else "—"


# ---------------------------------------------------------------------------
# 封面 / 摘要
# ---------------------------------------------------------------------------
D.add_paragraph("项目二　GRPO 4.0 第二阶段试跑报告", "Title")
p = D.add_paragraph()
p.paragraph_format.space_after = Pt(2)
font(p.add_run("2B vs 4B：APPS 24/120 题采样测速 + 验证集贪心　|　2027-01-01　|　RTX 3090 24GB 约 2h04m　|　"
               f"仓库 HEAD={HEAD_SHORT}"), 10.5, color="435969")
p = D.add_paragraph()
p.paragraph_format.space_after = Pt(4)
font(p.add_run("依据《项目二_GRPO_Budget_4.0_公开数据与训练实验计划》第二阶段；数字由 docs/v4_stage2_results/ 汇总与 "
               "runs/v4_stage2/ 逐题样本现场读取并断言。配套说明见 docs/V4_STAGE2_RESULTS.md。"), 10.5, color="435969")

para("两款模型预检通过后，在一张 RTX 3090 24GB 上完成了 24 题小批测速、120 题主体对照（每题 4 答）"
     "与验证集 175 题贪心评测（判题经 SSH 桥接回本机 Docker 一次性容器）。"
     "结论：4B 验证 50.3% 远高于 2B 的 20.6%，120 题每分钟混合组数 0.478 也高于 2B 的 0.408，"
     "按计划规则「优先试 4B」。", "核心结论：")
bullet("24 题：2B 10/96=10.4%（全错/混合/全对 18/5/1，混合组/分 0.456）；"
       "4B 25/96=26.0%（12/10/2，0.564）。", "小批测速：")
bullet("120 题：2B 57/480=11.9%（90/27/3，混合组/分 0.408，66.2 分钟）；"
       "4B 162/480=33.8%（59/43/18，0.478，89.9 分钟）。"
       "同题上 2B→4B：全错→混合 28 题、混合→全对 8 题、全错→全对 7 题、混合→全错 4 题。", "主体对照：")
bullet("2B 36/175=20.6%（6.1 分钟）；4B 88/175=50.3%（8.9 分钟）。", "验证集贪心：")
bullet("4B 生成速度约为 2B 的 0.78×（17.9 vs 23.1 token/s）、显存约 2×（9.3 vs 4.5GB）、"
       "截断率略高（24.0% vs 17.9%）；但通过率 2.8×、每分钟混合组更多 → 选 4B。", "代价：")
bullet("云主机（3090，nmb2:45613）保持运行未关机；4B 权重、代码、结果均在数据盘，结果另归档 "
       "_scratch/v4-stage2-results.tar.gz（sha256 c20d0430…）。", "环境：")

# ---------------------------------------------------------------------------
# 一、环境部署与预检
# ---------------------------------------------------------------------------
head("一、环境部署与模型预检")
para("云端实例为 AutoDL 3090 24GB（nmb2，容器 925f41904c-4f9b06f5，数据盘 50G），复用旧环境 "
     "/root/autodl-tmp/grpo_v3_1229_e1/.venv（torch 2.8.0+cu128 / transformers 5.3.0 / peft 0.18.1）；"
     "代码上传到 /root/autodl-tmp/grpo_v4_0101（含 data/apps 全部冻结产物，云端 verify_v4_stage1.py 98 项通过）；"
     "4B 权重从 ModelScope Qwen/Qwen3.5-4B 下载到 /root/autodl-tmp/models/Qwen3.5-4B（约 8.8GB，逐文件大小与 "
     "sha256 校验 DOWNLOAD_ALL_OK，7.7MB/s 约 20 分钟）；2B 为原有目录。判题仍走 SSH stdio 协议回本机 "
     "Docker（python:3.11-slim，一次一容器），云端不接触 Docker。", "", size=10.5)
table(["预检项", "Qwen3.5-2B", "Qwen3.5-4B"], [
    ["模型规格", f"24 层 / vocab 248320 / hidden 2048", "32 层 / vocab 248320 / hidden 2560"],
    ["分词器实测", "len 248077 / max 248076 / eos <|im_end|> 248046 / pad <|endoftext|> 248044", "同左（len 248077 / eos 248046 / pad 248044）"],
    ["LoRA（train.toml r=8）", f"{pre2['lora']['matched_modules']} 层 / 可训练 {pre2['lora']['trainable_params']:,}（{pre2['lora']['trainable_ratio']*100:.4f}%）",
     f"{pre4['lora']['matched_modules']} 层 / 可训练 {pre4['lora']['trainable_params']:,}（{pre4['lora']['trainable_ratio']*100:.4f}%）"],
    ["保存→重载检查", f"权重相等 {pre2['save_reload']['weights_equal']}、logits 最大差 {pre2['save_reload']['max_logit_abs_diff']}、"
                 f"argmax 相同 {pre2['save_reload']['argmax_equal']}、贪心 {pre2['save_reload']['greedy_new_tokens']} token",
     f"权重相等 {pre4['save_reload']['weights_equal']}、logits 最大差 {pre4['save_reload']['max_logit_abs_diff']}、"
     f"argmax 相同 {pre4['save_reload']['argmax_equal']}、贪心 {pre4['save_reload']['greedy_new_tokens']} token"],
    ["预检耗时 / 结论", f"{pre2['elapsed_s']}s / 通过（ok={pre2['ok']}）", f"{pre4['elapsed_s']}s / 通过（ok={pre4['ok']}）"],
], [1.35, 2.6, 2.55], sz=9.5)

# ---------------------------------------------------------------------------
# 二、协议
# ---------------------------------------------------------------------------
head("二、试跑协议（两款模型完全一致）")
table(["项目", "设置"], [
    ["题单", f"data/apps/stage2_plan.json（seed 20270101，按题面长度三层 400/400/400）："
             f"subset24 = 每层 8 题（24 题）；subset120 = 每层 40 题（120 题，含前 24）；"
             f"plan_sha256 {plan['plan_sha256'][:12]}…"],
    ["提示与解码", "与 MBPP 相同的三行指令模板（Write a Python 3 function… / 题意 / 精确签名）+ 聊天模板；关闭思考；"
              "采样温度 1.0、top-p 1、top-k 0、重复惩罚 1、max_new_tokens 384；每题 4 份"],
    ["随机种子", "同题序、同种子：derive_seed(20270101, \"v4-stage2\", task_id, slot)；两模型同题同种子"],
    ["验证集", "APPS validation 175 题贪心解码（批 8、左填充）每题 1 答"],
    ["判题", "候选按约定解析器剥代码围栏 → SSH stdio 发回本机 → Docker 一次性容器（--network none / 只读 / "
           "65534 / 256MB / 1 核 / function 6s）；白名单按冻结测试指纹核对；回包带 detail 与判题耗时"],
    ["显存峰值口径", "torch.cuda.reset_peak_memory_stats() 后整段（加载+生成+等待判题）结束时 max_memory_allocated，"
                "另记加载后峰值；端到端墙钟 end_to_end_seconds 含加载/生成/判题"],
], [1.25, 5.25], sz=10)

# ---------------------------------------------------------------------------
# 三、结果
# ---------------------------------------------------------------------------
head("三、结果汇总")

sub("3.1 两次运行总表（24 题 / 120 题 / 验证集）")
rows = []
for label, s, n_samples in (("2B · subset24", s2_24, 4), ("4B · subset24", s4_24, 4),
                            ("2B · subset120", s2_120, 4), ("4B · subset120", s4_120, 4)):
    cl = s["classes"]
    rows.append([label, f"{s['samples_passed']}/{s['samples_total']} ({pct(s['pass_rate'])})",
                 f"{cl['all_fail']}/{cl['mixed']}/{cl['all_pass']}",
                 f"{s['gen_seconds']:.0f}s + {s['judge_seconds']:.0f}s = {s['gen_plus_judge_minutes']:.1f}min",
                 f"{s['mixed_groups_per_minute']:.3f}", pct(s["truncation_rate"]),
                 f"{s['gen_tokens_per_second']:.1f}", f"{s['peak_vram_gib']:.2f}", f"{s['end_to_end_seconds']:.0f}s"])
table(["运行", "样本通过", "全错/混合/全对", "生成+判题", "混合组/分", "截断率", "token/s", "峰值GB", "端到端"],
      rows, [0.8, 1.2, 0.8, 1.25, 0.55, 0.5, 0.45, 0.45, 0.5], sz=8.5)
para("说明：两个 120 题进程在 3090 上并发生成（2B 单跑时 GPU 利用率仅 25%，并行后 99%，显存合计 ~14GB/24GB），"
     "生成/判题秒数是各自进程内实测（含并行争用），端到端为各自墙钟；4B 120 题复用了 24 题已完成的同种子 96 份"
     "（预填后跳过），2B 120 题独立全量重算 480 份（同题号同种子一致）。", "", size=10)

sub("3.2 错误分布（120 题，480 份）")
order = ["passed", "wrong_answer", "exception", "syntax_error", "timeout", "memory_limit_exceeded", "missing_entry"]
e2, e4 = s2_120["error_hist"], s4_120["error_hist"]
table(["状态 / 错误码", "2B", "4B"], [
    [k, str(e2.get(k, 0)), str(e4.get(k, 0))] for k in order if e2.get(k, 0) or e4.get(k, 0)
] + [["合计", str(sum(e2.values())), str(sum(e4.values()))]],
    [2.9, 1.8, 1.8], nums=(), sz=10)

sub("3.3 同题转移（2B → 4B，120 题；每格为题数）")
mat = c120["transitions"]["matrix"]
cn = {"all_fail": "全错", "mixed": "混合", "all_pass": "全对"}
table(["2B \\ 4B", "全错", "混合", "全对", "合计"], [
    [cn[a], str(mat[a]["all_fail"]), str(mat[a]["mixed"]), str(mat[a]["all_pass"]),
     str(sum(mat[a].values()))] for a in ("all_fail", "mixed", "all_pass")
] + [["合计", *(str(sum(mat[a][b] for a in cn)) for b in ("all_fail", "mixed", "all_pass")), "120"]],
    [1.5, 1.25, 1.25, 1.25, 1.25], sz=10)
para("关键转移：全错→混合 28 题、混合→全对 8 题、全错→全对 7 题（4B 变好共 43 题）；混合→全错 4 题为退步；"
     "其余 2B 全错题中 55 题 4B 仍全错。24 题对应转移见 3.1 与 docs/v4_stage2_results/compare-24.json", "", size=10)

sub("3.4 验证集（APPS validation 175 题，贪心 1 答/题）")
table(["指标", "2B", "4B"], [
    ["通过", f"{v2['passed']}/{v2['n']} = {pct(v2['pass_rate'])}", f"{v4['passed']}/{v4['n']} = {pct(v4['pass_rate'])}"],
    ["生成 + 判题", f"{v2['gen_seconds']:.0f}s + {v2['judge_seconds']:.0f}s = {v2['combined_minutes']:.1f}min",
     f"{v4['gen_seconds']:.0f}s + {v4['judge_seconds']:.0f}s = {v4['combined_minutes']:.1f}min"],
    ["截断率", pct(v2["truncation_rate"]), pct(v4["truncation_rate"])],
    ["峰值显存 / 端到端", f"{v2['peak_vram_gib']:.2f}GB / {v2['end_to_end_seconds']:.0f}s",
     f"{v4['peak_vram_gib']:.2f}GB / {v4['end_to_end_seconds']:.0f}s"],
    ["错误分布", ", ".join(f"{k} {v}" for k, v in sorted(v2["error_hist"].items(), key=lambda kv: -kv[1])),
     ", ".join(f"{k} {v}" for k, v in sorted(v4["error_hist"].items(), key=lambda kv: -kv[1]))],
], [0.95, 2.775, 2.775], sz=9.5)

# ---------------------------------------------------------------------------
# 四、决策
# ---------------------------------------------------------------------------
head("四、按计划规则的决策")
para("计划 4.0「何时把 4B 带入主实验」：若 4B 验证成绩更高，且每分钟混合组数不低于 2B，优先试 4B；"
     "若两项冲突，各跑一段等时短训按验证净增题数和成本选择；若差距不明确，保留成本较低的可行配置。", "", size=10.5)
table(["判据", "2B", "4B", "结论"], [
    ["验证集贪心通过率", pct(v2["pass_rate"]), pct(v4["pass_rate"]), "4B 更高（+29.7 个百分点）"],
    ["每分钟混合组数（120 题）", f"{c120['a']['mixed_groups_per_minute']:.3f}", f"{c120['b']['mixed_groups_per_minute']:.3f}", "4B 不低于 2B"],
    ["每分钟混合组数（24 题）", f"{c24['a']['mixed_groups_per_minute']:.3f}", f"{c24['b']['mixed_groups_per_minute']:.3f}", "4B 不低于 2B"],
], [1.8, 1.25, 1.25, 2.2], sz=10)
para("结论：两项判据都指向 4B → 优先带 Qwen3.5-4B 进入主实验（阶段 3 采样策略 A/B/C 对照）。"
     "若后续显存/时间受限，2B 作为低成本备选保留。", "决策：")

# ---------------------------------------------------------------------------
# 五、产物与自检
# ---------------------------------------------------------------------------
head("五、产物、复现与自检")
table(["项目", "位置 / 说明"], [
    ["汇总快照（入库）", "docs/v4_stage2_results/：preflight_2b/4b.json、6 个运行目录的 config+summary.json、compare-24.json、compare-120.json"],
    ["逐份样本（本机 + 云端）", "runs/v4_stage2/<label>/samples.jsonl（480/96 条，含生成文本与判题明细）；本机 runs/v4_stage2 已入 .gitignore"],
    ["归档", "云端 /root/autodl-tmp/v4-stage2-results.tar.gz（sha256 c20d0430…6ebc9749）→ _scratch/v4-stage2-results.tar.gz（哈希一致）"],
    ["冻结题单", "data/apps/stage2_plan.json；train 1200 / validation 175 / test 400 / test_func 150 / reserve 374 / lcb 175（tests_version apps-v4-20270101b）"],
    ["自检", "本报告 builder 断言全部关键数字（10/25/57/162、classes、36/88、转移计数 28/8）；"
           "docs/V4_STAGE1.md 的 verify_v4_stage1.py 云端 98 项通过"],
    ["复算命令", "scripts/stage2_apps_v4.py compare --a <2B目录> --b <4B目录> --val-a <2B验证summary> --val-b <4B验证summary>"],
], [1.45, 5.05], sz=9.5)
code([
    "# 本机（Git Bash）复算对照：",
    "python scripts/stage2_apps_v4.py compare \\",
    "  --a runs/v4_stage2/Qwen3.5-2B-subset120-tok384 --b runs/v4_stage2/Qwen3.5-4B-subset120-tok384 \\",
    "  --val-a runs/v4_stage2/Qwen3.5-2B-validation-greedy-tok384/summary.json \\",
    "  --val-b runs/v4_stage2/Qwen3.5-4B-validation-greedy-tok384/summary.json",
    "# 云端调用（Git Bash 必须加 MSYS_NO_PATHCONV=1）：",
    "MSYS_NO_PATHCONV=1 python scripts/remote_v3.py --host connect.nmb2.seetacloud.com --port 45613 \\",
    "  --key <key> --known-hosts <kh> --remote-dir /root/autodl-tmp/grpo_v4_0101 \\",
    "  --remote-python /root/autodl-tmp/grpo_v3_1229_e1/.venv/bin/python \\",
    "  --model-dir /root/autodl-tmp/models/Qwen3.5-4B --script scripts/stage2_apps_v4.py \\",
    "  sample --subset 120 --out-dir /root/autodl-tmp/grpo_v4_0101/runs/v4_stage2",
])

# ---------------------------------------------------------------------------
# 六、附录：转移题号
# ---------------------------------------------------------------------------
head("六、附录：120 题逐题转移题号（APPS 原始编号）")
table(["转移（2B → 4B）", "题数", "题号"], [
    ["全错 → 混合", str(len(trans_ids.get("all_fail->mixed", []))), ids_str(trans_ids.get("all_fail->mixed", []))],
    ["全错 → 全对", str(len(trans_ids.get("all_fail->all_pass", []))), ids_str(trans_ids.get("all_fail->all_pass", []))],
    ["混合 → 全对", str(len(trans_ids.get("mixed->all_pass", []))), ids_str(trans_ids.get("mixed->all_pass", []))],
    ["混合 → 混合", str(len(trans_ids.get("mixed->mixed", []))), ids_str(trans_ids.get("mixed->mixed", []))],
    ["混合 → 全错", str(len(trans_ids.get("mixed->all_fail", []))), ids_str(trans_ids.get("mixed->all_fail", []))],
    ["全错 → 全错", str(len(trans_ids.get("all_fail->all_fail", []))), ids_str(trans_ids.get("all_fail->all_fail", []))],
    ["全对 → 全对", str(len(trans_ids.get("all_pass->all_pass", []))), ids_str(trans_ids.get("all_pass->all_pass", []))],
], [0.95, 0.45, 5.1], sz=9)

# ---------------------------------------------------------------------------
# 七、局限与下一步
# ---------------------------------------------------------------------------
head("七、局限与下一步")
bullet("同一张 3090 上两个 120 题进程并发生成，生成耗时含争用；如需精确单模型测速可在空卡上单跑复核。", "并行测速：")
bullet("2B 120 题独立重算 480 份（未复用 24 题 96 份），多花约 10 分钟；4B 120 题复用了 96 份（同题同种子）。", "样本复用：")
bullet("本试跑只做「不更新参数」的采样与测速；阶段 3 采样策略 A/B/C 需要先把 trainer 接到 APPS 数据并做小批训练冒烟，"
       "同时确认 4B 在 3090 24GB 上的训练显存（bf16 9.3GB + LoRA 7.2M 参数 + 梯度检查点）。", "未做训练：")
bullet("4B 截断率高于 2B（24.0% vs 17.9%）；计划里的长度诊断（384→768）尚未做，可按需对截断题子集复测。", "长度诊断：")
bullet("云主机保持运行（未关机）；是否继续阶段 3 或先关机由用户决定。", "云主机：")

dest = Path(args.out)
dest.parent.mkdir(parents=True, exist_ok=True)
D.save(str(dest))
for extra in args.copy_to:
    p = Path(extra)
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dest, p)
    print(f"[report] copied -> {p}")
print(f"[report] saved {dest} (HEAD={HEAD_SHORT})")
