"""由 docs/v4_stage3_analysis.json 与结果快照生成《项目二 GRPO 4.0 第三/四阶段与总结报告》docx。

用系统 anaconda python 运行（已装 python-docx / lxml）：
    D:/anaconda3/python.exe scripts/build_v4_stage3_report_docx.py \
        --out docs/项目二_GRPO_4.0_第三四阶段与总结报告.docx \
        --copy-to C:/Users/ZhangYihao/Desktop/项目二_GRPO_4.0_第三四阶段与总结报告.docx
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO = Path(__file__).resolve().parents[1]
SNAP = REPO / "docs" / "v4_stage3_results"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "docs" / "项目二_GRPO_4.0_第三四阶段与总结报告.docx"))
ap.add_argument("--copy-to", action="append", default=[])
args = ap.parse_args()


def _git(*cmd):
    try:
        return subprocess.run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


HEAD_SHORT = _git("rev-parse", "--short", "HEAD") or "?"

A = json.loads((REPO / "docs" / "v4_stage3_analysis.json").read_text(encoding="utf-8"))
SEEDS = (17, 29, 43)
ARMS = ("A", "B", "C")
ARM_CN = {"A": "A 均匀", "B": "B 固定难度", "C": "C 动态难度"}


def T(name):
    return json.loads((SNAP / "train" / name / "manifest.json").read_text(encoding="utf-8"))


def E(label):
    return json.loads((SNAP / "eval" / label / "summary.json").read_text(encoding="utf-8"))


# 断言关键数字与报告一致
assert E("validation-base")["passed"] == 88 and E("test-base")["passed"] == 197
assert E("test_func-base")["passed"] == 72 and E("lcb-base")["passed"] == 41
tc = A["splits"]["test"]["comparisons"]
assert abs(tc["C-A"]["mean_diff_questions"] - 0.3333) < 0.01
tf = A["splits"]["test_func"]["comparisons"]
assert tf["C-B"]["bootstrap_by_family"]["ci95"][0] > 0
assert tf["B-A"]["bootstrap_by_family"]["ci95"][1] < 0

# ---------------------------------------------------------------------------
# Word 样式
# ---------------------------------------------------------------------------
D = Document()
D.core_properties.title = "项目二 GRPO 4.0 第三四阶段与总结报告"
D.core_properties.author = "项目二研究记录"
D.core_properties.subject = "A/B/C 采样策略等时对照与 APPS test / test_func / LCB 独立评测"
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
font(foot.add_run("项目二　GRPO 4.0 第三/四阶段与总结　　　"), 10, color="526373")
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


def table(headers, rows, widths, sz=10.5, wrap=True):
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


# ---------------------------------------------------------------------------
# 封面 / 摘要
# ---------------------------------------------------------------------------
D.add_paragraph("项目二　GRPO 4.0 第三/四阶段与总结报告", "Title")
p = D.add_paragraph()
p.paragraph_format.space_after = Pt(2)
font(p.add_run("A/B/C 采样策略等时对照 × 3 种子 + 四套独立评测与按题族配对 bootstrap　|　"
               "RTX 3090 24GB ≈24h　|　2027-01-02"), 10.5, color="435969")
p = D.add_paragraph()
p.paragraph_format.space_after = Pt(4)
font(p.add_run(f"数字由 docs/v4_stage3_analysis.json 与 docs/v4_stage3_results/ 现场读取并断言；报告生成时仓库 HEAD={HEAD_SHORT}。"
               "配套说明：docs/V4_STAGE3_RESULTS.md、docs/V4_STAGE1.md、docs/V4_STAGE2_RESULTS.md。"), 10.5, color="435969")

para("4.0 的第三阶段（A 均匀 / B 固定难度 / C 动态难度 等时对照）与第四阶段（APPS test / test_func / "
     "LiveCodeBench 独立评测）已全部跑完。主指标 APPS test 400 上 C 相对 A +0.33 题（+0.08pp），"
     "三种子方向不一致、95% 区间跨零 → 按计划判定为「证据不足」；跨库 LCB 与 validation 也无差异。"
     "唯一带方向的信号出现在与训练同分布的函数题预留测试 test_func：C 显著优于 B（+3.56pp，CI 不含零）、"
     "B 显著差于 A（−2.22pp），C 相对 A 三种子同向 +1/+4/+1 题但区间略跨零。", "核心结论：")
bullet("4B（Qwen3.5-4B + LoRA r=8，lr 5e-5）；共同起点=从 train 1,200 抽 32 题×4 答训练 8 步（31.5–37.7 分钟，"
       "三组合用同一状态）；正式分支到累计 T=100 分钟；每题 4 答、4 题/步、全部测试通过得 1 分；判题经 SSH 桥回本机 Docker。", "设置：")
bullet("基座 4B：validation 88/175=50.3%，test 197/400=49.2%，test_func 72/150=48.0%，LCB 41/175=23.4%（截断 63.4%）。", "训练前基座：")
bullet("test 400：A 199.7 / B 199.3 / C 200.0；C−A +0.33 题（种子 −2/+4/+1，CI95 [−0.014,+0.016]）。"
       "validation：A 86.0 / B 84.3 / C 84.3（基座 88）。LCB：A 42.3 / B 41.3 / C 42.3（基座 41）。", "三组三集均值：")
bullet("test_func 150：A 73.7 / B 70.3 / C 75.7（基座 72）；C−B +5.33 题（+3.56pp，CI [+0.016,+0.058]）；"
       "B−A −3.33 题（−2.22pp，CI [−0.043,−0.004]）；C−A +2.00 题（+1.33pp，1/+4/+1，CI [−0.009,+0.038]）。", "限定发现：")

# ---------------------------------------------------------------------------
# 一、协议与执行
# ---------------------------------------------------------------------------
head("一、协议与执行")
table(["项目", "设置 / 实测"], [
    ["模型与训练配置", "Qwen3.5-4B（bf16）+ LoRA r=8/α=16/dropout=0（152 层、7,188,480 参数，0.1581%）；"
                "lr=5×10⁻⁵（AdamW，weight_decay 0，max_grad_norm 1.0）；采样温度 1.0/top-p 1/top-k 0/max_new_tokens 384、关闭思考"],
    ["共同起点", "从冻结 train 1,200 题按种子随机抽 32 道不同题，每题 4 答、4 题/步训练 8 步（首答即建难度历史）："
             "seed17 8 步/更新 6/2001s；seed29 8/8/2259s；seed43 8/7/1888s"],
    ["三种选题策略", "A 均匀：全池等概率抽 4 题/步（单批不重复）；B 固定难度：每选一题 20% 探索未见题，否则按首次 4 答 "
                "p=(k+1)/(n+2)、权重 1−p⁴−(1−p)⁴ 加权；C 动态难度：探索同 B，判题后用最近至多 3 组答案（≤12 答）重估 p"],
    ["单步与跳过规则", "每步 4 题×4 答=16 份；四题全部无奖励差异 → 保留生成/判题耗时、跳过优化器更新（仍记采样步）"],
    ["时间预算与短训重定", "计划短训 T=30 分钟实测装不下共同起点（31.5–37.7 分钟），按计划改为 T=50 分钟："
                   "A 10 步/更新 7/覆盖 40 题；B 11/7/34；C 12/10/34（均停在时间预算）。正式比较 T=100 分钟（共同起点计入各组）"],
    ["正式运行", "3 策略×3 种子=9 个分支，均 stop_reason=time_budget、22–26 步、有效更新 16–22；4B 训练峰值 10.2–12.3GB；"
             "两个 4B 训练进程并行会 OOM（各 ~11.2GB），全程串行"],
    ["判题", "SSH stdio 桥回本机 Docker 一次性容器（断网/只读/65534/256MB/1 核；function 6s、stdin 10s）；"
           "白名单校验冻结测试指纹（含 test_func 与 V4_LCB_TESTS 指定的 LCB 测试）"],
    ["独立评测", "基座 + 9 个最终 adapter，各测 4 套题单（贪心 1 答/题）：APPS validation 175、APPS test 400、"
             "test_func 150（函数题预留，未用于调参）、LiveCodeBench release_v6 175；同一题单逐题配对"],
    ["统计", "按题族有放回重采样 50,000 轮（每轮保留三个种子对应结果、先对种子平均）；报 95% 区间与三种子范围；"
           "题族=近似题族（Jaccard≥0.6），其余单题成族"],
], [1.35, 5.15], sz=9.5)

# ---------------------------------------------------------------------------
# 二、阶段三训练结果
# ---------------------------------------------------------------------------
head("二、阶段三训练结果（9 个正式分支）")
rows = []
for s in SEEDS:
    for arm in ARMS:
        m = T(f"v4-s{s}-{arm}")
        steps_l = [json.loads(l) for l in (REPO / "runs" / "v4_stage3" / f"v4-s{s}-{arm}" / "steps.jsonl").read_text(
            encoding="utf-8").splitlines()] if (REPO / "runs" / "v4_stage3" / f"v4-s{s}-{arm}" / "steps.jsonl").is_file() else []
        com = [x for x in steps_l if x["step"] <= 8]
        br = [x for x in steps_l if x["step"] > 8]
        br_rate = f"{sum(x['passes'] for x in br)}/{sum(x['samples'] for x in br)}={sum(x['passes'] for x in br)/max(1,sum(x['samples'] for x in br))*100:.1f}%"
        rows.append([f"{s} {arm}", str(m["sampling_steps"]), str(m["optimizer_updates"]), str(m["skipped_no_signal"]),
                     f"{m['passes_total']}/{m['samples_total']}", str(m["covered_tasks"]), br_rate,
                     f"{m['elapsed_s']:.0f}s", f"{m['peak_vram_bytes']/2**30:.2f}GB"])
table(["seed 臂", "步", "有效更新", "跳过", "训练份通过", "覆盖题", "分支阶段通过率", "累计", "峰值显存"],
      rows, [0.65, 0.45, 0.65, 0.45, 0.85, 0.55, 1.35, 0.8, 0.75], sz=9)
para("观察：A 均匀覆盖 83–90 题（几乎不重访）；B/C 因 20% 探索+难度加权只覆盖 39–48 题（重访已见题），"
     "所以分支阶段训练题通过率 B/C 明显高于 A（如 seed17 C 46.0%/B 44.2% vs A 32.5%；seed29 B 53.5% vs A 43.8%）。"
     "这是选题偏置（重访+按难度挑题），必须看独立评测才知道是否泛化。", "", size=10)
para("短训（T=50 分钟，seed17）：A 10 步/更新 7/覆盖 40；B 11 步/更新 7/覆盖 34；C 12 步/更新 10/覆盖 34；"
     "均停在时间预算（3002–3055s），验证共同起点+分支更新可行后才开正式比较。", "", size=10)

# ---------------------------------------------------------------------------
# 三、第四阶段独立评测
# ---------------------------------------------------------------------------
head("三、第四阶段独立评测")

sub("3.1 训练前基座（4B，无 adapter）")
table(["评测集", "通过/题数", "通过率", "截断率", "说明"], [
    ["APPS validation 175（函数题）", "88/175", "50.3%", "11.4%", "与阶段二基座一致"],
    ["APPS test 400（stdin 397 + 函数 3）", "197/400", "49.2%", "34.5%", "主指标测试集"],
    ["test_func 150（函数题预留，同分布）", "72/150", "48.0%", "—", "复核建议新增，未用于调参"],
    ["LiveCodeBench v6 175", "41/175", "23.4%", "63.4%", "easy 34/43、medium 7/52、hard 0/80"],
], [1.85, 0.8, 0.65, 0.6, 2.6], sz=9.5)


def run_table(split):
    rows = []
    n = A["splits"][split]["n"]
    for s in SEEDS:
        rows.append([str(s)] + [str(A["splits"][split]["runs"][f"s{s}-{a}"]["passed"]) + f" ({pct(A['splits'][split]['runs'][f's{s}-{a}']['pass_rate'])})"
                                for a in ARMS])
    means = []
    for a in ARMS:
        v = sum(A["splits"][split]["runs"][f"s{s}-{a}"]["passed"] for s in SEEDS) / 3
        means.append(f"{v:.2f} ({pct(v/n)})")
    rows.append(["均值"] + means)
    return rows


def comp_table(split, keys):
    rows = []
    for k in keys:
        c = A["splits"][split]["comparisons"].get(k)
        if not c:
            continue
        ci = c["bootstrap_by_family"]["ci95"]
        rows.append([k.replace("-", " − "), f"{c['mean_diff_questions']:+.2f} 题 ({c['mean_diff_pp']:+.2f}pp)",
                     str(c["range_questions"]), "是" if c["all_same_sign"] else "否",
                     f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" + (" 不含零" if ci[0] > 0 or ci[1] < 0 else " 跨零")])
    return rows


sub("3.2 APPS test 400（主指标）")
table(["seed", "A 均匀", "B 固定难度", "C 动态难度"], run_table("test"), [0.8, 1.9, 1.9, 1.9], sz=10)
table(["对比", "均值差", "种子范围（题）", "同向", "题族 bootstrap 95% CI"], comp_table("test", ["C-A", "B-A", "C-B", "C-base", "A-base", "B-base"]),
      [1.0, 1.45, 1.05, 0.55, 2.45], sz=9)
para("C−A 逐种子修好/退步（C 对 A）：11/7、16/17、14/16 题——修好与退步数量级相当，净差在噪声内。", "", size=10)

sub("3.3 APPS validation 175（函数题）")
table(["seed", "A 均匀", "B 固定难度", "C 动态难度"], run_table("validation"), [0.8, 1.9, 1.9, 1.9], sz=10)
table(["对比", "均值差", "种子范围（题）", "同向", "题族 bootstrap 95% CI"], comp_table("validation", ["C-A", "B-A", "C-B", "C-base"]),
      [1.0, 1.45, 1.05, 0.55, 2.45], sz=9)

sub("3.4 test_func 150（函数题预留，与训练同分布）")
table(["seed", "A 均匀", "B 固定难度", "C 动态难度"], run_table("test_func"), [0.8, 1.9, 1.9, 1.9], sz=10)
table(["对比", "均值差", "种子范围（题）", "同向", "题族 bootstrap 95% CI"], comp_table("test_func", ["C-A", "B-A", "C-B", "C-base", "A-base", "B-base"]),
      [1.0, 1.45, 1.05, 0.55, 2.45], sz=9)
para("C−A 逐种子修好/退步（C 对 A）：5/4、6/2、3/2 题。C 显著优于 B（+3.56pp，CI 不含零）、B 显著差于 A"
     "（−2.22pp，CI 不含零）；C 相对 A 与 C 相对基座都三种子同向但不含零的证据还差一点（CI 略跨零）。", "", size=10)

sub("3.5 LiveCodeBench v6 175（跨库）")
table(["seed", "A 均匀", "B 固定难度", "C 动态难度"], run_table("lcb"), [0.8, 1.9, 1.9, 1.9], sz=10)
table(["对比", "均值差", "种子范围（题）", "同向", "题族 bootstrap 95% CI"], comp_table("lcb", ["C-A", "B-A", "C-B", "C-base"]),
      [1.0, 1.45, 1.05, 0.55, 2.45], sz=9)
lb = A["splits"]["lcb"]
prows = []
for run in ("base", "s17-A", "s17-B", "s17-C", "s29-A", "s29-B", "s29-C", "s43-A", "s43-B", "s43-C"):
    p = lb["breakdown_by_platform"][run]
    d = lb["breakdown_by_difficulty"][run]
    prows.append([run, f"{p['atcoder']['passed']}/{p['atcoder']['n']}", f"{p['leetcode']['passed']}/{p['leetcode']['n']}",
                  f"{d['easy']['passed']}/{d['easy']['n']}", f"{d['medium']['passed']}/{d['medium']['n']}",
                  f"{d['hard']['passed']}/{d['hard']['n']}"])
table(["run", "AtCoder 112", "LeetCode 63", "easy 43", "medium 52", "hard 80"], prows,
      [0.85, 1.2, 1.2, 1.0, 1.1, 1.15], sz=9)
para("LCB 截断率 63.4%（hard 80 题所有模型 0 通过），384 token 上限是主要限制；各臂在所有平台/难度分项上"
     "也没有可辨差异。", "", size=10)

# ---------------------------------------------------------------------------
# 四、结论
# ---------------------------------------------------------------------------
head("四、结论（按计划 4.0 第四阶段判定规则）")
bullet("C−A +0.33 题（+0.08pp），三种子 −2/+4/+1 方向不一致，题族配对 bootstrap 95% CI [−0.014,+0.016] 跨零；"
       "三组相对基座也均不显著（最大 C−基座 +0.75pp，CI 跨零）。计划要求：报告实际差值与不确定性，不得据此反复调参。", "主指标（APPS test 400）：证据不足。")
bullet("LCB C−A = 0.00pp（CI [−0.0095,+0.0095]），validation C−A −0.95pp（CI 跨零）；没有任何一套题单出现"
       "可重复的跨库/跨集收益。", "跨库 LCB 与 validation：无差异。")
bullet("动态难度 C 显著优于固定难度 B（+3.56pp，95% CI [+0.016,+0.058]），固定难度 B 显著差于均匀 A"
       "（−2.22pp，CI [−0.043,−0.004]）；C 相对 A 三种子同向 +1/+4/+1 题（+1.33pp，CI [−0.009,+0.038] 略跨零），"
       "C 相对基座 +2.44pp 同向（+3/+4/+3，CI [−0.004,+0.056] 略跨零）。→ 选题策略确实改变了训练信号，"
       "在函数题分布上「动态更新难度」优于「固定难度」；但不足以称为稳定泛化提升，不能推广到 stdin 型 APPS test。", "限定发现（test_func 150）：")
bullet("4B 在 3090 24GB 上训练峰值 10.2–12.3GB、每步约 3.5–4.5 分钟；T=100 分钟（共同起点占 31.5–37.7 分钟）"
       "只剩 16–22 次有效更新，是效应难显著的主要瓶颈；2 个 4B 训练进程并行会 OOM。全流程（阶段2、3、4 训练与评测）"
       "约 24 小时占卡。", "成本与效率：")
bullet("训练题全是 Codewars 函数题，APPS test 400 中 397 题是 AtCoder/Codeforces stdin 竞赛题（题型迁移）；"
       "LCB 难度高且 384 token 截断 63%；未评 25/50/75% 时间点中间检查点（已存档，最终=100% 点已评）。", "局限：")

# ---------------------------------------------------------------------------
# 五、产物与复现
# ---------------------------------------------------------------------------
head("五、产物、复现与过程记录")
table(["项目", "位置 / 说明"], [
    ["分析脚本与结果", "scripts/analyze_v4_stage3.py → docs/v4_stage3_analysis.json（含各集逐运行成绩、6 组对比/逐种子/修好退步/题族 bootstrap、LCB 分平台难度）"],
    ["入库快照", "docs/v4_stage3_results/train/<run>/manifest.json（15 个：9 正式+3 共同起点+3 短训）；docs/v4_stage3_results/eval/<label>/summary.json（40 个）"],
    ["本机完整产物", "runs/v4_stage3/（steps/samples/manifest，1.4GB）、runs/v4_stage3_evals/（逐题 results）、final_adapters/（9 个最终 adapter 248MB）；已 gitignore"],
    ["云端归档", "/root/autodl-tmp/v4-stage4-results.tar.gz（sha256 dc8cd0bb…b01512，241MB，含全部评测与 9 个最终 adapter，已拉回 _scratch/）；"
             "全部中间检查点与训练日志留在云端 /root/autodl-tmp/grpo_v4_0101/。云主机保持运行，未关机"],
    ["驱动/训练器", "scripts/v4_stage3.py（common/branch/eval）；src/budget/v4_trainer.py；scripts/remote_v3.py（SSH 桥，保活 10s×9）；"
              "队列工具 _scratch/v4_run_jobs.py（开跑前清理云端残留进程+失败重试 3 次）、v4_detach.py"],
    ["过程事件", "① 评测时 SSH 断线留下孤儿进程占 14.9GB → 后续评测 OOM 秒失败；处理：杀孤儿 + 队列加清理/重试/失败停机；"
             "② LCB task_id 非数字导致排序 ValueError → 修复（3cce710）后补跑 10 条；③ 两次 4B 训练并发 OOM → 改串行"],
], [1.35, 5.15], sz=9.5)
code([
    "# 本机复算全部分析（需 runs/v4_stage3_evals 与 data/apps）",
    "PYTHONPATH=src .venv/Scripts/python.exe scripts/analyze_v4_stage3.py",
    "# 云端评测单条示例（本机发起，判题经 SSH 回本机 Docker）",
    "MSYS_NO_PATHCONV=1 python scripts/remote_v3.py --host connect.nmb2.seetacloud.com --port 45613 \\",
    "  --key <key> --known-hosts <kh> --remote-dir /root/autodl-tmp/grpo_v4_0101 \\",
    "  --remote-python /root/autodl-tmp/grpo_v3_1229_e1/.venv/bin/python \\",
    "  --model-dir /root/autodl-tmp/models/Qwen3.5-4B --script scripts/v4_stage3.py \\",
    "  eval --split test --adapter-dir <run>/checkpoints/step-N/adapter --label test-s17-A",
])

# ---------------------------------------------------------------------------
# 六、可选后续
# ---------------------------------------------------------------------------
head("六、局限与可选后续（本报告未做）")
bullet("用已存的 5 步间隔检查点补评 25/50/75% 时间点的 validation 学习曲线（约 3 时间点×9 运行×10 分钟）。", "学习曲线：")
bullet("LCB 截断 63%、APPS test 截断 34% → 对长短分层样本把 max_new_tokens 从 384 改 768 复测。", "长度诊断：")
bullet("本次分支阶段只有 16–22 次有效更新；要让 test_func 上的 +1.3pp 弱信号变显著，需要更大更新预算/更多种子"
       "（按新协议锁定后再放大，不可用本次测试反复调参）。", "功效：")
bullet("把 4.0 全流程写成 README/简历叙述：APPS 冻结、4B、A/B/C 等时对照、四套独立评测与题族 bootstrap；"
       "结论按计划表述为“主测试证据不足，函数题预留测试上动态难度优于固定难度”。", "文档：")

dest = Path(args.out)
dest.parent.mkdir(parents=True, exist_ok=True)
D.save(str(dest))
for extra in args.copy_to:
    p = Path(extra)
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dest, p)
    print(f"[report] copied -> {p}")
print(f"[report] saved {dest} (HEAD={HEAD_SHORT})")
