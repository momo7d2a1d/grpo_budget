"""由 data/apps 冻结产物生成《项目二 GRPO 4.0 预备工作报告》docx（复核修订版）。

用系统 anaconda python 运行（已装 python-docx / lxml）：
    D:/anaconda3/python.exe scripts/build_v4_prep_report_docx.py \
        --out docs/项目二_GRPO_4.0_预备工作报告.docx \
        --copy-to C:/Users/ZhangYihao/Desktop/项目二_GRPO_4.0_预备工作报告.docx
"""

from __future__ import annotations

import sys

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO = Path(__file__).resolve().parents[1]
APPS = REPO / "data" / "apps"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "docs" / "项目二_GRPO_4.0_预备工作报告.docx"))
ap.add_argument("--copy-to", action="append", default=[])
args = ap.parse_args()


def _git(*cmd):
    try:
        return subprocess.run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


HEAD_SHORT = _git("rev-parse", "--short", "HEAD") or "?"
RECENT_COMMITS = _git("log", "-5", "--format=%h").split()

# ---------------------------------------------------------------------------
# 读取冻结产物并核对（数字直接从产物来，避免手抄）
# ---------------------------------------------------------------------------
manifest = json.loads((APPS / "manifest.json").read_text(encoding="utf-8"))
raw_manifest = json.loads((APPS / "raw_manifest.json").read_text(encoding="utf-8"))
static = json.loads((APPS / "static_report.json").read_text(encoding="utf-8"))
replay = json.loads((APPS / "replay_report.json").read_text(encoding="utf-8"))
splits = json.loads((APPS / "splits.json").read_text(encoding="utf-8"))
families = json.loads((APPS / "duplicate_families.json").read_text(encoding="utf-8"))["families"]
plan = json.loads((APPS / "stage2_plan.json").read_text(encoding="utf-8"))
spot = [json.loads(s) for s in (APPS / "spot_check_50.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
ex_rows = list(csv.DictReader(open(APPS / "exclusions.csv", encoding="utf-8")))

tr_steps = static["splits"]["train"]["steps"]
te_steps = static["splits"]["test"]["steps"]
assert tr_steps["introductory"] == 2639 and tr_steps["function_s4_final"] == 1923
assert te_steps["function_s4_final"] == 7 and te_steps["stdin_s4_final"] == 617
assert replay["train"]["by_status"] == {"accepted": 1915, "rejected": 8}
assert replay["test"]["by_status"] == {"accepted": 553, "rejected": 71}
assert len(ex_rows) == 1187 and len(families) == 36 and len(spot) == 50
assert all(len(f["pools"]) == 1 for f in families)
assert manifest["tests_version"] == "apps-v4-20270101b"

te_ex = static["splits"]["test"]["exclusions"]
fn_te = te_steps["function_s4_final"] + sum(1 for e in te_ex if e.get("kind") == "function")
stdin_te = te_steps["stdin_s4_final"] + sum(1 for e in te_ex if e.get("kind") == "stdin")
assert (fn_te, stdin_te) == (10, 990), (fn_te, stdin_te)

fam_sizes = Counter(len(f["members"]) for f in families)
fam_pools = Counter(f["pools"][0] for f in families)
ex_stage = Counter(r["stage"] for r in ex_rows)
ex_reason = Counter(r["reason"] for r in ex_rows)

# ---------------------------------------------------------------------------
# Word 样式（沿用最终报告的排版）
# ---------------------------------------------------------------------------
D = Document()
D.core_properties.title = "项目二 GRPO 4.0 预备工作报告"
D.core_properties.author = "项目二研究记录"
D.core_properties.subject = "4.0 第一阶段本地准备与第二阶段脚本（0 GPU·h）"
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
font(foot.add_run("项目二　GRPO 4.0 预备工作（复核修订版）　　　"), 10, color="526373")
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
        margins.append(node(edge, w=50, type="dxa"))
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
        r.font.size = Pt(9.2)
        r.font.color.rgb = RGBColor.from_string("1B2A36")
        if i != len(lines) - 1:
            r.add_break()
    D.add_paragraph().paragraph_format.space_after = Pt(2)


def fmt_sha(s):
    return f"{s[:12]}…"


# ---------------------------------------------------------------------------
# 封面 / 摘要
# ---------------------------------------------------------------------------
D.add_paragraph("项目二　GRPO 4.0 预备工作报告", "Title")
p = D.add_paragraph()
p.paragraph_format.space_after = Pt(2)
font(p.add_run("第一阶段本地准备（题库冻结）+ 第二阶段推理/测速脚本　|　2027-01-01（复核修订版）　|　0 GPU·h"), 10.5, color="435969")
p = D.add_paragraph()
p.paragraph_format.space_after = Pt(4)
font(p.add_run("对应文档：《项目二_GRPO_Budget_4.0_公开数据与训练实验计划》；本版按桌面《GRPO 4.0 上机前复核记录》逐条修复后重生成。"
               f"报告生成时仓库 HEAD={HEAD_SHORT}（近期提交 {' / '.join(RECENT_COMMITS[:4])}）。"), 10.5, color="435969")

para("已完成 4.0 计划中「租卡前」的全部本地准备、第二阶段（2B/4B 推理测速）脚本，并按 2027-01-01 上机前复核记录逐条修复。"
     "全部在本机 + 本机 Docker 隔离容器完成，没有租任何 GPU；本地测试 253 passed + 4 skipped（venv 缺 safetensors/tokenizers 的 4 项跳过；"
     "补上复核留下的 tf530 依赖路径后真实分词器回归也通过：254 passed + 3 skipped）。", "核心结论：")
bullet("APPS train 1,200 / validation 175 / test 400 / test_func 150（新增，预留函数测试）/ reserve 374，"
       "LiveCodeBench 175（release_v6）；tests_version 升为 apps-v4-20270101b。", "冻结题单：")
bullet("train 1,915/1,923、test 553/624；16 道全部用例期望值相同的题已按质量隔离并重抽划分；"
       "排除表 1,187 条 = 静态 1,092（S2 1,090 + S3 1 + S4 1）+ 回放 79 + 质量隔离 16。", "判题与回放：")
bullet("已修：① 模型配置 248320/248044 与真实分词器 248077/248046 是两套数（共用 verify_tokenizer 核验）；"
       "② SSH 判题白名单默认 4300 位限制下读冻结测试崩溃（改为有限上限 200,000 位，已知最大 56,130 位）；"
       "③ 标准输出整数被浮点容差近似判对（整数 token 改为精确比较）；④ 峰值显存/端到端用时记录；"
       "⑤ 新增 test_func 预留函数测试。详情见第十一、十二节。", "复核修复：")
bullet("尚未处理（正式训练前门禁）：trainer 默认仍是 MBPP，尚未做 APPS 题的真实训练冒烟（生成→判题→参数更新→保存→重载）；"
       "预检与测速脚本的 GPU 路径仍是离线假模型测试，租卡后第一件事是 preflight_model_v4.py。", "仍待：")

# ---------------------------------------------------------------------------
# 一、完成度对照
# ---------------------------------------------------------------------------
head("一、4.0 计划条目逐条对照")
table(["4.0 计划条目", "状态", "证据 / 说明"], [
    ["第一阶段 · 留存来源", "完成",
     "raw_manifest.json：来源 URL、文件 sha256、行数/难度分布、许可（APPS MIT / LCB CC）、采集日期；raw 文件不入库"],
    ["第一阶段 · 适配判题", "完成",
     "sandbox_runner/sandbox 新增 function 调用与 stdin 两协议；列表/浮点/空值/异常/字典键、整数精确比较均已覆盖"],
    ["第一阶段 · 沙盒回放", "完成",
     "replay_apps_v4.py：一次性 Docker 容器（断网/只读/降权/256MB/1 核），参考解连跑两遍全过才入选；异常逐题分类"],
    ["第一阶段 · 跨库去重", "完成",
     "链接 / 规范化题面 / AST / 近似题面 Jaccard≥0.6，对比 APPS train、APPS test、LiveCodeBench、MBPP 546 题；36 族、0 跨池"],
    ["第一阶段 · 抽查与冻结", "完成",
     "分层 50 题抽查（16/17/17，50/50 pass，逐题带 review_checks 证据字段）→ spot_check_50.jsonl；plan/splits/manifest 固定种子与哈希"],
    ["第一阶段交付物（5 项）", "完成",
     "manifest.json、exclusions.csv（1,187 条）、duplicate_families.json、replay_report.json、splits.json+prompts/tests（含 test_func）"],
    ["第二阶段 · 2B/4B 预检脚本", "脚本就绪，待 GPU 实跑",
     "model_spec.py 核验 2B/4B 官方配置 + 共用 verify_tokenizer/verify_chat_template（已对真实 2B/4B 分词器回归）；preflight 做保存/重载一致性"],
    ["第二阶段 · 推理与测速脚本", "脚本就绪，待 GPU 实跑",
     "stage2_apps_v4.py：24/120 分层固定、每题 4 答、贪心验证、混合组/分钟、2B↔4B 转移；新增峰值显存/端到端用时记录"],
    ["上机前复核 6 条发现", "5 条已修 + 1 条列为训练前门禁", "逐条对照见第十一节；正式训练前还需 APPS 训练冒烟（trainer.py 仍指 MBPP）"],
    ["租卡 / GPU 实验", "未做（等用户）", "本报告不涉及任何租卡或云端操作；旧云主机未动"],
], [1.45, 1.35, 3.7])

# ---------------------------------------------------------------------------
# 二、原始数据
# ---------------------------------------------------------------------------
head("二、原始数据（只读、按哈希固定）")
rf = raw_manifest["raw_files"]
table(["数据集 / 文件", "大小（字节）", "行数（难度分布）", "sha256 前 16", "许可"], [
    ["APPS train.jsonl", f"{rf['train']['bytes']:,}",
     f"{rf['train']['rows']:,}（intro 2,639 / interview 2,000 / comp 361）",
     fmt_sha(rf["train"]["sha256"]), "MIT"],
    ["APPS test.jsonl", f"{rf['test']['bytes']:,}",
     f"{rf['test']['rows']:,}（intro 1,000 / interview 3,000 / comp 1,000）",
     fmt_sha(rf["test"]["sha256"]), "MIT"],
    ["LiveCodeBench test6.jsonl（release_v6 增量）", "134,303,240",
     "175（stdin 112 / functional 63）", fmt_sha("bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"), "CC"],
], [1.75, 1.05, 1.75, 1.3, 0.65], sz=9.5)
para("原始文件放在 _scratch/apps_raw/（train 107MB、test 1.29GB、LCB 134MB，不入库），来源、修订号、采集时间写在 "
     "data/apps/raw_manifest.json；可按 source_url 重新下载。环境备注：本机直连 huggingface.co 必须强制 IPv4（curl -4），"
     "hf-mirror 只提供元数据接口、文件地址会 308 跳回 huggingface.co。", "", size=10.5)

# ---------------------------------------------------------------------------
# 三、静态筛选
# ---------------------------------------------------------------------------
head("三、静态筛选（只做静态检查，不运行题目代码）")
sub("3.1 APPS 训练候选（官方 train 划分，仅 function 类）")
table(["步骤", "剩余", "本步排除"], [
    ["读取入门级训练划分", f"{tr_steps['introductory']:,}", "—"],
    ["S2 有函数名 + 参考解 + ≥3 组配对输入输出", f"{tr_steps['function_s2']:,}",
     f"{tr_steps['introductory'] - tr_steps['function_s2']:,}（582 配对不足 + 134 非函数类/标准输入题）"],
    ["S3 ≥3 组不同输入、同输入输出一致", f"{tr_steps['function_s3_consistent_inputs']:,}", "0"],
    ["S4 入口签名/参考解参数个数与测试调用匹配", f"{tr_steps['function_s4_final']:,}", "0"],
], [2.7, 0.9, 2.9])
sub("3.2 APPS 测试候选（官方 test 划分，入门级 1,000 题）")
table(["类别", "入门级题数", "过 S2", "过 S3", "过 S4"], [
    ["function（带 fn_name）", str(fn_te), str(te_steps["function_s2"]),
     str(te_steps["function_s3_consistent_inputs"]), str(te_steps["function_s4_final"])],
    ["stdin（标准输入输出）", str(stdin_te), str(te_steps["stdin_s2"]),
     str(te_steps["stdin_s3_consistent_inputs"]), str(te_steps["stdin_s4_final"])],
    ["合计", "1,000", str(te_steps["function_s2"] + te_steps["stdin_s2"]),
     str(te_steps["function_s3_consistent_inputs"] + te_steps["stdin_s3_consistent_inputs"]),
     str(te_steps["function_s4_final"] + te_steps["stdin_s4_final"])],
], [1.9, 1.05, 1.15, 1.1, 1.3], sz=10)
para("关键发现：APPS 官方 test 划分的入门级 1,000 题里 990 题是标准输入输出题（来源 AtCoder / Codeforces / Kattis / LeetCode），"
     "只有 10 题带 fn_name（静态后剩 7 题）。因此「APPS 测试 300–500 题」必须按 4.0 计划里「标准输入输出题另用适配器」"
     "实现 stdin 协议才够用——这是本轮新增的第二套判题协议。训练候选 1,923 题则 100% 来自 codewars.com。", "", size=10.5)
sub("3.3 与 4.0 文档静态数字的 3 处差异（如实说明）")
bullet("文档写 S3 排除 1、S4 排除 4，最终 1,917；按稳健解析（默认参数、*args、self、任意一份参考解定义入口）复核，"
       "1,923 题在 S3/S4 都没有应排除的题。文档的 1,921/1,917 没有复现，改以「沙盒回放」作为正式筛选闸门。", "① 1,917 vs 1,923：")
bullet("文档的 1,922 比这里少 1 题：Python 默认禁止解析/转换超过 4300 位的整数，#3028（factorial）的期望输出含 9131 位大整数，"
       "默认限制下被当成坏 JSON 排掉；统一改为有限上限 200,000 位（budget.int_limits.MAX_INT_DIGITS）后它是合法候选（参考解两遍通过）。"
       "冻结数据里已知最大整数是 56,130 位。", "② 1,922 vs 1,923：")
bullet("计划说「先核对适配题量与来源分布」：实测 617 道 stdin 静态候选（AtCoder/Codeforces/LeetCode），另有 29 道因单题 I/O 超 1MB 在上限处剔除，"
       "最终 553 道通过回放，按 400 题抽样。", "③ 测试集适配题量：")

# ---------------------------------------------------------------------------
# 四、判题适配
# ---------------------------------------------------------------------------
head("四、判题适配（src/budget/sandbox_runner.py / sandbox.py）")
para("所有判题在一次性 Docker 容器内执行：--network none、--read-only、--user 65534:65534、--cap-drop ALL、"
     "--memory 256m（禁用 swap）、--cpus 1、--pids-limit 64，容器内 timeout 包住（function 6 秒 / stdin 10 秒，"
     "以退出码 124 记代码超时、宿主 20 秒兜底记基础设施错误）；容器内整数位数上限为有限值 200,000 位。", "", size=10.5)
table(["协议", "输入载荷", "比较规则"], [
    ["function 调用协议（run_isolated_cases）",
     "code + fn_name + cases[{args, expected}] + dict_int_keys",
     "入口取顶层同名函数，否则 class Solution 的同名方法；输出 tuple 按 list；bool/None 类型严格；整数精确、"
     "浮点 isclose(1e-6)；list/dict 递归；兼容 APPS 官方「期望值外多包一层 list」（输出等于 expected 或 expected[0]）"],
    ["stdin 协议（run_isolated_stdin）",
     "code + stdin_cases[{input, output}]",
     "逐用例把 input 设成 sys.stdin、以 __name__==\"__main__\" 重新执行候选代码，收集 stdout 与期望输出按空白 token 比较；"
     "期望 token 是整数字面量时必须逐字符精确相等（1000000 ≠ 1000001），只有期望 token 是浮点字面量时才按 isclose(1e-6) 容差"],
], [1.5, 1.6, 3.4], sz=10)
table(["function 参数适配模式（按顺序尝试）", "做法", "train 通过", "test 通过"], [
    ["strip_quotes", "只把首尾带双引号的 JSON 字符串解码（如 \"abba\" → 'abba'）", str(replay["train"]["accepted_by_mode"].get("strip_quotes", 0)), str(replay["test"]["accepted_by_mode"].get("strip_quotes", 0))],
    ["json_str", "所有字符串参数尝试 json.loads，失败保留原串", "0", "0"],
    ["direct", "参数原样传入（APPS 官方 call-based 原始口径）", "0", "0"],
    ["strip_quotes_dict_int", "strip_quotes + 容器内把全为整数字串的 dict 键还原成 int 键", str(replay["train"]["accepted_by_mode"].get("strip_quotes_dict_int", 0)), "0"],
], [1.7, 2.8, 1.0, 1.0], sz=10)
para("适配踩坑与修复（每条都有单测）：", "两条实际发现：")
bullet("APPS 用例输入是混合编码（有的参数是已解码的 int/list，有的是带引号字符串，如 \"abba\"），模型/参考解对编码敏感 → "
       "用「多模式依次试、参考解两遍全过才选定」的办法固定每题模式并写进冻结测试记录。", "输入编码混杂：")
bullet("JSON 只能存字符串键，而 Codewars 多道题的输入/期望是 int 键 dict；按 APPS 官方 testing_util 的做法在容器内还原 int 键，"
       "并把 expected 为 dict 或 [dict] 的情况归一——救回 7 题（3032、3481、3841、3955、4077、4120、4728）。"
       "另：参考解里有大整数转字符串的题，容器用有限上限 200,000 位后救回 2 题。", "dict 整数键：")

# ---------------------------------------------------------------------------
# 五、隔离回放
# ---------------------------------------------------------------------------
head("五、隔离沙盒回放（scripts/replay_apps_v4.py）")
para("规则：每份参考解在独立容器里连跑两遍，两遍都 passed 才入选；第一遍失败换下一份参考解（最多 3 份）或下一个适配模式；"
     "两遍结果不一致记「不稳定」并隔离。结果逐题追加写 JSONL（可断点续跑，后来者覆盖先写）。", "", size=10.5)
table(["划分", "候选", "accepted", "rejected", "容器运行次数", "接受模式"], [
    ["train", str(replay["train"]["total_recorded"]), "1,915", "8", "4,022（末次口径）/ 4,341（含重试）",
     "strip_quotes 1,908 + strip_quotes_dict_int 7"],
    ["test", str(replay["test"]["total_recorded"]), "553", "71", "1,290", "stdin 549 + strip_quotes 4"],
], [0.65, 0.65, 0.85, 0.85, 1.55, 1.95], sz=9.5)
sub("5.1 排除分类（全部逐题归类写入 exclusions.csv）")
table(["划分", "类别", "数量", "说明 / 代表题号"], [
    ["train", "fractions.gcd 旧 API", "4", "2803、2960、3687、3815（Python 3.8 移除；环境不兼容，单列）"],
    ["train", "缺 numpy", "2", "3147、4012（判题镜像 python:3.11-slim 无 numpy，单列）"],
    ["train", "参考解超 256MB 内存", "1", "2907（资源类，隔离）"],
    ["train", "缺 Codewars 预置全局变量", "1", "4998（引用 WORD_LIST，APPS 未带预置代码）"],
    ["test", "单题 I/O 超 1,000,000 字符", "29", "最大 44MB（超过存储/判题可行范围；记 io_exceeds_cap）"],
    ["test", "参考解答案不符 / 多解不唯一", "28", "参考解未通过且非超时/异常（多为多解题或题面期望不唯一）"],
    ["test", "参考解顶层 return", "7", "APPS 官方 harness 会把代码包进函数执行；本实现未采用该包装，按语法错误隔离"],
    ["test", "参考解超时", "4", "10 秒时限（stdin 全用例）"],
    ["test", "异常", "3", "typing.List 未导入 2 题（4479、4480）；测试参数结构异常 1 题（4752）"],
    ["train 池", "恒定期望输出（质量隔离）", "16", "全部用例期望值相同（旧冻结 11 题在 train、2 题在 validation、3 题在 reserve）；"
                                        "例 apps-tr-3027 is_solved 全 False：Docker 实测恒定返回 False 得 1 分、True 得 0 分；见第十一节"],
], [0.6, 1.7, 0.55, 3.65], sz=9.5)

# ---------------------------------------------------------------------------
# 六、题族与去重
# ---------------------------------------------------------------------------
head("六、题族与跨库去重")
table(["信号", "命中"], [
    ["原始链接完全相同", "0"],
    ["规范化题面完全相同", "0"],
    ["参考解 AST 完全相同", "0"],
    ["题面 token Jaccard ≥ 0.6（近似题族）", f"{len(families)} 族：33 个 2 题族、1 个 3 题、1 个 4 题、1 个 5 题族"],
    ["题族所在池", f"apps_train {fam_pools.get('apps_train', 0)}、apps_test {fam_pools.get('apps_test', 0)}、"
                   f"MBPP {fam_pools.get('mbpp', 0)}、LCB {fam_pools.get('lcb', 0)}；跨池 0 族"],
    ["测试完全同构的题对（补充备注）", "2 对都在 train 内且不跨划分：3357/4188 find_dup、3710/4202 ulam_sequence（Codewars 原版/性能版，"
                              "fn_name 与 5/3 条用例逐字相同）；判题行为等价，已写入本节说明并由 verify 锁定同在 train"],
], [2.2, 4.3], sz=10)
para("人工复核结论：命中近似族的都是 Codewars 同系列/模板题（Nova polynomial、pattern、palindrome、add 等）或同题不同版本"
     "（tv_remote 同输入但规则不同、oddest 两版本），不算同一题；按「同族只进同一划分」处理，本次 36 族全部落在单一池内，"
     "训练侧因跨集重复被移除 0 题。跨库：APPS↔MBPP 546 题、APPS↔LCB 没有 ≥0.6 的近似对（LCB 与 APPS test 最高 0.56，"
     "是 AtCoder 通用模板句）；链接无重合。MBPP 历史题仅用于跨库比对，不参与本轮选型。", "", size=10.5)

# ---------------------------------------------------------------------------
# 七、独立划分与冻结产物
# ---------------------------------------------------------------------------
head("七、独立划分与冻结产物（seed 20270101，tests_version=apps-v4-20270101b）")
table(["划分", "题数", "计划规模", "来源 / 平台"], [
    ["train", "1,200", "800–1,200", "Codewars 1,200"],
    ["validation", "175", "150–200", "Codewars 175（题族整族抽样，未与 train/reserve/test_func 交叉）"],
    ["reserve", "374", "—", "训练预备余量（仅题号，未冻结文件）"],
    ["test", "400", "300–500", "atcoder.jp 233 / codeforces.com 164 / leetcode.com 3（I/O 上限 1,000,000 字符）"],
    ["test_func", "150", "预留", "从 reserve 按题族整族锁定的一批函数题（未用于调参），与 test 400 分开报告；Codewars 150"],
    ["lcb", "175", "100–200", "LiveCodeBench release_v6（atcoder 112 / leetcode 63；easy 43 / medium 52 / hard 80）"],
], [0.85, 0.6, 0.85, 4.2], sz=10)
table(["冻结文件（data/apps/）", "条数", "字节", "sha256 前 12"], [
    [k, str(v["records"]), f"{v['bytes']:,}", fmt_sha(v["sha256"])]
    for k, v in manifest["files"].items()
], [1.95, 0.65, 1.1, 2.8], sz=9.5)
para("prompts/*.jsonl 只含 task_id / apps_id / kind / prompt / signature（LCB 另含平台、日期、难度、标题），不含答案与测试；"
     "tests/*.jsonl 存隐藏测试与 tests_version。Lcb 的 tests/lcb.jsonl.gz 101MB 不入库，"
     "在 _scratch/apps_work/frozen/（可按 manifest 的 LCB 修订号与 raw sha256 重建）。", "", size=10.5)
table(["排除表汇总（exclusions.csv，1,187 条）", "数量"], [
    ["static_S2：" + "、".join(f"{k} {v}" for k, v in sorted(
        Counter(r["reason"] for r in ex_rows if r["stage"] == "static_S2").items())),
     str(ex_stage.get("static_S2", 0))],
    ["static_S3 / static_S4（均为 test 划分）", f"{ex_stage.get('static_S3', 0)} / {ex_stage.get('static_S4', 0)}"],
    ["static 小计", "1,092"],
    ["replay（train 8 + test 71）", str(ex_stage.get("replay", 0))],
    ["quality（constant_expected_outputs，train 池）", str(ex_stage.get("quality", 0))],
], [5.2, 1.3], sz=9.5)

# ---------------------------------------------------------------------------
# 八、LiveCodeBench
# ---------------------------------------------------------------------------
head("八、LiveCodeBench（独立跨库测试）")
lcb = manifest["inputs"]["livecodebench"]
table(["项目", "结果"], [
    ["版本与锁定", f"{lcb['repo']} @ {lcb['revision'][:12]}…（{lcb['version']}，{lcb['file']}，sha256 {fmt_sha(lcb['raw_sha256'])}）"],
    ["题量与日期", f"{lcb['problems']} 题；发布日期 {lcb['date_range'][0][:10]} → {lcb['date_range'][1][:10]}"],
    ["分布", "平台 atcoder 112 / leetcode 63；难度 easy 43 / medium 52 / hard 80；题型 stdin 112 / functional 63"],
    ["隐藏测试", f"{lcb['tests_total_cases']:,} 个用例、{lcb['tests_total_chars']:,} 字符（解码后），gz 101.5MB 存工作目录、不入库"],
    ["解码规则", "private_test_cases = base64(zlib(pickle(json 字符串)))（受限 Unpickler，禁任意类）；"
                 "functional 题 input 每行一个 JSON 位置参数、output 为 JSON 返回值（LCB 官方口径）"],
    ["限制", "LCB 不带参考解 → 未做参考解回放；已核对 175 对题面/测试配对与两种判题协议冒烟"],
], [1.35, 5.15], sz=10)

# ---------------------------------------------------------------------------
# 九、模型规格与预检
# ---------------------------------------------------------------------------
head("九、模型规格与预检脚本（复核修订：配置与分词器分开核验）")
table(["项目", "Qwen3.5-2B", "Qwen3.5-4B"], [
    ["model_type / architectures", "qwen3_5 / Qwen3_5ForConditionalGeneration", "同左"],
    ["文本层数 num_hidden_layers", "24", "32"],
    ["模型配置 vocab_size（容量）", "248,320", "248,320"],
    ["hidden_size", "2,048", "2,560"],
    ["模型配置 eos_token_id", "248,044（<|endoftext|>）", "248,044（<|endoftext|>）"],
    ["真实分词器 len / 最大 id", "248,077 / 248,076", "248,077 / 248,076"],
    ["真实分词器 eos_token（生成停止）", "<|im_end|> = 248,046", "<|im_end|> = 248,046"],
    ["真实分词器 pad_token", "<|endoftext|> = 248,044", "<|endoftext|> = 248,044"],
    ["safetensors 分片", "1 份（约 4.5GB）", "2 份（约 9.3GB）"],
], [1.8, 2.35, 2.35], sz=9.5)
para("修正说明：复核指出脚本原先用 len(tokenizer)==248320 且 tokenizer.eos_token_id==248044 校验，与真实分词器不符"
     "（分词器 len=248077、eos=<|im_end|>=248046、pad=<|endoftext|>=248044）。现在 model_spec.py 分开校验："
     "identify_model 管模型配置；verify_tokenizer 管真实分词器（词表大小/最大 id 不超容量、<|im_end|>↔EOS、<|endoftext|>↔模型配置 eos 映射）；"
     "verify_chat_template 管聊天模板（enable_thinking=False 可渲染、token 不越界、提示尾不是 EOS）。preflight_model_v4.py 与 "
     "stage2_apps_v4.py 共用这两个函数；已用官方 2B/4B 分词器文件在 Transformers 5.3.0 与 tokenizers 离线路径下回归，错误配置会被拒绝。", "", size=10.5)

# ---------------------------------------------------------------------------
# 十、第二阶段脚本
# ---------------------------------------------------------------------------
head("十、第二阶段脚本（scripts/stage2_apps_v4.py，2B/4B 通用）")
table(["动作", "作用", "产物"], [
    ["plan", "按题面长度三分层从冻结 train 抽固定题单：24 = 每层 8；120 = 每层 40（含前 24）；seed 20270101；已排除恒定输出题",
     "data/apps/stage2_plan.json（subset24/120、strata、plan_sha256）"],
    ["sample", "每题 4 份采样：温度 1.0、top-p 1、top-k 0、重复惩罚 1、max_new_tokens 384、关闭思考、同题序同种子；逐份隔离判题",
     "samples.jsonl（可断点续跑）+ summary.json（全错/混合/全对、混合组/分钟、截断率、错误分布、token/s、加载耗时、峰值显存、端到端用时）"],
    ["validate", "APPS validation 175 题贪心每题 1 答（批量 8、左填充）", "results.jsonl + summary.json（验证通过率）"],
    ["compare", "在 2B 与 4B 都完成的同一批题上比较混合组/速度；统计全错→混合、混合→全对等 3×3 转移；给决策提示",
     "compare-<a>-vs-<b>.json"],
], [0.75, 3.05, 2.7], sz=9.5)
table(["抽样计划（stage2_plan.json，sha256 前 12 = " + plan["plan_sha256"][:12] + "…）", "题数", "short / medium / long"], [
    ["subset24（小批测速）", str(len(plan["subset24"])),
     " / ".join(str(Counter(plan["strata"][t] for t in plan["subset24"]).get(s, 0)) for s in ("short", "medium", "long"))],
    ["subset120（主体对照，含前 24）", str(len(plan["subset120"])),
     " / ".join(str(Counter(plan["strata"][t] for t in plan["subset120"]).get(s, 0)) for s in ("short", "medium", "long"))],
], [2.9, 0.8, 2.8], sz=10)
para("指标口径：全错 = 4 份全失败；混合 = 1–3 份通过；全对 = 4 份全通过。每分钟混合组数 = 混合组数 ÷（生成 + 判题合计分钟），"
     "compare 只统计两款模型都完成的同一批题。复核后补充：summary.json 另记 peak_vram_gib（整段运行到生成结束的峰值，由 "
     "torch.cuda.max_memory_allocated 在结束时读取）、peak_vram_at_load_gib（仅加载后）、end_to_end_seconds（本次调用墙钟，含加载/生成/判题）"
     "与 judge_seconds_source（--stdio 用本机回传 elapsed_ms，本地用容器计时）；生成与判题时间分项保留。"
     "长度诊断可传 --task-ids-file + --max-new-tokens 768。", "", size=10.5)
para("云端用法（本机发起，判题经 SSH stdio 送回本机 Docker；需先同步新代码与 data/apps 下冻结文件）：", "", size=10.5)
code([
    "# 1) 预检（租卡后第一步，2B / 4B 各一次；4B 先下载约 9.3GB）",
    "python scripts/preflight_model_v4.py --model-dir /root/autodl-tmp/models/Qwen3.5-2B --out preflight_2b.json",
    "# 2) 本机发起：小批测速 24 题 ×4 答（2B、4B 各跑一次）",
    "python scripts/remote_v3.py --host <host> --port <port> --key <key> --remote-dir <云端目录> \\",
    "  --model-dir /root/autodl-tmp/models/Qwen3.5-2B --script scripts/stage2_apps_v4.py \\",
    "  sample --subset 24 --out-dir runs/v4_stage2",
    "# 3) 看实测速度决定扩展到 120 题 + 验证集贪心；再用 compare 出对照",
    "python scripts/remote_v3.py ... --script scripts/stage2_apps_v4.py validate --out-dir runs/v4_stage2",
    "python scripts/remote_v3.py ... --script scripts/stage2_apps_v4.py sample --subset 120 --out-dir runs/v4_stage2",
    "python scripts/stage2_apps_v4.py compare --a runs/v4_stage2/Qwen3.5-2B-subset120-tok384 \\",
    "  --b runs/v4_stage2/Qwen3.5-4B-subset120-tok384 --val-a .../summary.json --val-b .../summary.json",
])
para("判题桥改动：ssh_judge 新增 apps-v4 协议——请求只带候选代码 + 冻结测试记录指纹，本机用 data/apps/tests/*.jsonl"
     "（train/validation/test/test_func 四个划分）白名单核对后才起容器；回包带 status / error_code / detail / elapsed_ms；"
     "单行上限 2MB。remote_v3.py 新增 --script 参数。导入 apps_judge / ssh_judge 即启用有限整数上限 200,000 位，"
     "默认环境下冷启动 approved_apps_tests() 不再崩溃。", "", size=10.5)

# ---------------------------------------------------------------------------
# 十一、复核问题与处理
# ---------------------------------------------------------------------------
head("十一、上机前复核问题与处理（对照《GRPO4.0_上机前复核记录》）")
table(["复核条目", "状态", "处理与证据"], [
    ["1. 模型配置与分词器共用同一套校验值", "已修",
     "model_spec 分开校验配置与分词器；verify_tokenizer/verify_chat_template 共用（preflight、stage2、e1 预检）；"
     "真实 2B/4B 分词器（Transformers 5.3.0 与 tokenizers 离线）回归通过：len 248077、max 248076、eos <|im_end|>=248046、"
     "pad <|endoftext|>=248044、模型容量 248320；错配/越界/映射不符均拒绝（单测覆盖）"],
    ["2. SSH 判题桥读取冻结测试时中止（4300 位限制）", "已修",
     "统一有限上限 200,000 位（budget.int_limits.MAX_INT_DIGITS；已知最大 56,130 位），导入 apps_judge/ssh_judge 即生效；"
     "脚本与容器 runner 同步改为有限值；默认环境冷启动 approved_apps_tests() 返回 1,923 个不同指纹"
     "（train+validation+test+test_func 共 1,925 条记录，其中 2 对 train 题测试完全同构→同一指纹，判题等价）；"
     "真实本地入口 ssh_judge.serve 冷启动冒烟：train 题 apps-tr-2651 与 validation 题 apps-va-2845 参考解均 passed、错误代码 failed"],
    ["训练评测前 · 恒定期望输出题（11 train + 2 val）", "已处理（隔离并重冻结）",
     "在 finalize 加质量过滤：16 道全部用例期望值相同的题（含 reserve 3 道）写入排除表并由池中移除；"
     "重抽划分与计划（train 1200 / validation 175 / test_func 150 / reserve 374 / test 400），tests_version 升为 apps-v4-20270101b；"
     "Docker 复现 apps-tr-3027：恒定返回 False 得 1 分、True 得 0 分；新冻结各划分已无恒定期望输出题（verify 逐题断言）"],
    ["训练评测前 · 标准输出整数被近似判对", "已修",
     "sandbox_runner._stdout_match：期望 token 是整数时要求逐字符相等（1000000 ≠ 1000001），仅期望为浮点字面量时用 isclose(1e-6)；"
     "新增回归单测（整数不近似、整数期望不认 5.0、浮点仍容差）"],
    ["训练评测前 · 测试集全是 stdin，建议预留函数测试", "已处理",
     "新增 test_func 划分 150 题：从 reserve 按题族整族锁定（seed 20270101+3），冻结 prompts/tests/test_func.jsonl（前缀 apps-tf-），"
     "单独入 manifest/splits/白名单/verify，与 400 题主测试分开报告"],
    ["训练评测前 · 峰值显存/端到端用时/判题时长口径", "已修",
     "stage2 summary 记结束时峰值显存 peak_vram_gib（含生成阶段，基于 reset_peak_memory_stats 后最大值）、peak_vram_at_load_gib、"
     "end_to_end_seconds、judge_seconds_source；生成与判题分项计时保留"],
    ["训练评测前 · trainer.py 仍指 MBPP，缺 APPS 真实训练冒烟", "未处理（正式训练前门禁）",
     "本次未改 trainer.py；租卡后正式训练前应先用一小批 APPS 题跑通 生成→判题→参数更新→保存→重载 冒烟，再开正式训练"],
    ["报告勘误：静态排除 957 应为 1092；测试用例计数口径；抽查 verdict 缺依据；PowerShell 写法；提交号", "已修",
     "本报告已改为静态 1,092（+回放 79 +质量 16 = 1,187）；4.0 测试按函数 39 个 / pytest 采集 44 项；"
     "spot_check_50 每条带 review_checks（distinct_expected、签名匹配、首例可解析、回放依据）；补 PowerShell 与 Bash 两种命令；"
     "提交号按当前 HEAD 动态列出"],
], [1.75, 0.95, 3.8], sz=9.5)

# ---------------------------------------------------------------------------
# 十二、验证与自检
# ---------------------------------------------------------------------------
head("十二、验证与自检记录（修复后）")
table(["检查项", "结果"], [
    ["仓库全量 pytest（venv）", "253 passed + 4 skipped（跳过为 venv 缺 safetensors/tokenizers 的用例）"],
    ["加 tf530 依赖路径（真实分词器回归）", "254 passed + 3 skipped（test_model_spec 的真实 2B/4B 分词器回归 10/10 通过）"],
    ["4.0 相关测试规模", "39 个测试函数 / pytest 采集 44 项（模型规格 5 个函数参数化出 10 项）"],
    ["一键核对 verify_v4_stage1.py", "98 项检查全部通过（哈希/计数/白名单/题族不跨划分/test_func/无恒定期望题/抽查证据/计划可复算）"],
    ["真实分词器核验", "官方 2B、4B 分词器在 Transformers 5.3.0：len 248077、max 248076、eos 248046(<|im_end|>)、"
                  "pad 248044(<|endoftext|>)；verify_tokenizer + verify_chat_template 均通过；错配置被拒绝"],
    ["默认环境冷启动白名单", "PYTHONPATH=src python -c \"from budget.apps_judge import approved_apps_tests; print(len(...))\" → 1,923"
                     "（1,925 条记录、2 对测试完全同构）；修复前在默认限制下抛 ValueError"],
    ["真实本地判题桥冷启动", "serve() + stdio 客户端：train apps-tr-2651 参考解 passed（528ms）、validation apps-va-2845 参考解 passed（499ms）；"
                     "错误代码 failed/missing_entry；SERVE_RC 0（真实 SSH 网络仍需在新实例上验证）"],
    ["质量隔离复现", "Docker：apps-tr-3027 恒定返回 False → passed；恒定返回 True → failed（证实用例全部期望 False）"],
    ["冻结测试抽样", "14 道（train 6 含 2 道 dict_int、validation 4、test 4）参考解对冻结测试全部 passed"],
    ["50 题分层抽查", "50/50 pass，每条带 review_checks（distinct_expected 最小 2、签名全部匹配、首例可解析）；新抽 44 题已逐题复核"],
    ["离线端到端（假模型）", "sample 写/续跑不重复/配置不一致报错；validate 175 题汇总；compare 转移计数与共同题口径；"
                    "峰值显存字段在无 CUDA 时回退加载值"],
    ["本机环境", "Docker Desktop 仍在运行，镜像 python:3.11-slim；未租卡、未动旧云主机"],
], [1.75, 4.75], sz=9.5)

# ---------------------------------------------------------------------------
# 十三、未完成 / 风险 / 待确认
# ---------------------------------------------------------------------------
head("十三、未完成、风险与待确认")
bullet("trainer.py 仍默认读 MBPP 数据；正式 GRPO 训练前必须补 APPS 题的真实训练冒烟（生成→判题→参数更新→保存→重载）与数据加载对接。"
       "24 题推理测速不受此项阻塞。", "APPS 训练冒烟（复核项，未做）：")
bullet("preflight_model_v4.py 与 stage2_apps_v4.py 的 GPU 路径（模型加载、generate、逐份判题）只在离线假模型测试里走过，尚未真机执行；"
       "分词器/配置核验已用真实文件无 GPU 回归，但 transformers/peft/LoRA 与 4B 加载仍需租卡后确认。租卡后先跑 preflight 再跑 sample --subset 24。", "GPU 路径未实跑：")
bullet("尚未下载（约 9.3GB，ModelScope Qwen/Qwen3.5-4B），租卡后在云端下载。", "4B 权重：")
bullet("test 有 7 题参考解是顶层 return（APPS 官方 harness 会把 stdin 代码包进函数执行，我们没采用这层包装）；"
       "另 2 题缺 typing.List 导入、1 题测试参数结构异常。这些题已隔离并记录，若想救回可加官方包装适配模式。", "APPS test 排除项：")
bullet("LCB 无参考解，无法做参考解回放；101MB 私有测试未入库（可按 manifest 重建）。", "LCB：")
bullet("未租卡；何时租、租什么卡（3090/4080S 均可，4B bf16 约 9.3GB）等用户决定。", "租卡：")

# ---------------------------------------------------------------------------
# 十四、检查方法
# ---------------------------------------------------------------------------
head("十四、你可以怎么检查")
para("PowerShell（Windows 本地复算，复核记录里的三条 + 两条）：", "", size=10.5)
code([
    "$env:PYTHONPATH = 'src'",
    r".\.venv\Scripts\python.exe -B scripts/verify_v4_stage1.py        # 应输出 98 项通过",
    r".\.venv\Scripts\python.exe -B -m pytest -q -rs -p no:cacheprovider   # 253 passed, 4 skipped",
    r'.\.venv\Scripts\python.exe -B -c "from budget.apps_judge import approved_apps_tests; print(len(approved_apps_tests()))"  # 1923',
    r".\.venv\Scripts\python.exe -B scripts/spot_check_apps_v4.py      # 已存在时只提示、不覆盖",
])
para("Bash（Git Bash）等价命令：", "", size=10.5)
code([
    "PYTHONPATH=src .venv/Scripts/python.exe scripts/verify_v4_stage1.py",
    "PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q",
    "PYTHONPATH=src .venv/Scripts/python.exe -c \"from budget.apps_judge import approved_apps_tests; print(len(approved_apps_tests()))\"",
])
para("关于 1,923 与复核里 1,775 的差别：1,775 = 旧冻结 train+validation+test 的记录条数；修复后新增 test_func 150 条 → 四个划分共 "
     "1,925 条记录；其中 train 有两对测试完全同构的题（3357/4188、3710/4202）指纹相同，去重后为 1,923 个不同指纹。"
     "指纹相同意味着判题输入输出完全一致、白名单判定等价。", "", size=10.5)
para("也可以直接看文件：data/apps/manifest.json（划分/回放/排除/去重总账）、splits.json（含 test_func）、exclusions.csv（1,187 条）、"
     "duplicate_families.json（36 族）、replay_report.json、static_report.json、spot_check_50.jsonl（带 review_checks）、"
     "stage2_plan.json；文字说明在 docs/V4_STAGE1.md。", "", size=10.5)

dest = Path(args.out)
dest.parent.mkdir(parents=True, exist_ok=True)
D.save(str(dest))
for extra in args.copy_to:
    p = Path(extra)
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dest, p)
    print(f"[report] copied -> {p}")
print(f"[report] saved {dest} (HEAD={HEAD_SHORT})")
