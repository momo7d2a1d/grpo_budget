"""数据获取、划分与防泄漏（文档 04 节）。

流程（`python -m budget prepare`）：
1. 原始数据：从 ModelScope 镜像（Hugging Face google-research-datasets/mbpp 的同名镜像）
   按固定 revision 下载 sanitized 配置的 4 个 parquet，校验 sha256 后合并存为
   data/raw/mbpp_sanitized_raw.json（只在 raw 文件缺失时才联网）。
2. 划分：按官方 ID 区间分到 prompt / test / validation / train，并核对条数
   7 / 257 / 43 / 120；对不上直接报错（文档要求先查明原因，不静默补题）。
3. 签名：用 ast 找「所有测试共同调用的唯一入口函数」，生成 `def name(args):`。
   入口不唯一、断言无效、解析失败、依赖缺失等一律进待审清单（review.jsonl），
   并从可用集合里排除。
4. 查重：按「规范化题面」和「参考解 AST」两个信号找重复族；跨集合重复按
   test > validation 保留，其余集合的副本排除并记入 exclusions.csv；
   同集合内重复只记复核清单；高相似度（token Jaccard ≥ 0.85）题对单列复核。
5. 打乱：用 seed（默认 1224）打乱训练题，前 10 题做流程检查、前 100 题做可选诊断。
6. 落盘：data/prompts/{train,validation,test}.jsonl、data/tests/*.jsonl、
   data/exclusions.csv、data/review.jsonl、data/manifest.json。

防泄漏：
- 题面记录只允许 task_id / prompt / signature 三个字段，写入前强制白名单校验
  （validate_prompt_record），多出 code、test_list 等字段直接抛 LeakError；
- 判题记录单独存放 tests/ 目录，只含 task_id / code / test_imports / test_list /
  tests_version，不含 prompt。
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime
import hashlib
import importlib.util
import json
import random
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from budget import config

# ---------------------------------------------------------------------------
# 常量：路径、划分区间、字段白名单、阈值
# ---------------------------------------------------------------------------

# 仓库根目录：src/budget/data.py 的上两级（src/budget -> src -> 仓库根）
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
CONFIGS_DIR = REPO_ROOT / "configs"
RAW_PATH = DATA_DIR / "raw" / "mbpp_sanitized_raw.json"

# 官方 ID 区间（文档 04 节表格）：键为划分名，值为闭区间 (最小 ID, 最大 ID)
SPLIT_RANGES: dict[str, tuple[int, int]] = {
    "prompt": (1, 10),       # 示例题，默认排除
    "test": (11, 510),
    "validation": (511, 600),
    "train": (601, 974),
}

# 清洗前官方校订版的预期条数；与实测不符时 build_dataset 报错
EXPECTED_COUNTS: dict[str, int] = {"prompt": 7, "test": 257, "validation": 43, "train": 120}

# 跨集合重复时的保留优先级：先测试、再验证；训练池永远不保留重复副本
SPLIT_PRIORITY: tuple[str, ...] = ("test", "validation", "train")

# 真正进入模型使用的三个集合（示例题不进入）
USABLE_SPLITS: tuple[str, ...] = ("test", "validation", "train")

# 字段白名单
PROMPT_FIELDS = frozenset({"task_id", "prompt", "signature"})
TEST_FIELDS = frozenset({"task_id", "code", "test_imports", "test_list", "tests_version"})

# 近似题阈值（规范化题面的 token Jaccard 相似度），只进复核清单、不自动排除
NEAR_DUP_JACCARD = 0.85

# 训练题打乱后：前 10 题做流程检查，前 100 题做可选诊断
PIPELINE_CHECK_N = 10
DIAGNOSTIC_N = 100

# 原始行必须带的字段（parquet 六列）
RAW_ROW_FIELDS = ("source_file", "task_id", "prompt", "code", "test_imports", "test_list")

# ModelScope 数据仓库接口（默认来源；与 configs/data.toml 的 dataset/config/revision 配合）
MODELSCOPE_BASE = "https://modelscope.cn/api/v1/datasets"

# 署名信息（CC BY 4.0 要求保留作者与许可说明）
LICENSE_NAME = "CC BY 4.0"
ATTRIBUTION = (
    "MBPP: Mostly Basic Python Problems (Austin et al., 2021), Google Research. "
    "https://github.com/google-research/google-research/tree/master/mbpp"
)


class DataError(RuntimeError):
    """数据文件缺失、条数/ID 不符或下载校验失败时抛出。"""


class LeakError(ValueError):
    """题面/判题记录字段越过白名单时抛出（防泄漏的最后一道闸）。"""


# ---------------------------------------------------------------------------
# 字段白名单校验（写入前调用；也是「向题面插入参考代码字段必须拒绝」的测试对象）
# ---------------------------------------------------------------------------


def validate_prompt_record(record: dict[str, Any]) -> None:
    """题面记录字段白名单：只允许 task_id / prompt / signature。

    多出任何字段（例如把 code、test_list、预期输出塞进来）都抛 LeakError，
    防止参考解或测试信息泄漏进模型输入。
    """
    keys = set(record)
    extra = sorted(keys - PROMPT_FIELDS)
    missing = sorted(PROMPT_FIELDS - keys)
    if extra or missing:
        raise LeakError(
            f"题面记录只允许字段 {sorted(PROMPT_FIELDS)}；"
            f"多出 {extra or '无'}，缺少 {missing or '无'}"
        )


def validate_test_record(record: dict[str, Any]) -> None:
    """判题记录字段白名单：只允许 task_id / code / test_imports / test_list / tests_version。"""
    keys = set(record)
    extra = sorted(keys - TEST_FIELDS)
    missing = sorted(TEST_FIELDS - keys)
    if extra or missing:
        raise LeakError(
            f"判题记录只允许字段 {sorted(TEST_FIELDS)}；"
            f"多出 {extra or '无'}，缺少 {missing or '无'}"
        )


# ---------------------------------------------------------------------------
# 划分
# ---------------------------------------------------------------------------


def split_for_task_id(task_id: int) -> str | None:
    """按官方 ID 区间把 task_id 映射到划分名；不在任何区间返回 None。"""
    for split, (lo, hi) in SPLIT_RANGES.items():
        if lo <= task_id <= hi:
            return split
    return None


# ---------------------------------------------------------------------------
# 签名提取：找「所有测试共同调用的唯一入口函数」
# ---------------------------------------------------------------------------


def _parse_python(source: str) -> ast.AST:
    """ast.parse 的包装：屏蔽参考解里的 SyntaxWarning（如正则里的 \\w），只抛真正的语法错误。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _top_level_functions(tree: ast.AST) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """收集模块顶层定义的函数：函数名 -> 定义节点。嵌套函数不算入口。"""
    return {
        node.name: node
        for node in getattr(tree, "body", [])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _called_names(tree: ast.AST) -> set[str]:
    """收集语法树里「以裸名字调用」的函数名，如 f(x) 里的 f；方法调用 x.f() 不算。"""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
    return names


def _check_test_imports(test_imports: list[str]) -> str | None:
    """检查判题前的 test_imports 语句。

    返回 None 表示通过；否则返回原因码：
    - bad_test_import：不是合法的 import 语句（含相对导入、多语句等）；
    - missing_dependency：导入的顶层模块在本机找不到（依赖缺失）。
    """
    for stmt in test_imports:
        try:
            tree = _parse_python(stmt)
        except SyntaxError:
            return "bad_test_import"
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # 相对导入在判题环境里不可解析，视为坏语句
                    return "bad_test_import"
                names = [(node.module or "").split(".")[0]]
            else:
                return "bad_test_import"
            for name in names:
                if not name:
                    return "bad_test_import"
                try:
                    spec = importlib.util.find_spec(name)
                except (ImportError, ValueError):
                    return "bad_test_import"
                if spec is None:
                    return "missing_dependency"
    return None


def _format_signature(func: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """把入口函数格式化成签名行，如 `def last_nonnegative(xs):`。

    用 ast.unparse 还原参数列表，能保留默认值、注解等写法。
    """
    return f"def {func.name}({ast.unparse(func.args)}):"


def extract_signature(
    code: str, test_list: list[str], test_imports: list[str] | None = None
) -> tuple[str | None, str | None]:
    """从参考解与测试列表中提取唯一入口函数签名。

    判定：入口函数必须「在参考解里顶层定义」且「在每一条测试里都被调用」，
    且候选恰好一个。否则不给签名，返回待审原因码。

    返回:
        (signature, None)  提取成功；
        (None, reason)     需要人工复核，reason 取值：
            code_syntax_error / no_function / empty_tests / bad_test_import /
            missing_dependency / test_syntax_error / no_assert /
            no_unique_entry / multi_entry
    """
    try:
        code_tree = _parse_python(code)
    except SyntaxError:
        return None, "code_syntax_error"
    funcs = _top_level_functions(code_tree)
    if not funcs:
        return None, "no_function"
    if not test_list:
        return None, "empty_tests"
    bad_import = _check_test_imports(test_imports or [])
    if bad_import:
        return None, bad_import

    # 对每条测试：必须含 assert，且取出它调用的函数名集合；各条测试取交集
    shared: set[str] | None = None
    for test in test_list:
        try:
            tree = _parse_python(test)
        except SyntaxError:
            return None, "test_syntax_error"
        if not any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
            return None, "no_assert"
        called = _called_names(tree)
        shared = called if shared is None else (shared & called)

    candidates = sorted(set(funcs) & (shared or set()))
    if not candidates:
        return None, "no_unique_entry"
    if len(candidates) > 1:
        return None, "multi_entry"
    return _format_signature(funcs[candidates[0]]), None


# ---------------------------------------------------------------------------
# 查重：规范化题面 + 参考解 AST
# ---------------------------------------------------------------------------


def _normalize_prompt(text: str) -> str:
    """规范化题面：转小写，非字母数字一律变空格，压缩空白。用于找出「同一道题」。"""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _code_ast_key(code: str) -> str | None:
    """参考解的规范化 AST 字符串（忽略空白/注释差异）；解析失败返回 None。"""
    try:
        return ast.dump(_parse_python(code))
    except SyntaxError:
        return None


def find_duplicate_families(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """找出所有重复族（并查集）。

    两个信号，任一成立即视为同一族：
    - 规范化题面完全相同；
    - 参考解 AST 完全相同。

    返回按 task_ids 排序的列表，每项：
        {"task_ids": [...], "signals": ["code_ast", "prompt"]}
    """
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    # 按键（信号类型, 规范化值）分组
    keyed: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in rows:
        tid = int(r["task_id"])
        parent.setdefault(tid, tid)
        keyed[("prompt", _normalize_prompt(r["prompt"]))].append(tid)
        ast_key = _code_ast_key(r["code"])
        if ast_key is not None:
            keyed[("code_ast", ast_key)].append(tid)

    # 每个信号分组内合并；并记录哪些题参与了哪个信号
    signal_of: dict[int, set[str]] = defaultdict(set)
    for (kind, _), ids in keyed.items():
        if len(ids) < 2:
            continue
        for a, b in zip(ids, ids[1:]):
            union(a, b)
        for tid in ids:
            signal_of[tid].add(kind)

    groups: dict[int, list[int]] = defaultdict(list)
    for tid in parent:
        groups[find(tid)].append(tid)

    families: list[dict[str, Any]] = []
    for ids in groups.values():
        if len(ids) < 2:
            continue
        signals = sorted(set().union(*(signal_of[tid] for tid in ids)))
        families.append({"task_ids": sorted(ids), "signals": signals})
    families.sort(key=lambda fam: fam["task_ids"])
    return families


def find_near_duplicate_pairs(
    rows: list[dict[str, Any]],
    skip_pairs: set[tuple[int, int]],
    threshold: float = NEAR_DUP_JACCARD,
) -> list[dict[str, Any]]:
    """找近似题对（规范化题面的 token Jaccard ≥ threshold），只列复核、不排除。

    skip_pairs 里已由重复族处理的题对不再重复列出。
    返回按 (a, b) 排序的列表：{"task_ids": [a, b], "similarity": 0.93}
    """
    tokens = {
        int(r["task_id"]): set(_normalize_prompt(r["prompt"]).split()) for r in rows
    }
    ids = sorted(tokens)
    out: list[dict[str, Any]] = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if (a, b) in skip_pairs:
                continue
            ta, tb = tokens[a], tokens[b]
            union_n = len(ta | tb)
            if union_n == 0:
                continue
            jaccard = len(ta & tb) / union_n
            if jaccard >= threshold:
                out.append({"task_ids": [a, b], "similarity": round(jaccard, 3)})
    return out


# ---------------------------------------------------------------------------
# 核心流程：划分 -> 签名 -> 查重 -> 排除 -> 打乱（纯函数，便于单测）
# ---------------------------------------------------------------------------


def plan_dataset(rows: list[dict[str, Any]], seed: int = 1224) -> dict[str, Any]:
    """纯函数：把 raw 行加工成最终可用的 train/validation/test 计划。

    不写任何文件、不校验总数（总数校验在 build_dataset）。
    返回字典：
        split_of        task_id -> 划分名
        by_split        划分名 -> 该划分的原始行（含 prompt）
        signatures      task_id -> 签名行
        exclusions      排除记录（task_id/split/reason/detail）
        review          复核清单（needs_review / within_split_duplicate / near_duplicate_prompt）
        families        重复族（含 splits 标签）
        final           {"train": [...], "validation": [...], "test": [...]} 最终顺序
    """
    # 1) 按官方 ID 区间划分
    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_RANGES}
    split_of: dict[int, str] = {}
    for r in rows:
        tid = int(r["task_id"])
        if tid in split_of:
            raise DataError(f"重复的 task_id：{tid}")
        split = split_for_task_id(tid)
        if split is None:
            raise DataError(f"task_id {tid} 不在任何官方 ID 区间内（1-10/11-510/511-600/601-974）")
        by_split[split].append(r)
        split_of[tid] = split

    exclusions: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    signatures: dict[int, str] = {}

    # 2) 签名提取（只对可用三组）；提取失败的进待审清单并从可用集合排除
    for split in USABLE_SPLITS:
        for r in sorted(by_split[split], key=lambda x: int(x["task_id"])):
            tid = int(r["task_id"])
            signature, reason = extract_signature(r["code"], r["test_list"], r["test_imports"])
            if signature is None:
                review.append({"kind": "needs_review", "task_id": tid, "reason": reason})
                exclusions.append({
                    "task_id": tid, "split": split,
                    "reason": f"needs_review:{reason}", "detail": "见 review.jsonl",
                })
            else:
                signatures[tid] = signature

    # 3) 示例题（ID 1-10）默认排除：保留原始 ID 与排除理由
    for r in sorted(by_split["prompt"], key=lambda x: int(x["task_id"])):
        exclusions.append({
            "task_id": int(r["task_id"]), "split": "prompt",
            "reason": "example_split", "detail": "ID 1-10 示例题默认排除",
        })

    # 4) 重复族与跨集合处理（只用可用三组题来找族）
    usable_rows = [r for s in USABLE_SPLITS for r in by_split[s]]
    families = find_duplicate_families(usable_rows)
    family_pairs: set[tuple[int, int]] = set()
    for fam in families:
        ids = fam["task_ids"]
        fam["splits"] = [split_of[t] for t in ids]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                family_pairs.add((ids[i], ids[j]))
        if len(set(fam["splits"])) == 1:
            # 同集合内重复：不排除，只记复核清单
            review.append({
                "kind": "within_split_duplicate",
                "task_ids": ids, "splits": fam["splits"], "signals": fam["signals"],
            })
            continue
        # 跨集合重复：按 test > validation > train 的优先级保留，
        # 其余集合里的副本排除（训练池永远不保留重复副本）
        owner = next(s for s in SPLIT_PRIORITY if s in fam["splits"])
        owner_rep = next(t for t in ids if split_of[t] == owner)  # 代表题（最小 ID）
        for tid in ids:
            if split_of[tid] != owner:
                exclusions.append({
                    "task_id": tid, "split": split_of[tid],
                    "reason": "cross_split_duplicate",
                    "detail": f"duplicate_of={owner}:{owner_rep}",
                })

    # 5) 近似题：只在最终可用集合中找，只列复核清单（不排除）
    excluded_ids = {e["task_id"] for e in exclusions}
    remaining = {
        s: [r for r in by_split[s] if int(r["task_id"]) not in excluded_ids]
        for s in USABLE_SPLITS
    }
    usable_rows = [r for s in USABLE_SPLITS for r in remaining[s]]
    for item in find_near_duplicate_pairs(usable_rows, family_pairs):
        a, b = item["task_ids"]
        review.append({
            "kind": "near_duplicate_prompt",
            "task_ids": [a, b],
            "splits": [split_of[a], split_of[b]],
            "cross_split": split_of[a] != split_of[b],
            "similarity": item["similarity"],
        })

    # 6) 最终顺序：train 用 seed 打乱；validation / test 按 task_id 升序
    train_rows = sorted(remaining["train"], key=lambda r: int(r["task_id"]))
    random.Random(seed).shuffle(train_rows)
    final = {
        "train": train_rows,
        "validation": sorted(remaining["validation"], key=lambda r: int(r["task_id"])),
        "test": sorted(remaining["test"], key=lambda r: int(r["task_id"])),
    }

    exclusions.sort(key=lambda e: (e["task_id"], e["reason"]))
    review.sort(key=lambda x: (x["kind"], x.get("task_ids") or [x.get("task_id", 0)]))

    return {
        "split_of": split_of,
        "by_split": by_split,
        "signatures": signatures,
        "exclusions": exclusions,
        "review": review,
        "families": families,
        "final": final,
    }


# ---------------------------------------------------------------------------
# 文件读写小工具
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """文件的 sha256 十六进制串。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """逐行写 JSON（UTF-8，保留中文；每条记录一个换行）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_exclusions_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """写 exclusions.csv（列：task_id,split,reason,detail）。"""
    fields = ["task_id", "split", "reason", "detail"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in fields})


# ---------------------------------------------------------------------------
# 构建：校验 -> 写盘 -> manifest
# ---------------------------------------------------------------------------


def build_dataset(
    raw_path: str | Path = RAW_PATH,
    out_dir: str | Path = DATA_DIR,
    seed: int = 1224,
) -> dict[str, Any]:
    """从 raw JSON 构建全部数据产物，返回 manifest 字典。

    参数:
        raw_path: data/raw/mbpp_sanitized_raw.json 的路径（含 rows 与来源元数据）。
        out_dir:  输出目录（默认仓库根下的 data/）。
        seed:     打乱训练题的随机种子。
    异常:
        DataError: raw 缺失、ID 越界、条数与官方不一致等。
        LeakError:  记录字段越过白名单。
    """
    raw_path = Path(raw_path)
    out_dir = Path(out_dir)
    if not raw_path.exists():
        raise DataError(f"找不到原始数据 {raw_path}；先运行 python -m budget prepare（会自动下载）")

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    rows = raw.get("rows", [])
    if len(rows) != raw.get("n_rows", len(rows)):
        raise DataError(f"raw 文件 n_rows={raw.get('n_rows')} 与实际行数 {len(rows)} 不一致")
    for r in rows:
        missing = [k for k in RAW_ROW_FIELDS if k not in r]
        if missing:
            raise DataError(f"raw 行缺少字段 {missing}（task_id={r.get('task_id')}）")

    plan = plan_dataset(rows, seed=seed)
    by_split = plan["by_split"]

    # 条数核对：与官方校订版不一致时报错，要求先查明原因（文档 04 节）
    actual_counts = {s: len(by_split[s]) for s in ("prompt", "test", "validation", "train")}
    if actual_counts != EXPECTED_COUNTS:
        raise DataError(
            f"划分条数与预期不符：实际 {actual_counts}，预期 {EXPECTED_COUNTS}；"
            "按文档要求先查明原因，不静默补题"
        )

    final = plan["final"]

    # 后置检查：最终可用三组之间不得再有跨集合重复族（重复族必须已被处理）
    final_rows = [r for s in USABLE_SPLITS for r in final[s]]
    split_of = plan["split_of"]
    for fam in find_duplicate_families(final_rows):
        fam_splits = {split_of[int(t)] for t in fam["task_ids"]}
        if len(fam_splits) > 1:
            raise DataError(f"后置检查失败：最终集合仍有跨集合重复族 {fam['task_ids']} {sorted(fam_splits)}")

    # ---- 写 prompts / tests（两个目录分开存放，字段白名单在写入前强制校验）----
    tests_version = f"mbpp-sanitized@{raw['revision']}"
    signatures = plan["signatures"]

    file_info: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation", "test"):
        prompt_records: list[dict[str, Any]] = []
        test_records: list[dict[str, Any]] = []
        for r in final[split]:
            tid = int(r["task_id"])
            prompt_rec = {"task_id": tid, "prompt": r["prompt"], "signature": signatures[tid]}
            validate_prompt_record(prompt_rec)
            prompt_records.append(prompt_rec)
            test_rec = {
                "task_id": tid,
                "code": r["code"],
                "test_imports": list(r["test_imports"]),
                "test_list": list(r["test_list"]),
                "tests_version": tests_version,
            }
            validate_test_record(test_rec)
            test_records.append(test_rec)

        p_path = out_dir / "prompts" / f"{split}.jsonl"
        t_path = out_dir / "tests" / f"{split}.jsonl"
        _write_jsonl(p_path, prompt_records)
        _write_jsonl(t_path, test_records)
        file_info[f"prompts/{split}.jsonl"] = {"count": len(prompt_records), "sha256": _sha256_file(p_path)}
        file_info[f"tests/{split}.jsonl"] = {"count": len(test_records), "sha256": _sha256_file(t_path)}

    # ---- exclusions.csv 与 review.jsonl ----
    ex_path = out_dir / "exclusions.csv"
    _write_exclusions_csv(ex_path, plan["exclusions"])
    file_info["exclusions.csv"] = {"count": len(plan["exclusions"]), "sha256": _sha256_file(ex_path)}

    rv_path = out_dir / "review.jsonl"
    _write_jsonl(rv_path, plan["review"])
    file_info["review.jsonl"] = {"count": len(plan["review"]), "sha256": _sha256_file(rv_path)}

    # ---- manifest.json ----
    train_ids = [int(r["task_id"]) for r in final["train"]]
    review_counts = dict(sorted(Counter(item["kind"] for item in plan["review"]).items()))
    manifest: dict[str, Any] = {
        "format": "grpo_budget.data.manifest/1",
        "dataset": {
            "name": raw["dataset"],
            "config": raw["config"],
            "revision": raw["revision"],
            "source": raw.get("source"),
            "source_url": raw.get("source_url"),
            "download_date": raw.get("download_date"),
            "license": raw.get("license", LICENSE_NAME),
            "attribution": raw.get("attribution", ATTRIBUTION),
            "raw_file": "raw/mbpp_sanitized_raw.json",
            "raw_sha256": _sha256_file(raw_path),
            "raw_row_count": len(rows),
            "source_files": raw.get("source_files", {}),
            "tests_version": tests_version,
        },
        "split_ranges": {s: list(rng) for s, rng in SPLIT_RANGES.items()},
        "raw_counts": actual_counts,
        "final_counts": {s: len(final[s]) for s in ("train", "validation", "test")},
        "excluded_count": len(plan["exclusions"]),
        "shuffle_seed": seed,
        "pipeline_check_ids": train_ids[:PIPELINE_CHECK_N],
        "diagnostic_ids": train_ids[:DIAGNOSTIC_N],
        "review_counts": review_counts,
        "files": file_info,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# 下载：从 ModelScope 镜像取 sanitized parquet -> 校验 -> 合并成 raw json
# ---------------------------------------------------------------------------


def _http_get(url: str, tries: int = 4, timeout: int = 90) -> bytes:
    """带重试的 HTTP GET（本机到外网间歇性超时，重试几次通常能过）。"""
    last_exc: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "grpo-budget/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # 网络波动：打印后短暂等待再试
            last_exc = exc
            print(f"[data] 第 {attempt}/{tries} 次请求失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise DataError(f"网络请求失败（重试 {tries} 次）：{url}：{last_exc}")


def fetch_raw(cfg: dict[str, Any]) -> dict[str, Any]:
    """从 ModelScope 镜像下载固定 revision 的 sanitized 配置，合并保存为 raw json。

    需要 pyarrow 读取 parquet（pip install -e ".[data]"）。
    校验：每个文件算 sha256，与接口给出的 Sha256 不一致即报错。
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # 没装 data 组时的友好提示
        raise DataError('下载原始数据需要 pyarrow，请先执行：python -m pip install -e ".[data]"') from exc

    dataset = cfg["dataset"]
    conf = cfg["config"]
    revision = cfg["revision"]

    # 1) 列出该 revision 下配置目录里的文件（带官方 Sha256 与大小）
    tree_url = f"{MODELSCOPE_BASE}/{dataset}/repo/tree?Revision={revision}&Root={conf}"
    tree = json.loads(_http_get(tree_url))
    files = [f for f in tree.get("Data", {}).get("Files", []) if f.get("Type") == "blob"]
    if not files:
        raise DataError(f"ModelScope 镜像里 {dataset}/{conf}@{revision} 没有可用文件")

    # 2) 逐个下载、校验 sha256，用 pyarrow 读成行
    rows: list[dict[str, Any]] = []
    source_files: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for f in sorted(files, key=lambda x: x["Path"]):
            path = f["Path"]
            url = f"{MODELSCOPE_BASE}/{dataset}/repo?Revision={revision}&FilePath={urllib.parse.quote(path)}"
            data = _http_get(url)
            sha = hashlib.sha256(data).hexdigest()
            if f.get("Sha256") and sha != f["Sha256"]:
                raise DataError(f"{path} 校验失败：下载 sha256={sha}，接口给出 {f['Sha256']}")
            source_files[path] = {"sha256": sha, "size": len(data)}
            tmp_file = Path(tmpdir) / Path(path).name
            tmp_file.write_bytes(data)
            rows.extend(pq.read_table(tmp_file).to_pylist())

    rows.sort(key=lambda r: int(r["task_id"]))
    raw = {
        "dataset": dataset,
        "config": conf,
        "revision": revision,
        "source": "modelscope-mirror",
        "source_url": f"https://modelscope.cn/datasets/{dataset}",
        "upstream": f"https://huggingface.co/datasets/{dataset}",
        "original_source": "https://github.com/google-research/google-research/tree/master/mbpp",
        "download_date": datetime.date.today().isoformat(),
        "license": LICENSE_NAME,
        "attribution": ATTRIBUTION,
        "source_files": source_files,
        "n_rows": len(rows),
        "rows": rows,
    }
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return raw


# ---------------------------------------------------------------------------
# CLI 入口：python -m budget prepare
# ---------------------------------------------------------------------------


def cmd_prepare(args: argparse.Namespace) -> int:
    """`python -m budget prepare` 的入口。

    读 configs/data.toml（固定 revision）→ 必要时下载 raw → 构建并落盘 → 打印摘要。
    成功返回 0；配置/数据/白名单错误打印原因并返回 1。
    """
    try:
        cfg = config.load_config(CONFIGS_DIR / "data.toml")
        # CLI 的 --dataset/--config 与 configs/data.toml 交叉核对，防止跑错数据集
        if args.dataset not in ("mbpp", cfg["dataset"]):
            raise DataError(f"未知数据集 {args.dataset!r}（当前配置为 {cfg['dataset']}）")
        if args.config != cfg["config"]:
            raise DataError(f"未知配置 {args.config!r}（当前配置为 {cfg['config']}）")

        if not RAW_PATH.exists():
            print("[prepare] 未找到原始数据，开始从 ModelScope 镜像下载 ...")
            fetch_raw(cfg)

        manifest = build_dataset(RAW_PATH, DATA_DIR, seed=int(args.seed))
    except (config.ConfigError, DataError, LeakError) as exc:
        print(f"[prepare] 失败：{exc}", file=sys.stderr)
        return 1

    rc, fc, ec = manifest["raw_counts"], manifest["final_counts"], manifest["excluded_count"]
    print(f"[prepare] 原始条数 {rc} -> 可用 {fc}，排除 {ec} 条")
    print(f"[prepare] 复核清单：{manifest['review_counts']}")
    print(f"[prepare] 流程检查前 10 题：{manifest['pipeline_check_ids']}")
    print(f"[prepare] 已写出 {DATA_DIR / 'manifest.json'} 等文件")
    return 0
