"""APPS 4.0 第一阶段收尾：回放结果汇总 → 题族/跨库去重 → 独立划分 → 冻结落盘。

输入（工作目录 _scratch/apps_work）：
  candidates_{train,test}.jsonl  静态筛选后的候选（含参考解）
  replay/{train,test}.jsonl      隔离容器回放结果（accepted/rejected）
  LCB 原始 test6.jsonl（LiveCodeBench release_v6 增量，固定 HF revision）
  MBPP 历史题（data/prompts|tests 的 train/validation/test/external）

输出：
  data/apps/prompts/{train,validation,test,lcb}.jsonl   题面（不含答案/测试）
  data/apps/tests/{train,validation,test}.jsonl         隐藏测试（function: cases；stdin: stdin_cases）
  data/apps/splits.json                                 各划分题号表
  data/apps/exclusions.csv                              逐题排除表（静态/回放/资源/去重）
  data/apps/duplicate_families.json                     复用题族（近似题面/链接/AST）
  data/apps/replay_report.json                          回放汇总
  data/apps/manifest.json                               总清单（来源/版本/哈希/计数/分布）
  <lcb-tests-out>                                       LiveCodeBench 隐藏测试（体积大，默认存工作目录不入库）
"""

from __future__ import annotations

import sys
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)  # 有限上限 = budget.int_limits.MAX_INT_DIGITS（已知最大 56,130 位）

import argparse
import base64
import csv
import datetime as _dt
import gzip
import hashlib
import io
import json
import pickle
import random
import re
import sys
import warnings
import zlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

REPO_ROOT = HERE.parent
DEFAULT_WORK = REPO_ROOT.parent / "_scratch" / "apps_work"
DEFAULT_OUT = REPO_ROOT / "data" / "apps"

SPLIT_SEED = 20270101
NEAR_DUP_THRESHOLD = 0.6
NEAR_PAIR_RATIO = 1.25
VAL_TARGET = 175          # 文档计划 150–200
TRAIN_MAX = 1200          # 文档计划 800–1,200
TEST_TARGET = 400         # 文档计划 300–500
TEST_FUNC_TARGET = 150    # 从 reserve 按题族锁定的函数题预留测试（与 test 400 分开报告）
TEST_IO_CAP_CHARS = 1_000_000

LCB_REPO = "livecodebench/code_generation_lite"
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_FILE = "test6.jsonl"
LCB_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
LCB_VERSION = "release_v6"
LCB_GRADING = "private_test_cases"

TESTS_VERSION = "apps-v4-20270101b"


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def norm_text(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def tok_set(t: str) -> set[str]:
    return set(norm_text(t).split())


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def ast_key(code: str) -> str | None:
    import ast

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.dump(ast.parse(code))
    except (SyntaxError, ValueError):
        return None


def _compiles(code: str) -> bool:
    import ast

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


# ---------------------------------------------------------------------------
# 读入
# ---------------------------------------------------------------------------


def load_candidates(path: Path) -> dict[int, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            out[int(c["apps_id"])] = c
    return out


def load_replay(path: Path) -> dict[int, dict]:
    out = {}
    if not path.is_file():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            out[int(r["apps_id"])] = r
    return out


def load_mbpp() -> list[dict]:
    rows = []
    for split in ("train", "validation", "test", "external"):
        prompts = {}
        for line in (REPO_ROOT / "data" / "prompts" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                prompts[int(r["task_id"])] = r
        tests = {}
        for line in (REPO_ROOT / "data" / "tests" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                tests[int(r["task_id"])] = r
        for tid, r in prompts.items():
            rows.append({
                "key": f"mbpp:{split}:{tid}",
                "source": "mbpp", "split": split, "id": tid,
                "text": r["prompt"], "signature": r.get("signature", ""),
                "code": tests.get(tid, {}).get("code", ""),
            })
    return rows


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # noqa: D401
        raise pickle.UnpicklingError(f"blocked pickle global: {module}.{name}")


def decode_lcb_private(encoded: str):
    """LiveCodeBench private_test_cases：base64(zlib(pickle(json 字符串)))。"""
    raw = zlib.decompress(base64.b64decode(encoded.encode("utf-8")))
    obj = _SafeUnpickler(io.BytesIO(raw)).load()
    if isinstance(obj, str):
        return json.loads(obj)
    return obj


def load_lcb(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pub = json.loads(r.get("public_test_cases") or "[]")
            priv = decode_lcb_private(r["private_test_cases"]) if r.get("private_test_cases") else []
            meta = json.loads(r.get("metadata") or "{}")
            rows.append({
                "key": f"lcb:{r['platform']}:{r['question_id']}",
                "question_id": r["question_id"], "platform": r["platform"],
                "contest_id": r.get("contest_id"), "contest_date": r.get("contest_date"),
                "difficulty": r.get("difficulty"), "title": r.get("question_title", ""),
                "text": r.get("question_content", ""), "starter_code": r.get("starter_code", ""),
                "meta": meta, "public": pub, "private": priv,
            })
    return rows


# ---------------------------------------------------------------------------
# 题族 / 近似对
# ---------------------------------------------------------------------------


def near_pairs(named_texts: list[tuple[str, set[str]]], threshold: float = NEAR_DUP_THRESHOLD):
    """暴力近似对（尺寸预筛）：返回 [(sim, key_a, key_b)]。"""
    out = []
    n = len(named_texts)
    for i in range(n):
        ka, ta = named_texts[i]
        for j in range(i + 1, n):
            kb, tb = named_texts[j]
            if len(ta) * NEAR_PAIR_RATIO < len(tb) or len(tb) * NEAR_PAIR_RATIO < len(ta):
                continue
            s = jaccard(ta, tb)
            if s >= threshold:
                out.append((round(s, 3), ka, kb))
    return out


def cross_near_pairs(a: list[tuple[str, set[str]]], b: list[tuple[str, set[str]]],
                     threshold: float = NEAR_DUP_THRESHOLD):
    out = []
    for ka, ta in a:
        for kb, tb in b:
            if len(ta) * NEAR_PAIR_RATIO < len(tb) or len(tb) * NEAR_PAIR_RATIO < len(ta):
                continue
            s = jaccard(ta, tb)
            if s >= threshold:
                out.append((round(s, 3), ka, kb))
    return out


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def build_duplicate_families(pools: dict[str, list[dict]]):
    """pools: name -> list of docs {key, source, split, id, text, code}

    返回: families(list), train_removals(dict apps_id -> (other_key, sim, signal))
    """
    uf = UnionFind()
    edges: list[dict] = []
    docs: dict[str, dict] = {}
    for pool_name, pool in pools.items():
        for d in pool:
            docs[d["key"]] = dict(d, pool=pool_name)

    # 1) 链接 / 规范化题面 / AST 精确信号
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, d in docs.items():
        if d.get("url"):
            by_key[("url", d["url"])].append(key)
        nt = norm_text(d.get("text", ""))
        if nt:
            by_key[("prompt", nt)].append(key)
        ak = ast_key(d.get("code", "")) if d.get("code") else None
        if ak is not None:
            by_key[("code_ast", ak)].append(key)
    for (signal, _), keys in by_key.items():
        uniq = sorted(set(keys))
        if len(uniq) < 2:
            continue
        for a, b in zip(uniq, uniq[1:]):
            uf.union(a, b)
            edges.append({"signal": signal, "a": a, "b": b, "similarity": 1.0})

    # 2) 近似题面（Jaccard）
    tok = {k: tok_set(d.get("text", "")) for k, d in docs.items()}

    def pairs_within(pool_name):
        items = [(k, tok[k]) for k, d in docs.items() if d["pool"] == pool_name]
        return near_pairs(items)

    def pairs_cross(pa, pb):
        A = [(k, tok[k]) for k, d in docs.items() if d["pool"] == pa]
        B = [(k, tok[k]) for k, d in docs.items() if d["pool"] == pb]
        return cross_near_pairs(A, B)

    pair_meta: dict[tuple[str, str], float] = {}
    for pa in ("apps_train", "apps_test", "lcb"):
        for s, a, b in pairs_within(pa):
            uf.union(a, b)
            key = tuple(sorted((a, b)))
            pair_meta[key] = max(pair_meta.get(key, 0.0), s)
    for pa, pb in (("apps_train", "apps_test"), ("apps_train", "lcb"), ("apps_test", "lcb"),
                   ("apps_train", "mbpp"), ("apps_test", "mbpp"), ("lcb", "mbpp")):
        for s, a, b in pairs_cross(pa, pb):
            uf.union(a, b)
            key = tuple(sorted((a, b)))
            pair_meta[key] = max(pair_meta.get(key, 0.0), s)
    for (a, b), s in pair_meta.items():
        edges.append({"signal": "near_prompt_jaccard", "a": a, "b": b, "similarity": s})

    comps: dict[str, list[str]] = defaultdict(list)
    for key in docs:
        comps[uf.find(key)].append(key)

    families = []
    train_removals: dict[int, dict] = {}
    protect_pools = {"apps_test", "lcb", "mbpp"}
    for root, members in comps.items():
        if len(members) < 2:
            continue
        members = sorted(members)
        member_docs = [docs[m] for m in members]
        pools_in = sorted({d["pool"] for d in member_docs})
        fam_edges = [e for e in edges if e["a"] in members and e["b"] in members]
        signals = sorted({e["signal"] for e in fam_edges})
        # 训练侧（apps_train）如果有成员与受保护池同族 → 从训练候选移走
        train_members = [d for d in member_docs if d["pool"] == "apps_train"]
        protected_members = [d for d in member_docs if d["pool"] in protect_pools]
        if train_members and protected_members:
            other_keys = ", ".join(d["key"] for d in protected_members)
            for d in train_members:
                sims = [e["similarity"] for e in fam_edges
                        if d["key"] in (e["a"], e["b"]) and e["similarity"] < 1.0]
                train_removals[int(d["id"])] = {
                    "reason": "cross_split_near_duplicate",
                    "detail": f"同族含 {other_keys}",
                    "signal": ",".join(signals),
                    "similarity": max(sims) if sims else 1.0,
                }
        families.append({
            "family_id": f"fam-{len(families)+1:04d}",
            "members": [{"key": d["key"], "pool": d["pool"], "source": d["source"],
                         "split": d["split"], "id": d["id"], "url": d.get("url", "")} for d in member_docs],
            "pools": pools_in,
            "signals": signals,
            "edges": [{"signal": e["signal"], "a": e["a"], "b": e["b"], "similarity": e["similarity"]}
                      for e in fam_edges],
            "review": _review_note(fam_edges, docs),
        })
    families.sort(key=lambda f: f["members"][0]["key"])
    return families, train_removals


def _review_note(edges: list[dict], docs: dict[str, dict]) -> str:
    """人工复核备注：仅对已逐题看过的同函数名近似对给出结论，其余给自动比对说明。"""
    near = [e for e in edges if e["signal"] == "near_prompt_jaccard"]
    if not near:
        return "精确信号（链接/题面/AST 完全相同）"
    fns = {(docs[e["a"]].get("fn_name") or ""): 0 for e in near}
    notes = []
    reviewed = {
        ("apps_tr-3353", "apps_tr-4159"): "同系列 Nova polynomial 不同运算题（subtract vs multiply），不同题",
        ("apps_tr-2801", "apps_tr-4259"): "pattern 系列不同参数题（3 参 vs 2 参），不同题",
        ("apps_tr-2938", "apps_tr-4717"): "pattern 系列不同规则题（n 行 vs 2n-1 行），不同题",
        ("apps_tr-2677", "apps_tr-3259"): "tv_remote 同输入不同规则（是否允许环绕），不同版本题",
        ("apps_tr-2955", "apps_tr-3744"): "oddest 两个版本（平局返回 None vs 保证唯一），不同题",
        ("apps_tr-2719", "apps_tr-2941"): "add 系列不同规则（乘下标 vs 除下标），不同题",
    }
    for e in near:
        k = tuple(sorted((e["a"], e["b"])))
        if k in reviewed:
            notes.append(f"{k[0]}~{k[1]}({e['similarity']}): {reviewed[k]}")
    if notes:
        return "人工复核：" + "；".join(notes) + "。其余为同系列/模板相似，不同题；同族仅用于划分隔离。"
    return "自动比对：题面模板/同系列相似，未发现完全相同题；同族仅用于划分隔离。"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--lcb-jsonl", type=Path, default=None)
    ap.add_argument("--lcb-tests-out", type=Path, default=None)
    args = ap.parse_args()

    work = args.work_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    static_report = json.loads((out / "static_report.json").read_text(encoding="utf-8"))
    cand_train = load_candidates(work / "candidates_train.jsonl")
    cand_test = load_candidates(work / "candidates_test.jsonl")
    rep_train = load_replay(work / "replay" / "train.jsonl")
    rep_test = load_replay(work / "replay" / "test.jsonl")
    lcb_path = args.lcb_jsonl or (work.parent / "apps_raw" / "lcb_raw" / "test6.jsonl")
    lcb_tests_out = args.lcb_tests_out or (work / "frozen" / "lcb_tests.jsonl.gz")

    exclusions: list[dict] = []
    for split_name, rep in (("train", static_report["splits"]["train"]),
                            ("test", static_report["splits"]["test"])):
        for e in rep["exclusions"]:
            exclusions.append({"source": "apps", "split": split_name, "id": e["apps_id"],
                               "kind": e.get("kind", ""), "stage": f"static_{e['step']}",
                               "reason": e["reason"], "detail": e.get("detail", "-")})

    # ---- 回放结果汇总 ----
    def replay_summary(rep: dict[int, dict], kind_of: dict[int, str]):
        summary = {"total_recorded": len(rep), "by_status": Counter(), "by_reason": Counter(),
                   "accepted_by_kind": Counter(), "accepted_by_mode": Counter(), "rejected_ids": []}
        for rid, r in rep.items():
            summary["by_status"][r["status"]] += 1
            if r["status"] == "accepted":
                summary["accepted_by_kind"][r["kind"]] += 1
                summary["accepted_by_mode"][r.get("mode", "")] += 1
            else:
                reason = r.get("reason", "")
                if r.get("last_error"):
                    reason += f":{r['last_error']}"
                summary["by_reason"][reason] += 1
                summary["rejected_ids"].append(rid)
                exclusions.append({
                    "source": "apps", "split": r["split"], "id": rid, "kind": r["kind"],
                    "stage": "replay", "reason": r.get("reason", ""),
                    "detail": (r.get("last_error") or r.get("detail") or
                               f"mode={r.get('mode')} sol={r.get('solution_index')}")[:200],
                })
        return summary

    replay_report = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "train": replay_summary(rep_train, {k: c["kind"] for k, c in cand_train.items()}),
        "test": replay_summary(rep_test, {k: c["kind"] for k, c in cand_test.items()}),
        "protocol": "参考解在一次性 Docker 容器里连跑两遍；两遍都 passed 才入选；"
                    "function 参数编码依次尝试 strip_quotes → json_str → direct，最多 --max-sols=3 份参考解",
        "versions": {"exec_timeout_s_function": 6.0, "exec_timeout_s_stdin": 10.0,
                     "memory_limit": "256m", "cp_us": "1", "network": "none"},
    }

    train_acc = {i for i, r in rep_train.items() if r["status"] == "accepted"}
    test_acc = {i for i, r in rep_test.items() if r["status"] == "accepted"}

    # ---- 质量过滤：全部用例期望值相同的题（恒定输出即可刷分，隔离） ----
    def _constant_expected(c) -> bool:
        vals = {json.dumps(o, sort_keys=True, ensure_ascii=False) for o in c["outputs"]}
        return len(vals) <= 1

    def quality_filter(cand_map, acc_ids, split_name):
        kept = set()
        for rid in sorted(acc_ids):
            c = cand_map[rid]
            if _constant_expected(c):
                exp = json.dumps(c["outputs"][0], sort_keys=True, ensure_ascii=False)[:60]
                exclusions.append({
                    "source": "apps", "split": split_name, "id": rid, "kind": c["kind"],
                    "stage": "quality", "reason": "constant_expected_outputs",
                    "detail": f"n_cases={len(c['outputs'])} expected={exp}"[:200],
                })
            else:
                kept.add(rid)
        return kept

    train_acc = quality_filter(cand_train, train_acc, "train")
    test_acc = quality_filter(cand_test, test_acc, "test")

    # ---- 测试集资源上限 ----
    test_pool = []
    for rid in sorted(test_acc):
        c = cand_test[rid]
        io_chars = len(json.dumps(c["inputs"], ensure_ascii=False)) + len(json.dumps(c["outputs"], ensure_ascii=False))
        if io_chars > TEST_IO_CAP_CHARS:
            exclusions.append({"source": "apps", "split": "test", "id": rid, "kind": c["kind"],
                               "stage": "resource", "reason": "io_exceeds_cap",
                               "detail": f"io_chars={io_chars} cap={TEST_IO_CAP_CHARS}"})
            continue
        test_pool.append(c)
    test_pool_ids = {c["apps_id"] for c in test_pool}

    # ---- 题族/跨库去重 ----
    mbpp = load_mbpp()
    lcb = load_lcb(lcb_path) if lcb_path.is_file() else []
    pools = {
        "apps_train": [{"key": f"apps_tr-{i}", "source": "apps", "split": "train", "id": i,
                        "text": cand_train[i]["question"], "url": cand_train[i]["url"],
                        "code": cand_train[i]["solutions"][rep_train[i].get("solution_index", 0)],
                        "fn_name": cand_train[i]["fn_name"]} for i in sorted(train_acc)],
        "apps_test": [{"key": f"apps_te-{c['apps_id']}", "source": "apps", "split": "test",
                       "id": c["apps_id"], "text": c["question"], "url": c["url"],
                       "code": c["solutions"][rep_test[c["apps_id"]].get("solution_index", 0)],
                       "fn_name": c.get("fn_name", "")} for c in test_pool],
        "mbpp": [{"key": d["key"], "source": "mbpp", "split": d["split"], "id": d["id"],
                  "text": d["text"], "code": d["code"], "fn_name": ""} for d in mbpp],
        "lcb": [{"key": f"lcb-v6:{d['platform']}:{d['question_id']}", "source": "lcb",
                 "split": "lcb", "id": d["question_id"], "text": d["text"], "code": "",
                 "fn_name": d["meta"].get("func_name", "")} for d in lcb],
    }
    families, train_removals = build_duplicate_families(pools)
    for rid, info in sorted(train_removals.items()):
        exclusions.append({"source": "apps", "split": "train", "id": rid,
                           "kind": cand_train[rid]["kind"], "stage": "dedup",
                           "reason": info["reason"], "detail": info["detail"][:200]})

    # ---- 训练池 -> 验证/训练/预备 划分（题族原子） ----
    train_pool = sorted(train_acc - set(train_removals))
    uf_parent = {rid: rid for rid in train_pool}

    def find(x):
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    def union(a, b):
        uf_parent[find(a)] = find(b)

    # 复用 families 里的 apps_tr 成员关系（只在 train_pool 内的成员）
    for fam in families:
        ids = [int(m["id"]) for m in fam["members"] if m["source"] == "apps" and m["split"] == "train"
               and int(m["id"]) in uf_parent]
        for a, b in zip(ids, ids[1:]):
            union(a, b)
    units_map: dict[int, list[int]] = defaultdict(list)
    for rid in train_pool:
        units_map[find(rid)].append(rid)
    units = [sorted(v) for v in units_map.values()]
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(units)
    validation: list[int] = []
    val_set: set[int] = set()
    for u in units:
        if len(validation) + len(u) <= VAL_TARGET:
            validation.extend(u)
            val_set.update(u)
    train_remaining = sorted(set(train_pool) - val_set)
    remaining_units = [u for u in units if not (set(u) & val_set)]
    if len(train_remaining) > TRAIN_MAX:
        rng2 = random.Random(SPLIT_SEED + 1)
        shuffled = list(remaining_units)
        rng2.shuffle(shuffled)
        train_sel: set[int] = set()
        for u in shuffled:
            if len(train_sel) + len(u) <= TRAIN_MAX:
                train_sel.update(u)
        train_ids = sorted(train_sel)
        reserve_ids = sorted(set(train_remaining) - train_sel)
    else:
        train_ids = train_remaining
        reserve_ids = []

    # ---- 函数题预留测试：从 reserve 按题族整族锁定（与 400 题主测试分开报告） ----
    rng4 = random.Random(SPLIT_SEED + 3)
    reserve_units = [u for u in remaining_units if set(u) <= set(reserve_ids)]
    covered = set().union(*reserve_units) if reserve_units else set()
    if covered != set(reserve_ids):
        raise RuntimeError("reserve 题族不完整，检查 train/reserve 分配")
    shuffled_tf = list(reserve_units)
    rng4.shuffle(shuffled_tf)
    test_func_ids: list[int] = []
    for u in shuffled_tf:
        if len(test_func_ids) + len(u) <= TEST_FUNC_TARGET:
            test_func_ids.extend(u)
    test_func_ids = sorted(test_func_ids)
    reserve_ids = sorted(set(reserve_ids) - set(test_func_ids))

    # ---- APPS 测试抽样（按平台分层） ----
    by_platform: dict[str, list[int]] = defaultdict(list)
    for c in test_pool:
        host = re.sub(r"^www\.", "", (c["url"].split("/")[2] if "://" in c["url"] else "unknown"))
        by_platform[host].append(c["apps_id"])
    total_pool = sum(len(v) for v in by_platform.values())
    target = min(TEST_TARGET, total_pool)
    alloc = {}
    if total_pool:
        fractions = {}
        for p, ids in by_platform.items():
            exact = target * len(ids) / total_pool
            alloc[p] = int(exact)
            fractions[p] = exact - int(exact)
        rem = target - sum(alloc.values())
        for p in sorted(fractions, key=lambda x: (-fractions[x], x))[:rem]:
            alloc[p] += 1
        for p in alloc:
            alloc[p] = min(alloc[p], len(by_platform[p]))
    rng3 = random.Random(SPLIT_SEED + 2)
    test_ids: list[int] = []
    for p in sorted(by_platform):
        ids = sorted(by_platform[p])
        if alloc.get(p, 0) >= len(ids):
            test_ids.extend(ids)
        else:
            test_ids.extend(sorted(rng3.sample(ids, alloc.get(p, 0))))
    test_ids = sorted(test_ids)
    platform_of = {c["apps_id"]: re.sub(r"^www\.", "", c["url"].split("/")[2]) for c in test_pool}

    # ---- 写冻结文件 ----
    def sig_line(c):
        from prepare_apps_v4 import parse_signatures

        if c["kind"] != "function":
            return ""
        for name, params in parse_signatures(c.get("starter_code") or ""):
            if name == c["fn_name"]:
                return f"def {name}({', '.join(params)}):"
        return f"def {c['fn_name']}(...):"

    from replay_apps_v4 import build_cases

    def prompt_rec(c, split_prefix):
        return {"task_id": f"apps-{split_prefix}-{c['apps_id']}", "apps_id": c["apps_id"],
                "kind": c["kind"], "prompt": c["question"], "signature": sig_line(c)}

    def test_rec(c, split_prefix, rep):
        tid = f"apps-{split_prefix}-{c['apps_id']}"
        if c["kind"] == "function":
            mode = rep.get("mode", "strip_quotes")
            return {"task_id": tid, "kind": "function", "fn_name": c["fn_name"],
                    "cases": build_cases(c, mode), "adaptation": mode,
                    "dict_int_keys": mode == "strip_quotes_dict_int",
                    "tests_version": TESTS_VERSION}
        return {"task_id": tid, "kind": "stdin", "fn_name": "",
                "cases": build_cases(c, "stdin"), "adaptation": "stdin",
                "tests_version": TESTS_VERSION}

    split_specs = {
        "train": (train_ids, "tr", rep_train),
        "validation": (validation, "va", rep_train),
        "test": (test_ids, "te", rep_test),
        "test_func": (test_func_ids, "tf", rep_train),
    }
    file_info = {}
    split_ids_out = {}
    for split_name, (ids, pfx, rep) in split_specs.items():
        cs = [(cand_train if split_name != "test" else cand_test)[i] for i in ids]
        prompts = [prompt_rec(c, pfx) for c in cs]
        tests = [test_rec(c, pfx, rep.get(c["apps_id"], {})) for c in cs]
        p_path = out / "prompts" / f"{split_name}.jsonl"
        t_path = out / "tests" / f"{split_name}.jsonl"
        write_jsonl(p_path, prompts)
        write_jsonl(t_path, tests)
        file_info[f"prompts/{split_name}.jsonl"] = {
            "records": len(prompts), "sha256": sha256_file(p_path), "bytes": p_path.stat().st_size}
        file_info[f"tests/{split_name}.jsonl"] = {
            "records": len(tests), "sha256": sha256_file(t_path), "bytes": t_path.stat().st_size}
        split_ids_out[split_name] = [f"apps-{pfx}-{c['apps_id']}" for c in cs]
        split_ids_out[split_name + "_apps_ids"] = [c["apps_id"] for c in cs]

    # 预备池只存题号（未冻结文件）
    split_ids_out["reserve_apps_ids"] = reserve_ids

    # ---- LiveCodeBench（独立跨库测试）----
    lcb_meta = {"available": bool(lcb), "repo": LCB_REPO, "revision": LCB_REVISION,
                "file": LCB_FILE, "raw_sha256": LCB_SHA256, "version": LCB_VERSION,
                "grading_cases": LCB_GRADING}
    if lcb:
        lcb_prompts = []
        lcb_case_sizes = []
        Path(lcb_tests_out).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(lcb_tests_out, "wt", encoding="utf-8") as gz:
            for d in lcb:
                tid = f"lcb-v6-{d['platform']}-{d['question_id']}"
                cases_raw = d["private"]
                testtype = (cases_raw[0].get("testtype") if cases_raw else
                            (d["public"][0].get("testtype") if d["public"] else "stdin"))
                rec_prompt = {
                    "task_id": tid, "apps_id": None, "kind": testtype,
                    "source": "livecodebench", "platform": d["platform"],
                    "question_id": d["question_id"], "contest_id": d["contest_id"],
                    "contest_date": d["contest_date"], "difficulty": d["difficulty"],
                    "title": d["title"],
                    "prompt": d["text"],
                    "signature": (d["starter_code"] or "").strip(),
                }
                if testtype == "functional":
                    # LCB 官方口径：功能题 input 每行一个 JSON 编码的位置参数，output 是 JSON 编码返回值
                    rec_prompt["fn_name"] = d["meta"].get("func_name", "")
                    cases = [{"args": [json.loads(line) for line in c["input"].split("\n")],
                              "expected": json.loads(c["output"])}
                             for c in cases_raw]
                    rec_test = {"task_id": tid, "kind": "functional",
                                "fn_name": d["meta"].get("func_name", ""),
                                "cases": cases, "tests_version": f"lcb-{LCB_VERSION}"}
                else:
                    cases = [{"input": c["input"], "output": c["output"]} for c in cases_raw]
                    rec_test = {"task_id": tid, "kind": "stdin", "fn_name": "",
                                "cases": cases, "tests_version": f"lcb-{LCB_VERSION}"}
                lcb_prompts.append(rec_prompt)
                gz.write(json.dumps(rec_test, ensure_ascii=False) + "\n")
                lcb_case_sizes.append((len(cases), sum(len(c["input"]) + len(c["output"]) for c in cases_raw)))
        p_path = out / "prompts" / "lcb.jsonl"
        write_jsonl(p_path, lcb_prompts)
        file_info["prompts/lcb.jsonl"] = {
            "records": len(lcb_prompts), "sha256": sha256_file(p_path), "bytes": p_path.stat().st_size}
        file_info["tests/lcb.jsonl.gz"] = {
            "records": len(lcb_prompts), "sha256": sha256_file(lcb_tests_out),
            "bytes": lcb_tests_out.stat().st_size,
            "note": "体积大（私有测试 289M 字符），不入库；按 LCB_REVISION 的 test6.jsonl 可由本脚本重建，"
                    "raw 文件 sha256 已固定"}
        split_ids_out["lcb"] = [p["task_id"] for p in lcb_prompts]
        lcb_meta.update({
            "problems": len(lcb_prompts),
            "platform_count": dict(Counter(d["platform"] for d in lcb)),
            "difficulty_count": dict(Counter(d["difficulty"] for d in lcb)),
            "testtype_count": dict(Counter(d["meta"].get("func_name") and "functional" or "stdin" for d in lcb)),
            "date_range": [min(d["contest_date"] for d in lcb), max(d["contest_date"] for d in lcb)],
            "tests_total_cases": sum(x[0] for x in lcb_case_sizes),
            "tests_total_chars": sum(x[1] for x in lcb_case_sizes),
        })

    # ---- 落盘其它产物 ----
    with open(out / "exclusions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "split", "id", "kind", "stage", "reason", "detail"])
        w.writeheader()
        for e in sorted(exclusions, key=lambda x: (x["source"], x["split"], x["id"] if isinstance(x["id"], int) else 0,
                                                   x["stage"], x["reason"])):
            w.writerow(e)
    (out / "duplicate_families.json").write_text(
        json.dumps({"threshold": NEAR_DUP_THRESHOLD, "families": families}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    (out / "replay_report.json").write_text(
        json.dumps(replay_report, ensure_ascii=False, indent=2, default=lambda o: dict(o)) + "\n",
        encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(split_ids_out, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")

    # ---- 总清单 ----
    def dist_apps(ids, cand_map, keyfn):
        c = Counter(keyfn(cand_map[i]) for i in ids)
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    manifest = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "pipeline": "4.0 第一阶段（本地准备）",
        "static_report_ref": "static_report.json",
        "raw_manifest_ref": "raw_manifest.json",
        "inputs": {
            "apps": {"repo": "codeparrot/apps", "hf_revision": "21e74ddf8de1a21436da12e3e653065c5213e9d1",
                     "license": "MIT", "raw_manifest": "raw_manifest.json"},
            "livecodebench": lcb_meta,
            "mbpp": {"note": "历史题 119+42+257+128 保留旧结果，不参与本轮选型；仅用于跨库去重"},
        },
        "static_screening": {s: static_report["splits"][s]["steps"] for s in ("train", "test")},
        "replay": {"train": {"recorded": replay_report["train"]["total_recorded"],
                             "accepted": sum(1 for r in rep_train.values() if r["status"] == "accepted"),
                             "accepted_by_mode": dict(replay_report["train"]["accepted_by_mode"])},
                   "test": {"recorded": replay_report["test"]["total_recorded"],
                            "accepted": sum(1 for r in rep_test.values() if r["status"] == "accepted"),
                            "accepted_by_mode": dict(replay_report["test"]["accepted_by_mode"])}},
        "dedup": {"near_threshold": NEAR_DUP_THRESHOLD, "families": len(families),
                  "train_removed_cross_duplicate": len(train_removals)},
        "test_io_cap_chars": TEST_IO_CAP_CHARS,
        "split_seed": SPLIT_SEED,
        "splits": {
            "train": {"n": len(train_ids), "target": "800–1,200",
                      "platform": dist_apps(train_ids, cand_train, lambda c: "codewars.com")},
            "validation": {"n": len(validation), "target": "150–200",
                           "platform": dist_apps(validation, cand_train, lambda c: "codewars.com")},
            "reserve": {"n": len(reserve_ids), "note": "训练预备池（未冻结文件，可后续补采样）"},
            "test": {"n": len(test_ids), "target": "300–500",
                     "platform": dist_apps(test_ids, cand_test, lambda c: platform_of[c["apps_id"]])},
            "test_func": {"n": len(test_func_ids),
                          "note": "从 reserve 按题族整族锁定的函数题预留测试（未用于调参），与 test 400 分开报告",
                          "platform": {"codewars.com": len(test_func_ids)}},
            "lcb": {"n": len(lcb), "target": "100–200", "version": LCB_VERSION},
        },
        "files": file_info,
        "exclusions": {"total": len(exclusions),
                       "by_stage": dict(Counter(e["stage"] for e in exclusions)),
                       "by_reason": dict(Counter(e["reason"] for e in exclusions))},
        "tests_version": TESTS_VERSION,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")

    print(f"[finalize] train_acc={len(train_acc)} test_acc={len(test_acc)} "
          f"train_removed_cross_dup={len(train_removals)} test_pool={len(test_pool)}")
    print(f"[finalize] 划分：train={len(train_ids)} validation={len(validation)} "
          f"reserve={len(reserve_ids)} test={len(test_ids)} test_func={len(test_func_ids)} lcb={len(lcb)}")
    print(f"[finalize] 题族 {len(families)}，排除 {len(exclusions)} 条")
    for k, v in file_info.items():
        print(f"[finalize] {k}: {v['records']} 条 {v['bytes']} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
