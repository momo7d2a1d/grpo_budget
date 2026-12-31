"""准备 E8 外部题集：MBPP full 中与现有 train/validation/test 去重、参考解可判题、固定抽样。

只用于最终外部评测；已用过的 257 题不参与抽样与选择。默认用本机 Docker 隔离判题器
重验参考解。产物：data/prompts/external.jsonl、data/tests/external.jsonl、
data/external_manifest.json。

用法：python scripts/prepare_external_e8.py --out-dir data
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from budget.data import (  # noqa: E402
    NEAR_DUP_JACCARD,
    _normalize_prompt,
    extract_signature,
    find_duplicate_families,
    find_near_duplicate_pairs,
    validate_prompt_record,
    validate_test_record,
)

DATASET = "google-research-datasets/mbpp"
REVISION = "de3ae995c4a2b8144724c6e0292e0b510e478765"
CONFIG = "full"
BASE = f"https://modelscope.cn/api/v1/datasets/{DATASET}/repo"
TESTS_VERSION = f"mbpp-full-external@{REVISION}"


def _get(url: str, tries: int = 5, timeout: int = 120) -> bytes:
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "grpo-budget-ext/1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last = exc
            print(f"retry {i + 1}/{tries}: {type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"下载失败：{url}：{last}")


def download_full(work_dir: Path) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    work_dir.mkdir(parents=True, exist_ok=True)
    tree = json.loads(_get(f"{BASE}/tree?Revision={REVISION}&Root={CONFIG}"))
    files = [f for f in tree.get("Data", {}).get("Files", []) if f.get("Type") == "blob"]
    if not files:
        raise RuntimeError("ModelScope 未返回 MBPP full 文件")
    rows: list[dict] = []
    meta: dict[str, dict] = {}
    for f in sorted(files, key=lambda x: x["Path"]):
        path = f["Path"]
        data = _get(f"{BASE}?Revision={REVISION}&FilePath={urllib.parse.quote(path)}")
        sha = hashlib.sha256(data).hexdigest()
        if f.get("Sha256") and sha != f["Sha256"]:
            raise RuntimeError(f"{path} sha256 校验失败")
        dest = work_dir / Path(path).name
        dest.write_bytes(data)
        meta[path] = {"sha256": sha, "size": len(data)}
        rows.extend(pq.read_table(dest).to_pylist())
    rows.sort(key=lambda r: int(r["task_id"]))
    return rows, meta


def load_existing(data_dir: Path):
    existing = []
    split_of: dict[int, str] = {}
    for split in ("train", "validation", "test"):
        prompts = [json.loads(l) for l in (data_dir / "prompts" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        tests = {int(r["task_id"]): r for r in [json.loads(l) for l in (data_dir / "tests" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
        for p in prompts:
            tid = int(p["task_id"])
            existing.append({"task_id": tid, "prompt": p["prompt"], "code": tests[tid]["code"]})
            split_of[tid] = split
    with (data_dir / "exclusions.csv").open(encoding="utf-8", newline="") as f:
        excl = {int(r["task_id"]) for r in csv.DictReader(f)}
    return existing, split_of, excl


def build_candidates(rows: list[dict], existing: list[dict], split_of: dict[int, str], excl: set[int]):
    full_by = {int(r["task_id"]): r for r in rows}
    blocked = set(split_of) | set(excl)
    allrows = existing + [{"task_id": tid, "prompt": r["text"], "code": r["code"]}
                          for tid, r in sorted(full_by.items()) if tid not in blocked]
    keep = {tid for tid in full_by if tid not in blocked}
    removed: dict[int, str] = {}

    def drop(tid: int, reason: str) -> None:
        if tid in keep:
            keep.discard(tid)
            removed[tid] = reason

    for fam in find_duplicate_families(allrows):
        ids = fam["task_ids"]
        ext = [t for t in ids if t in keep]
        if not ext:
            continue
        if len(ext) < len(ids):
            for t in ext:
                drop(t, "duplicate_of_existing:" + ",".join(str(x) for x in ids if x != t))
        else:
            for t in sorted(ext)[1:]:
                drop(t, "duplicate_within_external:" + str(sorted(ext)[0]))
    for pair in find_near_duplicate_pairs(allrows, set(), threshold=NEAR_DUP_JACCARD):
        a, b = pair["task_ids"]
        if a in split_of and b in keep:
            drop(b, f"near_duplicate_of_{split_of[a]}:{a}:{pair['similarity']}")
        if b in split_of and a in keep:
            drop(a, f"near_duplicate_of_{split_of[b]}:{b}:{pair['similarity']}")
    for tid in list(keep):
        if (full_by[tid].get("test_setup_code") or "").strip():
            drop(tid, "has_test_setup_code")
    recs = []
    for tid in sorted(keep):
        r = full_by[tid]
        sig, reason = extract_signature(r["code"], r["test_list"], [])
        if sig is None:
            drop(tid, f"signature:{reason}")
            continue
        prompt_rec = {"task_id": tid, "prompt": r["text"], "signature": sig}
        test_rec = {"task_id": tid, "code": r["code"], "test_imports": [], "test_list": list(r["test_list"]),
                    "tests_version": TESTS_VERSION}
        validate_prompt_record(prompt_rec)
        validate_test_record(test_rec)
        recs.append({"prompt": prompt_rec, "test": test_rec})
    return recs, removed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--source-data-dir", default=str(ROOT / "data"),
                    help="读取现有 train/validation/test 与 exclusions 的目录")
    ap.add_argument("--rows-json", default=None, help="已下载的 full rows.json（跳过下载）")
    ap.add_argument("--download-dir", default=None)
    ap.add_argument("--sample", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--skip-reference-validation", action="store_true",
                    help="仅本地调试；正式构建必须跑 Docker 参考解验证")
    args = ap.parse_args()
    data_dir = Path(args.out_dir)
    if args.rows_json:
        rows = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))
        source_files = {}
    elif args.download_dir:
        rows, source_files = download_full(Path(args.download_dir))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            rows, source_files = download_full(Path(tmp))
    existing, split_of, excl = load_existing(Path(args.source_data_dir))
    recs, removed = build_candidates(rows, existing, split_of, excl)
    print("候选（去重后）：", len(recs), "排除：", len(removed), flush=True)
    failed: list[dict] = []
    if args.skip_reference_validation:
        kept = recs
    else:
        from budget.judge import IsolatedJudge

        judge = IsolatedJudge()
        kept = []
        t0 = time.time()
        for i, item in enumerate(recs):
            tr = item["test"]
            res = judge.judge(tr["code"], tr["test_imports"], tr["test_list"])
            if res.status == "passed":
                kept.append(item)
            else:
                failed.append({"task_id": tr["task_id"], "status": res.status,
                               "error_code": res.error_code, "detail": res.detail})
            if (i + 1) % 50 == 0:
                print(f"参考解验证 {i + 1}/{len(recs)} 通过={len(kept)} 失败={len(failed)} 用时={time.time() - t0:.1f}s", flush=True)
    print("参考解验证通过：", len(kept), "失败：", len(failed), flush=True)
    ids = [x["test"]["task_id"] for x in kept]
    if len(ids) < args.sample:
        raise SystemExit(f"可用外部题 {len(ids)} 少于抽样数 {args.sample}")
    rng = random.Random(args.seed)
    sample_ids = sorted(rng.sample(ids, args.sample))
    sampled = [x for x in kept if x["test"]["task_id"] in set(sample_ids)]
    (data_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (data_dir / "tests").mkdir(parents=True, exist_ok=True)
    p_path = data_dir / "prompts" / "external.jsonl"
    t_path = data_dir / "tests" / "external.jsonl"
    p_path.write_text("\n".join(json.dumps(x["prompt"], ensure_ascii=False) for x in sampled) + "\n", encoding="utf-8")
    t_path.write_text("\n".join(json.dumps(x["test"], ensure_ascii=False) for x in sampled) + "\n", encoding="utf-8")
    manifest = {
        "format": "grpo_budget.data.external/1",
        "source": DATASET,
        "config": CONFIG,
        "revision": REVISION,
        "source_url": f"https://modelscope.cn/datasets/{DATASET}",
        "license": "CC BY 4.0",
        "attribution": "MBPP: Mostly Basic Python Problems (Austin et al., 2021), Google Research. "
                       "https://github.com/google-research/google-research/tree/master/mbpp",
        "source_files": source_files,
        "full_rows": len(rows),
        "existing_split_rows": len(split_of),
        "existing_exclusions": sorted(excl),
        "after_dedup_candidates": len(recs),
        "reference_valid": len(kept),
        "reference_validation_failed": len(failed),
        "reference_validation_failed_detail": failed,
        "sample_size": len(sampled),
        "sample_seed": args.seed,
        "sample_task_ids": sample_ids,
        "files": {
            "prompts/external.jsonl": {"count": len(sampled), "sha256": hashlib.sha256(p_path.read_bytes()).hexdigest()},
            "tests/external.jsonl": {"count": len(sampled), "sha256": hashlib.sha256(t_path.read_bytes()).hexdigest()},
        },
    }
    (data_dir / "external_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("已写外部题集：", len(sampled), "题；抽样种子", args.seed, flush=True)


if __name__ == "__main__":
    main()
