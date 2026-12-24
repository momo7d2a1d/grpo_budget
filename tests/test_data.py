"""数据准备（M2）的离线测试。

分两层：
- 合成小数据：验证划分、签名提取、查重排除、打乱等规则本身；
- 仓库自带产物：验证 data/ 下的输出与 manifest 的字段白名单、计数、可复现性。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from budget.data import (
    DATA_DIR,
    EXPECTED_COUNTS,
    PROMPT_FIELDS,
    RAW_PATH,
    TEST_FIELDS,
    DataError,
    LeakError,
    build_dataset,
    extract_signature,
    find_duplicate_families,
    plan_dataset,
    split_for_task_id,
    validate_prompt_record,
)


def make_row(
    task_id: int,
    prompt: str | None = None,
    code: str | None = None,
    tests: list[str] | None = None,
    imports: list[str] | None = None,
) -> dict:
    """造一行最小可用的 raw 数据（默认能提取出唯一入口 f_<task_id>）。"""
    return {
        "source_file": "synthetic",
        "task_id": task_id,
        "prompt": prompt if prompt is not None else f"Write a function for task {task_id}.",
        "code": code if code is not None else f"def f_{task_id}(x):\n    return x",
        "test_imports": imports if imports is not None else [],
        "test_list": tests if tests is not None else [f"assert f_{task_id}(1) == 1"],
    }


# ---------------------------------------------------------------------------
# 划分
# ---------------------------------------------------------------------------


def test_split_for_task_id_boundaries():
    assert split_for_task_id(1) == "prompt"
    assert split_for_task_id(10) == "prompt"
    assert split_for_task_id(11) == "test"
    assert split_for_task_id(510) == "test"
    assert split_for_task_id(511) == "validation"
    assert split_for_task_id(600) == "validation"
    assert split_for_task_id(601) == "train"
    assert split_for_task_id(974) == "train"
    # 区间之外：不猜测，返回 None，让上层报错
    assert split_for_task_id(0) is None
    assert split_for_task_id(975) is None


# ---------------------------------------------------------------------------
# 字段白名单（数据隔离）
# ---------------------------------------------------------------------------


def test_validate_prompt_record_accepts_valid_record():
    validate_prompt_record({"task_id": 1, "prompt": "p", "signature": "def f(x):"})


def test_validate_prompt_record_rejects_reference_code_field():
    # 数据隔离：向题面记录插入参考代码 / 测试字段必须被拒绝
    valid = {"task_id": 1, "prompt": "p", "signature": "def f(x):"}
    with pytest.raises(LeakError, match="code"):
        validate_prompt_record(dict(valid, code="def f(x):\n    return x"))
    with pytest.raises(LeakError, match="test_list"):
        validate_prompt_record(dict(valid, test_list=["assert f(1) == 1"]))
    with pytest.raises(LeakError):
        validate_prompt_record({"task_id": 1, "prompt": "p"})  # 缺 signature 也拒绝


# ---------------------------------------------------------------------------
# 签名提取
# ---------------------------------------------------------------------------


def test_extract_signature_doc_example():
    # 文档 05 节自建样例：最后一个非负元素的下标
    code = (
        "def last_nonnegative(xs):\n"
        "    ans = -1\n"
        "    for i, x in enumerate(xs):\n"
        "        if x >= 0:\n"
        "            ans = i\n"
        "    return ans\n"
    )
    tests = [
        "assert last_nonnegative([]) == -1",
        "assert last_nonnegative([-2, -1]) == -1",
        "assert last_nonnegative([0, -1]) == 0",
        "assert last_nonnegative([3, -2, 0]) == 2",
    ]
    assert extract_signature(code, tests, []) == ("def last_nonnegative(xs):", None)


def test_extract_signature_keeps_defaults_and_imports():
    code = "def add(a, b=2):\n    return a + b\n"
    sig, reason = extract_signature(code, ["assert add(1) == 3"], ["import math"])
    assert (sig, reason) == ("def add(a, b=2):", None)


@pytest.mark.parametrize(
    "code, tests, imports, expected_reason",
    [
        ("def f(:\n    pass", ["assert f(1) == 1"], [], "code_syntax_error"),
        ("x = 1\n", ["assert f(1) == 1"], [], "no_function"),
        ("def f(x):\n    return x", [], [], "empty_tests"),
        ("def f(x):\n    return x", ["f(1) == 1"], [], "no_assert"),
        (
            "def f(x):\n    return x\ndef g(x):\n    return x",
            ["assert f(1) == 1 and g(1) == 1"],
            [],
            "multi_entry",
        ),
        ("def f(x):\n    return x", ["assert other(1) == 1"], [], "no_unique_entry"),
        ("def f(x):\n    return x", ["assert f(1) == 1"], ["import no_such_module_xyz"], "missing_dependency"),
        ("def f(x):\n    return x", ["assert f(1) == 1"], ["from . import thing"], "bad_test_import"),
        ("def f(x):\n    return x", ["assert f(1) == 1", "assert f("], [], "test_syntax_error"),
    ],
)
def test_extract_signature_review_reasons(code, tests, imports, expected_reason):
    sig, reason = extract_signature(code, tests, imports)
    assert sig is None
    assert reason == expected_reason


# ---------------------------------------------------------------------------
# 查重、排除与打乱（plan_dataset 纯函数）
# ---------------------------------------------------------------------------


def test_plan_dataset_cross_split_duplicates_follow_priority():
    rows = [
        # 题面相同、跨 test/validation：11 在 test，513 在 validation
        make_row(11, prompt="Write a function to sort sublists of strings.",
                 code="def g11(x):\n    return x", tests=["assert g11(1) == 1"]),
        make_row(513, prompt="Write a function to sort sublists of strings.",
                 code="def g513(y):\n    return y", tests=["assert g513(1) == 1"]),
        # 参考解 AST 相同、跨 validation/train：512 在 validation，601 在 train
        make_row(512, prompt="swap first last item in list",
                 code="def swap(a):\n    return a", tests=["assert swap(1) == 1"]),
        make_row(601, prompt="swap first and last element of list",
                 code="def swap(a):\n    return a", tests=["assert swap(1) == 1"]),
        # 正常题
        make_row(12), make_row(514), make_row(602),
    ]
    plan = plan_dataset(rows, seed=1224)

    excl = {e["task_id"]: e for e in plan["exclusions"]}
    # 跨集合重复：保留 test、validation，排除对应副本，并留下可追踪记录
    assert excl[513]["split"] == "validation"
    assert excl[513]["reason"] == "cross_split_duplicate"
    assert excl[513]["detail"] == "duplicate_of=test:11"
    assert excl[601]["split"] == "train"
    assert excl[601]["reason"] == "cross_split_duplicate"
    assert excl[601]["detail"] == "duplicate_of=validation:512"
    assert set(excl) == {513, 601}

    final = plan["final"]
    assert [r["task_id"] for r in final["test"]] == [11, 12]
    assert [r["task_id"] for r in final["validation"]] == [512, 514]
    assert [r["task_id"] for r in final["train"]] == [602]

    fams = {tuple(f["task_ids"]): f["signals"] for f in plan["families"]}
    assert fams[(11, 513)] == ["prompt"]
    assert fams[(512, 601)] == ["code_ast"]


def test_plan_dataset_reviews_are_excluded_and_traceable():
    rows = [
        # 多入口：alpha 和 beta 都被每条测试调用 → multi_entry
        make_row(13, code="def alpha(x):\n    return x\ndef beta(x):\n    return x",
                 tests=["assert alpha(1) == 1 and beta(1) == 1"]),
        # 缺失断言：测试里没有 assert → no_assert
        make_row(14, tests=["f_14(1) == 1"]),
        make_row(15),
        make_row(511),
    ]
    plan = plan_dataset(rows, seed=1224)

    review = {(r["kind"], r.get("task_id")): r for r in plan["review"]}
    assert review[("needs_review", 13)]["reason"] == "multi_entry"
    assert review[("needs_review", 14)]["reason"] == "no_assert"

    excl = {e["task_id"]: e for e in plan["exclusions"]}
    assert excl[13]["reason"] == "needs_review:multi_entry"
    assert excl[14]["reason"] == "needs_review:no_assert"

    # 待审题不进入可用集合
    assert [r["task_id"] for r in plan["final"]["test"]] == [15]
    assert [r["task_id"] for r in plan["final"]["validation"]] == [511]


def test_plan_dataset_within_split_duplicate_and_near_duplicate_go_to_review_only():
    rows = [
        # 同集合重复（都在 train）：只进复核清单，不排除
        make_row(601, prompt="Write a function to add two numbers."),
        make_row(602, prompt="Write a function to add two numbers."),
        # 近似题（token Jaccard >= 0.85，但不完全相同）：只进复核清单
        make_row(603, prompt="Write a function to find the maximum value in a list of numbers."),
        make_row(604, prompt="Write a function to find the maximum value in the given list of numbers."),
        make_row(11),
        make_row(511),
    ]
    plan = plan_dataset(rows, seed=1224)
    kinds = [r["kind"] for r in plan["review"]]
    assert "within_split_duplicate" in kinds
    assert "near_duplicate_prompt" in kinds

    wsd = next(r for r in plan["review"] if r["kind"] == "within_split_duplicate")
    assert wsd["task_ids"] == [601, 602]
    near = next(r for r in plan["review"] if r["kind"] == "near_duplicate_prompt")
    assert near["task_ids"] == [603, 604]
    assert near["similarity"] >= 0.85
    assert near["cross_split"] is False

    # 复核不等于排除：两对题都留在 train
    assert sorted(r["task_id"] for r in plan["final"]["train"]) == [601, 602, 603, 604]
    assert plan["exclusions"] == []


def test_plan_dataset_example_split_is_excluded():
    rows = [make_row(2), make_row(11), make_row(511), make_row(601)]
    plan = plan_dataset(rows, seed=1224)
    excl = {e["task_id"]: e for e in plan["exclusions"]}
    assert excl[2]["reason"] == "example_split"
    assert excl[2]["split"] == "prompt"
    assert set(excl) == {2}
    assert [r["task_id"] for r in plan["final"]["test"]] == [11]


def test_plan_dataset_rejects_bad_ids():
    with pytest.raises(DataError, match="重复"):
        plan_dataset([make_row(11), make_row(11)])
    with pytest.raises(DataError, match="区间"):
        plan_dataset([make_row(5000)])


def test_train_shuffle_is_seeded_and_real():
    rows = [make_row(600 + i) for i in range(1, 21)] + [make_row(511), make_row(11)]
    p1 = plan_dataset(rows, seed=1224)
    p2 = plan_dataset(rows, seed=1224)
    ids1 = [r["task_id"] for r in p1["final"]["train"]]
    ids2 = [r["task_id"] for r in p2["final"]["train"]]
    assert ids1 == ids2  # 同种子可复现
    assert sorted(ids1) == list(range(601, 621))  # 是排乱的，不丢不重
    p3 = plan_dataset(rows, seed=1225)
    ids3 = [r["task_id"] for r in p3["final"]["train"]]
    assert ids1 != ids3  # 换种子顺序不同


# ---------------------------------------------------------------------------
# 仓库自带产物（先运行 python -m budget prepare 生成）
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_shipped_manifest_counts_and_whitelist():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["raw_counts"] == EXPECTED_COUNTS
    # 排除：7 条示例 + 2 条跨集合重复（569 validation / 625 train）
    assert manifest["final_counts"] == {"train": 119, "validation": 42, "test": 257}
    assert manifest["excluded_count"] == 9
    assert manifest["shuffle_seed"] == 1224

    for split in ("train", "validation", "test"):
        prompts = _read_jsonl(DATA_DIR / "prompts" / f"{split}.jsonl")
        tests = _read_jsonl(DATA_DIR / "tests" / f"{split}.jsonl")
        assert len(prompts) == manifest["final_counts"][split]
        # 题面与判题按题号一一对齐（train 同序，即打乱后的顺序）
        assert [p["task_id"] for p in prompts] == [t["task_id"] for t in tests]
        for p in prompts:
            assert set(p) == PROMPT_FIELDS  # 白名单：多一个字段都不行
            assert p["signature"].startswith("def ")
            assert "code" not in p and "test_list" not in p
        for t in tests:
            assert set(t) == TEST_FIELDS
            assert t["tests_version"].startswith("mbpp-sanitized@")

    train_ids = [p["task_id"] for p in _read_jsonl(DATA_DIR / "prompts" / "train.jsonl")]
    assert manifest["pipeline_check_ids"] == train_ids[:10]
    assert manifest["diagnostic_ids"] == train_ids[:100]


def test_shipped_exclusions_are_traceable_and_final_sets_have_no_cross_split_dupes():
    with (DATA_DIR / "exclusions.csv").open(encoding="utf-8", newline="") as f:
        ex_rows = list(csv.DictReader(f))
    assert len(ex_rows) == 9
    by_id = {int(r["task_id"]): r for r in ex_rows}

    # 跨集合重复的可追踪记录
    assert by_id[569]["reason"] == "cross_split_duplicate"
    assert by_id[569]["split"] == "validation"
    assert by_id[569]["detail"] == "duplicate_of=test:104"
    assert by_id[625]["reason"] == "cross_split_duplicate"
    assert by_id[625]["split"] == "train"
    assert by_id[625]["detail"] == "duplicate_of=validation:591"
    # 7 条示例题
    example_ids = sorted(int(r["task_id"]) for r in ex_rows if r["reason"] == "example_split")
    assert len(example_ids) == 7

    # 最终三组之间没有跨集合重复族，且与排除列表不相交
    final_rows: list[dict] = []
    split_of: dict[int, str] = {}
    final_ids: set[int] = set()
    for split in ("test", "validation", "train"):
        prompts = {p["task_id"]: p for p in _read_jsonl(DATA_DIR / "prompts" / f"{split}.jsonl")}
        tests = {t["task_id"]: t for t in _read_jsonl(DATA_DIR / "tests" / f"{split}.jsonl")}
        for tid, p in prompts.items():
            final_rows.append({"task_id": tid, "prompt": p["prompt"], "code": tests[tid]["code"]})
            split_of[tid] = split
            final_ids.add(tid)
    assert not (set(by_id) & final_ids)
    for fam in find_duplicate_families(final_rows):
        assert len({split_of[t] for t in fam["task_ids"]}) == 1


def test_build_dataset_is_reproducible(tmp_path):
    committed = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    rebuilt = build_dataset(RAW_PATH, tmp_path, seed=1224)
    assert rebuilt == committed
    for rel in committed["files"]:
        assert (tmp_path / rel).read_bytes() == (DATA_DIR / rel).read_bytes()


def test_build_dataset_rejects_count_mismatch(tmp_path):
    raw = {
        "dataset": "google-research-datasets/mbpp",
        "config": "sanitized",
        "revision": "0" * 40,
        "n_rows": 4,
        "rows": [make_row(2), make_row(11), make_row(511), make_row(601)],
    }
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DataError, match="条数与预期不符"):
        build_dataset(raw_path, tmp_path / "out")
