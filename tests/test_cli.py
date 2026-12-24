"""CLI 骨架的离线测试（M1 验收）。

覆盖：
- `python -m budget --help` 正常退出并列出全部子命令；
- 不带子命令 / 未知子命令返回非零；
- 未实现的子命令返回退出码 3 并说明属于哪个里程碑；
- `--version` 输出版本号；
- pilot 的 --dry-run / --execute 必须二选一。
"""

import pytest

from budget.__main__ import EXIT_NOT_IMPLEMENTED, main

# 文档 03–09 节约定的全部子命令
PLANNED_COMMANDS = ["prepare", "simulate", "diagnose", "pilot", "judge", "train"]


def test_help_exits_zero_and_lists_all_commands(capsys):
    # argparse 的 --help 打印帮助后抛 SystemExit(0)
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    for name in PLANNED_COMMANDS:
        assert name in out


def test_no_subcommand_prints_help_and_returns_nonzero(capsys):
    # 不带子命令：打印帮助并用非零退出码提示用法不完整
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().out.lower()


def test_unknown_subcommand_exits_nonzero():
    with pytest.raises(SystemExit) as exc_info:
        main(["not-a-command"])
    assert exc_info.value.code == 2


def test_version_prints_version(capsys):
    from budget import __version__

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["pilot", "--tasks", "10", "--dry-run"],
        ["judge", "--run-id", "x", "--backend", "isolated"],
        ["train", "--arm", "E1", "--run-id", "smoke17"],
    ],
)
def test_planned_commands_are_stubs_with_exit_code_3(argv, capsys):
    # 参数契约成立（能解析），但处理函数是占位：返回 3 并在 stderr 说明里程碑
    assert main(argv) == EXIT_NOT_IMPLEMENTED
    assert "尚未实现" in capsys.readouterr().err


def test_prepare_rejects_unknown_dataset(capsys):
    # prepare 已实现：未知数据集应打印失败原因并返回 1（而不是抛栈或返回 0）
    assert main(["prepare", "--dataset", "humaneval"]) == 1
    assert "未知数据集" in capsys.readouterr().err


def test_simulate_rejects_invalid_blocks(tmp_path, capsys):
    # simulate 已实现：非法参数（blocks < 1）返回非零退出码并说明原因
    assert main(["simulate", "--seed", "1224", "--blocks", "0", "--out-root", str(tmp_path)]) == 1
    assert "失败" in capsys.readouterr().err


def test_diagnose_missing_run_returns_nonzero(tmp_path, capsys):
    # diagnose 已实现：运行目录不存在时返回非零退出码
    assert main(["diagnose", "--run-id", "no-such-run", "--out-root", str(tmp_path)]) == 1
    assert "找不到" in capsys.readouterr().err


def test_pilot_requires_a_mode():
    # --dry-run 与 --execute 必须二选一，缺了应被 argparse 拒绝（退出码 2）
    with pytest.raises(SystemExit) as exc_info:
        main(["pilot", "--tasks", "10"])
    assert exc_info.value.code == 2
