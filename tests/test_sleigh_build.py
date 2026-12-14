"""``cloudchaymber.sleigh``: the stock spec's patches, the build, its install and its options."""

import argparse
import importlib
import re

import pytest

from cloudchaymber.sleigh import LANGDIR, LANGUAGE, build, main
from cloudchaymber.sleigh.stock import patch_base

pypcode = pytest.importorskip("pypcode")
build_mod = importlib.import_module("cloudchaymber.sleigh.build")

CONTEXT = "define register offset=0x40 size=4 [ contextreg ];\n" + (
    "define context contextreg\n  smc_imm = (0,0) noflow\n;\n"
)


def _context(ldefs):
    arch = pypcode.Arch("6510", str(ldefs))
    (lang,) = [lang for lang in arch.languages if lang.id == LANGUAGE]
    return pypcode.Context(lang)


def _ops(ctx, code):
    out = ctx.translate(bytes(code), 0x1000, max_instructions=1)
    return [pypcode.PcodePrettyPrinter.fmt_op(op) for op in out.ops]


def test_the_patched_spec_wraps_the_stack_and_pushes_brk_s_return(tmp_path):
    """BRK pushes PC+2 byte by byte and re-pins SH, and reads the vector through a local."""
    text = (build(tmp_path).parent / "6502.slaspec").read_text()
    brk = text[text.index("\n:BRK") : text.index("\n}", text.index("\n:BRK"))]
    assert "inst_next + 1" in brk and "push8(hi:1)" in brk and "goto [target]" in brk
    ops = "\n".join(_ops(_context(tmp_path / "6510.ldefs"), [0x00]))
    assert "= 0x1001 + 0x1\n" in ops
    assert ops.count("SH = 0x1") >= 3


def test_install_brings_every_included_source_along(tmp_path):
    """Ghidra compiles the installed ``.slaspec`` itself, so each ``@include`` must be there."""
    dst = tmp_path / "Processors" / "6510" / "data" / "languages"
    assert main(["--install", str(dst)], context=CONTEXT) == 0
    sources = [*dst.glob("*.slaspec"), *dst.glob("*.sinc")]
    included = {n for f in sources for n in re.findall(r'@include "([^"]+)"', f.read_text())}
    assert {"6510_alu.sinc", "6510_memory.sinc", "6510_context.sinc"} <= included
    assert all((dst / name).is_file() for name in included)
    assert (dst / "6510_context.sinc").read_text() == CONTEXT
    assert not (dst / "6502.ldefs").exists()
    assert (dst.parents[1] / "Module.manifest").is_file()


def test_magic_overrides_ane_s_constant(tmp_path):
    default = _ops(_context(build(tmp_path / "a")), [0x8B, 0x0F])
    zero = _ops(_context(build(tmp_path / "b", magic="0x00")), [0x8B, 0x0F])
    assert any("0xee" in op for op in default)
    assert not any("0xee" in op for op in zero)


def test_out_keeps_the_work_directory(tmp_path, capsys):
    assert main(["--out", str(tmp_path / "w"), "--volatile", "0xD000-0xD3FF"]) == 0
    assert (tmp_path / "w" / "6510.sla").is_file()
    assert 'first="0xd000" last="0xd3ff"' in (tmp_path / "w" / "6510.pspec").read_text()
    assert "6510.sla" in capsys.readouterr().out


def test_a_failed_compile_exits(tmp_path):
    with pytest.raises(SystemExit, match="SLEIGH compile failed"):
        build(tmp_path, overlay="this is not SLEIGH\n")
    with pytest.raises(SystemExit, match="SLEIGH compile failed"):
        build(tmp_path, sleigh="false")


@pytest.mark.parametrize(
    "text,want",
    [("0x10-0x20", (0x10, 0x20)), ("53248-53248", (0xD000, 0xD000))],
)
def test_volatile_range(text, want):
    assert build_mod.volatile_range(text) == want


@pytest.mark.parametrize("text", ["0x10", "x-y", "0x20-0x10", "0-0x10000"])
def test_volatile_range_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        build_mod.volatile_range(text)


def test_volatile_pspec_leaves_no_ranges_alone():
    text = (LANGDIR / "6510.pspec").read_text()
    assert build_mod.volatile_pspec(text, []) == text


def test_a_ghidra_install_is_preferred(tmp_path):
    stock = tmp_path / "Ghidra/Processors" / build_mod.STOCK
    stock.parent.mkdir(parents=True)
    stock.write_text("")
    compiler = tmp_path / "support/sleigh"
    compiler.parent.mkdir()
    compiler.write_text("")
    env = {"GHIDRA_INSTALL_DIR": str(tmp_path)}
    assert build_mod.find_base_slaspec(env) == stock
    assert build_mod.find_sleigh(env) == str(compiler)


def test_without_pypcode_or_ghidra_nothing_is_found(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "pypcode", None)
    monkeypatch.setattr(build_mod.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="6502.slaspec"):
        build_mod.find_base_slaspec({})
    with pytest.raises(SystemExit, match="SLEIGH compiler"):
        build_mod.find_sleigh({})
    monkeypatch.setattr(build_mod.shutil, "which", lambda name: "/usr/bin/sleigh")
    assert build_mod.find_sleigh({}) == "/usr/bin/sleigh"


@pytest.mark.parametrize(
    "drop",
    ["macro subtraction_flags1", ":BRK", "OP1: (imm8,X)", ":SBC OP1", "0b10000000 ) != 0;"],
)
def test_a_drifted_stock_spec_is_refused(drop):
    stock = build_mod.find_base_slaspec().read_text()
    assert patch_base(stock)
    with pytest.raises(ValueError, match="stock spec"):
        patch_base(stock.replace(drop, "drifted"))
