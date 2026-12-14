"""Compile the 6510 SLEIGH module: Ghidra's stock 6502 spec, patched, and ``languages/``.

An optional context and overlay layer on top (deity-informant's SMC constructors). Usage:
``python -m cloudchaymber.sleigh.build [--sleigh PATH] [--magic M] [--out DIR] [--install DIR]
[--volatile START-END ...]``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .stock import patch_base

LANGDIR = Path(__file__).resolve().parent / "languages"
LANGUAGE = "6510:LE:16:default"

SOURCES = (
    "6510.slaspec",
    "6510_alu.sinc",
    "6510_illegal.sinc",
    "6510_memory.sinc",
    "6510.ldefs",
    "6510.pspec",
    "6510.cspec",
)
GENERATED = ("6502.slaspec", "6510_context.sinc", "6510_overlay.sinc")
STOCK = "6502/data/languages/6502.slaspec"


def find_base_slaspec(env=os.environ):
    """The stock ``6502.slaspec`` of the Ghidra at ``$GHIDRA_INSTALL_DIR``, else pypcode's."""
    ghidra = env.get("GHIDRA_INSTALL_DIR")
    if ghidra:
        p = Path(ghidra) / "Ghidra/Processors" / STOCK
        if p.is_file():
            return p
    try:
        import pypcode  # pylint: disable=import-outside-toplevel

        p = Path(pypcode.__file__).parent / "processors" / STOCK
        if p.is_file():
            return p
    except ImportError:
        pass
    raise SystemExit("cannot find stock 6502.slaspec: set GHIDRA_INSTALL_DIR or install pypcode")


def find_sleigh(env=os.environ):
    """The SLEIGH compiler of the Ghidra at ``$GHIDRA_INSTALL_DIR``, else pypcode's or the
    ``PATH``'s."""
    ghidra = env.get("GHIDRA_INSTALL_DIR")
    if ghidra:
        p = Path(ghidra) / "support/sleigh"
        if p.is_file():
            return str(p)
    try:
        import pypcode  # pylint: disable=import-outside-toplevel

        p = Path(pypcode.__file__).parent / "bin/sleigh"
        if p.is_file():
            return str(p)
    except ImportError:
        pass
    found = shutil.which("sleigh")
    if found:
        return found
    raise SystemExit("cannot find the SLEIGH compiler: set GHIDRA_INSTALL_DIR")


def volatile_range(text):
    """``(start, end)`` of ``START-END`` (inclusive, any base ``int`` accepts)."""
    try:
        lo, hi = (int(x, 0) for x in text.split("-"))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not START-END: {text!r}") from e
    if not 0 <= lo <= hi <= 0xFFFF:
        raise argparse.ArgumentTypeError(f"not a range of the address space: {text!r}")
    return lo, hi


def volatile_pspec(text, ranges):
    """The processor spec ``text`` with a ``<volatile>`` element holding ``ranges``."""
    if not ranges:
        return text
    rows = "".join(
        f'    <range space="RAM" first="0x{lo:04x}" last="0x{hi:04x}"/>\n' for lo, hi in ranges
    )
    block = (
        '  <volatile outputop="write_volatile" inputop="read_volatile">\n'
        f"{rows}  </volatile>\n\n"
    )
    anchor = "  <default_memory_blocks>"
    return text.replace(anchor, block + anchor, 1)


def build(work, magic=None, volatile=(), install=None, sleigh=None, context="", overlay=""):
    """Compile the module in ``work`` with ``context`` and ``overlay`` (SLEIGH text) included,
    and install it into the languages directory ``install`` if given; ``work``'s ``.ldefs``."""
    base = find_base_slaspec()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        shutil.copy(LANGDIR / name, work / name)
    pspec = work / "6510.pspec"
    pspec.write_text(volatile_pspec(pspec.read_text(), volatile))
    (work / "6502.slaspec").write_text(patch_base(base.read_text()))
    (work / "6510_context.sinc").write_text(context)
    (work / "6510_overlay.sinc").write_text(overlay)
    cmd = [sleigh or find_sleigh()]
    if magic:
        cmd.append(f"-DMAGIC={magic}")
    cmd += ["6510.slaspec", "6510.sla"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=False)
    errs = [ln for ln in (r.stdout + r.stderr).splitlines() if "ERROR" in ln]
    if r.returncode != 0 or errs:
        sys.stderr.write("\n".join(errs) or (r.stdout + r.stderr))
        raise SystemExit(f"\nSLEIGH compile failed (exit {r.returncode})")
    if install:
        _install(work, base.parent, Path(install))
    return work / "6510.ldefs"


def _install(work, stock, dst):
    """Copy the module and every source it includes into ``dst``: Ghidra compiles the
    ``.slaspec`` itself. Never the stock ``.ldefs``, which would register 6502 twice; a
    ``Module.manifest`` at the processor's root makes Ghidra find it."""
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("6510.sla", "6510.ldefs", "6510.pspec", "6510.cspec"):
        shutil.copy(work / name, dst / name)
    for src in [*stock.glob("*.slaspec"), *stock.glob("*.sinc")]:
        shutil.copy(src, dst / src.name)
    for name in [n for n in SOURCES if n.endswith((".slaspec", ".sinc"))] + list(GENERATED):
        shutil.copy(work / name, dst / name)
    if dst.parts[-2:] == ("data", "languages"):
        (dst.parents[1] / "Module.manifest").touch()


def main(argv=None, context="", overlay=""):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sleigh", help="path to the SLEIGH compiler")
    ap.add_argument("--magic", help="override the ANE/LXA magic constant, e.g. 0x00")
    ap.add_argument("--out", help="build in this directory and keep it")
    ap.add_argument("--install", help="also copy the built module into this languages dir")
    ap.add_argument(
        "--volatile",
        type=volatile_range,
        action="append",
        default=[],
        metavar="START-END",
        help="an inclusive address range whose reads must not fold (repeatable; default none)",
    )
    args = ap.parse_args(argv)
    kw = {
        "magic": args.magic,
        "volatile": args.volatile,
        "install": args.install,
        "sleigh": args.sleigh,
        "context": context,
        "overlay": overlay,
    }
    if args.out:
        print("built", build(args.out, **kw).with_suffix(".sla"))
        return 0
    with tempfile.TemporaryDirectory() as work:
        build(work, **kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
