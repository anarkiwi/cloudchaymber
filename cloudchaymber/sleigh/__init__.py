"""The 6510 SLEIGH module for Ghidra and pypcode: Ghidra's stock 6502 spec patched into the NMOS
6510 (:mod:`.stock`) with every undocumented opcode (``languages/``), built by :mod:`.build`."""

from .build import LANGDIR, LANGUAGE, build, main

__all__ = ["LANGDIR", "LANGUAGE", "build", "main"]
