"""Test programs assembled by :mod:`jennings.dasm`: a label takes a colon, statements may start
in any column."""

from __future__ import annotations

from jennings import dasm
from jennings.assembler import encoding

from cloudchaymber import isa

#: ``(mnemonic, mode)`` to opcode, documented opcodes before undocumented duplicates.
OPCODE = encoding([isa.OPCODES[op] for op in range(256)])


def listing(src, org=0x1000):
    """``(image, starts, labels)``: ``src`` assembled at ``org`` into a 64K ``bytearray`` and
    the addresses of its instructions."""
    program = dasm.assemble(" " + src.replace("\n", "\n "), origin=org)
    image = bytearray(0x10000)
    image[program.origin : program.origin + len(program.code)] = program.code
    return image, list(program.instructions), program.labels


def assemble(src, org=0x1000):
    """``(image, labels)`` of :func:`listing`."""
    image, _, labels = listing(src, org)
    return image, labels
