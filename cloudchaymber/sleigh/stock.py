"""Ghidra's stock 6502 SLEIGH spec patched into the NMOS 6510: the stack held in page 1, return
addresses, zero-page and ``JMP (ind)`` pointers that wrap within their page, the borrow, the
pushed B bit and NMOS ADC/SBC. Each patch raises where the stock text no longer matches."""

from __future__ import annotations

#: The sources the patched spec includes right after its registers.
INCLUDES = ("6510_context.sinc", "6510_memory.sinc")

BORROW = "(result & complement_register)) & 0b10000000 ) %s 0;"
#: ``(head, old, new)``: a replacement inside one constructor's or macro's body.
PATCHES = (
    # SBC leaves C the borrow, the 6510's complement (ghidra#3189); ISC and SBX share it.
    ("macro subtraction_flags1", BORROW % "!=", BORROW % "=="),
)

_FLAGS = "NVDIZC"
_BITS = {"N": 7, "V": 6, "B": 4, "D": 3, "I": 2, "Z": 1, "C": 0}
_PULL_RETURN = (
    "\tlocal lo:1 = 0;\n\tlocal hi:1 = 0;\n\tpull8(lo);\n\tpull8(hi);\n"
    "\tlocal ret:2 = (zext(hi) << 8) | zext(lo);\n"
)


def _push_return(expr):
    return "\tlocal ret:2 = %s;\n\tlocal hi:2 = ret >> 8;\n\tpush8(hi:1);\n\tpush8(ret:1);\n" % expr


#: ``(head, body)``: a constructor's or macro's whole body.
BODIES = (
    (
        "macro popSR",
        "\tlocal ccr:1 = 0;\n\tpull8(ccr);\n"
        + "".join("\t%s = ccr[%d,1];\n" % (f, _BITS[f]) for f in "NVBDIZC"),
    ),
    (
        "macro pushSR",
        "\tlocal ccr:1 = 0x30;\n"
        + "".join("\tccr[%d,1] = %s;\n" % (_BITS[f], f) for f in _FLAGS)
        + "\tpush8(ccr);\n",
    ),
    (":PHA", "\tpush8(A);\n"),
    (":PLA", "\tpull8(A);\n\tresultFlags(A);\n"),
    (":JSR", _push_return("inst_next - 1") + "\tcall ADDR16;\n"),
    (":RTS", _PULL_RETURN + "\tret = ret + 1;\n\treturn [ret];\n"),
    (":RTI", "\tpopSR();\n" + _PULL_RETURN + "\treturn [ret];\n"),
    (
        ":BRK",
        _push_return("inst_next + 1")
        + "\tB = 1;\n\tpushSR();\n\tI = 1;\n\tlocal vector:2 = 0xFFFE;\n"
        + "\tlocal target:2 = *:2 vector;\n\tgoto [target];\n",
    ),
    (":ADC OP1", "\tillegalAdcNmos(OP1);\n"),
    (":SBC OP1", "\tillegalSbcNmos(OP1);\n"),
)

#: ``(head, body)``: a one-line constructor's body.
LINES = (
    (
        "OP1: (imm8,X)",
        " local zp:1 = imm8 + X; tmp:2 = 0; illegalReadZpPointer(tmp, zp); export *:1 tmp; ",
    ),
    (
        "OP1: (imm8),Y",
        " local zp:1 = imm8; tmp:2 = 0; illegalReadZpPointer(tmp, zp); tmp = tmp + zext(Y);"
        " export *:1 tmp; ",
    ),
    (
        "ADDRI:",
        " local lo:2 = imm16; local hi:2 = (lo & 0xFF00) | ((lo + 1) & 0x00FF);"
        " tmp:2 = zext(*:1 lo) | (zext(*:1 hi) << 8); export tmp; ",
    ),
)


def _span(text, head):
    """The start of the body (after its ``{``) and the start of its closing ``\\n}`` of the
    constructor or macro starting a line with ``head``."""
    i = text.find("\n" + head)
    k = text.find("{", i)
    j = text.find("\n}", k)
    if min(i, k, j) < 0:
        raise ValueError("%r: no body to patch in the stock spec" % head)
    return k + 1, j


def _in_body(text, head, old, new):
    k, j = _span(text, head)
    if old not in text[k:j]:
        raise ValueError("%r: no %r to patch in the stock spec" % (head, old))
    return text[:k] + text[k:j].replace(old, new, 1) + text[j:]


def _swap_body(text, head, body):
    k, j = _span(text, head)
    return text[:k] + "\n" + body.rstrip("\n") + text[j:]


def _swap_line(text, head, body):
    i = text.find("\n" + head)
    k = text.find("{", i)
    j = text.find("}", k)
    if min(i, k, j) < 0 or text.find("\n", i + 1) < j:
        raise ValueError("%r: no one-line constructor to patch in the stock spec" % head)
    return text[: k + 1] + body + text[j:]


def patch_base(base_text):
    """``base_text``, the stock 6502 spec, patched into the 6510's: :data:`INCLUDES` after its
    registers, ``6510_alu.sinc`` after its macros, and :data:`PATCHES`, :data:`BODIES` and
    :data:`LINES` applied."""
    lines = base_text.splitlines()
    i = max(n for n, line in enumerate(lines) if line.startswith("define register"))
    lines[i + 1 : i + 1] = ['@include "%s"' % name for name in INCLUDES]
    text = "\n".join(lines) + "\n"
    for head, old, new in PATCHES:
        text = _in_body(text, head, old, new)
    i = text.find("\nmacro subtraction_flags1")
    j = text.find("\n}", i) + 2
    text = text[:j] + '\n@include "6510_alu.sinc"\n' + text[j:]
    for head, body in BODIES:
        text = _swap_body(text, head, body)
    for head, body in LINES:
        text = _swap_line(text, head, body)
    return text
