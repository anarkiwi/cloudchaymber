"""A small 6502 assembler for test programs: ``assemble(src)`` gives the image and labels.

One statement per line: ``label:`` (alone or before an instruction), ``.byte`` values, or a
mnemonic with its operand: ``#v`` immediate, ``v`` / ``v,X`` / ``v,Y`` absolute (zero page
where ``v`` is written ``$xx``), ``(v,X)``, ``(v),Y``, ``(v)``, ``A`` accumulator, a branch's
label. Values are ``$hex``, decimal, a label, or a label ``+`` / ``-`` a number; ``;`` starts a
comment."""

from __future__ import annotations

import re

from cloudchaymber import isa

#: ``(mnemonic, mode)`` to opcode, documented opcodes before undocumented duplicates.
OPCODE = {}
for _op, _key in sorted(isa.OPCODES.items(), reverse=True):
    OPCODE[_key] = _op
BRANCHES = {"BCC", "BCS", "BEQ", "BNE", "BMI", "BPL", "BVC", "BVS"}
_FORMS = (
    (r"^#(.+)$", "imm"),
    (r"^\((.+),X\)$", "indx"),
    (r"^\((.+)\),Y$", "indy"),
    (r"^\((.+)\)$", "ind"),
    (r"^(.+),X$", "x"),
    (r"^(.+),Y$", "y"),
)


def _value(text, labels):
    text = text.strip()
    m = re.fullmatch(r"(\w+)\s*([+-])\s*(\$?\w+)", text)
    if m and m[1] in labels:
        k = _value(m[3], labels)
        return labels[m[1]] + (k if m[2] == "+" else -k)
    if text in labels:
        return labels[text]
    return int(text[1:], 16) if text.startswith("$") else int(text)


def _zp(text):
    return re.fullmatch(r"\$[0-9A-Fa-f]{1,2}", text.strip()) is not None


def _mode(mn, arg):
    """``(mode, operand text)`` of ``mn`` with operand ``arg``."""
    if arg is None:
        return ("impl" if (mn, "impl") in OPCODE else "acc"), None
    if arg == "A":
        return "acc", None
    if mn in BRANCHES:
        return "rel", arg
    for pattern, mode in _FORMS:
        m = re.match(pattern, arg)
        if m:
            if mode in ("x", "y"):
                zp = _zp(m[1]) and (mn, "zp" + mode) in OPCODE
                return ("zp" if zp else "abs") + mode, m[1]
            return mode, m[1]
    return ("zp" if _zp(arg) and (mn, "zp") in OPCODE else "abs"), arg


def _lines(src):
    for line in src.splitlines():
        line = line.split(";")[0].strip()
        label = None
        if ":" in line:
            label, line = (x.strip() for x in line.split(":", 1))
        yield label, line


def assemble(src, org=0x1000):
    """``(image, labels)``: ``src`` assembled at ``org`` into a 64K ``bytearray``."""
    labels, size = {}, []
    pc = org
    for label, line in _lines(src):
        if label:
            labels[label] = pc
        if line.startswith(".byte"):
            n = len(line[5:].split(","))
        elif line:
            mn, _, arg = line.partition(" ")
            mode, _ = _mode(mn.upper(), arg.strip() or None)
            n = isa.MODE_LEN[mode]
        else:
            n = 0
        size.append(n)
        pc += n
    image, pc = bytearray(0x10000), org
    for (label, line), n in zip(_lines(src), size):
        if line.startswith(".byte"):
            image[pc : pc + n] = bytes(_value(v, labels) & 0xFF for v in line[5:].split(","))
        elif line:
            mn, _, arg = line.partition(" ")
            mn = mn.upper()
            mode, text = _mode(mn, arg.strip() or None)
            image[pc] = OPCODE[(mn, mode)]
            if text is not None:
                v = _value(text, labels)
                if mode == "rel":
                    v = (v - (pc + 2)) & 0xFF
                image[pc + 1 : pc + n] = (v & 0xFFFF).to_bytes(2, "little")[: n - 1]
        pc += n
    return image, labels


def listing(src, org=0x1000):
    """``(image, starts, labels)``: ``src`` assembled at ``org`` (:func:`assemble`) and the
    starts of its instructions up to the label ``end``."""
    image, labels = assemble(src, org)
    starts, pc = [], org
    while pc < labels["end"]:
        starts.append(pc)
        pc += isa.length(image[pc])
    return image, starts, labels
