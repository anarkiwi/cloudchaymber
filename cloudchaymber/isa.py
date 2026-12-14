"""Every 6502/6510 opcode's P-Code, from the templates of cloudchaymber-pcode (generated from
``tools/lifter.py`` by ``tools/gen_pcode.py``).

:func:`lift` gives one instruction's P-Code record; :func:`template` an opcode's ops with every
operand-derived constant bound to its instruction bytes. Varnodes are ``[space, offset, size]``:
``c`` constant, ``r`` register (``A X Y SP`` at 0..3, flags ``C Z I D B V N`` at 8..14), ``u``
unique. :data:`OPCODES` names each opcode's mnemonic and addressing mode.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from . import _native

__all__ = [
    "ILLEGAL_OPCODES",
    "MEM_MODES",
    "READ_MNEMONICS",
    "RMW_MNEMONICS",
    "STORE_MNEMONICS",
    "addresses",
    "is_branch",
    "is_memory",
    "is_read",
    "is_rmw",
    "is_store",
    "length",
    "mnemonic",
    "mode",
    "pointer_bytes",
    "s8",
    "OPCODES",
    "MODE_LEN",
    "STATUS_BITS",
    "pack_status",
    "unpack_status",
    "lift",
    "sentinel_lift",
    "bus_only",
    "Template",
    "derive_template",
    "template",
]

#: ``{opcode: (mnemonic, mode)}``.
OPCODES = dict(enumerate(map(tuple, _native.OPCODES)))
#: The register file index and status-byte bit of each flag: C, Z, I, D, V, N.
STATUS_BITS = ((8, 0), (9, 1), (10, 2), (11, 3), (13, 6), (14, 7))


def pack_status(reg, fixed=0):
    """The P byte of register file ``reg``'s flags (:data:`STATUS_BITS`), OR ``fixed``."""
    return sum(reg[i] << b for i, b in STATUS_BITS) | fixed


def unpack_status(p, reg):
    """``reg`` with its flags (:data:`STATUS_BITS`) set from the P byte (or array) ``p``."""
    for i, b in STATUS_BITS:
        reg[i] = p >> b & 1
    return reg


#: Each P-Code register's offset and name, flags without the ``F``.
REGISTER_NAMES = dict(_native.REGISTERS)

_TPC = 0x1234
# (b1, b2, mem[b1], mem[(b1 + 1) & $FF]) per lift; every byte differs between sets.
_SENTINELS = ((0x5A, 0xC3, 0x71, 0x9E), (0xA7, 0x3C, 0x18, 0x2B))
_BOUND = {
    ((1,), "id"): lambda b1, b2: b1,
    ((1, 2), "word"): lambda b1, b2: b1 | b2 << 8,
    ((1,), "hi1"): lambda b1, b2: (b1 + 1) & 0xFF,
    ((2,), "hi1"): lambda b1, b2: (b2 + 1) & 0xFF,
}
_Y = ["r", 2, 1]


def lift(mem, pc):
    """The P-Code record of the instruction at ``pc`` of ``mem`` (indexable by address):
    ``ops`` (``[mnemonic, out, ins]``), ``len``, ``cyc``, ``pen``, ``ctrl``, ``stk`` and
    ``prov``, the instruction bytes each operand-derived constant comes from."""
    return _native.lift(mem, pc)


def bus_only(ops):
    """Indices of the ops of a lifted record that only drive the bus: the throw-away reads (a
    ``LOAD`` with no output) and a read-modify-write's dummy write (the loaded byte stored back
    to its address before the store of the result). They have no data use."""
    loaded = {tuple(out): ins[0] for mn, out, ins in ops if mn == "LOAD" and out}
    return frozenset(
        i
        for i, (mn, out, ins) in enumerate(ops)
        if (mn == "LOAD" and out is None)
        or (
            mn == "STORE"
            and loaded.get(tuple(ins[1])) == ins[0]
            and any(m == "STORE" and x[0] == ins[0] for m, _o, x in ops[i + 1 :])
        )
    )


class Template(NamedTuple):
    """One opcode's P-Code with every operand-derived constant bound to its instruction bytes.

    ``ops`` are :func:`lift`'s ops; a constant input at ``(i, j)`` in ``prov`` holds a sentinel
    and is bound by ``prov[(i, j)] = (srcs, fn)`` over the instruction bytes ``b1``, ``b2``:
    ``((1,), "id")`` is ``b1``, ``((1, 2), "word")`` is ``b1 | b2 << 8``, ``((s,), "hi1")`` is
    ``(bs + 1) & $FF``; every other constant is the same for every operand. ``len`` is the
    instruction length and ``cyc`` its base cycles. ``ctrl`` is the control transfer:
    ``("br", flag, pol)`` (taken when register ``flag`` is ``pol``, to the ``b1``-relative
    target), ``("jmp",)``, ``("jsr",)`` and ``("jmpind",)`` (to or through the operand word), or
    ``("next",)``, ``("rts",)``, ``("rti",)``, ``("brk",)``, ``("jam",)``. ``pen`` is the
    page-cross penalty: ``None``, ``("branch",)`` (taken +1, +1 more when the target's page
    differs from the fall-through's), ``("ax",)`` / ``("ay",)`` (+1 when the operand word plus
    X / Y crosses a page) or ``("iy", u)`` (+1 when the ``(zp)`` pointer, held in the 2-byte
    unique at offset ``u``, plus Y crosses a page).

    SHA/SHX/SHY/TAS store ``reg & (H + 1)`` with H the high byte of the base before indexing:
    ``b2`` for ``abs,X``/``abs,Y`` (``prov`` ``((2,), "hi1")``), and for SHA ``(zp),Y`` the
    pointer high byte loaded from ``(b1 + 1) & $FF`` (``prov`` ``((1,), "hi1")`` on that load's
    address, the ``+ 1`` an op). On a page cross the address's high byte is the stored value.
    """

    ops: list
    prov: dict
    len: int
    cyc: int
    ctrl: tuple
    pen: tuple | None


def sentinel_lift(op, k=0, lifter=lift):
    """``lifter`` (:func:`lift`) of ``op`` at a fixed PC under sentinel operand set ``k``:
    operand bytes ``b1, b2`` and the zero-page pointer ``b1`` names holding ``p1, p2``."""
    b1, b2, p1, p2 = _SENTINELS[k]
    mem = bytearray(0x10000)
    mem[_TPC], mem[_TPC + 1], mem[_TPC + 2] = op, b1, b2
    mem[b1], mem[(b1 + 1) & 0xFF] = p1, p2
    return lifter(mem, _TPC)


def _kind(v):
    return (v or (None,))[0]


def _bind(op, lifts):
    """``prov`` of ``lifts[0]``, checked to reproduce every lift's constants."""
    rec, prov = lifts[0], {}
    for other in lifts[1:]:
        assert [k for k, _o, _i in other["ops"]] == [k for k, _o, _i in rec["ops"]], hex(op)
    for i, (_mn, out, ins) in enumerate(rec["ops"]):
        for other in lifts[1:]:
            oout, oins = other["ops"][i][1:]
            assert oout == out and len(oins) == len(ins), (hex(op), i)
            for a, b in zip(ins, oins):
                assert a[0] == b[0] and a[2] == b[2] and (a[0] == "c" or a[1] == b[1])
        for j, vn in enumerate(ins):
            if vn[0] != "c":
                continue
            vals = [r["ops"][i][2][j][1] for r in lifts]
            src = rec["prov"]["ops"].get((i, j))
            if src is None:
                if len(set(vals)) > 1:
                    raise NotImplementedError(
                        "operand-dependent constant without provenance: %02X op %d input %d"
                        % (op, i, j)
                    )
                continue
            key = (tuple(src[0]), src[1])
            mask = (1 << (8 * vn[2])) - 1
            got = [_BOUND[key](b1, b2) & mask for b1, b2, _p1, _p2 in _SENTINELS]
            assert got == vals, (hex(op), i, j, got, vals)
            prov[(i, j)] = key
    return prov


def _ctrl(rec, lifts):
    """``rec``'s control class, its targets checked against the operands of every lift."""
    size, ctrl = rec["len"], rec["ctrl"]
    for (b1, b2, _p1, _p2), r in zip(_SENTINELS, lifts):
        c = r["ctrl"]
        assert c[0] == ctrl[0]
        if c[0] == "br":
            fall = (_TPC + size) & 0xFFFF
            assert c[1][0] == "r" and c[2] in (0, 1) and c[1:3] == ctrl[1:3]
            assert c[3:] == ((fall + (b1 - 256 if b1 & 0x80 else b1)) & 0xFFFF, fall)
        elif c[0] in ("jmp", "jsr", "jmpind"):
            assert c[1] == b1 | b2 << 8 and size == 3
        else:
            assert len(c) == 1, c
    return ("br", ctrl[1][1], ctrl[2]) if ctrl[0] == "br" else (ctrl[0],)


def _iy_base(ops):
    """The unique holding the ``(zp)`` pointer: the ``INT_OR`` word ``ZEXT(Y)`` is added to."""
    defs = {out[1]: (mn, ins) for mn, out, ins in ops if out is not None and out[0] == "u"}
    hits = {
        ins[0][1]
        for mn, _out, ins in ops
        if mn == "INT_ADD"
        and all(v[0] == "u" for v in ins)
        and defs[ins[1][1]] == ("INT_ZEXT", [_Y])
        and defs[ins[0][1]][0] == "INT_OR"
        and ins[0][2] == 2
    }
    assert len(hits) == 1, hits
    return hits.pop()


def _pen(rec, lifts):
    """``rec``'s penalty class, its bases checked against the operands of every lift."""
    kind = _kind(rec["pen"])
    for (b1, b2, _p1, _p2), r in zip(_SENTINELS, lifts):
        assert _kind(r["pen"]) == kind
        if kind is not None:
            want = {"branch": (), "ax": (b1 | b2 << 8,), "ay": (b1 | b2 << 8,), "iy": (b1,)}
            assert tuple(r["pen"][1:]) == want[kind], r["pen"]
    if kind is None:
        return None
    return ("iy", _iy_base(rec["ops"])) if kind == "iy" else (kind,)


def derive_template(op, lifter):
    """``op``'s :class:`Template`, from ``lifter`` under two sentinel operand sets in which the
    operand bytes and the zero-page pointer they name all differ; the lifts must agree except
    for constants ``prov`` reproduces, else ``NotImplementedError`` (an unbound constant)."""
    lifts = [sentinel_lift(op, k, lifter) for k in range(len(_SENTINELS))]
    rec = lifts[0]
    for other in lifts[1:]:
        for k in ("len", "cyc", "stk"):
            assert other[k] == rec[k], (hex(op), k)
    assert rec["stk"] == (
        rec["ctrl"][0] if rec["ctrl"][0] in ("jsr", "brk", "rts", "rti") else None
    )
    return Template(
        rec["ops"], _bind(op, lifts), rec["len"], rec["cyc"], _ctrl(rec, lifts), _pen(rec, lifts)
    )


@lru_cache(maxsize=256)
def template(op):
    """``op``'s :class:`Template` (:func:`derive_template`) from :func:`lift`."""
    return derive_template(op, lift)


#: ``{mode: instruction length}``.
MODE_LEN = {mode: template(op).len for op, (_mn, mode) in sorted(OPCODES.items())}


#: The addressing modes that name a data byte.
MEM_MODES = {"zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy"}

_ILLEGAL_COMBO = {
    "SLO",
    "RLA",
    "SRE",
    "RRA",
    "DCP",
    "ISC",
    "SAX",
    "LAX",
    "LXA",
    "ANC",
    "ALR",
    "ARR",
    "SBX",
    "ANE",
    "LAS",
    "SHA",
    "SHX",
    "SHY",
    "TAS",
}


def _is_illegal(op):
    mn, _ = OPCODES[op]
    if mn in _ILLEGAL_COMBO or mn == "JAM":
        return True
    if mn == "SBC" and op == 0xEB:
        return True
    if mn == "NOP" and op != 0xEA:
        return True
    return False


ILLEGAL_OPCODES = frozenset(o for o in OPCODES if _is_illegal(o))


# Mnemonic families, by how they use the data bus (legal + NMOS illegal).
READ_MNEMONICS = frozenset("ADC AND BIT CMP CPX CPY EOR LAX LAS LDA LDX LDY ORA SBC".split())
STORE_MNEMONICS = frozenset("STA STX STY SAX SHA SHX SHY TAS".split())
RMW_MNEMONICS = frozenset("ASL LSR ROL ROR INC DEC SLO RLA SRE RRA DCP ISC".split())


def mnemonic(opcode):
    """Mnemonic for ``opcode`` (``KeyError`` outside ``0x00..0xFF``)."""
    return OPCODES[opcode][0]


def mode(opcode):
    """Addressing-mode name for ``opcode`` (``KeyError`` outside ``0x00..0xFF``)."""
    return OPCODES[opcode][1]


def length(opcode):
    """Byte length (1/2/3) of ``opcode``; undefined opcodes keep their column length."""
    return MODE_LEN[OPCODES[opcode][1]]


def is_branch(opcode):
    """True for the conditional (rel) branches."""
    return mode(opcode) == "rel"


def is_read(opcode):
    """True if the instruction reads a data byte from memory without writing it back."""
    return mnemonic(opcode) in READ_MNEMONICS and mode(opcode) in MEM_MODES


def is_store(opcode):
    """True if the instruction writes a register into a data memory byte."""
    return mnemonic(opcode) in STORE_MNEMONICS and mode(opcode) in MEM_MODES


def is_rmw(opcode):
    """True if the instruction performs a memory-byte read-modify-write."""
    return mnemonic(opcode) in RMW_MNEMONICS and mode(opcode) in MEM_MODES


def is_memory(opcode):
    """True if the instruction accesses the data bus (read, write, or both)."""
    return is_read(opcode) or is_store(opcode) or is_rmw(opcode)


def s8(value):
    """Reinterpret a byte as a signed 8-bit integer (``-128..127``)."""
    value &= 0xFF
    return value - 0x100 if value & 0x80 else value


#: Page-1 bytes pushed (> 0) or pulled (< 0) by the stack instructions.
_STACK = {"PHA": 1, "PHP": 1, "JSR": 2, "BRK": 3, "PLA": -1, "PLP": -1, "RTS": -2, "RTI": -3}
_SH = frozenset(("SHA", "SHX", "SHY", "TAS"))
_INDEX = {"zpx": 1, "zpy": 2, "absx": 1, "absy": 2, "indy": 2}


def pointer_bytes(mem, pc, x=0):
    """``(lo, hi)`` addresses of the pointer the instruction at ``pc`` reads, else None:
    ``(zp,X)`` (``x`` its X) and ``(zp),Y`` a page-zero pair wrapping at ``$FF``, ``JMP
    (ind)`` a pair that stays in the pointer's page (``JMP ($xxFF)`` reads ``$xx00``)."""
    md = OPCODES[int(mem[pc])][1]
    b1 = int(mem[(pc + 1) & 0xFFFF])
    if md in ("indx", "indy"):
        p = (b1 + (x if md == "indx" else 0)) & 0xFF
        return p, (p + 1) & 0xFF
    if md == "ind":
        w = b1 | int(mem[(pc + 2) & 0xFFFF]) << 8
        return w, (w & 0xFF00) | ((w + 1) & 0xFF)
    return None


def addresses(mem, pc, x, y, sp, a=None):
    """The addresses the instruction at ``pc`` reads or writes with registers ``x``, ``y``
    and ``sp``, besides its own bytes: ``{"data": [effective address], "ptr": [pointer
    bytes], "stack": [page-1 bytes]}``. ``data`` is empty for modes without one and for
    ``JMP``/``JSR``; page-zero indexing wraps at ``$FF``, absolute at ``$FFFF``. ``ptr`` is
    :func:`pointer_bytes`, or ``BRK``'s vector ``$FFFE``/``$FFFF``. ``stack`` lists pushes
    from ``sp`` down (``JSR`` 2 bytes, ``BRK`` 3) and pulls from ``sp + 1`` up (``RTS`` 2,
    ``RTI`` 3), wrapping in page 1. On a page cross ``SHA``/``SHX``/``SHY``/``TAS`` store to
    the address whose high byte is the stored ``reg & (H + 1)`` (``H`` the base's high byte);
    ``SHA``/``TAS`` then need ``a``."""
    mn, md = OPCODES[int(mem[pc])]
    ptr = pointer_bytes(mem, pc, x)
    data = []
    if md in MEM_MODES and mn not in ("JMP", "JSR"):
        index = (0, x, y)[_INDEX.get(md, 0)]
        b1 = int(mem[(pc + 1) & 0xFFFF])
        if ptr is not None:
            base = int(mem[ptr[0]]) | int(mem[ptr[1]]) << 8
        elif md[:3] == "abs":
            base = b1 | int(mem[(pc + 2) & 0xFFFF]) << 8
        else:
            base = b1
        ea = (base + index) & (0xFF if md[:2] == "zp" else 0xFFFF)
        if mn in _SH and (ea ^ base) & 0xFF00:
            if mn in ("SHA", "TAS") and a is None:
                raise ValueError("%s crossing a page needs A" % mn)
            reg = {"SHX": x, "SHY": y}.get(mn, (a or 0) & x)
            ea = (reg & ((base >> 8) + 1) & 0xFF) << 8 | ea & 0xFF
        data = [ea]
    n = _STACK.get(mn, 0)
    stack = [0x100 | ((sp - k if n > 0 else sp + 1 + k) & 0xFF) for k in range(abs(n))]
    return {
        "data": data,
        "ptr": [0xFFFE, 0xFFFF] if mn == "BRK" else list(ptr or ()),
        "stack": stack,
    }
