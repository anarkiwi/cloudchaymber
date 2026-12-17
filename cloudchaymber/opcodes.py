"""The 6502/6510 opcode table: the single source of truth for the ISA.

Maps every opcode byte to ``(mnemonic, mode)`` (all 151 legal + 105 NMOS illegal), with per-mode
instruction lengths, base cycles, the illegal-opcode set and the classification helpers over
them, py65's name for each mode and a linear instruction walker. Dependency-free (no native
module), so the generators in ``tools/`` read it before any build. :mod:`cloudchaymber.isa`
re-exports it.
"""

__all__ = [
    "CYCLES",
    "EXTRA",
    "ILLEGAL_OPCODES",
    "INDEX_REG",
    "MEM_MODES",
    "MODE_LEN",
    "MODE_TOKEN",
    "OPCODES",
    "PAGE_CROSS",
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
    "walk",
]

MODE_LEN = {
    "imm": 2,
    "zp": 2,
    "zpx": 2,
    "zpy": 2,
    "abs": 3,
    "absx": 3,
    "absy": 3,
    "indx": 2,
    "indy": 2,
    "acc": 1,
    "impl": 1,
    "rel": 2,
    "ind": 3,
}
MEM_MODES = {"zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy"}
#: The register each indexed mode adds to its data address (1 X, 2 Y; ``(zp,X)`` indexes its
#: pointer instead).
INDEX_REG = {"zpx": 1, "zpy": 2, "absx": 1, "absy": 2, "indy": 2}
#: The indexed modes whose index may carry into the address's high byte: the 6502 first reads
#: the address before that carry.
PAGE_CROSS = frozenset({"absx", "absy", "indy"})
#: The py65 mode token of each addressing mode.
MODE_TOKEN = {
    "imm": "imm",
    "zp": "zpg",
    "zpx": "zpx",
    "zpy": "zpy",
    "abs": "abs",
    "absx": "abx",
    "absy": "aby",
    "indx": "inx",
    "indy": "iny",
    "acc": "acc",
    "impl": "imp",
    "rel": "rel",
    "ind": "ind",
}


def _build_ops():
    t = {}
    L = [
        (0x00, "BRK", "impl"),
        (0x08, "PHP", "impl"),
        (0x28, "PLP", "impl"),
        (0x48, "PHA", "impl"),
        (0x68, "PLA", "impl"),
        (0x40, "RTI", "impl"),
        (0x60, "RTS", "impl"),
        (0x20, "JSR", "abs"),
        (0x4C, "JMP", "abs"),
        (0x6C, "JMP", "ind"),
        (0xEA, "NOP", "impl"),
        (0x18, "CLC", "impl"),
        (0x38, "SEC", "impl"),
        (0x58, "CLI", "impl"),
        (0x78, "SEI", "impl"),
        (0xB8, "CLV", "impl"),
        (0xD8, "CLD", "impl"),
        (0xF8, "SED", "impl"),
        (0xAA, "TAX", "impl"),
        (0xA8, "TAY", "impl"),
        (0x8A, "TXA", "impl"),
        (0x98, "TYA", "impl"),
        (0xBA, "TSX", "impl"),
        (0x9A, "TXS", "impl"),
        (0xCA, "DEX", "impl"),
        (0x88, "DEY", "impl"),
        (0xE8, "INX", "impl"),
        (0xC8, "INY", "impl"),
    ]
    for op, mn, md in L:
        t[op] = (mn, md)
    for op, md in (
        (0x10, "BPL"),
        (0x30, "BMI"),
        (0x50, "BVC"),
        (0x70, "BVS"),
        (0x90, "BCC"),
        (0xB0, "BCS"),
        (0xD0, "BNE"),
        (0xF0, "BEQ"),
    ):
        t[op] = (md, "rel")

    def add(mn, entries):
        for op, md in entries:
            t[op] = (mn, md)

    add(
        "ORA",
        [
            (0x09, "imm"),
            (0x05, "zp"),
            (0x15, "zpx"),
            (0x0D, "abs"),
            (0x1D, "absx"),
            (0x19, "absy"),
            (0x01, "indx"),
            (0x11, "indy"),
        ],
    )
    add(
        "AND",
        [
            (0x29, "imm"),
            (0x25, "zp"),
            (0x35, "zpx"),
            (0x2D, "abs"),
            (0x3D, "absx"),
            (0x39, "absy"),
            (0x21, "indx"),
            (0x31, "indy"),
        ],
    )
    add(
        "EOR",
        [
            (0x49, "imm"),
            (0x45, "zp"),
            (0x55, "zpx"),
            (0x4D, "abs"),
            (0x5D, "absx"),
            (0x59, "absy"),
            (0x41, "indx"),
            (0x51, "indy"),
        ],
    )
    add(
        "ADC",
        [
            (0x69, "imm"),
            (0x65, "zp"),
            (0x75, "zpx"),
            (0x6D, "abs"),
            (0x7D, "absx"),
            (0x79, "absy"),
            (0x61, "indx"),
            (0x71, "indy"),
        ],
    )
    add(
        "SBC",
        [
            (0xE9, "imm"),
            (0xE5, "zp"),
            (0xF5, "zpx"),
            (0xED, "abs"),
            (0xFD, "absx"),
            (0xF9, "absy"),
            (0xE1, "indx"),
            (0xF1, "indy"),
        ],
    )
    add(
        "CMP",
        [
            (0xC9, "imm"),
            (0xC5, "zp"),
            (0xD5, "zpx"),
            (0xCD, "abs"),
            (0xDD, "absx"),
            (0xD9, "absy"),
            (0xC1, "indx"),
            (0xD1, "indy"),
        ],
    )
    add(
        "LDA",
        [
            (0xA9, "imm"),
            (0xA5, "zp"),
            (0xB5, "zpx"),
            (0xAD, "abs"),
            (0xBD, "absx"),
            (0xB9, "absy"),
            (0xA1, "indx"),
            (0xB1, "indy"),
        ],
    )
    add(
        "STA",
        [
            (0x85, "zp"),
            (0x95, "zpx"),
            (0x8D, "abs"),
            (0x9D, "absx"),
            (0x99, "absy"),
            (0x81, "indx"),
            (0x91, "indy"),
        ],
    )
    add("LDX", [(0xA2, "imm"), (0xA6, "zp"), (0xB6, "zpy"), (0xAE, "abs"), (0xBE, "absy")])
    add("LDY", [(0xA0, "imm"), (0xA4, "zp"), (0xB4, "zpx"), (0xAC, "abs"), (0xBC, "absx")])
    add("STX", [(0x86, "zp"), (0x96, "zpy"), (0x8E, "abs")])
    add("STY", [(0x84, "zp"), (0x94, "zpx"), (0x8C, "abs")])
    add("CPX", [(0xE0, "imm"), (0xE4, "zp"), (0xEC, "abs")])
    add("CPY", [(0xC0, "imm"), (0xC4, "zp"), (0xCC, "abs")])
    add("BIT", [(0x24, "zp"), (0x2C, "abs")])
    add("ASL", [(0x0A, "acc"), (0x06, "zp"), (0x16, "zpx"), (0x0E, "abs"), (0x1E, "absx")])
    add("LSR", [(0x4A, "acc"), (0x46, "zp"), (0x56, "zpx"), (0x4E, "abs"), (0x5E, "absx")])
    add("ROL", [(0x2A, "acc"), (0x26, "zp"), (0x36, "zpx"), (0x2E, "abs"), (0x3E, "absx")])
    add("ROR", [(0x6A, "acc"), (0x66, "zp"), (0x76, "zpx"), (0x6E, "abs"), (0x7E, "absx")])
    add("INC", [(0xE6, "zp"), (0xF6, "zpx"), (0xEE, "abs"), (0xFE, "absx")])
    add("DEC", [(0xC6, "zp"), (0xD6, "zpx"), (0xCE, "abs"), (0xDE, "absx")])
    rmw = {0x00: "SLO", 0x20: "RLA", 0x40: "SRE", 0x60: "RRA", 0xC0: "DCP", 0xE0: "ISC"}
    for base, mn in rmw.items():
        for lowoff, md in (
            (0x03, "indx"),
            (0x07, "zp"),
            (0x0F, "abs"),
            (0x13, "indy"),
            (0x17, "zpx"),
            (0x1B, "absy"),
            (0x1F, "absx"),
        ):
            t[base + lowoff] = (mn, md)
    add("SAX", [(0x83, "indx"), (0x87, "zp"), (0x8F, "abs"), (0x97, "zpy")])
    add(
        "LAX",
        [
            (0xA3, "indx"),
            (0xA7, "zp"),
            (0xAF, "abs"),
            (0xB3, "indy"),
            (0xB7, "zpy"),
            (0xBF, "absy"),
        ],
    )
    add("LXA", [(0xAB, "imm")])
    add("ANC", [(0x0B, "imm"), (0x2B, "imm")])
    add("ALR", [(0x4B, "imm")])
    add("ARR", [(0x6B, "imm")])
    add("SBX", [(0xCB, "imm")])
    add("SBC", [(0xEB, "imm")])
    add("ANE", [(0x8B, "imm")])
    add("LAS", [(0xBB, "absy")])
    add("SHA", [(0x9F, "absy"), (0x93, "indy")])
    add("SHX", [(0x9E, "absy")])
    add("SHY", [(0x9C, "absx")])
    add("TAS", [(0x9B, "absy")])
    for op in (0x1A, 0x3A, 0x5A, 0x7A, 0xDA, 0xFA):
        t[op] = ("NOP", "impl")
    for op in (0x80, 0x82, 0x89, 0xC2, 0xE2):
        t[op] = ("NOP", "imm")
    for op in (0x04, 0x44, 0x64):
        t[op] = ("NOP", "zp")
    for op in (0x14, 0x34, 0x54, 0x74, 0xD4, 0xF4):
        t[op] = ("NOP", "zpx")
    t[0x0C] = ("NOP", "abs")
    for op in (0x1C, 0x3C, 0x5C, 0x7C, 0xDC, 0xFC):
        t[op] = ("NOP", "absx")
    for op in (0x02, 0x12, 0x22, 0x32, 0x42, 0x52, 0x62, 0x72, 0x92, 0xB2, 0xD2, 0xF2):
        t[op] = ("JAM", "impl")
    return t


OPCODES = _build_ops()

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


#: Base cycles per opcode (JAM 0).
CYCLES = (
    7,
    6,
    0,
    8,
    3,
    3,
    5,
    5,
    3,
    2,
    2,
    2,
    4,
    4,
    6,
    6,
    2,
    5,
    0,
    8,
    4,
    4,
    6,
    6,
    2,
    4,
    2,
    7,
    4,
    4,
    7,
    7,
    6,
    6,
    0,
    8,
    3,
    3,
    5,
    5,
    4,
    2,
    2,
    2,
    4,
    4,
    6,
    6,
    2,
    5,
    0,
    8,
    4,
    4,
    6,
    6,
    2,
    4,
    2,
    7,
    4,
    4,
    7,
    7,
    6,
    6,
    0,
    8,
    3,
    3,
    5,
    5,
    3,
    2,
    2,
    2,
    3,
    4,
    6,
    6,
    2,
    5,
    0,
    8,
    4,
    4,
    6,
    6,
    2,
    4,
    2,
    7,
    4,
    4,
    7,
    7,
    6,
    6,
    0,
    8,
    3,
    3,
    5,
    5,
    4,
    2,
    2,
    2,
    5,
    4,
    6,
    6,
    2,
    5,
    0,
    8,
    4,
    4,
    6,
    6,
    2,
    4,
    2,
    7,
    4,
    4,
    7,
    7,
    2,
    6,
    2,
    6,
    3,
    3,
    3,
    3,
    2,
    2,
    2,
    2,
    4,
    4,
    4,
    4,
    2,
    6,
    0,
    6,
    4,
    4,
    4,
    4,
    2,
    5,
    2,
    5,
    5,
    5,
    5,
    5,
    2,
    6,
    2,
    6,
    3,
    3,
    3,
    3,
    2,
    2,
    2,
    2,
    4,
    4,
    4,
    4,
    2,
    5,
    0,
    5,
    4,
    4,
    4,
    4,
    2,
    4,
    2,
    4,
    4,
    4,
    4,
    4,
    2,
    6,
    2,
    8,
    3,
    3,
    5,
    5,
    2,
    2,
    2,
    2,
    4,
    4,
    6,
    6,
    2,
    5,
    0,
    8,
    4,
    4,
    6,
    6,
    2,
    4,
    2,
    7,
    4,
    4,
    7,
    7,
    2,
    6,
    2,
    8,
    3,
    3,
    5,
    5,
    2,
    2,
    2,
    2,
    4,
    4,
    6,
    6,
    2,
    5,
    0,
    8,
    4,
    4,
    6,
    6,
    2,
    4,
    2,
    7,
    4,
    4,
    7,
    7,
)

#: Extra cycles per opcode: 1 for a page-crossing indexed read, 2 for a branch (one more
#: when taken across a page, which the 2 entry stands for); 0 otherwise.
EXTRA = (
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    1,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    2,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
)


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
        index = (0, x, y)[INDEX_REG.get(md, 0)]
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


def walk(mem, pc=0, stop=(), budget=256):
    """Yield instruction start addresses from ``pc`` in order, stepping by :func:`length`.

    Yields each start address, inclusive of the first whose opcode is in ``stop`` (after which
    it stops), for at most ``budget`` instructions, or until ``pc`` leaves ``mem``.
    """
    for _ in range(budget):
        if not 0 <= pc < len(mem):
            return
        op = mem[pc]
        yield pc
        if op in stop:
            return
        pc += length(op)
