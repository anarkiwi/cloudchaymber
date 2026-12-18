"""Opcode roles, dependences and values from the P-Code (``cloudchaymber.flow.semantics``),
checked against the mnemonic tables they replace and concrete runs of the reference
interpreter (``_native.Cpu``)."""

import random

import numpy as np
import pytest

from cloudchaymber import _native, isa
from cloudchaymber.flow import semantics
from cloudchaymber.vm import PcodeMPU, PcodeVM

#: The index-range analysis' mnemonic tables the roles replace, as they were.
LOADS = {"LDA": "A", "LDX": "X", "LDY": "Y"}
MOVES = {"TAX": ("A", "X"), "TAY": ("A", "Y"), "TXA": ("X", "A"), "TYA": ("Y", "A")}
STEPS = {"INX": ("X", 1), "INY": ("Y", 1), "DEX": ("X", -1), "DEY": ("Y", -1)}
COMPARES = {"CMP": "A", "CPX": "X", "CPY": "Y"}
LOGIC = {"AND": "and", "ORA": "or", "EOR": "xor"}
CLOBBERS = {
    "LAS": ("A", "X"),
    "LXA": ("A", "X"),
    "ANE": ("A",),
    "ARR": ("A",),
    "ISC": ("A",),
    "SLO": ("A",),
    "RLA": ("A",),
    "SRE": ("A",),
    "RRA": ("A",),
    "SBX": ("X",),
    "TSX": ("X",),
}
INERT = frozenset(
    {"STA", "STX", "STY", "SAX", "SHA", "SHX", "SHY", "NOP", "CLD", "CLI", "CLV", "SED", "SEI"}
    | {"JMP", "JSR", "RTS", "BRK", "JAM"}
    | {"BCC", "BCS", "BEQ", "BNE", "BMI", "BPL", "BVC", "BVS"}
)
BRANCHES = {"BCC": ("C", 0), "BCS": ("C", 1), "BEQ": ("Z", 1), "BNE": ("Z", 0)}
BRANCHES |= {"BPL": ("N", 0), "BMI": ("N", 1), "BVC": ("V", 0), "BVS": ("V", 1)}
WRITES = frozenset(
    {"STA", "STX", "STY", "SAX", "SHA", "SHX", "SHY", "TAS", "INC", "DEC", "ASL", "LSR"}
    | {"ROL", "ROR", "SLO", "RLA", "SRE", "RRA", "DCP", "ISC"}
)
STORES = {"STA": "A", "STX": "X", "STY": "Y"}
VALUED = frozenset({"LDA", "LDX", "LDY", "LAX", "ADC", "SBC", "AND", "ORA", "EOR"})
#: extents' tables.
COMPARE = frozenset({"CMP", "CPX", "CPY", "DCP"})
XSTEPS = frozenset({"INX", "INY", "DEX", "DEY", "TAX", "TAY", "TXA", "TYA", "ADC", "SBC"})
EXITS = frozenset({"RTS", "RTI", "BRK"})
SHIFTS = {"ASL": (True, False), "LSR": (False, False), "ROL": (True, True), "ROR": (False, True)}


def old_class(mn, mode):  # pylint: disable=too-many-return-statements,too-many-branches
    """The value class the hand-written dispatch gave a mnemonic in a mode."""
    if mn in INERT:
        return "inert", None
    if mn in LOADS:
        return "load", LOADS[mn]
    if mn == "LAX":
        return "lax", None
    if mn in MOVES:
        return "move", MOVES[mn]
    if mn in STEPS:
        return "step", STEPS[mn]
    if mn in LOGIC:
        return "logic", LOGIC[mn]
    if mn in ("ANC", "ALR"):
        return mn.lower(), "and"
    if mn in SHIFTS:
        return ("shift", SHIFTS[mn]) if mode == "acc" else ("flags", None)
    if mn in ("ADC", "SBC"):
        return "arith", 1 if mn == "ADC" else -1
    if mn in COMPARES:
        return "compare", COMPARES[mn]
    if mn in ("CLC", "SEC"):
        return "carry", ("c", int(mn == "SEC"))
    if mn in ("INC", "DEC", "BIT"):
        return "nz", None
    if mn in ("DCP", "RTI"):
        return "flags", None
    if mn in ("PHA", "PHP"):
        return "push", "A" if mn == "PHA" else None
    if mn in ("PLA", "PLP"):
        return "pull", "A" if mn == "PLA" else None
    if mn in ("TAS", "TXS"):
        return "sp", None
    return "clobber", CLOBBERS[mn]


@pytest.mark.parametrize("op", range(256))
def test_each_opcode_takes_the_class_the_mnemonic_tables_gave_it(op):
    """Every opcode's value class, stores, stored register, memory step, wild store, compare,
    step, exit and branch roles, read off its P-Code, are those the mnemonic tables gave it."""
    r = semantics.role(op)
    mn, mode = isa.OPCODES[op]
    assert (r.mn, r.mode, r.len) == (mn, mode, isa.MODE_LEN[mode])
    assert (r.value, r.arg) == old_class(mn, mode)
    assert (r.stores > 0) == (mn in WRITES and mode not in ("acc", "impl", "imm"))
    assert (r.stored if r.value == "inert" and r.stores else None) == STORES.get(mn)
    assert bool(r.value == "nz" and r.mstep) == (mn in ("INC", "DEC"))
    assert r.wild == (mn in ("SHA", "SHX", "SHY", "TAS"))
    assert (("D", 1) in r.const) == (mn == "SED")
    assert (r.ctrl[0] in ("rts", "rti")) == (mn in ("RTS", "RTI"))
    assert r.compares == (mn in COMPARE)
    want_step = mn in XSTEPS and mode in ("impl", "imm", "acc")
    assert (r.value in ("step", "move", "arith") and mode in ("impl", "imm", "acc")) == want_step
    assert (r.ctrl[0] in ("rts", "rti", "brk")) == (mn in EXITS)
    assert (r.value in ("load", "lax", "arith", "logic")) == (mn in VALUED)
    if r.ctrl[0] == "br":
        flag = semantics.REGISTERS[r.ctrl[1]]
        assert (flag, r.ctrl[2]) == BRANCHES[mn]


def test_a_role_reads_and_writes_its_registers():
    """``LDA (zp),Y`` reads Y and loads, writing A, N and Z; ``PHA`` pushes A; ``STA abs``
    stores A; ``INC abs`` reads, modifies and writes its byte."""
    r = semantics.role(0xB1)
    assert r.reads >= {"Y"} and r.writes == {"A", "N", "Z"} and r.loads >= 1 and not r.stores
    assert semantics.role(0x48)[8:10] == ("push", ("next",))
    assert semantics.role(0x8D).stored == "A" and semantics.role(0xEE).rmw
    assert len(semantics.roles()) == 256
    outs, addrs = semantics.deps(0x8D)
    assert list(outs) == [("S", 0)] and outs[("S", 0)] == {"A"} and addrs[0][0]


#: Opcodes with an output of modelled value.
MODELLED = [
    op for op in range(256) if any(d is not None for d in semantics.values(op).outs.values())
]
#: Where the concrete runs place the data byte ``M``: an indirect mode's pointer at every
#: zero-page byte, its data after it; every other mode's at every address it may read. The
#: operand bytes are ``$10 $20``. ``B`` reads 1, as a pushed status has it.
POINTER = 0x3030
LANES = 256
CODE = 0x1000
#: The register file index of each input and output the value tables name.
REG = {"A": 0, "X": 1, "Y": 2, "SP": 3, "C": 8, "Z": 9, "I": 10, "D": 11, "V": 13, "N": 14}


def _address(mode, x, y, sp, push):
    """The address an instruction of ``mode`` with operand bytes ``$10 $20`` stores at."""
    if push:
        return 0x100 + sp
    return {
        "zp": 0x10,
        "zpx": (0x10 + x) & 0xFF,
        "zpy": (0x10 + y) & 0xFF,
        "abs": 0x2010,
        "absx": 0x2010 + x,
        "absy": 0x2010 + y,
        "indx": POINTER,
        "indy": POINTER + y,
    }[mode]


def _concrete(op, env):
    """Per output of ``op`` its values over the input arrays ``env``, one interpreter run per
    lane; ``S`` the byte it stores."""
    mode = isa.OPCODES[op][1]
    push = semantics.role(op).stack == "push"
    got = {k: np.zeros(LANES, np.int64) for k in (*REG, "S")}
    for lane in range(LANES):
        m = int(env["M"][lane])
        mem = bytearray(0x10000)
        if mode in semantics.INDIRECT:
            mem[0:0x101] = bytes([POINTER >> 8]) * 0x101
            mem[POINTER : POINTER + 0x100] = bytes([m]) * 0x100
        else:
            mem[0:0x201] = bytes([m]) * 0x201
            mem[0x2010:0x2110] = bytes([m]) * 0x100
        code = bytes([op, m]) if mode == "imm" else bytes([op, 0x10, 0x20])
        mem[CODE : CODE + isa.MODE_LEN[mode]] = code[: isa.MODE_LEN[mode]]
        reg = [0] * 16
        for k, i in REG.items():
            reg[i] = int(env[k][lane])
        reg[12] = 1
        cpu = _native.Cpu(reg, CODE)
        cpu.step(mem)
        x, y, sp = (int(env[k][lane]) for k in ("X", "Y", "SP"))
        for k, i in REG.items():
            got[k][lane] = cpu.reg[i]
        if semantics.values(op).outs.get("S") is not None:
            got["S"][lane] = mem[_address(mode, x, y, sp, push)]
    return got


@pytest.mark.parametrize("op", MODELLED, ids=lambda op: f"{op:02X}")
def test_each_value_table_agrees_with_a_concrete_run_of_its_p_code(op):
    """Each modelled output of an opcode's compiled tables (:func:`semantics.table`, else
    :func:`semantics.evaluate`) equals what the reference interpreter computes from the same
    registers, flags (the decimal mode among them) and data byte, every data byte taken."""
    rng = np.random.default_rng(op)
    env = {k: rng.integers(0, 256, LANES) for k in ("A", "X", "Y", "SP")}
    env |= {k: rng.integers(0, 2, LANES) for k in semantics.FLAG_INPUTS}
    env["M"] = rng.permutation(LANES)
    want = _concrete(op, env)
    v = semantics.values(op)
    for o, axes in v.outs.items():
        if axes is None:
            continue
        t = semantics.table(op, o)
        if t is None:
            g = semantics.evaluate(op, {a: env[a] for a in axes})[o]
        else:
            g = t[tuple(env[a] for a in axes)] if axes else np.full(LANES, t)
        g = np.broadcast_to(g, (LANES,))
        if semantics.SIZE.get(o, 256) == 2:
            assert ((g != 0) == (want[o] != 0)).all(), o
        else:
            assert (g == want[o]).all(), o


def _byteset(vals):
    return sum(1 << v for v in vals)


@pytest.mark.parametrize(
    "mn,mode,sets,flag,reg,zero,one",
    [
        ("CPX", "imm", {"X": range(0x21), "M": [0x10]}, "C", "X", range(0x10), range(0x10, 0x21)),
        ("DEX", "impl", {"X": range(3)}, "N", "X", [0, 1], [0xFF]),
        ("DEX", "impl", {"X": range(3)}, "Z", "X", [0xFF, 1], [0]),
        ("LDA", "imm", {"M": [0, 5]}, "Z", "A", [5], [0]),
        (
            "SBX",
            "imm",
            {"A": [0x62], "X": [0, 0x31, 0x62], "M": [0x31]},
            "N",
            "X",
            [0x31],
            [0xCF, 0xEF],
        ),
        ("CMP", "abs", {"A": [1, 2, 3], "M": range(256)}, "C", "A", [1, 2, 3], [1, 2, 3]),
        ("CMP", "abs", {"A": [1, 2, 3], "M": [2]}, "C", "A", [1], [2, 3]),
        ("BIT", "abs", {"A": [1, 2], "M": [1]}, "Z", "A", [1], [2]),
    ],
)
def test_a_branch_flag_s_preimages_are_the_register_s_values_taking_each_side(
    mn, mode, sets, flag, reg, zero, one
):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """:func:`semantics.image` gives, per branch flag and register an opcode relates, the
    register's values after it where the flag ends 0 and where it ends 1."""
    op = semantics.opcode(mn, mode)
    v = semantics.values(op)
    given = tuple(_byteset(sets[a]) if a in sets else semantics.top(a) for a in v.inputs)
    _, rel = semantics.image(op, given)
    assert rel[(flag, reg)] == (_byteset(zero), _byteset(one))


def test_an_image_past_its_limit_or_of_no_values_is_every_or_no_value():
    """An image of more input combinations than :data:`semantics.LIMIT` gives every value of
    each output and no relation; one of an empty input set gives none."""
    sbx = semantics.opcode("SBX", "imm")
    every = tuple(semantics.top(a) for a in semantics.values(sbx).inputs)
    outs, rel = semantics.image(sbx, every)
    assert outs["X"] == semantics.top("X") and outs["N"] == 3 and not rel
    small = (1 << 0x62, 1 << 0x62, 1 << 0x31)
    assert semantics.image(sbx, small)[0]["X"] == 1 << 0x31
    adc = semantics.opcode("ADC", "abs")
    v = semantics.values(adc)
    outs, rel = semantics.image(adc, tuple(0 if a == "M" else semantics.top(a) for a in v.inputs))
    assert all(x == 0 for x in outs.values()) and not rel


def _random_set(rng, name):
    if semantics.SIZE[name] == 2:
        return int(rng.integers(1, 4))
    return _byteset(rng.choice(256, size=int(rng.integers(1, 6)), replace=False).tolist())


@pytest.mark.parametrize(
    "mn, mode",
    [
        ("AND", "imm"),
        ("ADC", "abs"),
        ("SBX", "imm"),
        ("ROL", "zp"),
        ("CMP", "abs"),
        ("TAX", "impl"),
    ],
)
def test_member_images_are_the_image_of_each_member_alone(mn, mode):
    """:func:`semantics.member_images` gives, per member of one input's set, every output's
    values as :func:`semantics.image` does with that input holding the member alone."""
    op = semantics.opcode(mn, mode)
    v = semantics.values(op)
    rng = np.random.default_rng(op)
    for _ in range(4):
        sets = tuple(_random_set(rng, a) for a in v.inputs)
        for k, a in enumerate(v.inputs):
            for out in v.outs:
                got = semantics.member_images(op, out, sets, k)
                for x in semantics.members(a, sets[k]):
                    alone = sets[:k] + (1 << int(x),) + sets[k + 1 :]
                    assert got[int(x)] == semantics.image(op, alone)[0][out], (out, a, x)


def test_member_images_past_the_limit_or_of_no_other_values():
    """Members of a set whose other inputs are past :data:`semantics.LIMIT` give every value;
    of an empty other input, none."""
    sbx = semantics.opcode("SBX", "imm")
    v = semantics.values(sbx)
    every = tuple(semantics.top(a) for a in v.inputs)
    k = v.inputs.index("A")
    got = semantics.member_images(sbx, "X", every[:k] + (0b11,) + every[k + 1 :], k)
    assert got == {0: semantics.top("X"), 1: semantics.top("X")}
    empty = tuple(0 if i != k else 0b11 for i in range(len(v.inputs)))
    assert semantics.member_images(sbx, "X", empty, k) == {0: 0, 1: 0}


class _Observed(PcodeVM):
    """A VM logging the addresses its data accesses read and write."""

    def __init__(self, *args):
        super().__init__(*args)
        self.log = ([], [])

    def _rd(self, addr, sz):
        self.log[0].extend((addr + i) & 0xFFFF for i in range(sz))
        return PcodeVM._rd(self, addr, sz)

    def _wr(self, addr, val, sz):
        self.log[1].extend((addr + i) & 0xFFFF for i in range(sz))
        PcodeVM._wr(self, addr, val, sz)


class _MPU(PcodeMPU):
    VM = _Observed


_REGS = ("A", "X", "Y")
_FLAGS = {"C": 0x01, "Z": 0x02, "I": 0x04, "D": 0x08, "V": 0x40, "N": 0x80}
_PC = 0x0400


def _step(mem, state):
    """Step the instruction at ``_PC``: ``(outputs, loads, stores)``."""
    mpu = _MPU(memory=bytearray(mem), pc=_PC)
    mpu.bus_dummies = False
    mpu.a, mpu.x, mpu.y, mpu.p, mpu.sp = state
    mpu.step()
    out = {"A": mpu.a, "X": mpu.x, "Y": mpu.y, "SP": mpu.sp, "PC": mpu.pc}
    out.update({f: int(bool(mpu.p & bit)) for f, bit in _FLAGS.items()})
    loads, stores = mpu._vm.log
    out.update({a: mpu.memory[a] for a in stores})
    return out, loads, stores


_SKIP = {"JAM", "BRK", "RTI", "RTS", "JSR", "JMP"}


@pytest.mark.parametrize("op", [op for op, (mn, _) in isa.OPCODES.items() if mn not in _SKIP])
def test_every_output_that_moves_lists_the_input_that_moved_it(op):
    """Flipping a register, a flag or a loaded byte changes only the outputs that list it as
    an input, where the accesses stay the same (``addressed``)."""
    rng = random.Random(op)
    for _ in range(6):
        mem = bytearray(rng.randrange(256) for _ in range(0x10000))
        mem[_PC] = op
        state = [rng.randrange(256) for _ in _REGS] + [rng.randrange(256) | 0x30, 0xF0]
        base, loads, stores = _step(mem, state)
        deps, _ = semantics.instance(op, loads, stores, {}, addressed=True)
        moves = []
        for i in range(3):
            moved = list(state)
            moved[i] ^= 0x5A
            moves.append((_REGS[i], mem, moved))
        for name, bit in _FLAGS.items():
            moved = list(state)
            moved[3] ^= bit
            moves.append((name, mem, moved))
        for addr in set(loads) - set(range(_PC, _PC + isa.length(op))):
            poked = bytearray(mem)
            poked[addr] ^= 0x5A
            moves.append((addr, poked, state))
        for source, m, s in moves:
            after, moved_loads, moved_stores = _step(m, s)
            if (moved_loads, moved_stores) != (loads, stores):
                continue
            for loc, value in base.items():
                if after.get(loc) != value:
                    assert source in deps.get(loc, {loc}), (loc, source, deps)


def test_instance_is_exact_on_a_few_instructions():
    """``ADC abs,X``, ``CMP #``, ``LDA (zp),Y``, ``PHA``, ``BEQ``, ``STA (zp),Y``: addressed,
    a loaded value depends on its index and pointer bytes; explicit, on the bytes read."""
    got, _ = semantics.instance(0x7D, [0x1236], [], {}, addressed=True)
    binary = {"A", "C", "X", 0x1236}
    assert got["Z"] == binary
    assert got["A"] == got["C"] == got["V"] == got["N"] == binary | {"D"}
    assert semantics.instance(0x7D, [0x1236], [], {})[0]["Z"] == {"A", "C", 0x1236}
    assert semantics.instance(0xC9, [], [], {})[0] == {r: {"A"} for r in ("C", "Z", "N")}
    at = [0x34, 0x35, 0x2005]
    assert semantics.instance(0xB1, at, [], {}, addressed=True)[0]["A"] == {"Y", *at}
    assert semantics.instance(0xB1, at, [], {})[0]["A"] == {0x2005}
    assert semantics.instance(0x48, [], [0x1FF], {})[0] == {0x1FF: {"A"}, "SP": {"SP"}}
    assert semantics.instance(0xF0, [], [], {})[0] == {"PC": {"Z"}}
    defs, acc = semantics.instance(0x91, [0x10, 0x11], [0x1234], {1: "op"}, addressed=True)
    assert defs[0x1234] == {"A"}
    assert [(s, a, i) for s, a, i, _ in acc] == [
        (False, 0x10, {"op"}),
        (False, 0x11, {"op"}),
        (True, 0x1234, {"op", "Y", 0x10, 0x11}),
    ]


def test_instance_binds_operand_bytes_to_their_locations():
    """An operand byte named in ``operands`` is an input where the instruction uses it: an
    indexed load's address and an immediate's value; a store's byte is its register's."""
    ops = {1: "lo", 2: "hi"}
    got, _ = semantics.instance(0xB9, [0x1235], [], ops, addressed=True)
    assert got["A"] == {"Y", "lo", "hi", 0x1235}
    assert semantics.instance(0xA9, [], [], ops)[0]["A"] == {"lo"}
    assert semantics.instance(0x8D, [], [0x1234], ops)[0] == {0x1234: {"A"}}


def _reference_image(op, sets):
    """:func:`semantics.image` by brute force: every output over every combination of the
    input members, each by :func:`semantics.evaluate`."""
    v = semantics.values(op)
    mem = {a: semantics.members(a, s) for a, s in zip(v.inputs, sets)}
    if any(m.size == 0 for m in mem.values()):
        return {o: 0 for o in v.outs}, {}
    if np.prod([len(m) for m in mem.values()], dtype=np.int64) > semantics.LIMIT:
        return {o: semantics.top(o) for o in v.outs}, {}
    grid = dict(zip(v.inputs, np.ix_(*mem.values())))
    shape = [len(m) for m in mem.values()]
    got = {
        o: np.broadcast_to(np.asarray(g) & 0xFF, shape)
        for o, g in semantics.evaluate(op, grid).items()
    }

    def values_of(o, g):
        if semantics.SIZE[o] == 2:
            return int((g == 0).any()) | int((g != 0).any()) << 1
        return _byteset(np.unique(g).tolist())

    outs = {o: values_of(o, got[o]) if o in got else semantics.top(o) for o in v.outs}
    rel = {}
    for f, r in semantics._rels(v):  # pylint: disable=protected-access
        reg = got[r] if r in v.outs else np.broadcast_to(grid[r], shape)
        flag = got[f] != 0
        rel[(f, r)] = (
            _byteset(np.unique(reg[~flag]).tolist()),
            _byteset(np.unique(reg[flag]).tolist()),
        )
    return outs, rel


def _wide_set(rng, name):
    if semantics.SIZE[name] == 2:
        return int(rng.integers(1, 4))
    kind = rng.integers(0, 4)
    if kind == 0:
        return semantics.top(name)
    n = int(rng.choice([1, 2, 7, 40, 200]))
    return _byteset(rng.choice(256, size=n, replace=False).tolist())


@pytest.mark.parametrize("op", range(256), ids=lambda op: f"{op:02X}")
def test_each_native_image_is_the_brute_force_image(op):
    """:func:`semantics.image`, by tables or by evaluating each combination, gives what
    evaluating every combination of the members with numpy gives, outputs and relations."""
    v = semantics.values(op)
    rng = np.random.default_rng(1000 + op)
    for _ in range(12):
        sets = tuple(_wide_set(rng, a) for a in v.inputs)
        want = _reference_image(op, sets)
        assert (
            semantics._image.__wrapped__(  # pylint: disable=protected-access
                semantics._kin(op), sets  # pylint: disable=protected-access
            )
            == want
        ), sets
        for o in v.outs:
            assert semantics.outputs(op, o, [sets]) == [want[0][o]]


def test_a_native_image_takes_as_many_sets_as_inputs():
    """The native image refuses sets not one per input, or an output it does not have."""
    img, names, _ = semantics._native_image(  # pylint: disable=protected-access
        semantics.opcode("ADC", "abs")
    )
    with pytest.raises(ValueError):
        img.image((1, 2))
    with pytest.raises(ValueError):
        img.outputs(len(names), [])
    with pytest.raises(ValueError):
        _native.Image([256], [(0, "INT_MULT", ("k", 0), ("k", 0), 1, 1)], [], [])
    with pytest.raises(ValueError):
        _native.Image([256], [(0, "INT_ADD", ("q", 0), ("k", 0), 1, 1)], [], [])
