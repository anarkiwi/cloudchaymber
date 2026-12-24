"""Each opcode's roles and dependences, compiled once from its P-Code (:func:`isa.template`).

Slots: ``("L", k)`` the k-th loaded data byte, ``("S", k)`` the k-th stored one, ``("O", off)``
an operand byte; :func:`instance` binds them at an instruction (docs/flow.md, *Semantics*).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .. import isa

__all__ = [
    "DERIVED",
    "REGISTERS",
    "Role",
    "UNKNOWN",
    "deps",
    "expressions",
    "instance",
    "of",
    "role",
    "roles",
]

#: P-Code register offset to its name, flags without the ``F``.
REGISTERS = isa.REGISTER_NAMES
DATA = ("A", "X", "Y")
#: Mnemonics whose value outputs are new values, not a copy of an input's: value semantics.
DERIVED = frozenset(
    {"AND", "ORA", "EOR", "ASL", "LSR", "ROL", "ROR", "BIT"}
    | {"ANC", "ALR", "ARR", "SBX", "SLO", "SRE", "RLA", "RRA"}
)
BITWISE = {"INT_AND": "and", "INT_OR": "or", "INT_XOR": "xor"}


class Role(NamedTuple):
    """An opcode's roles (docs/flow.md, *Semantics*): what it reads, writes, loads, stores,
    its stack use, control kind and value class."""

    mn: str
    mode: str
    len: int
    reads: frozenset
    writes: frozenset
    loads: int
    stores: int
    rmw: bool
    stack: str | None
    ctrl: tuple
    value: str
    arg: object
    compares: bool
    stored: str | None
    mstep: int = 0
    wild: bool = False
    const: tuple = ()


def _name(off):
    return REGISTERS.get(off, f"r{off}")


class _Exec:  # pylint: disable=too-few-public-methods
    """The symbolic run of one template: per location its inputs and defining expression."""

    def __init__(self, t):
        self.t = t
        self.regs, self.uniq, self.rtree, self.utree = {}, {}, {}, {}

    def src(self, vn, at):
        """The inputs of varnode ``vn`` read at ``at`` (op, input)."""
        space, off, _ = vn
        if space == "c":
            prov = self.t.prov
            return frozenset(("O", o) for o in prov[at][0]) if at in prov else frozenset()
        if space == "u":
            return self.uniq.get(off, frozenset())
        return self.regs.get(off, frozenset((_name(off),)))

    def tree(self, vn, at):
        """The expression of varnode ``vn`` read at ``at``."""
        space, off, _ = vn
        if space == "c":
            return ("O", self.t.prov[at][0]) if at in self.t.prov else ("c", off)
        if space == "u":
            return self.utree.get(off, ("?",))
        return self.rtree.get(off, ("r", _name(off)))


@lru_cache(maxsize=None)
def _compile(op, addressed=False):
    """``(outs, addrs, trees)`` of ``op``: inputs per output in P-Code order, ``[(store, slot,
    inputs, by the stack pointer)]`` per data byte, the expression defining each output; with
    ``addressed`` a loaded value depends on its address's inputs too."""
    t = isa.template(op)
    dummy = isa.bus_only(t.ops)
    ex = _Exec(t)
    outs, trees, addrs = {}, {}, []
    nl = ns = 0
    sp = False
    for i, (mn, dst, ins) in enumerate(t.ops):
        if i in dummy:
            continue
        if mn in ("LOAD", "STORE"):
            sp = "SP" in _reads(ex.tree(ins[0], (i, 0)))
        if mn == "STORE":
            for _ in range(ins[1][2]):
                slot = ("S", ns)
                ns += 1
                outs[slot], trees[slot] = ex.src(ins[1], (i, 1)), ex.tree(ins[1], (i, 1))
                addrs.append((True, slot, ex.src(ins[0], (i, 0)), sp))
            continue
        load = mn == "LOAD"
        got = frozenset().union(
            *(ex.src(vn, (i, j)) for j, vn in enumerate(ins) if j or addressed or not load)
        )
        if load:
            slots = [("L", nl + k) for k in range(dst[2])]
            nl += dst[2]
            addrs.extend((False, a, ex.src(ins[0], (i, 0)), sp) for a in slots)
            got |= frozenset(slots)
            node = slots[0] if len(slots) == 1 else ("LOAD", *slots)
        elif mn == "COPY":
            node = ex.tree(ins[0], (i, 0))
        else:
            node = (mn, *(ex.tree(vn, (i, j)) for j, vn in enumerate(ins)))
        if dst[0] == "r":
            ex.regs[dst[1]], ex.rtree[dst[1]] = got, node
            outs[_name(dst[1])], trees[_name(dst[1])] = got, node
        else:
            ex.uniq[dst[1]], ex.utree[dst[1]] = got, node
    if t.ctrl[0] == "br":
        outs["PC"] = ex.regs.get(t.ctrl[1], frozenset((_name(t.ctrl[1]),)))
    return outs, tuple(addrs), trees


def _reads(node):
    """The register names an expression reads."""
    if node[0] == "r":
        return {node[1]}
    if node[0] in ("L", "O", "c", "?"):
        return set()
    out = set()
    for x in node[1:]:
        out |= _reads(x)
    return out


@lru_cache(maxsize=None)
def expressions(op):
    """``{output: tree}`` of ``op``: each register, flag and stored byte (``("S", k)``) it sets
    as the P-Code operations ``(mnemonic, *trees)`` over its registers ``("r", name)``, data
    bytes ``("L", k)``, operand bytes ``("O", offsets)`` and constants ``("c", value)``. A
    result the decimal flag selects is one node ``(mnemonic of op, *inputs)``, its carry and
    overflow ``("carry", node)`` and ``("overflow", node)``."""
    outs, _, trees = _compile(op)
    if not any(o in ("A", "C") and "D" in ins for o, ins in outs.items()):
        return trees
    leaf = {x: ("O", (x[1],)) if x[0] == "O" else x for x in outs["A"] if isinstance(x, tuple)}
    got = (isa.OPCODES[op][0], ("r", "A"), *leaf.values(), ("r", "C"))
    zero = ("c", 0)
    return {
        **trees,
        "A": got,
        "Z": ("INT_EQUAL", got, zero),
        "N": ("INT_NOTEQUAL", ("INT_AND", got, ("c", 0x80)), zero),
        "C": ("carry", got),
        "V": ("overflow", got),
    }


def deps(op):
    """``(outs, addrs)`` of ``op``: ``{output: inputs}`` in the order its P-Code sets them (a
    branch's condition as ``"PC"``), and ``[(store, slot, address inputs)]`` per data byte."""
    outs, addrs, _ = _compile(op)
    return outs, [(s, slot, ins) for s, slot, ins, _ in addrs]


def instance(op, loads, stores, operands, *, addressed=False):
    """``({output: {inputs}}, [(store, location, {inputs}, [loaded inputs])])`` of ``op`` with
    its load and store slots at ``loads`` and ``stores`` (a slot past them is none) and its
    operand bytes ``{offset: location}``; the address's loaded inputs in slot order. A loaded
    value depends on the bytes it reads, and with ``addressed`` on its address's inputs too
    (the explicit flow without)."""
    outs, addrs, _ = _compile(op, addressed)

    def bind(x):
        if isinstance(x, tuple):
            kind, k = x
            if kind == "L":
                return loads[k] if k < len(loads) else None
            if kind == "S":
                return stores[k] if k < len(stores) else None
            return operands.get(k)
        return x

    def binds(xs):
        return {y for y in map(bind, xs) if y is not None}

    defs = {}
    for o, ins in outs.items():
        b = bind(o)
        if b is not None:
            defs[b] = binds(ins)
    acc = []
    for store, slot, ins, _ in addrs:
        at = bind(slot)
        if at is not None:
            ptr = sorted(x[1] for x in ins if isinstance(x, tuple) and x[0] == "L")
            acc.append((store, at, binds(ins), [loads[k] for k in ptr if k < len(loads)]))
    return defs, acc


def _bare(node):
    """``node`` without masks of every bit of a byte."""
    while node[0] == "INT_AND" and node[2] == ("c", 255):
        node = node[1]
    return node


def _operand(node):
    return node[0] in ("L", "O")


def _shift(trees):
    """``(left, rotate)`` of a shift of ``A`` by one, through the carry where it rotates."""
    a = _bare(trees["A"])
    rot = a[0] == "INT_OR"
    core = _bare(a[1]) if rot else a
    if core[0] not in ("INT_LEFT", "INT_RIGHT") or core[1:] != (("r", "A"), ("c", 1)):
        return None
    return core[0] == "INT_LEFT", rot


def _one(trees, r, flags, stores):  # pylint: disable=too-many-return-statements
    """The value class of an opcode writing the one register ``r``, None where none fits."""
    t = _bare(trees[r])
    if t[0] in ("L", "O", "LOAD"):
        return "load", r
    if t[0] == "r" and t[1] in DATA and t[1] != r:
        return "move", (t[1], r)
    if t[0] in ("INT_ADD", "INT_SUB") and t[1] == ("r", r) and t[2] == ("c", 1):
        return "step", (r, 1 if t[0] == "INT_ADD" else -1)
    if r != "A":
        return None
    if t[0] in BITWISE and t[1] == ("r", "A") and _operand(t[2]):
        return ("logic" if "C" not in flags else "anc"), BITWISE[t[0]]
    inner = _bare(t[1]) if len(t) > 1 and isinstance(t[1], tuple) else ("?",)
    if t[0] == "INT_RIGHT" and inner[0] == "INT_AND" and "C" in flags:
        if inner[1] == ("r", "A") and _operand(inner[2]):
            return "alr", "and"
    if "C" not in flags or stores:
        return None
    shift = _shift(trees)
    if shift is not None:
        return "shift", shift
    z = trees.get("Z")
    if z and z[0] == "INT_EQUAL" and z[1][0] in ("INT_ADD", "INT_SUB"):
        return "arith", 1 if z[1][0] == "INT_ADD" else -1
    return None


def _value(trees, writes, stack, ctrl, stored):  # pylint: disable=too-many-return-statements
    """``(class, parameter)`` of the value an opcode computes (:func:`role`)."""
    data = sorted((r for r in writes if r in DATA), key=DATA.index)
    flags = {f for f in writes if f in ("C", "N", "Z")}
    if ctrl == "rti":
        return "flags", None
    if ctrl in ("jsr", "rts", "brk", "jam", "jmp", "jmpind", "br"):
        return "inert", None
    if stack == "push":
        return "push", "A" if stored == {"A"} else None
    if stack == "pull":
        return "pull", "A" if "A" in data else None
    if not data and "SP" in writes:
        return "sp", None
    if not data and not flags:
        return "inert", None
    got = _one(trees, data[0], flags, stored) if len(data) == 1 else None
    if got is not None:
        return got
    if data == ["A", "X"] and trees["A"] == trees["X"] and _bare(trees["A"])[0] in ("L", "LOAD"):
        return "lax", None
    if data:
        return "clobber", tuple(data)
    if writes == {"C"}:
        return "carry", trees["C"]
    return ("flags" if "C" in flags else "nz"), None


@lru_cache(maxsize=None)
def role(op):
    """The :class:`Role` of opcode ``op`` (its value classes: docs/flow.md, *Semantics*)."""
    mn, mode = isa.OPCODES[op]
    t = isa.template(op)
    outs, addrs, trees = _compile(op)
    writes = frozenset(o for o in outs if isinstance(o, str) and o != "PC")
    reads = frozenset(
        x for ins in outs.values() for x in ins if isinstance(x, str) and x != "PC"
    ) | frozenset(x for _, _, ins, _ in addrs for x in ins if isinstance(x, str))
    loads = sum(1 for s, _, _, sp in addrs if not s and not sp)
    stores = [slot for s, slot, _, sp in addrs if s and not sp]
    pushes = [slot for s, slot, _, sp in addrs if s and sp]
    stack = "push" if pushes else "pull" if any(not s and sp for s, _, _, sp in addrs) else None
    stored = {x for slot in stores + pushes for x in outs[slot]}
    value, arg = _value(trees, writes, stack, t.ctrl[0], stored if stores or pushes else set())
    compares = "C" in writes and not writes & set(DATA) and bool(outs["C"] & set(DATA))
    if value == "flags" and compares and not stores:
        value, arg = "compare", next(r for r in DATA if r in outs["C"])
    step = trees.get(("S", 0))
    wild = any(s and not sp and ins & outs[slot] & set(DATA) for s, slot, ins, sp in addrs)
    return Role(
        mn=mn,
        mode=mode,
        len=t.len,
        reads=reads,
        writes=writes,
        loads=loads,
        stores=len(stores),
        rmw=bool(stores) and loads > 0,
        stack=stack,
        ctrl=t.ctrl,
        value=value,
        arg=arg,
        compares=compares,
        stored=next(iter(stored)) if len(stored) == 1 and stored <= set(DATA) else None,
        mstep=_mstep(step) if len(stores) == 1 and loads else 0,
        wild=wild,
        const=tuple((o, t[1]) for o, t in trees.items() if isinstance(o, str) and t[0] == "c"),
    )


def _mstep(t):
    """The step a stored byte takes from the loaded one (``+1``, ``-1``), else 0."""
    if t and t[0] in ("INT_ADD", "INT_SUB") and t[1:] == (("L", 0), ("c", 1)):
        return 1 if t[0] == "INT_ADD" else -1
    return 0


@lru_cache(maxsize=None)
def of(mn, mode):
    """The :class:`Role` of the opcodes of mnemonic ``mn`` in ``mode`` (``?``: unknown)."""
    op = opcode(mn, mode)
    return UNKNOWN if op is None else role(op)


def roles():
    """Every opcode's :class:`Role`."""
    return [role(op) for op in range(256)]


#: The role of an instruction whose opcode is unknown: it may write every register.
UNKNOWN = Role(
    "?", "impl", 1, frozenset(), frozenset(), 0, 0, False, None, ("next",), "?", None, False, None
)


#: The value inputs of :func:`values`: registers, ``M`` the data byte, flags.
BYTE_INPUTS = ("A", "X", "Y", "SP", "M")
FLAG_INPUTS = ("C", "Z", "I", "D", "V", "N")
INPUTS = BYTE_INPUTS + FLAG_INPUTS
#: The value outputs: registers, flags and ``S`` the stored byte.
OUTPUTS = ("A", "X", "Y", "SP", "C", "Z", "I", "D", "V", "N", "S")
SIZE = {**dict.fromkeys(BYTE_INPUTS + ("S",), 256), **dict.fromkeys(FLAG_INPUTS, 2)}
#: The most entries an output's table holds.
TABLE = 1 << 18
INDIRECT = ("indx", "indy", "ind")
_NP = {
    "INT_ADD": np.add,
    "INT_SUB": np.subtract,
    "INT_AND": np.bitwise_and,
    "INT_OR": np.bitwise_or,
    "INT_XOR": np.bitwise_xor,
    "INT_LEFT": np.left_shift,
    "INT_RIGHT": np.right_shift,
    "INT_EQUAL": np.equal,
    "INT_NOTEQUAL": np.not_equal,
    "INT_LESS": np.less,
    "INT_LESSEQUAL": np.less_equal,
}


class Values(NamedTuple):
    """An opcode's value semantics compiled from its P-Code (docs/flow.md, *Values*): ``outs``
    ``{output: inputs}`` (None: unmodelled, any value), ``m`` where ``M`` comes from (``imm``
    the operand byte, ``load`` the data load, ``stack`` the pulled byte, None none), ``steps``
    the compiled ops and ``inputs`` the inputs some output reads, in :data:`INPUTS` order."""

    inputs: tuple
    outs: dict
    m: str | None
    steps: tuple
    slots: dict


def _vkey(vn):
    return (vn[0], vn[1])


@lru_cache(maxsize=None)
def values(op):  # pylint: disable=too-many-locals,too-many-branches
    """The :class:`Values` of opcode ``op``, compiled from its P-Code (:func:`isa.template`)."""
    t = isa.template(op)
    dummy = isa.bus_only(t.ops)
    mode = isa.OPCODES[op][1]
    env, dep, steps, loads, stores = {}, {}, [], [], []
    nslot = 0

    def slot():
        nonlocal nslot
        nslot += 1
        return nslot - 1

    def read(vn, at):
        """``(operand, inputs)`` of varnode ``vn`` read at ``at``."""
        if vn[0] == "c":
            if at in t.prov:
                srcs, fn = t.prov[at]
                name = "M" if mode == "imm" and srcs == (1,) and fn == "id" else "O"
                return ("in", name), frozenset((name,))
            return ("k", vn[1] & ((1 << (8 * vn[2])) - 1)), frozenset()
        k = _vkey(vn)
        if k in env:
            return env[k], dep[k]
        if vn[0] == "r":
            name = _name(vn[1])
            return ("in", name), frozenset((name,))
        return ("k", 0), frozenset()

    for i, (mn, dst, ins) in enumerate(t.ops):
        if i in dummy:
            continue
        if mn == "STORE":
            stores.append(read(ins[1], (i, 1)))
            continue
        if mn == "LOAD":
            _, adeps = read(ins[0], (i, 0))
            name = f"L{len(loads)}"
            loads.append((name, adeps))
            got, d = ("in", name), frozenset((name,))
        elif mn in ("COPY", "INT_ZEXT"):
            got, d = read(ins[0], (i, 0))
        else:
            a, da = read(ins[0], (i, 0))
            b, db = read(ins[1], (i, 1))
            s = slot()
            steps.append((s, mn, a, b, ins[0][2], dst[2]))
            got, d = ("v", s), da | db
        env[_vkey(dst)], dep[_vkey(dst)] = got, d
    outs = {}
    for k, v in env.items():
        if k[0] == "r" and _name(k[1]) in OUTPUTS:
            outs[_name(k[1])] = (v, dep[k])
    if len(stores) == 1:
        outs["S"] = stores[0]
    m = "imm" if mode == "imm" else None
    rename = {}
    if loads:
        if mode in INDIRECT:
            data = [n for n, ad in loads if any(x[0] == "L" for x in ad)]
        else:
            data = [n for n, _ in loads]
        if len(data) == 1:
            rename[data[0]] = "M"
            m = "stack" if "SP" in dict(loads)[data[0]] else "load"
    compiled, slots = {}, {}
    for o, (v, d) in outs.items():
        d = frozenset(rename.get(x, x) for x in d)
        if not d <= set(INPUTS):
            compiled[o] = None
            continue
        compiled[o] = tuple(x for x in INPUTS if x in d)
        slots[o] = v if v[0] != "in" else ("in", rename.get(v[1], v[1]))
    used = {x for d in compiled.values() if d for x in d}
    steps, slots = _live(
        [(s, mn, _renamed(a, rename), _renamed(b, rename), i, o) for s, mn, a, b, i, o in steps],
        slots,
    )
    if not any(x == "M" for d in compiled.values() if d for x in d):
        m = None
    return Values(tuple(x for x in INPUTS if x in used), compiled, m, steps, slots)


def _live(steps, slots):
    """``steps`` and ``slots`` with only the steps some slot needs, numbered in order, so two
    opcodes of one value semantics compile alike."""
    need = {v[1] for v in slots.values() if v[0] == "v"}
    for s, _, a, b, _, _ in reversed(steps):
        if s in need:
            need.update(x[1] for x in (a, b) if x[0] == "v")
    num = {s: k for k, s in enumerate(s for s, *_ in steps if s in need)}

    def renum(x):
        return ("v", num[x[1]]) if x[0] == "v" else x

    kept = tuple((num[s], mn, renum(a), renum(b), i, o) for s, mn, a, b, i, o in steps if s in need)
    return kept, {o: renum(v) for o, v in slots.items()}


def _renamed(x, rename):
    return ("in", rename.get(x[1], x[1])) if x[0] == "in" else x


def evaluate(op, env, outs=None):
    """``{output: array}`` of opcode ``op``'s modelled outputs (or of ``outs``) over the input
    arrays ``env`` ``{input: array}`` (broadcast together), by its compiled P-Code (:func:`values`).
    """
    v = values(op)
    want = [o for o, d in v.outs.items() if d is not None and (outs is None or o in outs)]
    return _run(v.steps, {o: v.slots[o] for o in want}, env)


def _run(steps, slots, env):
    """Per output of ``slots`` its value from running ``steps`` over the input arrays ``env``."""
    vals = {}

    def get(x):
        if x[0] == "k":
            return np.int32(x[1])
        if x[0] == "in":
            return np.asarray(env.get(x[1], 0), dtype=np.int32)
        return vals[x[1]]

    for s, mn, a, b, insize, outsize in steps:
        x, y = get(a), get(b)
        if mn == "INT_CARRY":
            got = (x + y) >= (1 << (8 * insize))
        else:
            got = _NP[mn](x, y)
        vals[s] = np.asarray(got, dtype=np.int32) & ((1 << (8 * outsize)) - 1)
    return {o: get(x) for o, x in slots.items()}


@lru_cache(maxsize=None)
def _tables(op):
    """Per output of ``op`` whose inputs span at most :data:`TABLE` combinations its table."""
    v = values(op)
    small = tuple(
        (o, axes, v.slots[o])
        for o, axes in v.outs.items()
        if axes is not None and math.prod(SIZE[a] for a in axes) <= TABLE
    )
    return _compiled(v.steps, small)


@lru_cache(maxsize=None)
def _compiled(steps, small):
    """The tables of the outputs ``small`` ``((output, axes, slot))`` of ``steps``, shared by
    the opcodes of one value semantics."""
    axes = tuple(a for a in INPUTS if any(a in d for _, d, _ in small))
    grid = dict(zip(axes, np.indices([SIZE[a] for a in axes], sparse=True)))
    got = _run(steps, {o: x for o, _, x in small}, grid)
    out = {}
    for o, d, _ in small:
        g = np.broadcast_to(got[o], [SIZE[a] for a in axes])
        index = tuple(slice(None) if a in d else 0 for a in axes)
        out[o] = np.ascontiguousarray(g[index], dtype=np.uint8)
    return out


def table(op, out):
    """Output ``out`` of opcode ``op`` over every member of its inputs: an array with one axis
    per input (``values(op).outs[out]``, each :data:`SIZE` long); None where unmodelled or
    larger than :data:`TABLE`."""
    return _tables(op).get(out)


#: The most input combinations :func:`image` enumerates; past it every output is any value.
LIMIT = 1 << 20
#: The flags a branch tests, and the registers they may be related to.
BRANCH_FLAGS = ("C", "Z", "N", "V")
DATA_REGS = DATA


def members(name, s):
    """The members of value set ``s`` of input ``name``: a byte set's bytes, a flag's values
    (bit ``w`` of ``s`` for value ``w``)."""
    if SIZE[name] == 2:
        return np.array([w for w in (0, 1) if s >> w & 1], dtype=np.intp)
    b = np.frombuffer(s.to_bytes(32, "little"), dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(b, bitorder="little"))


def top(name):
    """Every value of output or input ``name``."""
    return 3 if SIZE[name] == 2 else (1 << 256) - 1


@lru_cache(maxsize=None)
def _kin(op):
    """The first opcode of ``op``'s value semantics (its inputs, outputs and compiled steps)."""
    key, mn = _semantics(op), isa.OPCODES[op][0]
    return next(k for k in range(256) if isa.OPCODES[k][0] == mn and _semantics(k) == key)


@lru_cache(maxsize=None)
def _semantics(op):
    """The value semantics of ``op`` as a key: its inputs, outputs and compiled steps."""
    v = values(op)
    return v.inputs, tuple(v.outs.items()), v.steps, tuple(v.slots.items())


def _rels(v):
    """Per branch flag ``F`` an output of :class:`Values` ``v`` reads inputs for and data
    register ``R`` related to it, ``(F, R)``: ``R`` an output reading an input ``F`` reads, or
    an input ``F`` reads that is no output."""
    out = []
    for f in BRANCH_FLAGS:
        if v.outs.get(f) is None:
            continue
        for r in DATA_REGS:
            if r in v.outs:
                if v.outs[r] is not None and set(v.outs[r]) & set(v.outs[f]):
                    out.append((f, r))
            elif r in v.outs[f]:
                out.append((f, r))
    return tuple(out)


@lru_cache(maxsize=None)
def _native_image(op):
    """``(image, outputs, relations)``: the native image of opcode ``op``'s :class:`Values`,
    its outputs' names and its relations ``(flag, register)`` (:func:`_rels`)."""
    from .. import _native  # pylint: disable=import-outside-toplevel

    v = values(op)
    ix = {a: k for k, a in enumerate(v.inputs)}

    def arg(x):
        if x[0] == "in":
            return ("in", ix[x[1]]) if x[1] in ix else ("k", 0)
        return x

    names = tuple(v.outs)
    steps = [(s, mn, arg(a), arg(b), i, o) for s, mn, a, b, i, o in v.steps]
    outs = [
        (
            None if v.outs[o] is None else [ix[a] for a in v.outs[o]],
            arg(v.slots[o]) if o in v.slots else ("k", 0),
            SIZE.get(o) == 2,
        )
        for o in names
    ]
    rels = _rels(v)
    spec = [
        (names.index(f), r in v.outs, names.index(r) if r in v.outs else ix[r]) for f, r in rels
    ]
    return _native.Image([SIZE[a] for a in v.inputs], steps, outs, spec), names, rels


def image(op, sets):
    """``(outs, rel)`` of opcode ``op`` from the value sets ``sets`` of its inputs
    (``values(op).inputs``; a byte's a 256-bit set, a flag's two bits): ``outs`` per output its
    values, ``rel`` per written branch flag ``F`` and register ``R`` it depends on with ``R``,
    ``(P0, P1)`` the values ``R`` holds after it where ``F`` is 0 and 1 (the flag's preimage).
    No values for some input give none of any output; more combinations than :data:`LIMIT`
    every value of each and no ``rel``."""
    return _image(_kin(op), sets)


@lru_cache(maxsize=1 << 16)
def _image(op, sets):
    """:func:`image` of the first opcode ``op`` of its value semantics."""
    img, names, rels = _native_image(op)
    outs, rel = img.image(sets)
    return dict(zip(names, outs)), dict(zip(rels, rel))


def outputs(op, out, many):
    """Output ``out`` of opcode ``op`` from each tuple of input value sets of list ``many``, as
    :func:`image` gives it."""
    img, names, _ = _native_image(_kin(op))
    return img.outputs(names.index(out), many)


def member_images(op, out, sets, k):
    """``{x: values}``: per member ``x`` of input ``k``'s set in ``sets``, output ``out`` of
    opcode ``op`` as :func:`image` gives it from ``sets`` with input ``k`` holding ``x`` alone."""
    name = values(_kin(op)).inputs[k]
    xs = [int(x) for x in members(name, sets[k])]
    many = [sets[:k] + (1 << x,) + sets[k + 1 :] for x in xs]
    return dict(zip(xs, outputs(op, out, many)))


@lru_cache(maxsize=None)
def opcode(mn, mode):
    """The first opcode of mnemonic ``mn`` in ``mode``, None for none."""
    for op in range(256):
        if isa.OPCODES[op] == (mn, mode):
            return op
    return None
