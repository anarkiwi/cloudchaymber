"""Concrete runs of a test program recorded as the certified facts a program carries
(docs/flow.md, *Programs*): each call stepped by :func:`cloudchaymber.vsa.step` on one value per
byte, its forms, edges and accesses kept per instruction."""

from __future__ import annotations

import collections
from types import SimpleNamespace

from cloudchaymber import isa, vsa
from cloudchaymber.flow import Graph
from cloudchaymber.flow.semantics import of

#: The return address a call is entered with: its ``RTS`` ends the call there.
RETURN = 0xFFF0


#: The register file indices a state sets: A X Y SP, flags C Z I D V N.
REGS = (0, 1, 2, 3, 8, 9, 10, 11, 13, 14)


def random_state(rng, op, pc):
    """A random register file (B set) and memory with ``op`` at ``pc``."""
    reg = [0] * 16
    for i in REGS:
        reg[i] = rng.randrange(256) if i < 4 else rng.randrange(2)
    reg[12] = 1
    mem = bytearray(rng.randbytes(0x10000))
    mem[pc] = op
    return reg, mem


def _one(mask):
    """The one value of a singleton set ``mask``."""
    got = vsa.bits(mask)
    assert got.size == 1, got
    return int(got[0])


class Exact:
    """A memory of one value per byte, as :func:`vsa.step` reads and writes it."""

    def __init__(self, data):
        self.data = bytearray(data)

    def byte(self, a):
        return 1 << self.data[a]

    def word(self, lo, hi):
        return 1 << (self.data[lo] | self.data[hi] << 8)

    def load(self, addrs):
        out = 0
        for a in vsa.bits(addrs).tolist():
            out |= 1 << self.data[a]
        return out

    def store(self, addrs, values):
        self.data[_one(addrs)] = _one(values)


class Recorder(Exact):
    """One value per byte, recording each instruction's loads and stores in slot order."""

    def __init__(self, image):
        super().__init__(image)
        self.loads, self.stores = [], []

    def load(self, addrs):
        self.loads.append(_one(addrs))
        return super().load(addrs)

    def store(self, addrs, values):
        super().store(addrs, values)
        self.stores.append((_one(addrs), _one(values)))


def recorded(image, calls, volatile=(), limit=10000):
    """The certified-facts program of ``image`` run through ``calls`` (``[(pc, a)]``: each
    entered at ``pc`` with ``A`` holding ``a`` until it returns)."""
    mem = Recorder(image)
    insn, succ = collections.defaultdict(set), collections.defaultdict(set)
    acc = collections.defaultdict(set)
    last, cells, fetches = {}, collections.defaultdict(set), collections.defaultdict(set)
    stored = set()
    regs = [1 << v for v in [0, 0, 0, 0xFF, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0]]
    entries = []
    for pc, a in calls:
        entries.append(pc)
        regs[0] = 1 << a
        for b in ((RETURN - 1) >> 8, (RETURN - 1) & 0xFF):
            sp = int(vsa.bits(regs[3])[0])
            mem.store(1 << (0x100 + sp), 1 << b)
            regs[3] = 1 << ((sp - 1) & 0xFF)
        mem.stores.clear()
        for _ in range(limit):
            if pc == RETURN:
                break
            op = mem.data[pc]
            mn, mode = isa.OPCODES[op]
            insn[pc].add((mn, mode))
            for k in range(isa.MODE_LEN[mode]):
                if (pc + k) & 0xFFFF in stored:
                    fetches[(pc + k) & 0xFFFF].add(mem.data[(pc + k) & 0xFFFF])
            mem.loads, mem.stores = [], []
            [(_, targets, regs)] = vsa.step(op, pc, regs, mem)
            nxt = _one(targets)
            for i, a in enumerate(mem.loads):
                acc[(pc, False, i)].add(a)
            if mem.loads:
                last.setdefault(pc, set()).add(mem.loads[-1])
            for i, (a, v) in enumerate(mem.stores):
                acc[(pc, True, i)].add(a)
                stored.add(a)
                cells[a] |= {image[a], v}
            if nxt != RETURN:
                succ[pc].add(nxt)
            pc = nxt
        else:
            raise RuntimeError("call did not return")
    P = SimpleNamespace(
        volatile=[tuple(v) for v in volatile],
        stored=frozenset(stored),
        mem=bytes(image),
        memories=[bytes(image)],
        entries=entries,
        insn={pc: [{"mn": mn, "mode": md} for mn, md in sorted(fs)] for pc, fs in insn.items()},
        succ={pc: set(qs) for pc, qs in succ.items()},
        f=SimpleNamespace(
            cells=dict(cells),
            fetches=dict(fetches),
            states=[{(pc, False): frozenset(at) for pc, at in last.items()}],
            state_slots=None,
        ),
    )
    P.accesses = lambda pc: [
        (i, st, frozenset(at)) for (q, st, i), at in sorted(acc.items()) if q == pc
    ]
    P.graph = Graph.of_facts(P)
    return P


def facts_of(image, calls, limit=10000):
    """The certified facts (as awhbitahl's ``facts.Facts`` names them) of ``image`` run
    through ``calls`` (:func:`recorded`): executed instructions, edges, slots, accesses,
    index bases, fetches and cells."""
    P = recorded(image, calls, limit=limit)
    slots = {}
    for pc in P.insn:
        for i, st, at in P.accesses(pc):
            slots[(pc, st, i)] = set(at)
    accesses = collections.defaultdict(set)
    bases = collections.defaultdict(set)
    for (pc, st, i), at in slots.items():
        accesses[(pc, st)] |= at
        mode = P.insn[pc][0]["mode"]
        if mode in ("absx", "absy"):
            base = image[pc + 1] | image[pc + 2] << 8
            bases[(pc, st, i)] |= {(base, (a - base) & 0xFFFF) for a in at}
    return SimpleNamespace(
        executed=frozenset(P.insn),
        edges=frozenset((a, b) for a, bs in P.succ.items() for b in bs),
        slots=slots,
        accesses=dict(accesses),
        bases=dict(bases),
        fetches=P.f.fetches,
        cells=P.f.cells,
        states=P.f.states,
        state_slots=None,
        stored=P.stored,
    )


def lift_args(image, entries, stores=(), jumps=None):
    """``of_lift``'s arguments for the code reached from ``entries`` in ``image``: every
    instruction byte constant but those of ``stores`` (the addresses play writes), each
    ``JSR`` target a function that may define A, X and Y; ``jumps`` the targets of each
    patched jump."""
    jumps = dict(jumps or {})
    starts, todo, funcs = set(), list(entries), set()
    while todo:
        pc = todo.pop()
        if pc in starts:
            continue
        starts.add(pc)
        r = of(*isa.OPCODES[image[pc]])
        nxt = (pc + r.len) & 0xFFFF
        word = image[(pc + 1) & 0xFFFF] | image[(pc + 2) & 0xFFFF] << 8
        kind = r.ctrl[0]
        if kind == "br":
            off = image[(pc + 1) & 0xFFFF]
            todo += [nxt, (nxt + (off - 256 if off & 0x80 else off)) & 0xFFFF]
        elif kind == "jmp":
            todo += jumps.get(pc, [word])
        elif kind == "jsr":
            funcs.add(word)
            todo += [word, nxt]
        elif kind not in ("rts", "rti", "brk", "jam", "jmpind"):
            todo.append(nxt)
    constant = {a for pc in starts for a in range(pc, pc + of(*isa.OPCODES[image[pc]]).len)} - set(
        stores
    )
    funcs = [{"pc": f, "maydef": [0, 1, 2]} for f in sorted(funcs | set(entries))]
    return image, sorted(starts), constant, jumps, {}, funcs, list(entries)
