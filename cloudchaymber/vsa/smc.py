"""Static self-modifying-code analysis: which instructions can write each code byte, and
the values it can hold, by a flow-sensitive value-set fixpoint over :mod:`cloudchaymber.vsa`.

One joined state per instruction address and innermost pending return address; control flow
follows static targets, JSR/BRK return addresses, constant-written code bytes,
constant-installed interrupt vectors and the dynamic transfers runs took (docs/smc.md).
"""

import heapq
from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from typing import NamedTuple

import networkx as nx
import numpy as np

from .. import _native
from ..flow.graph import successors
from ..isa import MEM_MODES, MODE_LEN, OPCODES
from . import (
    EXEC,
    TAKEN,
    TOP8,
    TOP16,
    bits,
    from_bool,
    from_values,
    is_single,
    rot,
    step,
    template,
    word,
    writes,
)

__all__ = ["RETURN", "VECTORS", "Writer", "Cell", "SmcMap", "Patch", "analyze", "patches"]

#: The return address an entry's frame holds: the target of an exit's edge.
RETURN = 0x0000

_REGS = {"a": 0, "x": 1, "y": 2, "c": 8, "z": 9, "i": 10, "d": 11, "v": 13, "n": 14}
_CTRL = frozenset((0x20, 0x4C, 0x6C))
_MN = tuple(OPCODES[op][0] for op in range(256))
_MODE = tuple(OPCODES[op][1] for op in range(256))
_LEN = tuple(MODE_LEN[m] for m in _MODE)
_PUSH = {"PHA": 1, "PHP": 1, "PLA": -1, "PLP": -1}
#: The 6502's own IRQ/BRK and NMI vectors; RAM vectors an OS jumps through are the caller's.
VECTORS = (0xFFFE, 0xFFFA)


class Writer(NamedTuple):
    """A store site: every address it may write and every value it may store there."""

    targets: frozenset
    values: frozenset


class Cell(NamedTuple):
    """A written code byte: ``writers`` ``{pc: exact}`` (``exact``: the cell is the store's
    only target), ``values`` it may hold (exact unless ``data_dependent``: a writer stores a
    computed value), ``variants`` it may hold when executed, ``image`` byte, ``classes``."""

    writers: dict
    values: frozenset
    classes: frozenset
    insns: frozenset
    data_dependent: bool
    variants: frozenset
    image: int


class SmcMap(NamedTuple):
    """``starts`` ``{pc: opcodes}``, ``edges``, feasible ``branches``, ``writers``, and the
    unfollowed ``unresolved_stores`` ``[pc]``, ``unresolved_transfers`` ``{pc: targets}``,
    ``unresolved_opcodes`` ``{pc: opcodes}``; ``cells`` ``{addr: Cell}``, ``regs`` per pc;
    ``vectors``, interrupt ``handlers`` ``{entry: vectors}``, the handler ``chain``
    ``{(source entry, vector, handler)}`` and torn-vector ``hazards``
    ``[(first writer, vector, partner writer or None)]``."""

    starts: dict
    edges: set
    branches: dict
    writers: dict
    unresolved_stores: list
    unresolved_transfers: dict
    unresolved_opcodes: dict
    cells: dict
    regs: dict
    vectors: tuple
    handlers: dict
    chain: set
    hazards: list


class Patch(NamedTuple):
    """The byte ``offset`` of the instruction at ``pc``, a ``kind`` of :class:`Cell` ``classes``,
    that each of ``stores`` names alone: the ``values`` they put there, but for those that may
    store anything, and whether that is all of them (``complete``)."""

    pc: int
    offset: int
    kind: str
    stores: tuple
    values: frozenset
    complete: bool


class _Tables(NamedTuple):
    """A fixpoint's tables, value sets as bitmasks: ``values`` and ``executed`` functions of an
    address, ``data`` per address whether a computed value may be stored there."""

    starts: dict
    opcodes: dict
    branches: dict
    edges: Collection
    stores: dict
    unresolved: Collection
    transfers: dict
    values: Callable
    executed: Callable
    data: Sequence
    registers: dict
    handlers: dict
    chain: Collection
    exposed: Collection
    pairs: dict


class _State:
    """Register value sets, bytes written since entry ``ov``, the return addresses ``rets``
    ``{offset above SP: 16-bit set}`` pushed by JSR/BRK/entry and not yet popped, the vector
    bytes ``pend`` ``{(vector, byte): first writers}`` written without their partner, the
    entries ``ctx`` that reach the state and the flag origins ``fo`` ``{flag: (r, m0, m1)}``:
    the values of register ``r`` with which the flag may be 0 and 1."""

    __slots__ = ("regs", "ov", "rets", "pend", "ctx", "fo")

    def __init__(self, regs, ov, rets, pend, ctx, fo=None):
        self.regs, self.ov, self.rets, self.pend, self.ctx = regs, ov, rets, pend, ctx
        self.fo = fo or {}

    def __eq__(self, other):
        return (self.regs, self.ov, self.rets, self.pend, self.ctx, self.fo) == (
            other.regs,
            other.ov,
            other.rets,
            other.pend,
            other.ctx,
            other.fo,
        )

    __hash__ = None


def _join(s, t):
    """Pointwise union; a byte, return address or flag origin absent (or on another register)
    on either side is dropped, pending vector bytes and entries are kept from both."""
    pend = dict(s.pend)
    for k, v in t.pend.items():
        pend[k] = pend.get(k, frozenset()) | v
    fo = {}
    for f, (r, m0, m1) in s.fo.items():
        o = t.fo.get(f)
        if o is not None and o[0] == r:
            fo[f] = (r, m0 | o[1], m1 | o[2])
    return _State(
        tuple(x | y for x, y in zip(s.regs, t.regs)),
        {a: v | t.ov[a] for a, v in s.ov.items() if a in t.ov},
        {o: v | t.rets[o] for o, v in s.rets.items() if o in t.rets},
        pend,
        s.ctx | t.ctx,
        fo,
    )


def _refine(regs, fo, flag, value):
    """``(regs, fo)`` restricted to ``flag == value``: the origin register keeps the values
    giving ``value``, and the other flags of that register the values it still allows;
    ``None`` when no value remains."""
    o = fo.get(flag)
    if o is None:
        return regs, fo
    r, keep = o[0], o[1 + value]
    regs = list(regs)
    regs[r] &= keep
    if not regs[r]:
        return None
    out = dict(fo)
    for f, (q, m0, m1) in fo.items():
        if q == r:
            out[f] = (q, m0 & keep, m1 & keep)
            regs[f] &= bool(m0 & keep) | bool(m1 & keep) << 1
    return tuple(regs), out


def _carry(fo, wrote, new):
    """Flag origins after an instruction writing registers ``wrote`` with ``new`` origins."""
    out = {f: o for f, o in fo.items() if f not in wrote and o[0] not in wrote}
    out.update(new)
    return out


def _shift(rets, k, new=None):
    out = {o + k: v for o, v in rets.items() if 0 < o + k < 0xFF}
    if new:
        out.update(new)
    return out


class _Mem:
    """One instruction's view of memory: the state's overlay, else the global value set."""

    __slots__ = ("an", "pc", "node", "ov", "own", "stack", "pend", "ctx", "i0", "hidden", "limit")

    def __init__(self, an, node, st):
        self.an, self.node, self.pc, self.ov = an, node, node[0], st.ov
        self.own, self.stack = False, False
        self.pend, self.ctx, self.i0 = st.pend, st.ctx, bool(st.regs[10] & 1)
        self.hidden = an.unmapped.get(self.pc, 0)
        self.limit = None

    def byte(self, a):
        if self.hidden >> a & 1:
            return TOP8
        v = self.ov.get(a)
        if v is None:
            self.an.readers[a].add(self.node)
            return self.an.vs(a)
        return v

    def word(self, lo, hi):
        return word(self.byte(lo), self.byte(hi))

    def load(self, addrs):
        if is_single(addrs):
            return self.byte(addrs.bit_length() - 1)
        if addrs & self.hidden:
            return TOP8
        out = 0
        for a, v in self.ov.items():
            if addrs >> a & 1:
                out |= v
                addrs &= ~(1 << a)
        return out | self.an.gather(addrs, self.node) if addrs else out

    def store(self, addrs, vals):
        an = self.an
        if self.limit is not None:
            if addrs & ~self.limit:
                an.unresolved.add(self.pc)
            addrs &= self.limit
        if addrs != TOP16:
            addrs &= ~self.hidden
            if not addrs:
                return
        rec = an.stores.setdefault(self.pc, [0, 0, set()])
        rec[0] |= addrs
        rec[1] |= vals
        if addrs == TOP16:
            an.unresolved.add(self.pc)
            return
        if an.widen and not is_single(vals):
            vals = TOP8
        self.stack |= bool(addrs >> 0x100 & TOP8)
        if not self.own:
            self.ov, self.own = dict(self.ov), True
        if (addrs, vals) not in rec[2]:
            rec[2].add((addrs, vals))
            an.scatter(bits(addrs), vals)
        if is_single(addrs):
            self.ov[addrs.bit_length() - 1] = vals
        else:
            for a in [a for a in self.ov if addrs >> a & 1]:
                self.ov[a] |= vals
        if addrs & an.vmask:
            for a in bits(addrs & an.vmask).tolist():
                an.vector_store(self, a)


def _class(op, k):
    if k == 0:
        return "var"
    if op in _CTRL or _MODE[op] == "rel":
        return "ctrl"
    return "imm" if _MODE[op] == "imm" else "addr" if _MODE[op] in MEM_MODES else "var"


def _sets(d):
    return {k: frozenset(bits(m).tolist()) for k, m in d.items()}


def _registers(opts):
    """The 16 register value sets of an entry's ``opts``, unlisted ones any."""
    regs = [1] * 16
    regs[3] = TOP8
    for name, i in _REGS.items():
        v = opts.get(name)
        regs[i] = (TOP8 if i < 3 else 3) if v is None else from_values(set(v))
    return regs


class _Analysis:
    """The fixpoint's tables and worklist in Python, the reference of ``_native.NativeSmc``."""

    def __init__(self, image, sp, vectors, unmapped, stored, code, widen):
        self.image = image
        self.widen = widen
        self.code = code
        self.stored = stored
        self.unmapped = unmapped
        self.sp = sp
        self.vectors = tuple(vectors)
        self.vbase = {(v + k) & 0xFFFF: v for v in self.vectors for k in (0, 1)}
        self.vmask = from_values(set(self.vbase), 2) if self.vbase else 0
        self.handlers = defaultdict(set)
        self.taken = set()
        self.chain = set()
        self.pairs = defaultdict(set)
        self.exposed = set()
        self.written = {}
        self.readers = defaultdict(set)
        self.wide = {}
        self.vsm = np.zeros((0x10000, 0x100), bool)
        self.vsm[np.arange(0x10000), self.image] = True
        self.trust = self.vsm.copy()
        self.page = self.vsm.reshape((0x100, 0x100, 0x100)).any(1)
        self.data = np.zeros(0x10000, bool)
        self.states = {}
        self.work = []
        self.queued = set()
        self.starts = defaultdict(int)
        self.edges = set()
        self.branches = defaultdict(int)
        self.stores = {}
        self.unresolved = set()
        self.transfers = defaultdict(int)
        self.opcodes = defaultdict(int)
        self.executed = defaultdict(int)
        self.observed = defaultdict(int)

    def vs(self, a):
        return (1 << int(self.image[a])) | self.written.get(a, 0)

    def gather(self, addrs, node):
        """Union of the global value sets at the addresses in 16-bit set ``addrs``, read by
        ``node``: whole pages from the page summaries, the rest address by address."""
        raw = np.frombuffer(addrs.to_bytes(0x2000, "little"), np.uint8).reshape(0x100, 0x20)
        used, full = raw.any(1), (raw == 0xFF).all(1)
        self.wide[node] = self.wide.get(node, 0) | addrs
        out = self.page[full].any(0)
        part = np.flatnonzero(used & ~full)
        if part.size:
            offs = np.unpackbits(raw[part], axis=1, bitorder="little")
            out |= self.vsm[((part << 8)[:, None] + np.arange(0x100))[offs.astype(bool)]].any(0)
        return from_bool(out)

    def scatter(self, arr, vals):
        """Add ``vals`` to the global value sets at addresses ``arr``."""
        vb = bits(vals)
        grow = ~self.vsm[arr][:, vb].all(1)
        if is_single(vals):
            grow |= ~self.trust[arr, vb[0]]
            self.trust[arr, vb[0]] = True
        else:
            grow |= ~self.data[arr]
            self.data[arr] = True
        grown = arr[grow]
        if not grown.size:
            return
        self.vsm[grown[:, None], vb] = True
        self.page[(grown >> 8)[:, None], vb] = True
        for a in grown.tolist():
            self.written[a] = self.written.get(a, 0) | vals
            for k in self.readers[a]:
                self._enqueue(k)
        grown = from_values(grown, 2)
        for k, addrs in self.wide.items():
            if addrs & grown:
                self._enqueue(k)

    def _enqueue(self, node):
        if node not in self.queued:
            self.queued.add(node)
            heapq.heappush(self.work, node)

    def add(self, pc, st):
        """Join ``st`` into the state of ``pc`` for its innermost pending return address."""
        node = (pc, st.rets[min(st.rets)] if st.rets else -1)
        old = self.states.get(node)
        if old is not None:
            st = _join(old, st)
            if st == old:
                return
        self.states[node] = st
        self._enqueue(node)

    def seed(self, addr):
        """Enter ``addr`` in an unknown context: any registers, stack pointer and stack."""
        self.add(addr, _State(tuple(_registers({})), {}, {}, {}, frozenset()))

    def entry(self, addr, opts, vector=None):
        """Enter ``addr`` with registers ``opts`` under a ``call`` frame, or an interrupt
        frame whose pushes are a store site of ``vector`` (when given) of any byte."""
        regs = _registers(opts)
        sp, irq = self.sp, bool(opts.get("irq", False))
        regs[3] = 1 << sp
        ret = RETURN if irq else (RETURN - 1) & 0xFFFF
        frame = [1 << (ret >> 8), 1 << (ret & 0xFF)] + [TOP8] * irq
        ov = {}
        for k, v in enumerate(frame):
            a = 0x100 | ((sp + len(frame) - k) & 0xFF)
            ov[a] = v
            self.scatter(np.array([a]), v)
        if irq:
            regs[10] = 2
        if vector is not None:
            addrs = from_values([0x100 | ((sp + k) & 0xFF) for k in (1, 2, 3)], 2)
            rec = self.stores.setdefault(vector, [0, 0, set()])
            rec[0] |= addrs
            rec[1] |= TOP8
            self.scatter(bits(addrs), TOP8)
        self.add(addr, _State(tuple(regs), ov, {1 + irq: 1 << ret}, {}, frozenset((addr,))))

    def install(self, mem, v, sites):
        """Install the vector at ``v`` as ``mem`` sees it: constant pairs become interrupt
        entries and chain edges from ``mem``'s entries, data-dependent ones unresolved
        transfers of the writers ``sites``."""
        lo, hi = v, (v + 1) & 0xFFFF
        targets = mem.word(lo, hi)
        if self.data[lo] or self.data[hi]:
            for pc in sites:
                self.transfers[pc] |= targets
            return
        for h in bits(targets).tolist():
            self.chain.update((e, v, h) for e in mem.ctx)
            self.handler(h, v)

    def handler(self, h, v):
        self.interrupt(h, v)
        self.handlers[h].add(v)

    def interrupt(self, h, v):
        """Enter ``h`` in interrupt context through vector ``v``."""
        if self.code[h] and (h, v) not in self.taken:
            self.taken.add((h, v))
            self.entry(h, {"irq": True}, v)

    def vector_store(self, mem, a):
        """A store to vector byte ``a``: completes a pending pair, updates a pair whose partner
        was written on the path, or leaves the byte pending its partner."""
        v = self.vbase[a]
        k = a - v & 0xFFFF
        mem.pend = dict(mem.pend)
        firsts = mem.pend.pop((v, 1 - k), None)
        if firsts is not None:
            for f in firsts:
                self.pairs[(f, v)].add(mem.pc)
        elif (v + 1 - k) & 0xFFFF not in mem.ov:
            mem.pend[(v, k)] = mem.pend.get((v, k), frozenset()) | {mem.pc}
            if not mem.i0:
                return
            self.exposed.add((mem.pc, v))
        self.install(mem, v, (mem.pc,))

    def release(self, mem, exposed):
        """Install the pending vectors of ``mem`` where an interrupt may be taken (``exposed``)
        or at an exit."""
        for (v, _), firsts in mem.pend.items():
            if exposed:
                self.exposed.update((f, v) for f in firsts)
            self.install(mem, v, firsts)

    def const(self, mem, a):
        """Values of byte ``a`` from the image or constant stores; none once a computed
        value may be stored there."""
        self.readers[a].add(mem.node)
        return 0 if self.data[a] else mem.byte(a) & from_bool(self.trust[a])

    def _word(self, mem, lo, hi):
        return word(self.const(mem, lo), self.const(mem, hi))

    def computed(self, op, mem):
        """Whether an address byte of ``op`` (its operand, or the pointer that names) may hold
        a computed value."""
        cells = [(mem.pc + k) & 0xFFFF for k in range(1, _LEN[op])]
        if _MODE[op] in ("indx", "indy"):
            zp = bits(mem.byte(cells[0]))
            if _MODE[op] == "indx":
                zp = np.add.outer(zp, bits(self.states[mem.node].regs[1])).ravel()
            cells += np.unique(np.add.outer(zp, (0, 1)) & 0xFF).tolist()
        for a in cells:
            self.readers[a].add(mem.node)
        return any(self.data[a] for a in cells)

    def _follow(self, kind, pc, st, mem):
        """Targets of a ``kind`` transfer built from constants only, and the new ``rets``."""
        rets, a1, a2 = st.rets, (pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF
        if kind == "br":
            offs = (bits(self.const(mem, a1)) ^ 0x80) - 0x80
            return from_values((pc + 2 + offs) & 0xFFFF, 2), rets
        if kind == "jmp":
            return self._word(mem, a1, a2), rets
        if kind == "jsr":
            return self._word(mem, a1, a2), _shift(rets, 2, {1: 1 << a2})
        if kind == "jmpind":
            out = 0
            for p in bits(self._word(mem, a1, a2)).tolist():
                out |= self._word(mem, p, (p & 0xFF00) | ((p + 1) & 0xFF))
            return out, rets
        if kind == "brk":
            return self._word(mem, 0xFFFE, 0xFFFF), _shift(rets, 3, {2: 1 << a2})
        if kind == "rts":
            return rot(rets.get(1, 0), 1, 2), _shift(rets, -2)
        if kind == "rti":
            return rets.get(2, 0), _shift(rets, -3)
        return 0, rets

    def process(self, node):
        pc, st = node[0], self.states[node]
        mem = _Mem(self, node, st)
        if st.pend and mem.i0:
            self.release(mem, True)
        if not self.code[pc]:
            regs = _registers({})
            regs[3] = st.regs[3]
            out = _State(tuple(regs), st.ov, st.rets, mem.pend, st.ctx, frozenset())
            self.execute(node, out, _RTS)
            return
        ops = mem.byte(pc)
        self.starts[pc] |= ops
        ok = self.const(mem, pc)
        if ops & ~ok:
            self.opcodes[pc] |= ops & ~ok
        for op in bits(ok).tolist():
            self.execute(node, st, op)

    def execute(self, node, st, op):
        """Run ``op`` at ``node`` from ``st`` and add its successors' states."""
        pc = node[0]
        mem = _Mem(self, node, st)
        kind = template(op).ctrl[0]
        if self.stored is not None and kind == "next" and _MODE[op] in MEM_MODES:
            if self.computed(op, mem):
                mem.limit = self.stored.get(pc, 0)
        self.executed[pc] |= 1 << op
        for k in range(1, _LEN[op]):
            self.executed[(pc + k) & 0xFFFF] |= mem.byte((pc + k) & 0xFFFF)
        origins = {}
        succ = step(op, pc, list(st.regs), mem, origins)
        fo = _carry(st.fo, writes(op), origins)
        if kind == "next":
            d = _PUSH.get(_MN[op], 0)
            follow = None
            rets = _shift(st.rets, d) if d or not mem.stack else {}
            if 3 in writes(op) and not d:
                rets = {}
        else:
            follow, rets = self._follow(kind, pc, st, mem)
        vjmp = kind == "jmpind" and any(
            p in self.vectors
            for p in bits(self._word(mem, (pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF)).tolist()
        )
        for flag, targets, regs in succ:
            if flag != EXEC:
                ctrl = template(op).ctrl
                cut = _refine(regs, fo, ctrl[1], ctrl[2] ^ (flag != TAKEN))
                if cut is None:
                    continue
                regs, sfo = cut
                self.branches[pc] |= flag
            else:
                sfo = fo
            if follow is not None and (kind != "br" or flag == TAKEN):
                if targets & ~follow:
                    self.transfers[pc] |= targets & ~follow
                targets &= follow | self.observed.get(pc, 0)
            if kind in ("rts", "rti") and targets >> RETURN & 1:
                self.edges.add((pc, RETURN))
                targets &= ~(1 << RETURN)
                self.release(mem, False)
            out = _State(tuple(regs), mem.ov, rets, mem.pend, mem.ctx, sfo)
            for t in bits(targets).tolist():
                self.edges.add((pc, t))
                self.add(
                    t,
                    (
                        _State(out.regs, out.ov, rets, out.pend, frozenset((t,)), sfo)
                        if vjmp
                        else out
                    ),
                )

    def observe(self, src, dst):
        self.observed[src] |= 1 << dst

    def started(self, a):
        return a in self.starts

    def run(self, n):
        """``(taken, waiting)`` after at most ``n`` instructions."""
        for k in range(n):
            if not self.work:
                return k, 0
            node = heapq.heappop(self.work)
            self.queued.discard(node)
            self.process(node)
        return n, len(self.work)

    def image_handlers(self):
        """Make each vector's image value an interrupt entry once it is analysed code."""
        new = False
        for v in self.vectors:
            h = int(self.image[v]) | int(self.image[(v + 1) & 0xFFFF]) << 8
            if h in self.starts and v not in self.handlers.get(h, ()):
                self.handler(h, v)
                new = True
        return new

    def tables(self):
        """The tables :func:`_result` reads."""
        regs = {}
        for (pc, _), st in self.states.items():
            old = regs.get(pc)
            regs[pc] = st.regs if old is None else tuple(x | y for x, y in zip(old, st.regs))
        return _Tables(
            self.starts,
            self.opcodes,
            self.branches,
            self.edges,
            {pc: (t, v) for pc, (t, v, _) in self.stores.items()},
            self.unresolved,
            self.transfers,
            self.vs,
            lambda a: self.executed[a],
            self.data,
            regs,
            self.handlers,
            self.chain,
            self.exposed,
            self.pairs,
        )


class _Native:
    """:class:`_Analysis` on ``_native.NativeSmc``; :class:`ArithmeticError` at a state only the
    reference follows."""

    def __init__(self, image, sp, vectors, unmapped, stored, code, widen):
        masks = sorted(set(unmapped.values()) | {0})
        index = np.zeros(0x10000, np.uint8)
        for pc, m in unmapped.items():
            index[pc] = masks.index(m)
        self.an = _native.NativeSmc(
            image.tobytes(),
            sp,
            list(vectors),
            index.tobytes(),
            [m.to_bytes(0x2000, "little") for m in masks],
            (
                None
                if stored is None
                else {p: m.to_bytes(0x2000, "little") for p, m in stored.items()}
            ),
            code.tobytes(),
            widen,
        )
        self.observe, self.interrupt = self.an.observe, self.an.interrupt
        self.started, self.run = self.an.started, self.an.run
        self.image_handlers = self.an.image_handlers

    def seed(self, addr):
        self.an.enter_unknown(addr, _packed({}))

    def entry(self, addr, opts):
        self.an.enter(addr, _packed(opts), bool(opts.get("irq", False)))

    def tables(self):
        got = self.an.tables()
        for name in ("values", "executed"):
            raw = got[name]
            got[name] = lambda a, raw=raw: int.from_bytes(raw[32 * a : 32 * a + 32], "little")
        return _Tables(**got)


def _packed(opts):
    return [m.to_bytes(32, "little") for m in _registers(opts)]


def _result(an, image, vectors):
    """The :class:`SmcMap` of the :class:`_Tables` ``an`` over ``image``."""
    starts = _sets(an.starts)
    cover = defaultdict(set)
    for pc, ops in starts.items():
        for op in ops:
            for k in range(_LEN[op]):
                cover[(pc + k) & 0xFFFF].add((pc, op, k))
    for a in ((v + k) & 0xFFFF for v in vectors for k in (0, 1)):
        cover[a].add((-1, -1, -1))
    unresolved = set(an.unresolved)
    stores = {pc: tv for pc, tv in an.stores.items() if tv[0] != TOP16}
    wanted = from_values(np.fromiter(cover, np.int64, len(cover)), 2)
    hits = defaultdict(dict)
    for pc, (t, _) in stores.items():
        exact = is_single(t) and pc not in unresolved
        for a in bits(t & wanted).tolist():
            hits[a][pc] = exact
    cells = {
        a: Cell(
            w,
            frozenset(bits(an.values(a)).tolist()),
            frozenset("ctrl" if k < 0 else _class(op, k) for _, op, k in cover[a]),
            frozenset((pc, op) for pc, op, k in cover[a] if k >= 0),
            bool(an.data[a]),
            frozenset(bits(an.executed(a)).tolist()),
            int(image[a]),
        )
        for a, w in hits.items()
    }
    names = dict(_REGS, sp=3)
    return SmcMap(
        starts,
        set(an.edges),
        dict(an.branches),
        {
            pc: Writer(frozenset(bits(t).tolist()), frozenset(bits(v).tolist()))
            for pc, (t, v) in stores.items()
        },
        sorted(an.unresolved),
        _sets(an.transfers),
        _sets(an.opcodes),
        cells,
        {
            pc: {n: frozenset(bits(r[i]).tolist()) for n, i in names.items()}
            for pc, r in an.registers.items()
        },
        tuple(vectors),
        {h: frozenset(v) for h, v in an.handlers.items()},
        set(an.chain),
        sorted(
            (f, v, p) for f, v in an.exposed for p in sorted(an.pairs.get((f, v), ())) or [None]
        ),
    )


def _ranges_mask(ranges):
    m = 0
    for lo, hi in ranges:
        m |= (1 << hi) - (1 << lo)
    return m


_RTS = 0x60
_ENGINES = (_Native, _Analysis)
#: The instructions between two progress updates.
_BATCH = 256


def analyze(
    mem,
    entries,
    *,
    edges=(),
    interrupts=(),
    executed=None,
    unmapped=None,
    stores=None,
    code=None,
    widen=False,
    sp=0xFD,
    vectors=VECTORS,
    progress=False,
):
    """:class:`SmcMap` of the program in 64K ``mem`` entered at ``entries``.

    ``entries``: addresses or ``{addr: {"a": values, ..., "irq": bool}}`` (unlisted registers may
    hold anything), run with SP ``sp`` under a ``call`` (or interrupt) frame whose return exits to
    :data:`RETURN`. The runs' oracle inputs: ``edges`` ``(source, target)`` resolve unresolved
    transfers (each followed with the state at its source), ``interrupts`` ``(vector, handler)``
    are entered in interrupt context, and the ``executed`` addresses (bool [65536]) and the edge
    and interrupt targets still unreached are then entered in an unknown context. Handlers that
    constant pairs install at ``vectors``, and image vector values that are code, are entered in
    interrupt context. ``unmapped`` ``{pc: ((lo, hi), ...)}`` are the half-open address ranges that
    are not memory to the instruction at ``pc`` (device registers, a bank switched out): it stores
    nothing there and may load any byte. ``stores`` ``{pc: addresses}``, when given, are the
    addresses runs stored to: a store whose operand or pointer a computed value may patch then
    writes only there, and is in ``unresolved_stores`` when it may write elsewhere. ``code`` (bool
    [65536]), when given, are the program's instructions: each is entered as the ``executed`` ones
    are, and any other address is a routine ``mem`` lacks (a ROM's), which returns at once with its
    registers and flags unknown and memory as it was. ``widen`` takes a byte a computed value may
    be stored to as holding any value, which bounds the work on a large program.
    """
    image = np.asarray(mem, np.uint8)
    inside = np.ones(0x10000, bool) if code is None else np.asarray(code, bool)
    given = {tuple(r) for r in (unmapped or {}).values()}
    masks = {ranges: _ranges_mask(ranges) for ranges in given}
    hidden = {pc: masks[tuple(r)] for pc, r in (unmapped or {}).items()}
    items = dict(entries) if isinstance(entries, dict) else dict.fromkeys(entries)
    seeds = set() if executed is None else set(np.flatnonzero(executed).tolist())
    seeds |= {t for _, t in set(edges) | set(interrupts) if t != RETURN}
    if code is not None:
        seeds = set(np.flatnonzero(inside).tolist())
    stored = None if stores is None else {pc: from_values(set(a), 2) for pc, a in stores.items()}
    for kind in _ENGINES:
        an = kind(image, sp, vectors, hidden, stored, inside, widen)
        try:
            _fixpoint(an, image, items, edges, interrupts, seeds, progress)
        except ArithmeticError:
            continue
        return _result(an.tables(), image, vectors)
    raise AssertionError("the reference follows every state")


def _roots(image, addrs):
    """The least set of ``addrs`` whose static flow over ``addrs`` reaches them all: the lowest
    address of each strongly connected part that no other part flows into."""
    graph = nx.DiGraph()
    graph.add_nodes_from(addrs)
    for a in addrs:
        succ, _, callee = successors(image, a)
        targets = [t for _, t in succ] + ([] if callee is None else [callee])
        graph.add_edges_from((a, t) for t in targets if t in graph)
    parts = nx.condensation(graph)
    return sorted(min(parts.nodes[c]["members"]) for c, d in parts.in_degree() if not d)


def _fixpoint(an, image, entries, edges, interrupts, seeds, progress):
    """Enter and run the program on the tables ``an``."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    for addr, opts in entries.items():
        an.entry(addr, opts or {})
    for src, dst in edges:
        an.observe(src, dst)
    for v, h in sorted(interrupts):
        an.interrupt(h, v)

    def run(pbar):
        while True:
            taken, waiting = an.run(_BATCH)
            pbar.total = pbar.n + taken + waiting
            pbar.update(taken)
            if not waiting and not an.image_handlers():
                return

    with tqdm(desc="smc", unit="insn", disable=not progress) as pbar:
        run(pbar)
        while missing := [a for a in sorted(seeds) if not an.started(a)]:
            for a in _roots(image, missing):
                an.seed(a)
            run(pbar)


def patches(smc, mem, starts):
    """The :class:`Patch` es of the instructions of ``mem`` at ``starts``, by address, that
    ``smc`` (:func:`analyze`) found."""
    out = []
    for pc in sorted(starts):
        op = int(mem[pc])
        for k in range(_LEN[op]):
            cell = smc.cells.get(pc + k)
            stores = sorted(q for q, exact in cell.writers.items() if exact) if cell else ()
            if stores:
                known = [v for q in stores if len(v := smc.writers[q].values) < 0x100]
                values, complete = frozenset().union(*known), len(known) == len(stores)
                out.append(Patch(pc, k, _class(op, k), tuple(stores), values, complete))
    return out
