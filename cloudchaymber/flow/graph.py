"""The program graphs the dataflow solver runs over (docs/flow.md, *Graphs*).

A :class:`Graph` holds nodes, each node's forms, its successors, the entries, the calls (a
call node's callees and return node), the returns and each callee's ``maydef`` registers.
"""

from __future__ import annotations

import collections
import functools
import itertools
from functools import cached_property

import networkx as nx
import numpy as np

from .. import isa
from ..vsa import EXEC, FALLTHRU, TAKEN

from .lattice import Bits
from .semantics import of, role
from .solve import solve

RETURNS = ("rts", "rti")

__all__ = [
    "ANY",
    "COPY",
    "LEN",
    "STOPS",
    "Graph",
    "UnionFind",
    "branch_target",
    "callee_writes",
    "control_dependence",
    "control_operands",
    "copies",
    "flow_writes",
    "inductions",
    "instruction_bytes",
    "is_jump",
    "operand",
    "register_bits",
    "return_edges",
    "store_bytes",
    "stored_first",
    "successors",
]

#: The bit of :func:`flow_writes` past the registers': code the graph does not hold is reached.
ANY = 8
#: Each opcode's length.
LEN = np.array([isa.length(op) for op in range(256)], np.int64)
_JAM = frozenset(op for op, (mn, _) in isa.OPCODES.items() if mn == "JAM")
_EXIT = frozenset((0x00, 0x40, 0x60, 0x6C)) | _JAM
_JMP, _JSR, _RTS = 0x4C, 0x20, 0x60
#: Opcodes after which control never reaches the next instruction: the exits and ``JMP``.
STOPS = _EXIT | {_JMP}
_SPANS = {"abs": 1, "zp": 1, "absx": 0x100, "absy": 0x100, "zpx": 0x100, "zpy": 0x100}
_CONTROL = np.array([isa.is_branch(op) or op in (_JMP, _JSR, 0x6C) for op in range(256)])


def branch_target(pc, opd):
    """The taken target of a branch at ``pc`` of offset ``opd``, None where it is unknown."""
    return None if opd is None else (pc + 2 + (opd - 256 if opd > 127 else opd)) & 0xFFFF


def operand(mem, pc, n, fixed):
    """The operand of an ``n``-byte instruction at ``pc``, None where a byte is not ``fixed``."""
    if n == 1 or not all(fixed(pc + k) for k in range(1, n)):
        return None
    return mem[pc + 1] if n == 2 else mem[pc + 1] | mem[pc + 2] << 8


class Graph:  # pylint: disable=too-many-instance-attributes
    """Nodes in order with their ``forms`` and ``succ``; ``entries``; ``calls`` ``{node:
    (callees, return node)}``; ``rets`` ``{node: callees}``; ``maydef`` ``{callee: regs}``."""

    def __init__(
        self, nodes, succ, entries, forms=None, calls=None, rets=None, maydef=None
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.nodes = list(nodes)
        self.succ = succ
        self.entries = list(entries)
        self.forms = forms if forms is not None else {}
        self.calls = calls or {}
        self.rets = rets or {}
        self.maydef = maydef or {}
        self.exits = frozenset()
        self.copy_places = {}

    def reversed(self):
        """The graph of the reversed edges (calls as edges, each node's a set), every node an
        entry."""
        pred = collections.defaultdict(set)
        for n in self.nodes:
            for q in self.out(n):
                pred[q].add(n)
        return Graph(self.nodes, pred, self.nodes, self.forms)

    def out(self, n):
        """Every node ``n`` leads to: its successors, then a call's callees and return node."""
        if n in self.calls:
            callees, ret = self.calls[n]
            return [*self.succ.get(n, ()), *callees, ret]
        return self.succ.get(n, ())

    @cached_property
    def pred(self):
        """``{node: [node]}``: the nodes leading to each (:meth:`out`)."""
        pred = collections.defaultdict(list)
        for n in self.nodes:
            for q in self.out(n):
                pred[q].append(n)
        return pred

    @cached_property
    def rpo(self):
        """The nodes in reverse postorder of a depth-first walk from each entry (every entry a
        root), those it misses after them in node order."""
        order, seen = [], set(self.entries)
        for h in self.entries:
            stack = [(h, iter(self.out(h)))]
            while stack:
                n, it = stack[-1]
                q = next(it, None)
                if q is None:
                    order.append(n)
                    stack.pop()
                elif q not in seen:
                    seen.add(q)
                    stack.append((q, iter(self.out(q))))
        return order[::-1] + [n for n in self.nodes if n not in seen]

    @cached_property
    def index(self):
        """``{node: position in rpo}``."""
        return {n: i for i, n in enumerate(self.rpo)}

    @cached_property
    def heads(self):
        """The loop heads: targets of an edge from no earlier node in :attr:`rpo`."""
        ix = self.index
        return frozenset(q for n in self.nodes for q in self.out(n) if q in ix and ix[q] <= ix[n])

    def block(self, n):
        """The straight run through node ``n``: back while each node is its one predecessor's
        one successor, then on likewise, a cycle once round."""
        pred = self.pred

        def straight(a, b):
            return list(self.out(a)) == [b] and pred.get(b) == [a]

        head = n
        while len(pred.get(head, ())) == 1 and straight(pred[head][0], head):
            head = pred[head][0]
            if head == n:
                break
        run, q = [head], head
        while len(self.out(q)) == 1 and straight(q, self.out(q)[0]):
            q = self.out(q)[0]
            if q == head:
                break
            run.append(q)
        return run

    @cached_property
    def blocks(self):
        """``{head: [node]}``: the straight runs (:meth:`block`) covering the nodes."""
        out, seen = {}, set()
        for n in self.nodes:
            if n not in seen:
                run = self.block(n)
                seen.update(run)
                out.setdefault(run[0], run)
        return out

    @classmethod
    def of_lift(
        cls, image, starts, constant, jumps, sets, funcs, entries
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        """``(graph, consts)`` of a lift: its instruction ``starts`` decoded from ``image``, a
        byte not ``constant`` taking the opcodes ``sets`` gives it (unknown where none), the
        computed transfers ``jumps``; each ``JSR`` a call returning past it, ``funcs``'
        ``maydef``; ``consts`` the instructions' ``constant`` bytes."""
        mem, constant, jumps = bytes(image), frozenset(constant), dict(jumps or {})
        forms, succ, calls, consts = {}, {}, {}, {}
        for pc in sorted(starts):
            ops = [mem[pc]] if pc in constant else sorted((sets or {}).get(pc, ()))
            got, nxt = [], []
            for op in ops or [mem[pc]]:
                r = role(op)
                opd = operand(mem, pc, r.len, constant.__contains__)
                form = (r.mn, r.mode, opd) if ops else ("?", "impl", None)
                got.append(form)
                consts.update((a, mem[a]) for a in range(pc, pc + r.len) if a in constant)
                if r.ctrl[0] == "jsr" and ops:
                    targets = [opd] if opd is not None and pc not in jumps else jumps.get(pc, [])
                    calls[pc] = (sorted(set(targets)), (pc + 3) & 0xFFFF)
                    continue
                nxt += (
                    _flow(pc, r, opd, jumps) if ops else [(pc + r.len) & 0xFFFF, *jumps.get(pc, ())]
                )
            forms[pc], succ[pc] = sorted(set(got)), sorted(set(nxt))
        may = collections.defaultdict(set)
        for fn in funcs:
            regs = fn.get("maydef")
            may[fn["pc"]] |= {0, 1, 2} if regs is None else {r for r in regs if r < 3}
        g = cls(sorted(forms), succ, sorted(set(entries)), forms, calls, {}, dict(may))
        g.rets = _returns(g, jumps)
        return g, consts

    @classmethod
    def of_code(cls, mem, starts, entries=(), *, patched=(), jumps=None):
        """The graph of the instructions at ``starts`` of ``mem`` (:meth:`of_lift`), its
        ``patched`` bytes and the operands of the transfers ``jumps`` names unknown; a transfer
        of no known target leads to None, which has no forms."""
        starts = frozenset(starts)
        jumps = {pc: ts for pc, ts in (jumps or {}).items() if pc in starts}
        held = {pc + k for pc in jumps for k in range(1, role(mem[pc]).len)}
        constant = set(range(0x10000)).difference(patched, held)
        g, _ = cls.of_lift(mem, starts, constant, jumps, {}, [], entries)
        for pc, [(mn, mode, opd), *_] in g.forms.items():
            kind = of(mn, mode).ctrl[0]
            if jumps.get(pc) or kind == "next":
                continue
            if pc in jumps or kind == "jmpind" or opd is None and kind in ("br", "jmp", "jsr"):
                if pc in g.calls:
                    g.calls[pc] = [None], g.calls[pc][1]
                else:
                    g.succ[pc] = [*g.succ[pc], None]
        return g

    @classmethod
    def of_facts(cls, P):
        """The certified runs' graph of program ``P`` (docs/flow.md, *Programs*): each
        executed instruction in each form its fetches held, over the executed edges, its
        ``exits`` the instructions ending a call (``RTS``, ``RTI``, ``BRK``) with no edge."""
        forms = {}
        for pc, fs in P.insn.items():
            got = []
            for v in fs:
                n = isa.MODE_LEN[v["mode"]]
                got.append((v["mn"], v["mode"], operand(P.mem, pc, n, lambda a: a not in P.stored)))
            forms[pc] = sorted(set(got))
        succ = {pc: sorted(qs) for pc, qs in P.succ.items()}
        g = cls(list(P.insn), succ, list(P.entries), forms)
        g.exits = frozenset(
            pc
            for pc, v in P.insn.items()
            if not P.succ.get(pc) and of(v[0]["mn"], v[0]["mode"]).ctrl[0] in (*RETURNS, "brk")
        )
        return g

    def called(self):
        """This graph of executed edges with its calls modelled: each ``JSR`` of one executed
        target a call of it returning past it, each ``RTS`` its bodies reach a return, where
        every edge the runs take from each such return reaches a return node of a caller of a
        callee reaching it (else that callee's calls stay edges); each callee's ``maydef`` the
        registers its body and its callees' may write."""
        forms, succ = self.forms, self.succ

        def ctrl(pc):
            kinds = {of(mn, mode).ctrl[0] for mn, mode, _ in forms.get(pc, ())}
            return kinds.pop() if len(kinds) == 1 else None

        rts = {pc for pc in self.nodes if ctrl(pc) == "rts"}
        calls = {
            pc: ([opd], (pc + 3) & 0xFFFF)
            for pc in self.nodes
            if ctrl(pc) == "jsr"
            and len(forms[pc]) == 1
            and (opd := forms[pc][0][2]) is not None
            and list(succ.get(pc, ())) == [opd]
        }
        while True:
            g = Graph(
                self.nodes,
                {pc: [] if pc in rts or pc in calls else qs for pc, qs in succ.items()},
                self.entries,
                forms,
                calls,
            )
            g.rets = _returns(g, {})
            if any(pc not in rts for pc in g.rets):
                bad = {f for pc in g.rets if pc not in rts for f in g.rets[pc]}
            else:
                bad = {
                    f
                    for pc, fs in g.rets.items()
                    if not set(succ.get(pc, ()))
                    <= {calls[q][1] for q in calls if calls[q][0][0] in fs}
                    for f in fs
                }
            if not bad:
                break
            calls = {q: c for q, c in calls.items() if c[0][0] not in bad}
        for pc in rts - set(g.rets):
            g.succ[pc] = list(succ.get(pc, ()))
        g.maydef = callee_writes(g)
        g.exits = self.exits
        return g

    @classmethod
    def of_ir(cls, fn):
        """The block graph of lifted function ``fn`` (``fn["blocks"]``, :mod:`.cgen.emit`):
        a block falls through to the next unless it ends in a branch, a return, an indirect
        branch (to its table's blocks), a call that never returns or a trap."""
        blocks = fn["blocks"]
        succ = {}
        for b, blk in enumerate(blocks):
            nxt, ends = [], False
            for op in blk["ops"]:
                name = op[0]
                if name in ("BRANCH", "CBRANCH"):
                    nxt.append(op[3])
                    if name == "BRANCH":
                        ends = True
                        break
                elif name == "BRANCHIND":
                    nxt += [blk_ for _, blk_ in fn["tables"][op[3]]]
                    ends = True
                    break
                elif name == "RETURN" or (
                    name == "CALLOTHER" and op[3] not in ("codechk", "objchk")
                ):
                    ends = True
                    break
            if not ends:
                nxt.append(b + 1)
            succ[b] = [q for q in nxt if q < len(blocks)]
        return cls(range(len(blocks)), succ, [0] if blocks else [])


def _flow(pc, r, opd, jumps):
    """The successors of an instruction of role ``r`` at ``pc`` but calls and returns."""
    more = list(jumps.get(pc, ()))
    kind = r.ctrl[0]
    if kind == "br":
        return [(pc + 2) & 0xFFFF, *([] if opd is None else [branch_target(pc, opd)]), *more]
    if kind == "jmp":
        return [opd] if opd is not None else more
    if kind in ("jmpind", "jsr", "rts", "rti", "brk", "jam"):
        return more
    return [(pc + r.len) & 0xFFFF]


def _returns(g, jumps):
    """Per return instruction (no computed transfer) the callees whose bodies reach it."""
    rets = collections.defaultdict(set)
    for f in {f for callees, _ in g.calls.values() for f in callees}:
        seen, todo = {f}, [f]
        while todo:
            pc = todo.pop()
            if pc not in g.forms:
                continue
            if pc not in jumps and any(
                of(mn, mode).ctrl[0] in RETURNS for mn, mode, _ in g.forms[pc]
            ):
                rets[pc].add(f)
            nxt = [g.calls[pc][1]] if pc in g.calls else g.succ.get(pc, ())
            for q in nxt:
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
    return dict(rets)


def flow_writes(g, own):
    """``{node: bits}``: the registers (A 1, X 2, Y 4) the nodes each node of ``g`` leads to,
    calls entered and returned from, may write, itself included; an instruction of unknown
    opcode any, a node with no forms any and the bit :data:`ANY`, but one ``own`` gives bits."""
    out = {n: g.out(n) for n in g.nodes}
    gen = dict(own)
    for n in {*out, *itertools.chain(*out.values())} - own.keys():
        fs = g.forms.get(n)
        regs = {
            r for mn, mode, _ in fs or () for r in ("AXY" if mn == "?" else of(mn, mode).writes)
        }
        gen[n] = register_bits(regs) if fs else ANY | register_bits("AXY")
    whole = Graph(gen, out, ())
    return solve(whole, Bits, lambda _, s: [(None, s)], gen, "backward").IN


def register_bits(names):
    """The bits (A 1, X 2, Y 4) of the registers among ``names``."""
    return sum(1 << i for i, r in enumerate("AXY") if r in names)


def callee_writes(g):
    """``{callee: registers}`` of ``g``'s calls: the indexes (A 0, X 1, Y 2) of the registers
    an instruction its body reaches, or a callee it calls, may write (:func:`flow_writes`)."""
    may = flow_writes(g, {})
    return {f: set(Bits.members(may[f] & ~ANY)) for callees, _ in g.calls.values() for f in callees}


class UnionFind:
    """Union-find with offsets: ``find(v)`` is ``(root, d)`` with ``v`` at offset ``d`` of the
    root's region; ``union(a, b, d)`` places ``b`` at offset ``d`` of ``a``."""

    def __init__(self):
        self.parent = {}

    def find(self, v):
        """``(root, offset)`` of ``v``."""
        p, d = self.parent.get(v, (v, 0))
        if p == v:
            return v, 0
        r, e = self.find(p)
        self.parent[v] = (r, d + e)
        return r, d + e

    def union(self, a, b, d=0):
        """Merge; False when ``b`` is already in ``a``'s region at another offset."""
        (ra, da), (rb, db) = self.find(a), self.find(b)
        if ra == rb:
            return db - da == d
        if da + d - db >= 0:
            self.parent[rb] = (ra, da + d - db)
        else:
            self.parent[ra] = (rb, db - da - d)
        return True

    def groups(self, items):
        """``{root: {item: offset}}`` over ``items``."""
        out = collections.defaultdict(dict)
        for v in items:
            r, d = self.find(v)
            out[r][v] = d
        return dict(out)


def successors(m, a, op=None):
    """``([(kind, target)], jump_target, callee)`` static flow of the instruction at ``a`` of
    the 64K image ``m``, kinds those of :func:`.vsa.step`: a branch goes to its ``FALLTHRU``
    and ``TAKEN`` targets, ``JMP abs`` to its target, ``JSR`` and the others to the next
    instruction (``JSR`` naming its callee); an exit has none. ``op`` decodes the
    instruction as that opcode in place of ``m[a]`` (a self-modified opcode's form), its
    operand still ``m``'s bytes."""
    op = int(m[a]) if op is None else int(op)
    nxt = (a + int(LEN[op])) & 0xFFFF
    lo = int(m[(a + 1) & 0xFFFF])
    word = lo | int(m[(a + 2) & 0xFFFF]) << 8
    if isa.is_branch(op):
        t = (nxt + isa.s8(lo)) & 0xFFFF
        return [(FALLTHRU, nxt), (TAKEN, t)], t, None
    if op == _JMP:
        return [(EXEC, word)], word, None
    if op in _EXIT:
        return [], None, None
    return [(EXEC, nxt)], None, word if op == _JSR else None


def is_jump(kind, jump):
    """Whether successor ``kind`` of an instruction with ``jump`` target (:func:`successors`)
    transfers control (a taken branch or ``JMP``) rather than falling through."""
    return kind == TAKEN or (kind == EXEC and jump is not None)


def _bytes(mem):
    """``mem`` (an array, sequence or buffer of 65536 bytes) as an array."""
    if isinstance(mem, (np.ndarray, list, tuple)):
        return np.asarray(mem)
    return np.frombuffer(mem, np.uint8)


def _cover(m, pcs, first):
    """bool [65536]: bytes ``first`` onward of the instructions at ``pcs``, wrapping."""
    n = LEN[m[pcs]]
    out = np.zeros(0x10000, bool)
    for i in range(first, 3):
        out[(pcs + i)[n > i] & 0xFFFF] = True
    return out


def instruction_bytes(mem, starts, fetches=None):
    """bool [65536]: every byte of the instructions starting where the bool mask ``starts``
    is set, wrapping at ``$FFFF``; ``mem`` an array, sequence or buffer of 65536 bytes. An
    instruction is sized by each opcode ``fetches`` (``{address: values}``, the bytes runs
    fetched) holds at its start, else by the opcode ``mem`` holds."""
    m = _bytes(mem)
    pcs = np.flatnonzero(starts)
    fetched = [p for p in pcs.tolist() if (fetches or {}).get(p)]
    if not fetched:
        return _cover(m, pcs, 0)
    out = _cover(m, np.setdiff1d(pcs, fetched), 0)
    for p in fetched:
        for op in set(fetches[p]):
            out[(p + np.arange(LEN[op])) & 0xFFFF] = True
    return out


def store_bytes(mem, starts, fetches=None):
    """bool [65536]: the bytes the stores and read-modify-writes among the instructions
    starting where ``starts`` is set may write, by their operands in ``mem``: an absolute or
    zero-page operand's byte, through an index the 256 bytes from its base (zero page
    wrapping in the zero page). Each opcode ``fetches`` holds at a start counts too, else the
    one ``mem`` holds. Indirect, stack and unstable (``SHA``, ``SHX``, ``SHY``, ``TAS``) stores
    are not counted: their operand does not give their addresses."""
    m = _bytes(mem)
    out = np.zeros(0x10000, bool)
    for p in np.flatnonzero(starts).tolist():
        for op in set((fetches or {}).get(p) or (int(m[p]),)):
            r = role(op)
            if not r.stores or r.stack is not None or r.wild or r.mode not in _SPANS:
                continue
            lo = int(m[(p + 1) & 0xFFFF])
            base = lo if r.mode.startswith("zp") else lo | int(m[(p + 2) & 0xFFFF]) << 8
            wrap = 0xFF if r.mode.startswith("zp") else 0xFFFF
            out[(base + np.arange(_SPANS[r.mode])) & wrap] = True
    return out


#: The fewest instructions of a straight run whose copies :func:`copies` pairs.
COPY = 4
_REGS = ("A", "X", "Y")
_TESTED = ("N", "Z", "C")
_INDEX_REG = {"absx": "X", "zpx": "X", "absy": "Y", "zpy": "Y"}


#: Operand modes whose operand is a data address, which copies' have affine in the copy index,
#: at one offset from each copy's instruction or in each copy's own code.
_ADDRESSED = frozenset(("abs", "absx", "absy", "zp", "zpx", "zpy", "ind", "indx", "indy"))
#: Control kinds whose successors the walk takes from the executed edges, not the operand.
_RUN = frozenset(("jmpind", "rts", "rti", "brk", "jam"))


def _line(vals, mask):
    """Whether ``vals`` (``[(copy index, value)]``) lie on ``base + stride * k`` modulo
    ``mask + 1``."""
    (k0, v0), rest = vals[0], vals[1:]
    other = next(((k, v) for k, v in rest if v != v0), None)
    if other is None:
        return True
    dv, dk = (other[1] - v0) & mask, other[0] - k0
    if dv % dk:
        return False
    s = dv // dk
    return all((v0 + s * (k - k0)) & mask == v for k, v in rest)


class _Walk:
    """Lockstep walks over copies of code in ``graph`` (``mem`` its bytes where it holds no
    forms), each instruction's forms read once and each whole walk taken once."""

    def __init__(self, graph, mem):
        self.graph, self.mem, self.pred, self.known = graph, mem, graph.pred, {}
        self.walk = functools.cache(self.region)
        self.succs, self.key = functools.cache(self._succs), functools.cache(self._key)
        callees = {
            opd
            for fs in graph.forms.values()
            for mn, mode, opd in fs
            if opd is not None and of(mn, mode).ctrl[0] == "jsr"
        }
        #: Starts entered other than by a flow edge: the entries and the callees.
        self.ext = frozenset(graph.entries) | callees

    def forms(self, pc):
        """``(((mnemonic, mode, operand), ...), (role, ...))`` of the instruction at ``pc``:
        the graph's forms, else decoded from memory."""
        if pc not in self.known:
            got = self.graph.forms.get(pc)
            if got:
                got = tuple(got)
            else:
                r = role(self.mem[pc])
                got = ((r.mn, r.mode, operand(self.mem, pc, r.len, lambda _: True)),)
            self.known[pc] = (got, tuple(of(mn, mode) for mn, mode, _ in got))
        return self.known[pc]

    def _succs(self, pc):
        """The successors of ``pc`` as the code gives them: a branch's two sides, a ``JMP``'s
        or ``JSR``'s target, the next instruction; a return's, computed jump's or one of
        unknown operand the executed edges."""
        out = set()
        for (_, _, opd), r in zip(*self.forms(pc)):
            kind = r.ctrl[0]
            if kind in _RUN or opd is None and kind in ("br", "jmp", "jsr"):
                out.update(self.graph.out(pc))
            elif kind == "br":
                out |= {(pc + 2) & 0xFFFF, branch_target(pc, opd)}
            elif kind in ("jmp", "jsr"):
                out.add(opd)
            else:
                out.add((pc + r.len) & 0xFFFF)
        return sorted(out)

    def _key(self, pc):
        """What copies of the instruction at ``pc`` share: each form's opcode and whether its
        operand is fixed, but an immediate's (its data, which a copy may patch), and a
        ``JSR``'s target."""
        fs, rs = self.forms(pc)
        return tuple(
            (mn, mode, opd if r.ctrl[0] == "jsr" else mode != "imm" and opd is None)
            for (mn, mode, opd), r in zip(fs, rs)
        )

    def paired(self, pcs):
        """Whether the instructions at ``pcs`` are copies of one instruction (:meth:`_key`);
        their address operands are aligned after the walk (:meth:`unaligned`)."""
        k = self.key(pcs[0])
        return all(self.key(pc) == k for pc in pcs[1:])

    def unaligned(self, region):
        """The tuples of ``region`` an address operand of which is neither affine in the copy
        index, at one offset from each copy's instruction, nor in each copy's own code (the
        bytes of its instructions in ``region``)."""
        n = len(region[0])
        code = [set() for _ in range(n)]
        for t in region:
            for k, pc in enumerate(t):
                if pc is not None:
                    width = max(r.len for r in self.forms(pc)[1])
                    code[k].update((pc + i) & 0xFFFF for i in range(width))
        bad = []
        for t in region:
            ks = [k for k, pc in enumerate(t) if pc is not None]
            fs = [self.forms(t[k])[0] for k in ks]
            for j, ((_, mode, opd), r) in enumerate(zip(fs[0], self.forms(t[ks[0]])[1])):
                if opd is None or r.ctrl[0] != "next" or mode not in _ADDRESSED:
                    continue
                vals = [(k, f[j][2]) for k, f in zip(ks, fs)]
                mask = 0xFF if mode.startswith("zp") else 0xFFFF
                if _line(vals, mask) or len({(v - t[k]) & 0xFFFF for k, v in vals}) == 1:
                    continue
                if not all(v in code[k] for k, v in vals):
                    bad.append(t)
                    break
        return bad

    def fits(self, t, at, banned, entry):
        """Whether the starts ``t`` (one per copy) can be one tuple of a walk that holds ``at``,
        none ``banned``, past the entries none entered other than by a flow edge."""
        return (
            len(set(t)) == len(t)
            and at.isdisjoint(t)
            and banned.isdisjoint(t)
            and (entry or self.ext.isdisjoint(t))
            and self.paired(t)
        )

    def optional(self, t, at, banned):
        """``(tuple, next)`` where the starts ``t`` differ in an instruction only some copies
        have: of two opcodes, the copies of one each at a straight instruction leaving the
        stack alone, alike, past which they resume at the others' opcode; ``tuple`` that
        instruction (None for the copies lacking it), ``next`` the starts past it."""
        ops = [self.forms(pc)[0] for pc in t]
        if any(len(f) != 1 for f in ops) or len({f[0][:2] for f in ops}) != 2:
            return None
        kinds = sorted({f[0][:2] for f in ops})
        for extra, other in (kinds, kinds[::-1]):
            has = [k for k, f in enumerate(ops) if f[0][:2] == extra]
            ins = [t[k] for k in has]
            r = self.forms(ins[0])[1][0]
            if r.ctrl[0] != "next" or r.stack is not None:
                continue
            if not (len(set(ins)) == len(ins) and at.isdisjoint(ins) and banned.isdisjoint(ins)):
                continue
            if not self.ext.isdisjoint(ins) or not self.paired(ins):
                continue
            nxt = list(t)
            for k in has:
                nxt[k] = (t[k] + r.len) & 0xFFFF
            if any(self.forms(nxt[k])[0][0][:2] != other for k in has):
                continue
            if self.fits(tuple(nxt), at | set(ins), banned, False):
                return tuple(t[k] if k in has else None for k in range(len(t))), tuple(nxt)
        return None

    def region(self, pcs, banned=frozenset(), limit=None):
        """The instruction tuples a lockstep walk from the copies' entries ``pcs`` pairs
        (:meth:`paired`, :meth:`optional`) over successors at one offset from each copy's
        (:meth:`_succs`; other targets paired in address order, :func:`_matched`; a call's
        return), each instruction in one tuple; a tuple that does not pair, holds an
        instruction already in another or ``banned``, or past the entries one entered other
        than by a flow edge, is an exit. Tuples whose address operands are not aligned
        (:meth:`unaligned`) are banned and the walk taken again (two copies are always
        aligned). The walk stops once it holds ``limit`` tuples."""
        first = tuple(pcs)
        banned = set(banned)
        while True:
            at, out, todo = set(), [], [first]
            while todo and (limit is None or len(out) < limit):
                t = todo.pop()
                if self.fits(t, at, banned, t == first):
                    at.update(t)
                    out.append(t)
                    todo += _matched([self.succs(pc) for pc in t], t)
                    if any(r.ctrl[0] == "jsr" for r in self.forms(t[0])[1]):
                        todo.append(tuple((pc + 3) & 0xFFFF for pc in t))
                elif t != first and (got := self.optional(t, at, banned)) is not None:
                    at.update(pc for pc in got[0] if pc is not None)
                    out.append(got[0])
                    todo.append(got[1])
            bad = self.unaligned(out) if out and len(first) > 2 else []
            if not bad:
                return out
            banned.update(pc for t in bad for pc in t if pc is not None)

    def indexed(self, region):
        """Whether the copies of ``region`` hold state of their own: an address operand they
        differ in, an operand not fixed (a patched one, each copy's own) or a computed jump.
        Copies alike in every address are one routine repeated."""
        for t in region:
            fs = [self.forms(pc) for pc in t if pc is not None]
            if len(fs) < 2:
                continue
            for j, ((_, mode, opd), r) in enumerate(zip(*fs[0])):
                if r.len > 1 and opd is None or r.ctrl[0] == "jmpind":
                    return True
                if mode in _ADDRESSED and r.ctrl[0] == "next" and len({f[0][j][2] for f in fs}) > 1:
                    return True
        return False

    def entered(self, pcs, region):
        """``(entries, region)``: copies entered at ``pcs`` with ``region`` (:meth:`region`),
        their entries moved back while every copy's entry is entered from one instruction only
        and the walk from those saves more (:func:`_saved`), still indexed (:meth:`indexed`)."""
        while all(len(self.pred.get(pc, ())) == 1 for pc in pcs):
            back = tuple(self.pred[pc][0] for pc in pcs)
            wider = self.walk(back)
            if _saved(len(pcs), wider) <= _saved(len(pcs), region) or not self.indexed(wider):
                break
            pcs, region = back, wider
        return pcs, region

    def leaders(self):
        """The executed starts a class of copies may be entered at: the heads of straight runs
        (:attr:`Graph.blocks`), the entries, the callees, each control instruction's
        successors (:meth:`_succs`) and a call's return."""
        out = set(self.ext)
        for pc in self.graph.nodes:
            if any(r.ctrl[0] != "next" for r in self.forms(pc)[1]):
                out.update(self.succs(pc))
                if any(r.ctrl[0] == "jsr" for r in self.forms(pc)[1]):
                    out.add((pc + 3) & 0xFFFF)
        return sorted(out & set(self.graph.forms) | set(self.graph.blocks))


def _matched(near, pcs):
    """The tuples of ``near`` (each copy's neighbours) at one offset from each copy's
    instruction ``pcs``, then each copy's other neighbours paired in address order where every
    copy has as many (a computed jump's targets, one per entry of its copy's table)."""
    offs = [{(q - pc) & 0xFFFF for q in ns} for pc, ns in zip(pcs, near)]
    common = set.intersection(*offs)
    out = [tuple((pc + d) & 0xFFFF for pc in pcs) for d in sorted(common)]
    rest = [sorted(q for q in ns if (q - pc) & 0xFFFF not in common) for pc, ns in zip(pcs, near)]
    if len({len(r) for r in rest}) == 1:
        out += zip(*rest)
    return out


def _saved(n, region):
    """The instructions ``n`` copies of a routine of ``region`` save as one routine called
    once per copy: those the copies hold less the routine's and a call per copy."""
    held = sum(pc is not None for t in region for pc in t)
    return held - len(region) - n


def _widest(w, h, partners, size):
    """``(copies, region)`` of the copies with head ``h`` saving the most (:func:`_saved`;
    ``w.walk(copies)`` their region) that walk ``size`` together, indexed
    (:meth:`_Walk.indexed`): from ``h``, each of its ``partners`` added in turn, the furthest
    walking with ``h`` first, where the copies so joined save more; None where fewer than
    three join."""
    pair = {p: w.walk(tuple(sorted((h, p)))) for p in partners}
    best, got = None, (h,)
    for p in sorted(partners, key=lambda q: (-len(pair[q]), q)):
        n = len(got) + 1
        most = 0 if best is None else _saved(len(best[0]), best[1])
        if best is not None and len(pair[p]) * (n - 1) - n <= most:
            break
        more = tuple(sorted((*got, p)))
        region = w.walk(more)
        if len(region) < size or not w.indexed(region):
            continue
        if len(got) < 2 or _saved(n, region) > most:
            got = more
            if n > 2:
                best = (more, region)
    return best


def _places(graph, mem, size):
    """``{pc: tuple}``: the copies of each instruction of a class of copies (:func:`copies`),
    None for a copy lacking it."""
    w = _Walk(graph, mem)
    shape = collections.defaultdict(list)
    for pc in w.leaders():
        shape[tuple(f[:2] for f in w.forms(pc)[0])].append(pc)

    def run(pc):
        return tuple(f[:2] for q in graph.block(pc) for f in w.forms(q)[0])

    classes = []
    for alike in shape.values():
        partners = collections.defaultdict(list)
        for i, a in enumerate(alike):
            for b in alike[i + 1 :]:
                if len(w.region((a, b), limit=size)) < size:
                    continue
                partners[a].append(b)
                partners[b].append(a)
                if {a, b} <= graph.blocks.keys() and size <= len(run(a)) and run(a) == run(b):
                    classes.append(((a, b), list(zip(graph.block(a), graph.block(b)))))
        for h, ps in partners.items():
            got = _widest(w, h, ps, size)
            if got is not None:
                classes.append(w.entered(*got))
    place = {}
    for _, region in sorted(classes, key=lambda c: (-_saved(len(c[0]), c[1]), c[0])):
        for t in region:
            if not any(pc in place for pc in t if pc is not None):
                place.update((pc, t) for pc in t if pc is not None)
    return place


def copies(graph, mem, keys, size=COPY):
    """``{key: [key]}``: the sites ``keys`` (``(pc, store)``) whose instructions are copies of
    one place of one routine, each with every copy of it, and of one store kind (docs/flow.md).
    Copies are walked in lockstep (:meth:`_Walk.region`) from leaders of one opcode
    (:meth:`_Walk.leaders`) over the code's successors, an instruction only some copies have
    kept for those, alike up to address operands affine in the copy index or in each copy's
    own code, for at least ``size`` instructions, holding state of their own
    (:meth:`_Walk.indexed`): per head the copies saving the most (:func:`_widest`) where
    three or more; two copies alone do not show their operands are one family, so a pair is
    only its heads' straight runs, of the same opcodes and at least ``size`` long. A site takes
    its place in the class saving the most. The places are kept on the graph
    (``copy_places``) per ``size``."""
    if size not in graph.copy_places:
        graph.copy_places[size] = _places(graph, mem, size)
    place = graph.copy_places[size]
    sig = collections.defaultdict(list)
    for k in keys:
        if k[0] in place:
            sig[(place[k[0]], k[1])].append(k)
    return {k: ks for ks in sig.values() if len(ks) > 1 for k in ks}


def inductions(P):  # pylint: disable=too-many-locals
    """``{(pc, store): (lo, hi)}``: the indexed accesses of program ``P`` (docs/flow.md,
    *Programs*, with reaching definitions) whose index is a loop induction the code bounds:
    stepped by constants around a cycle from immediates, its exit tested on it; with the
    facts' index range (``P.f.bases``)."""
    deps = {}
    for pc, forms in P.insn.items():
        v = forms[0]
        for o, ins in v["defs"].items():
            if o in _REGS:
                deps[P.ids[(pc, o)]] = (v, [s for x in ins if x in _REGS for s in P.reach(pc, x)])
    step = {
        d
        for d, (v, _) in deps.items()
        if role(v["op"]).value in ("step", "move", "arith") and v["mode"] in ("impl", "imm", "acc")
    }

    def ring(d):
        seen, todo, cyc = {d}, [d], False
        while todo:
            for s in deps.get(todo.pop(), (None, []))[1]:
                cyc |= s == d
                if s in step and s not in seen:
                    seen.add(s)
                    todo.append(s)
        return seen, cyc

    def imm(d):
        pc = P.defs[d][0]
        return pc is not None and not isinstance(pc, tuple) and P.insn[pc][0]["mode"] == "imm"

    rings = {d: ring(d) for d in step}
    ind = {d for d, (_, cyc) in rings.items() if cyc}

    def started(d):
        return all(s in step or imm(s) for x in rings[d][0] for s in deps.get(x, (None, []))[1])

    tests = []
    for pc, forms in P.insn.items():
        if forms[0]["mode"] != "rel":
            continue
        for fl in _TESTED:
            for s in P.reach(pc, fl):
                q = P.defs[s][0]
                if q is None or isinstance(q, tuple):
                    continue
                w = P.insn[q][0]
                if role(w["op"]).compares and w["mode"] != "imm":
                    continue
                own = {P.ids.get((q, r)) for r in _REGS}
                tests.append(
                    own | {x for r in _REGS if r in w["defs"].get(fl, ()) for x in P.reach(q, r)}
                )
    bounded = {d for d in ind if started(d) and any(t & rings[d][0] for t in tests)}
    out = {}
    for (pc, store, _), pairs in P.f.bases.items():
        if pc not in P.insn or P.insn[pc][0]["mode"] not in _INDEX_REG:
            continue
        ds = frozenset(P.reach(pc, _INDEX_REG[P.insn[pc][0]["mode"]]))
        if any(d in bounded for d in ds) and all(d in bounded or imm(d) for d in ds):
            ix = [x for _, x in pairs]
            lo, hi = out.get((pc, store), (min(ix), max(ix)))
            out[(pc, store)] = (min(lo, *ix), max(hi, *ix))
    return out


def control_operands(mem, starts):
    """bool [65536]: the operand bytes of the branch, ``JMP`` and ``JSR`` instructions
    starting where ``starts`` is set, wrapping at ``$FFFF`` (``mem`` as
    :func:`instruction_bytes`)."""
    m = _bytes(mem)
    pcs = np.flatnonzero(starts)
    return _cover(m, pcs[_CONTROL[m[pcs]]], 1)


def return_edges(mem, succ, calls):
    """``{rts: {return sites}}``: each ``RTS`` reached from a callee entry of ``calls``
    (``{entry: {return sites}}``) along ``succ`` (``{pc: [successor pcs]}``) without
    entering a nested ``JSR`` (which continues at its own return site) returns to the
    entry's sites."""
    rets = collections.defaultdict(set)
    for entry, sites in calls.items():
        stack, own = [entry], set()
        while stack:
            p = stack.pop()
            if p in own or p not in succ:
                continue
            own.add(p)
            op = int(mem[p])
            if op == _RTS:
                rets[p] |= sites
            elif op == _JSR:
                stack.append((p + 3) & 0xFFFF)
            else:
                stack.extend(succ[p])
    return dict(rets)


def control_dependence(edges, exit_=-1):
    """``{node: {branch}}``: the nodes with two or more successors in the graph of ``edges``
    (``(src, dst)`` pairs) each node is directly control dependent on, by the postdominator
    tree with the virtual exit ``exit_`` after every node without successors."""
    g = nx.DiGraph()
    g.add_edges_from(edges)
    rg = nx.DiGraph()
    rg.add_nodes_from(g)
    rg.add_edges_from((v, u) for u, v in g.edges)
    rg.add_edges_from((exit_, n) for n in g if g.out_degree(n) == 0)
    ipdom = nx.immediate_dominators(rg, exit_)
    cd = collections.defaultdict(set)
    for b in g:
        if g.out_degree(b) < 2:
            continue
        for s in g.successors(b):
            p = s
            while p not in (ipdom.get(b), exit_, None):
                cd[p].add(b)
                p = ipdom.get(p)
    return dict(cd)


def stored_first(pc, edges, accesses, cand, patched=()):
    """``(dead, live)`` ascending of the bytes of bool ``cand``: those no path of ``edges``
    (``(pc, next)``) from entry ``pc`` brings to a load of them but through an instruction
    that stores that byte and no other without loading it, and the rest; ``accesses``
    ``{(pc, store): addresses}`` each instruction's loads and stores. A call's path is a path
    of those edges, so no call loads a ``dead`` byte before storing it; a ``live`` one is not
    shown to be. An instruction whose opcode is among the addresses ``patched`` (bool
    [65536]) is not taken to store: it may not be the same instruction each time it runs."""
    succ, sole, loads = {}, {}, {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
    for (q, store), at in accesses.items():
        if store and len(at) == 1 and not (len(patched) and patched[q]):
            sole.setdefault(next(iter(at)), set()).add(q)
        if not store:
            for a in at:
                loads.setdefault(a, set()).add(q)
    dead = []
    for b in np.flatnonzero(cand).tolist():
        at = loads.get(b, set())
        shut = sole.get(b, set()) - at
        seen, todo = {pc}, [pc]
        while todo and not seen & at:
            q = todo.pop()
            if q not in shut:
                new = [n for n in succ.get(q, ()) if n not in seen]
                seen.update(new)
                todo += new
        if not seen & at:
            dead.append(b)
    return dead, sorted(set(np.flatnonzero(cand).tolist()) - set(dead))
