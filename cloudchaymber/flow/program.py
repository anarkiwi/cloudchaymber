"""The certified runs of a program as a dataflow problem: its instructions' forms and
dependences, its graph and reaching definitions (docs/flow.md, *Programs*)."""

from __future__ import annotations

import collections

import numpy as np

from .. import masks
from . import semantics
from .graph import Graph, branch_target
from .lattice import Bits
from .solve import solve

__all__ = ["FLAGS", "REGS", "Program"]

#: The data registers a definition may give.
REGS = ("A", "X", "Y")
#: The flags whose definitions are tracked.
FLAGS = ("N", "Z", "C")
ZFLAG = next(o for o, n in semantics.REGISTERS.items() if n == "Z")
bits = Bits.members


class Program:  # pylint: disable=too-many-instance-attributes
    """The certified runs ``facts`` (executed instructions, edges, accesses, slots and
    fetches) of start states ``images`` from ``entries`` as a dataflow problem: each executed
    instruction's forms and their dependences (:func:`.semantics.instance`), its graph
    (``graph``), and reaching definitions over the executed edges, an exit reaching each entry
    through memory. ``stored`` and ``code`` are the masks of the bytes the runs store and
    execute, ``volatile`` the ranges of no followed value (docs/flow.md, *Programs*)."""

    def __init__(self, facts, images, entries, volatile, stored, code):
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.f, self.mem = facts, bytes(images[0])
        self.memories = [bytes(m) for m in images]
        self.entries = sorted(set(entries) & set(facts.executed))
        self.volatile = [tuple(r) for r in volatile]
        self._device = masks.mask(self.volatile)
        self.stored = set(np.flatnonzero(stored).tolist())
        self.code = set(np.flatnonzero(code).tolist())
        slots = collections.defaultdict(list)
        for (pc, store, i), at in facts.slots.items():
            slots[pc].append((i, store, frozenset(at)))
        self.slots = {pc: sorted(v) for pc, v in slots.items()}
        self.insn = {pc: self._decode(pc) for pc in sorted(facts.executed)}
        self.fixed = {a for a in self.code if a in facts.executed or a not in self.stored}
        self.succ = collections.defaultdict(set)
        for a, b in facts.edges:
            self.succ[a].add(b)
        self.graph = Graph.of_facts(self)
        self.exits = self.graph.exits
        self._reaching()

    def device(self, a):
        """Whether address ``a`` is volatile."""
        if 0 <= a < 0x10000:
            return bool(self._device[a])
        return masks.within(a, self.volatile)

    @staticmethod
    def stack(a):
        """Whether address ``a`` is on the stack page."""
        return 0x100 <= a < 0x200

    def accesses(self, pc):
        """``[(i, store, addresses)]`` of the data accesses of ``pc`` in order."""
        if pc in self.slots:
            return self.slots[pc]
        out = []
        for store in (False, True):
            at = self.f.accesses.get((pc, store))
            if at:
                out.append((len(out), store, frozenset(at)))
        return out

    def loc(self, pc, i, at):
        """The location of access ``i`` of ``pc`` reaching ``at``."""
        if all(self.device(a) for a in at):
            return ("dev", pc, i)
        if all(self.stack(a) for a in at):
            return "STK"
        if len(at) == 1:
            return next(iter(at))
        return ("s", pc, i)

    def _decode(self, pc):
        """The forms of the instruction at ``pc``, one per opcode its fetches held."""
        acc = self.accesses(pc)
        loads = [self.loc(pc, i, at) for i, s, at in acc if not s]
        stores = [(i, at) for i, s, at in acc if s]
        at = [self.loc(pc, i, a) for i, a in stores]
        forms = []
        for op in sorted((self.f.fetches or {}).get(pc, ())) or [self.mem[pc]]:
            r = semantics.role(op)
            operands = {k: pc + k for k in range(1, r.len) if pc + k in self.stored}
            defs, adr = semantics.instance(op, loads, at, operands)
            forms.append(
                {
                    "op": op,
                    "mn": r.mn,
                    "mode": r.mode,
                    "len": r.len,
                    "defs": defs,
                    "addrs": [(ins, ptr) for _, _, ins, ptr in adr],
                    "operands": operands,
                    "stores": stores,
                }
            )
        return forms

    def _reaching(self):  # pylint: disable=too-many-locals,too-many-branches
        """Reaching definitions as bitsets: ``ids`` ``{(pc, loc): id}``, ``defs`` ``[(pc, loc)]``
        (``pc`` None at an entry), ``IN`` per instruction: a plain solve, then one whose zero
        edges (:meth:`_zeroed`) are those the plain solve's definitions confirm."""
        self.ids, self.defs = {}, []
        self.bylock = collections.defaultdict(int)

        def tracked(loc):
            return loc in REGS or loc in FLAGS or loc == "STK" or isinstance(loc, int)

        def did(pc, loc):
            if (pc, loc) not in self.ids:
                self.ids[(pc, loc)] = len(self.defs)
                self.defs.append((pc, loc))
                self.bylock[loc] |= 1 << self.ids[(pc, loc)]
            return self.ids[(pc, loc)]

        gen, kill, locs = {}, {}, set()
        for pc, forms in self.insn.items():
            gen[pc] = 0
            for v in forms:
                for loc, ins in v["defs"].items():
                    locs.update(x for x in ins if tracked(x))
                    if tracked(loc):
                        gen[pc] |= 1 << did(pc, loc)
                for ins, _ in v["addrs"]:
                    locs.update(x for x in ins if tracked(x))
                locs.update(v["operands"].values())
            locs.update((pc, pc + 1))
        entry = 0
        for loc in sorted(locs, key=str):
            entry |= 1 << did(None, loc)
        zero = self._zero_edges(did)
        memmask = 0
        for loc, b in self.bylock.items():
            if isinstance(loc, int) or loc == "STK":
                memmask |= b
        for pc, forms in self.insn.items():
            kill[pc] = 0
            for loc in forms[0]["defs"]:
                if tracked(loc) and all(loc in v["defs"] for v in forms):
                    kill[pc] |= self.bylock[loc]
        heads = set(self.entries)
        succ = {
            pc: [
                q for q in self.succ[pc] | (heads if pc in self.exits else set()) if q in self.insn
            ]
            for pc in self.insn
        }

        graph = Graph(self.insn, succ, self.entries)

        def flow(zeros):
            def edge(pc, _, q, add, _pre):
                if pc in self.exits and q in heads:
                    add &= memmask
                for r, lit in zeros.get((pc, q), ()):
                    add = (add & ~self.bylock[r]) | lit
                return add

            return solve(
                graph,
                Bits,
                lambda q, i: [(None, gen[q] | (i & ~kill[q]))],
                {h: entry for h in heads},
                refine=edge,
            ).IN

        IN = flow({})
        zeros = self._zeroed(zero, IN)
        if zeros:
            IN = flow(zeros)
        self.IN = IN

    def _zeroed(self, zero, IN):
        """``{(branch, target): [(reg, literal)]}``: the edges of :meth:`_zero_edges` where the
        definitions ``IN`` gives the branch say the register is zero, every one of its reaching
        definitions setting Z from it and Z's reaching definitions the same instructions'."""
        out = {}
        for (pc, q), regs in zero.items():
            pre = IN.get(pc, 0)
            zd = pre & self.bylock["Z"]
            at = {self.defs[d][0] for d in bits(zd)}
            for r, (zd_r, lit) in regs:
                rd = pre & self.bylock[r]
                if rd and rd & ~zd_r == 0 and {self.defs[d][0] for d in bits(rd)} == at:
                    out.setdefault((pc, q), []).append((r, lit))
        return out

    def _zero_edges(self, did):
        """``{(branch, target): [(reg, (defs, literal))]}``: the edges a branch takes where a
        register is zero, its Z set by every instruction defining it in its own flow."""
        out = collections.defaultdict(list)
        zdefs = {}
        for r in REGS:
            zdefs[r] = 0
            for w, fs in self.insn.items():
                if (
                    len(fs) == 1
                    and r in fs[0]["defs"]
                    and fs[0]["defs"].get("Z") == fs[0]["defs"][r]
                ):
                    zdefs[r] |= 1 << self.ids[(w, r)]
        for pc, forms in self.insn.items():
            ctrl = semantics.role(forms[0]["op"]).ctrl
            if ctrl[:2] != ("br", ZFLAG) or len(forms) > 1:
                continue
            taken = branch_target(pc, self.mem[(pc + 1) & 0xFFFF])
            q = taken if ctrl[2] else pc + 2
            for r in REGS:
                out[(pc, q)].append((r, (zdefs[r], 1 << did(("zero", pc), r))))
        return out

    def reach(self, pc, loc):
        """The ids of the definitions of location ``loc`` reaching ``pc``."""
        return bits(self.IN[pc] & self.bylock.get(loc, 0))

    def index_defs(self, pc):
        """The definitions of the index register of the indexed instruction at ``pc``."""
        mode = self.insn[pc][0]["mode"]
        return frozenset(self.reach(pc, "X" if mode in ("absx", "zpx") else "Y"))

    def sources(self, pc, loc):
        """The nodes whose value location ``loc`` holds at ``pc``, but literals (an unpatched
        immediate load's or an entry register's value, a fresh type at each use)."""
        if isinstance(loc, tuple):
            return [] if loc[0] == "dev" else [loc]
        if loc in REGS or loc == "STK" or isinstance(loc, int):
            return [d for d in self.reach(pc, loc) if not self.literal(d)]
        return []

    def literal(self, d):
        """Whether definition ``d`` is a literal."""
        q, loc = self.defs[d]
        if q is None or isinstance(q, tuple):
            return loc in REGS
        return loc in REGS and self.immediate(q)

    def immediate(self, q):
        """Whether the instruction at ``q`` takes an immediate no store writes."""
        return self.insn[q][0]["mode"] == "imm" and q + 1 not in self.stored
