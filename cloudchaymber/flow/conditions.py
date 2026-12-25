"""What a register or flag holds at each instruction, read off the P-Code of the definitions
reaching it, and what each conditional branch compares (docs/flow.md, *Conditions*)."""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import networkx as nx

from . import semantics
from .graph import Graph, callee_writes
from .lattice import Bits, Product, Stack
from .solve import solve

__all__ = ["LIMIT", "SLOTS", "Condition", "Definitions", "conditions"]

#: The registers and flags followed.
SLOTS = ("A", "X", "Y", "C", "Z", "N", "V")
#: The most nodes an expression holds; a larger one stays the register it is in.
LIMIT = 64
#: The most stacked bytes followed.
DEPTH = 16
_SYMBOL = {
    "INT_ADD": "+",
    "INT_SUB": "-",
    "INT_AND": "&",
    "INT_OR": "|",
    "INT_XOR": "^",
    "INT_LEFT": "<<",
    "INT_RIGHT": ">>",
    "INT_EQUAL": "==",
    "INT_NOTEQUAL": "!=",
    "INT_LESS": "<",
    "INT_LESSEQUAL": "<=",
}
_NEGATED = {"==": "!=", "!=": "==", "<": ">=", ">=": "<"}
_ZERO = ("const", 0)
_BYTE = ("c", 0xFF)


class Condition(NamedTuple):
    """``left relation right`` holds where a branch is taken, its flag set at ``setter`` (a
    definition as :meth:`Definitions.reach` gives it); ``left`` and ``right`` are expressions,
    ``relation`` one of ``==``, ``!=``, ``<`` and ``>=``, unsigned."""

    setter: int | None
    left: tuple
    relation: str
    right: tuple


def conditions(mem, starts, entries=(), *, patched=None, jumps=None, given=None):
    """``{branch: (Condition, ...)}`` of the conditional branches among the instructions at
    ``starts``, one :class:`Condition` per definition of its flag reaching the branch; the
    arguments are those of :class:`Definitions`."""
    code = Definitions(mem, starts, entries, patched=patched, jumps=jumps, given=given)
    return {pc: code.branch(pc) for pc in code.starts if code.role(pc).ctrl[0] == "br"}


def _order(q):
    """The place of definition ``q`` among others: by address, a given one first."""
    return (-1, 0) if q is None else (q[1], 0) if isinstance(q, tuple) else (q, 1)


def _entered(succ, heads):
    """``heads`` and the first start of each loop or run of ``succ`` nothing else leads to."""
    g = nx.DiGraph(succ)
    parts = nx.condensation(g)
    first = (parts.nodes[n]["members"] for n, into in parts.in_degree if not into)
    return sorted(heads.union(min(part) for part in first if heads.isdisjoint(part)))


class Definitions:
    """The definitions of the registers and flags (:data:`SLOTS`) of the instructions at
    ``starts`` of the 64K image ``mem``, as expressions. ``entries`` are entered from elsewhere
    (every callee and unreached run is), ``patched`` the addresses some store writes, ``jumps``
    ``{transfer: targets}`` the computed transfers', ``given`` ``{start: {slot: expression}}``
    what a slot holds whenever control is at a start, in place of what reaches it
    (docs/flow.md, *Conditions*)."""

    def __init__(self, mem, starts, entries=(), *, patched=None, jumps=None, given=None):
        self.mem, self.starts = bytes(mem), sorted(starts)
        self.patched, self.given = frozenset(patched or ()), given or {}
        self.lift = Graph.of_code(self.mem, self.starts, entries, patched=self.patched, jumps=jumps)
        self.may = callee_writes(self.lift)
        self.defs = []
        self.of_slot = dict.fromkeys(SLOTS, 0)
        self.memo = {}
        self.IN = self._reaching(set(entries))
        for pc in self.starts:
            for slot in self.role(pc).reads.intersection(SLOTS):
                self._value(pc, slot)

    def role(self, q):
        """The :class:`.semantics.Role` of the instruction ``q``, unknown where its opcode is
        patched or ``q`` is no instruction."""
        known = not (q is None or isinstance(q, tuple) or q in self.patched)
        return semantics.role(self.mem[q]) if known else semantics.UNKNOWN

    def _define(self, q, slot):
        """The bit of a new definition ``q`` of ``slot``."""
        bit = 1 << len(self.defs)
        self.of_slot[slot] |= bit
        self.defs.append(q)
        return bit

    def _writes(self, pc):
        """The slots the instruction at ``pc`` sets, a call its callees' registers and any flag."""
        if pc in self.patched:
            return SLOTS
        role = self.role(pc)
        if role.ctrl[0] != "jsr":
            return [s for s in SLOTS if s in role.writes]
        regs = set().union(*(self.may[f] for f in self.lift.calls[pc][0]))
        return [s for i, s in enumerate(SLOTS) if i in regs or i > 2]

    def _reaching(self, entries):
        """Per instruction the definitions it finds, and those of the bytes it finds stacked."""
        calls, known = self.lift.calls, set(self.starts)
        succ = {
            pc: [q for q in ([calls[pc][1]] if pc in calls else self.lift.succ[pc]) if q in known]
            for pc in self.starts
        }
        writes = {pc: self._writes(pc) for pc in self.starts}
        gen = {pc: sum(self._define(pc, s) for s in slots) for pc, slots in writes.items()}
        before = sum(self._define(None, s) for s in SLOTS)
        given = {
            pc: sum(self._define(("given", pc), s) for s in SLOTS if s in self.given[pc])
            for pc in known & self.given.keys()
        }
        kill = {pc: sum(self.of_slot[s] for s in slots) for pc, slots in writes.items()}
        stated = {pc: sum(self.of_slot[s] for s in SLOTS if s in self.given[pc]) for pc in given}
        stack = Stack(Bits, DEPTH)
        roles = {pc: self.role(pc) for pc in self.starts}
        push = {pc: 1 << i for i, pc in enumerate(self.starts)}

        def found(pc, regs):
            return given[pc] | regs & ~stated[pc] if pc in given else regs

        def transfer(pc, state):
            regs, held = found(pc, state[0]), state[1]
            role = roles[pc]
            if pc in self.patched or "SP" in role.writes and role.value == "sp":
                held = None
            elif role.value == "push":
                held = stack.push(held, push[pc])
            elif role.value == "pull":
                held = stack.pop(held)
            return [(None, (gen[pc] | regs & ~kill[pc], held))]

        heads = {q for pc in calls for q in calls[pc][0]} | entries
        heads = _entered(succ, heads & known)
        graph = Graph(self.starts, succ, heads)
        IN = solve(graph, Product(Bits, stack), transfer, dict.fromkeys(heads, (before, ()))).IN
        return {pc: (found(pc, regs), held) for pc, (regs, held) in IN.items()}

    def reach(self, pc, slot):
        """The definitions of ``slot`` the instruction at ``pc`` finds: None the value before
        the code, then ascending the instructions, ``("given", address)`` one of ``given``."""
        at = [self.defs[d] for d in Bits.members(self.IN[pc][0] & self.of_slot[slot])]
        return sorted(at, key=_order)

    def pushers(self, pc):
        """The instructions that pushed the byte ``pc`` pulls, none where it is not known."""
        held = self.IN[pc][1]
        return [self.starts[i] for i in Bits.members(held[-1])] if held else []

    @cached_property
    def loops(self):
        """``{(pc, slot): loop}`` of the slots read whose value depends on itself."""
        g = nx.DiGraph()
        for pc in self.starts:
            for slot in SLOTS:
                for q in self.reach(pc, slot):
                    g.add_edges_from(((pc, slot), x) for x in self._inputs(q, slot))
        alone = set(nx.nodes_with_selfloops(g))
        parts = enumerate(nx.strongly_connected_components(g))
        return {n: k for k, part in parts for n in part if len(part) > 1 or n in alone}

    def _inputs(self, q, slot):
        """The slots the definition of ``slot`` at ``q`` reads."""
        role = self.role(q)
        if role is semantics.UNKNOWN or role.ctrl[0] == "jsr":
            return
        if role.stack == "pull":
            for p in self.pushers(q):
                yield from ((p, r) for r in SLOTS if r in self.role(p).reads)
        for r in semantics.deps(self.mem[q])[0].get(slot, ()):
            if r in SLOTS:
                yield q, r

    def value(self, pc, slot):
        """The expression ``slot`` holds before the instruction at ``pc``."""
        return self._value(pc, slot)[0]

    def _value(self, pc, slot, loop=None):
        """The expression ``slot`` holds before ``pc``, and its size. Past the first place in a
        loop several definitions reach, a further one (``loop``) is the slot itself."""
        mine = self.loops.get((pc, slot))
        inside = loop if mine == loop else None
        key = pc, slot, inside
        if key not in self.memo:
            at = self.reach(pc, slot)
            if len(at) > 1 and inside is not None:
                got = ("reg", slot, pc), 1
            else:
                alts = dict(self._defined(q, slot, mine if len(at) > 1 else inside) for q in at)
                got = ("any", *alts), 1 + sum(alts.values())
                if len(alts) == 1:
                    got = next(iter(alts.items()))
            self.memo[key] = got if got[1] <= LIMIT else (("reg", slot, pc), 1)
        return self.memo[key]

    def _defined(self, q, slot, loop=None):
        """The expression definition ``q`` gives ``slot``, and its size."""
        if q is None:
            return ("in", slot), 1
        if isinstance(q, tuple):
            return self.given[q[1]][slot], 1
        if q in self.patched:
            return ("set", slot, q), 1
        if self.role(q).ctrl[0] == "jsr":
            callees = self.lift.calls[q][0]
            return ("call", callees[0] if len(callees) == 1 else None, slot, q), 1
        return self._expression(semantics.expressions(self.mem[q])[slot], q, loop)

    def _expression(self, tree, q, loop=None):
        """``tree`` of instruction ``q`` (:func:`.semantics.expressions`) over the values its
        inputs hold there, and its size."""
        kind = tree[0]
        if kind == "c":
            return ("const", tree[1]), 1
        if kind == "r":
            return self._value(q, tree[1], loop) if tree[1] in SLOTS else (("reg", tree[1], q), 1)
        if kind in ("L", "O"):
            return self._data(q, loop)
        if kind == "INT_AND" and tree[2] == _BYTE:
            return self._expression(tree[1], q, loop)
        parts = [self._expression(x, q, loop) for x in tree[1:]]
        return (_SYMBOL.get(kind, kind), *(e for e, _ in parts)), 1 + sum(n for _, n in parts)

    def _data(self, q, loop=None):
        """The byte instruction ``q`` takes from its operand or the stack, and its size."""
        role = self.role(q)
        if role.stack == "pull":
            slot = {self._expression(self._pushed(p), p, loop) for p in self.pushers(q)}
            return slot.pop() if len(slot) == 1 else (("pull", q), 1)
        held = range(q + 1, q + role.len)
        fixed = self.patched.isdisjoint(held)
        if role.mode == "imm":
            return (("const", self.mem[q + 1]) if fixed else ("load", "abs", q + 1, q)), 1
        at = int.from_bytes(self.mem[q + 1 : q + role.len], "little") if fixed else None
        return ("load", role.mode, at, q), 1

    def _pushed(self, p):
        return semantics.expressions(self.mem[p])["S", 0]

    def branch(self, pc):
        """The :class:`Condition` s of the conditional branch at ``pc``."""
        _, flag, want = self.role(pc).ctrl
        flag = semantics.REGISTERS[flag]
        return tuple(self.condition(q, flag, want) for q in self.reach(pc, flag))

    def condition(self, q, flag, want=1):
        """The :class:`Condition` where ``flag``, as its definition ``q`` (:meth:`reach`) leaves
        it, is ``want``, whether or not a branch reads it."""
        if self.role(q).mn == "PLP":
            at = self.pushers(q)
            if len(at) == 1 and self.role(at[0]).mn == "PHP":
                before = self.reach(at[0], flag)
                if len(before) == 1:
                    return self.condition(before[0], flag, want)
        kind, *of = self._defined(q, flag)[0]
        if kind == "<=":
            left, relation, right = of[1], ">=", of[0]
        elif kind in _NEGATED:
            left, relation, right = of[0], kind, of[1]
            if left[0] == "-" and self.role(q).compares:
                left, right = left[1:]
        else:
            left, relation, right = (kind, *of), "!=", _ZERO
        return Condition(q, left, relation if want else _NEGATED[relation], right)
