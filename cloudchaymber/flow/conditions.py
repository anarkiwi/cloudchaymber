"""What each conditional branch compares, read off its flag setters' P-Code and the definitions
reaching them (docs/flow.md, *Conditions*)."""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import networkx as nx
import numpy as np

from . import semantics
from .graph import Graph, callee_writes
from .lattice import Bits, Product, Stack
from .solve import solve

__all__ = ["LIMIT", "Condition", "conditions"]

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
    """``left relation right`` holds where a branch is taken, its flag set at ``setter`` (None:
    before the code); ``left`` and ``right`` are expressions, ``relation`` one of ``==``,
    ``!=``, ``<`` and ``>=``, unsigned."""

    setter: int | None
    left: tuple
    relation: str
    right: tuple


def conditions(mem, starts, entries=(), *, patched=None, jumps=None):
    """``{branch: (Condition, ...)}`` of the conditional branches among the instructions at
    ``starts`` of the 64K image ``mem``, one :class:`Condition` per instruction whose flag
    reaches the branch. ``entries`` are entered from elsewhere (every callee and unreached
    run is), ``patched`` the addresses some store writes, ``jumps`` ``{transfer: targets}``
    the computed transfers' (docs/flow.md, *Conditions*)."""
    code = _Code(bytes(mem), sorted(starts), entries, frozenset(patched or ()), jumps)
    return {
        pc: code.branch(pc, ctrl)
        for pc in code.starts
        if (ctrl := semantics.role(code.mem[pc]).ctrl)[0] == "br" and pc not in code.patched
    }


def _entered(succ, heads):
    """``heads`` and the first start of each loop or run of ``succ`` nothing else leads to."""
    g = nx.DiGraph(succ)
    parts = nx.condensation(g)
    first = (parts.nodes[n]["members"] for n, into in parts.in_degree if not into)
    return sorted(heads.union(min(part) for part in first if heads.isdisjoint(part)))


class _Code:
    """The definitions of the registers and flags of a program, as expressions."""

    def __init__(self, mem, starts, entries, patched, jumps):
        self.mem, self.starts, self.patched = mem, starts, patched
        constant = np.setdiff1d(np.arange(0x10000), sorted(patched)).tolist()
        self.lift, _ = Graph.of_lift(mem, starts, constant, jumps, {}, [], entries)
        for pc in set(starts) - patched:
            kind = semantics.role(mem[pc]).ctrl[0]
            if kind == "jsr" and not self.lift.calls[pc][0]:
                self.lift.calls[pc] = [None], self.lift.calls[pc][1]
            elif kind in ("jmp", "jmpind") and not self.lift.succ[pc]:
                self.lift.forms[pc] = [("?", "impl", None)]
        self.may = callee_writes(self.lift)
        self.defs = []
        self.of_slot = dict.fromkeys(SLOTS, 0)
        self.memo = {}
        self.IN = self._reaching(set(entries))
        for pc in starts:
            for slot in semantics.role(mem[pc]).reads.intersection(SLOTS):
                self.value(pc, slot)

    def _define(self, pc, slot):
        """The bit of a new definition of ``slot`` at ``pc``."""
        bit = 1 << len(self.defs)
        self.of_slot[slot] |= bit
        self.defs.append(pc)
        return bit

    def writes(self, pc):
        """The slots the instruction at ``pc`` sets, a call its callees' registers and any flag."""
        if pc in self.patched:
            return SLOTS
        role = semantics.role(self.mem[pc])
        if role.ctrl[0] != "jsr":
            return [s for s in SLOTS if s in role.writes]
        regs = set().union(*(self.may[f] for f in self.lift.calls[pc][0]))
        return [s for i, s in enumerate(SLOTS) if i in regs or i > 2]

    def _reaching(self, entries):
        """Per instruction the definitions reaching it, and those of the bytes it finds stacked."""
        calls, known = self.lift.calls, set(self.starts)
        succ = {
            pc: [q for q in ([calls[pc][1]] if pc in calls else self.lift.succ[pc]) if q in known]
            for pc in self.starts
        }
        writes = {pc: self.writes(pc) for pc in self.starts}
        gen = {pc: sum(self._define(pc, s) for s in slots) for pc, slots in writes.items()}
        before = sum(self._define(None, s) for s in SLOTS)
        kill = {pc: sum(self.of_slot[s] for s in slots) for pc, slots in writes.items()}
        stack = Stack(Bits, DEPTH)
        roles = {pc: semantics.role(self.mem[pc]) for pc in self.starts}
        push = {pc: 1 << i for i, pc in enumerate(self.starts)}

        def transfer(pc, state):
            regs, held = state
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
        return solve(graph, Product(Bits, stack), transfer, dict.fromkeys(heads, (before, ()))).IN

    def reach(self, pc, slot):
        """The instructions whose definition of ``slot`` reaches ``pc`` (None: before the code)."""
        found = Bits.members(self.IN[pc][0] & self.of_slot[slot])
        return sorted((self.defs[d] for d in found), key=lambda q: (q is not None, q))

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
        if q is None or q in self.patched or semantics.role(self.mem[q]).ctrl[0] == "jsr":
            return
        if semantics.role(self.mem[q]).stack == "pull":
            for p in self.pushers(q):
                yield from ((p, r) for r in SLOTS if r in semantics.role(self.mem[p]).reads)
        for r in semantics.deps(self.mem[q])[0].get(slot, ()):
            if r in SLOTS:
                yield q, r

    def value(self, pc, slot, loop=None):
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
                alts = dict(self.defined(q, slot, mine if len(at) > 1 else inside) for q in at)
                got = ("any", *alts), 1 + sum(alts.values())
                if len(alts) == 1:
                    got = next(iter(alts.items()))
            self.memo[key] = got if got[1] <= LIMIT else (("reg", slot, pc), 1)
        return self.memo[key]

    def defined(self, q, slot, loop=None):
        """The expression instruction ``q`` gives ``slot``, and its size."""
        if q is None:
            return ("in", slot), 1
        if q in self.patched:
            return ("set", slot, q), 1
        role = semantics.role(self.mem[q])
        if role.ctrl[0] == "jsr":
            callees = self.lift.calls[q][0]
            return ("call", callees[0] if len(callees) == 1 else None, slot, q), 1
        return self.expression(semantics.expressions(self.mem[q])[slot], q, loop)

    def expression(self, tree, q, loop=None):
        """``tree`` of instruction ``q`` (:func:`.semantics.expressions`) over the values its
        inputs hold there, and its size."""
        kind = tree[0]
        if kind == "c":
            return ("const", tree[1]), 1
        if kind == "r":
            return self.value(q, tree[1], loop) if tree[1] in SLOTS else (("reg", tree[1], q), 1)
        if kind in ("L", "O"):
            return self.data(q, loop)
        if kind == "INT_AND" and tree[2] == _BYTE:
            return self.expression(tree[1], q, loop)
        parts = [self.expression(x, q, loop) for x in tree[1:]]
        return (_SYMBOL.get(kind, kind), *(e for e, _ in parts)), 1 + sum(n for _, n in parts)

    def data(self, q, loop=None):
        """The byte instruction ``q`` takes from its operand or the stack, and its size."""
        role = semantics.role(self.mem[q])
        if role.stack == "pull":
            slot = {self.expression(self._pushed(p), p, loop) for p in self.pushers(q)}
            return slot.pop() if len(slot) == 1 else (("pull", q), 1)
        held = range(q + 1, q + role.len)
        fixed = self.patched.isdisjoint(held)
        if role.mode == "imm":
            return (("const", self.mem[q + 1]) if fixed else ("load", "abs", q + 1, q)), 1
        at = int.from_bytes(self.mem[q + 1 : q + role.len], "little") if fixed else None
        return ("load", role.mode, at, q), 1

    def _pushed(self, p):
        return semantics.expressions(self.mem[p])["S", 0]

    def branch(self, pc, ctrl):
        """The :class:`Condition` s of the branch at ``pc``."""
        flag = semantics.REGISTERS[ctrl[1]]
        return tuple(self.setter(q, flag, ctrl[2]) for q in self.reach(pc, flag))

    def setter(self, q, flag, want):
        """The :class:`Condition` where ``flag``, as ``q`` leaves it, is ``want``."""
        if q is not None and q not in self.patched and semantics.role(self.mem[q]).mn == "PLP":
            at = self.pushers(q)
            if len(at) == 1 and semantics.role(self.mem[at[0]]).mn == "PHP":
                before = self.reach(at[0], flag)
                if len(before) == 1:
                    return self.setter(before[0], flag, want)
        kind, *of = self.defined(q, flag)[0]
        if kind == "<=":
            left, relation, right = of[1], ">=", of[0]
        elif kind in _NEGATED:
            left, relation, right = of[0], kind, of[1]
            if left[0] == "-" and semantics.role(self.mem[q]).compares:
                left, right = left[1:]
        else:
            left, relation, right = (kind, *of), "!=", _ZERO
        return Condition(q, left, relation if want else _NEGATED[relation], right)
