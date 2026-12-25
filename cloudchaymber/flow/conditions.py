"""What a register or flag holds at each instruction, read off the P-Code of the definitions
reaching it, what each conditional branch compares and which constants meet which variable
(docs/flow.md, *Conditions*)."""

from __future__ import annotations

import operator
from functools import cached_property
from typing import NamedTuple

import networkx as nx

from ..isa import s8
from . import semantics
from .graph import Graph, callee_writes
from .lattice import Bits, Product, Stack
from .solve import solve

__all__ = [
    "LIMIT",
    "SLOTS",
    "Condition",
    "Constant",
    "Definitions",
    "Switch",
    "conditions",
    "fold",
    "variable",
]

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
_HOLDS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">=": operator.ge}
_STEPS = {"+": 1, "-": -1}
_FIXED = ("abs", "zp")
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

    def folded(self):
        """The condition with its sides :func:`fold` ed."""
        return self._replace(left=fold(self.left), right=fold(self.right))

    def holds(self):
        """Whether it always (True) or never (False) holds, None where a side is no constant."""
        if self.left[0] == self.right[0] == "const":
            return _HOLDS[self.relation](self.left[1], self.right[1])
        return None


class Constant(NamedTuple):
    """The immediate ``value`` of the instruction at ``pc`` meets the variable at address
    ``variable``: the instruction at ``site`` stores it there, or compares it with the bits
    ``mask`` of what was loaded from there."""

    pc: int
    value: int
    variable: int
    site: int
    mask: int = 0xFF


class Switch(NamedTuple):
    """Consecutive branches that compare ``variable`` with a constant each: ``cases``
    ``((value, branch, target), ...)``, ``default`` where control is after the last."""

    variable: int
    cases: tuple
    default: int


def fold(expr):
    """``expr`` with runs of constant steps summed, to the nearest side of zero, neutral masks
    dropped and equal alternatives made one."""
    kind, *args = (fold(x) if isinstance(x, tuple) else x for x in expr)
    if kind in _STEPS and args[1][0] == "const":
        base, step = args[0], _STEPS[kind] * args[1][1]
        if base[0] in _STEPS and base[2][0] == "const":
            base, step = base[1], step + _STEPS[base[0]] * base[2][1]
        step = (step + 0x80) % 0x100 - 0x80
        return ("+" if step > 0 else "-", base, ("const", abs(step))) if step else base
    if kind == "&" and args[1] == ("const", 0xFF) or kind == "any" and len(set(args)) == 1:
        return args[0]
    return (kind, *args)


def variable(expr):
    """The address of the one variable whose value ``expr`` is, else None."""
    return expr[2] if expr[0] == "load" and expr[1] in _FIXED else None


def _variables(expr, mask=0xFF):
    """``{(variable, mask)}`` of each value ``expr`` may be, the variable None where it is none."""
    if expr[0] == "&" and expr[2][0] == "const":
        return _variables(expr[1], mask & expr[2][1])
    if expr[0] == "any":
        return set().union(*(_variables(x, mask) for x in expr[1:]))
    return {(variable(expr), mask)}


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

    def constants(self):
        """The :class:`Constant` s of the code, by site: the immediates compared with a value
        that is a variable's whichever way control came, and those a store to one address may
        put there, also through register moves. A patched operand is no constant."""
        for pc in self.starts:
            role, met = self.role(pc), ()
            if role.compares and role.mode == "imm" and pc + 1 not in self.patched:
                met = {(pc, *of) for of in _variables(self.value(pc, role.arg))}
            elif role.stored:
                at = variable(self._data(pc)[0])
                met = {(q, at, 0xFF) for q in self._immediates(pc, role.stored)}
            if None not in {at for _, at, _ in met}:
                yield from (
                    Constant(q, self.mem[q + 1], at, pc, mask) for q, at, mask in sorted(met)
                )

    def _immediates(self, pc, slot):
        """The immediate loads whose value ``slot`` may hold before ``pc``, through moves."""
        seen, todo = set(), {(pc, slot)}
        while todo:
            seen |= todo
            found = [(q, self.role(q)) for at in todo for q in self.reach(*at)]
            todo = {(q, role.arg[0]) for q, role in found if role.value == "move"} - seen
            for q, role in found:
                if role.value == "load" and role.mode == "imm" and q + 1 not in self.patched:
                    yield q

    def switches(self):
        """``{first comparison: Switch}`` of the runs of at least two branches that compare one
        variable with different constants, all for equality or all not, each the next branch by
        address and the first that control meets where the last found no match."""
        runs = [[]]
        for pc in (pc for pc in self.starts if self.role(pc).ctrl[0] == "br"):
            case, last = self._case(pc), runs[-1]
            if last and not (
                case
                and case[:2] == last[0][:2]
                and case[2] not in {of[2] for of in last}
                and self._meets(last[-1][5]) == pc
            ):
                runs.append([])
            if case:
                runs[-1].append(case)
        return {
            run[0][6]: Switch(run[0][0], tuple(of[2:5] for of in run), run[-1][5])
            for run in runs
            if len(run) > 1
        }

    def _case(self, pc):
        """``(variable, relation, value, pc, target, default, setter)`` of a branch that compares a
        variable with a constant for equality or not: control is at ``target`` where they are
        equal; else None."""
        of = self.branch(pc)
        if len(of) != 1 or pc + 1 in self.patched:
            return None
        setter, left, relation, right = of[0].folded()
        at = variable(left)
        if at is None or right[0] != "const" or relation not in ("==", "!="):
            return None
        ways = pc + 2 + s8(self.mem[pc + 1]), pc + 2
        return at, relation, right[1], pc, *(ways if relation == "==" else ways[::-1]), setter

    def _meets(self, pc):
        """The first branch control at ``pc`` meets, None where its way there is not one."""
        seen = set()
        while pc not in seen and self.role(pc).ctrl[0] != "br":
            seen.add(pc)
            to = [self.lift.calls[pc][1]] if pc in self.lift.calls else self.lift.succ.get(pc, ())
            if len(to) != 1:
                return None
            (pc,) = to
        return None if pc in seen else pc
