"""The code runs have not reached, and the branch sides no path can take (docs/frontier.md).

:func:`frontier` walks, by decoding alone, from each side of an executed branch the runs never
took to the code they did run. :func:`infeasible` proves a side untaken on every path the code
allows: the branch's flag before it holds only the other value (:mod:`.ranges`).
"""

from __future__ import annotations

from typing import NamedTuple

from .flow import memory as oracles
from .flow.graph import Graph
from .isa import OPCODES, length, s8
from .ranges import Code, analyse

__all__ = ["Frontier", "TAKEN", "frontier", "infeasible", "unrun"]

#: Per branch mnemonic the flag it tests and the value that takes it.
TAKEN = {
    "BPL": ("N", 0),
    "BMI": ("N", 1),
    "BVC": ("V", 0),
    "BVS": ("V", 1),
    "BCC": ("C", 0),
    "BCS": ("C", 1),
    "BNE": ("Z", 0),
    "BEQ": ("Z", 1),
}
_FLAGS = ("C", "Z", "N", "V")
_ENDS = {"RTS", "RTI", "BRK", "JAM"}


class Frontier(NamedTuple):
    """An executed branch ``branch`` whose side ``target`` no run took, ``taken`` whether
    that side is the branch taken, and ``unrun`` the instructions decoded from it before
    reaching executed code, ascending."""

    branch: int
    target: int
    taken: bool
    unrun: tuple


def _forms(image, pc, fetches):
    """The opcodes of the instruction at ``pc``: those the runs fetched there, else the
    image's."""
    got = (fetches or {}).get(pc)
    return sorted(set(got)) if got else [image[pc]]


def _operands(image, a, fetches):
    """The values of the operand byte at ``a``: the runs' fetches, else the image's."""
    got = (fetches or {}).get(a)
    return sorted(set(got)) if got else [image[a]]


def _sides(image, pc, fetches):
    """``[(target, taken)]`` of the branch at ``pc``: its fall-through and each target its
    operand's values give."""
    fall = (pc + 2) & 0xFFFF
    out = {(fall, False)}
    for v in _operands(image, (pc + 1) & 0xFFFF, fetches):
        out.add(((fall + s8(v)) & 0xFFFF, True))
    return sorted(out)


def unrun(image, start, executed, fetches=None):
    """The instructions decoded from ``start`` until executed code, a return, an indirect
    jump or an undecodable opcode: each branch's both sides, a ``JSR``'s target and its
    return, a ``JMP``'s target; ascending."""
    seen, todo = set(), [start]
    while todo:
        pc = todo.pop()
        if pc in seen or pc in executed:
            continue
        seen.add(pc)
        for op in _forms(image, pc, fetches):
            mn, mode = OPCODES[op]
            nxt = (pc + length(op)) & 0xFFFF
            word = image[(pc + 1) & 0xFFFF] | image[(pc + 2) & 0xFFFF] << 8
            if mn in _ENDS or (mn == "JMP" and mode != "abs"):
                continue
            if mn == "JMP":
                todo.append(word)
                continue
            if mn == "JSR":
                todo.append(word)
            if mode == "rel":
                todo.append((nxt + s8(image[(pc + 1) & 0xFFFF])) & 0xFFFF)
            todo.append(nxt)
    return tuple(sorted(seen))


def frontier(image, executed, edges, fetches=None):
    """The :class:`Frontier` of each side of each executed branch of ``image`` that no
    ``(pc, next)`` of ``edges`` takes, ``fetches`` (``{address: values}``) the bytes the runs
    fetched where they patch the code; by branch, then target."""
    image, executed, edges = bytes(image), frozenset(executed), frozenset(edges)
    out = []
    for pc in sorted(executed):
        if not any(OPCODES[op][1] == "rel" for op in _forms(image, pc, fetches)):
            continue
        for target, taken in _sides(image, pc, fetches):
            if (pc, target) not in edges:
                out.append(Frontier(pc, target, taken, unrun(image, target, executed, fetches)))
    return out


# pylint: disable-next=too-many-arguments,too-many-locals
def infeasible(image, executed, edges, entries, *, stored=(), volatile=(), fetches=None):
    """``{(branch, target): why}`` of the sides of :func:`frontier` no path takes: before the
    branch, over the executed and unrun code from ``entries`` (computed jumps the ``edges``
    they take), its flag holds only the value of the other side. ``stored`` are the bytes
    the runs may write, the rest of the code constant; ``volatile`` ranges hold no value."""
    image, stored = bytes(image), frozenset(stored)
    sides = frontier(image, executed, edges, fetches)
    starts = set(executed).union(*(f.unrun for f in sides)) if sides else set(executed)
    code = {(p + k) & 0xFFFF for p in starts for k in range(length(image[p]))}
    jumps = {}
    for p, q in sorted(edges):
        if OPCODES[image[p]][0] == "JMP" and OPCODES[image[p]][1] != "abs":
            jumps.setdefault(p, []).append(q)
    sets = {a: set(v) for a, v in (fetches or {}).items() if a in starts}
    graph, consts = Graph.of_lift(image, starts, code - stored, jumps, sets, [], entries)
    before = analyse(Code(graph, oracles.CodeOnly(consts, volatile)))
    out = {}
    for f in sides:
        flag, value = TAKEN[OPCODES[image[f.branch]][0]]
        need = value if f.taken else 1 - value
        held = before.get(f.branch)
        if held is not None and not held.flags[_FLAGS.index(flag)] >> need & 1:
            out[(f.branch, f.target)] = f"{flag} is {1 - need} before ${f.branch:04X}"
    return out
