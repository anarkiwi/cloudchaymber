"""The code runs have not reached, and the branch sides no path can take (docs/frontier.md).

:func:`frontier` walks, by decoding alone, from each side of an executed branch the runs never
took to the code they did run. :func:`infeasible` proves a side untaken on every path the code
allows: the branch's flag before it holds only the other value (:mod:`.ranges`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .flow import memory as oracles
from .flow.graph import Graph, callee_writes
from .isa import OPCODES, length, s8
from .ranges import Code, analyse

__all__ = ["Frontier", "TAKEN", "frontier", "infeasible", "unrun", "unstored"]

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


def _forms(image, a, fetches):
    """The values of the code byte at ``a``: those the runs fetched there, else the
    image's."""
    got = (fetches or {}).get(a)
    return sorted(set(got)) if got else [image[a]]


def _sides(image, pc, fetches):
    """``[(target, taken)]`` of the branch at ``pc``: its fall-through and each other target
    its operand's values give."""
    fall = (pc + 2) & 0xFFFF
    out = {fall: False}
    for v in _forms(image, (pc + 1) & 0xFFFF, fetches):
        out.setdefault((fall + s8(v)) & 0xFFFF, True)
    return sorted(out.items())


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
def infeasible(
    image,
    executed,
    edges,
    entries,
    *,
    stored=(),
    volatile=(),
    fetches=None,
    states=(),
    held=None,
    fixed=None,
    reads=None,
):
    """``{(branch, target): why}`` of the sides of :func:`frontier` no path takes: before the
    branch, over the executed and unrun code from ``entries``, its flag holds only the value
    of the other side. ``stored`` are the bytes the runs may write and ``volatile`` ranges hold
    no value; every other byte of the code, and of ``fixed`` (None: every byte), holds its
    value in ``image`` or in one of the other start states ``states`` (images of the whole
    address space), read direct or through an index, and any other byte any value; an
    executed load all of whose certified addresses ``reads`` (``{pc: addresses}``) gives hold
    such values reads theirs alone;
    ``held`` ``{address: bytes}`` (each a :class:`.flow.lattice.ByteSet`) bounds a stored byte
    to the values it may hold, its start values among them.
    A computed jump, or a transfer whose operand is stored, goes where ``edges`` and the
    fetched operands take it."""
    image, stored = bytes(image), frozenset(stored)
    sides = frontier(image, executed, edges, fetches)
    starts = set(executed).union(*(f.unrun for f in sides)) if sides else set(executed)
    code = {(p + k) & 0xFFFF for p in starts for k in range(length(image[p]))}
    jumps = _transfers(image, starts, edges, stored, fetches)
    sets = {a: set(v) for a, v in (fetches or {}).items() if a in starts}
    graph, _ = Graph.of_lift(image, starts, code - stored, jumps, sets, [], entries)
    graph.maydef = callee_writes(graph)
    only = None if fixed is None else code | set(fixed)
    data = {**(held or {}), **unstored(image, states, stored, volatile, only)}
    memory = oracles.CodeOnly({}, volatile, data)
    for pc, at in (reads or {}).items():
        if pc in starts and at and all(a in data for a in at):
            memory.values[pc] = _union(data, at)
    before = analyse(Code(graph, memory))
    out = {}
    for f in sides:
        flag, value = TAKEN[OPCODES[image[f.branch]][0]]
        need = value if f.taken else 1 - value
        got = before.get(f.branch)
        if got is not None and not got.flags[_FLAGS.index(flag)] >> need & 1:
            out[(f.branch, f.target)] = f"{flag} is {1 - need} before ${f.branch:04X}"
    return out


def _union(data, at):
    """The values (a :class:`.flow.lattice.ByteSet`) ``data`` gives the addresses ``at``."""
    out = 0
    for a in at:
        out |= data[a]
    return out


def unstored(image, states, stored, volatile=(), only=None):
    """``{address: bytes}`` (each a :class:`.flow.lattice.ByteSet`) of the bytes outside
    ``stored``, the stack page and the ``volatile`` ranges, of ``only`` where given: the
    values each holds in ``image`` and ``states``."""
    mem = np.stack([np.frombuffer(bytes(m)[:0x10000], np.uint8) for m in (image, *states)])
    keep = np.ones(0x10000, bool)
    if only is not None:
        keep[:] = False
        keep[sorted(only)] = True
    keep[0x100:0x200] = False
    keep[sorted(stored)] = False
    for lo, hi in volatile:
        keep[lo:hi] = False
    same = keep & (mem == mem[0]).all(axis=0)
    out = {int(a): 1 << int(mem[0, a]) for a in np.flatnonzero(same)}
    for a in np.flatnonzero(keep & ~same):
        out[int(a)] = sum(1 << int(v) for v in set(mem[:, a].tolist()))
    return out


def _transfers(image, starts, edges, stored, fetches):
    """``{pc: targets}`` of the computed jumps among ``starts`` and of the transfers whose
    operand ``stored`` holds: a branch's from its fetched offsets, the others' from
    ``edges``."""
    taken = {}
    for p, q in edges:
        taken.setdefault(p, set()).add(q)
    out = {}
    for p in sorted(starts):
        mn, mode = OPCODES[image[p]]
        patched = any((p + k) & 0xFFFF in stored for k in range(1, length(image[p])))
        if mn == "JMP" and mode != "abs" or patched and mn in ("JMP", "JSR"):
            out[p] = sorted(taken.get(p, ()))
        elif patched and mode == "rel":
            fall = (p + 2) & 0xFFFF
            out[p] = sorted({(fall + s8(v)) & 0xFFFF for v in _forms(image, p + 1, fetches)})
    return out
