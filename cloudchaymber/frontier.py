"""The code runs have not reached, and the branch sides no path can take (docs/frontier.md).

:func:`frontier` walks, by decoding alone, from each side of an executed branch the runs never
took to the code they did run. :func:`unreachable` proves a side untaken on every path the code
allows: the branch's flag before it holds only the other value, by the code alone or, given
data values, by :mod:`.ranges`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .flow import lattice as L
from .flow.lattice import ByteSet
from .flow import memory as oracles
from .flow import semantics as S
from .flow.graph import store_bytes
from .flow.memory import INDEXED
from .flow.semantics import of
from .isa import OPCODES, length, s8
from .kept import Kept
from .ranges import Code, _operand, _Op, _registers

__all__ = [
    "Frontier",
    "Relation",
    "Rows",
    "TAKEN",
    "frontier",
    "stored_bits",
    "unrun",
    "unreachable",
    "unreachable_static",
    "unstored",
]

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
    that side is the branch taken (None where a patched offset of zero takes it either way;
    True for a patched ``JMP`` or ``JSR``), and ``unrun`` the instructions decoded from it
    before reaching executed code, ascending."""

    branch: int
    target: int
    taken: bool
    unrun: tuple


def _forms(image, a, fetches):
    """The values of the code byte at ``a``: those the runs fetched there, else the
    image's."""
    got = (fetches or {}).get(a)
    return sorted(set(got)) if got else [image[a]]


def _sides(image, pc, fetches, more=()):
    """``[(target, taken)]`` of the branch at ``pc``: its fall-through and each other target
    its operand's values give, and the targets ``more`` its patched operand may give; the
    fall-through taken either way (None) where one of those is it."""
    fall = (pc + 2) & 0xFFFF
    out = {fall: False}
    for v in _forms(image, (pc + 1) & 0xFFFF, fetches):
        out.setdefault((fall + s8(v)) & 0xFFFF, True)
    for t in more:
        out[t] = None if t == fall else True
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


def frontier(image, executed, edges, fetches=None, targets=None):
    """The :class:`Frontier` of each side of each executed branch of ``image`` that no
    ``(pc, next)`` of ``edges`` takes, ``fetches`` (``{address: values}``) the bytes the runs
    fetched where they patch the code; ``targets`` (``{pc: addresses}``) more targets an
    executed branch or ``JMP``/``JSR`` with a patched operand may take (docs/frontier.md,
    *Patched transfers*); by branch, then target."""
    image, executed, edges = bytes(image), frozenset(executed), frozenset(edges)
    targets = _patched_targets(image, executed, fetches, targets)
    out = []
    for pc in sorted(executed):
        forms = [OPCODES[op] for op in _forms(image, pc, fetches)]
        if any(mode == "rel" for _, mode in forms):
            sides = _sides(image, pc, fetches, targets.get(pc, ()))
        elif pc in targets:
            sides = [(t, True) for t in targets[pc]]
        else:
            continue
        for target, taken in sides:
            if (pc, target) not in edges:
                out.append(Frontier(pc, target, taken, unrun(image, target, executed, fetches)))
    return out


def _patched_targets(image, executed, fetches, targets):
    """``{pc: targets}`` of ``targets`` for the executed branches, ``JMP`` and ``JSR`` of one
    opcode with a patched operand byte (``fetches``), ascending."""
    out = {}
    for pc, got in (targets or {}).items():
        forms = _forms(image, pc, fetches)
        if pc not in executed or len(forms) != 1:
            continue
        mn, mode = OPCODES[forms[0]]
        if mode != "rel" and (mn not in ("JMP", "JSR") or mode != "abs"):
            continue
        if any((pc + k) & 0xFFFF in (fetches or {}) for k in range(1, length(forms[0]))):
            out[pc] = sorted({int(t) & 0xFFFF for t in got})
    return out


# pylint: disable-next=too-many-arguments
def _structure(
    image,
    executed,
    edges,
    entries,
    stored,
    fetches,
    states,
    *,
    kept,
    per_side=True,
    only=None,
    targets=None,
):
    """``(sides, starts, code, groups)``: the frontier of ``image``, its executed and unrun
    instruction starts and their bytes, and ``[(sides, var, graph)]``: the sides that share
    the bytes that vary for their proof (:func:`_variable`, :func:`_side_writes`) and the
    :class:`.flow.graph.Graph` over the starts from ``entries`` with those bytes varying.
    Without ``per_side``, one group whose bytes vary for every side. With ``only`` (a set of
    ``(branch, target)``), the groups hold only those sides, their bytes still varying for
    every side's unrun stores. ``targets`` are :func:`frontier`'s, ``kept`` a :class:`.kept.Kept`.
    """
    sides = frontier(image, executed, edges, fetches, targets)
    starts = set(executed).union(*(f.unrun for f in sides)) if sides else set(executed)
    code = {(p + k) & 0xFFFF for p in starts for k in range(length(image[p]))}
    base = _variable(image, states, stored, fetches, (), only=code)
    if per_side:
        extra = _side_writes(image, sides, starts, base, fetches)
    else:
        every = frozenset().union(*(_store_writes(image, pc) for pc in starts - set(executed)))
        extra = {f: every for f in sides}
    by = {}
    for f in sides:
        if only is None or (f.branch, f.target) in only:
            by.setdefault(extra[f], []).append(f)
    groups = []
    for more, fs in list(by.items()) or [(frozenset(), [])]:
        var = base | more
        jumps = _transfers(image, starts, edges, var, fetches, targets)
        sets = {a: set(v) for a, v in (fetches or {}).items() if a in starts}
        groups.append((fs, var, kept.graph(image, starts, code - var, jumps, sets, entries)))
    return sides, starts, code, groups


def _store_writes(image, pc):
    """The addresses a store at ``pc`` may write by its operand: its byte, through an index the
    256 from its base; none for any other instruction."""
    r = of(*OPCODES[image[pc]])
    if not r.stores or r.mode not in ("abs", "zp", *INDEXED):
        return frozenset()
    lo = image[(pc + 1) & 0xFFFF]
    base = lo if r.mode.startswith("zp") else lo | image[(pc + 2) & 0xFFFF] << 8
    span = range(1) if r.mode in ("abs", "zp") else range(0x100)
    wrap = 0xFF if r.mode.startswith("zp") else 0xFFFF
    return frozenset((base + k) & wrap for k in span)


def _side_writes(image, sides, starts, base, fetches):
    """``{side: addresses}``: what the unrun stores may write that a path not taking the side
    reaches. Unrun code is entered only through frontier sides, so those are the stores of
    the other sides' unrun code. Every unrun store counts where that is unclear: another
    side's unrun code holds a computed jump or a varying byte, or the stores counted may
    write an opcode or a transfer's operand."""
    writes = {pc: _store_writes(image, pc) for f in sides for pc in f.unrun}
    writes = {pc: w for pc, w in writes.items() if w}
    every = frozenset().union(*writes.values()) if writes else frozenset()
    control = set()
    for pc in starts:
        for op in set((fetches or {}).get(pc) or (image[pc],)):
            mn, mode = OPCODES[op]
            control.add(pc)
            if mode == "rel" or mn in ("JMP", "JSR"):
                control.update((pc + k) & 0xFFFF for k in range(1, length(op)))
    unclear, count, own = set(), {}, {}
    for f in sides:
        key = (f.branch, f.target)
        own[key] = {pc for pc in f.unrun if pc in writes}
        for pc in own[key]:
            count[pc] = count.get(pc, 0) + 1
        for pc in f.unrun:
            span = {(pc + k) & 0xFFFF for k in range(length(image[pc]))}
            if OPCODES[image[pc]] == ("JMP", "ind") or span & base:
                unclear.add(key)
    out = {}
    for f in sides:
        key = (f.branch, f.target)
        if unclear - {key}:
            out[f] = every
            continue
        got = frozenset().union(
            *(w for pc, w in writes.items() if count[pc] - (pc in own[key]) > 0)
        )
        out[f] = every if got & control else got
    return out


def _code(image, starts, code, var, graph, volatile, states, held, fixed, reads):
    # pylint: disable=too-many-arguments
    """The :class:`.ranges.Code` of the starts over ``graph`` with ``var`` varying, that the
    value-range proof and :func:`stored_bits` analyse (their arguments)."""
    data = {
        **(held or {}),
        **unstored(image, states, var, volatile, only=(code - var) | set(fixed)),
    }
    memory = oracles.CodeOnly({}, volatile, data)
    for pc, at in (reads or {}).items():
        if pc in starts and at and all(a in data for a in at):
            memory.values[pc] = _union(data, at)
    for pc in starts:
        at = (pc + 1) & 0xFFFF
        if at in var and at in data and any(m == "imm" for _, m, _ in graph.forms[pc]):
            memory.values[pc] = data[at]
    return Code(graph, memory)


def _variable(image, states, stored, fetches, todo, *, only):
    """The bytes of ``only`` (code) that vary: those ``stored`` (the runs may write them), those
    the runs fetched patched (``fetches``), those whose value differs between ``image`` and the
    other start states ``states``, and those a store of the unrun instructions ``todo`` may
    write (:func:`_store_writes`)."""
    out = set(stored) | {a for a, v in (fetches or {}).items() if v}
    if states:
        at = np.asarray(sorted(only), np.intp)
        mem = np.stack([np.frombuffer(bytes(m)[:0x10000], np.uint8)[at] for m in (image, *states)])
        out |= set(at[(mem != mem[0]).any(axis=0)].tolist())
    for pc in todo:
        out |= _store_writes(image, pc)
    return out


# pylint: disable-next=too-many-arguments
def unreachable(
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
    fixed=(),
    reads=None,
    only=None,
    targets=None,
    kept=None,
):
    """``{(branch, target): why}`` of the sides of :func:`frontier` (with ``targets``) no
    path from ``entries`` takes: before the branch its flag holds only the value of the
    other side, by the value-range analysis of :mod:`.ranges` (docs/frontier.md,
    *Unreachable sides*); with ``only`` (``(branch, target)`` pairs), of those sides alone.
    A side a patched operand gives is never unreachable. ``kept`` (a :class:`.kept.Kept`) answers
    what an earlier call given it solved."""
    args = (frozenset(stored), volatile, fetches, states, held, fixed, reads)
    return _ranges_proof(bytes(image), executed, edges, entries, args, only, targets, kept)


def unreachable_static(
    image, starts, entries, *, edges=(), written=None, volatile=(), fetches=None
):
    """:func:`unreachable` over decoded code, run facts optional: ``starts`` the instruction
    starts a decode found (they stand for the executed ones, so every side of each branch
    among them that ``edges`` does not take is a candidate), ``edges`` the transfers known
    besides the decoded flow (computed targets resolved, the runs' edges), ``written`` (bool
    [65536]) the bytes known to be stored besides those the decoded stores' operands give
    (:func:`.flow.graph.store_bytes`), such as the runs' or an indirect store's. The stored
    set is the two together; the proof is the code's alone."""
    image = bytes(image)
    starts = frozenset(starts)
    mask_ = np.zeros(0x10000, bool)
    mask_[sorted(starts)] = True
    stored = store_bytes(np.frombuffer(image, np.uint8), mask_, fetches)
    if written is not None:
        stored |= np.asarray(written, bool)
    return unreachable(
        image,
        starts,
        edges,
        entries,
        stored=np.flatnonzero(stored).tolist(),
        volatile=volatile,
        fetches=fetches,
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _ranges_proof(image, executed, edges, entries, args, only=None, targets=None, kept=None):
    """:func:`unreachable` by the value-range analysis of :mod:`.ranges`; ``args`` its
    ``(stored, volatile, fetches, states, held, fixed, reads)``."""
    stored, volatile, fetches, states, held, fixed, reads = args
    out, kept, options = {}, kept or Kept(), {"only": only, "targets": targets}
    _, starts, code, groups = _structure(
        image, executed, edges, entries, stored, fetches, states, kept=kept, **options
    )
    for sides, var, graph in groups:
        asked = {}
        for f in sides:
            if f.taken is None or OPCODES[image[f.branch]][1] != "rel":
                continue
            flag, value = TAKEN[OPCODES[image[f.branch]][0]]
            want = value if f.taken else 1 - value
            asked[(f.branch, f.target)] = (f.branch, _FLAGS.index(flag), want)
        if not asked:
            continue
        code_ = _code(image, starts, code, var, graph, volatile, states, held, fixed, reads)
        may = kept.possible(code_, asked.values(), _refuted)
        for side, at in asked.items():
            if may[at] is False:
                out[side] = _why(_FLAGS[at[1]], at[2], at[0])
    return out


def _refuted(asked):
    """``(branches, until)`` ending an analysis once each of ``asked`` (``(branch, flag,
    value)``, the flag by its place in the state's) has its value possible before its branch: a
    value a state's flags allow the fixpoint's do too, so no side is left to prove."""
    left = {}
    for branch, flag, want in asked:
        left.setdefault(branch, set()).add((flag, want))

    def until(n, s):
        got = {(f, w) for f, w in left.get(n, ()) if not s.flags[f] >> w & 1}
        if got:
            left[n] = got
        else:
            left.pop(n, None)
        return not left

    return frozenset(left), until


def _why(flag, want, branch):
    return f"{flag} is {1 - want} before ${branch:04X}"


# pylint: disable-next=too-many-arguments
def stored_bits(
    image,
    executed,
    edges,
    entries,
    *,
    stored=(),
    volatile=(),
    fetches=None,
    states=(),
    fixed,
    reads=None,
    writes=None,
    start=None,
    targets=None,
    kept=None,
):
    """``{address: bytes}`` (each a :class:`.flow.lattice.ByteSet`) per byte of ``stored``
    outside the stack page and the ``volatile`` ranges: its value in ``image`` where every
    state of ``states`` holds it too, else any value, and those each store of the executed and
    unrun code from ``entries`` may leave in it, the stored byte's values (``S``) by the
    value-set analysis before the store. A store writes its operand's byte, through an index
    the bytes its index's values reach, else the bytes ``writes`` (``{pc: addresses}``) gives
    it, else any of them. The bounds grow from the start values until the stores leave no
    value outside them, each analysed with the stored bytes holding their bounds; a byte
    growing a second time takes the bound the stores give with every stored byte any value.
    ``start`` (``{address: bytes}``), such as an earlier result over less of the code, is
    where the bounds start besides the start values.
    The other arguments are :func:`unreachable`'s, whose ``held`` the result is; with
    ``targets``, the code they give is analysed too."""
    image, stored = bytes(image), frozenset(stored)
    keep = sorted(a for a in stored if oracles.held(a, volatile))
    first = _start_values(image, states, keep)
    kept, options = kept or Kept(), {"per_side": False, "targets": targets}
    _, starts, code_bytes, groups = _structure(
        image, executed, edges, entries, stored, fetches, states, kept=kept, **options
    )
    _, var, graph = groups[0]

    def step(solution, held, changed):
        code = _code(image, starts, code_bytes, var, graph, volatile, states, held, fixed, reads)
        got = dict(first)
        solution = solution.solve(code, changed)
        for value, at in _stores(code, solution.before, starts, keep, writes or {}):
            for a in at:
                if a in got:
                    got[a] |= value
        return solution, got

    unsolved = kept.first(graph)
    _, bound = step(unsolved, None, ())
    held = {a: v | (start or {}).get(a, 0) & bound[a] for a, v in first.items()}
    grown = set()
    readers = _readers(graph, reads or {}, held)
    solution, changed = unsolved, ()
    while True:
        solution, got = step(solution, held, changed)
        got = {a: v & bound[a] for a, v in got.items()}
        more = [a for a, v in got.items() if v & ~held[a]]
        if not more:
            return got
        changed = sorted(set().union(*(readers[a] for a in more)))
        for a in more:
            held[a] = bound[a] if a in grown else held[a] | got[a]
            grown.add(a)


def _readers(graph, reads, held):
    """Nodes whose memory operands may read each growing byte."""
    readers = {a: set() for a in held}
    for pc, forms in graph.forms.items():
        for a in reads.get(pc) or ():
            if a in readers:
                readers[a].add(pc)
        for _, mode, opd in forms:
            if mode == "imm":
                opd = (pc + 1) & 0xFFFF
            if opd is None:
                continue
            if mode in INDEXED:
                wrap = 0xFF if mode.startswith("zp") else 0xFFFF
                for i in range(256):
                    a = (opd + i) & wrap
                    if a in readers:
                        readers[a].add(pc)
            elif mode in ("imm", "zp", "abs") and opd in readers:
                readers[opd].add(pc)
    return readers


def _start_values(image, states, keep):
    """``{address: bytes}`` of the addresses ``keep``: the value each holds in ``image`` where
    every state of ``states`` holds it too, else any byte (a value init varies is
    variable)."""
    if not keep:
        return {}
    at = np.asarray(keep, np.intp)
    mem = np.stack([np.frombuffer(bytes(m)[:0x10000], np.uint8)[at] for m in (image, *states)])
    same = (mem == mem[0]).all(axis=0)
    return {a: 1 << int(mem[0, k]) if same[k] else L.ByteSet.top for k, a in enumerate(keep)}


def _stores(code, before, starts, keep, writes):
    """``[(bytes, addresses)]`` per store of ``code`` among ``starts`` that a value reaches:
    the bytes it may store (:func:`stored_bits`) and the addresses of ``keep`` it may write."""
    out = []
    for pc in sorted(starts):
        s = before.get(pc)
        if s is None:
            continue
        for form in code.forms.get(pc, ()):
            if form[0] == "?":
                out.append((L.ByteSet.top, keep))
                continue
            r = of(form[0], form[1])
            if not r.stores:
                continue
            op = S.opcode(form[0], form[1])
            v = S.values(op)
            value = L.ByteSet.top
            if v.outs.get("S") is not None:
                o = _Op(pc, r, v, op, form[2], _operand(s, form, v, code.memory, pc))
                value = _registers(s, o, code)[1]["S"]
            out.append((value, _written(s, pc, r, form[2], keep, writes)))
    return out


def _written(s, pc, r, opd, keep, writes):
    """The addresses a store of role ``r`` and operand ``opd`` at ``pc`` may write from state
    ``s`` (:func:`stored_bits`)."""
    if r.mode in ("abs", "zp") and opd is not None:
        return (opd,)
    if pc in writes:
        return tuple(writes[pc])
    if r.mode in INDEXED and opd is not None and not r.wild:
        wrap = 0xFF if r.mode.startswith("zp") else 0xFFFF
        return tuple({(opd + x) & wrap for x in L.ByteSet.values(s.regs[INDEXED[r.mode]])})
    return keep


def _union(data, at):
    """The values (a :class:`.flow.lattice.ByteSet`) ``data`` gives the addresses ``at``."""
    out = 0
    for a in at:
        out |= data[a]
    return out


def unstored(image, states, stored, volatile=(), *, only):
    """``{address: bytes}`` (each a :class:`.flow.lattice.ByteSet`) of the bytes of ``only``
    outside ``stored``, the stack page and the ``volatile`` ranges: the values each holds in
    ``image`` and ``states``."""
    mem = np.stack([np.frombuffer(bytes(m)[:0x10000], np.uint8) for m in (image, *states)])
    keep = np.zeros(0x10000, bool)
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


def _transfers(image, starts, edges, stored, fetches, targets=None):
    """``{pc: targets}`` of the computed jumps among ``starts`` and of the transfers whose
    operand ``stored`` holds: a branch's from its fetched offsets, the others' from
    ``edges``; each with the ``targets`` (:func:`frontier`) given it."""
    taken = {}
    for p, q in edges:
        taken.setdefault(p, set()).add(q)
    out = {}
    for p in sorted(starts):
        mn, mode = OPCODES[image[p]]
        patched = any((p + k) & 0xFFFF in stored for k in range(1, length(image[p])))
        more = set((targets or {}).get(p, ())) if patched else set()
        if mn == "JMP" and mode != "abs" or patched and mn in ("JMP", "JSR"):
            out[p] = sorted(taken.get(p, set()) | more)
        elif patched and mode == "rel":
            fall = (p + 2) & 0xFFFF
            got = {(fall + s8(v)) & 0xFFFF for v in _forms(image, p + 1, fetches)}
            out[p] = sorted(got | more)
    return out


class Root(NamedTuple):
    """A byte or flag a side's chain starts from (:func:`need`): ``kind`` ``cell`` (the byte at
    address ``at``), ``load`` (the byte the instruction at ``pc`` reads through an index or a
    pointer, ``at`` its base), ``operand`` (the patched operand byte at ``at``), ``register``
    (register or flag ``at``) or ``stack`` (the stack item ``at`` deep); it holds the value the
    chain uses before the instruction at ``pc``. ``uses`` holds ``value`` where the side's
    flag depends on its value, ``address`` where on the address of a load."""

    kind: str
    at: object
    pc: int
    uses: frozenset


class Need(NamedTuple):
    """What a frontier side needs (:func:`need`): ``conditions`` ``((pc, flag, value))`` the
    branches it takes on its chain, the side's own last; ``path`` the instructions from the
    chain's start to the branch; ``roots`` the :class:`Root` the chain starts from, those of
    ``value`` use first (the predicate's inputs, in order); ``mask`` per value root the bits
    the side depends on; ``cubes`` an irredundant cube cover (:func:`cover`) of the first value
    root's values taking the side where it is the only one (a flag's one bit); ``relation``
    where there are more, per value of the other value roots (a tuple, in order) the first
    one's cover."""

    branch: int
    target: int
    conditions: tuple
    path: tuple
    roots: tuple
    mask: tuple | None
    cubes: tuple | None
    relation: Relation | Rows | None


class Relation(Mapping):
    """Per value of the other value roots (a tuple, in order) the first one's cover: each
    cover solved when asked, from the first root's values taking the side with the others
    at that value, the others' bits the side does not need ignored (``mask``)."""

    def __init__(self, sat, mask, bits, indices=None):
        self._sat, self._bits = sat, bits
        if indices is None:
            indices = (np.arange(1 << bits),) + tuple(
                np.arange(n) & m for n, m in zip(sat.shape[1:], mask)
            )
        self._indices = indices
        self._shape = tuple(map(len, indices[1:]))

    def __getitem__(self, key):
        key = tuple(key)
        if len(key) != len(self._shape) or not all(0 <= v < n for v, n in zip(key, self._shape)):
            raise KeyError(key)
        row = self._sat[(self._indices[0],) + tuple(i[v] for i, v in zip(self._indices[1:], key))]
        return _cover(ByteSet.of(row), self._bits)

    def __iter__(self):
        return np.ndindex(*self._shape)

    def __len__(self):
        return int(np.prod(self._shape))


class Rows:
    """Exact first-root covers indexed by fixed values of all remaining roots."""

    def __init__(self, nodes, roots, values, tests, domains):
        self.nodes, self.roots, self.tests = nodes, roots, tests
        self.bits = _size(values[0])
        self.first, self.index = domains[0]
        self.sizes = tuple(len(idx) for _, idx in domains[1:])

    def __getitem__(self, key):
        key = tuple(key)
        if len(key) != len(self.sizes) or not all(0 <= v < n for v, n in zip(key, self.sizes)):
            raise KeyError(key)
        grid = (self.first, *key)
        sat = _compute(self.nodes, self.roots, grid, self.tests)
        return cover(np.broadcast_to(sat, self.first.shape)[self.index], self.bits)


_INDIRECT = {"indx": "X", "indy": "Y"}


def need(image, executed, edges, side, *, fetches=None, rows=False):
    """The :class:`Need` of ``side`` (a :class:`Frontier` or ``(branch, target)``) of an
    executed branch of ``image``: from the branch back over the instructions of one
    predecessor in ``edges``, up to a call, a return, a patched opcode or a join, the chain of
    data and address dependences of its flag and of each branch on the way whose flag an
    instruction of the chain sets; each value root's values evaluated through the chain by
    the opcodes' tables, nothing run. A byte of executed code no run patches (``fetches``)
    is a constant, as is the decimal flag where no executed instruction sets it. A side a
    patched operand gives (docs/frontier.md, *Patched transfers*) needs that operand too.
    With ``rows=True`` and multiple value roots, return :class:`Rows` as ``relation``
    and None as ``mask``. Each lookup evaluates just the requested first-root cover."""
    image = bytes(image)
    branch, target = side[0], side[1]
    executed, fetches = frozenset(executed), fetches or {}
    path = _chain(image, branch, edges, fetches)
    cond = {}
    for k, pc in enumerate(path):
        mn = OPCODES[image[pc]][0]
        if mn in TAKEN:
            nxt = path[k + 1] if k + 1 < len(path) else target
            flag, value = TAKEN[mn]
            cond[k] = (((flag, value if nxt != (pc + 2) & 0xFFFF else 1 - value),),)
    last = len(path) - 1
    ways = _ways(image, side, fetches)
    if ways is not None:
        cond[last] = ways
    ctx = _Ctx(image, path, fetches, executed)
    seeds = {last}
    while True:
        roots, sliced, bound = _slice(ctx, {k: _locs(cond.get(k, ())) for k in seeds})
        more = {
            k for k, ws in cond.items() if k not in seeds and _setter(ctx, k, ws[0][0][0]) in sliced
        }
        if not more:
            break
        seeds |= more
    roots.sort(key=lambda r: (r.at in S.FLAG_INPUTS, _KINDS.index(r.kind), r.pc, str(r.at)))
    values = [r for r in roots if "value" in r.uses]
    roots = tuple(values) + tuple(r for r in roots if "value" not in r.uses)
    nodes, inputs, tests = _evaluate(ctx, sorted(seeds), cond, sliced, bound, values)
    domains = _domains(nodes, inputs, values)
    conditions = tuple(
        (path[k], _named(loc), v) for k in sorted(seeds) for w in cond.get(k, ()) for loc, v in w
    )
    if rows and len(values) > 1:
        relation = Rows(nodes, inputs, values, tests, domains)
        return Need(branch, target, conditions, tuple(path), roots, None, None, relation)
    grid = np.ix_(*(d for d, _ in domains))
    sat = np.broadcast_to(_compute(nodes, inputs, grid, tests), tuple(len(d) for d, _ in domains))
    mask = tuple(int(d[_mattering(sat, k)]) for k, (d, _) in enumerate(domains))
    indices = tuple(i for _, i in domains)
    cubes = relation = None
    if len(values) <= 1:
        cubes = cover(sat[indices[0]] if values else sat, _size(values[0]) if values else 0)
    else:
        relation = Relation(sat, mask[1:], _size(values[0]), indices)
    return Need(branch, target, conditions, tuple(path), roots, mask, cubes, relation)


_KINDS = ("cell", "load", "operand", "stack", "register")


def _ways(image, side, fetches):
    """The ways ``side`` is taken where a patched operand gives it, each ``((loc, value))``
    (a flag or ``("m", address)``), else None: a ``JMP`` or ``JSR``'s patched operand bytes
    holding the target's; a branch's flag taking it with the offset to the target, or, taken
    either way (``taken`` None), its flag not taking it."""
    branch, target = side[0], side[1]
    mn, mode = OPCODES[image[branch]]
    if mode == "rel":
        fall = (branch + 2) & 0xFFFF
        opd = (branch + 1) & 0xFFFF
        offsets = {(fall + s8(v)) & 0xFFFF for v in _forms(image, opd, fetches)}
        either = getattr(side, "taken", False) is None
        if opd not in fetches or (target in offsets if target != fall else not either):
            return None
        flag, value = TAKEN[mn]
        taken = ((flag, value), (("m", opd), (target - fall) & 0xFF))
        return (((flag, 1 - value),), taken) if either else (taken,)
    if mn not in ("JMP", "JSR") or mode != "abs":
        return None
    way = tuple(
        (("m", (branch + k) & 0xFFFF), target >> 8 * (k - 1) & 0xFF)
        for k in (1, 2)
        if (branch + k) & 0xFFFF in fetches
    )
    return (way,) if way else None


def _locs(ways):
    """The flags and bytes the ways of a condition test, in order."""
    return tuple(dict.fromkeys(loc for w in ways for loc, _ in w))


def _named(loc):
    """A condition's flag, or its byte's address."""
    return loc if isinstance(loc, str) else loc[1]


def _size(root):
    """The bits of a root's value: a flag's one, a byte's eight."""
    return 1 if root.at in S.FLAG_INPUTS else 8


def _chain(image, branch, edges, fetches):
    """The instructions from the start of ``branch``'s chain to it: back over the one
    predecessor of each, up to a join, a call, a return, a patched opcode or a repeat."""
    preds = {}
    for p, q in edges:
        preds.setdefault(q, set()).add(p)
    path, seen = [branch], {branch}
    while True:
        ps = preds.get(path[-1], ())
        if len(ps) != 1:
            break
        (p,) = ps
        if p in seen or len(_forms(image, p, fetches)) > 1:
            break
        if of(*OPCODES[image[p]]).ctrl[0] in ("jsr", "rts", "rti", "brk", "jam"):
            break
        path.append(p)
        seen.add(p)
    return path[::-1]


class _Ctx:  # pylint: disable=too-few-public-methods
    """A chain's image, instructions, patched bytes and constants (:func:`need`)."""

    def __init__(self, image, path, fetches, executed):
        self.image, self.path, self.fetches = image, path, fetches
        self.code = {(p + k) & 0xFFFF for p in executed for k in range(length(image[p]))}
        self.decimal = any(("D", 1) in of(*OPCODES[image[p]]).const for p in executed)

    def const(self, a):
        """Whether the byte at ``a`` is executed code no run patches."""
        return a in self.code and a not in self.fetches

    def operand(self, pc):
        """The instruction at ``pc``'s operand, None where a byte of it is patched."""
        n = length(self.image[pc])
        if n == 1 or any((pc + k) & 0xFFFF in self.fetches for k in range(1, n)):
            return None
        lo, hi = self.image[(pc + 1) & 0xFFFF], self.image[(pc + 2) & 0xFFFF]
        return lo if n == 2 else lo | hi << 8


def _setter(ctx, k, flag):
    """The last instruction of the chain before its ``k``-th that sets ``flag``."""
    for j in range(k - 1, -1, -1):
        if flag in S.values(ctx.image[ctx.path[j]]).outs:
            return j
    return None


def _store_at(ctx, pc):
    """``(kind, address)`` of what the instruction at ``pc`` stores: ``push``, ``mem`` at a
    known address, ``any`` where its address varies, None where it stores nothing."""
    r = of(*OPCODES[ctx.image[pc]])
    if r.stack == "push" and "S" in S.values(ctx.image[pc]).outs:
        return "push", None
    if not r.stores:
        return None
    opd = ctx.operand(pc)
    if r.mode in ("abs", "zp") and opd is not None:
        return "mem", opd
    return "any", (r.mode, opd)


def _may_hit(how, a):
    """Whether a store of varying address ``how`` ``(mode, operand)`` may write ``a``."""
    mode, opd = how
    if opd is None or mode in ("indx", "indy", "ind"):
        return True
    if mode in ("zpx", "zpy"):
        return a < 0x100
    if mode in ("absx", "absy"):
        return (a - opd) & 0xFFFF < 0x100
    return True


def _slice(ctx, seeds):
    """``(roots, sliced, bound)`` of the chain's flags ``seeds`` ``{k: flag}``: the
    :class:`Root` it starts from, the chain's indexes of the instructions computing a value
    it uses, and per index the cell roots that hold before it."""
    live, roots, sliced, bound = {}, {}, set(), {}

    def use(loc, uses):
        live[loc] = live.get(loc, frozenset()) | uses

    def root(kind, at, pc, uses):
        key = (kind, at, pc)
        roots[key] = roots.get(key, frozenset()) | uses

    path = ctx.path
    for k in range(len(path) - 1, -1, -1):
        pc = path[k]
        for loc in seeds.get(k, ()):
            use(loc, frozenset(("value",)))
        op = ctx.image[pc]
        r, v = of(*OPCODES[op]), S.values(op)
        store = _store_at(ctx, pc)
        if store and store[0] == "any":
            for loc in [x for x in live if x[0] == "m" and _may_hit(store[1], x[1])]:
                uses = live.pop(loc)
                kind = "operand" if loc[1] in ctx.fetches else "cell"
                root(kind, loc[1], path[k + 1], uses)
                bound.setdefault(k + 1, []).append((kind, loc[1]))
        if r.value == "sp" or r.ctrl[0] == "rti":
            for loc in [x for x in live if x[0] == "s"]:
                uses = live.pop(loc)
                root("stack", loc[1], path[k + 1], uses)
        defs = {}
        for o in v.outs:
            if o == "S":
                if store and store[0] == "push":
                    defs[("s", 0)] = o
                elif store and store[0] == "mem":
                    defs[("m", store[1])] = o
            elif o != "SP" or "SP" in live:
                defs[o] = o
        hits = [(loc, live.pop(loc)) for loc in list(live) if loc in defs]
        if r.stack in ("push", "pull"):
            step = 1 if r.stack == "push" else -1
            moved = {}
            for loc in list(live):
                if loc[0] == "s":
                    moved[("s", loc[1] - step)] = live.pop(loc)
            live.update(moved)
        for loc, uses in hits:
            if "value" in uses:
                sliced.add(k)
            ins = v.outs[defs[loc]]
            if ins is None:
                root("register", loc if isinstance(loc, str) else str(loc), path[k + 1], uses)
                continue
            for x in ins:
                if x == "M":
                    _resolve(ctx, k, r, v, uses, use, root)
                elif x == "D" and not ctx.decimal:
                    continue
                else:
                    use(x, uses)
    for loc, uses in live.items():
        if isinstance(loc, str):
            root("register", loc, path[0], uses)
        elif loc[0] == "m" and not ctx.const(loc[1]):
            root("operand" if loc[1] in ctx.fetches else "cell", loc[1], path[0], uses)
        elif loc[0] == "s":
            root("stack", loc[1], path[0], uses)
    return [Root(kind, at, pc, uses) for (kind, at, pc), uses in roots.items()], sliced, bound


def _resolve(ctx, k, r, v, uses, use, root):
    """Make live, or a root, the data byte ``M`` the chain's ``k``-th instruction reads."""
    pc = ctx.path[k]
    if v.m == "stack":
        use(("s", 0), uses)
        return
    if v.m == "imm":
        if (pc + 1) & 0xFFFF in ctx.fetches:
            use(("m", (pc + 1) & 0xFFFF), uses)
        return
    opd = ctx.operand(pc)
    if r.mode in ("abs", "zp") and opd is not None:
        if not ctx.const(opd):
            use(("m", opd), uses)
        return
    address = frozenset(("address",))
    root("load", opd, pc, uses)
    if r.mode in INDEXED:
        use("XY"[INDEXED[r.mode] - 1], address)
    elif r.mode in _INDIRECT:
        use(_INDIRECT[r.mode], address)
        if r.mode == "indy" and opd is not None:
            use(("m", opd), address)
            use(("m", (opd + 1) & 0xFF), address)
    for j in range(1, r.len):
        if opd is None and (pc + j) & 0xFFFF in ctx.fetches:
            use(("m", (pc + j) & 0xFFFF), address)


@dataclass(eq=False)
class _Expr:
    """A root or an opcode output, with the union of bits requested by its users."""

    op: int | None = None
    out: str | None = None
    args: tuple = ()
    mask: int = 0


@lru_cache(maxsize=4096)
def _inputs(op, out, mask, constants):
    """Input bits that can change a requested output bit with constants fixed."""
    table = S.table(op, out)
    if table is None:
        return tuple(S.SIZE[a] - 1 for a in S.values(op).outs[out])
    fixed = tuple(slice(None) if c is None else c for c in constants)
    data = table[fixed] & mask
    axes = iter(range(data.ndim))
    return tuple(_mattering(data, next(axes)) if c is None else 0 for c in constants)


@lru_cache(maxsize=512)
def _domain(bits, mask):
    """Sorted submasks and the index representing each original value."""
    values = np.arange(1 << bits)
    reps = values[values & mask == values]
    return reps, np.searchsorted(reps, values & mask)


def _domains(nodes, roots, values):
    """Propagate bit demand backwards through the chain in reverse definition order."""
    for node in reversed(nodes):
        if node.mask:
            constants = tuple(None if isinstance(x, _Expr) else x for x in node.args)
            masks = _inputs(node.op, node.out, node.mask, constants)
            for x, m in zip(node.args, masks):
                if isinstance(x, _Expr):
                    x.mask |= m
    return tuple(_domain(_size(r), x.mask) for x, r in zip(roots, values))


def _compute(nodes, roots, grid, tests):
    """Evaluate live outputs on representatives of each root's equivalence classes."""
    data = dict(zip(roots, grid))

    def read(x):
        return data.get(x, 0) if isinstance(x, _Expr) else x

    for node in nodes:
        if not node.mask:
            continue
        args = tuple(map(read, node.args))
        t = S.table(node.op, node.out)
        if t is None:
            env = dict(zip(S.values(node.op).outs[node.out], args))
            data[node] = S.evaluate(node.op, env, [node.out])[node.out]
        else:
            data[node] = t[args] if args else t.item()
    sat = True
    for ways in tests:
        took = False
        for way in ways:
            hit = True
            for x, value in way:
                hit = hit & (np.asarray(read(x)) == value)
            took = took | hit
        sat = sat & took
    return sat


def _tests(ctx, ways, env, mem):
    """Bind each comparison to the expression holding its byte or flag."""

    def bind(loc):
        x = env.get(loc, 0) if isinstance(loc, str) else _byte(ctx, mem, loc[1])
        if isinstance(x, _Expr):
            x.mask = 255
        return x

    return [[(bind(loc), value) for loc, value in way] for way in ways]


def _evaluate(ctx, seeds, cond, sliced, bound, values):
    """Trace opcode outputs and branch tests before choosing the roots' domains."""
    axis = {(r.kind, r.at, r.pc): _Expr() for r in values}
    nodes, tests = [], []
    env, mem, stack = {}, {}, []
    start = ctx.path[0] if ctx.path else None
    for (kind, at, pc), g in axis.items():
        if pc != start:
            continue
        if kind == "register":
            env[at] = g
        elif kind in ("cell", "operand"):
            mem[at] = g
    deep = [at for (kind, at, pc) in axis if kind == "stack" and pc == start]
    if deep:
        stack = [
            axis[("stack", d, start)] if ("stack", d, start) in axis else 0
            for d in range(max(deep), -1, -1)
        ]
    for k, pc in enumerate(ctx.path):
        for kind, a in bound.get(k, ()):
            if (kind, a, pc) in axis:
                mem[a] = axis[(kind, a, pc)]
        for (kind, at, at_pc), g in axis.items():
            if at_pc == pc and pc != start and kind == "stack":
                stack[-1 - at] = g
        if k in seeds:
            if cond.get(k):
                tests.append(_tests(ctx, cond[k], env, mem))
            continue
        op = ctx.image[pc]
        r, v = of(*OPCODES[op]), S.values(op)
        m = _data(ctx, pc, r, v, env, mem, stack, axis)
        if k not in sliced:
            if r.stack == "push":
                stack.append(0)
            continue
        ins = {**env, "M": m}
        got = {}
        for o, axes in v.outs.items():
            if axes is None:
                continue
            got[o] = _Expr(op, o, tuple(ins.get(a, 0) for a in axes))
            nodes.append(got[o])
        store = _store_at(ctx, pc)
        for o, x in got.items():
            if o == "S":
                if store and store[0] == "push":
                    stack.append(x)
                elif store and store[0] == "mem":
                    mem[store[1]] = x
            elif o != "SP":
                env[o] = x
        if r.stack == "push" and "S" not in got:
            stack.append(0)
    return nodes, tuple(axis.values()), tests


def _data(ctx, pc, r, v, env, mem, stack, axis):
    """The data byte the instruction at ``pc`` reads, its pull popped from ``stack``."""
    if v.m == "stack" or r.stack == "pull":
        return stack.pop() if stack else 0
    if v.m is None:
        return 0
    if v.m == "imm":
        at = (pc + 1) & 0xFFFF
        return mem.get(at, ctx.image[at])
    opd = ctx.operand(pc)
    if r.mode in ("abs", "zp") and opd is not None:
        if opd in mem:
            return mem[opd]
        return ctx.image[opd]
    return axis.get(("load", opd, pc), 0)


def _byte(ctx, mem, a):
    """The byte at ``a`` on the chain: its value stored or rooted there, else the image's."""
    return mem[a] if a in mem else ctx.image[a]


def _mattering(sat, k):
    """Compare paired halves for each bit of a power-of-two axis using strided views."""
    rows = np.moveaxis(sat, k, 0)
    n = len(rows)
    mask = 0
    for i in range(n.bit_length() - 1):
        step = 1 << i
        pairs = rows.reshape((n // (2 * step), 2, step, *rows.shape[1:]))
        if not np.array_equal(pairs[:, 0], pairs[:, 1]):
            mask |= step
    return mask


def cover(sat, bits=8):
    """An irredundant cover by prime cubes ``((mask, bits))`` of the values ``v`` of ``bits``
    bits where boolean ``sat[v]``: each cube the values with ``v & mask == bits``, a value
    one cube alone holds covered by it; ``(0, 0)`` every value, ``()`` none. Ordered by mask
    width, mask, bits."""
    sat = np.asarray(sat, bool).reshape(-1)
    return _cover(ByteSet.of(sat), bits)


@lru_cache(maxsize=1 << 12)
def _cover(members, bits):
    """:func:`cover` of the set ``members`` (bit ``v`` value ``v``) of ``bits``-bit values."""
    n = 1 << bits
    if not members:
        return ()
    if members == (1 << n) - 1:
        return ((0, 0),)
    if not members & (members - 1):
        return ((n - 1, members.bit_length() - 1),)
    sat = ByteSet.mask(members)[:n]
    cube = sat.reshape((2,) * bits)
    for i in range(bits):
        both = np.take(cube, [0], axis=i) & np.take(cube, [1], axis=i)
        cube = np.concatenate([cube, both], axis=i)
    prime = cube.copy()
    for i in range(bits):
        free = np.broadcast_to(np.take(cube, [2], axis=i), cube.shape)
        fixed = (np.arange(3) < 2).reshape([3 if k == i else 1 for k in range(bits)])
        prime &= ~(free & fixed)
    digits = np.argwhere(prime)
    weight = 1 << np.arange(bits - 1, -1, -1)
    masks = ((digits < 2) * weight).sum(axis=1)
    vals = ((digits == 1) * weight).sum(axis=1)
    primes = list(zip(masks.tolist(), vals.tolist()))
    v = np.arange(n)
    held = (v[None, :] & masks[:, None]) == vals[:, None]
    cells = [ByteSet.of(row) for row in held]
    best = _least(members, cells)
    return tuple(sorted((primes[i] for i in best), key=lambda c: (bin(c[0]).count("1"), *c)))


def _least(members, cells):
    """An irredundant cover of ``members`` by ``cells`` (sets), as indexes: the cells some
    member has alone, then the cell holding most members left, until none is left; then each
    cell the others cover dropped."""
    holders = {}
    for i, c in enumerate(cells):
        for x in ByteSet.values(c):
            holders.setdefault(x, []).append(i)
    chosen = sorted({hs[0] for hs in holders.values() if len(hs) == 1})
    left = members
    for i in chosen:
        left &= ~cells[i]
    while left:
        i = max(range(len(cells)), key=lambda i: (bin(cells[i] & left).count("1"), -i))
        chosen.append(i)
        left &= ~cells[i]
    for i in sorted(chosen, key=lambda i: bin(cells[i]).count("1")):
        rest = 0
        for j in chosen:
            if j != i:
                rest |= cells[j]
        if members & ~rest == 0:
            chosen.remove(i)
    return chosen


# --- the code-only proof: flags and register value sets over the code's structure ---------
