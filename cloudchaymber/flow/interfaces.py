"""What each routine of a program takes, returns and destroys in ``A``, ``X`` and ``Y``, through
the routines it calls (docs/flow.md, *Interfaces*)."""

from __future__ import annotations

from typing import NamedTuple

import networkx as nx

from .graph import ANY, Graph, flow_writes, register_bits
from .lattice import Bits
from .semantics import role
from .solve import solve

__all__ = ["Interface", "interfaces"]

#: An effect holds the registers some path reads before writing them (bits 0-3) and those some
#: returning path leaves (bits 4-7); bit 3's register none touches: it is left where any returns.
LEFT = 0xF0


class Interface(NamedTuple):
    """A routine's registers: ``clobbers`` it may write, ``inputs`` it may read before writing
    them, ``outputs`` it writes on every path to a return and some caller may then read,
    ``direct`` its own instructions write; ``callees`` the routines it calls or continues in,
    ascending; ``certain`` whether every transfer it reaches has known targets."""

    clobbers: frozenset
    inputs: frozenset
    outputs: frozenset
    direct: frozenset
    callees: tuple
    certain: bool


def interfaces(mem, starts, entries=(), *, jumps=None, known=None):
    """``{entry: Interface}`` of the routines among the instructions at ``starts`` of the 64K
    image ``mem``: those at ``entries``, every callee and every computed target. ``jumps``
    ``{transfer: targets}`` are the computed or patched transfers', ``known`` ``{address:
    (reads, writes)}`` the registers of routines outside ``starts`` (docs/flow.md,
    *Interfaces*)."""
    mem, starts = bytes(mem), frozenset(starts)
    roles = {pc: role(mem[pc]) for pc in starts}
    regs = {**(known or {}), **{pc: (r.reads, r.writes) for pc, r in roles.items()}}
    reads, writes = ({n: register_bits(rw[i]) for n, rw in regs.items()} for i in (0, 1))
    jumps = {pc: ts if regs.keys() >= set(ts) else () for pc, ts in (jumps or {}).items()}
    graph = Graph.of_code(mem, starts, entries, jumps=jumps)
    heads = starts.intersection(
        {*entries}.union(*jumps.values(), *(callees for callees, _ in graph.calls.values()))
    )
    may = flow_writes(graph, writes)
    own = {n: reads.get(n, 7) | LEFT & ~(writes.get(n, 0) << 4) for n in may}
    stuck = {pc for pc, r in roles.items() if r.ctrl[0] == "jam"}
    effect = _effects(graph, own, {n for n in may if not graph.out(n)} - stuck)
    wanted = _wanted(graph, effect)
    inside = nx.DiGraph()
    inside.add_nodes_from(heads)
    inside.add_edges_from(
        (n, q) for n in starts for q in graph.out(n) if q in regs and q not in heads
    )
    got = {}
    for e in sorted(heads):
        body = {e, *nx.descendants(inside, e)}
        out = {q for n in body for q in graph.out(n) if q != e or q in graph.calls.get(n, ((),))[0]}
        left = effect[e] >> 4
        got[e] = Interface(
            _names(may[e]),
            _names(effect[e]),
            _names(wanted[e] & ~left if left else 0),
            frozenset().union(*(_names(writes[n]) for n in body)),
            tuple(sorted(out & heads)),
            not may[e] & ANY,
        )
    return got


def _names(bits):
    return frozenset(r for i, r in enumerate("AXY") if bits >> i & 1)


def _effects(graph, own, exits):
    """``{node: effect}`` of the paths from each node of ``own`` to a return, ``own`` each's
    effect alone. A state is the effect past the node, over it (bits 8-15) the node's own: a
    call's is its callees'."""
    calls = graph.calls

    def transfer(_, state):
        first = state >> 8
        return [(None, first & 0xF | state & 0x11 * (first >> 4))]

    def refine(q, _tag, n, out, _state):
        callees, ret = calls.get(n, ((), q))
        return (out if q == ret else 0) | (out << 8 if q in callees else 0)

    init = {n: (0 if n in calls else e << 8) | (LEFT if n in exits else 0) for n, e in own.items()}
    whole = Graph(own, {n: graph.out(n) for n in own}, ())
    past = solve(whole, Bits, transfer, init, "backward", refine=refine).IN
    return {n: transfer(n, state)[0][1] for n, state in past.items()}


def _wanted(graph, effect):
    """``{node: registers}`` some caller of a routine holding the node may read after it."""

    def refine(n, _tag, q, out, _state):
        callees, ret = graph.calls.get(n, ((), q))
        after = effect[ret] & 7 | effect[ret] >> 4 & out if q in callees else 0
        return after | (out if q == ret else 0)

    whole = Graph(graph.nodes, {n: graph.out(n) for n in graph.nodes}, graph.nodes)
    return solve(
        whole, Bits, lambda _, s: [(None, s)], dict.fromkeys(graph.nodes, 0), refine=refine
    ).IN
