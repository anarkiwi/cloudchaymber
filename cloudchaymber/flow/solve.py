"""The dataflow solver: a fixpoint of a transfer over a :class:`.graph.Graph` (docs/flow.md),
its worklist native (``_native.flow``, on the cloudchaymber-flow crate).

``transfer(n, state)`` gives ``[(tag, out)]``, one out-state per form of node ``n`` (tag
``"return"``: a return to its callers); ``refine(n, tag, q, out, state)`` the state on the edge
to ``q``, None where it is infeasible.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

__all__ = ["Result", "Summaries", "solve"]


@dataclass
class Summaries:
    """Calls by callee summaries: ``enter(state)`` starts a callee, ``leave(state, exit, f)``
    returns from callee ``f``'s joined ``exit`` to a caller in ``state``, ``unknown(state)``
    returns from a call of no modelled callee."""

    enter: object
    leave: object
    unknown: object


def _same(_n, _tag, _q, out, _s):
    """No refinement: an edge takes the out-state."""
    return out


@dataclass
class Result:  # pylint: disable=too-many-instance-attributes
    """A fixpoint: ``IN`` per reached node, ``exit`` per callee, ``stats`` per node its steps."""

    IN: dict
    exit: dict = field(default_factory=dict)
    stats: collections.Counter = field(default_factory=collections.Counter)
    transfer: object = None
    refine: object = _same
    join: object = None

    def edge(self, n, q):
        """The state on the edge from ``n`` to ``q``, joined over ``n``'s forms; None where
        no form takes it."""
        got = None
        for tag, out in self.transfer(n, self.IN[n]):
            s = self.refine(n, tag, q, out, self.IN[n])
            if s is not None:
                got = s if got is None else self.join(got, s)
        return got


def solve(  # pylint: disable=too-many-arguments
    graph,
    lattice,
    transfer,
    init,
    direction="forward",
    *,
    refine=None,
    calls=None,
    widen=False,
    order="rpo",
    orphans=None,
    stop=None,
    previous=None,
    changed=(),
):
    """The fixpoint (:class:`Result`) of ``transfer`` over ``graph`` from ``init`` ``{node:
    state}``, ``direction`` forward or backward, ``calls`` :class:`Summaries`, ``widen`` at
    loop heads, ``order`` rpo, fifo or lifo, ``orphans`` the state of unreached nodes.
    ``stop`` ``(nodes, until)`` ends the solve early, its states partial, once ``until(n,
    state)`` is true of the state joined at one of ``nodes``: each state a join of those
    before, a fact that holds of a partial one holds of the fixpoint's where it grows with
    the join. With a completed `previous` result on the same graph, join additional
    initial facts and revisit the nodes in `changed` whose transfer or refinement grew.
    Requires monotone growth without orphans or widening."""
    if previous is not None and (widen or orphans is not None):
        raise ValueError("incremental solves require no widening or orphan seeds")
    if direction == "backward":
        graph = graph.reversed()
    refine = _same if refine is None else refine
    IN, exit_, steps = _flow().solve(
        graph,
        lattice,
        transfer,
        init,
        refine,
        calls,
        widen,
        order,
        orphans,
        callers(graph),
        None if stop is None else (frozenset(stop[0]), stop[1]),
        None if previous is None else (previous.IN.copy(), previous.exit.copy(), changed),
    )
    stats = collections.Counter(dict(steps))
    return Result(IN, exit_, stats, transfer, refine, lattice.join)


def callers(graph):
    """``{callee: [call node]}`` of ``graph``, each callee's calls in the order the solver
    requeues their returns."""
    got = collections.defaultdict(set)
    for n, (callees, _) in graph.calls.items():
        for f in callees:
            got[f].add(n)
    return {f: list(ns) for f, ns in got.items()}


def _flow():
    """``_native.flow``, which the solver needs."""
    from .. import _native  # pylint: disable=import-outside-toplevel

    if _native is None:  # pragma: no cover - sdist install
        raise ImportError("the dataflow solver needs the native extension")
    return _native.flow
