"""What :mod:`.frontier`'s proofs of one program share: each graph, range solution and verdict
made once per its exact inputs (docs/frontier.md, *Kept solutions*)."""

from .flow.graph import Graph, callee_writes
from .ranges import _Rounds, analyse, of

__all__ = ["Kept"]


def _frozen(d):
    """``{key: values}`` ``d`` as a key: equal dicts of equal sets one key."""
    return frozenset((k, frozenset(v)) for k, v in d.items())


def _asked(code):
    """What a solution of :class:`.ranges.Code` ``code`` over a :class:`.flow.memory.CodeOnly`
    depends on besides its graph."""
    m = code.memory
    return m.volatile, frozenset(m.data.items()), frozenset(m.values.items())


def _storing(graph):
    """The nodes of ``graph`` that may store: an unknown opcode may."""
    return frozenset(
        pc
        for pc, forms in graph.forms.items()
        if any(mn == "?" or of(mn, mode).stores for mn, mode, _ in forms)
    )


class _Solution:
    """What holds before each of ``nodes`` (``before``) in a code solved going on from another
    solution, and those gone on to from it by their code's memory and the nodes changed."""

    def __init__(self, nodes, rounds, before=None):
        self.nodes, self.rounds, self.before, self.after = nodes, rounds, before, {}

    def solve(self, code, changed=()):
        """The :class:`_Solution` of ``code``, the loads at ``changed`` reading more."""
        key = _asked(code), tuple(changed)
        if key not in self.after:
            got, rounds = self.rounds.solve(code, changed, self.nodes)
            self.after[key] = _Solution(self.nodes, rounds, got.IN)
        return self.after[key]


class Kept:
    """The graphs, solutions and verdicts of the calls given one (``kept``) of
    :func:`.frontier.unreachable` and :func:`.frontier.stored_bits`, which answer the same with
    any or none; dropped with it."""

    def __init__(self):
        self._graphs, self._first, self._verdicts = {}, {}, {}

    def graph(self, image, starts, constant, jumps, sets, entries):
        """:meth:`.flow.graph.Graph.of_lift`'s graph with its callees' writes."""
        key = image, frozenset(starts), frozenset(constant), _frozen(jumps), _frozen(sets)
        key = *key, tuple(entries)
        if key not in self._graphs:
            graph, _ = Graph.of_lift(image, starts, constant, jumps, sets, [], entries)
            graph.maydef = callee_writes(graph)
            self._graphs[key] = graph
        return self._graphs[key]

    def _of(self, table, graph, make):
        """``table``'s entry of ``graph``, held with it so that its id is not reused."""
        got = table.get(id(graph))
        if got is None:
            got = table[id(graph)] = graph, make()
        return got[1]

    def first(self, graph):
        """The :class:`_Solution` of nothing yet that every solution of ``graph`` starts from, for
        the states before its stores."""
        return self._of(self._first, graph, lambda: _Solution(_storing(graph), _Rounds()))

    def possible(self, code, asked, until):
        """``{(branch, flag, value): bool}`` over ``asked``: whether flag ``flag`` (its place in
        :attr:`.ranges.State.flags`) may hold ``value`` before ``branch`` in ``code``, None where
        nothing reaches it; those not known by one analysis, ended as ``until(those)`` says."""
        known = self._of(self._verdicts, code.graph, dict).setdefault(_asked(code), {})
        left = [a for a in asked if a not in known]
        if left:
            stop = until(left)
            before = analyse(code, stop=stop, only=stop[0])
            for branch, flag, value in left:
                got = before.get(branch)
                may = None if got is None else bool(got.flags[flag] >> value & 1)
                known[branch, flag, value] = may
        return {a: known[a] for a in asked}
