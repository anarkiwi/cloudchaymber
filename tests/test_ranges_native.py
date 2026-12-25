"""The native range analysis (``_native.ranges``) gives the Python analysis' fixpoint exactly:
every state with its reasons and links, every exit and step count, and under a ``stop`` the
same partial states with ``until`` called alike, on the programs of the range, unreachable and
frontier tests and on stops at each moment of a solve."""

import inspect
import itertools

import pytest
import test_frontier
import test_ranges
import test_unreachable

from cloudchaymber import ranges

SOLVED = ranges.solved
#: The program whose relation test takes its time in the eager cover, not in its analyses.
SLOW = test_frontier.SPAN


def _same(got, want):
    assert got.IN == want.IN
    assert got.exit == want.exit
    assert got.stats == want.stats


def _checked(code, orphans=True, stop=None, native=True, only=None):
    """Python's :func:`ranges.solved` of ``code``, the native one checked equal to it; under a
    ``stop`` each ``until`` call the Python solve makes the native one makes too."""
    del native
    if only is not None:
        want = _checked(code, orphans, stop)
        want.IN, want.exit = {n: s for n, s in want.IN.items() if n in only}, {}
        if stop is None:
            _same(SOLVED(code, orphans, only=only), want)
        return want
    if stop is None:
        want = SOLVED(code, orphans, native=False)
        _same(SOLVED(code, orphans, native=True), want)
        return want
    nodes, until = stop
    log, seen = [], []

    def logged(n, s):
        log.append((n, s, until(n, s)))
        return log[-1][2]

    def replayed(n, s):
        seen.append((n, s))
        return log[len(seen) - 1][2] if len(seen) <= len(log) else True

    want = SOLVED(code, orphans, (nodes, logged), native=False)
    got = SOLVED(code, orphans, (nodes, replayed), native=True)
    assert seen == [(n, s) for n, s, _ in log]
    _same(got, want)
    return want


def _cases():
    """``(test, kwargs)`` of each test of the range, unreachable and frontier tests that takes
    only parameters it is parametrized with."""
    out = []
    for mod in (test_ranges, test_unreachable, test_frontier):
        for name, fn in sorted(vars(mod).items()):
            if not name.startswith("test_") or not inspect.isfunction(fn):
                continue
            want = list(inspect.signature(fn).parameters)
            grids = []
            for mark in getattr(fn, "pytestmark", ()):
                if mark.name == "parametrize":
                    names, values = mark.args[:2]
                    names = (
                        [n.strip() for n in names.split(",")] if isinstance(names, str) else names
                    )
                    rows = [v if len(names) > 1 else (v,) for v in values]
                    grids.append([dict(zip(names, r)) for r in rows])
            for combo in itertools.product(*grids):
                kw = {k: v for d in combo for k, v in d.items()}
                if set(kw) == set(want) and kw.get("src") is not SLOW:
                    out.append(pytest.param(fn, kw, id=f"{mod.__name__}.{name}-{len(out)}"))
    return out


@pytest.mark.parametrize("test, kw", _cases())
def test_each_analysis_of_a_test_is_the_python_one(monkeypatch, test, kw):
    """Each analysis a test makes, solved natively, equals Python's."""
    made = []

    def checked(*args, **kwargs):
        made.append(1)
        return _checked(*args, **kwargs)

    def rounds_checked(self, code, changed, only=None):
        got = goes_on(self, code, changed, only)
        if not changed:
            made.append(1)
            want = SOLVED(code, False, native=False)
            assert got[0].IN == {n: s for n, s in want.IN.items() if n in only}
        return got

    goes_on = ranges._Rounds.solve
    monkeypatch.setattr(ranges._Rounds, "solve", rounds_checked)
    monkeypatch.setattr(ranges, "solved", checked)
    test(**kw)
    if not made:
        pytest.skip("the test makes no range analysis")


def _codes():
    """The test programs' codes, each with the oracle of its range test."""
    out = [test_ranges._held(n, 1 << 5) for n in ("unbounded", "mask", "sum", "call")]
    for name in sorted(test_ranges.PROGS)[:8]:
        img, labels = test_ranges.assemble(test_ranges.PROGS[name])
        args = test_ranges.lift_args(img, [labels["play"]], [])
        out.append(ranges.of_lift(*args))
    return out


def _counted(after):
    """``(log, until)``: an ``until`` true at its ``after``-th call, ``log`` its calls."""
    log = []

    def until(n, s):
        log.append((n, s))
        return len(log) >= after

    return log, until


@pytest.mark.parametrize("code", _codes())
@pytest.mark.parametrize("after", [1, 2, 3, 5, 8, 13, 10_000])
def test_a_stop_ends_both_at_one_state(code, after):
    """A stop true at the ``after``-th state joined at a watched node ends both solves there,
    the orphan rounds included."""
    every = frozenset(code.graph.nodes)
    calls, got = {}, {}
    for native in (False, True):
        calls[native], until = _counted(after)
        got[native] = SOLVED(code, True, (every, until), native=native)
    assert calls[True] == calls[False]
    _same(got[True], got[False])


def test_a_code_the_native_analysis_does_not_take_is_solved_in_python(monkeypatch):
    """A form the native analysis does not take falls back to Python's, which it equals."""
    code = test_ranges._held("mask", 0xFF)
    want = SOLVED(code, native=False)

    def unknown(mn, _mode):
        raise NotImplementedError(mn)

    with pytest.raises(NotImplementedError):
        ranges._native_role("NOP", "nonesuch")  # pylint: disable=protected-access
    monkeypatch.setattr(ranges, "_native_role", unknown)
    _same(SOLVED(code), want)


def test_a_native_result_steps_its_edges_by_the_python_transfers():
    """A native result's edges are those the Python transfer and refinement give."""
    code = test_ranges._held("unbounded", 1 << 5)
    got, want = SOLVED(code), SOLVED(code, native=False)
    for n in code.graph.nodes:
        if n in got.IN:
            for q in code.graph.succ.get(n, ()):
                assert got.edge(n, q) == want.edge(n, q)


def test_an_until_s_exception_ends_the_solve_without_a_python_one():
    """What a ``stop``'s ``until`` raises ends the solve; no Python solve runs it again."""
    code = test_ranges._held("mask", 0xFF)
    calls = []

    def until(n, _s):
        calls.append(n)
        raise NotImplementedError(n)

    with pytest.raises(NotImplementedError):
        SOLVED(code, True, (frozenset(code.graph.nodes), until))
    assert len(calls) == 1


def test_a_node_past_the_native_ids_is_solved_in_python():
    """A node the native analysis takes no id for raises NotImplementedError there, and the
    analysis is Python's."""
    code = test_ranges._held("mask", 0xFF)
    far = 1 << 40
    code.graph.nodes.append(far)
    code.graph.forms[far] = [("NOP", "impl", None)]
    with pytest.raises(NotImplementedError):
        ranges._native_solved(code, True, None)  # pylint: disable=protected-access
    want = SOLVED(code, native=False)
    assert far in want.IN
    _same(SOLVED(code), want)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("name", ["mask", "sum", "call", "unbounded"])
def test_incremental_memory_matches_fresh_solution(name, native):
    rounds = ranges._Rounds()
    if not native:
        rounds.native = None
    code = test_ranges._held(name, 1)
    (address,) = code.memory.data
    readers = [pc for pc, forms in code.forms.items() if any(op == address for _, _, op in forms)]
    assert readers
    for bits in (1, 3, 259):
        memory = ranges.oracles.CodeOnly(code.memory.consts, (), {address: bits})
        current = ranges.Code(code.graph, memory)
        got, rounds = rounds.solve(current, readers)
        fresh = SOLVED(current, False)
        assert got.IN == fresh.IN and got.exit == fresh.exit
    assert not rounds.solve(current, [])[0].stats


@pytest.mark.parametrize("native", [False, True])
def test_only_the_states_asked_are_given(native):
    """``only`` gives the whole solve's states of those nodes, no exits, in as many steps."""
    code = test_ranges._held("call", 1)
    whole = SOLVED(code, native=native)
    assert whole.exit and len(whole.IN) > 2
    some = frozenset([*list(whole.IN)[1::2], 0xFFFF])
    got = SOLVED(code, native=native, only=some)
    assert got.IN == {n: s for n, s in whole.IN.items() if n in some} != whole.IN
    assert not got.exit and got.stats == whole.stats
