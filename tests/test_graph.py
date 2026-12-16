"""Static flow over an image (:mod:`cloudchaymber.flow.graph`): successors, the bytes of
executed instructions, return edges, control dependence and bytes stored before loaded."""

import itertools

import networkx as nx
import numpy as np
import pytest

from cloudchaymber.flow.graph import (
    LEN,
    STOPS,
    control_dependence,
    control_operands,
    instruction_bytes,
    is_jump,
    return_edges,
    stored_first,
    successors,
)
from cloudchaymber.isa import OPCODES
from cloudchaymber.vsa import EXEC, FALLTHRU, TAKEN


def test_instruction_bytes_marks_each_instruction_and_wraps():
    rng = np.random.default_rng(3)
    mem = rng.integers(0, 256, 0x10000, dtype=np.uint8)
    starts = rng.random(0x10000) < 0.01
    starts[[0xFFFE, 0xFFFF]] = True
    mem[0xFFFE], mem[0xFFFF] = 0xAD, 0x20
    want = np.zeros(0x10000, bool)
    for pc in np.flatnonzero(starts):
        for k in range(LEN[mem[pc]]):
            want[(pc + k) & 0xFFFF] = True
    assert want[[0, 1]].all()
    for m in (mem, bytes(mem), list(mem.tolist())):
        assert (instruction_bytes(m, starts) == want).all()


def test_an_instruction_is_sized_by_each_opcode_fetched_at_it():
    """Where the runs fetched opcodes at a start, each sizes it and the image's does not;
    elsewhere the image's does."""
    mem = np.zeros(0x10000, np.uint8)
    mem[0x1000], mem[0x2000] = 0xEA, 0xAD
    starts = np.zeros(0x10000, bool)
    starts[[0x1000, 0x2000]] = True
    got = instruction_bytes(mem, starts, {0x1000: (0xA9, 0xEA), 0x2000: (0xEA,)})
    assert np.flatnonzero(got).tolist() == [0x1000, 0x1001, 0x2000]
    got = instruction_bytes(mem, starts, {0x1000: (0x4C,), 0x3000: (0xAD,)})
    assert np.flatnonzero(got).tolist() == [0x1000, 0x1001, 0x1002, 0x2000, 0x2001, 0x2002]


def test_control_operands_are_transfer_operands_and_wrap():
    """The operand bytes of branches, JMP (both modes) and JSR only, by mnemonic and mode."""
    rng = np.random.default_rng(4)
    mem = rng.integers(0, 256, 0x10000, dtype=np.uint8)
    starts = rng.random(0x10000) < 0.05
    starts[0xFFFE] = True
    mem[0xFFFE] = 0x4C
    want = np.zeros(0x10000, bool)
    for pc in np.flatnonzero(starts):
        name, md = OPCODES[mem[pc]]
        if md == "rel" or name in ("JMP", "JSR"):
            want[(pc + np.arange(1, LEN[mem[pc]])) & 0xFFFF] = True
    assert want[[0xFFFF, 0]].all() and want.sum() < instruction_bytes(mem, starts).sum()
    for m in (mem, bytes(mem)):
        assert (control_operands(m, starts) == want).all()


def test_stops_never_fall_through():
    """STOPS are the opcodes whose static successors omit the next instruction."""
    mem = np.zeros(0x10000, np.uint8)
    falls = set()
    for op in range(256):
        mem[0x1000], mem[0x1001], mem[0x1002] = op, 0x10, 0x20
        nxt = 0x1000 + LEN[op]
        if any(t == nxt for _, t in successors(mem, 0x1000)[0]):
            falls.add(op)
    assert STOPS == frozenset(range(256)) - falls
    assert {OPCODES[op][0] for op in STOPS} == {"BRK", "JMP", "RTI", "RTS", "JAM"}


def test_successor_kinds_and_jumps():
    mem = np.zeros(0x10000, np.uint8)
    mem[0x1000:0x1002] = [0xF0, 0xFE]
    mem[0x2000:0x2003] = [0x4C, 0x34, 0x12]
    mem[0x3000:0x3003] = [0x20, 0x00, 0x40]
    assert successors(mem, 0x1000) == ([(FALLTHRU, 0x1002), (TAKEN, 0x1000)], 0x1000, None)
    assert successors(mem, 0x2000) == ([(EXEC, 0x1234)], 0x1234, None)
    assert successors(mem, 0x3000) == ([(EXEC, 0x3003)], None, 0x4000)
    assert is_jump(TAKEN, 0x1000) and is_jump(EXEC, 0x1234)
    assert not is_jump(FALLTHRU, 0x1000) and not is_jump(EXEC, None)


def _flow(mem, entry):
    """``(succ, calls)`` of the code reachable from ``entry``: a JSR's successor is its
    callee, and its return site is explored too."""
    succ, calls, work = {}, {}, [entry]
    while work:
        pc = work.pop()
        if pc in succ:
            continue
        out, _, callee = successors(mem, pc)
        succ[pc] = [callee] if callee is not None else [t for _, t in out]
        if callee is not None:
            calls.setdefault(callee, set()).add((pc + 3) & 0xFFFF)
            work.append((pc + 3) & 0xFFFF)
        work.extend(succ[pc])
    return succ, calls


def test_return_edges_route_each_rts_to_its_callers():
    mem = bytearray(0x10000)
    mem[0x1000:0x1007] = [0x20, 0x00, 0x20, 0x20, 0x00, 0x20, 0x60]
    mem[0x2000:0x2007] = [0xF0, 0x01, 0x60, 0x20, 0x00, 0x30, 0x60]
    mem[0x3000] = 0x60
    succ, calls = _flow(mem, 0x1000)
    assert calls == {0x2000: {0x1003, 0x1006}, 0x3000: {0x2006}}
    assert return_edges(mem, succ, calls) == {
        0x2002: {0x1003, 0x1006},
        0x2006: {0x1003, 0x1006},
        0x3000: {0x2006},
    }


def _postdominates(g, n, s, exit_):
    """Brute force: every path from ``s`` to ``exit_`` passes ``n``."""
    return n == s or not nx.has_path(g.subgraph(set(g) - {n}), s, exit_)


@pytest.mark.parametrize("seed", range(40))
def test_control_dependence_is_ferrante_ottenstein_warren(seed):
    """A node depends on branch ``b`` when it postdominates a successor of ``b`` but does not
    strictly postdominate ``b`` (random graphs whose every node reaches the sink)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 12))
    edges = {(i, int(rng.integers(i + 1, n))) for i in range(n - 1)}
    edges |= {tuple(int(v) for v in rng.integers(0, n - 1, 2)) for _ in range(n // 2)}
    g = nx.DiGraph(edges)
    sinks = [v for v in g if g.out_degree(v) == 0]
    full = g.copy()
    full.add_edges_from((v, -1) for v in sinks)
    want = {}
    for b in g:
        if g.out_degree(b) < 2:
            continue
        for s, v in itertools.product(g.successors(b), g):
            if _postdominates(full, v, s, -1) and not (v != b and _postdominates(full, v, b, -1)):
                want.setdefault(v, set()).add(b)
    assert control_dependence(edges) == want


def test_control_dependence_of_a_diamond_and_a_loop():
    assert control_dependence([(1, 2), (1, 3), (2, 4), (3, 4)]) == {2: {1}, 3: {1}}
    assert control_dependence([(1, 2), (2, 1), (2, 3)]) == {1: {2}, 2: {2}}
    assert control_dependence([("a", "b"), ("a", "c")], exit_="X") == {"b": {"a"}, "c": {"a"}}


def test_a_byte_is_dead_where_every_path_to_its_loads_stores_it_alone_first():
    """From entry 1: 1 branches to 2 or 3, both join at 4. ``a`` is stored alone at 1 before
    every load; ``b`` only on one arm; ``c`` by a store of two bytes; ``d`` is loaded before
    its store. A patched store does not count."""
    a, b, c, d = 0x10, 0x11, 0x12, 0x13
    edges = {(1, 2), (1, 3), (2, 4), (3, 4), (4, 5)}
    accesses = {
        (1, True): {a},
        (2, True): {b},
        (3, True): {c, d},
        (4, False): {a, b, c},
        (1, False): {d},
        (5, True): {d},
    }
    cand = np.zeros(0x10000, bool)
    cand[[a, b, c, d]] = True
    assert stored_first(1, edges, accesses, cand) == ([a], [b, c, d])
    patched = np.zeros(0x10000, bool)
    patched[1] = True
    assert stored_first(1, edges, accesses, cand, patched) == ([], [a, b, c, d])
    one = {(1, 2), (2, 4), (4, 5)}
    assert stored_first(1, one, accesses, cand) == ([a, b], [c, d])
