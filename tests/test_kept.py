"""Proofs that share a :class:`cloudchaymber.kept.Kept` answer as those given none, each graph
and solution they ask for again made once."""

import pytest
import test_frontier
import test_ranges
from test_frontier import F

from cloudchaymber import kept as K
from cloudchaymber import ranges


@pytest.fixture(name="made")
def _made(monkeypatch):
    """The names of what is worked out, in order."""
    out = []

    def counted(owner, name):
        real = getattr(owner, name)

        def call(*args, **kw):
            out.append(name)
            return real(*args, **kw)

        monkeypatch.setattr(owner, name, call)

    counted(K, "callee_writes")
    counted(K, "analyse")
    counted(ranges._Rounds, "solve")  # pylint: disable=protected-access
    return out


def _calls():
    """``[(function, kwargs)]``: proofs of the masked program and of it with more held, fewer
    executed instructions and other sides asked."""
    (img,), lab, executed, edges, stored = test_frontier._facts(  # pylint: disable=protected-access
        test_frontier.MASKED
    )
    base = {"entries": [lab["play"]], "stored": stored, "fixed": (), "edges": edges, "image": img}
    never = {(lab["br"], lab["never"])}
    held = F.stored_bits(executed=executed, **base)
    out = []
    for ran in (executed, set(sorted(executed)[:-1])):
        for start in (None, held, {0xFC: 1 << 0x80}):
            out.append((F.stored_bits, {**base, "executed": ran, "start": start}))
        for bits in (held, None, {**held, 0xFC: held[0xFC] | 1 << 0x40}):
            for only in (never, None):
                more = {"executed": ran, "held": bits, "only": only}
                out.append((F.unreachable, {**base, **more}))
    return out


def test_proofs_sharing_a_kept_answer_as_those_given_none():
    calls, shared = _calls(), K.Kept()
    alone = [f(**kw) for f, kw in calls]
    assert any(alone[k] for k, (f, _) in enumerate(calls) if f is F.unreachable)
    assert [f(kept=shared, **kw) for f, kw in calls] == alone
    assert [f(kept=shared, **kw) for f, kw in reversed(calls)] == alone[::-1]


def test_a_proof_asked_again_solves_nothing(made):
    shared, calls = K.Kept(), _calls()
    for f, kw in calls:
        f(kept=shared, **kw)
    assert {"callee_writes", "analyse", "solve"} == set(made)
    once = len(made)
    for f, kw in calls:
        f(kept=shared, **kw)
    assert len(made) == once
    for f, kw in calls:
        f(**kw)
    assert len(made) > 2 * once


def test_a_side_asked_beside_known_ones_is_solved_alone(monkeypatch):
    """Only the verdicts not known yet are worked out."""
    (img,), lab, executed, edges, stored = test_frontier._facts(  # pylint: disable=protected-access
        test_frontier.MASKED
    )
    asked, real = [], F._refuted  # pylint: disable=protected-access
    monkeypatch.setattr(F, "_refuted", lambda left: asked.append(sorted(left)) or real(left))
    args, shared = (img, executed, edges, [lab["play"]]), K.Kept()
    first = F.unreachable(*args, stored=stored, only={(lab["br"], lab["never"])}, kept=shared)
    whole = F.unreachable(*args, stored=stored, kept=shared)
    assert set(first) <= set(whole) and whole == F.unreachable(*args, stored=stored)
    known = {a for left in asked[:1] for a in left}
    assert all(known.isdisjoint(left) for left in asked[1:-1])


def test_a_solution_is_gone_on_from_twice_without_changing_it():
    """Two bounds grown from one solution each give what they give alone."""
    code = test_ranges._held("mask", 1)  # pylint: disable=protected-access
    (address,) = code.memory.data
    readers = [pc for pc, fs in code.forms.items() if any(op == address for _, _, op in fs)]
    grown = [
        ranges.Code(code.graph, ranges.oracles.CodeOnly(code.memory.consts, (), {address: bits}))
        for bits in (1, 3, 259)
    ]
    first = K.Kept().first(code.graph).solve(grown[0])
    before = dict(first.before)
    got = [first.solve(g, tuple(readers)).before for g in grown[1:]]
    assert first.before == before
    for g, want in zip(got, grown[1:]):
        assert g == ranges.analyse(want, False, only=first.nodes)
