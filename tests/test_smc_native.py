"""The native self-modification fixpoint against its Python reference, table by table."""

import numpy as np
import pytest

from cloudchaymber.vsa import smc

BLOCK = 24
AT = (0x0800, 0x0900, 0x0010)


def _program(rng):
    """``(memory, starts)`` of random bytes whose operands mostly name the random code."""
    mem = np.zeros(0x10000, np.uint8)
    for a in AT:
        mem[a : a + BLOCK] = rng.integers(0, 256, BLOCK)
        near = rng.integers(0, BLOCK, BLOCK // 4)
        mem[a + near] = rng.choice([0x08, 0x09, 0x00], near.size)
        stores = rng.integers(0, BLOCK, BLOCK // 4)
        mem[a + stores] = rng.choice([0x8D, 0x9D, 0x91, 0xEE, 0x85, 0x20, 0x60, 0x4C], stores.size)
    mem[0xFFFE:0x10000] = 0x00, 0x09
    return mem


def _options(rng):
    """The engines' options: hidden ranges, stores seen, code and widening, each or none."""
    pcs = [a + k for a in AT for k in range(BLOCK)]
    hidden = {}
    if rng.random() < 0.5:
        hidden = {pc: smc._ranges_mask([(0x0900, 0x0908)]) for pc in rng.choice(pcs, 20).tolist()}
    stored = None
    if rng.random() < 0.5:
        stored = {pc: 1 << int(rng.choice(pcs)) for pc in rng.choice(pcs, 20).tolist()}
    code = np.ones(0x10000, bool)
    if rng.random() < 0.5:
        code[:] = np.isin(np.arange(0x10000), pcs)
    return hidden, stored, code, bool(rng.random() < 0.5)


def _tables(engine, mem, options, steps):
    """The engine's tables after ``steps`` instructions, value sets by address."""
    an = engine(mem, 0xFD, smc.VECTORS, *options)
    an.entry(AT[0], {"a": {0x60, 0xEA}, "x": {0, 1}})
    an.entry(AT[1], {"irq": True})
    an.seed(AT[2])
    an.observe(AT[0] + 3, AT[1] + 3)
    an.interrupt(AT[1] + 5, 0xFFFA)
    taken = an.run(steps)
    handlers = an.image_handlers()
    taken = (taken, an.run(steps), handlers)
    got = an.tables()._asdict()
    values, executed = got.pop("values"), got.pop("executed")
    plain = {k: dict(v) if isinstance(v, dict) else v for k, v in got.items()}
    plain |= {k: set(map(tuple, plain[k])) for k in ("edges", "chain", "exposed")}
    plain["data"] = [bool(b) for b in plain["data"]]
    plain["unresolved"] = set(plain["unresolved"])
    plain["registers"] = {pc: tuple(r) for pc, r in plain["registers"].items()}
    cells = [int(a) for a in np.flatnonzero(plain["data"])] + list(range(0xA00))
    return taken, plain, [(values(a), executed(a)) for a in cells]


@pytest.mark.parametrize("block", range(8))
def test_random_programs_agree(block):
    compared = 0
    for seed in range(block * 12, block * 12 + 12):
        rng = np.random.default_rng(seed)
        mem, options = _program(rng), _options(rng)
        try:
            got = _tables(smc._Native, mem, options, 150)
        except ArithmeticError:
            continue
        assert got == _tables(smc._Analysis, mem, options, 150), seed
        compared += 1
    assert compared


def test_a_state_only_the_reference_follows_falls_back(monkeypatch):
    class Unfollowed(smc._Native):
        """A native engine that follows no state."""

        def __init__(self, *args):
            super().__init__(*args)
            self.run = self.fail

        def fail(self, _):
            """The native engine's refusal."""
            raise ArithmeticError

    mem = np.zeros(0x10000, np.uint8)
    mem[0x0800:0x0806] = 0xA9, 0x01, 0x8D, 0x01, 0x08, 0x60
    want = smc.analyze(mem, [0x0800])
    monkeypatch.setattr(smc, "_ENGINES", (Unfollowed, smc._Analysis))
    assert smc.analyze(mem, [0x0800]) == want
