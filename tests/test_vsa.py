"""Exact value-set steps (``cloudchaymber.vsa``): on singletons a step is the reference
interpreter's (``_native.Cpu``), and on sets of values it holds every concrete outcome."""

import random

import pytest
from runs import Exact

from cloudchaymber import _native, isa, vsa

PC = 0x1234
#: The register file indices a state sets: A X Y SP, flags C Z I D V N.
REGS = (0, 1, 2, 3, 8, 9, 10, 11, 13, 14)
OPS = [op for op in range(256) if isa.template(op).ctrl[0] != "jam"]


class Union:
    """The memories of several states at once: each byte the set of their values."""

    def __init__(self, images):
        self.images = images

    def byte(self, a):
        return vsa.from_values({m[a] for m in self.images})

    def word(self, lo, hi):
        return vsa.from_values({m[lo] | m[hi] << 8 for m in self.images}, 2)

    def load(self, addrs):
        return vsa.from_values({m[a] for m in self.images for a in vsa.bits(addrs).tolist()})

    def store(self, addrs, values):
        for m in self.images:
            for a in vsa.bits(addrs).tolist():
                m[a] = vsa.bits(values)[0]


def _state(rng, op):
    """A random register file and memory with ``op`` at :data:`PC`."""
    reg = [0] * 16
    for i in REGS:
        reg[i] = rng.randrange(256) if i < 4 else rng.randrange(2)
    reg[12] = 1
    mem = bytearray(rng.randbytes(0x10000))
    mem[PC] = op
    return reg, mem


@pytest.mark.parametrize("op", OPS, ids=lambda op: f"{op:02X}")
def test_a_step_of_singletons_is_the_interpreter_s(op):
    """From one value per register and byte, a step's successor, registers and memory are the
    reference interpreter's."""
    rng = random.Random(op)
    for _ in range(4):
        reg, mem = _state(rng, op)
        cpu = _native.Cpu(list(reg), PC)
        want_mem = bytearray(mem)
        cpu.step(want_mem)
        regs = [1 << v for v in reg]
        got_mem = Exact(mem)
        succ = vsa.step(op, PC, regs, got_mem)
        assert len(succ) == 1
        flag, targets, out = succ[0]
        assert targets == 1 << cpu.pc
        assert [out[i] for i in REGS] == [1 << cpu.reg[i] for i in REGS]
        assert got_mem.data == want_mem
        ctrl = isa.template(op).ctrl
        taken = ctrl[0] == "br" and reg[ctrl[1]] == ctrl[2]
        assert flag == (vsa.EXEC if ctrl[0] != "br" else vsa.TAKEN if taken else vsa.FALLTHRU)


@pytest.mark.parametrize("op", OPS, ids=lambda op: f"{op:02X}")
def test_a_step_of_sets_holds_every_state_s_outcome(op):
    """From the union of a few states' registers, a step's successors hold each state's next
    PC and registers."""
    rng = random.Random(op + 256)
    states = [_state(rng, op) for _ in range(3)]
    base = states[0][1]
    for _, mem in states[1:]:
        mem[:] = base
    regs = [0] * 16
    for reg, _ in states:
        for i in range(16):
            regs[i] |= 1 << reg[i]
    succ = vsa.step(op, PC, list(regs), Union([bytearray(base) for _ in states]))
    for reg, mem in states:
        cpu = _native.Cpu(list(reg), PC)
        cpu.step(bytearray(mem))
        assert any(
            targets >> cpu.pc & 1 and all(out[i] >> cpu.reg[i] & 1 for i in REGS)
            for _, targets, out in succ
        ), (hex(op), reg)


def test_value_sets_convert_and_rotate():
    """Sets convert from values and booleans and back, rotate modulo their width and pair
    into words."""
    m = vsa.from_values([1, 5, 255])
    assert vsa.bits(m).tolist() == [1, 5, 255] and not vsa.is_single(m)
    assert vsa.bits(vsa.rot(m, 2)).tolist() == [1, 3, 7]
    assert vsa.bits(vsa.rot(vsa.from_values([0xFFFF], 2), 1, 2)).tolist() == [0]
    assert vsa.word(1 << 0x34, 1 << 0x12) == 1 << 0x1234
    assert vsa.bits(vsa.word(vsa.from_values([1, 2]), vsa.from_values([0, 1]))).tolist() == [
        1,
        2,
        0x101,
        0x102,
    ]
    assert vsa.bits(0).size == 0 and vsa.TOP8 == vsa.from_values(range(256))
