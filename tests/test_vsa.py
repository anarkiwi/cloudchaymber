"""Exact value-set steps (``cloudchaymber.vsa``): on singletons a step is the reference
interpreter's (``_native.Cpu``), and on sets of values it holds every concrete outcome."""

import random

import numpy as np
import pytest
from runs import REGS, Exact, random_state

from cloudchaymber import _native, isa, vsa
from cloudchaymber.isa import lift
from cloudchaymber.vm import PcodeVM

PC = 0x1234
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


@pytest.mark.parametrize("op", OPS, ids=lambda op: f"{op:02X}")
def test_a_step_of_singletons_is_the_interpreter_s(op):
    """From one value per register and byte, a step's successor, registers and memory are the
    reference interpreter's."""
    rng = random.Random(op)
    for _ in range(4):
        reg, mem = random_state(rng, op, PC)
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
    states = [random_state(rng, op, PC) for _ in range(3)]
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


class _Concrete:
    """``vsa.step`` memory over a concrete bytearray (singleton sets only)."""

    def __init__(self, mem):
        self.m = mem

    def byte(self, a):
        return 1 << self.m[a]

    def word(self, lo, hi):
        return 1 << (self.m[lo] | self.m[hi] << 8)

    def load(self, addrs):
        assert vsa.is_single(addrs)
        return 1 << self.m[addrs.bit_length() - 1]

    def store(self, addrs, vals):
        assert vsa.is_single(addrs) and vsa.is_single(vals)
        self.m[addrs.bit_length() - 1] = vals.bit_length() - 1


@pytest.mark.parametrize("op", range(256))
def test_a_step_of_singletons_matches_the_vm_and_its_flag_origins(op):
    rng = np.random.default_rng(op)
    for _ in range(24):
        mem = bytearray(rng.integers(0, 256, 0x10000, dtype=np.uint8).tobytes())
        pc = int(rng.integers(0, 0x10000))
        mem[pc] = op
        reg = [0] * 16
        reg[:4] = rng.integers(0, 256, 4).tolist()
        for i in (8, 9, 10, 11, 13, 14):
            reg[i] = int(rng.integers(0, 2))
        vm = PcodeVM(mem)
        vm.reg = list(reg)
        try:
            nxt = vm.step(pc, {}, lift)
        except RuntimeError:
            nxt = None
        cm = _Concrete(bytearray(mem))
        origins = {}
        out = vsa.step(op, pc, [1 << r for r in reg], cm, origins)
        if nxt is None:
            assert not out
            continue
        for f, (r, m0, m1) in origins.items():
            assert (m1 if vm.reg[f] else m0) == 1 << vm.reg[r] and not m0 & m1
        assert len(out) == 1
        _, targets, regs = out[0]
        assert targets == 1 << nxt
        assert regs == [1 << r for r in vm.reg]
        assert cm.m == vm.mem


def test_set_ops():
    ten = vsa.from_values(range(10))
    assert vsa.apply("INT_ADD", 1, [1, 1], [ten, 1 << 250]).bit_count() == 10
    assert vsa.bits(vsa.apply("INT_ADD", 1, [1, 1], [ten, 1 << 250])).tolist()[:6] == [
        0,
        1,
        2,
        3,
        250,
        251,
    ]
    assert vsa.apply("INT_LESS", 1, [1, 1], [ten, 1 << 5]) == 3
    assert vsa.apply("INT_SUB", 1, [1, 1], [1 << 3, ten]) == vsa.from_values(
        [(3 - v) & 0xFF for v in range(10)]
    )
    assert vsa.rot(1 << 255, 1) == 1 and vsa.rot(1, 1, 2) == 2
    assert vsa.word(0b110, 0b11) == vsa.from_values([1, 2, 257, 258], 2)
    with pytest.raises(NotImplementedError):
        vsa.apply("INT_MULT", 1, [1, 1], [1, 1])


@pytest.mark.parametrize("width", [1, 2])
def test_apply_matches_elementwise(width):
    rng = np.random.default_rng(width)
    n = 1 << (8 * width)
    ops = ["INT_ADD", "INT_SUB", "INT_AND", "INT_OR", "INT_XOR", "INT_EQUAL", "INT_NOTEQUAL"]
    ops += ["INT_LESS", "INT_LESSEQUAL", "INT_CARRY"]
    for _ in range(40):
        a, b = (rng.choice(n, int(rng.integers(1, 40)), replace=False) for _ in range(2))
        for mn in ops:
            cmp = mn in vsa._COMPARE
            want = {int(vsa._concrete(mn, int(x), int(y), n - 1, n - 1)) for x in a for y in b}
            masks = [vsa.from_values(a, width), vsa.from_values(b, width)]
            got = vsa.apply(mn, 1 if cmp else width, [width, width], masks)
            assert got == vsa.from_values(want, 1 if cmp else width), mn
    full = vsa.from_values(np.arange(n), width)
    assert vsa.apply("INT_ADD", width, [width] * 2, [full, 0b110]) == full
