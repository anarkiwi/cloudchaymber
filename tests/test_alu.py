"""The ALU model against the P-Code interpreter, every accumulator, operand, carry and D flag."""

import pytest

from cloudchaymber import _native, alu

PC, ZP = 0x1000, 0x10
A, C, Z, D, V, N = 0, 8, 9, 11, 13, 14
CASES = {
    "ADC": (0x65, lambda a, m, c, d: alu.adc(a, m, c, d, flags=True)),
    "SBC": (0xE5, lambda a, m, c, d: alu.sbc(a, m, c, d, flags=True)),
    "ARR": (0x6B, alu.arr),
    "RRA": (0x67, alu.rra),
    "ISC": (0xE7, alu.isc),
}


@pytest.mark.parametrize("d", (0, 1))
@pytest.mark.parametrize("name", CASES)
def test_matches_the_templates(name, d):
    op, fn = CASES[name]
    mem = bytearray(0x10000)
    mem[PC], mem[PC + 1] = op, ZP
    imm = op == 0x6B
    for m in range(256):
        mem[PC + 1 if imm else ZP] = m
        for a in range(256):
            for c in (0, 1):
                reg = [0] * 16
                reg[A], reg[3], reg[C], reg[D] = a, 0xFF, c, d
                cpu = _native.Cpu(reg, PC)
                got = bytearray(mem)
                cpu.step(got)
                want = fn(a, m, c, d)
                r = cpu.reg
                assert (r[A], r[N], r[V], r[Z], r[C]) == want[:5], (name, a, m, c, d)
                if len(want) > 5:
                    assert got[ZP] == want[5], (name, a, m, c, d)


def test_carry_only_form():
    assert alu.adc(0xFF, 0x01, 0) == (0x00, 1)
    assert alu.adc(0x10, 0x20, 1) == (0x31, 0)
    assert alu.sbc(0x00, 0x01, 1) == (0xFF, 0)
    assert alu.sbc(0x05, 0x08, 1) == (0xFD, 0)
    assert alu.sbc(0x05, 0x03, 0) == (0x01, 1)
    assert alu.adc(0x99, 0x01, 0, decimal=True) == (0x00, 1)
    assert alu.sbc(0x00, 0x01, 1, decimal=True) == (0x99, 0)


def test_operands_are_bytes():
    assert alu.adc(0x1FF, 0x101, 3, flags=True) == alu.adc(0xFF, 0x01, 1, flags=True)
    assert alu.sbc(-1, 0x100, 2) == alu.sbc(0xFF, 0x00, 0)
