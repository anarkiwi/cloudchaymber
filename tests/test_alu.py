"""The ALU model against the P-Code interpreter, every accumulator, operand, carry and D flag;
its array form against its scalar form, element by element."""

import numpy as np
import pytest

from cloudchaymber import _native, alu

PC, ZP = 0x1000, 0x10
A, X, C, Z, D, V, N = 0, 1, 8, 9, 11, 13, 14
NVZC = ("A", N, V, Z, C)
#: Per instruction: opcode, its ALU function of ``(a, m, c, d, x)`` and what each output is:
#: a register index, "A" or "X" for those registers, "M" the memory byte.
CASES = {
    "ADC": (0x65, lambda a, m, c, d, x: alu.adc(a, m, c, d, flags=True), NVZC),
    "SBC": (0xE5, lambda a, m, c, d, x: alu.sbc(a, m, c, d, flags=True), NVZC),
    "ARR": (0x6B, lambda a, m, c, d, x: alu.arr(a, m, c, d), NVZC),
    "RRA": (0x67, lambda a, m, c, d, x: alu.rra(a, m, c, d), (*NVZC, "M")),
    "ISC": (0xE7, lambda a, m, c, d, x: alu.isc(a, m, c, d), (*NVZC, "M")),
    "AND": (0x25, lambda a, m, c, d, x: alu.and_(a, m), ("A", N, Z)),
    "ORA": (0x05, lambda a, m, c, d, x: alu.ora(a, m), ("A", N, Z)),
    "EOR": (0x45, lambda a, m, c, d, x: alu.eor(a, m), ("A", N, Z)),
    "ASL": (0x06, lambda a, m, c, d, x: alu.asl(m), ("M", N, Z, C)),
    "LSR": (0x46, lambda a, m, c, d, x: alu.lsr(m), ("M", N, Z, C)),
    "ROL": (0x26, lambda a, m, c, d, x: alu.rol(m, c), ("M", N, Z, C)),
    "ROR": (0x66, lambda a, m, c, d, x: alu.ror(m, c), ("M", N, Z, C)),
    "INC": (0xE6, lambda a, m, c, d, x: alu.inc(m), ("M", N, Z)),
    "DEC": (0xC6, lambda a, m, c, d, x: alu.dec(m), ("M", N, Z)),
    "CMP": (0xC5, lambda a, m, c, d, x: alu.cmp(a, m), (N, Z, C)),
    "LDA": (0xA5, lambda a, m, c, d, x: (m, *alu.nz(m)), ("A", N, Z)),
    "SLO": (0x07, lambda a, m, c, d, x: alu.slo(a, m), ("A", N, Z, C, "M")),
    "RLA": (0x27, lambda a, m, c, d, x: alu.rla(a, m, c), ("A", N, Z, C, "M")),
    "SRE": (0x47, lambda a, m, c, d, x: alu.sre(a, m), ("A", N, Z, C, "M")),
    "DCP": (0xC7, lambda a, m, c, d, x: alu.dcp(a, m), (N, Z, C, "M")),
    "ANC": (0x0B, lambda a, m, c, d, x: alu.anc(a, m), ("A", N, Z, C)),
    "ALR": (0x4B, lambda a, m, c, d, x: alu.alr(a, m), ("A", N, Z, C)),
    "SBX": (0xCB, lambda a, m, c, d, x: alu.sbx(a, x, m), ("X", N, Z, C)),
}
#: The instructions the D flag changes.
DECIMAL = ("ADC", "SBC", "ARR", "RRA", "ISC")
IMMEDIATE = (0x0B, 0x4B, 0x6B, 0xCB)
RUNS = [(name, d) for name in CASES for d in ((0, 1) if name in DECIMAL else (0,))]


def _x(a):
    """The X register a case runs with, varying with A."""
    return a ^ 0x5A


def _state(cpu, mem, out):
    """The value of output ``out`` after a step."""
    if out == "M":
        return mem[ZP]
    return cpu.reg[{"A": A, "X": X}.get(out, out)]


@pytest.mark.parametrize("name,d", RUNS)
def test_matches_the_templates_and_the_array_form_the_scalar(name, d):
    """Every accumulator, operand and carry: the scalar form is the interpreter's step; the
    array form over all of them at once is the scalar form, element by element."""
    op, fn, outs = CASES[name]
    mem = bytearray(0x10000)
    mem[PC], mem[PC + 1] = op, ZP
    imm = op in IMMEDIATE
    scalars = []
    for m in range(256):
        mem[PC + 1 if imm else ZP] = m
        for a in range(256):
            for c in (0, 1):
                reg = [0] * 16
                reg[A], reg[X], reg[3], reg[C], reg[D] = a, _x(a), 0xFF, c, d
                cpu = _native.Cpu(reg, PC)
                got = bytearray(mem)
                cpu.step(got)
                want = fn(a, m, c, d, _x(a))
                assert all(isinstance(v, int) for v in want)
                assert tuple(_state(cpu, got, o) for o in outs) == want, (name, a, m, c, d)
                scalars.append(want)
    m, a, c = (g.ravel() for g in np.meshgrid(range(256), range(256), (0, 1), indexing="ij"))
    arrays = fn(a, m, c, d, _x(a))
    assert all(v.dtype == np.int64 and v.shape == a.shape for v in arrays)
    assert np.array_equal(np.stack(arrays, axis=1), np.array(scalars))


@pytest.mark.parametrize("fn", (alu.adc, alu.sbc, alu.arr, alu.rra, alu.isc))
def test_a_decimal_flag_array_is_per_element(fn):
    """``decimal`` broadcasts too: each element takes its own D flag's result."""
    rng = np.random.default_rng(0)
    a, m, c, d = (rng.integers(0, n, 4096) for n in (256, 256, 2, 2))
    got = np.stack(fn(a, m, c, d), axis=1)
    want = [fn(*map(int, row)) for row in zip(a, m, c, d)]
    assert np.array_equal(got, np.array(want))


def test_scalars_broadcast_against_arrays():
    """A scalar operand broadcasts over an array accumulator."""
    a = np.arange(256)
    byte, carry = alu.adc(a, 1, 0)
    assert byte[255] == 0 and carry[255] == 1 and byte[3] == 4 and carry[3] == 0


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
