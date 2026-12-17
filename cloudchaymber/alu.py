"""The NMOS 6502 ALU's arithmetic as Bruce Clark's "Decimal Mode" tutorial states it.

The arithmetic the P-Code templates hold, invalid BCD digits included, over ints or numpy
integer arrays broadcast together (``decimal`` too): ints for ints, else ``int64`` arrays.
"""

import numpy as np

__all__ = [
    "adc",
    "alr",
    "anc",
    "and_",
    "arr",
    "asl",
    "cmp",
    "dcp",
    "dec",
    "eor",
    "inc",
    "isc",
    "lsr",
    "nz",
    "ora",
    "rla",
    "rol",
    "ror",
    "rra",
    "sbc",
    "sbx",
    "slo",
    "sre",
]


def _ints(*xs):
    """``(scalar, arrays)``: whether every one of ``xs`` is a scalar, and each as int64."""
    return all(np.ndim(x) == 0 for x in xs), [np.asarray(x, dtype=np.int64) for x in xs]


def _out(scalar, *xs):
    """``xs`` as ints where the inputs were scalars, else as int64 arrays."""
    if scalar:
        return tuple(int(x) for x in xs)
    return tuple(np.asarray(x, dtype=np.int64) for x in xs)


def _s8(x):
    """Byte ``x`` as a signed value."""
    return x - ((x & 0x80) << 1)


def _nz(r):
    """``(N, Z)`` of byte ``r``."""
    return r >> 7 & 1, (r == 0).astype(np.int64)


def nz(value):
    """``(N, Z)`` of a byte."""
    scalar, (r,) = _ints(value)
    return _out(scalar, *_nz(r & 0xFF))


def _arith(fn, a, b, carry, decimal, flags):
    """``fn`` (:func:`_adc`, :func:`_sbc`) over bytes: ``(byte, C)``, with ``flags`` ``(byte,
    N, V, Z, C)``."""
    scalar, (a, b, carry, d) = _ints(a, b, carry, decimal)
    out = fn(a & 0xFF, b & 0xFF, carry & 1, d != 0)
    return _out(scalar, *(out if flags else (out[0], out[4])))


def _adc(a, b, carry, decimal):
    """``(byte, N, V, Z, C)`` of ADC over bytes, ``decimal`` a boolean."""
    total = a + b + carry
    r = total & 0xFF
    v = (((a ^ r) & (b ^ r) & 0x80) != 0).astype(np.int64)
    al = (a & 0xF) + (b & 0xF) + carry
    al = np.where(al >= 0xA, ((al + 6) & 0xF) + 0x10, al)
    s = (a & 0xF0) + (b & 0xF0) + al
    signed = _s8(a & 0xF0) + _s8(b & 0xF0) + al
    dv = ((signed < -128) | (signed > 127)).astype(np.int64)
    dn = s >> 7 & 1
    s = np.where(s >= 0xA0, s + 0x60, s)
    return (
        np.where(decimal, s & 0xFF, r),
        np.where(decimal, dn, r >> 7),
        np.where(decimal, dv, v),
        (r == 0).astype(np.int64),
        np.where(decimal, (s >= 0x100).astype(np.int64), total >> 8),
    )


def adc(a, b, carry, decimal=False, flags=False):
    """ADC of ``a + b + carry``: ``(byte, carry_out)``, with ``flags`` ``(byte, N, V, Z, C)``.

    ``decimal`` is the D flag: the NMOS BCD sum, N and V from the intermediate sum, Z from the
    binary one.
    """
    return _arith(_adc, a, b, carry, decimal, flags)


def _sbc(a, b, carry, decimal):
    """``(byte, N, V, Z, C)`` of SBC over bytes, ``decimal`` a boolean."""
    diff = a - b - (1 - carry)
    r = diff & 0xFF
    al = (a & 0xF) - (b & 0xF) + carry - 1
    al = np.where(al < 0, ((al - 6) & 0xF) - 0x10, al)
    s = (a & 0xF0) - (b & 0xF0) + al
    s = np.where(s < 0, s - 0x60, s)
    v = (((a ^ b) & (a ^ r) & 0x80) != 0).astype(np.int64)
    c = (diff >= 0).astype(np.int64)
    return np.where(decimal, s & 0xFF, r), r >> 7, v, (r == 0).astype(np.int64), c


def sbc(a, b, carry, decimal=False, flags=False):
    """SBC of ``a - b - (1 - carry)``: ``(byte, carry_out)``, with ``flags`` ``(byte, N, V, Z,
    C)``. With ``decimal`` the byte is the NMOS BCD difference; the flags are always the binary
    subtraction's."""
    return _arith(_sbc, a, b, carry, decimal, flags)


def _logic(op, a, m):
    """``(A, N, Z)`` of logic operation ``op`` of ``a`` and ``m``."""
    scalar, (a, m) = _ints(a, m)
    r = op(a & 0xFF, m & 0xFF)
    return _out(scalar, r, *_nz(r))


def and_(a, m):
    """AND: ``(A, N, Z)``."""
    return _logic(np.bitwise_and, a, m)


def ora(a, m):
    """ORA: ``(A, N, Z)``."""
    return _logic(np.bitwise_or, a, m)


def eor(a, m):
    """EOR: ``(A, N, Z)``."""
    return _logic(np.bitwise_xor, a, m)


def _shift(v, carry, left, rotate):
    """``(byte, C)`` of byte ``v`` shifted left or right, ``carry`` shifted in where
    ``rotate``."""
    if left:
        return (v << 1 | (carry if rotate else 0)) & 0xFF, v >> 7 & 1
    return v >> 1 | ((carry << 7) if rotate else 0), v & 1


def _shifted(v, carry, left, rotate):
    """``(byte, N, Z, C)`` of a shift or rotate."""
    scalar, (v, carry) = _ints(v, carry)
    r, c = _shift(v & 0xFF, carry & 1, left, rotate)
    return _out(scalar, r, *_nz(r), c)


def asl(v):
    """ASL: ``(byte, N, Z, C)``."""
    return _shifted(v, 0, True, False)


def lsr(v):
    """LSR: ``(byte, N, Z, C)``."""
    return _shifted(v, 0, False, False)


def rol(v, carry):
    """ROL: ``(byte, N, Z, C)``."""
    return _shifted(v, carry, True, True)


def ror(v, carry):
    """ROR: ``(byte, N, Z, C)``."""
    return _shifted(v, carry, False, True)


def _step(v, by):
    """``(byte, N, Z)`` of ``v + by``."""
    scalar, (v,) = _ints(v)
    r = (v + by) & 0xFF
    return _out(scalar, r, *_nz(r))


def inc(v):
    """INC, INX, INY: ``(byte, N, Z)``."""
    return _step(v, 1)


def dec(v):
    """DEC, DEX, DEY: ``(byte, N, Z)``."""
    return _step(v, 0xFF)


def _cmp(reg, m):
    """``(N, Z, C)`` of comparing bytes ``reg`` and ``m``."""
    return (*_nz((reg - m) & 0xFF), (reg >= m).astype(np.int64))


def cmp(reg, m):
    """CMP, CPX, CPY of ``reg`` with ``m``: ``(N, Z, C)``."""
    scalar, (reg, m) = _ints(reg, m)
    return _out(scalar, *_cmp(reg & 0xFF, m & 0xFF))


def arr(a, imm, carry, decimal=False):
    """ARR: AND ``imm`` then ROR A, with its own flags and decimal fix-up; ``(A, N, V, Z, C)``."""
    scalar, (a, imm, carry, d) = _ints(a, imm, carry, decimal)
    t = a & imm & 0xFF
    r = (t >> 1) | (carry & 1) << 7
    n, z, v = r >> 7, (r == 0).astype(np.int64), (t ^ r) >> 6 & 1
    lo = np.where((t & 0xF) + (t & 1) > 5, (r & 0xF0) | ((r + 6) & 0xF), r)
    dc = ((t & 0xF0) + (t & 0x10) > 0x50).astype(np.int64)
    hi = np.where(dc != 0, (lo & 0xF) | ((lo + 0x60) & 0xF0), lo)
    d = d != 0
    return _out(scalar, np.where(d, hi, r), n, v, z, np.where(d, dc, r >> 6 & 1))


def rra(a, m, carry, decimal=False):
    """RRA: ROR memory byte ``m`` then ADC it; ``(A, N, V, Z, C, memory)``."""
    scalar, (a, m, carry, d) = _ints(a, m, carry, decimal)
    rotated, c = _shift(m & 0xFF, carry & 1, False, True)
    return _out(scalar, *_adc(a & 0xFF, rotated, c, d != 0), rotated)


def isc(a, m, carry, decimal=False):
    """ISC: INC memory byte ``m`` then SBC it; ``(A, N, V, Z, C, memory)``."""
    scalar, (a, m, carry, d) = _ints(a, m, carry, decimal)
    stepped = (m + 1) & 0xFF
    return _out(scalar, *_sbc(a & 0xFF, stepped, carry & 1, d != 0), stepped)


def _rmw_logic(op, a, m, carry, left, rotate):
    """``(A, N, Z, C, memory)`` of shifting memory byte ``m`` then ``op`` of A with it."""
    scalar, (a, m, carry) = _ints(a, m, carry)
    shifted, c = _shift(m & 0xFF, carry & 1, left, rotate)
    r = op(a & 0xFF, shifted)
    return _out(scalar, r, *_nz(r), c, shifted)


def slo(a, m):
    """SLO: ASL memory byte ``m`` then ORA it; ``(A, N, Z, C, memory)``."""
    return _rmw_logic(np.bitwise_or, a, m, 0, True, False)


def rla(a, m, carry):
    """RLA: ROL memory byte ``m`` then AND it; ``(A, N, Z, C, memory)``."""
    return _rmw_logic(np.bitwise_and, a, m, carry, True, True)


def sre(a, m):
    """SRE: LSR memory byte ``m`` then EOR it; ``(A, N, Z, C, memory)``."""
    return _rmw_logic(np.bitwise_xor, a, m, 0, False, False)


def dcp(a, m):
    """DCP: DEC memory byte ``m`` then CMP A with it; ``(N, Z, C, memory)``."""
    scalar, (a, m) = _ints(a, m)
    stepped = (m + 0xFF) & 0xFF
    return _out(scalar, *_cmp(a & 0xFF, stepped), stepped)


def anc(a, imm):
    """ANC: AND ``imm``, C from N; ``(A, N, Z, C)``."""
    scalar, (a, imm) = _ints(a, imm)
    r = a & imm & 0xFF
    n, z = _nz(r)
    return _out(scalar, r, n, z, n)


def alr(a, imm):
    """ALR: AND ``imm`` then LSR A; ``(A, N, Z, C)``."""
    scalar, (a, imm) = _ints(a, imm)
    r, c = _shift(a & imm & 0xFF, 0, False, False)
    return _out(scalar, r, *_nz(r), c)


def sbx(a, x, imm):
    """SBX: X = (A AND X) - ``imm``, flags as CMP; ``(X, N, Z, C)``."""
    scalar, (a, x, imm) = _ints(a, x, imm)
    t, m = a & x & 0xFF, imm & 0xFF
    return _out(scalar, (t - m) & 0xFF, *_cmp(t, m))
