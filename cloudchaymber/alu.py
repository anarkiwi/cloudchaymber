"""The NMOS 6502 ALU's arithmetic as Bruce Clark's "Decimal Mode" tutorial states it.

The same arithmetic the P-Code templates hold, as plain functions over bytes, invalid BCD digits
included: a model for checking the templates and other 6502 implementations.
"""

from .opcodes import s8

__all__ = ["adc", "arr", "isc", "rra", "sbc"]


def adc(a, b, carry, decimal=False, flags=False):
    """ADC of ``a + b + carry``: ``(byte, carry_out)``, with ``flags`` ``(byte, N, V, Z, C)``.

    ``decimal`` is the D flag: the NMOS BCD sum, N and V from the intermediate sum, Z from the
    binary one.
    """
    a, b, carry = a & 0xFF, b & 0xFF, carry & 1
    total = a + b + carry
    z = int(total & 0xFF == 0)
    if not decimal:
        r = total & 0xFF
        out = r, r >> 7, int(((a ^ r) & (b ^ r) & 0x80) != 0), z, total >> 8
    else:
        al = (a & 0xF) + (b & 0xF) + carry
        if al >= 0xA:
            al = ((al + 6) & 0xF) + 0x10
        s = (a & 0xF0) + (b & 0xF0) + al
        n, v = (s >> 7) & 1, int(not -128 <= s8(a & 0xF0) + s8(b & 0xF0) + al <= 127)
        if s >= 0xA0:
            s += 0x60
        out = s & 0xFF, n, v, z, int(s >= 0x100)
    return out if flags else (out[0], out[4])


def sbc(a, b, carry, decimal=False, flags=False):
    """SBC of ``a - b - (1 - carry)``: ``(byte, carry_out)``, with ``flags`` ``(byte, N, V, Z,
    C)``. With ``decimal`` the byte is the NMOS BCD difference; the flags are always the binary
    subtraction's."""
    a, b, carry = a & 0xFF, b & 0xFF, carry & 1
    diff = a - b - (1 - carry)
    r = diff & 0xFF
    byte = r
    if decimal:
        al = (a & 0xF) - (b & 0xF) + carry - 1
        if al < 0:
            al = ((al - 6) & 0xF) - 0x10
        s = (a & 0xF0) - (b & 0xF0) + al
        if s < 0:
            s -= 0x60
        byte = s & 0xFF
    c = int(diff >= 0)
    if not flags:
        return byte, c
    return byte, r >> 7, int(((a ^ b) & (a ^ r) & 0x80) != 0), int(r == 0), c


def arr(a, imm, carry, decimal=False):
    """ARR: AND ``imm`` then ROR A, with its own flags and decimal fix-up; ``(A, N, V, Z, C)``."""
    t = a & imm & 0xFF
    r = (t >> 1) | (carry & 1) << 7
    n, z, v = r >> 7, int(r == 0), ((t ^ r) >> 6) & 1
    if not decimal:
        return r, n, v, z, (r >> 6) & 1
    if (t & 0xF) + (t & 1) > 5:
        r = (r & 0xF0) | ((r + 6) & 0xF)
    c = int((t & 0xF0) + (t & 0x10) > 0x50)
    if c:
        r = (r & 0xF) | ((r + 0x60) & 0xF0)
    return r, n, v, z, c


def rra(a, m, carry, decimal=False):
    """RRA: ROR memory byte ``m`` then ADC it; ``(A, N, V, Z, C, memory)``."""
    rotated = (m & 0xFF) >> 1 | (carry & 1) << 7
    return (*adc(a, rotated, m & 1, decimal, flags=True), rotated)


def isc(a, m, carry, decimal=False):
    """ISC: INC memory byte ``m`` then SBC it; ``(A, N, V, Z, C, memory)``."""
    inc = (m + 1) & 0xFF
    return (*sbc(a, inc, carry, decimal, flags=True), inc)
