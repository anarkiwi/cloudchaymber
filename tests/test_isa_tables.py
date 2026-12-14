"""The ISA helpers and opcode sets of ``cloudchaymber.isa`` equal jennings' over every opcode
and every input domain."""

import random

import pytest
from jennings import isa as J
from jennings import opcodes as JO

from cloudchaymber import isa as C

PREDICATES = (
    "is_branch",
    "is_memory",
    "is_read",
    "is_rmw",
    "is_store",
    "length",
    "mnemonic",
    "mode",
)
EDGES = (0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF)


def test_tables_equal():
    assert C.OPCODES == JO.OPCODES
    assert C.MODE_LEN == JO.MODE_LEN
    assert C.MEM_MODES == JO.MEM_MODES
    assert C.ILLEGAL_OPCODES == JO.ILLEGAL_OPCODES
    assert C.READ_MNEMONICS == J.READ_MNEMONICS
    assert C.STORE_MNEMONICS == J.STORE_MNEMONICS
    assert C.RMW_MNEMONICS == J.RMW_MNEMONICS


@pytest.mark.parametrize("name", PREDICATES)
def test_per_opcode_helpers_equal(name):
    assert [getattr(C, name)(op) for op in range(256)] == [
        getattr(J, name)(op) for op in range(256)
    ]


def test_s8_equal():
    assert [C.s8(v) for v in range(-600, 600)] == [J.s8(v) for v in range(-600, 600)]


def _memory(op, rng):
    mem = bytearray(rng.randbytes(0x10000))
    pc = rng.choice((0x0800, 0xFFFD, 0xFFFE, 0xFFFF, 0x0000, rng.randrange(0x10000)))
    mem[pc] = op
    return mem, pc


@pytest.mark.parametrize("op", range(256))
def test_addresses_and_pointers_equal(op):
    rng = random.Random(op)
    for _ in range(12):
        mem, pc = _memory(op, rng)
        for b1 in (rng.randrange(256), *EDGES):
            mem[(pc + 1) & 0xFFFF] = b1
            mem[(pc + 2) & 0xFFFF] = rng.choice(EDGES + (rng.randrange(256),))
            x, y, sp, a = (rng.choice(EDGES + (rng.randrange(256),)) for _ in range(4))
            assert C.pointer_bytes(mem, pc, x) == J.pointer_bytes(mem, pc, x)
            assert C.pointer_bytes(mem, pc) == J.pointer_bytes(mem, pc)
            assert C.addresses(mem, pc, x, y, sp, a) == J.addresses(mem, pc, x, y, sp, a)
            try:
                want = J.addresses(mem, pc, x, y, sp)
            except ValueError:
                with pytest.raises(ValueError):
                    C.addresses(mem, pc, x, y, sp)
            else:
                assert C.addresses(mem, pc, x, y, sp) == want
