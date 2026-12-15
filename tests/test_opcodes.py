"""The opcode table's classification helpers and the data addresses of an instruction."""

import pytest
from test_template import image

from cloudchaymber import opcodes as O


def mem(*prog):
    return image(prog, {})


def test_branches_are_the_rel_opcodes():
    assert [op for op in range(256) if O.is_branch(op)] == [
        0x10,
        0x30,
        0x50,
        0x70,
        0x90,
        0xB0,
        0xD0,
        0xF0,
    ]


def test_lengths_follow_the_mode():
    assert [O.length(op) for op in (0xA9, 0x8D, 0x60, 0x4C, 0xEA, 0x6C)] == [2, 3, 1, 3, 1, 3]


def test_classes_partition_the_data_accesses():
    for op in range(256):
        classes = (O.is_read(op), O.is_store(op), O.is_rmw(op))
        assert sum(classes) <= 1 and O.is_memory(op) == any(classes)
    assert O.is_read(0xAD) and O.is_store(0x8D) and O.is_rmw(0xEE)
    assert not O.is_memory(0xA9) and not O.is_memory(0x4C)


def test_illegal_set():
    assert 0x02 in O.ILLEGAL_OPCODES and 0xEB in O.ILLEGAL_OPCODES
    assert 0xEA not in O.ILLEGAL_OPCODES and 0xA9 not in O.ILLEGAL_OPCODES
    assert len(O.ILLEGAL_OPCODES) == 256 - 151


def test_s8():
    assert [O.s8(v) for v in (0, 0x7F, 0x80, 0xFF, 0x100, -1)] == [0, 127, -128, -1, 0, -1]


def test_pointer_bytes():
    assert O.pointer_bytes(mem(0xA1, 0xFF), 0x0800, x=1) == (0, 1)
    assert O.pointer_bytes(mem(0xB1, 0xFF), 0x0800) == (0xFF, 0)
    assert O.pointer_bytes(mem(0x6C, 0xFF, 0x12), 0x0800) == (0x12FF, 0x1200)
    assert O.pointer_bytes(mem(0xAD, 0x00, 0x20), 0x0800) is None


@pytest.mark.parametrize(
    "prog, regs, want",
    [
        ((0xAD, 0x34, 0x12), (0, 0, 0xFF), {"data": [0x1234], "ptr": [], "stack": []}),
        ((0xB5, 0xF0), (0x20, 0, 0xFF), {"data": [0x10], "ptr": [], "stack": []}),
        ((0xBD, 0xFF, 0xFF), (2, 0, 0xFF), {"data": [1], "ptr": [], "stack": []}),
        ((0x4C, 0x00, 0x20), (0, 0, 0xFF), {"data": [], "ptr": [], "stack": []}),
        ((0x20, 0x00, 0x20), (0, 0, 0x01), {"data": [], "ptr": [], "stack": [0x101, 0x100]}),
        ((0x60,), (0, 0, 0xFF), {"data": [], "ptr": [], "stack": [0x100, 0x101]}),
        (
            (0x00,),
            (0, 0, 0x02),
            {"data": [], "ptr": [0xFFFE, 0xFFFF], "stack": [0x102, 0x101, 0x100]},
        ),
    ],
)
def test_addresses(prog, regs, want):
    x, y, sp = regs
    assert O.addresses(mem(*prog), 0x0800, x, y, sp) == want


def test_addresses_through_a_pointer():
    cells = mem(0xB1, 0x10)
    cells[0x10:0x12] = bytes((0x00, 0x30))
    assert O.addresses(cells, 0x0800, 0, 5, 0xFF)["data"] == [0x3005]
    assert O.addresses(cells, 0x0800, 0, 5, 0xFF)["ptr"] == [0x10, 0x11]


def test_unstable_store_across_a_page():
    assert O.addresses(mem(0x9C, 0xFF, 0x12), 0x0800, 1, 0x13, 0xFF)["data"] == [0x1300]
    assert O.addresses(mem(0x9C, 0xFF, 0x12), 0x0800, 1, 0xF1, 0xFF)["data"] == [0x1100]
    assert O.addresses(mem(0x9E, 0xFF, 0x12), 0x0800, 0x13, 1, 0xFF)["data"] == [0x1300]
    with pytest.raises(ValueError):
        O.addresses(mem(0x9F, 0xFF, 0x12), 0x0800, 0, 1, 0xFF)
    assert O.addresses(mem(0x9F, 0xFF, 0x12), 0x0800, 0xFF, 1, 0xFF, a=0xF3)["data"] == [0x1300]


def test_mode_tokens_name_every_mode():
    assert set(O.MODE_TOKEN) == set(O.MODE_LEN)
    assert O.MODE_TOKEN["zp"] == "zpg" and O.MODE_TOKEN["absx"] == "abx"


def test_walk_steps_by_length():
    code = bytes([0xA9, 0x01, 0x8D, 0x00, 0x20, 0x60, 0xEA])
    assert list(O.walk(code, 0, {0x60})) == [0, 2, 5]
    assert list(O.walk(code, 2)) == [2, 5, 6]
    assert list(O.walk(bytes([0xEA] * 10), 0, budget=3)) == [0, 1, 2]
    assert not list(O.walk(code, len(code)))


def test_tables_are_complete_and_wellformed():
    assert len(O.OPCODES) == len(O.CYCLES) == len(O.EXTRA) == 256
    for op, (mn, md) in O.OPCODES.items():
        assert 0 <= op <= 0xFF and md in O.MODE_LEN and isinstance(mn, str) and mn
    jams = {op for op, (mn, _md) in O.OPCODES.items() if mn == "JAM"}
    assert len(jams) == 12 and {O.CYCLES[op] for op in jams} == {0}
    assert {O.EXTRA[op] for op, (_mn, md) in O.OPCODES.items() if md == "rel"} == {2}
