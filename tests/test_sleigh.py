"""The 6510 SLEIGH module under icicle-emu against the templates' executors (``tests/sleigh.py``).

Every disagreement must be a known finding below, and every finding must still occur on each of
its opcodes; ``docs/sleigh.md`` triages them.
"""

from __future__ import annotations

import os
from typing import Callable, NamedTuple

import pytest
from sleigh import FIELDS, Icicle, mismatches, prepare

#: Cases sampled per opcode.
COUNT = 1024
#: Pushes (negative) or pulls of each stack opcode.
STACK = {0x00: -3, 0x08: -1, 0x20: -2, 0x48: -1, 0x28: 1, 0x40: 3, 0x60: 2, 0x68: 1}
#: The address-high stores, and the register indexing each.
ADDRESS_HIGH = {0x93: 2, 0x9B: 2, 0x9C: 1, 0x9E: 2, 0x9F: 2}


class Finding(NamedTuple):
    """A known disagreement: its triage, the opcodes it occurs on, the fields it may change and
    whether it holds for ``(op, base, case)``."""

    triage: str
    opcodes: frozenset
    fields: frozenset
    holds: Callable


def _operand(case, n=1):
    return case.patches[case.pc + n]


def _zp_pointer(op, case):
    return (_operand(case) + (case.reg[1] if op & 0x10 == 0 else 0)) & 0xFF


def _crosses_stack_page(op, case):
    s, moved = case.reg[3], STACK[op]
    return not 0 <= s + moved <= 0xFF


def _address_high_base(op, base, case):
    if op == 0x93:
        ptr = _operand(case)
        return case.patches[ptr] | case.patches[(ptr + 1) & 0xFF] << 8
    return _operand(case) | _operand(case, 2) << 8


def _address_high_crosses(op, base, case):
    addr = _address_high_base(op, base, case)
    return (addr + case.reg[ADDRESS_HIGH[op]]) >> 8 != addr >> 8


RESULTS = frozenset({"a", "n", "v", "z", "c", "mem"})
FINDINGS = {
    "zp-pointer-wrap": Finding(
        "sleigh",
        frozenset(op for op in range(256) if op & 0x0F == 0x01),
        RESULTS,
        lambda op, base, case: _zp_pointer(op, case) == 0xFF,
    ),
    "stack-page-wrap": Finding(
        "sleigh",
        frozenset(STACK),
        frozenset(FIELDS) - {"exit"},
        lambda op, base, case: _crosses_stack_page(op, case),
    ),
    "brk-return": Finding(
        "sleigh",
        frozenset({0x00}),
        frozenset({"mem"}),
        lambda op, base, case: True,
    ),
    "php-b": Finding(
        "sleigh",
        frozenset({0x08}),
        frozenset({"mem"}),
        lambda op, base, case: case.reg[12] == 0,
    ),
    "jmp-indirect-wrap": Finding(
        "sleigh",
        frozenset({0x6C}),
        frozenset({"exit", "pc"}),
        lambda op, base, case: _operand(case) == 0xFF,
    ),
    "address-high-page-cross": Finding(
        "documented",
        frozenset(ADDRESS_HIGH),
        frozenset({"mem"}),
        _address_high_crosses,
    ),
    "icicle-subpiece": Finding(
        "icicle",
        frozenset(ADDRESS_HIGH) - {0x93},
        frozenset({"mem"}),
        lambda op, base, case: not _address_high_crosses(op, base, case),
    ),
}

SPEC = os.environ.get("CLOUDCHAYMBER_SLEIGH")
HARNESS = os.environ.get("CLOUDCHAYMBER_ICICLE")


@pytest.fixture(name="icicle", scope="module")
def fixture_icicle(tmp_path_factory):
    if not (SPEC and HARNESS):
        pytest.skip("CLOUDCHAYMBER_SLEIGH and CLOUDCHAYMBER_ICICLE name the module and harness")
    return Icicle(HARNESS, prepare(SPEC, tmp_path_factory.mktemp("sleigh")))


@pytest.mark.parametrize("op", range(256), ids="{:02X}".format)
def test_the_sleigh_module_steps_as_the_templates(icicle, op):
    """From sampled states, icicle running the SLEIGH module agrees with ``PcodeVM`` and
    ``_native.Cpu`` on the next PC, registers, flags and memory writes, but for known findings."""
    base, found = mismatches(icicle, op, COUNT)
    seen = set()
    for case, fields, got, want in found:
        names = [n for n, f in FINDINGS.items() if op in f.opcodes and f.holds(op, base, case)]
        allowed = frozenset().union(*(FINDINGS[n].fields for n in names))
        assert fields <= allowed, (case, sorted(fields), names, got, want)
        seen.update(names)
    expected = {n for n, f in FINDINGS.items() if op in f.opcodes}
    assert expected <= seen, sorted(expected - seen)


def test_prepare_assigns_expression_destinations_to_locals(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.ldefs").write_text("<language_definitions/>")
    (src / "x.slaspec").write_text(
        ":A is op=0 { goto [*:2 t]; }\n:B is op=1 { return [t]; }\n"
        ":C is op=2 { call [t+1]; goto [u]; }\n"
    )
    (src / "x.sinc").write_text(":D is op=3 { return [tmp+1]; }\n")
    (src / "notes.txt").write_text("goto [*:2 t];")
    ldefs = prepare(src, tmp_path / "dst")
    assert ldefs == tmp_path / "dst" / "x.ldefs"
    assert (tmp_path / "dst" / "x.slaspec").read_text() == (
        ":A is op=0 { local icicle_dst2:2 = *:2 t; goto [icicle_dst2]; }\n"
        ":B is op=1 { return [t]; }\n"
        ":C is op=2 { local icicle_dst3:2 = t+1; call [icicle_dst3]; goto [u]; }\n"
    )
    assert (tmp_path / "dst" / "x.sinc").read_text() == (
        ":D is op=3 { local icicle_dst1:2 = tmp+1; return [icicle_dst1]; }\n"
    )
    assert (tmp_path / "dst" / "notes.txt").read_text() == "goto [*:2 t];"
