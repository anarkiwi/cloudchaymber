"""Certified runs as a dataflow problem: forms, reaching definitions, zero edges and the
indexed accesses' index definitions (docs/flow.md, *Programs*)."""

import numpy as np
from asm import assemble
from runs import facts_of

from cloudchaymber import isa, masks
from cloudchaymber.flow import Program
from cloudchaymber.flow.graph import inductions

SRC = """
play:   LDX #0
loop:   LDA $2000,X
copy:   STA $3000,X
inx:    INX
        CPX #4
        BNE loop
ldy:    LDY $10
bne:    BNE out
sty:    STY $11
out:    RTS
set:    INC $10
        RTS
"""


def program(volatile=()):
    """The program of ``SRC`` run from ``play``, then ``set``, then ``play`` again."""
    img, lab = assemble(SRC)
    calls = [(lab["play"], 0), (lab["set"], 0), (lab["play"], 0)]
    facts = facts_of(bytes(img), calls)
    code = np.zeros(0x10000, dtype=bool)
    for pc in facts.executed:
        code[pc : pc + isa.MODE_LEN[isa.OPCODES[img[pc]][1]]] = True
    stored = masks.mask(at=sorted(facts.stored))
    entries = [lab["play"], lab["set"], 0x9999]
    return Program(facts, [bytes(img)], entries, volatile, stored, code), lab


def test_each_executed_instruction_has_its_forms_graph_and_entries():
    """Every executed instruction is decoded with its mnemonic, mode and dependences; the
    entries are those the runs executed; the graph's exits end the calls."""
    P, lab = program()
    assert P.entries == sorted([lab["play"], lab["set"]])
    assert P.insn[lab["copy"]][0]["mn"] == "STA" and P.insn[lab["copy"]][0]["mode"] == "absx"
    assert P.insn[lab["inx"]][0]["defs"]["X"] == {"X"}
    assert P.exits == {lab["out"], lab["set"] + 2}
    assert 0x10 in P.stored and lab["play"] in P.code and lab["play"] in P.fixed


def test_an_indexed_access_reaches_its_index_definitions_and_is_an_induction():
    """The loop's index is defined by its immediate and its increment; both indexed accesses
    are inductions over the runs' index range."""
    P, lab = program()
    want = {P.ids[(lab["play"], "X")], P.ids[(lab["inx"], "X")]}
    assert P.index_defs(lab["loop"]) == want == P.index_defs(lab["copy"])
    assert inductions(P) == {(lab["loop"], False): (0, 3), (lab["copy"], True): (0, 3)}


def test_literals_are_no_sources_and_memory_reaches_across_calls():
    """An unpatched immediate's definition is a literal, no source; the byte a call loads
    is defined at entry and by the other entry's store."""
    P, lab = program()
    d = P.ids[(lab["play"], "X")]
    assert P.literal(d) and P.immediate(lab["play"])
    assert set(P.sources(lab["inx"], "X")) == {P.ids[(lab["inx"], "X")]}
    at = {P.defs[d][0] for d in P.reach(lab["ldy"], 0x10)}
    assert at == {None, lab["set"]}
    assert P.sources(lab["ldy"], ("dev", lab["ldy"], 0)) == []
    assert P.sources(lab["ldy"], ("s", lab["ldy"], 0)) == [("s", lab["ldy"], 0)]
    assert P.sources(lab["ldy"], "N") == []


def test_a_branch_s_zero_edge_gives_its_register_a_literal_zero():
    """Where the branch's Z comes from every definition of Y, its zero edge defines Y as a
    literal zero: Y at the store holds no source."""
    P, lab = program()
    got = [P.defs[d] for d in P.reach(lab["sty"], "Y")]
    assert got == [(("zero", lab["bne"]), "Y")]
    assert P.sources(lab["sty"], "Y") == []
    assert P.literal(P.ids[(("zero", lab["bne"]), "Y")])


def test_locations_by_kind_of_access():
    """An access reaches a byte, the stack page, a volatile range's device or several
    bytes."""
    P, lab = program(volatile=[(0x3000, 0x3004)])
    assert P.loc(lab["ldy"], 0, {0x10}) == 0x10
    assert P.loc(lab["ldy"], 0, {0x1FF}) == "STK"
    assert P.loc(lab["copy"], 0, {0x3000, 0x3001}) == ("dev", lab["copy"], 0)
    assert P.loc(lab["loop"], 0, {0x2000, 0x2001}) == ("s", lab["loop"], 0)
    assert P.device(0x3002) and not P.device(0x2000) and P.device(0x10000) is False
    assert P.stack(0x100) and not P.stack(0x200)
