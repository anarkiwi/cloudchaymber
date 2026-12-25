"""The code runs have not reached and the branch sides no path takes
(:mod:`cloudchaymber.frontier`)."""

import numpy as np
import pytest
from asm import assemble
from runs import recorded

from cloudchaymber import frontier as F
from cloudchaymber.flow.lattice import ByteSet

#: A flag only data decides (one side never run), a branch the immediate before it fixes,
#: one on the fall-through of a branch on the same flag, a set bit, and a compare of a
#: register a sign test bounds; a subroutine and a jump reached only from the unrun side.
SRC = """
play:   LDA $FB
        BEQ data
        NOP
data:   LDX #$00
        BEQ fixed
        JSR never
fixed:  LDA $FC
        BEQ zero
        BNE notz
        JMP never
notz:   ORA #$01
        BNE set
        JMP never
set:    LDA $FD
        BPL pos
        LDA #$00
pos:    TAY
        CPY #$CB
        BCS never
        RTS
never:  INC $FE
        BNE back
        JMP back
back:   RTS
zero:   RTS
"""


def _run(src=SRC, zp=(0, 1, 5)):
    img, lab = assemble(src)
    img[0xFB : 0xFB + len(zp)] = bytes(zp)
    P = recorded(img, [(lab["play"], 0)])
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    return img, lab, set(P.insn), edges, P


def test_the_frontier_is_each_branch_side_never_taken():
    """Each branch side the run never took is a frontier, with the code decoded from it up to
    executed code: a subroutine it calls and the jump it ends with."""
    img, lab, executed, edges, _ = _run()
    got = {(f.branch, f.target): f for f in F.frontier(img, executed, edges)}
    data = lab["play"] + 2
    assert (data, lab["data"] - 1) in got and not got[(data, lab["data"] - 1)].taken
    assert got[(data, lab["data"] - 1)].unrun == (lab["data"] - 1,)
    side = got[(lab["fixed"] - 5, lab["fixed"] - 3)]
    assert side.unrun == (
        lab["fixed"] - 3,
        lab["never"],
        lab["never"] + 2,
        lab["never"] + 4,
        lab["back"],
    )
    assert (lab["set"] - 5, lab["set"] - 3) in got and (lab["pos"] + 3, lab["never"]) in got
    assert all(f.branch in executed and f.target not in executed for f in got.values())


def test_a_side_the_code_fixes_is_infeasible_and_one_data_decides_is_not():
    """The immediate load, the fall-through of a test of the same flag, a set bit and a
    compare of a register the sign test bounds each fix their branch; a loaded byte that
    may be stored does not."""
    img, lab, executed, edges, P = _run()
    stored = set(P.stored) | {0xFB, 0xFC, 0xFD}
    why = F.unreachable(img, executed, edges, [lab["play"]], stored=stored, fixed=())
    assert why == {
        (lab["fixed"] - 5, lab["fixed"] - 3): f"Z is 1 before ${lab['fixed'] - 5:04X}",
        (lab["notz"] - 5, lab["notz"] - 3): f"Z is 0 before ${lab['notz'] - 5:04X}",
        (lab["set"] - 5, lab["set"] - 3): f"Z is 0 before ${lab['set'] - 5:04X}",
        (lab["pos"] + 3, lab["never"]): f"C is 0 before ${lab['pos'] + 3:04X}",
    }


def test_a_patched_branch_operand_s_targets_are_those_fetched():
    """A branch whose offset the runs patch has a side per target fetched, an offset of 0
    being its fall-through."""
    img, lab = assemble("play:   LDA #$01\nbr:     BNE a\na:      RTS\nb:      RTS\n")
    fetched = {lab["br"] + 1: (0, 1)}
    edges = {(lab["play"], lab["br"]), (lab["br"], lab["a"])}
    got = F.frontier(img, {lab["play"], lab["br"], lab["a"]}, edges, fetched)
    assert [(f.target, f.taken) for f in got] == [(lab["b"], True)]
    assert not F.unreachable(img, set(), set(), [lab["play"]], fixed=())


def test_a_computed_jump_takes_the_targets_run():
    """A computed jump's targets are those the runs took; an unrun side ends at one."""
    src = "play:   LDA $FB\n        BEQ out\n        JMP ($FC)\nout:    JMP ($FC)\nt:      RTS\n"
    img, lab = assemble(src)
    img[0xFC], img[0xFD] = lab["t"] & 0xFF, lab["t"] >> 8
    P = recorded(img, [(lab["play"], 0)])
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    sides = F.frontier(img, set(P.insn), edges)
    assert len(sides) == 1 and sides[0].unrun == (lab["out"] - 3,)
    stored = set(P.stored) | {0xFB}
    assert not F.unreachable(img, set(P.insn), edges, [lab["play"]], stored=stored, fixed=())


def test_a_fixed_byte_never_stored_holds_the_image_s_value():
    """A loaded byte no run may store, given fixed, is the image's, and fixes the branch on
    it."""
    img, lab, executed, edges, P = _run()
    why = F.unreachable(img, executed, edges, [lab["play"]], stored=P.stored, fixed={0xFB})
    assert why[(lab["play"] + 2, lab["data"] - 1)] == f"Z is 1 before ${lab['play'] + 2:04X}"


def test_song_data_is_variable_unless_given_fixed():
    """A byte no run stores and no code holds, song data, holds any value unless ``fixed``
    names it: the side its test decides is not proven with the code's bytes alone, which is
    the default; ``stored_bits`` always takes the fixed bytes."""
    img, lab, executed, edges, P = _run()
    side = (lab["play"] + 2, lab["data"] - 1)
    args = (img, executed, edges, [lab["play"]])
    assert side not in F.unreachable(*args, stored=P.stored)
    assert side not in F.unreachable(*args, stored=P.stored, fixed={0xFC, 0xFD})
    assert side in F.unreachable(*args, stored=P.stored, fixed={0xFB})
    with pytest.raises(TypeError):
        F.stored_bits(*args, stored=P.stored)  # pylint: disable=missing-kwoa


def test_code_past_a_patched_branch_is_analysed_from_its_fetched_targets():
    """A branch whose offset is stored goes where its fetched offsets take it, so the code
    there is followed and a side it fixes is infeasible."""
    src = """
play:   LDA #$00
br:     BEQ a
a:      RTS
b:      LDA #$01
        BNE c
        RTS
c:      RTS
"""
    img, lab = assemble(src)
    off = lab["b"] - lab["a"]
    executed = {lab["play"], lab["br"], lab["b"], lab["b"] + 2, lab["c"]}
    edges = {(lab["play"], lab["br"]), (lab["br"], lab["b"]), (lab["b"], lab["b"] + 2)}
    edges.add((lab["b"] + 2, lab["c"]))
    fetched = {lab["br"] + 1: (off,)}
    why = F.unreachable(
        img, executed, edges, [lab["play"]], stored={lab["br"] + 1}, fetches=fetched, fixed=()
    )
    assert why == {
        (lab["br"], lab["a"]): f"Z is 1 before ${lab['br']:04X}",
        (lab["b"] + 2, lab["b"] + 4): f"Z is 0 before ${lab['b'] + 2:04X}",
    }


def test_unreachable_of_only_the_sides_asked_for():
    """With ``only`` the proof covers those sides alone, each as it does among all of them;
    with none asked for it proves nothing."""
    img, lab, executed, edges, P = _run()
    stored = set(P.stored) | {0xFB, 0xFC, 0xFD}
    args = (img, executed, edges, [lab["play"]])
    every = F.unreachable(*args, stored=stored, fixed=())
    sides = {(f.branch, f.target) for f in F.frontier(img, executed, edges)}
    for side in sides:
        got = F.unreachable(*args, stored=stored, fixed=(), only={side})
        assert got == {k: v for k, v in every.items() if k == side}
    assert not F.unreachable(*args, stored=stored, fixed=(), only=set())


#: A routine called once per voice index tests a bit of its voice's byte of a table play never
#: stores; the byte between the voices has the bit set, so only the index's values fix it.
VOICES = """
play:   LDX #$0E
loop:   JSR voice
        TXA
        SEC
        SBC #$07
        TAX
        BPL loop
        RTS
voice:  LDA tab,X
        AND #$20
br:     BEQ skip
        INC $FE
skip:   RTS
tab:    .byte $8A,$20,$20,$20,$20,$20,$20,$4C,$20,$20,$20,$20,$20,$20,$14
"""


def _facts(src, *zps):
    """``(images, labels, executed, edges, stored)`` of ``src`` run once from each image whose
    zero page from ``$FB`` holds one of ``zps``, the runs' facts together."""
    img, lab = assemble(src)
    images, executed, edges, stored = [], set(), set(), set()
    for zp in zps or ((),):
        m = bytearray(img)
        m[0xFB : 0xFB + len(zp)] = bytes(zp)
        P = recorded(m, [(lab["play"], 0)])
        images.append(m)
        executed |= set(P.insn)
        edges |= {(p, q) for p, qs in P.succ.items() for q in qs}
        stored |= set(P.stored)
    return images, lab, executed, edges, stored


def test_an_indexed_read_of_unstored_data_depends_only_on_its_index():
    """A table play never stores, read through an index a called routine keeps, fixes the
    branch on its bit by the bytes the index reaches; stored, it fixes nothing."""
    (img,), lab, executed, edges, stored = _facts(VOICES)
    side = (lab["br"], lab["br"] + 2)
    assert [(f.branch, f.target) for f in F.frontier(img, executed, edges)] == [side]
    tab = range(lab["tab"], lab["tab"] + 15)
    why = F.unreachable(img, executed, edges, [lab["play"]], stored=stored, fixed=tab)
    assert why == {side: f"Z is 1 before ${lab['br']:04X}"}
    assert not F.unreachable(
        img, executed, edges, [lab["play"]], stored=stored | set(tab), fixed=tab
    )


def test_only_the_code_and_the_fixed_bytes_hold_their_start_values_where_fixed_is_given():
    """With ``fixed`` the bytes outside the code and it hold any value: the table is no
    constant unless fixed, an operand byte of the code always is."""
    (img,), lab, executed, edges, stored = _facts(VOICES)
    side = (lab["br"], lab["br"] + 2)
    tab = range(lab["tab"], lab["tab"] + 15)
    args = (img, executed, edges, [lab["play"]])
    assert not F.unreachable(*args, stored=stored, fixed=())
    assert side in F.unreachable(*args, stored=stored, fixed=tab)
    src = (
        "play:   LDA op+1\n        AND #$20\nbr:     BEQ out\n        INC $FE\nout:\nop:     RTS\n"
    )
    src = src.replace("op:     RTS", "op:     LDX #$01\n        RTS")
    (img,), lab, executed, edges, stored = _facts(src)
    got = F.unreachable(img, executed, edges, [lab["play"]], stored=stored, fixed=())
    assert got == {(lab["br"], lab["br"] + 2): f"Z is 1 before ${lab['br']:04X}"}


#: A bit of two bytes init leaves per song, together never zero in a song.
SONGS = """
play:   LDA $FB
        EOR $FC
        AND #$01
br:     BNE out
        INC $FE
out:    RTS
"""


def test_bytes_play_never_stores_hold_each_start_state_s_values():
    """Over the start states each byte holds the values some state gives it: where every
    value fixes the tested bit the side is infeasible, other bits differing; where the tested
    bits differ between the states it is not proven, though no run takes it."""
    images, lab, executed, edges, stored = _facts(SONGS, (0, 1), (2, 5))
    side = (lab["br"], lab["br"] + 2)
    args = (executed, edges, [lab["play"]])
    got = F.unreachable(images[0], *args, stored=stored, states=images[1:], fixed={0xFB, 0xFC})
    assert got == {side: f"Z is 0 before ${lab['br']:04X}"}
    assert not F.unreachable(images[0], *args, stored=stored, states=images[1:], fixed=())
    images, lab, executed, edges, stored = _facts(SONGS, (0, 1), (1, 0))
    assert [(f.branch, f.target) for f in F.frontier(images[0], executed, edges)] == [side]
    args = (executed, edges, [lab["play"]])
    assert F.unreachable(images[0], *args, stored=stored, fixed={0xFB, 0xFC})
    got = F.unreachable(images[0], *args, stored=stored, states=images[1:], fixed={0xFB, 0xFC})
    assert not got


#: A byte play stores only masked, its top bits tested before the store.
MASKED = """
play:   BIT $FC
br:     BVS never
        LDA $FB
        AND #$3F
        STA $FC
        INC $FB
        RTS
never:  INC $FE
        RTS
"""


def test_a_stored_byte_holds_the_values_held_gives_it():
    """A stored byte is any value unless ``held`` bounds it: the values its stores leave fix
    the bit the branch tests."""
    (img,), lab, executed, edges, stored = _facts(MASKED)
    side = (lab["br"], lab["never"])
    assert not F.unreachable(img, executed, edges, [lab["play"]], stored=stored, fixed=())
    held = {0xFC: sum(1 << v for v in range(0x40))}
    got = F.unreachable(img, executed, edges, [lab["play"]], stored=stored, held=held, fixed=())
    assert got == {side: f"V is 0 before ${lab['br']:04X}"}


def test_unstored_is_each_state_s_values_outside_the_stored_stack_and_volatile():
    """:func:`unstored` holds a byte's one value, or each state's, and none of the stored
    bytes, the stack page or the volatile ranges."""
    a, b = bytearray(0x10000), bytearray(0x10000)
    a[0x10], b[0x10], a[0x20], b[0x20] = 1, 2, 3, 3
    got = F.unstored(a, [b], {0x30}, [(0xD000, 0xD400)], only=range(0x10000))
    assert got[0x10] == 0b110 and got[0x20] == 1 << 3 and got[0x40] == 1
    assert 0x30 not in got and 0x150 not in got and 0xD000 not in got and 0xD400 in got
    assert set(F.unstored(a, [b], {0x30}, (), only={0x10, 0x30, 0x150})) == {0x10}


#: A table read through a counter play stores, so the code bounds the index nothing; the runs
#: read only the entries whose bit is clear.
COUNTED = """
play:   LDX $FB
rd:     LDA tab,X
        AND #$20
br:     BEQ skip
        INC $FE
skip:   INX
        TXA
        AND #$03
        STA $FB
        RTS
tab:    .byte 1,2,3,4,$20,$20,$20,$20
"""


def test_an_executed_load_reads_the_values_of_its_certified_addresses():
    """Where the code bounds an index nothing, the certified addresses of its load, each of
    an unstored byte, give it their values alone: the side is infeasible; without them, or
    with one of them stored, it is not."""
    img, lab = assemble(COUNTED)
    P = recorded(img, [(lab["play"], 0)] * 8)
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    reads = {pc: at for pc in P.insn for _, st, at in P.accesses(pc) if not st}
    args = (img, set(P.insn), edges, [lab["play"]])
    assert reads[lab["rd"]] == frozenset(range(lab["tab"], lab["tab"] + 4))
    tab = range(lab["tab"], lab["tab"] + 8)
    assert not F.unreachable(*args, stored=P.stored, fixed=tab)
    assert not F.unreachable(*args, stored=P.stored, reads=reads, fixed=())
    got = F.unreachable(*args, stored=P.stored, reads=reads, fixed=tab)
    assert got == {(lab["br"], lab["br"] + 2): f"Z is 1 before ${lab['br']:04X}"}
    assert not F.unreachable(*args, stored=P.stored | {lab["tab"]}, reads=reads, fixed=tab)


def _cubed(cubes, v):
    """Whether one of ``cubes`` holds ``v``."""
    return any(v & m == b for m, b in cubes)


def _taken(src, side, at, values):
    """Per value of ``values`` put at address ``at``, whether one call of ``src``'s ``play``
    takes ``side`` (labels ``(branch, target)``), by the reference VM."""
    img, lab = assemble(src)
    branch, target = lab[side[0]], lab[side[1]]
    out = {}
    for v in values:
        m = bytearray(img)
        for a, x in zip(at, v if isinstance(v, tuple) else (v,)):
            m[a] = x
        P = recorded(m, [(lab["play"], 0)])
        out[v] = target in P.succ.get(branch, ())
    return out


def _need(src, side, *zps, rows=False):
    """``(need, labels)`` of ``side`` (labels) of ``src`` run once from each of ``zps`` at
    ``$FB``."""
    images, lab, executed, edges, _ = _facts(src, *zps)
    return F.need(images[0], executed, edges, (lab[side[0]], lab[side[1]]), rows=rows), lab


#: fuzz-vflag-2's arm: a voice's byte copied to the zero page and tested by ``BIT``; the arm
#: needs the ``BVC`` to fall through and the ``BMI`` taken.
VFLAG = """
play:   LDX #$01
        LDA cell,X
        STA $F2
        BIT $F2
bvc:    BVC out
bmi:    BMI arm
out:    RTS
arm:    INC $FE
        RTS
cell:   .byte $00,$61,$8D
"""


def test_need_bit_v_and_n_set_together_by_one_cube():
    """The ``BIT`` of a copied byte needs bits 7 and 6 set together: one cube, the load of the
    byte its value root and the index an address root; the reference VM agrees on every
    value."""
    got, lab = _need(VFLAG, ("bmi", "arm"))
    assert got.conditions == ((lab["bvc"], "V", 1), (lab["bmi"], "N", 1))
    assert got.roots == (F.Root("load", lab["cell"], lab["play"] + 2, frozenset({"value"})),)
    assert got.mask == (0xC0,) and got.cubes == ((0xC0, 0xC0),) and got.relation is None
    run = _taken(VFLAG, ("bmi", "arm"), [lab["cell"] + 1], range(256))
    assert run == {v: _cubed(got.cubes, v) for v in range(256)}


#: A byte masked and compared, a counter decremented, and a byte shifted into the carry.
SHAPES = {
    "AND #$1F\n        CMP #$03\nbr:     BCS arm": "LDA $FB",
    "DEC $FB\nbr:     BPL arm": "NOP",
    "LSR A\nbr:     BCS arm": "LDA $FB",
    "AND #$FE\nbr:     BEQ arm": "LDA $FB",
}


def test_need_cubes_match_the_reference_vm():
    """Each chain's cubes hold exactly the values of its root the reference VM takes the side
    with, its mask exactly the bits that change it."""
    for body, head in SHAPES.items():
        src = f"play:   {head}\n        {body}\n        RTS\narm:    INC $FE\n        RTS\n"
        got, _ = _need(src, ("br", "arm"))
        (root,) = got.roots
        assert root.kind == "cell" and root.at == 0xFB and root.uses == {"value"}
        run = _taken(src, ("br", "arm"), [0xFB], range(256))
        assert run == {v: _cubed(got.cubes, v) for v in range(256)}, body
        flips = 0
        for i in range(8):
            if any(run[v] != run[v ^ 1 << i] for v in range(256)):
                flips |= 1 << i
        assert got.mask == (flips,), body


#: Two bytes compared: a relation.
CMP = """
play:   LDA $FB
        CMP $FC
br:     BEQ arm
        RTS
arm:    INC $FE
        RTS
"""


def test_need_relates_two_roots_compared():
    """``CMP abs`` relates its two bytes: for each value of the other, the one value of the
    first taking the side."""
    got, _ = _need(CMP, ("br", "arm"), (1, 2))
    assert [(r.kind, r.at) for r in got.roots] == [("cell", 0xFB), ("cell", 0xFC)]
    assert got.cubes is None and got.mask == (0xFF, 0xFF)
    assert all(got.relation[(b,)] == ((0xFF, b),) for b in range(256))
    pairs = [(5, 5), (5, 6), (0x80, 0x80), (0, 0xFF)]
    run = _taken(CMP, ("br", "arm"), [0xFB, 0xFC], pairs)
    assert run == {(a, b): _cubed(got.relation[(b,)], a) for a, b in pairs}


#: An index loaded from a byte and a pointer in the zero page.
POINTER = """
play:   LDY $FD
        LDA ($FB),Y
br:     BEQ arm
        RTS
arm:    INC $FE
        RTS
"""


def test_need_reports_index_and_pointer_roots_as_addresses():
    """A load through a pointer is the value root; the pointer's bytes and the index's byte
    are address roots, with no cubes of their own."""
    got, lab = _need(POINTER, ("br", "arm"), (0x00, 0x20, 0x00))
    load = F.Root("load", 0xFB, lab["play"] + 2, frozenset({"value"}))
    assert got.roots[0] == load and got.cubes == ((0xFF, 0x00),) and len(got.mask) == 1
    address = {(r.kind, r.at) for r in got.roots[1:]}
    assert address == {("cell", 0xFB), ("cell", 0xFC), ("cell", 0xFD)}
    assert all(r.uses == {"address"} for r in got.roots[1:])


#: A value pushed and pulled back, a byte stored through an index that may write the cell,
#: and a value at a join.
STACKED = """
play:   LDA $FB
        PHA
        LDA #$00
        PLA
        STA $F0
        LDX $FC
        STA $E0,X
cut:    LDA $F0
        ORA $FD
br:     BMI arm
        RTS
arm:    INC $FE
        RTS
"""


def test_need_follows_the_stack_and_cuts_at_a_store_that_may_alias():
    """A pulled value is its pushed one; a zero-page cell an indexed store may write starts
    the chain after that store; ``ORA`` relates it to its operand's byte."""
    got, lab = _need(STACKED, ("br", "arm"), (0, 1, 0))
    kinds = {(r.kind, r.at): r for r in got.roots}
    assert kinds[("cell", 0xF0)].pc == lab["cut"] and ("cell", 0xFB) not in kinds
    assert ("cell", 0xFD) in kinds and got.relation is not None
    assert got.relation[(0,)] == ((0x80, 0x80),)
    assert all(c == ((0, 0),) for k, c in got.relation.items() if k[0] & 0x80)


def test_need_follows_a_value_through_the_stack():
    """A pulled byte is the one pushed, whatever the chain loads between."""
    src = "play:   LDA $FB\n        PHA\n        LDA #$00\n        PLA\nbr:     BMI arm\n"
    got, _ = _need(src + "        RTS\narm:    INC $FE\n        RTS\n", ("br", "arm"))
    assert [(r.kind, r.at) for r in got.roots] == [("cell", 0xFB)]
    assert got.cubes == ((0x80, 0x80),)


def test_need_starts_at_a_join_with_its_registers():
    """A branch on a flag set before a join starts there: the flag is a register root."""
    src = """
play:   LDA $FB
        BEQ j
        NOP
j:      NOP
br:     BMI arm
        RTS
arm:    INC $FE
        RTS
"""
    got, lab = _need(src, ("br", "arm"), (0x80,), (0,))
    assert got.path == (lab["j"], lab["br"])
    assert got.roots == (F.Root("register", "N", lab["j"], frozenset({"value"})),)
    assert got.cubes == ((1, 1),) and got.mask == (1,)


def test_need_reads_a_patched_operand_as_the_byte_stored_into_it():
    """An immediate whose operand play patches reads the byte stored there on the chain; one
    patched before the chain is an operand root."""
    src = """
play:   LDA $FB
        STA imm+1
imm:    LDA #$00
        AND #$08
br:     BEQ arm
        RTS
arm:    INC $FE
        RTS
"""
    img, lab = assemble(src)
    P = recorded(img, [(lab["play"], 0)])
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    fetches = {lab["imm"] + 1: (0,)}
    got = F.need(img, set(P.insn), edges, (lab["br"], lab["arm"]), fetches=fetches)
    assert [(r.kind, r.at) for r in got.roots] == [("cell", 0xFB)]
    assert got.cubes == ((0x08, 0x00),)
    path = {(p, q) for p, q in edges if p >= lab["imm"]}
    got = F.need(img, set(P.insn), path, (lab["br"], lab["arm"]), fetches=fetches)
    assert [(r.kind, r.at) for r in got.roots] == [("operand", lab["imm"] + 1)]


def test_need_takes_the_decimal_flag_as_a_root_only_where_play_sets_it():
    """``ADC`` reads the decimal flag: a root where executed code sets it, else binary."""
    body = """
play:   LDA $FC
        BEQ add
        {}
add:    LDA $FB
        CLC
        ADC #$01
br:     BCS arm
        RTS
arm:    INC $FE
        RTS
"""
    got, _ = _need(body.format("NOP"), ("br", "arm"), (0, 0), (0, 1))
    assert [r.at for r in got.roots] == [0xFB] and got.cubes == ((0xFF, 0xFF),)
    got, _ = _need(body.format("SED"), ("br", "arm"), (0, 0), (0, 1))
    assert [r.at for r in got.roots] == [0xFB, "D"] and got.relation[(0,)] == ((0xFF, 0xFF),)


def _eager(relation):
    """The relation as every key's cover from the first root's values with the others at
    exactly that key, no bit ignored."""
    sat = relation._sat[np.ix_(*relation._indices)]
    rows = np.packbits(np.moveaxis(sat, 0, -1).reshape(-1, sat.shape[0]), axis=1, bitorder="little")
    bits = sat.shape[0].bit_length() - 1
    return {
        key: F.cover(np.unpackbits(row, bitorder="little")[: sat.shape[0]].astype(bool), bits)
        for key, row in zip(np.ndindex(*sat.shape[1:]), rows)
    }


#: A span test: a non-zero step, a value at or above a limit, and the value less the step
#: still at or above it: three bytes in one relation.
SPAN = """
play:   LDA $FB
        BEQ out
        LDA $FC
        CMP $FD
        BCC out
        BEQ out
        SBC $FB
        CMP $FD
br:     BCS arm
out:    RTS
arm:    INC $FE
        RTS
"""

#: A 16-bit sum's high byte below a limit: the carry of the low bytes relates three bytes.
CARRY = """
play:   LDA $FB
        CLC
        ADC $FD
        STA $FB
        LDA $FC
        ADC #$00
        STA $FC
        CMP #$0F
        BEQ out
br:     BCC arm
out:    RTS
arm:    INC $FE
        RTS
"""


@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "src,zps",
    [(CMP, [(1, 2)]), (STACKED, [(0, 1, 0)]), (SPAN, [(1, 5, 3)]), (CARRY, [(1, 0x20, 1)])],
)
def test_relation_solves_each_key_as_the_eager_relation(src, zps):
    """Each key's cover, solved when asked with the bits the side does not need ignored, is
    the cover of exactly that key's values; and it agrees with the reference VM."""
    got, _ = _need(src, ("br", "arm"), *zps)
    rel = got.relation
    assert isinstance(rel, F.Relation) and len(rel) == len(list(rel))
    want = _eager(rel)
    rng = __import__("random").Random(3)
    keys = list(want) if len(want) <= 256 else rng.sample(list(want), 256)
    assert {k: rel[k] for k in keys} == {k: want[k] for k in keys}
    with pytest.raises(KeyError):
        _ = rel[(256,) * len(keys[0])]
    rows, _ = _need(src, ("br", "arm"), *zps, rows=True)
    assert rows.mask is None and rows.roots == got.roots
    assert {k: rows.relation[k] for k in keys} == {k: want[k] for k in keys}
    with pytest.raises(KeyError):
        _ = rows.relation[(256,) * len(keys[0])]
    at = [r.at for r in got.roots if "value" in r.uses]
    if src in (SPAN, CARRY):
        triples = [(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(24)]
        run = _taken(src, ("br", "arm"), at, triples)
        assert run == {t: _cubed(rel[t[1:]], t[0]) for t in triples}


def test_cover_is_irredundant_and_exact():
    """The cover holds exactly the values given, each cube prime and needed."""
    rng = __import__("random").Random(7)
    for _ in range(60):
        sat = [rng.random() < 0.3 for _ in range(256)]
        got = F.cover(sat)
        held = [_cubed(got, v) for v in range(256)]
        assert held == sat
        for k in range(len(got)):
            rest = got[:k] + got[k + 1 :]
            assert any(sat[v] and not _cubed(rest, v) for v in range(256))
    assert not F.cover([False] * 256) and F.cover([True] * 256) == ((0, 0),)
    assert F.cover([False, True], 1) == ((1, 1),)


#: A counter's low nibble made 30..3F, stored by every store mode (``SAX`` of it and $F0, each
#: read-modify-write of a byte the same call stores it into first, carry clear), and the
#: counter stepped.
MODES = """
play:   LDA $FB
        AND #$0F
        ORA #$30
        LDX #$02
        LDY #$03
        STA $10
        STA $0300
        STA $10,X
        STA $0300,X
        STA $0300,Y
        STA ($40,X)
        STA ($44),Y
        STX $20
        STX $20,Y
        STX $0320
        STY $28
        STY $28,X
        STY $0328
        SHX $0360,Y
        TAX
        STX $30
        STY $31,X
        LDX #$F0
        SAX $38
        SAX $38,Y
        SAX $0338
        SAX ($46,X)
        LDX #$02
{rmw}
        INC $FB
        RTS
"""
#: Each read-modify-write opcode and mode, of a byte stored first.
RMW = [
    (mn, mode)
    for mn in ("INC", "DEC", "ASL", "LSR", "ROL", "ROR", "SLO", "RLA", "SRE", "RRA", "DCP", "ISC")
    for mode in ("zp", "abs", "zpx", "absx")
    if not (mn in ("SLO", "RLA", "SRE", "RRA", "DCP", "ISC") and mode == "zpx")
]


def _modes():
    """``(image, labels, P)`` of :data:`MODES` called once per counter value."""
    lines = []
    for k, (mn, mode) in enumerate(RMW):
        at = 0x0400 + 2 * k
        opd = f"${at:04X}" + (",X" if mode.endswith("x") else "")
        to = f"${at + (2 if mode.endswith('x') else 0):04X}"
        if mode.startswith("zp"):
            at = 0x50 + 3 * k
            opd = f"${at:02X}" + (",X" if mode.endswith("x") else "")
            to = f"${at + (2 if mode.endswith('x') else 0):02X}"
        lines += ["        LDA $FB", "        AND #$0F", "        ORA #$30", "        CLC"]
        lines += [f"        STA {to}", f"        {mn} {opd}"]
    img, lab = assemble(MODES.format(rmw="\n".join(lines)))
    img[0x40], img[0x41], img[0x42], img[0x43] = 0, 0, 0x10, 0x03
    img[0x44], img[0x45], img[0x48], img[0x49] = 0x20, 0x03, 0x30, 0x03
    return img, lab, recorded(img, [(lab["play"], 0)] * 256)


def test_stored_bits_are_the_values_each_store_mode_writes():
    """For every store mode the bytes a store may leave are exactly those the reference VM
    stores over every value of the counter, its own start value among them: a store of a
    register its value set, ``SAX`` its registers' and, a read-modify-write the image of the
    bytes stored into it first; through a pointer the addresses the runs write. A
    read-modify-write through an index reads every value its byte may hold, not the one
    stored just before, so it holds more; a store of a value no table models (``SHX``) any
    byte."""
    img, lab, P = _modes()
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    writes = {pc: at for pc in P.insn for _, st, at in P.accesses(pc) if st}
    got = F.stored_bits(
        img, set(P.insn), edges, [lab["play"]], stored=P.stored, writes=writes, fixed=()
    )
    assert set(got) == set(P.stored) - set(range(0x100, 0x200))
    indexed = set()
    for k, (_, mode) in enumerate(RMW):
        if mode.endswith("x"):
            indexed.add((0x50 + 3 * k if mode == "zpx" else 0x400 + 2 * k) + 2)
    for a, values in P.f.cells.items():
        if 0x100 <= a < 0x200:
            continue
        if a in indexed or a == 0x0363:
            assert set(values) < set(ByteSet.values(got[a])), f"${a:04X}"
        else:
            assert ByteSet.values(got[a]) == tuple(sorted(values)), f"${a:04X}"
    assert ByteSet.values(got[0x38]) == (0, 0x30) and got[0xFB] == ByteSet.top
    assert got[0x0363] == ByteSet.top


def test_a_store_of_no_known_address_may_write_every_stored_byte():
    """Without the addresses the runs write, a store through a pointer may write any stored
    byte: each holds its values too."""
    img, lab, P = _modes()
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    got = F.stored_bits(img, set(P.insn), edges, [lab["play"]], stored=P.stored, fixed=())
    nibble = ByteSet.of([0x30 <= v < 0x40 for v in range(256)])
    assert all(v & nibble == nibble for a, v in got.items() if a != 0xFB)
    for a, values in P.f.cells.items():
        if not 0x100 <= a < 0x200:
            assert set(values) <= set(ByteSet.values(got[a]))


def test_stored_bits_prove_a_bit_no_store_sets():
    """A byte stored only masked holds no value with the masked bits: the side testing them is
    infeasible; patched to keep every bit, the mask proves nothing."""
    (img,), lab, executed, edges, stored = _facts(MASKED)
    args = (img, executed, edges, [lab["play"]])
    held = F.stored_bits(*args, stored=stored, fixed=())
    assert held[0xFC] == ByteSet.of([v < 0x40 for v in range(256)]) | 1 << img[0xFC]
    got = F.unreachable(*args, stored=stored, held=held, fixed=())
    assert got == {(lab["br"], lab["never"]): f"V is 0 before ${lab['br']:04X}"}
    patched = MASKED.replace(
        "        INC $FB\n", "        INC $FB\n        LDA #$FF\n        STA mask+1\n"
    )
    patched = patched.replace("        AND #$3F", "mask:   AND #$3F")
    (img,), lab, executed, edges, stored = _facts(patched)
    fetches = {lab["mask"] + 1: (0x3F,)}
    args = (img, executed, edges, [lab["play"]])
    held = F.stored_bits(*args, stored=stored, fetches=fetches, fixed=())
    assert held[lab["mask"] + 1] == 1 << 0x3F | 1 << 0xFF and held[0xFC] == ByteSet.top
    assert not F.unreachable(*args, stored=stored, held=held, fetches=fetches, fixed=())


def test_stored_bits_from_a_start_reach_the_same_bounds():
    """Bounds started from an earlier result, from the start values alone, or with a value no
    store leaves in a byte reach the bounds the start values reach: the result is what the
    stores leave."""
    (img,), lab, executed, edges, stored = _facts(MASKED)
    args = (img, executed, edges, [lab["play"]])
    cold = F.stored_bits(*args, stored=stored, fixed=())
    assert F.stored_bits(*args, stored=stored, fixed=(), start=cold) == cold
    first = {a: 1 << img[a] for a in cold}
    assert F.stored_bits(*args, stored=stored, fixed=(), start=first) == cold
    more = F.stored_bits(*args, stored=stored, fixed=(), start={0xFC: 1 << 0x80})
    assert more == cold and not more[0xFC] >> 0x80 & 1


def test_stored_bits_skip_code_no_path_reaches():
    """A store behind a side the analysis proves untaken leaves nothing: the code there runs
    on no path, though the frontier decodes it."""
    src = """
play:   LDA #$00
        BEQ on
        LDA $FB
        STA $FC
on:     LDA $FB
        AND #$0F
        STA $FC
        INC $FB
        RTS
"""
    (img,), lab, executed, edges, stored = _facts(src)
    got = F.stored_bits(img, executed, edges, [lab["play"]], stored=stored, fixed=())
    assert got[0xFC] == ByteSet.of([v < 0x10 for v in range(256)])


#: A byte play stores masked into an immediate's operand, tested through absolute and indexed
#: loads; ``patch`` stores ``$FF`` over the mask after the tests.
OPERAND = """
play:   LDA $FB
mask:   AND #$3F
        STA imm+1
imm:    LDA #$00
        AND #$08
        BEQ on
on:     BIT imm+1
bvs:    BVS never
        LDX #$01
        LDA imm,X
bmi:    BMI never
        INC $FB
{patch}
        RTS
never:  INC $FE
        RTS
"""


def _held_proof(src):
    """``(proof, labels)``: the infeasible sides of ``src`` run once per ``$FB`` value, its
    stores bounded by :func:`stored_bits`."""
    img, lab = assemble(src)
    P = recorded(img, [(lab["play"], 0)] * 4)
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    args = (img, set(P.insn), edges, [lab["play"]])
    kw = {"stored": P.stored, "fetches": P.f.fetches, "fixed": ()}
    held = F.stored_bits(*args, **kw)
    return F.unreachable(*args, held=held, **kw), lab


def test_a_load_of_a_stored_operand_byte_reads_its_held_values():
    """A stored immediate operand loaded as data, absolute or through an index the code
    fixes, holds the values its stores leave: masked, the bits the mask clears fix both
    sides; with the mask patched to ``$FF`` a loaded byte with the bit set takes each side,
    and neither is proven."""
    proof, lab = _held_proof(OPERAND.format(patch=""))
    assert proof == {
        (lab["bvs"], lab["never"]): f"V is 0 before ${lab['bvs']:04X}",
        (lab["bmi"], lab["never"]): f"N is 0 before ${lab['bmi']:04X}",
    }
    patched = OPERAND.format(patch="        LDA #$FF\n        STA mask+1")
    proof, lab = _held_proof(patched)
    assert not proof
    img, lab = assemble(patched)
    img[lab["mask"] + 1] = 0xFF
    for v, side in ((0x40, "bvs"), (0x80, "bmi")):
        img[0xFB] = v
        P = recorded(img, [(lab["play"], 0)])
        assert lab["never"] in P.succ[lab[side]]


#: A song byte read through a pointer, shifted left and stored, then tested: a song byte of
#: ``$80`` stores 0. ``guard`` tests the stored byte first.
SHIFTED = """
play:   LDY #$00
        LDA ($FB),Y
        BEQ out
        ASL A
        STA $96
{guard}
        LAX $96
br:     BEQ arm
out:    RTS
arm:    INC $FE
        RTS
song:   .byte $01,$22,$41
"""


def _shifted(guard):
    """``(proof, labels, image)`` of :data:`SHIFTED` run once per song byte, none ``$80``, the
    song bytes not fixed but each certified read given."""
    img, lab = assemble(SHIFTED.format(guard=guard))
    images = []
    for k in range(3):
        m = bytearray(img)
        m[0xFB], m[0xFC] = (lab["song"] + k) & 0xFF, (lab["song"] + k) >> 8
        images.append(m)
    runs = [recorded(m, [(lab["play"], 0)]) for m in images]
    executed = set().union(*(P.insn for P in runs))
    edges = {(p, q) for P in runs for p, qs in P.succ.items() for q in qs}
    stored = set().union(*(P.stored for P in runs))
    reads = {}
    for P in runs:
        for pc in P.insn:
            for _, st, at in P.accesses(pc):
                if not st:
                    reads[pc] = reads.get(pc, frozenset()) | at
    args = (images[0], executed, edges, [lab["play"]])
    kw = {"stored": stored, "states": images[1:], "reads": reads, "fixed": ()}
    held = F.stored_bits(*args, **kw)
    return F.unreachable(*args, held=held, **kw), lab, images[0]


def test_a_byte_shifted_from_song_data_stays_variable():
    """No song byte of the states is ``$80``, but song data is variable: the shift may store
    0 and the side is not proven, and the reference VM takes it on a song byte of ``$80``.
    Guarded by a test of the stored byte on the way, no value takes it, and it is proven."""
    proof, lab, img = _shifted("")
    side = (lab["br"], lab["arm"])
    assert side not in proof
    img[lab["song"]] = 0x80
    assert lab["arm"] in recorded(img, [(lab["play"], 0)]).succ[lab["br"]]
    proof, lab, img = _shifted("        LDA $96\n        BEQ out")
    side = (lab["br"], lab["arm"])
    assert proof[side] == f"Z is 0 before ${lab['br']:04X}"
    for v in range(256):
        img[lab["song"]] = v
        assert lab["arm"] not in recorded(img, [(lab["play"], 0)]).succ.get(lab["br"], ())


#: Branches the code alone fixes, each side behind it never run: an immediate's sign tested
#: twice, a compare of an immediate refined by its branches, a cleared carry, a set bit, and
#: emomyst's ``$1811``: a sign guard or a zero before ``TAY; CPY #$CB; BCS``.
IDIOMS = """
play:   LDX #$FF
        BPL never
        STX $FE
bmi:    BMI on
        JMP never
on:     LDA $FB
        CMP #$40
        BEQ eq
        BCC lt
bcs:    BCS ge
        JMP never
lt:     CLC
bcc:    BCC ok
        JMP never
eq:     ORA #$01
bne:    BNE ok
        JMP never
ge:     NOP
ok:     LDA $FC
        BPL pos
        LDA #$00
pos:    TAY
        CPY #$CB
cpy:    BCS never
        RTS
never:  INC $FE
        RTS
"""


def test_the_code_alone_proves_its_idioms():
    """Each side an idiom fixes is infeasible with nothing but the code fixed and every data
    byte variable."""
    img, lab = assemble(IDIOMS)
    runs = [
        recorded(bytearray(img[:0xFB]) + bytes([v, w]) + img[0xFD:], [(lab["play"], 0)])
        for v, w in ((0x10, 0x05), (0x40, 0x85), (0x90, 0x22))
    ]
    executed = set().union(*(P.insn for P in runs))
    edges = {(p, q) for P in runs for p, qs in P.succ.items() for q in qs}
    got = F.unreachable(img, executed, edges, [lab["play"]], stored={0xFE}, fixed=())
    assert set(got) == {
        (lab["bmi"], lab["bmi"] + 2),
        (lab["bcs"], lab["bcs"] + 2),
        (lab["bcc"], lab["bcc"] + 2),
        (lab["bne"], lab["bne"] + 2),
        (lab["cpy"], lab["never"]),
        (lab["play"] + 2, lab["never"]),
    }


#: emomyst's ``$14A8``: a mask play patches to ``$3F`` or ``$FF`` by its song byte, the masked
#: song byte stored and tested by ``BIT``.
PATCHED = """
play:   LDY #$FF
        LDA $FB
        BEQ keep
        LDY #$3F
keep:   STY mask+1
        LDY #$00
        LDA ($FC),Y
mask:   AND #$3F
        STA $F0
        BIT $F0
bvs:    BVS arm
bmi:    BMI arm
        RTS
arm:    INC $FE
        RTS
song:   .byte $06,$19,$1A
"""


def test_a_patched_mask_leaves_the_bits_it_may_keep_variable():
    """No song byte has bit 6 or 7 set, and every run masks, but the mask is patched to
    ``$FF`` where ``$FB`` is 0: the song byte's bits reach ``BIT`` and neither side is
    proven; the reference VM takes both."""
    img, lab = assemble(PATCHED)
    images = []
    for k in range(3):
        m = bytearray(img)
        m[0xFB], m[0xFC], m[0xFD] = 1, (lab["song"] + k) & 0xFF, (lab["song"] + k) >> 8
        images.append(m)
    runs = [recorded(m, [(lab["play"], 0)]) for m in images]
    executed = set().union(*(P.insn for P in runs))
    edges = {(p, q) for P in runs for p, qs in P.succ.items() for q in qs}
    stored = set().union(*(P.stored for P in runs))
    fetches = {lab["mask"] + 1: (0x3F,)}
    args = (images[0], executed, edges, [lab["play"]])
    kw = {"stored": stored, "states": images[1:], "fetches": fetches, "fixed": ()}
    held = F.stored_bits(*args, **kw)
    assert held[lab["mask"] + 1] == 1 << 0x3F | 1 << 0xFF
    got = F.unreachable(*args, held=held, **kw)
    assert (lab["bvs"], lab["arm"]) not in got and (lab["bmi"], lab["arm"]) not in got
    m = bytearray(images[0])
    m[0xFB] = 0
    for v, side in ((0x46, "bvs"), (0x86, "bmi")):
        m[lab["song"]] = v
        assert lab["arm"] in recorded(m, [(lab["play"], 0)]).succ[lab[side]]


#: ghouls' ``$6381``: an immediate whose operand only the code behind its own branch patches.
ONESHOT = """
play:   LDX #$00
br:     BEQ out
        INC play+1
out:    RTS
"""

BUMPED = """
play:   LDA $10
        BNE bump
ldx:    LDX #$00
br:     BEQ out
bump:   INC ldx+1
out:    RTS
"""


def test_an_unrun_store_only_its_own_side_reaches_writes_nothing_for_it():
    """The only store to an immediate sits on the side its value rules out: the side is taken
    only after the store, so the store cannot make it taken. The same store reached by another
    unrun side may write it, and the side is not proven."""
    for src, proven in ((ONESHOT, True), (BUMPED, False)):
        img, lab = assemble(src)
        P = recorded(img, [(lab["play"], 0)])
        edges = {(p, q) for p, qs in P.succ.items() for q in qs}
        got = F.unreachable(img, set(P.insn), edges, [lab["play"]], fixed=())
        assert ((lab["br"], lab["br"] + 2) in got) == proven


def test_a_code_byte_patched_or_varied_by_init_is_variable():
    """An immediate's operand byte is variable where the runs fetched it patched, or where the
    start states differ on it: neither proves the side. A code byte every state holds alike and
    nothing writes proves it."""
    plain, lab2 = assemble(ONESHOT.replace("        INC play+1\n", "        NOP\n"))
    side = (lab2["br"], lab2["br"] + 2)
    P = recorded(plain, [(lab2["play"], 0)])
    edges = {(p, q) for p, qs in P.succ.items() for q in qs}
    args = (plain, set(P.insn), edges, [lab2["play"]])
    assert side in F.unreachable(*args, fixed=())
    assert side not in F.unreachable(*args, fetches={lab2["play"] + 1: (0,)}, fixed=())
    other = bytearray(plain)
    other[lab2["play"] + 1] = 1
    assert side not in F.unreachable(*args, states=[other], fixed=())
    assert side in F.unreachable(*args, states=[bytearray(plain)], fixed=())


def test_a_stored_byte_init_varies_starts_as_any_value():
    """A stored byte whose start value differs between the states starts as any value; one
    every state starts alike starts as its value."""
    (img,), lab, executed, edges, stored = _facts(MASKED)
    args = (img, executed, edges, [lab["play"]])
    other = bytearray(img)
    other[0xFC] = 0x80
    held = F.stored_bits(*args, stored=stored, states=[other], fixed=())
    assert held[0xFC] == ByteSet.top
    held = F.stored_bits(*args, stored=stored, states=[bytearray(img)], fixed=())
    assert held[0xFC] == ByteSet.of([v < 0x40 for v in range(256)]) | 1 << img[0xFC]


#: A dispatch: a command byte indexes split tables of handler addresses, stored into a
#: ``JMP``'s operand; the runs only ever take command 0.
DISPATCH = """
play:   LDX $FB
        LDA lo,X
        STA jmp+1
        LDA hi,X
        STA jmp+2
jmp:    JMP h0
h0:     RTS
h1:     INC $FE
        RTS
lo:     .byte <h0,<h1
hi:     .byte $10,$10
"""


def _dispatch():
    images, lab, executed, edges, _ = _facts(DISPATCH, (0,))
    assert lab["h0"] >> 8 == lab["h1"] >> 8 == 0x10
    fetches = {lab["jmp"] + 1: (lab["h0"] & 0xFF,), lab["jmp"] + 2: (lab["h0"] >> 8,)}
    return images[0], lab, executed, edges, fetches


def test_a_patched_jump_s_given_targets_are_frontier_sides_never_unreachable():
    """A ``JMP`` whose operand the runs patch has a taken side per given target no run took;
    none is unreachable, and a jump whose operand no run patches takes none."""
    img, lab, executed, edges, fetches = _dispatch()
    targets = {lab["jmp"]: [lab["h0"], lab["h1"]]}
    got = F.frontier(img, executed, edges, fetches, targets)
    assert [(f.branch, f.target, f.taken) for f in got] == [(lab["jmp"], lab["h1"], True)]
    assert got[0].unrun == (lab["h1"], lab["h1"] + 2)
    assert not F.frontier(img, executed, edges, fetches)
    assert not F.frontier(img, executed, edges, None, targets)
    stored = {lab["jmp"] + 1, lab["jmp"] + 2}
    args = {"stored": stored, "fetches": fetches, "fixed": (), "targets": targets}
    assert not F.unreachable(img, executed, edges, [lab["play"]], **args)


def test_need_of_a_patched_jump_relates_its_operand_bytes_loads():
    """A patched ``JMP``'s side needs its operand bytes to hold the target's: the two table
    loads storing them are related value roots, the command byte their index."""
    img, lab, executed, edges, fetches = _dispatch()
    side = F.Frontier(lab["jmp"], lab["h1"], True, ())
    got = F.need(img, executed, edges, side, fetches=fetches)
    assert got.conditions == (
        (lab["jmp"], lab["jmp"] + 1, lab["h1"] & 0xFF),
        (lab["jmp"], lab["jmp"] + 2, lab["h1"] >> 8),
    )
    kinds = [(r.kind, r.at, "value" in r.uses) for r in got.roots]
    assert kinds[:2] == [("load", lab["lo"], True), ("load", lab["hi"], True)]
    assert ("cell", 0xFB, False) in kinds
    assert got.relation[(lab["h1"] >> 8,)] == ((0xFF, lab["h1"] & 0xFF),)


#: A branch whose offset a table patches: offset 0 reaches its fall-through taken too.
OFFSETS = """
play:   LDX $FB
        LDA offs,X
        STA br+1
        CLC
br:     BCC br+2
        RTS
        RTS
arm:    INC $FE
        RTS
offs:   .byte 2,0
"""


def test_a_patched_branch_s_given_targets_and_an_offset_of_zero():
    """Given targets of a branch whose offset the runs patch are taken sides; one that is its
    fall-through, which the carry cleared never takes untaken, is taken either way and so not
    unreachable; its need is the offset of zero, or the carry set."""
    images, lab, executed, edges, _ = _facts(OFFSETS, (0,))
    img, br = images[0], lab["br"]
    fetches = {br + 1: (2,)}
    targets = {br: [br + 2, lab["arm"]]}
    got = {f.target: f for f in F.frontier(img, executed, edges, fetches, targets)}
    assert set(got) == {br + 2} and got[br + 2].taken is None
    stored = {br + 1}
    args = {"stored": stored, "fetches": fetches, "fixed": ()}
    assert (br, br + 2) in F.unreachable(img, executed, edges, [lab["play"]], **args)
    assert not F.unreachable(img, executed, edges, [lab["play"]], **args, targets=targets)
    need = F.need(img, executed, edges, got[br + 2], fetches=fetches)
    assert need.conditions == ((br, "C", 1), (br, "C", 0), (br, br + 1, 0))
    assert [(r.kind, r.at) for r in need.roots][:1] == [("load", lab["offs"])]
    assert need.cubes == ((0xFF, 0),)
    taken = F.need(img, executed, edges, F.Frontier(br, lab["arm"] + 2, True, ()), fetches=fetches)
    assert taken.cubes == ((0xFF, lab["arm"] + 2 - br - 2),)


def test_random_chains_against_dense_grid():
    rng = np.random.default_rng(32)
    x, y = np.indices((256, 256), dtype=np.uint8, sparse=True)
    binary = {0x05: np.bitwise_or, 0x25: np.bitwise_and, 0x45: np.bitwise_xor}
    for _ in range(64):
        code = [0xA5, 0xFB]
        acc = x
        for j in range(6):
            op = int(rng.choice(list(binary)))
            if j == 2 or rng.integers(2):
                code.extend((op, 0xFC))
                acc = binary[op](acc, y)
            else:
                value = int(rng.integers(256))
                code.extend((op + 4, value))
                acc = binary[op](acc, value)
        branch = len(code)
        pcs = list(range(0, branch + 1, 2))
        image = bytes([*code, 0xD0, 2]) + bytes(256)
        got = F.need(image, pcs, zip(pcs, pcs[1:]), (branch, branch + 4))
        dense = acc != 0
        expected = tuple(
            sum(
                bit
                for bit in (1 << i for i in range(8))
                if np.any(dense != np.take(dense, np.arange(256) ^ bit, axis=k))
            )
            for k in range(2)
        )
        assert got.mask == expected, code
        rel = got.relation
        assert np.array_equal(rel._sat[np.ix_(*rel._indices)], dense), code
        key = int(rng.integers(256))
        assert rel[(key,)] == F.cover(dense[:, key]), code


def test_sparse_bits_across_three_roots():
    image = bytes.fromhex("a5 fb 05 fc 45 fd 29 81 d0 02") + bytes(256)
    pcs = [0, 2, 4, 6, 8]
    got = F.need(image, pcs, zip(pcs, pcs[1:]), (8, 12))
    assert got.mask == (129, 129, 129)
    assert got.relation._sat.shape == (4, 4, 4)
    assert len(got.relation) == 65536
    assert got.relation[(126, 254)] == ((1, 1), (128, 0))


def test_wide_relation_row():
    src = """
play:   LDA $FB
        EOR $FC
        EOR $FD
        EOR $FE
        EOR $FF
br:     BEQ arm
        NOP
arm:    RTS
"""
    got, _ = _need(src, ("br", "arm"), (0, 0, 0, 0, 0), rows=True)
    assert got.relation[11, 17, 89, 3] == ((255, 11 ^ 17 ^ 89 ^ 3),)


@pytest.mark.parametrize("op,expected", [("CLC", ()), ("SEC", ((0, 0),))])
def test_zero_input_flag(op, expected):
    src = f"""
play:   {op}
br:     BCS arm
        NOP
arm:    RTS
"""
    got, _ = _need(src, ("br", "arm"), (0,))
    assert got.roots == () and got.cubes == expected
