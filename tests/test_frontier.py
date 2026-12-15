"""The code runs have not reached and the branch sides no path takes
(:mod:`cloudchaymber.frontier`)."""

from asm import assemble
from runs import recorded

from cloudchaymber import frontier as F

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
    why = F.infeasible(img, executed, edges, [lab["play"]], stored=stored)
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
    assert not F.infeasible(img, set(), set(), [lab["play"]])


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
    assert not F.infeasible(img, set(P.insn), edges, [lab["play"]], stored=stored)


def test_a_byte_never_stored_holds_the_image_s_value():
    """A loaded byte no run may store is the image's, and fixes the branch on it."""
    img, lab, executed, edges, P = _run()
    why = F.infeasible(img, executed, edges, [lab["play"]], stored=P.stored)
    assert why[(lab["play"] + 2, lab["data"] - 1)] == f"Z is 1 before ${lab['play'] + 2:04X}"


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
    why = F.infeasible(img, executed, edges, [lab["play"]], stored={lab["br"] + 1}, fetches=fetched)
    assert why == {
        (lab["br"], lab["a"]): f"Z is 1 before ${lab['br']:04X}",
        (lab["b"] + 2, lab["b"] + 4): f"Z is 0 before ${lab['b'] + 2:04X}",
    }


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
    why = F.infeasible(img, executed, edges, [lab["play"]], stored=stored)
    assert why == {side: f"Z is 1 before ${lab['br']:04X}"}
    tab = range(lab["tab"], lab["tab"] + 15)
    assert not F.infeasible(img, executed, edges, [lab["play"]], stored=stored | set(tab))


def test_only_the_code_and_the_fixed_bytes_hold_their_start_values_where_fixed_is_given():
    """With ``fixed`` the bytes outside the code and it hold any value: the table is no
    constant unless fixed, an operand byte of the code always is."""
    (img,), lab, executed, edges, stored = _facts(VOICES)
    side = (lab["br"], lab["br"] + 2)
    tab = range(lab["tab"], lab["tab"] + 15)
    args = (img, executed, edges, [lab["play"]])
    assert not F.infeasible(*args, stored=stored, fixed=())
    assert side in F.infeasible(*args, stored=stored, fixed=tab)
    src = (
        "play:   LDA op+1\n        AND #$20\nbr:     BEQ out\n        INC $FE\nout:\nop:     RTS\n"
    )
    src = src.replace("op:     RTS", "op:     LDX #$01\n        RTS")
    (img,), lab, executed, edges, stored = _facts(src)
    got = F.infeasible(img, executed, edges, [lab["play"]], stored=stored, fixed=())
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
    got = F.infeasible(images[0], executed, edges, [lab["play"]], stored=stored, states=images[1:])
    assert got == {side: f"Z is 0 before ${lab['br']:04X}"}
    images, lab, executed, edges, stored = _facts(SONGS, (0, 1), (1, 0))
    assert [(f.branch, f.target) for f in F.frontier(images[0], executed, edges)] == [side]
    assert F.infeasible(images[0], executed, edges, [lab["play"]], stored=stored)
    got = F.infeasible(images[0], executed, edges, [lab["play"]], stored=stored, states=images[1:])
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
    assert not F.infeasible(img, executed, edges, [lab["play"]], stored=stored)
    held = {0xFC: sum(1 << v for v in range(0x40))}
    got = F.infeasible(img, executed, edges, [lab["play"]], stored=stored, held=held)
    assert got == {side: f"V is 0 before ${lab['br']:04X}"}


def test_unstored_is_each_state_s_values_outside_the_stored_stack_and_volatile():
    """:func:`unstored` holds a byte's one value, or each state's, and none of the stored
    bytes, the stack page or the volatile ranges."""
    a, b = bytearray(0x10000), bytearray(0x10000)
    a[0x10], b[0x10], a[0x20], b[0x20] = 1, 2, 3, 3
    got = F.unstored(a, [b], {0x30}, [(0xD000, 0xD400)])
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
    assert not F.infeasible(*args, stored=P.stored)
    got = F.infeasible(*args, stored=P.stored, reads=reads)
    assert got == {(lab["br"], lab["br"] + 2): f"Z is 1 before ${lab['br']:04X}"}
    assert not F.infeasible(*args, stored=P.stored | {lab["tab"]}, reads=reads)
