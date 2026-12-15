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
