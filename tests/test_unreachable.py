"""Unreachable branch sides by the code alone, the static form over decoded code, and the
straight-line replay and successor primitives a disassembler drives
(:mod:`cloudchaymber.frontier`, :mod:`cloudchaymber.flow.graph`, :mod:`cloudchaymber.vsa`)."""

import numpy as np
import pytest
from asm import assemble

from cloudchaymber import frontier as F
from cloudchaymber import ranges
from cloudchaymber.flow import graph as F_graph
from cloudchaymber.flow.graph import store_bytes, successors
from cloudchaymber.vsa import FALLTHRU, TAKEN, TOP8, bits
from cloudchaymber.vsa.resolve import View, replay, unknown


def _decode(img, entries):
    """Every instruction start the static flow reaches from ``entries``, calls followed."""
    m = np.frombuffer(bytes(img), np.uint8)
    seen, todo = set(), list(entries)
    while todo:
        pc = todo.pop()
        if pc in seen:
            continue
        seen.add(pc)
        succ, _, callee = successors(m, pc)
        todo += [t for _, t in succ] + ([callee] if callee is not None else [])
    return seen


def _static(src, entry="play", **kw):
    img, lab = assemble(src)
    starts = _decode(img, [lab[entry]])
    return F.unreachable_static(img, starts, [lab[entry]], **kw), lab


def _sides(got):
    return set(got)


def test_a_flag_instructions_fix_proves_the_other_side():
    """``CLC; BCC``, ``LDA #0; BNE`` and ``SEC; BCS`` take one side only."""
    got, lab = _static("""
play:   CLC
b1:     BCC t1
        RTS
t1:     LDA #$00
b2:     BNE never
        SEC
b3:     BCS t3
never:  RTS
t3:     RTS
""")
    assert got == {
        (lab["b1"], lab["b1"] + 2): f"C is 0 before ${lab['b1']:04X}",
        (lab["b2"], lab["never"]): f"Z is 1 before ${lab['b2']:04X}",
        (lab["b3"], lab["b3"] + 2): f"C is 1 before ${lab['b3']:04X}",
    }


def test_a_proof_ends_once_every_side_asked_is_refuted(monkeypatch):
    """The analysis of a group stops once each side asked has its flag's value possible at
    its branch, with the proof the whole fixpoint gives: none; a provable side runs it to the
    fixpoint."""
    src = """
play:   LDX #$00
loop:   INX
b1:     BNE loop
        LDA $02
        CLC
        ADC #$01
        STA $02
b2:     BCC done
        INC $03
done:   JMP loop
"""
    steps = []
    analyse = F.analyse

    def counted(code, orphans=True, stop=None):
        got = ranges.solved(code, orphans, stop)
        steps.append(sum(got.stats.values()))
        return got.IN

    monkeypatch.setattr(F, "analyse", counted)
    got, _ = _static(src)
    assert not got
    monkeypatch.setattr(F, "_refuted", lambda asked: (frozenset(), lambda n, s: False))
    whole, _ = _static(src)
    assert whole == got and steps[0] < steps[1]
    monkeypatch.setattr(F, "analyse", analyse)


def test_refuted_watches_each_branch_until_its_sides_values_are_possible():
    """``_refuted`` watches the branches of the sides asked; each state joined there clears
    the sides whose flag value it allows, and the condition holds once none is left."""
    asked = {(0x10, 0x20): ("Z", 1), (0x10, 0x12): ("Z", 0), (0x30, 0x40): ("C", 0)}
    nodes, until = F._refuted(asked)  # pylint: disable=protected-access

    class S:  # pylint: disable=too-few-public-methods
        def __init__(self, flags):
            self.flags = flags

    assert nodes == {0x10, 0x30}
    z = F._FLAGS.index("Z")  # pylint: disable=protected-access
    c = F._FLAGS.index("C")  # pylint: disable=protected-access
    one = [0, 0, 0, 0]
    one[z] = 0b10
    assert not until(0x10, S(tuple(one)))
    both = [0, 0, 0, 0]
    both[z] = 0b11
    assert not until(0x10, S(tuple(both)))
    zero = [0, 0, 0, 0]
    zero[c] = 0b01
    assert until(0x30, S(tuple(zero)))


def test_a_guard_on_every_path_and_a_join_that_loses_it():
    """A value every path to the branch fixes decides it; where one path leaves it open, the
    side stays."""
    src = """
play:   LDA $10
        BEQ a
        LDX #$01
        JMP join
a:      LDX #{x}
join:   CPX #$00
test:   BEQ never
        RTS
never:  RTS
"""
    got, lab = _static(src.format(x="$02"))
    assert _sides(got) == {(lab["test"], lab["never"])}
    got, lab = _static(src.format(x="$00"))
    assert not got


def test_a_value_from_data_or_the_io_window_proves_nothing():
    """Loads of bytes the code does not fix, the I/O window's always, hold any value."""
    got, _ = _static(
        """
play:   LDA $D012
        STA $D012
        LDA $D012
        BEQ x
        LDA $1234,X
        BEQ x
x:      RTS
""",
        volatile=((0xD000, 0xE000),),
    )
    assert not got


def test_a_stored_value_is_read_back_until_overwritten():
    """A byte the code stored reads back the stored values; ``INC`` steps them."""
    got, lab = _static("""
play:   LDA #$03
        STA $10
        INC $10
        LDA $10
        CMP #$04
t1:     BNE never
        DEC $10
t2:     BEQ never
        RTS
never:  RTS
""")
    assert _sides(got) == {(lab["t1"], lab["never"]), (lab["t2"], lab["never"])}


def test_a_loop_counter_ends_with_its_exit_value():
    """A counted loop's analysis ends; its exit test fixes the counter after it."""
    got, lab = _static("""
play:   LDY #$00
loop:   INY
        CPY #$03
        BNE loop
        CPY #$03
t:      BNE never
        RTS
never:  RTS
""")
    assert _sides(got) == {(lab["t"], lab["never"])}


def test_unknown_and_patched_code_proves_nothing_past_it():
    """An opcode the code stores is any instruction; the sides after it are open."""
    img, lab = assemble("""
play:   LDA #$00
op:     NOP
        BEQ never
        RTS
never:  RTS
""")
    starts = _decode(img, [lab["play"]])
    written = np.zeros(0x10000, bool)
    written[lab["op"]] = True
    assert not F.unreachable_static(img, starts, [lab["play"]], written=written)
    got = F.unreachable_static(
        img, starts, [lab["play"]], written=written, fetches={lab["op"]: (0xEA,)}
    )
    assert set(got) == {(lab["op"] + 1, lab["op"] + 3)}


def test_static_form_takes_the_decoded_stores_and_edges():
    """The static form's stored set is the decoded stores' bytes and ``written``: an operand
    a decoded store writes holds what it stored, data any value; ``edges`` excludes the sides
    the runs took."""
    src = """
play:   LDA {value}
        STA op+1
op:     LDX #$05
        CPX #$05
t:      BNE never
        RTS
never:  RTS
"""
    got, lab = _static(src.format(value="#$00"))
    assert set(got) == {(lab["t"], lab["t"] + 2)}
    got, lab = _static(src.format(value="$10"))
    assert not got
    img, lab = assemble(src.format(value="$10"))
    starts = _decode(img, [lab["op"]])
    assert set(F.unreachable_static(img, starts, [lab["op"]])) == {(lab["t"], lab["never"])}
    edges = {(lab["t"], lab["never"])}
    assert not F.unreachable_static(img, starts, [lab["op"]], edges=edges)
    written = np.zeros(0x10000, bool)
    written[lab["op"] + 1] = True
    assert not F.unreachable_static(img, starts, [lab["op"]], written=written)


def test_store_bytes_spans_and_forms():
    """Absolute and zero-page stores write their byte, indexed ones the 256 from the base
    (wrapping in the zero page), read-modify-writes too; a fetched opcode form counts."""
    img, lab = assemble("""
play:   STA $1234
        STX $F0,Y
        INC $20
        STA ($30),Y
        LDA $40
op:     NOP
""")
    starts = np.zeros(0x10000, bool)
    starts[sorted(_decode(img, [lab["play"]]))] = True
    got = store_bytes(img, starts)
    assert got[0x1234] and got[0x20] and got[0xF0] and got[0xEF] and not got[0x100]
    assert got.sum() == 1 + 0x100 and not got[0x1235]
    m = bytes(img)
    got = store_bytes(m, starts, fetches={lab["op"]: (0x8D,)})
    assert got[m[lab["op"] + 1] | m[lab["op"] + 2] << 8]


def test_successors_decode_a_given_opcode_form():
    """``op`` decodes the instruction as another opcode over the same operand bytes."""
    img, lab = assemble("""
play:   NOP
        .byte $05
        RTS
""")
    m = np.frombuffer(bytes(img), np.uint8)
    assert successors(m, lab["play"])[0] == [(1, lab["play"] + 1)]
    succ, target, _ = successors(m, lab["play"], op=0xD0)
    assert succ == [(FALLTHRU, lab["play"] + 2), (TAKEN, lab["play"] + 7)] and target
    assert not successors(m, lab["play"], op=0x60)[0]


def test_replay_runs_a_straight_line_and_forgets_across_a_break():
    """A replay keeps registers and stores along consecutive starts; a start no successor
    reaches restarts from nothing known."""
    img, lab = assemble("""
play:   LDA #$12
        STA $0314
        LDX #$34
        STX $0315
        JMP other
other:  LDA #$01
far:    STA $10
""")
    m = np.frombuffer(bytes(img), np.uint8)
    const = np.ones(0x10000, bool)
    path = [lab["play"] + k for k in (0, 2, 5, 7, 10)]
    regs, view = replay(m, const, path)
    assert view.ov == {0x314: 1 << 0x12, 0x315: 1 << 0x34} and regs[1] == 1 << 0x34
    regs, view = replay(m, const, path + [lab["far"]])
    assert view.ov == {0x10: TOP8} and regs == unknown()
    assert isinstance(view, View)
    pair = View(const, m, {}).load(0x3 << lab["play"])
    assert bits(pair).tolist() == [0x12, 0xA9]


@pytest.mark.parametrize("name", ["infeasible"])
def test_the_old_name_is_gone(name):
    """``unreachable`` is the one name of the proof."""
    assert not hasattr(F, name)


class _Facts:  # pylint: disable=too-few-public-methods
    def __init__(self, bases):
        self.bases = bases


class _Loop:  # pylint: disable=too-few-public-methods
    """A program of ``LDX #0 / LDA $2000,X / INX / CPX #4 / BNE`` (``init`` the X loader's
    opcode and mode) with its reaching definitions."""

    def __init__(self, init=(0xA2, "imm")):
        def form(op, mode, defs):
            return [{"op": op, "mode": mode, "defs": defs}]

        self.insn = {
            0x1000: form(*init, {"X": (), "N": (), "Z": ()}),
            0x1002: form(0xBD, "absx", {"A": (), "N": (), "Z": ()}),
            0x1005: form(0xE8, "impl", {"X": ("X",), "N": ("X",), "Z": ("X",)}),
            0x1006: form(0xE0, "imm", {"N": ("X",), "Z": ("X",), "C": ("X",)}),
            0x1008: form(0xD0, "rel", {}),
        }
        self.defs = [(0x1000, "X"), (0x1005, "X"), (0x1006, "Z"), (0x1006, "N"), (0x1006, "C")]
        self.defs.append((0x1002, "A"))
        self.ids = {d: i for i, d in enumerate(self.defs)}
        self.f = _Facts({(0x1002, False, 0): [(0x2000, k) for k in range(4)]})
        self._reach = {
            (0x1002, "X"): [0, 1],
            (0x1005, "X"): [0, 1],
            (0x1006, "X"): [1],
            (0x1008, "Z"): [2],
            (0x1008, "N"): [3],
            (0x1008, "C"): [4],
        }

    def reach(self, pc, loc):
        """The ids of ``loc``'s definitions reaching ``pc``."""
        return self._reach.get((pc, loc), [])


def test_an_index_stepped_from_an_immediate_and_tested_is_an_induction():
    """A counter stepped round a loop from an immediate, its exit tested on it, bounds the
    index: the access keeps the facts' index range; loaded from memory, it does not."""
    assert F_graph.inductions(_Loop()) == {(0x1002, False): (0, 3)}
    assert not F_graph.inductions(_Loop((0xA6, "zp")))


def test_copies_pair_sites_at_one_place_of_identical_runs():
    """Sites at one place of straight runs of the same opcodes (at least ``COPY``) and one
    store kind are copies of each other; a shorter run or another place pairs nothing."""
    run = "LDA $10\n        STA $2000,X\n        INX\n        STA $2100,X\n        RTS\n"
    img, lab = assemble(f"a:      {run}b:      {run}c:      LDA $10\n        RTS\n")
    m = bytes(img)
    starts = _decode(img, [lab["a"], lab["b"], lab["c"]])
    graph = F_graph.Graph.of_lift(m, starts, set(range(0x10000)), {}, {}, [], [lab["a"]])[0]
    a, b = (lab["a"] + 2, True), (lab["b"] + 2, True)
    keys = [a, b, (lab["a"] + 6, True), (lab["c"], False)]
    got = F_graph.copies(graph, m, keys)
    assert got[a] == got[b] == [a, b] and (lab["c"], False) not in got
    assert (lab["a"] + 6, True) not in got
    assert not F_graph.copies(graph, m, keys, size=6)


def _voices(sid):
    """Three per-voice copies chained by falling through, each counting its own patched
    operand (``LDA #``) down in a two-instruction run and reloading it, its register at
    ``sid[k]``; the last copy ends the routine."""
    src = "play:   LDX #0\n"
    for k, reg in enumerate(sid):
        src += (
            f"v{k}:     LDA #$FF\n        BMI s{k}\n        DEC v{k}+1\n        BPL n{k}\n"
            f"s{k}:     LDA ${reg:04X}\n        STA ${0x2000 + reg - sid[0]:04X}\n"
            f"n{k}:     LDA #$0F\n        STA v{k}+1\n"
        )
    img, lab = assemble(src + "        RTS\n")
    m = bytes(img)
    patched = {lab[f"v{k}"] + 1 for k in range(len(sid))}
    starts = _decode(img, [lab["play"]])
    constant = set(range(0x10000)) - patched
    graph = F_graph.Graph.of_lift(m, starts, constant, {}, {}, [], [lab["play"]])[0]
    return graph, m, lab


def test_copies_pair_sites_of_per_voice_code_by_its_shape():
    """Per-voice copies of a routine pair the sites at one place of them, through runs too
    short to pair alone, each copy's own patched operand one field; an address operand not
    affine in the copy index leaves its sites out, two copies alone being no family."""
    graph, m, lab = _voices((0xD400, 0xD407, 0xD40E))
    dec = [(lab[f"v{k}"] + 4, s) for k in range(3) for s in (False, True)]
    sta = [(lab[f"s{k}"] + 3, True) for k in range(3)]
    got = F_graph.copies(graph, m, dec + sta)
    assert got[dec[0]] == dec[0::2] and got[dec[1]] == dec[1::2]
    assert got[sta[0]] == sta
    assert not F_graph.copies(graph, m, dec, size=40)
    graph, m, lab = _voices((0xD400, 0xD407, 0xD409))
    sta = [(lab[f"s{k}"] + 3, True) for k in range(3)]
    dec = [(lab[f"v{k}"] + 4, False) for k in range(3)]
    got = F_graph.copies(graph, m, sta + dec)
    assert got[dec[0]] == dec and not set(sta) & set(got)


def _ran(graph, ran):
    """``graph`` cut to the instructions ``ran`` and the edges between them, as certified runs
    give it (:meth:`.Graph.of_facts`)."""
    succ = {pc: [q for q in graph.succ.get(pc, ()) if q in ran] for pc in ran}
    forms = {pc: graph.forms[pc] for pc in ran}
    return F_graph.Graph(sorted(ran), succ, graph.entries, forms)


def _chained(flags):
    """Copies chained by ``JMP``, each testing its own immediate (``flags[k]``, the patched
    ``s{k}``) and adding to a patched operand on one side, then stepping its own patched
    operand ``t{k}`` and storing it to its own SID register; the last copy returns."""
    src = "play:\n"
    for k, flag in enumerate(flags):
        nxt = f"JMP c{k + 1}" if k + 1 < len(flags) else "RTS"
        src += (
            f"c{k}:\ns{k}:     LDA #${flag:02X}\n        AND #$04\n        BEQ m{k}\n"
            f"u{k}:     LDA #$10\n        CLC\n        ADC #$07\n        STA u{k}+1\n"
            f"m{k}:\nt{k}:     LDA #$20\n        CLC\n        ADC #$12\n        STA t{k}+1\n"
            f"        STA ${0xD400 + 7 * k:04X}\n        {nxt}\n"
        )
    img, lab = assemble(src)
    n = len(flags)
    patched = {lab[f"{x}{k}"] + 1 for x in "sut" for k in range(n)}
    starts = _decode(img, [lab["play"]])
    graph = F_graph.Graph.of_lift(
        bytes(img), starts, set(range(0x10000)) - patched, {}, {}, [], [lab["play"]]
    )[0]
    skip = {
        q for k, flag in enumerate(flags) if not flag & 4 for q in range(lab[f"u{k}"], lab[f"m{k}"])
    }
    return _ran(graph, starts - skip), bytes(img), lab


def test_copies_pair_copies_entered_by_jumps_whose_runs_take_other_sides():
    """Copies entered by ``JMP``, whose certified runs take other sides of a branch on a
    per-copy immediate, pair the stores of their own patched operands past it over the code
    of the sides no run takes; a store only one copy runs pairs nothing."""
    graph, m, lab = _chained((0x22, 0x34, 0xC0))
    sta = [(lab[f"t{k}"] + 5, True) for k in range(3)]
    one = (lab["u1"] + 5, True)
    got = F_graph.copies(graph, m, sta + [one])
    assert got[sta[0]] == sta and one not in got


def _voices_with_extra(extra):
    """Per-voice copies chained by ``JMP``, voice ``k`` testing its own byte with a
    ``CMP #k`` only where ``extra[k]``; each dispatches through its own vector to one of two
    handlers past every copy that patch its operand ``v{k}`` (copies of unequal size, so the
    stores' addresses are no line in the voice) and jump back."""
    src = "play:\n"
    for k, cmp in enumerate(extra):
        src += f"v{k}:     LDA #$01\n        STA ${0xD400 + 7 * k:04X}\n        LDA $30\n"
        src += f"        CMP #${k:02X}\n" if cmp else ""
        src += f"        BNE n{k}\nj{k}:     JMP (w{k})\nn{k}:     LDA $31\n"
        src += f"        STA ${0xD401 + 7 * k:04X}\n        JMP v{k + 1}\n"
    src += f"v{len(extra)}:     RTS\n"
    for k in range(len(extra)):
        back = f"n{k}"
        src += f"a{k}:     LDA #$02\n        STA v{k}+1\n        JMP {back}\n"
        src += f"b{k}:     LDA #$03\n        STA v{k}+1\n        NOP\n        JMP {back}\n"
    src += "".join(f"w{k}:    .byte 0, 0\n" for k in range(len(extra)))
    img, lab = assemble(src)
    n = len(extra)
    jumps = {lab[f"j{k}"]: [lab[f"a{k}"], lab[f"b{k}"]] for k in range(n)}
    patched = {lab[f"v{k}"] + 1 for k in range(n)}
    starts = _decode(img, [lab["play"]]) | {
        lab[f"{x}{k}"] + d for x in "ab" for k in range(n) for d in (0, 2, 5)
    }
    starts |= {lab[f"b{k}"] + 6 for k in range(n)}
    graph = F_graph.Graph.of_lift(
        bytes(img), starts, set(range(0x10000)) - patched, jumps, {}, [], [lab["play"]]
    )[0]
    return graph, bytes(img), lab


def test_copies_pair_copies_one_lacks_an_instruction_of_and_their_handlers():
    """Copies of which one lacks an instruction the others have pair past it, and on through a
    computed jump's targets in address order into handlers that store each copy's own patched
    operand: addresses in each copy's own code though no line in the voice; copies alike in
    every address, one routine repeated, pair nothing."""
    graph, m, lab = _voices_with_extra((False, True, True))
    sta = [(lab[f"{x}{k}"] + 2, True) for x in "ab" for k in range(3)]
    after = [(lab[f"n{k}"] + 2, True) for k in range(3)]
    got = F_graph.copies(graph, m, sta + after)
    assert got[sta[0]] == sta[:3] and got[sta[3]] == sta[3:]
    assert got[after[0]] == after
    rep = "LDA $96\n        AND #$20\n        BEQ {0}\n        INY\n        LDA ($FB),Y\n{0}:  "
    src = "play:   LDY #0\n" + "".join(rep.format(f"e{k}") for k in range(3)) + "RTS\n"
    img, lab = assemble(src)
    starts = _decode(img, [lab["play"]])
    graph = F_graph.Graph.of_lift(
        bytes(img), starts, set(range(0x10000)), {}, {}, [], [lab["play"]]
    )[0]
    loads = [(lab[f"e{k}"] - 2, False) for k in range(3)]
    assert not F_graph.copies(graph, bytes(img), loads)


def test_a_callee_no_start_decodes_may_write_any_register():
    """``callee_writes`` gives a callee the graph has no forms for (code copied there at run
    time) every register; a decoded one only those it writes."""
    img, lab = assemble("""
play:   JSR $0080
        JSR sub
        RTS
sub:    LDX #$01
        RTS
""")
    m = bytes(img)
    starts = _decode(img, [lab["play"]]) - {0x80}
    graph = F_graph.Graph.of_lift(m, starts, set(range(0x10000)), {}, {}, [], [lab["play"]])[0]
    may = F_graph.callee_writes(graph)
    assert may[0x80] == {0, 1, 2} and may[lab["sub"]] == {1}


def test_copies_pair_an_immediate_one_copy_alone_patches():
    """An immediate is the instruction's data: copies of a routine whose third copy alone has
    its ``LDA #`` operand patched still pair there, its operand one field with the others'."""
    _, m, lab = _voices((0xD400, 0xD407, 0xD40E))
    starts = _decode(bytearray(m), [lab["play"]])
    constant = set(range(0x10000)) - {lab["v2"] + 1}
    graph = F_graph.Graph.of_lift(m, starts, constant, {}, {}, [], [lab["play"]])[0]
    lda = [(lab[f"v{k}"], False) for k in range(3)]
    assert F_graph.copies(graph, m, lda)[lda[0]] == lda
