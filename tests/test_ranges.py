"""Index ranges (``cloudchaymber.ranges``): the bytes each indexed instruction's index may
hold, by the code alone (``of_lift``) and in recorded runs (a :class:`.flow.memory.Facts`
oracle), over loops, masks, values related through a shared root, stored cells, the stack, calls
and strides."""

import pickle
import sys
from pathlib import Path

import pytest

from asm import assemble
from runs import lift_args, recorded

from cloudchaymber import ranges
from cloudchaymber.flow import memory

#: Test programs, each entered at ``play``; ``cnt`` and ``tmp`` are the bytes play writes.
PROGS = {
    "loop": """
play:   LDX #0
loop:   LDA tab,X
        STA $D400
        INX
        CPX #5
        BNE loop
        RTS
tab:    .byte 1,2,3,4,5
""",
    "mask": """
play:   LDA cnt
        AND #3
        TAX
        LDA tab,X
        STA $D400
        INC cnt
        RTS
cnt:    .byte 0
tab:    .byte 1,2,3,4
""",
    "linked": """
play:   LDA cnt
        TAX
        CMP #4
        BCS out
        LDA tab,X
        STA $D400
out:    INC cnt
        RTS
cnt:    .byte 0
tab:    .byte 1,2,3,4
""",
    "cell": """
play:   LDA cnt
        AND #7
        STA tmp
        INC cnt
        LDX tmp
        LDA tab,X
        STA $D400
        RTS
cnt:    .byte 0
tmp:    .byte 0
tab:    .byte 1,2,3,4,5,6,7,8
""",
    "stack": """
play:   LDA cnt
        AND #$0F
        PHA
        INC cnt
        PLA
        TAY
        LDA tab,Y
        STA $D400
        RTS
cnt:    .byte 0
tab:    .byte 0
""",
    "call": """
play:   JSR sub
        LDA tab,X
        STA $D400
        RTS
sub:    LDA cnt
        INC cnt
        AND #$1F
        TAX
        RTS
cnt:    .byte 0
tab:    .byte 0
""",
    "down": """
play:   LDX #8
loop:   LDA tab,X
        STA $D400
        DEX
        BPL loop
        RTS
tab:    .byte 0
""",
    "stride": """
play:   LDA cnt
        AND #7
        ASL A
        ASL A
        TAX
        LDA tab,X
        STA $D400
        INC cnt
        RTS
cnt:    .byte 0
tab:    .byte 0
""",
    "unbounded": """
play:   LDX cnt
        LDA tab,X
        STA $D400
        INC cnt
        RTS
cnt:    .byte 0
tab:    .byte 0
""",
    "decimal": """
play:   SED
        LDA cnt
        AND #3
        CLC
        ADC #1
        CLD
        TAX
        LDA tab,X
        STA $D400
        INC cnt
        RTS
cnt:    .byte 0
tab:    .byte 0
""",
    "sum": """
play:   LDA cnt
        AND #3
        STA tmp
        CLC
        ADC tmp
        TAX
        LDA tab,X
        STA $D400
        INC cnt
        RTS
cnt:    .byte 0
tmp:    .byte 0
tab:    .byte 0
""",
    "patched": """
play:   LDA cnt
        AND #1
        TAX
pick:   LDA lo,X
        STA jump+1
        INC cnt
jump:   JMP one
one:    LDY #2
        LDA tab,Y
        STA $D400
        RTS
two:    LDY #3
        LDA tab,Y
        STA $D400
        RTS
cnt:    .byte 0
lo:     .byte <one,<two
tab:    .byte 0
""",
    "indy": """
play:   LDA cnt
        AND #3
        TAY
        LDA ($FB),Y
        STA $D400
        INC cnt
        RTS
cnt:    .byte 0
""",
}
#: Per program, the indexed load's range ``(lo, hi, count, stride)`` by the code alone and in
#: six recorded calls (``cnt`` counting 0..6 there).
WANT = {
    "loop": ((0, 4, 5, 1), (0, 4, 5, 1)),
    "mask": ((0, 3, 4, 1), (0, 3, 4, 1)),
    "linked": ((0, 3, 4, 1), (0, 3, 4, 1)),
    "cell": ((0, 7, 8, 1), (0, 5, 6, 1)),
    "stack": ((0, 15, 16, 1), (0, 6, 7, 1)),
    "call": ((0, 31, 32, 1), (0, 6, 7, 1)),
    "down": ((0, 8, 9, 1), (0, 8, 9, 1)),
    "stride": ((0, 28, 8, 4), (0, 24, 7, 4)),
    "unbounded": ((0, 255, 256, 1), (0, 6, 7, 1)),
    "decimal": ((1, 4, 4, 1), (1, 4, 4, 1)),
    "sum": ((0, 6, 4, 2), (0, 6, 4, 2)),
}


def _runs(P):
    return ranges.Code(P.graph.called(), memory.Facts(P))


def _ranges(name):
    img, labels = assemble(PROGS[name])
    writes = [labels[k] for k in ("cnt", "tmp") if k in labels]
    code = ranges.index_ranges(ranges.of_lift(*lift_args(img, [labels["play"]], writes)))
    runs = ranges.index_ranges(_runs(recorded(img, [(labels["play"], 0)] * 6)))
    return code, runs


def _shape(r):
    return (r.values[0], r.values[-1], len(r.values), r.stride)


@pytest.mark.parametrize("name", sorted(WANT))
def test_an_indexed_load_s_range_by_the_code_and_in_the_runs(name):
    code, runs = _ranges(name)
    [c], [r] = code.values(), runs.values()
    assert (_shape(c), _shape(r)) == WANT[name]
    assert c.bounded == (len(c.values) < 256) and set(r.values) <= set(c.values)


def test_a_range_reports_its_hull_count_stride_and_reasons():
    code, runs = _ranges("stride")
    [c], [r] = code.values(), runs.values()
    got, ran = c.json(), r.json()
    assert (ran["lo"], ran["hi"], ran["count"], ran["stride"]) == (0, 24, 7, 4)
    assert (got["lo"], got["hi"]) == (0, 28) and got["count"] == 8 and got["stride"] == 4
    assert c.why and all(isinstance(w, str) for w in c.why)


def test_a_carry_or_decimal_input_takes_no_link_of_the_byte_loaded():
    """``ADC`` of a value and its stored copy, both linked to one root: per root value the sum
    of the value with itself, the carry and decimal flags their own values, never the loaded
    byte's link."""
    code, runs = _ranges("sum")
    [c], [r] = code.values(), runs.values()
    assert c.values == r.values == (0, 2, 4, 6)


def test_an_indirect_load_has_no_index_range():
    code, runs = _ranges("indy")
    assert code == runs == {}


def test_a_patched_jump_s_targets_keep_the_values_reaching_each():
    """A ``JMP`` whose operand play stores from a table reaches each target the table holds;
    each target's indexed load takes the index it sets, by the code and in the runs."""
    img, labels = assemble(PROGS["patched"])
    jump, one, two = labels["jump"], labels["one"], labels["two"]
    args = lift_args(img, [labels["play"]], [labels["cnt"], jump + 1], {jump: [one, two]})
    code = ranges.index_ranges(ranges.of_lift(*args))
    runs = ranges.index_ranges(_runs(recorded(img, [(labels["play"], 0)] * 4)))
    want = {labels["pick"]: (0, 1), one + 2: (2,), two + 2: (3,)}
    assert {pc: r.values for pc, r in code.items()} == want
    assert {pc: r.values for pc, r in runs.items()} == want


def test_the_bench_checks_each_recorded_result(tmp_path, capsys):
    """``tools/bench_ranges.py`` reruns each recorded call from cold caches: 0 where every
    result is the recorded one, 1 where one differs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import bench_ranges  # pylint: disable=import-outside-toplevel

    img, labels = assemble(PROGS["stride"])
    code = ranges.of_lift(*lift_args(img, [labels["play"]], []))
    got = ranges.index_ranges(code)
    right, wrong = tmp_path / "right.pkl", tmp_path / "wrong.pkl"
    right.write_bytes(pickle.dumps((code, None, got)))
    wrong.write_bytes(pickle.dumps((code, None, {})))
    assert bench_ranges.main([str(right)]) == 0
    assert bench_ranges.main([str(right), str(wrong)]) == 1
    assert "DIFFERS" in capsys.readouterr().out


def _held(name, cnt):
    """A fresh :class:`ranges.Code` of program ``name`` by the code alone, its ``cnt`` byte
    holding the bytes ``cnt`` (a :class:`.flow.lattice.ByteSet`), and ``cnt``'s address."""
    img, labels = assemble(PROGS[name])
    args = lift_args(img, [labels["play"]], [labels["cnt"]])
    graph, consts = ranges.Graph.of_lift(*args)
    return ranges.Code(graph, memory.CodeOnly(consts, (), {labels["cnt"]: cnt}))


def _cold():
    ranges._MEMOS.clear()  # pylint: disable=protected-access
    ranges._GRAPHS.clear()  # pylint: disable=protected-access


@pytest.mark.parametrize("name", ["unbounded", "mask", "sum", "call"])
def test_analyses_of_one_graph_with_other_oracles_are_each_a_cold_analysis(name):
    """Codes over equal graphs share their transfers, yet each analysis is the one it makes
    from cold caches: the bytes the oracle gives a load reach the result."""
    holds = (1 << 5, 0b1111, 1 << 200 | 1, 1 << 9)
    cold = []
    for cnt in holds:
        _cold()
        cold.append(ranges.analyse(_held(name, cnt)))
    _cold()
    warm = [ranges.analyse(_held(name, cnt)) for cnt in holds]
    assert warm == cold
    ranged = [ranges.index_ranges(_held(name, c), w) for c, w in zip(holds, warm)]
    assert len({tuple(r.values for r in got.values()) for got in ranged}) > 1


def test_an_equal_code_is_analysed_without_a_transfer(monkeypatch):
    """A second analysis of an equal code (a new graph and oracle) transfers no instruction
    again; one whose oracle gives a load other bytes transfers the instructions after it."""
    _cold()
    ranges.analyse(_held("unbounded", 1 << 5), native=False)
    made = []
    applied = ranges._applied  # pylint: disable=protected-access
    monkeypatch.setattr(
        ranges, "_applied", lambda s, o, code: made.append(o.pc) or applied(s, o, code)
    )
    ranges.analyse(_held("unbounded", 1 << 5), native=False)
    assert not made
    ranges.analyse(_held("unbounded", 1 << 6), native=False)
    assert made


def test_a_pickled_code_holds_no_memo_and_analyses_alike():
    code = _held("mask", 0xFF)
    got = ranges.analyse(code, native=False)
    assert "memo" in vars(code)
    back = pickle.loads(pickle.dumps(code))
    assert "memo" not in vars(back) and "oracle" not in vars(back)
    assert ranges.analyse(back) == got
