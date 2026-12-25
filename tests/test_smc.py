"""Static self-modification and computed-transfer targets by value sets
(:mod:`cloudchaymber.vsa.smc`, :mod:`cloudchaymber.vsa.resolve`)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from asm import assemble

from cloudchaymber.flow.graph import LEN, successors
from cloudchaymber.vsa import FALLTHRU, TAKEN, TOP8, bits, from_values
from cloudchaymber.vsa import resolve, smc as engines
from cloudchaymber.vsa.resolve import Tables, View, split_table
from cloudchaymber.vsa.smc import RETURN, Patch, Writer, analyze, patches

ORG = 0x0800
ENGINES = {"native": engines._Native, "reference": engines._Analysis}


@pytest.fixture(autouse=True, params=ENGINES)
def _engine(request, monkeypatch):
    """Every test holds for the native fixpoint and for its reference."""
    monkeypatch.setattr(engines, "_ENGINES", (ENGINES[request.param],))


def _image(lines, org=ORG, **pokes):
    """``(mem, labels)``: ``lines`` assembled at ``org`` into a ``uint8`` address space, each
    ``_XXXX=v`` of ``pokes`` set."""
    img, labels = assemble("\n".join(lines), org)
    mem = np.frombuffer(bytes(img), np.uint8).copy()
    for k, v in pokes.items():
        mem[int(k[1:], 16)] = v
    return mem, labels


def test_jmp_operand_toggle():
    mem, _ = _image(
        [
            "CMP #$00",
            "BEQ $080B",
            "LDA #$20",
            "STA $0811",
            "BNE $0810",
            "LDA #$28",
            "STA $0811",
            "JMP $0830",
        ]
    )
    mem[0x0820] = mem[0x0828] = 0x60
    smc = analyze(mem, [ORG])
    assert {b for a, b in smc.edges if a == 0x0810} == {0x0820, 0x0828}
    cell = smc.cells[0x0811]
    assert cell.writers == {0x0806: True, 0x080D: True} and not cell.data_dependent
    assert cell.classes == {"ctrl"} and cell.values == {0x30, 0x20, 0x28}
    assert cell.insns == {(0x0810, 0x4C)} and 0x0812 not in smc.cells
    assert smc.writers[0x0806] == Writer(frozenset({0x0811}), frozenset({0x20}))
    assert smc.branches[0x0802] == TAKEN | FALLTHRU and smc.branches[0x0809] == TAKEN
    assert not smc.unresolved_transfers and not smc.unresolved_stores


def test_bit_jmp_opcode_toggle():
    mem, _ = _image(
        [
            "AND #$01",
            "BEQ $080B",
            "LDA #$4C",
            "STA $0810",
            "BNE $0810",
            "LDA #$2C",
            "STA $0810",
            "JMP $0811",
            "RTS",
        ]
    )
    smc = analyze(mem, [ORG])
    assert smc.starts[0x0810] == {0x2C, 0x4C} and smc.starts[0x0811] == {0x11}
    cell = smc.cells[0x0810]
    assert cell.classes == {"var"} and cell.values == {0x2C, 0x4C}
    assert cell.writers == {0x0806: True, 0x080D: True} and not cell.data_dependent
    assert {(0x0810, 0x0813), (0x0810, 0x0811), (0x0811, 0x0813), (0x0813, RETURN)} <= smc.edges
    assert not smc.unresolved_opcodes


def test_inc_immediate_counter():
    mem, _ = _image(["INC $0804", "LDA #$00", "RTS"])
    smc = analyze(mem, [ORG])
    cell = smc.cells[0x0804]
    assert cell.classes == {"imm"} and cell.values == set(range(256)) and cell.data_dependent
    assert cell.writers == {ORG: True}
    assert smc.regs[0x0805]["a"] == set(range(256))
    assert smc.regs[0x0805]["z"] == {0, 1}


def test_data_dependent_code_not_followed():
    mem, _ = _image(["STA $0807", "STA $0808", "JMP $0900"])
    smc = analyze(mem, [ORG])
    assert smc.unresolved_transfers[0x0806] == set(range(0x10000))
    assert not any(a == 0x0806 for a, _ in smc.edges)
    mem, _ = _image(["STA $0803", "NOP"])
    smc = analyze(mem, [ORG])
    assert smc.unresolved_opcodes[0x0803] == set(range(256))
    assert 0x0804 not in smc.starts and smc.cells[0x0803].data_dependent


def test_indexed_load_reads_overlay():
    mem, _ = _image(["LDA #$07", "STA $0901", "LDY $0900,X", "RTS"])
    mem[0x0902] = 9
    smc = analyze(mem, {ORG: {"x": {0, 1, 2}}}, progress=True)
    assert smc.regs[0x0808]["y"] == {0, 7, 9}


def test_unknown_pointer_store_unresolved():
    mem, _ = _image(["STA $FB", "STX $FC", "STA ($FB),Y", "RTS"])
    smc = analyze(mem, [ORG])
    assert smc.unresolved_stores == [0x0804]
    assert 0x0804 not in smc.writers and not smc.cells
    mem, _ = _image(["STA $FB", "STX $FC", "JMP ($00FB)"])
    smc = analyze(mem, [ORG])
    assert smc.unresolved_transfers[0x0804] == set(range(0x10000))


def test_singleton_flag_branch():
    mem, _ = _image(["CLC", "BCC $0805", "SEC", "BCC $0805", "RTS"])
    smc = analyze(mem, {ORG: {"a": {1}, "x": {2}, "y": {3}}})
    assert smc.branches == {0x0801: TAKEN}
    assert 0x0803 not in smc.starts and (0x0801, 0x0805) in smc.edges
    mem, _ = _image(["SEC", "BCC $0805", "NOP", "NOP", "RTS"])
    assert analyze(mem, [ORG]).branches == {0x0801: FALLTHRU}


def test_brk_rti_and_indirect():
    mem, _ = _image(["BRK", "NOP", "JMP ($0900)"], _FFFE=0x00, _FFFF=0x0A)
    mem[0x0A00] = 0x40
    mem[0x0900:0x0902] = [0x10, 0x08]
    mem[0x0810] = 0x60
    smc = analyze(mem, [ORG])
    assert {(ORG, 0x0A00), (0x0A00, 0x0802), (0x0802, 0x0810), (0x0810, RETURN)} <= smc.edges
    assert smc.writers[ORG].targets == {0x01FD, 0x01FC, 0x01FB}
    irq, _ = _image(["INC $10", "RTI"])
    smc = analyze(irq, {ORG: {"irq": True}})
    assert (0x0802, RETURN) in smc.edges and smc.regs[ORG]["i"] == {1}


def test_return_dispatch_unresolved_and_seeded():
    """A dispatch through pushed bytes is unresolved; an executed address the runs give is
    entered in an unknown context, and a transfer they took with its source's state."""
    mem, _ = _image(["LDA #$08", "PHA", "LDA #$0F", "PHA", "RTS", "JSR $0820", "RTS"])
    mem[0x0810] = 0x60
    mem[0x0820:0x0823] = [0x48, 0x68, 0x60]
    smc = analyze(mem, [ORG, 0x0807])
    assert smc.unresolved_transfers == {0x0806: {0x0810}}
    assert 0x0810 not in smc.starts
    assert {(0x0822, 0x080A), (0x080A, RETURN)} <= smc.edges
    executed = np.zeros(0x10000, bool)
    executed[0x0810] = True
    smc = analyze(mem, [ORG], executed=executed)
    assert 0x0810 in smc.starts and 0x0810 in smc.unresolved_transfers
    assert smc.regs[0x0810]["a"] == set(range(256)) and len(smc.regs[0x0810]["sp"]) == 256
    smc = analyze(mem, [ORG], edges={(0x0806, 0x0810)}, executed=executed)
    assert smc.regs[0x0810]["a"] == {0x0F} and smc.regs[0x0810]["sp"] == {0xFD}
    assert (0x0810, RETURN) in smc.edges and smc.unresolved_transfers == {0x0806: {0x0810}}


def test_observed_transfers_iterate():
    push = ["LDA #$08", "PHA", "LDA #$%02X", "PHA", "RTS"]
    mem, _ = _image(["LDX #$02"] + [st.replace("%02X", "0F") for st in push])
    second, _ = _image(["INX"] + [st.replace("%02X", "1F") for st in push], org=0x0810)
    third, _ = _image(["STA $0900,X", "RTS"], org=0x0820)
    mem |= second | third
    smc = analyze(mem, [ORG], edges={(0x0808, 0x0810), (0x0817, 0x0820)})
    assert smc.writers[0x0820].targets == {0x0903} and smc.regs[0x0820]["sp"] == {0xFD}
    assert (0x0823, RETURN) in smc.edges
    assert smc.unresolved_transfers == {0x0808: {0x0810}, 0x0817: {0x0820}}


def test_branch_refines_origin_register():
    mem, _ = _image(["LDX #$00", "INX", "CPX #$03", "BNE $0802", "LDY #$02", "DEY", "BPL $0809"])
    mem[0x080C] = 0x60
    smc = analyze(mem, [ORG])
    assert smc.regs[0x0802]["x"] == {0, 1, 2} and smc.regs[0x0807]["x"] == {3}
    assert smc.regs[0x0809]["y"] == {0, 1, 2} and smc.regs[0x080C]["y"] == {0xFF}
    mem, _ = _image(["LDX #$00", "INX", "CPX #$03", "STA $10", "BNE $0802", "RTS"])
    assert analyze(mem, [ORG]).regs[0x0802]["x"] == {0, 1, 2}
    mem, _ = _image(["LDX #$00", "INX", "CPX #$03", "TXA", "BNE $0802", "RTS"])
    assert analyze(mem, [ORG]).regs[0x0802]["x"] == set(range(256))


def test_flag_origin_needs_scalar_operands():
    mem, _ = _image(["STA $10", "LDX #$00", "INX", "CPX $10", "BNE $0804", "RTS"])
    assert analyze(mem, [ORG]).regs[0x0804]["x"] == set(range(256))
    mem, _ = _image(["LDX #$00", "INX", "CPX $10", "BNE $0802", "RTS"], _0010=2)
    assert analyze(mem, [ORG]).regs[0x0802]["x"] == {0, 1}


def test_return_to_matching_call_site():
    mem, _ = _image(["LDX #$01", "JSR $0820", "STX $10", "LDX #$02", "JSR $0820", "STX $11", "RTS"])
    mem[0x0820] = 0x60
    smc = analyze(mem, [ORG])
    assert smc.regs[0x0805]["x"] == {1} and smc.regs[0x080C]["x"] == {2}
    assert smc.writers[0x0805].values == {1} and smc.regs[0x0820]["x"] == {1, 2}


def test_jsr_push_overwrites_stack_code():
    mem, lb = _image(["LDX #$81", "TXS", "jsr:", "JSR $0900", "JMP $0180"])
    mem[0x0900] = 0x60
    mem[0x0182:0x0185] = [0x4C, 0x85, 0x01]
    mem[0x0185:0x0188] = [0x4C, 0x85, 0x01]
    smc = analyze(mem, [ORG])
    jsr = lb["jsr"]
    assert smc.writers[jsr] == Writer(frozenset({0x0180, 0x0181}), frozenset({0x05, 0x08}))
    assert smc.starts[0x0180] == {0x05} and smc.cells[0x0180].writers == {jsr: False}


def _blocks(blocks, **pokes):
    """``(mem, labels)``: each ``{org: lines}`` block assembled at its org, ``pokes`` as
    :func:`_image`'s."""
    mem, labels = np.zeros(0x10000, np.uint8), {}
    for org, lines in blocks.items():
        got, lab = _image(lines, org)
        mem |= got
        labels.update(lab)
    for k, v in pokes.items():
        mem[int(k[1:], 16)] = v
    return mem, labels


def _install(vec, target, tail):
    """Lines storing ``target`` into the vector at ``vec``, then ``tail``."""
    lo, hi = target & 0xFF, target >> 8
    return [f"LDA #${lo:02X}", f"STA ${vec:04X}", f"LDA #${hi:02X}", f"STA ${vec + 1:04X}", *tail]


def test_a_raster_chain_of_handlers_installing_each_other():
    mem, lb = _blocks(
        {
            0x0800: ["init: SEI", *_install(0xFFFE, 0x0900, ["CLI", "loop: JMP loop"])],
            0x0900: ["h1: LDA #$00", *_install(0xFFFE, 0x0A00, ["RTI"])[1:]],
            0x0A00: ["h2: LDA #$00", *_install(0xFFFE, 0x0B00, ["RTI"])[1:]],
            0x0B00: ["h3: LDA #$00", *_install(0xFFFE, 0x0900, ["RTI"])[1:]],
        }
    )
    smc = analyze(mem, [lb["init"]])
    h = [lb["h1"], lb["h2"], lb["h3"]]
    assert smc.handlers == dict.fromkeys(h, {0xFFFE})
    assert smc.chain == {(lb["init"], 0xFFFE, h[0])} | {
        (h[i], 0xFFFE, h[(i + 1) % 3]) for i in range(3)
    }
    assert not smc.hazards and not smc.unresolved_transfers
    assert smc.regs[h[0]]["i"] == {1} and (h[0] + 10, RETURN) in smc.edges
    cell = smc.cells[0xFFFE]
    assert cell.classes == {"ctrl"} and not cell.insns and not cell.variants
    assert set(cell.writers) == {lb["init"] + 3} | {x + 2 for x in h}
    assert smc.writers[0xFFFE].targets == {0x01FE, 0x01FF, 0x0100}


@pytest.mark.parametrize(
    "pre, mid, post, torn",
    [
        (["CLI"], [], [], True),
        ([], [], [], True),
        (["SEI"], ["CLI"], [], True),
        (["SEI"], [], ["CLI"], False),
    ],
)
def test_a_vector_written_with_interrupts_enabled_between_its_bytes_is_torn(pre, mid, post, torn):
    body = ["LDA #$00", "w1: STA $FFFE", *mid, "LDA #$09", "w2: STA $FFFF"]
    mem, lb = _blocks(
        {
            0x0800: ["init: NOP", *pre, *body, *post, "loop: JMP loop"],
            0x0900: ["h: RTI"],
            0x0A00: ["old: RTI"],
        },
        _FFFF=0x0A,
    )
    smc = analyze(mem, [lb["init"]])
    assert smc.hazards == ([(lb["w1"], 0xFFFE, lb["w2"])] if torn else [])
    half = {(lb["init"], 0xFFFE, lb["old"])} if torn else set()
    assert smc.chain == {(lb["init"], 0xFFFE, lb["h"])} | half


def test_a_single_byte_update_with_interrupts_enabled():
    mem, lb = _blocks({0x0800: ["init: CLI", "LDA #$10", "w1: STA $FFFE", "loop: JMP loop"]})
    mem[0xFFFF] = 0x09
    smc = analyze(mem, [lb["init"]])
    assert smc.hazards == [(lb["w1"], 0xFFFE, None)] and smc.handlers[0x0910] == {0xFFFE}


def test_a_data_dependent_vector_is_unresolved():
    mem, lb = _blocks({0x0800: ["init: SEI", "LDA $10,X", "w1: STA $FFFE", "RTS"]}, _0011=1)
    smc = analyze(mem, [lb["init"]])
    assert not smc.handlers and smc.cells[0xFFFE].data_dependent
    assert smc.unresolved_transfers == {lb["w1"]: {0x0000, 0x0001}}


def test_interrupts_the_runs_took_are_entered():
    mem, lb = _blocks({0x0800: ["init: RTS"], 0x0900: ["h: INC $10", "RTI"]})
    assert not analyze(mem, [lb["init"]]).handlers
    smc = analyze(mem, [lb["init"]], interrupts={(0xFFFE, lb["h"])})
    assert smc.regs[lb["h"]]["i"] == {1} and (lb["h"] + 2, RETURN) in smc.edges


def _decode(m, entries):
    """``(succ, owned)``: the static successors of the code decoded from ``entries`` and its
    bytes."""
    succ, owned, todo = {}, np.zeros(0x10000, bool), list(entries)
    while todo:
        a = todo.pop()
        if a in succ:
            continue
        succ[a] = successors(m, a)[0]
        owned[(a + np.arange(LEN[m[a]])) & 0xFFFF] = True
        todo += [t for _, t in succ[a]]
    return succ, owned


def _resolve(lines, tables):
    """``(targets, cells, labels)`` of each computed transfer of ``lines`` (at ``ORG``) whose
    ``tables`` ``{label: [label, ...]}`` hold the low then high bytes of words."""
    src = list(lines)
    for name, words in tables.items():
        src.append(f"{name}: .byte " + ",".join(["0"] * len(words)))
    mem, labels = _image(src)
    for name, words in tables.items():
        for k, w in enumerate(words):
            mem[labels[name] + k] = w(labels)
    succ, owned = _decode(mem, [ORG])
    image = np.zeros(0x10000, bool)
    image[ORG : max(labels.values()) + 16] = True
    t = Tables(mem, succ, owned, image, {ORG}, set())
    out = {pc: t.targets(t.plan(pc)) for pc in t.transfers()}
    return out, labels


HANDLERS = ["h0: INX", "RTS", "h1: INY", "RTS", "h2: DEX", "RTS"]


def test_a_jump_through_a_split_table_bounded_by_a_compare_takes_each_entry():
    lines = ["LDA $10", "CMP #3", "BCS out", "TAX", "LDA lo,X", "STA $20", "LDA hi,X"]
    lines += ["STA $21", "jmp: JMP ($0020)", "out: RTS", *HANDLERS]
    lo = [lambda lab, h=h: lab[h] & 0xFF for h in ("h0", "h1", "h2")]
    hi = [lambda lab, h=h: lab[h] >> 8 for h in ("h0", "h1", "h2")]
    got, labels = _resolve(lines, {"lo": lo, "hi": hi})
    targets, cells = got[labels["jmp"]]
    assert targets == [labels["h0"], labels["h1"], labels["h2"]]
    assert set(cells) == {labels["lo"] + k for k in range(3)} | {labels["hi"] + k for k in range(3)}


def test_a_return_dispatch_through_a_word_table_takes_each_entry():
    lines = ["LDA $10", "AND #1", "ASL A", "TAY", "LDA tbl+1,Y", "PHA", "LDA tbl,Y", "PHA"]
    lines += ["rts: RTS", *HANDLERS]
    words = []
    for h in ("h0", "h1"):
        words += [lambda lab, h=h: (lab[h] - 1) & 0xFF, lambda lab, h=h: (lab[h] - 1) >> 8]
    got, labels = _resolve(lines, {"tbl": words})
    assert got[labels["rts"]][0] == [labels["h0"], labels["h1"]]


def test_a_resolver_reading_what_an_earlier_one_read_reuses_its_runs(monkeypatch):
    """A second resolver over the same memory, constant, written and owned bytes takes each
    run from the first's, with equal targets; past :data:`resolve.RUNS` runs the oldest go."""
    lines = ["LDA $10", "CMP #3", "BCS out", "TAX", "LDA lo,X", "STA $20", "LDA hi,X"]
    lines += ["STA $21", "jmp: JMP ($0020)", "out: RTS", *HANDLERS]
    lo = [lambda lab, h=h: lab[h] & 0xFF for h in ("h0", "h1", "h2")]
    hi = [lambda lab, h=h: lab[h] >> 8 for h in ("h0", "h1", "h2")]
    resolve._RUNS.clear()  # pylint: disable=protected-access
    first, _ = _resolve(lines, {"lo": lo, "hi": hi})
    runs = []
    fresh = Tables._fresh  # pylint: disable=protected-access

    def counted(self, path, split=None, trace=None):
        runs.append(path)
        return fresh(self, path, split, trace)

    monkeypatch.setattr(Tables, "_fresh", counted)
    again, _ = _resolve(lines, {"lo": lo, "hi": hi})
    assert again == first and not runs
    monkeypatch.setattr(resolve, "RUNS", 1)
    resolve._RUNS.clear()  # pylint: disable=protected-access
    assert _resolve(lines, {"lo": lo, "hi": hi})[0] == first and runs
    assert len(resolve._RUNS) == 1  # pylint: disable=protected-access


def test_a_written_table_resolves_nothing():
    lines = ["LDA $10", "AND #1", "TAX", "LDA $11", "STA lo,X", "LDA lo,X", "STA $20"]
    lines += ["LDA hi,X", "STA $21", "jmp: JMP ($0020)", *HANDLERS]
    lo = [lambda lab, h=h: lab[h] & 0xFF for h in ("h0", "h1")]
    hi = [lambda lab, h=h: lab[h] >> 8 for h in ("h0", "h1")]
    got, labels = _resolve(lines, {"lo": lo, "hi": hi})
    assert got[labels["jmp"]] == ([], [])


def test_split_table_words_cells_and_wrap():
    m = np.zeros(0x10000, np.uint8)
    m[[0xFFFF, 0x0001, 0x0003]] = [0x10, 0x11, 0x12]
    m[[0x2000, 0x2002, 0x2004]] = [0xA0, 0xA1, 0xA2]
    words, cells = split_table(m, 0xFFFF, 0x2000, 3, 2)
    assert words.tolist() == [0xA010, 0xA111, 0xA212]
    assert sorted(cells.tolist()) == [1, 3, 0x2000, 0x2002, 0x2004, 0xFFFF]
    words, cells = split_table(m, 0xFFFF, None, 2, 2, high=0x40)
    assert words.tolist() == [0x4010, 0x4011] and sorted(cells.tolist()) == [1, 0xFFFF]


def test_view_load_unions_overlay_and_constants():
    const = np.zeros(0x10000, bool)
    const[0x10:0x12] = True
    m = np.zeros(0x10000, np.uint8)
    m[0x10], m[0x11] = 5, 6
    view = View(const, m, {0x12: 1 << 7})
    assert bits(view.load(from_values([0x10, 0x11, 0x12], 2))).tolist() == [5, 6, 7]
    assert view.load(from_values([0x10, 0x13], 2)) == TOP8


def _both(monkeypatch):
    """Each run of :meth:`Tables._fresh` checked to be the native run (``Tables._native``)
    and equal to the reference's (``Tables._fresh_py``), with its trace; the runs checked."""
    runs = []

    def checked(self, path, split=None, trace=None):
        got = self._native(path, split, trace is not None)  # pylint: disable=protected-access
        mine = None if trace is None else []
        want = self._fresh_py(path, split, mine)  # pylint: disable=protected-access
        assert got == (want, mine)
        runs.append(path)
        if trace is not None:
            trace.extend(mine)
        return want

    resolve._RUNS.clear()  # pylint: disable=protected-access
    monkeypatch.setattr(Tables, "_fresh", checked)
    return runs


def test_native_runs_are_the_reference_runs_of_resolved_transfers(monkeypatch):
    runs = _both(monkeypatch)
    lines = ["LDA $10", "CMP #3", "BCS out", "TAX", "LDA lo,X", "STA $20", "LDA hi,X"]
    lines += ["STA $21", "jmp: JMP ($0020)", "out: RTS", *HANDLERS]
    lo = [lambda lab, h=h: lab[h] & 0xFF for h in ("h0", "h1", "h2")]
    hi = [lambda lab, h=h: lab[h] >> 8 for h in ("h0", "h1", "h2")]
    got, labels = _resolve(lines, {"lo": lo, "hi": hi})
    assert got[labels["jmp"]][0] == [labels["h0"], labels["h1"], labels["h2"]]
    lines = ["LDA $10", "AND #1", "ASL A", "TAY", "LDA tbl+1,Y", "PHA", "LDA tbl,Y", "PHA"]
    words = []
    for h in ("h0", "h1"):
        words += [lambda lab, h=h: (lab[h] - 1) & 0xFF, lambda lab, h=h: (lab[h] - 1) >> 8]
    got, labels = _resolve([*lines, "rts: RTS", *HANDLERS], {"tbl": words})
    assert got[labels["rts"]][0] == [labels["h0"], labels["h1"]]
    lines = ["LDA $10", "AND #1", "TAX", "LDA $11", "STA lo,X", "LDA lo,X", "STA $20"]
    lines += ["LDA hi,X", "STA $21", "jmp: JMP ($0020)", *HANDLERS]
    got, labels = _resolve(lines, {"lo": lo[:2], "hi": hi[:2]})
    assert got[labels["jmp"]] == ([], []) and len(runs) >= 6


def _straight(lines, **pokes):
    """``(tables, path)``: ``lines`` at ``ORG`` (then ``HANDLERS`` and a table ``tbl``) under
    a resolver whose constants are the program's bytes, the path its instructions in order,
    each with the kind of its edge to the next (``EXEC`` where none reaches it)."""
    mem, labels = _image([*lines, "end: RTS", *HANDLERS, "tbl: .byte 1,2,3,4,5,6,7,8"], **pokes)
    succ, owned = _decode(mem, [ORG])
    image = np.zeros(0x10000, bool)
    image[ORG : labels["tbl"] + 8] = True
    image[0xFFFE:] = True
    t = Tables(mem, succ, owned, image, {ORG}, set())
    starts, a = [], ORG
    while a < labels["end"]:
        starts.append(a)
        a += int(LEN[mem[a]])
    path = []
    for a, b in zip(starts, starts[1:]):
        kinds = [k for k, x in successors(mem, a)[0] if x == b]
        path.append((a, kinds[0] if kinds else 1))
    return t, path + [(starts[-1], None)]


PROGRAMS = {
    "stack": ["LDX $10", "LDA tbl,X", "PHA", "LDA tbl+1,X", "PHA", "PHP", "PLP", "RTS"],
    "brk": ["LDA $10", "AND #3", "SED", "SEI", "BRK"],
    "rti": ["LDA $10", "PHA", "LDA tbl,Y", "PHA", "PHP", "RTI"],
    "stores": ["LDX $10", "LDA #5", "STA $0300,X", "LDA $0305", "STA $0300,X", "LDY $11"]
    + ["LDA ($20),Y", "STA ($22),Y", "LDA $0300", "LDA tbl,X", "JMP ($0020)"],
    "decimal": ["SED", "LDA $10", "ADC $11", "SBC #3", "CLD", "LDX $12", "INX", "DEY"]
    + ["ROL A", "ROR $13", "LSR $14,X", "ASL tbl,X", "BIT $15", "CMP #$40", "JMP ($0030)"],
    "flags": ["LDA $10", "AND #7", "CMP #3", "BCS end", "TAX", "CPX #2", "BEQ end"]
    + ["LDA tbl,X", "STA $20", "LDA tbl+4,X", "STA $21", "JMP ($0020)"],
    "smc": ["LDA $10", "AND #1", "TAY", "LDA tbl,Y", "STA jmp+1", "STA br+1", "LDA $11"]
    + ["br: BNE end", "jmp: JMP $0000"],
    "pointer": ["LDA #$34", "STA $20", "LDA #$12", "STA $21", "LDY $10", "LDA ($20),Y"]
    + ["LDX $11", "LDA ($30,X)", "LAX ($20),Y", "SAX $40", "DCP $41,X", "JMP ($02FF)"],
    "illegal": ["LDA $10", "ANC #$0F", "TAX", "ALR #$3E", "ARR #$C0", "SBX #2", "LAS tbl,Y"]
    + ["ISC $12", "SLO tbl,X", "RRA $13", "SHA $2000,Y", "TAS $2000,Y", "JMP ($0020)"],
}


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_native_runs_are_the_reference_runs_of_straight_line_code(name):
    """Unsplit and traced, then split at each indexed load in turn."""
    t, path = _straight(PROGRAMS[name], _0011=0x80, _0020=0x20, _0021=0x09)
    trace = []
    got = t._native(path, None, True)  # pylint: disable=protected-access
    assert got == (t._fresh_py(path, None, trace), trace)  # pylint: disable=protected-access
    assert len(trace) >= len(path) > 4
    for i, (a, _) in enumerate(path):
        if int(t.m[a]) in resolve._LOADS and resolve._MODE[int(t.m[a])] in resolve._INDEX:
            split = {i: a}
            got = t._native(path, split)  # pylint: disable=protected-access
            assert got == (t._fresh_py(path, split), None)  # pylint: disable=protected-access


def test_a_run_past_the_split_cap_gives_nothing_but_its_trace(monkeypatch):
    t, path = _straight(["LDX $10", "LDA tbl,X", "STA $20", "LDA $11", "STA $21", "JMP ($0020)"])
    want = t._run(path, {1: 0})  # pylint: disable=protected-access
    assert len(want) == 256 and all(len(k) == 1 for k, _, _ in want)
    monkeypatch.setattr(resolve, "SPLITS", 8)
    got = t._native(path, {1: 0})  # pylint: disable=protected-access
    assert (
        got == (t._fresh_py(path, {1: 0}), None) and not got[0]
    )  # pylint: disable=protected-access
    trace = []
    got = t._native(path, {1: 0}, True)  # pylint: disable=protected-access
    assert (
        got == (t._fresh_py(path, {1: 0}, trace), trace) and not got[0]
    )  # pylint: disable=protected-access
    assert len(trace) == 1 + 256


def test_native_runs_are_the_reference_runs_of_random_paths():
    """Random memory, masks and paths (``tools/resolve_calls.py``'s ``random_run``)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import resolve_calls  # pylint: disable=import-outside-toplevel,import-error

    splits = 0
    for k in range(24):
        run = resolve_calls.random_run(np.random.default_rng((11, k)))
        got, want = resolve_calls.compare(*run)
        assert got is not None and got == want
        splits += bool(run[2])
    assert splits > 4


def test_unmapped_addresses_are_not_memory():
    lines = ["LDA #$60", "STA $D000", "LDA $D001", "STA $10", "JSR $D000", "RTS"]
    mem, _ = _image(lines, _D000=0xEA, _D001=0x60)
    smc = analyze(mem, [ORG])
    assert smc.starts[0xD000] == {0x60} and smc.writers[0x0808].values == {0x60}
    outside = {pc: [(0xD000, 0xE000)] for pc in range(ORG, ORG + 0x10)}
    smc = analyze(mem, [ORG], unmapped=outside)
    assert smc.starts[0xD000] == {0xEA} and 0x0802 not in smc.writers
    assert smc.writers[0x0808].values == set(range(256))
    mem, _ = _image(["STA $CFFF,X", "LDA $CFFF,X", "STA $10", "RTS"])
    smc = analyze(mem, {ORG: {"a": {1}, "x": {0, 1}}}, unmapped=outside)
    assert smc.writers[0x0800].targets == {0xCFFF}
    assert smc.writers[0x0806].values == set(range(256))


COMPUTED = ["store: STA $1000", "LDA $20,X", "STA store+1", "target: LDX #$00", "RTS"]


def test_a_store_through_a_computed_operand_writes_where_runs_saw_it():
    mem, lb = _image(COMPUTED)
    store, entry = lb["store"], {ORG: {"a": {7}}}
    smc = analyze(mem, [ORG], executed=None)
    assert smc.writers[store].targets == {0x1000} and not smc.unresolved_stores
    loop = COMPUTED[:-1] + ["JMP store"]
    mem, lb = _image(loop, _0020=0x34, _0021=0x35)
    free = analyze(mem, entry)
    assert {0x1034, 0x1035} <= free.writers[store].targets and not free.unresolved_stores
    smc = analyze(mem, entry, stores={store: {0x1035}})
    assert smc.unresolved_stores == [store]
    assert smc.writers[store].targets == {0x1000, 0x1035}
    smc = analyze(mem, entry, stores={})
    assert smc.unresolved_stores == [store] and smc.writers[store].targets == {0x1000}


@pytest.mark.parametrize("store, at", [("STA ($10),Y", 0x10), ("STA ($0E,X)", 0x10)])
def test_a_store_through_a_computed_pointer(store, at):
    mem, _ = _image(["LDA $20,X", f"STA ${at:02X}", "LDX #$02", store, "RTS"], _0011=0x09)
    entry = {ORG: {"y": {0}, "x": {0, 1}}}
    mem[0x20:0x22] = 3, 4
    assert analyze(mem, entry).writers[0x0806].targets == {0x0903, 0x0904}
    smc = analyze(mem, entry, stores={0x0806: {0x0904}})
    assert smc.writers[0x0806].targets == {0x0904} and smc.unresolved_stores == [0x0806]
    smc = analyze(mem, entry, stores={})
    assert 0x0806 not in smc.writers and smc.unresolved_stores == [0x0806]


def test_an_address_outside_the_code_is_a_routine_that_returns():
    mem, lb = _image(["LDX #$01", "JSR $FFD2", "after: STX $10", "RTS", "other: LDY #$02", "RTS"])
    code = np.zeros(0x10000, bool)
    code[[0x0800, 0x0802, lb["after"], 0x0807, lb["other"], 0x080A]] = True
    smc = analyze(mem, [ORG], code=code)
    assert set(smc.starts) == set(np.flatnonzero(code).tolist())
    assert smc.regs[lb["after"]]["x"] == set(range(256))
    assert smc.regs[lb["after"]]["sp"] == {0xFD} and not smc.unresolved_transfers.keys() - {0x080A}


def test_unreached_code_is_entered_at_its_roots():
    mem, lb = _image(
        ["RTS", "a: LDX #$05", "b: DEX", "BNE b", "c: JSR sub", "RTS", "sub: INY", "RTS"]
    )
    executed = np.zeros(0x10000, bool)
    executed[[lb["a"], lb["b"], lb["b"] + 1, lb["c"], lb["c"] + 3, lb["sub"], lb["sub"] + 1]] = True
    smc = analyze(mem, [ORG], executed=executed)
    assert smc.regs[lb["b"]]["x"] == {1, 2, 3, 4, 5} and smc.regs[lb["sub"]]["x"] == {0}


def test_widened_bytes_hold_any_value():
    mem, _ = _image(["STA $10", "LDX $10", "LDA #$03", "STA $11", "LDY $11", "RTS"])
    entry = {ORG: {"a": {1, 2}}}
    assert analyze(mem, entry).regs[0x0804]["x"] == {1, 2}
    smc = analyze(mem, entry, widen=True)
    assert smc.regs[0x0804]["x"] == set(range(256)) and smc.regs[0x080A]["y"] == {3}
    assert smc.writers[0x0800].values == {1, 2}


def test_progress_is_shown(capsys):
    mem, _ = _image(["RTS"])
    analyze(mem, [ORG], progress=True)
    assert "smc" in capsys.readouterr().err


def test_patches_of_each_kind_of_byte():
    mem, at = _image(
        [
            "LDA #$EA",
            "s1: STA op",
            "LDA #$0A",
            "s2: STA op",
            "s3: STX op",
            "s4: STA far+1",
            "s5: STX far+1",
            "s6: STA call+2",
            "s7: STX load+2",
            "s8: STX imm+1",
            "STA op,X",
            "op: ASL A",
            "far: BNE op",
            "call: JSR $0900",
            "load: LDA $0900",
            "imm: LDA #0",
            "RTS",
        ]
    )
    mem[0x0900] = 0x60
    code = np.zeros(0x10000, bool)
    starts, pc = [], ORG
    while mem[pc] != 0x60:
        starts.append(pc)
        pc += int(LEN[mem[pc]])
    code[starts] = True
    found = analyze(mem, [ORG], code=code, stores={}, widen=True)
    want = [
        ("op", 0, "var", ("s1", "s2", "s3"), {0xEA, 0x0A}, False),
        ("far", 1, "ctrl", ("s4", "s5"), {0x0A}, False),
        ("call", 2, "ctrl", ("s6",), {0x0A}, True),
        ("load", 2, "addr", ("s7",), set(), False),
        ("imm", 1, "imm", ("s8",), set(), False),
    ]
    want = [
        Patch(at[host], k, kind, tuple(at[s] for s in stores), values, complete)
        for host, k, kind, stores, values, complete in want
    ]
    assert patches(found, mem, starts) == want
    assert patches(found, mem, [at["call"]]) == want[2:3]
