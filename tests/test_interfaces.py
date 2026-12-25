"""What routines take, return and destroy (``cloudchaymber.flow.interfaces``), on small programs
and against the paths of random ones, walked with an explicit return stack."""

import random

import pytest
from asm import listing

from cloudchaymber import isa
from cloudchaymber.flow.interfaces import interfaces

ROM = {0xE000: ("AX", "Y"), 0xE010: ("", "A")}


def found(src, entries=("main",), jumps=None, **kw):
    mem, starts, at = listing(src if "end:" in src else src + "\nend:")
    jumps = {at[pc]: [at.get(t, t) for t in ts] for pc, ts in (jumps or {}).items()}
    got = interfaces(mem, starts, [at[e] for e in entries], jumps=jumps, **kw)
    names = {pc: name for name, pc in at.items()}
    return {
        names[e]: i._replace(
            **{f: "".join(sorted(getattr(i, f))) for f in ("clobbers", "inputs", "outputs")},
            direct="".join(sorted(i.direct)),
            callees=[names[c] for c in i.callees],
        )
        for e, i in got.items()
    }


@pytest.mark.parametrize(
    "body, clobbers, inputs",
    [
        ("LDA #0\nLDX #0\nRTS", "AX", ""),
        ("TAX\nRTS", "X", "A"),
        ("LDA #0\nTAX\nRTS", "AX", ""),
        ("STA ($FB),Y\nRTS", "", "AY"),
        ("INY\nRTI", "Y", "Y"),
        ("BEQ on\nLDX #1\non: STX $1300\nRTS", "X", "X"),
        ("LDX #3\nloop: DEX\nBNE loop\nRTS", "X", ""),
        ("STA $1300\nLDA #1\nJMP main", "A", "A"),
        ("LDX #1\nBRK\nend:", "X", ""),
        (".byte 2\nend:", "", ""),
    ],
)
def test_one_routine(body, clobbers, inputs):
    got = found("main:\n" + body)["main"]
    assert (got.clobbers, got.inputs, got.outputs) == (clobbers, inputs, "")
    assert (got.direct, got.callees, got.certain) == (clobbers, [], True)


def called(after, sub, **kw):
    return found(f"main: JSR sub\n{after}\nRTS\nsub: {sub}", **kw)


def test_callees_pass_their_clobbers_and_inputs_up():
    got = called("NOP", "TAY\nRTS")
    assert got["main"][:2] == ("Y", "A") and not got["main"].direct
    assert got["main"].callees == ["sub"] and got["sub"].direct == "Y"
    assert found("main: LDA #1\nJSR sub\nRTS\nsub: TAY\nRTS")["main"].inputs == ""


def test_an_output_is_written_on_every_path_and_read_by_a_caller():
    assert called("STA $1300", "LDA #5\nRTS")["sub"].outputs == "A"
    assert called("LDA #1\nSTA $1300", "LDA #5\nRTS")["sub"].outputs == ""
    assert called("STX $1300", "LDX #5\nBEQ on\nLDA #5\non: RTS")["sub"].outputs == "X"
    assert called("STX $1300", "LDA $20\nBEQ on\nLDX #5\non: RTS")["sub"].outputs == ""


def test_a_register_a_callee_may_leave_is_still_the_callers():
    got = called("STX $1300", "LDA $20\nBEQ on\nLDX #5\non: RTS")
    assert got["main"].inputs == "X"
    src = "main: JSR one\nJSR two\nSTX $1300\nRTS\none: LDX #1\nRTS\n"
    got = found(src + "two: LDA $20\nBEQ on\nLDX #5\non: RTS")
    assert got["one"].outputs == "X" and got["two"].outputs == ""


def test_demand_passes_up_through_returns():
    got = found(
        "main: JSR mid\nSTA $1300\nRTS\nmid: JSR low\nLDX #0\nRTS\nlow: LDA #1\nLDX #1\nRTS"
    )
    assert got["mid"].outputs == got["low"].outputs == "A"


@pytest.mark.parametrize("tail", ["JMP low", "NOP", "LDX #0\nBEQ low\nJMP low"])
def test_a_tail_call_is_a_call_that_returns_for_its_routine(tail):
    src = f"main: JSR mid\nSTA $1300\nRTS\nmid: {tail}\nlow: LDA #1\nSTY $1301\nRTS"
    got = found(src, ["main", "low"])
    assert got["mid"].outputs == got["low"].outputs == "A"
    assert got["mid"].inputs == "Y" and got["mid"].callees == ["low"]
    assert "A" not in got["mid"].direct and "A" in got["mid"].clobbers


def test_the_side_of_a_branch_not_leaving_a_routine_keeps_its_own_registers():
    got = found("main: BEQ low\nSTA $1300\nRTS\nlow: LDA #1\nRTS", ["main", "low"])
    assert got["main"].inputs == "A" and got["low"].outputs == ""


def test_a_return_into_another_routine_reads_what_it_reads():
    got = found("main: JSR sub\nnext: STA $1300\nRTS\nsub: LDA #1\nRTS", ["main", "next"])
    assert got["sub"].outputs == "A" and got["main"].callees == ["next", "sub"]


def test_recursion():
    src = "main: DEX\nBEQ out\nJSR main\nSTY $1300\nout: RTS"
    got = found(src)["main"]
    assert got == ("X", "XY", "", "X", ["main"], True)
    assert found("main: DEX\nBNE main\nRTS")["main"].callees == []


def test_a_routine_that_never_returns_outputs_nothing():
    got = called("STA $1300", "LDA #1\nloop: JMP loop")
    assert got["sub"].outputs == "" and got["main"].inputs == ""


@pytest.mark.parametrize(
    "leave", ["JSR $1400\nRTS", "JMP $1400", "JMP ($1400)", "BEQ far\nRTS\nend:\n.byte 1\nfar:"]
)
def test_an_unknown_transfer_may_read_and_write_any_register(leave):
    got = found(f"main: JSR sub\nRTS\nsub: LDA #1\n{leave}")
    for name, inputs in (("main", "XY"), ("sub", "XY")):
        assert got[name][:3] == ("AXY", inputs, "") and not got[name].certain
    assert got["sub"].direct == "A"


def test_code_known_by_its_registers():
    known = {0xE000: ("AX", "Y")}
    for call in ("JSR $E000\nRTS", "JMP $E000"):
        got = found(f"main: LDA #1\nJSR sub\nSTY $1300\nRTS\nsub: {call}", known=known)
        assert got["main"] == ("AY", "X", "", "A", ["sub"], True)
        assert got["sub"] == ("Y", "AX", "Y", "Y", [], True)
    mem, starts, at = listing("main: JSR sub\nRTS\nsub: LDA #1\nRTS\nend:")
    got = interfaces(mem, starts, known={at["sub"]: ("X", "X")})
    assert list(got) == [at["sub"]] and got[at["sub"]].clobbers == {"A"}


@pytest.mark.parametrize("site", ["site: JSR $FFFF\nRTS", "site: JMP one", "site: JMP ($1400)"])
def test_named_targets_are_the_callees(site):
    src = f"main:\n{site}\none: LDX #1\nRTS\ntwo: STY $1300\nRTS\nend:"
    got = found(src, jumps={"site": ["one", "two"]})
    name = next(iter(got))
    assert got[name] == ("X", "Y", "", "", ["one", "two"], True)
    assert found(src, jumps={"site": ["two", 0xE000]}, known=ROM)[name][:2] == ("Y", "AXY")
    for targets in (["one", 0x1500], []):
        got = found(src, jumps={"site": targets})
        assert not got[name].certain and got[name].clobbers == "AXY"


def test_a_return_used_as_a_jump():
    src = "main: LDA #$10\nPHA\nPHA\ngo: RTS\none: LDX #1\nRTS\nend:"
    assert found(src, jumps={"go": ["one"]})["main"].callees == ["one"]
    assert not found(src, jumps={"go": []})["main"].certain


READS = {"TAX": "A", "STX": "X", "INY": "Y", "TYA": "Y", "STA": "A"}
WRITES = {"TAX": "X", "INY": "Y", "TYA": "A", "LDA": "A", "LDX": "X", "LDY": "Y"}


class Paths:
    """The paths of a program, each a run of ``(pc, return stack)`` places."""

    def __init__(self, mem, starts):
        self.mem = mem
        self.code = {pc: (isa.OPCODES[mem[pc]][0], pc + isa.length(mem[pc])) for pc in starts}
        self.callee = {
            pc: mem[pc + 1] | mem[pc + 2] << 8 for pc in starts if self.code[pc][0] == "JSR"
        }
        self.holds = {e: self.walk(e, skip=True)[2] for e in {*self.callee.values(), 0x1000}}

    def at(self, pc):
        """``(reads, writes, next places)`` of ``pc``, no next place where it returns."""
        if pc not in self.code:
            return *ROM.get(pc, ("AXY", "")), ()
        mn, after = self.code[pc]
        to = [after]
        if mn == "JMP":
            to = [self.mem[pc + 1] | self.mem[pc + 2] << 8]
        elif mn.startswith("B"):
            to.append(after + isa.s8(self.mem[pc + 1]))
        return READS.get(mn, ""), WRITES.get(mn, ""), {"RTS": (), "JAM": (pc,)}.get(mn, to)

    def walk(self, start, reg=None, skip=False):
        """``(read, returned, places)`` of the paths from ``start`` to its routine's return
        that have not written ``reg``: whether one reads it, whether one returns and their
        places; with ``skip`` a call may return whatever its callee does."""
        seen, todo, read, returned = {(start, ())}, [(start, ())], False, False
        while todo:
            pc, stack = todo.pop()
            reads, writes, to = self.at(pc)
            read |= (reg or "none") in reads
            if (reg or "none") in writes:
                continue
            new = [(q, stack) for q in to]
            if not to and stack:
                new = [(stack[0], stack[1:])]
            returned |= not to and not stack
            if pc in self.callee:
                new = [(self.callee[pc], (*to, *stack)), *(new if skip else ())]
            todo += [p for p in new if p not in seen]
            seen.update(new)
        return read, returned, seen

    def wanted(self, pc, reg):
        """Whether a caller of a routine holding ``pc`` reads ``reg`` after it, unwritten."""
        seen, todo = {pc}, [pc]
        while todo:
            q = todo.pop()
            for site in [n for n, e in self.callee.items() if (q, ()) in self.holds[e]]:
                read, returned, _ = self.walk(site + 3, reg)
                if read:
                    return True
                if returned and site not in seen:
                    seen.add(site)
                    todo.append(site)
        return False

    def interface(self, e):
        """``(clobbers, inputs, outputs, certain)`` of the routine at ``e``."""
        places = {pc for pc, _ in self.holds[e]}
        certain = places <= self.code.keys() | ROM.keys()
        clobbers = set().union(*(self.at(pc)[1] for pc in places)) if certain else set("AXY")
        by = {r: self.walk(e, r) for r in "AXY"}
        outputs = {r for r in "AXY" if not by[r][1] and self.wanted(e, r)}
        inputs = {r for r in "AXY" if by[r][0]}
        return clobbers, inputs, outputs if self.walk(e)[1] else set(), certain


STRAIGHT = ["TAX", "TYA", "INY", "LDA #1", "LDX #1", "LDY #1", "STA $1F00", "STX $1F00", "NOP"]


def _program(rng, routines=4, size=6):
    """The source of ``routines`` random routines, each calling and jumping to later ones."""
    out = []
    for r in range(routines):
        later = [f"r{q}" for q in range(r + 1, routines)] * 2 + ["$E000", "$E010"]
        later += ["$1F80"] * (rng.random() < 0.1)
        for i in range(size):
            near = [f"r{r}_{rng.randrange(size)}", *(q for q in later[:1] if q[0] == "r")]
            line = rng.choice(
                [*rng.choices(STRAIGHT, k=4), f"BEQ {rng.choice(near)}", f"JSR {rng.choice(later)}"]
                + ["RTS"] * (rng.random() < 0.2)
            )
            out.append((f"r{r}: NOP\n" if i == 0 else "") + f"r{r}_{i}: {line}")
        ends = ["RTS"] * 6 + ["JAM", f"JMP {rng.choice(later)}", f"JMP r{r}_0"]
        out.append(rng.choice(ends + ["NOP"] * (r + 1 < routines)))
    return "\n".join([*out, "end:"])


def test_interfaces_are_what_the_paths_of_random_programs_do():
    rng, seen = random.Random(6502), set()
    for _ in range(400):
        mem, starts, at = listing(_program(rng))
        paths = Paths(mem, starts)
        got = interfaces(mem, starts, [0x1000], known=ROM)
        assert got.keys() == paths.holds.keys() & paths.code.keys()
        for e, i in got.items():
            want = paths.interface(e)
            assert (i.clobbers, i.inputs, i.outputs, i.certain) == want, (hex(e), at)
            seen.update((f, frozenset(v)) for f, v in zip("cio", want))
    assert len(seen) == 24
