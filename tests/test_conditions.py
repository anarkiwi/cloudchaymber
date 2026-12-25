"""What conditional branches compare (``cloudchaymber.flow.conditions``), checked on small
programs and against concrete runs."""

import random

import numpy as np
import pytest
from asm import OPCODE, assemble, listing

from cloudchaymber import isa
from cloudchaymber.flow import semantics
from cloudchaymber.flow.conditions import LIMIT, Condition, Definitions, Switch, conditions, fold
from cloudchaymber.vm import PcodeMPU

ZERO = ("const", 0)
SIGN = ("const", 0x80)


def found(src, **kw):
    """``([(left, relation, right)] of the branch at ``branch``, labels)`` of a program."""
    mem, starts, at = listing(src)
    kw = {k: [at[x] for x in v] for k, v in kw.items()}
    got = conditions(mem, starts, **kw)
    return [c[1:] for c in got.get(at["branch"], ())], at


def one(body, branch="BEQ", **kw):
    """The one condition of ``branch`` after ``body``."""
    got, at = found(f"{body}\nbranch: {branch} out\nout: RTS\nend:", **kw)
    assert len(got) == 1
    return got[0], at


@pytest.mark.parametrize(
    "body, branch, want",
    [
        ("LDA $1234\nCMP #5", "BCC", ("$1234", "<", ("const", 5))),
        ("LDA $1234\nCMP #5", "BCS", ("$1234", ">=", ("const", 5))),
        ("LDA $1234\nCPX #5", "BNE", (("in", "X"), "!=", ("const", 5))),
        ("LDA $1234", "BEQ", ("$1234", "==", ZERO)),
        ("LDA $1234", "BMI", (("&", "$1234", SIGN), "!=", ZERO)),
        ("LDA $1234\nAND #15\nTAX", "BNE", (("&", "$1234", ("const", 15)), "!=", ZERO)),
        ("LDA $1234\nSTA $1300\nLDY #1\nCMP #0", "BEQ", ("$1234", "==", ZERO)),
        ("LDA $1234\nLSR A", "BCC", (("&", "$1234", ("const", 1)), "==", ZERO)),
        ("LDA $1234\nPHA\nLDA #1\nPLA", "BEQ", ("$1234", "==", ZERO)),
        ("LDA $1234\nCMP #5\nPHP\nLDA #1\nPLP", "BEQ", ("$1234", "==", ("const", 5))),
        ("LDA $1234\nCLC\nADC #1", "BCS", (("carry", "sum"), "!=", ZERO)),
        ("LDA $1234\nCLC\nADC #1", "BVC", (("overflow", "sum"), "==", ZERO)),
        ("LDA $1234\nCLC\nADC #1", "BEQ", ("sum", "==", ZERO)),
    ],
)
def test_register_setters(body, branch, want):
    got, at = one("start: " + body, branch)
    load = ("load", "abs", 0x1234, at["start"])
    names = {"$1234": load, "sum": ("ADC", load, ("const", 1), ZERO)}

    def named(e):
        return tuple(map(named, e)) if isinstance(e, tuple) else names.get(e, e)

    assert got == named(want)


def test_memory_operands():
    got, at = one("LDX $1234\nset: CPX $1300", "BNE")
    assert got[1:] == ("!=", ("load", "abs", 0x1300, at["set"]))
    got, at = one("set: CPY $20", "BNE")
    assert got == (("in", "Y"), "!=", ("load", "zp", 0x20, at["set"]))
    got, at = one("set: LDA $1234,X", "BPL")
    assert got == (("&", ("load", "absx", 0x1234, at["set"]), SIGN), "==", ZERO)
    got, at = one("set: LDA ($20),Y")
    assert got == (("load", "indy", 0x20, at["set"]), "==", ZERO)
    got, at = one("set: BIT $1234", "BVS")
    assert got == (("&", ("load", "abs", 0x1234, at["set"]), ("const", 0x40)), "!=", ZERO)
    got, at = one("set: INC $1234")
    assert got == (("+", ("load", "abs", 0x1234, at["set"]), ("const", 1)), "==", ZERO)
    got, at = one("set: DEC $1234", "BNE")
    assert got == (("-", ("load", "abs", 0x1234, at["set"]), ("const", 1)), "!=", ZERO)


JOIN = """
start: LDA $1234
       BEQ branch
       LDX $1235
       CPX #3
branch: BEQ out
out:   RTS
end:
"""


def test_a_flag_set_on_two_paths_has_a_condition_each():
    got, at = found(JOIN)
    assert got == [
        (("load", "abs", 0x1234, at["start"]), "==", ZERO),
        (("load", "abs", 0x1235, at["start"] + 5), "==", ("const", 3)),
    ]


def test_a_value_loaded_on_two_paths_is_either():
    got, at = one("one: LDA $1234\nBCC on\ntwo: LDA $1235\non: CMP #7")
    either = ("any", *(("load", "abs", a, at[n]) for a, n in ((0x1234, "one"), (0x1235, "two"))))
    assert got == (either, "==", ("const", 7))


def test_a_loop_counter_shows_its_start_and_step():
    got, at = found("LDX $1234\nstep: DEX\nbranch: BNE step\nRTS\nend:")
    back = ("-", ("reg", "X", at["step"]), ("const", 1))
    start = ("load", "abs", 0x1234, 0x1000)
    assert got == [(("-", ("any", start, back), ("const", 1)), "!=", ZERO)]


CALL = """
       LDX $1234
call:  JSR sub
       %s
branch: %s out
out:   RTS
sub:   LDA $1300
       CMP #1
       %s
end:
"""


def test_a_call_sets_flags_and_what_its_callee_may_write():
    got, at = found(CALL % ("NOP", "BCS", "RTS"))
    assert got == [(("call", at["sub"], "C", at["call"]), "!=", ZERO)]
    got, at = found(CALL % ("CMP #2", "BEQ", "RTS"))
    assert got == [(("call", at["sub"], "A", at["call"]), "==", ("const", 2))]
    kept = [(("load", "abs", 0x1234, 0x1000), "==", ("const", 2))]
    assert found(CALL % ("CPX #2", "BEQ", "RTS"))[0] == kept


def test_a_callee_left_by_an_unknown_transfer_may_write_any_register():
    got, at = found(CALL % ("CPX #2", "BEQ", "JMP ($1400)"))
    assert got == [(("call", at["sub"], "X", at["call"]), "==", ("const", 2))]
    got, at = found(CALL % ("CPX #2", "BEQ", "JSR $1400\nRTS"))
    assert got == [(("call", at["sub"], "X", at["call"]), "==", ("const", 2))]


def test_patched_bytes():
    src = "LDA $1234\nset: CMP #5\nbranch: BEQ out\nout: RTS\nend:"
    mem, at = assemble(src)
    starts = [0x1000, at["set"], at["branch"], at["out"]]

    def run(*cells):
        return conditions(mem, starts, patched=cells)

    (got,) = run(at["set"] + 1)[at["branch"]]
    assert got.right == ("load", "abs", at["set"] + 1, at["set"])
    (got,) = run(0x1001)[at["branch"]]
    assert got.left == ("load", "abs", None, 0x1000)
    (got,) = run(at["set"])[at["branch"]]
    assert got == (at["set"], ("set", "Z", at["set"]), "!=", ZERO)
    assert not run(at["branch"])


def test_a_patched_call_may_be_of_any_code():
    mem, at = assemble("LDX #1\ncall: JSR $1300\nCPX #1\nbranch: BEQ out\nout: RTS")
    starts = [0x1000, 0x1002, 0x1005, at["branch"], at["out"]]
    (got,) = conditions(mem, starts, patched=[at["call"] + 1])[at["branch"]]
    assert got.left == ("call", None, "X", at["call"])


def test_an_entry_adds_the_value_it_is_entered_with():
    src = "LDA $1234\ninner: CMP #5\nbranch: BEQ out\nout: RTS\nend:"
    assert found(src)[0][0][0][0] == "load"
    assert found(src, entries=["inner"])[0][0][0][:2] == ("any", ("in", "A"))


def test_code_nothing_enters_starts_at_its_first_instruction():
    got, at = found("RTS\nwait: LDA $1234\nCMP #5\nbranch: BNE wait\nend:")
    assert got == [(("load", "abs", 0x1234, at["wait"]), "!=", ("const", 5))]


def test_an_unmatched_pull_is_named():
    got, at = one("pull: PLA")
    assert got == (("pull", at["pull"]), "==", ZERO)
    got, at = one("LDA #1\nPHA\nTXS\npull: PLA")
    assert got == (("pull", at["pull"]), "==", ZERO)


def test_a_large_expression_is_cut_at_a_register():
    got, _ = one("LDA $1234\n" + "ASL A\nADC #1\n" * 1000)

    def size(e):
        return 1 + sum(size(x) for x in e if isinstance(x, tuple))

    assert size(got[0]) <= 2 * LIMIT


def _value(e, regs):
    """The value of an expression over the entry registers, its loads made constants."""
    kind, *of = e
    if kind == "const":
        return of[0]
    if kind == "in":
        return regs[of[0]]
    if kind in ("carry", "overflow"):
        return _sum(of[0], regs, kind[0].upper())
    if kind in ("ADC", "SBC"):
        return _sum(e, regs, "A")
    a, b = (_value(x, regs) for x in of)
    ops = {"+": a + b, "-": a - b, "&": a & b, "|": a | b, "^": a ^ b, "<<": a << b, ">>": a >> b}
    tests = {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">=": a >= b}
    return int(tests[kind]) if kind in tests else ops[kind] & 0xFF


def _sum(e, regs, out):
    a, m, c = (_value(x, regs) for x in e[1:])
    env = {"A": np.array(a), "M": np.array(m), "C": np.array(c), "D": np.array(0)}
    got = semantics.evaluate(OPCODE[e[0], "imm"], env, [{"O": "V"}.get(out, out)])
    return int(next(iter(got.values())))


BODY = [
    (mn, "imm") for mn in ("LDA", "LDX", "AND", "ORA", "EOR", "ADC", "SBC", "CMP", "CPX", "CPY")
]
BODY += [(mn, "abs") for mn in ("LDA", "LDX", "AND", "EOR", "ADC", "SBC", "CMP", "BIT", "INC")]
BODY += [("LDA", "absx"), ("CMP", "absx"), ("CLC", "impl"), ("SEC", "impl"), ("TAX", "impl")]
BODY += [(mn, "impl") for mn in ("TXA", "TYA", "INX", "DEX", "INY", "DEY", "NOP", "TAY")]
BODY += [(mn, "acc") for mn in ("ASL", "LSR", "ROL", "ROR")]
BRANCHES = ("BEQ", "BNE", "BCC", "BCS", "BMI", "BPL", "BVC", "BVS")


def test_conditions_hold_where_concrete_runs_branch():
    """Random straight code: each condition is what the branch then does."""
    rng = random.Random(6502)
    for _ in range(600):
        mem, pc, starts, cell = bytearray(rng.randbytes(0x10000)), 0x1000, [], 0x2000
        for mn, mode in [*rng.choices(BODY, k=8), (rng.choice(BRANCHES), "rel")]:
            starts.append(pc)
            mem[pc] = OPCODE[mn, mode]
            if mode.startswith("abs"):
                mem[pc + 1 : pc + 3] = cell.to_bytes(2, "little")
                cell += 0x100
            pc += isa.length(mem[pc])
        mem[pc - 1] = 0x20
        (got,) = conditions(mem, starts)[starts[-1]]
        cpu = PcodeMPU(memory=bytearray(mem), pc=0x1000)
        cpu.a, cpu.x, cpu.y, cpu.p, cpu.sp = *rng.randbytes(3), rng.choice([0x20, 0xE3]), 0xFF
        regs = _registers(cpu)
        seen = {}
        while cpu.pc != starts[-1]:
            seen[cpu.pc] = _registers(cpu)
            cpu.step()
        cpu.step()
        assert (cpu.pc != pc) == _holds(got, mem, regs, seen)


def _registers(cpu):
    flags = {f: int(cpu.p & b > 0) for f, b in (("C", 1), ("Z", 2), ("V", 0x40), ("N", 0x80))}
    return {"A": cpu.a, "X": cpu.x, "Y": cpu.y, **flags}


def _holds(got, mem, regs, seen):
    """Whether ``got`` holds of a run whose registers each instruction found are
    ``seen``."""

    def concrete(e):
        if e[0] == "load":
            at = e[2] + (seen[e[3]]["X"] if e[1] == "absx" else 0)
            return ("const", mem[at])
        if e[0] == "reg":
            return ("const", seen[e[2]][e[1]])
        return (e[0], *(concrete(x) if isinstance(x, tuple) else x for x in e[1:]))

    left, right = (_value(concrete(e), regs) for e in (got.left, got.right))
    return {"==": left == right, "!=": left != right, "<": left < right, ">=": left >= right}[
        got.relation
    ]


VAR = ("load", "abs", 0x7164, None)


def defined(src, given=None, **kw):
    """``(Definitions, labels)`` of ``src``, ``given`` by label."""
    mem, starts, at = listing(src)
    given = {at[name]: held for name, held in (given or {}).items()}
    return Definitions(mem, starts, given=given, **kw), at


def test_definitions_reach_any_instruction():
    code, at = defined("""
start: LDX $1234
       BEQ on
two:   LDX #1
on:    STX $1300
       TXA
use:   STA $1301
end:
""")
    assert code.reach(at["on"], "X") == [at["start"], at["two"]]
    either = ("any", ("load", "abs", 0x1234, at["start"]), ("const", 1))
    assert code.value(at["on"], "X") == code.value(at["use"], "A") == either
    assert code.reach(at["on"], "Y") == [None] and code.value(at["on"], "Y") == ("in", "Y")


def test_a_compare_no_branch_reads_has_its_condition():
    code, at = defined("LDA $1234\nset: CMP #5\nRTS\nend:")
    held = ("load", "abs", 0x1234, 0x1000)
    assert code.condition(at["set"], "C") == (at["set"], held, ">=", ("const", 5))
    assert code.condition(at["set"], "Z") == (at["set"], held, "==", ("const", 5))
    assert code.condition(at["set"], "Z", 0) == (at["set"], held, "!=", ("const", 5))


@pytest.mark.parametrize(
    "src",
    ["start: NOP\nat: CPX #1\nbranch: BEQ end\nend:", "LDX #3\nat: CPX #1\nbranch: BEQ end\nend:"],
)
def test_a_given_value_replaces_what_reaches_its_address(src):
    code, at = defined(src, {"at": {"X": VAR}})
    for pc in (at["at"], at["branch"]):
        assert code.reach(pc, "X") == [("given", at["at"])] and code.value(pc, "X") == VAR
    assert code.reach(at["at"], "A") == [None]
    assert code.reach(0x1000, "X") == [None]
    got = conditions(code.mem, code.starts, given={at["at"]: {"X": VAR}})
    assert got == {at["branch"]: ((at["at"], VAR, "==", ("const", 1)),)}


def test_a_given_value_is_overwritten_and_read_by_its_own_instruction():
    code, at = defined("at: INX\nnext: STX $1300\nend:", {"at": {"X": VAR}})
    assert code.reach(at["next"], "X") == [at["at"]]
    assert code.value(at["next"], "X") == ("+", VAR, ("const", 1))


def test_a_given_value_in_a_loop_holds_each_time_round():
    code, at = defined("LDX #3\nat: STX $1300\nDEX\nBNE at\nout: RTS\nend:", {"at": {"X": VAR}})
    assert code.value(at["at"], "X") == VAR
    assert code.value(at["out"], "X") == ("-", VAR, ("const", 1))


def test_a_given_value_joins_another_definition():
    src = "BEQ at\ntwo: LDX #1\nJMP on\nat: NOP\non: STX $1300\nend:"
    code, at = defined(src, {"at": {"X": VAR}})
    assert code.reach(at["on"], "X") == [at["two"], ("given", at["at"])]
    assert code.value(at["on"], "X") == ("any", ("const", 1), VAR)


@pytest.mark.parametrize("body, held", [("LDA #1", VAR), ("LDX #1", None)])
def test_a_given_value_outlives_a_call_that_does_not_write_it(body, held):
    src = f"at: NOP\ncall: JSR sub\non: STX $1300\nRTS\nsub: {body}\nRTS\nend:"
    code, at = defined(src, {"at": {"X": VAR}})
    assert code.value(at["on"], "X") == (held or ("call", at["sub"], "X", at["call"]))
    assert code.value(at["sub"], "X") == ("in", "X")


def test_a_given_value_at_a_callee_or_a_flag():
    src = "LDX #1\nJSR sub\nRTS\nsub: STX $1300\nbranch: BCS end\nend:"
    held = {"sub": {"X": VAR, "C": ("in", "C")}}
    code, at = defined(src, held)
    assert code.value(at["sub"], "X") == VAR
    assert code.branch(at["branch"]) == ((("given", at["sub"]), ("in", "C"), "!=", ZERO),)


def test_named_targets_of_a_jump_replace_its_operand():
    src = "LDX #1\ngo: JMP end\non: STX $1300\nend:"
    code, at = defined(src)
    assert code.value(at["on"], "X") == ("in", "X")
    code = Definitions(code.mem, code.starts, jumps={at["go"]: [at["on"]]})
    assert code.value(at["on"], "X") == ("const", 1)


def test_a_callee_left_by_a_patched_branch_may_write_any_register():
    src = "LDX #1\ncall: JSR sub\non: STX $1300\nRTS\nsub: BEQ out\nout: RTS\nend:"
    code, at = defined(src)
    assert code.value(at["on"], "X") == ("const", 1)
    code = Definitions(code.mem, code.starts, patched=[at["sub"] + 1])
    assert code.value(at["on"], "X") == ("call", at["sub"], "X", at["call"])


LOAD = ("load", "abs", 0x7164, 0x1000)


@pytest.mark.parametrize(
    "steps, want",
    [
        ("++", ("+", LOAD, ("const", 2))),
        ("+--", ("-", LOAD, ("const", 1))),
        ("+-", LOAD),
        ("+" * 0xFF, ("-", LOAD, ("const", 1))),
    ],
)
def test_folding_sums_steps(steps, want):
    expr = LOAD
    for sign in steps:
        expr = (sign, expr, ("const", 1))
    assert fold(expr) == want
    assert fold(("&", expr, ("const", 0xFF))) == want
    assert fold(("==", ("any", expr, want), ZERO)) == ("==", want, ZERO)


def test_folding_leaves_the_rest():
    for expr in (("+", LOAD, LOAD), ("&", LOAD, ("const", 1)), ("any", LOAD, ZERO)):
        assert fold(expr) == expr


@pytest.mark.parametrize(
    "relation, holds", [("==", False), ("!=", True), ("<", True), (">=", False)]
)
def test_a_condition_on_constants_holds_or_not(relation, holds):
    masked = ("&", ("const", 1), ("const", 0xFF))
    test = Condition(None, masked, relation, ("const", 2))
    assert test.holds() is None and test.folded().holds() is holds
    assert Condition(None, LOAD, relation, ZERO).holds() is None


@pytest.mark.parametrize(
    "src, want",
    [
        ("LDA $1234\nat: CMP #2\nend:", {("at", 2, 0x1234, "at", 0xFF)}),
        ("LDA $12\nAND #15\nTAX\nat: CPX #2\nend:", {("at", 2, 0x12, "at", 15)}),
        (
            "LDA $1234\nBNE at\nLDA $1235\nat: CMP #2\nend:",
            {("at", 2, 0x1234, "at", 0xFF), ("at", 2, 0x1235, "at", 0xFF)},
        ),
        ("LDA $1234\nBNE at\nLDA #1\nat: CMP #2\nend:", set()),
        ("LDA $1234,X\nat: CMP #2\nend:", set()),
        ("LDA $1234\nASL A\nat: CMP #2\nend:", set()),
        (
            "a: LDX #0\nLDA $1235\nBEQ on\nb: LDX #2\non: TXA\nTAY\nat: STY $1234\nend:",
            {("a", 0, 0x1234, "at", 0xFF), ("b", 2, 0x1234, "at", 0xFF)},
        ),
        ("LDX #3\nat: STX $1234,Y\nend:".replace("STX", "STA"), set()),
        ("a: LDX #3\non: TXA\nTAX\nat: STX $12\nBNE on\nend:", {("a", 3, 0x12, "at", 0xFF)}),
    ],
)
def test_constants_that_meet_a_variable(src, want):
    code, at = defined(src)
    names = {pc: name for name, pc in at.items()}
    got = [(names[c.pc], c.value, c.variable, names[c.site], c.mask) for c in code.constants()]
    assert set(got) == want and len(got) == len(want)


@pytest.mark.parametrize("cell, left", [("load", {"cmp"}), ("cmp", {"sta"}), ("sta", {"cmp"})])
def test_a_patched_operand_meets_nothing(cell, left):
    src = "LDX $1234\ncmp: CPX #2\nload: LDA #3\nsta: STA $1235\nend:"
    _, _, at = listing(src)
    code, _ = defined(src, patched=[at[cell] + 1])
    assert {c.site for c in code.constants()} == {at[name] for name in left}


def test_a_switch():
    src = """
LDA $1234
one: CMP #1
a: BEQ $1040
LDA $1234
CMP #2
b: BEQ $1041
CMP #3
c: BEQ $1042
end:"""
    code, at = defined(src)
    cases = tuple((k, at[n], 0x103F + k) for k, n in enumerate("abc", 1))
    assert code.switches() == {at["one"]: Switch(0x1234, cases, at["end"])}


def test_a_switch_whose_tests_jump_on():
    src = """
LDX $1234
one: CPX #1
a: BNE two
LDA #7
JMP end
two: CPX #0
b: BNE end
LDA #8
end:"""
    code, at = defined(src)
    got = code.switches()[at["one"]]
    assert got.variable == 0x1234 and got.default == at["end"]
    assert got.cases == ((1, at["a"], at["a"] + 2), (0, at["b"], at["b"] + 2))


@pytest.mark.parametrize(
    "second",
    [
        "CMP #2\nBNE $1040",
        "BNE end\nCMP #2\nBEQ $1040",
        "CMP #1\nBEQ $1040",
        "CMP #2\nBCS $1040",
        "CMP $1236\nBEQ $1040",
        "LDA $1235\nCMP #2\nBEQ $1040",
        "RTS\nLDA $1234\nCMP #2\nBEQ $1040",
        "JMP ($1300)\nLDA $1234\nCMP #2\nBEQ $1040",
    ],
)
def test_no_switch(second):
    """Another test, a repeated value, another variable or no way from one to the next."""
    code, _ = defined(f"LDA $1234\nCMP #1\nBEQ $1040\n{second}\nend:")
    assert not code.switches()


def test_a_switch_has_no_patched_branch():
    src = "LDA $1234\nCMP #1\na: BEQ $1040\nCMP #2\nBEQ $1040\nend:"
    code, at = defined(src)
    assert code.switches()
    assert not defined(src, patched=[at["a"] + 1])[0].switches()
