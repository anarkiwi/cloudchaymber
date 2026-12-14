"""The 6510 SLEIGH module under icicle-emu against ``PcodeVM`` and ``_native.Cpu``, a step each.

``CLOUDCHAYMBER_SLEIGH`` names the built module's directory and ``CLOUDCHAYMBER_ICICLE`` the
``icicle-6510`` binary (``tests/icicle``). ``python tests/sleigh.py [OPCODE ...]`` prints each
disagreement with a minimal state.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

from cloudchaymber import _native
from cloudchaymber.isa import OPCODES, lift, pack_status
from cloudchaymber.vm import JAM, PcodeVM

#: The fields compared: B is no register of the 6510, only a bit of the status byte it pushes.
FIELDS = ("exit", "pc", "a", "x", "y", "s", "n", "v", "d", "i", "z", "c", "mem")
#: The register file index of each flag of an outcome.
FLAG_REG = {"n": 14, "v": 13, "b": 12, "d": 11, "i": 10, "z": 9, "c": 8}
#: The bytes sampled operands and registers favour.
EDGES = (0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF)
#: Where sampled instructions start: above the zero page and stack, below the vectors' page.
PCS = (0x0200, 0xFF00)
#: The register file's A, X, Y and SP indices.
REGS = (0, 1, 2, 3)
#: A dynamic branch destination whose expression icicle-emu's parser does not accept.
_INDIRECT = re.compile(r"\b(goto|call|return)\s*\[\s*([^\]]*?[^\w\s\]][^\]]*?)\s*\]\s*;")


class Case(NamedTuple):
    """A register file (``cloudchaymber``'s layout), a PC and the bytes patched over the base
    memory, ``{address: byte}``."""

    reg: tuple
    pc: int
    patches: dict


class Outcome(NamedTuple):
    """One step's exit, next PC, registers (the stack pointer as its 16-bit address), flags and
    the bytes it changed, ``{address: byte}``."""

    exit: str
    pc: int
    a: int
    x: int
    y: int
    s: int
    n: int
    v: int
    b: int
    d: int
    i: int
    z: int
    c: int
    mem: dict


def prepare(src, dst):
    """Copy the module in ``src`` to ``dst``, assigning each dynamic branch destination that is
    an expression to a local first; ``dst``'s ``.ldefs``."""
    dst = Path(dst)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    count = 0

    def local(m):
        nonlocal count
        count += 1
        name = "icicle_dst%d" % count
        return "local %s:2 = %s; %s [%s];" % (name, m.group(2), m.group(1), name)

    for path in sorted(dst.iterdir()):
        if path.suffix in (".slaspec", ".sinc"):
            path.write_text(_INDIRECT.sub(local, path.read_text()))
    (ldefs,) = dst.glob("*.ldefs")
    return ldefs


def _byte(rng):
    pick = rng.randrange(4)
    if pick == 0:
        return rng.choice(EDGES)
    if pick == 1:
        return rng.randrange(10) << 4 | rng.randrange(10)
    return rng.randrange(256)


def sample(rng, op, count):
    """A random base memory and ``count`` cases of ``op`` whose registers and operand bytes
    favour :data:`EDGES` and packed BCD, each with its own random zero page and stack."""
    base = rng.randbytes(0x10000)
    cases = []
    for _ in range(count):
        reg = [0] * 16
        for i in REGS:
            reg[i] = _byte(rng)
        for i in FLAG_REG.values():
            reg[i] = rng.randrange(2)
        pc = rng.randrange(*PCS)
        patches = dict(enumerate(rng.randbytes(0x200)))
        patches.update({pc: op, pc + 1: _byte(rng), pc + 2: _byte(rng)})
        cases.append(Case(tuple(reg), pc, patches))
    return base, cases


def memory(base, case):
    mem = bytearray(base)
    for addr, byte in case.patches.items():
        mem[addr] = byte
    return mem


def _outcome(pc, reg, before, after):
    changed = np.flatnonzero(np.frombuffer(before, np.uint8) != np.frombuffer(after, np.uint8))
    writes = {int(a): after[a] for a in changed}
    flags = {f: reg[i] for f, i in FLAG_REG.items()}
    return Outcome("ok", pc, reg[0], reg[1], reg[2], 0x100 | reg[3], mem=writes, **flags)


def run_vm(base, case):
    """``case`` stepped by ``PcodeVM``; a JAM stays at its PC."""
    mem = memory(base, case)
    vm = PcodeVM(bytearray(mem))
    vm.reg[:] = case.reg
    vm.dummies = False
    if mem[case.pc] in JAM:
        return _outcome(case.pc, vm.reg, mem, vm.mem)
    return _outcome(vm.step(case.pc, {}, lift), vm.reg, mem, vm.mem)


def run_native(base, case):
    """``case`` stepped by ``_native.Cpu``; a JAM stays at its PC."""
    mem = memory(base, case)
    cpu = _native.Cpu(list(case.reg), case.pc)
    after = bytearray(mem)
    if mem[case.pc] in JAM:
        return _outcome(case.pc, cpu.reg, mem, after)
    cpu.step(after)
    return _outcome(cpu.pc, cpu.reg, mem, after)


def _request(case):
    reg = case.reg
    status = pack_status(reg, 0x20 | reg[FLAG_REG["b"]] << 4)
    head = bytes((reg[0], reg[1], reg[2], reg[3], status)) + struct.pack("<H", case.pc)
    body = b"".join(struct.pack("<HB", a, b) for a, b in sorted(case.patches.items()))
    return b"S" + head + struct.pack("<H", len(case.patches)) + body


def _parse(line):
    words = line.split()
    if len(words) < 13:
        return Outcome(line.strip(), *([-1] * 12), mem={})
    nums = [int(w, 16) for w in words[1:13]]
    mem = dict(tuple(int(v, 16) for v in w.split("=")) for w in words[13:])
    return Outcome(words[0], *nums, mem=mem)


class Icicle:
    """The ``icicle-6510`` harness over the module whose ``.ldefs`` is ``ldefs``."""

    def __init__(self, harness, ldefs):
        self.cmd = [str(harness), str(ldefs)]

    def run(self, base, cases):
        """Each of ``cases`` stepped from ``base``."""
        data = b"M" + bytes(base) + b"".join(map(_request, cases))
        out = subprocess.run(self.cmd, input=data, capture_output=True, check=True).stdout
        lines = out.decode().splitlines()
        assert len(lines) == len(cases), lines[-1:]
        return [_parse(line) for line in lines]


def differ(a, b):
    """The fields on which outcomes ``a`` and ``b`` disagree."""
    return frozenset(f for f in FIELDS if getattr(a, f) != getattr(b, f))


def shrink(icicle, base, case, fields):
    """``case`` with its base memory, registers, flags and operand bytes zeroed wherever the
    disagreement on ``fields`` stays; ``(base, case)``."""

    def same(b, c):
        return differ(icicle.run(b, [c])[0], run_vm(b, c)) == fields

    zero = bytes(0x10000)
    bare = case._replace(patches={case.pc + n: case.patches[case.pc + n] for n in range(3)})
    if same(zero, bare):
        base, case = zero, bare
    for i in REGS + tuple(FLAG_REG.values()):
        if case.reg[i]:
            reg = list(case.reg)
            reg[i] = 0
            trial = case._replace(reg=tuple(reg))
            if same(base, trial):
                case = trial
    for addr in (case.pc + 1, case.pc + 2):
        if case.patches[addr]:
            trial = case._replace(patches={**case.patches, addr: 0})
            if same(base, trial):
                case = trial
    return base, case


def describe(base, case):
    """``case`` as text: its PC, instruction bytes, registers and set flags, and ``mem=0`` when
    the rest of memory is zero."""
    reg = case.reg
    insn = " ".join("%02X" % case.patches[case.pc + n] for n in range(3))
    flags = "".join(f.upper() for f, i in FLAG_REG.items() if reg[i]) or "-"
    head = "%04X: %s  A=%02X X=%02X Y=%02X S=%02X %s" % (
        case.pc,
        insn,
        reg[0],
        reg[1],
        reg[2],
        reg[3],
        flags,
    )
    return head + ("" if any(base) or len(case.patches) > 3 else "  mem=0")


def mismatches(icicle, op, count, seed=0):
    """``op``'s base memory and every case where icicle and the templates disagree, with the
    fields and both outcomes; the templates' two executors must agree with each other."""
    rng = random.Random(seed << 8 | op)
    base, cases = sample(rng, op, count)
    out = []
    for case, got in zip(cases, icicle.run(base, cases)):
        want = run_vm(base, case)
        assert want == run_native(base, case), case
        fields = differ(got, want)
        if fields:
            out.append((case, fields, got, want))
    return base, out


def main(argv=None):
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("opcodes", nargs="*", type=lambda s: int(s, 16))
    ap.add_argument("--count", type=int, default=256)
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as work:
        icicle = Icicle(
            os.environ["CLOUDCHAYMBER_ICICLE"],
            prepare(os.environ["CLOUDCHAYMBER_SLEIGH"], work),
        )
        for op in tqdm(args.opcodes or range(256), file=sys.stderr):
            base, found = mismatches(icicle, op, args.count)
            seen = set()
            for case, fields, _got, _want in found:
                if fields in seen:
                    continue
                seen.add(fields)
                b, c = shrink(icicle, base, case, fields)
                got, want = icicle.run(b, [c])[0], run_vm(b, c)
                tqdm.write(
                    "%02X %-4s %-5s %s  %s\n   sleigh %s\n   templ  %s"
                    % (
                        op,
                        *OPCODES[op],
                        ",".join(sorted(fields)),
                        describe(b, c),
                        {f: getattr(got, f) for f in sorted(fields)},
                        {f: getattr(want, f) for f in sorted(fields)},
                    )
                )


if __name__ == "__main__":
    main()
