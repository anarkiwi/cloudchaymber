"""``cloudchaymber.vm``: the P-Code interpreter against the reference interpreter
(``_native.Cpu``), its control flow, drivers, self-modification and bus accesses."""

import random

import pytest
from runs import REGS, random_state

from cloudchaymber import _native
from cloudchaymber.isa import OPCODES, lift, template
from cloudchaymber.vm import (
    JAM,
    PcodeMPU,
    PcodeVM,
    pack_status,
    run_irq,
    run_irq_driven,
    run_sub,
    unpack_status,
    vector,
)

PC = 0x1234


def image(prog, org=0x1000):
    """A zeroed address space with ``prog`` at ``org``."""
    m = bytearray(0x10000)
    m[org : org + len(prog)] = prog
    return m


def step(mem, pc, a=0, x=0, y=0, sp=0xFF, p=0x20):
    """A ``PcodeVM`` over ``mem`` after one instruction at ``pc`` from the registers given."""
    vm = PcodeVM(mem)
    vm.reg[0], vm.reg[1], vm.reg[2], vm.reg[3] = a, x, y, sp
    unpack_status(p, vm.reg)
    vm.step(pc, {}, lift)
    return vm


@pytest.mark.parametrize("dummies", [True, False])
@pytest.mark.parametrize(
    "op", [op for op in range(256) if template(op).ctrl[0] != "jam"], ids="{:02X}".format
)
def test_a_step_is_the_reference_interpreter_s(op, dummies):
    """From random registers and memory, one instruction's next PC, registers, memory and
    cycles are the reference interpreter's, with or without the dummy bus accesses."""
    rng = random.Random(op)
    for _ in range(4):
        reg, mem = random_state(rng, op, PC)
        cpu = _native.Cpu(list(reg), PC)
        want = bytearray(mem)
        cpu.step(want)
        vm = PcodeVM(mem)
        vm.reg[:] = reg
        vm.dummies = dummies
        assert vm.step(PC, {}, lift) == cpu.pc
        assert [vm.reg[i] for i in REGS] == [cpu.reg[i] for i in REGS]
        assert vm.mem == want and vm.cycles == cpu.cycles


def test_status_packs_and_unpacks_the_flags():
    reg = unpack_status(0xC3, [0] * 16)
    assert [reg[i] for i in (8, 9, 10, 11, 13, 14)] == [1, 1, 0, 0, 1, 1]
    assert pack_status(reg) == 0xC3 and pack_status(reg, 0x30) == 0xF3


def _vm(prog, org=0x1000):
    return PcodeVM(image(prog, org))


def _vm(prog, org=0x1000):
    return PcodeVM(image(prog, org))


def test_jsr_rts_roundtrip():
    # JSR $1010 ; (sub: LDA #$07; STA $C400; RTS) ; then STA $C401
    mem = bytearray(0x10000)
    mem[0x1000:0x1006] = bytes([0x20, 0x10, 0x10, 0x8D, 0x01, 0xC4])
    mem[0x1010:0x1016] = bytes([0xA9, 0x07, 0x8D, 0x00, 0xC4, 0x60])
    vm = PcodeVM(mem)
    run_sub(vm, 0x1000, {}, lift)
    assert vm.mem[0xC400] == 0x07


def test_jmp_indirect():
    # JMP ($00F0) with pointer -> $1020 (LDA #$01; STA $C400; RTS)
    vm = _vm(bytes([0x6C, 0xF0, 0x00]))
    vm.mem[0x00F0] = 0x20
    vm.mem[0x00F1] = 0x10
    vm.mem[0x1020:0x1026] = bytes([0xA9, 0x01, 0x8D, 0x00, 0xC4, 0x60])
    run_sub(vm, 0x1000, {}, lift)
    assert vm.mem[0xC400] == 0x01


def test_brk_vectors_and_pushes_frame():
    # BRK sets I, pushes return+status, and jumps through the $FFFE vector.
    vm = _vm(bytes([0x00]))  # BRK at $1000
    vm.mem[0xFFFE] = 0x30
    vm.mem[0xFFFF] = 0x10
    sp0 = vm.reg[3]
    nxt = vm.step(0x1000, {}, lift)
    assert nxt == 0x1030  # vectored through $FFFE
    assert vm.reg[10] == 1  # I set
    assert vm.reg[3] == (sp0 - 3) & 0xFF  # 2 return bytes + status pushed


def test_rti_restores_status_and_returns():
    # RTI pops status then the return address.
    vm = _vm(bytes([0x40]), org=0x1030)  # RTI
    # push status (all flags clear) then return address $1002
    vm.mem[0x1FF] = 0x10
    vm.mem[0x1FE] = 0x02
    vm.mem[0x1FD] = 0x20  # status: only the unused bit set -> C/Z/I/... = 0
    vm.reg[3] = 0xFC
    vm.reg[10] = 1  # I currently set
    nxt = vm.step(0x1030, {}, lift)
    assert nxt == 0x1002
    assert vm.reg[10] == 0  # I restored from the popped status


def test_jam_halts():
    vm = _vm(bytes([0x02]))
    with pytest.raises(RuntimeError, match="JAM"):
        vm.step(0x1000, {}, lift)


def test_self_modifying_code_relifts():
    # cache is keyed by (pc, bytes); rewriting the operand must re-lift.
    vm = _vm(bytes([0xA9, 0x11]))  # LDA #$11
    cache = {}
    vm.step(0x1000, cache, lift)
    assert vm.reg[0] == 0x11
    vm.mem[0x1001] = 0x22  # self-modify the immediate operand
    vm.step(0x1000, cache, lift)
    assert vm.reg[0] == 0x22
    assert len(cache) == 2  # two distinct (pc, bytes) records


def test_run_irq_handler_unwinds_on_rti():
    # handler: LDA #$05; STA $C404; RTI  -- run_irq must return after the RTI
    vm = _vm(bytes([0xA9, 0x05, 0x8D, 0x04, 0xC4, 0x40]), org=0x2000)
    run_irq(vm, 0x2000, {}, lift)
    assert vm.mem[0xC404] == 0x05  # handler ran and stored


def test_run_irq_driven_fires_source():
    # one source raising its flag at $C00D; the handler reads it and stores it, then RTI.
    handler = 0x3000
    vm = _vm(
        bytes([0xAD, 0x0D, 0xC0, 0x8D, 0x05, 0xC4, 0x40]), org=handler
    )  # LDA $C00D;STA $C405;RTI

    def enter(machine):
        machine.mem[0xC00D] = 0x81

    sources = [{"period": 20000, "next": 100, "enter": enter}]
    run_irq_driven(vm, handler, 5000_0, sources, {}, lift)
    assert vm.mem[0xC405] == 0x81  # handler observed the raised source


def _chain_vm():
    # A: INC $0400; vector <- B; RTI.  B: INC $0401; vector <- A; RTI.
    def handler(counter, nxt_hi):
        return bytes(
            [0xEE, counter, 0x04, 0xA9, 0, 0x8D, 0xFE, 0xFF, 0xA9, nxt_hi, 0x8D, 0xFF, 0xFF, 0x40]
        )

    vm = _vm(handler(0x00, 0x31), org=0x3000)
    vm.mem[0x3100:0x310E] = handler(0x01, 0x30)
    vm.mem[0xFFFE], vm.mem[0xFFFF] = 0x00, 0x30
    return vm


@pytest.mark.parametrize(
    "handler,counts",
    [(vector(0xFFFE), (3, 2)), (0x3000, (5, 0))],
    ids=["follows-rewritten-vector", "fixed-handler-ignores-vector"],
)
def test_run_irq_driven(handler, counts):
    """A vector handler follows the chain's rewrites of $FFFE, alternating the two handlers;
    a fixed handler address runs the first handler every time."""
    vm = _chain_vm()
    sources = [{"period": 20000, "next": 100, "enter": lambda m: None}]
    run_irq_driven(vm, handler, 100_000, sources, {}, lift)
    assert (vm.mem[0x0400], vm.mem[0x0401]) == counts


def test_run_irq_resolves_vector_at_entry():
    vm = _chain_vm()
    for _ in range(3):
        run_irq(vm, vector(0xFFFE), {}, lift)
    assert (vm.mem[0x0400], vm.mem[0x0401]) == (2, 1)
    assert vector(0xFFFE)(vm) == 0x3100


def _run1(prog, org=0x1000, **regs):
    return step(image(prog, org), org, **regs)


def test_arr_ror_after_and():
    # ARR #imm: A = ror(A & imm); C = bit6, V = bit6 ^ bit5
    a, imm = 0xFF, 0xFF
    vm = _run1(bytes([0x6B, imm]), a=a, p=0x20)  # C=0
    r = (a & imm) >> 1  # carry-in 0
    assert vm.reg[0] == r
    assert vm.reg[8] == ((r >> 6) & 1)
    assert vm.reg[13] == (((r >> 6) & 1) ^ ((r >> 5) & 1))


def test_sha_abs_y_and_indirect_y():
    # SHA abs,y ($9F): mem[base+Y] = A & X & (high(base)+1)
    base, y, a, x = 0x6300, 0x04, 0xFF, 0xFF
    vm = _run1(bytes([0x9F, base & 0xFF, base >> 8]), a=a, x=x, y=y)
    assert vm.mem[base + y] == (a & x & (((base >> 8) + 1) & 0xFF))
    # SHA (zp),y ($93): pointer from zero page
    vm2 = _vm(bytes([0x93, 0x80]))
    vm2.mem[0x80] = 0x00
    vm2.mem[0x81] = 0x62  # pointer -> $6200
    vm2.reg[0], vm2.reg[1], vm2.reg[2] = 0xFF, 0xFF, 0x04
    vm2.step(0x1000, {}, lift)
    assert vm2.mem[0x6204] == (0xFF & 0xFF & ((0x62 + 1) & 0xFF))


@pytest.mark.parametrize(
    "op,base,regs,at,value,sp",
    [
        (0x9C, 0x7000, {"x": 0x03, "y": 0xFF}, 0x03, 0xFF, None),
        (0x9B, 0x8000, {"a": 0xF0, "x": 0x3C, "y": 0x02}, 0x02, 0xF0 & 0x3C, 0xF0 & 0x3C),
    ],
    ids=["shy-abs-x", "tas-sets-sp-and-stores"],
)
def test_store_and_high_plus_one(op, base, regs, at, value, sp):
    """SHY abs,X stores ``Y & (high(base)+1)`` at ``base+X``; TAS abs,Y sets ``SP = A & X``
    and stores ``A & X & (high(base)+1)`` at ``base+Y``."""
    vm = _run1(bytes([op, base & 0xFF, base >> 8]), **regs)
    assert sp is None or vm.reg[3] == sp
    assert vm.mem[base + at] == (value & (((base >> 8) + 1) & 0xFF))


def test_every_opcode_lifts():
    # the table is dense (all 256 NMOS bytes defined); lifting any byte must
    # produce a record, never a silent skip. Unknown bytes are a hard error.
    assert len(OPCODES) == 256
    mem = bytearray(0x10000)
    for op in range(256):
        mem[0x1000] = op
        rec = lift(mem, 0x1000)
        assert rec["len"] in (1, 2, 3) and "ctrl" in rec


class _Bus(PcodeVM):
    """A VM that logs its memory accesses as ``(address, is_write)``."""

    __slots__ = ("log",)

    def __init__(self, mem):
        super().__init__(mem)
        self.log = []

    def _rd(self, addr, sz):
        self.log.append((addr, False))
        return PcodeVM._rd(self, addr, sz)

    def _wr(self, addr, val, sz):
        self.log.append((addr, True))
        PcodeVM._wr(self, addr, val, sz)


# code, X, Y, the accesses with the dummy ones, the accesses without
R_, W_ = False, True
BUS = {
    "lda_absx_cross": (
        [0xBD, 0xFF, 0x10],
        1,
        0,
        [(0x1000, R_), (0x1100, R_)],
        [(0x1100, R_)],
    ),
    "lda_absx_same_page": ([0xBD, 0x00, 0x10], 1, 0, [(0x1001, R_)], [(0x1001, R_)]),
    "sta_absx_same_page": ([0x9D, 0x00, 0x10], 1, 0, [(0x1001, R_), (0x1001, W_)], [(0x1001, W_)]),
    "inc_absx_cross": (
        [0xFE, 0xFF, 0x10],
        1,
        0,
        [(0x1000, R_), (0x1100, R_), (0x1100, W_), (0x1100, W_)],
        [(0x1100, R_), (0x1100, W_)],
    ),
    "inc_zp": ([0xE6, 0x10], 0, 0, [(0x10, R_), (0x10, W_), (0x10, W_)], [(0x10, R_), (0x10, W_)]),
    "nop": ([0xEA], 0, 0, [(0x1001, R_)], []),
    "bne_taken_cross": ([0xD0, 0x80], 0, 0, [(0x1002, R_), (0x1082, R_)], []),
}


@pytest.mark.parametrize("dummies", [True, False])
@pytest.mark.parametrize("name", sorted(BUS))
def test_dummy_accesses_are_the_vms_to_make(name, dummies):
    code, x, y, with_dummies, without = BUS[name]
    vm = _Bus(image(bytes(code)))
    vm.dummies = dummies
    vm.reg[1], vm.reg[2] = x, y
    vm.step(0x1000, {}, lift)
    assert vm.log == (with_dummies if dummies else without)


class _LoggedVM(PcodeVM):
    """A VM logging its data accesses ``(address, is_write)``, as a coverage VM observes them."""

    __slots__ = ("log",)

    def __init__(self, mem):
        super().__init__(mem)
        self.log = []

    def _rd(self, addr, sz):
        self.log += [((addr + i) & 0xFFFF, False) for i in range(sz)]
        return PcodeVM._rd(self, addr, sz)

    def _wr(self, addr, val, sz):
        self.log += [((addr + i) & 0xFFFF, True) for i in range(sz)]
        PcodeVM._wr(self, addr, val, sz)

    def _push(self, val):
        self.log.append((0x100 + self.reg[3], True))
        PcodeVM._push(self, val)

    def _pull(self):
        self.log.append((0x100 + (self.reg[3] + 1 & 0xFF), False))
        return PcodeVM._pull(self)


class _LoggedMPU(PcodeMPU):
    VM = _LoggedVM


class _Memory:
    """A memory object that is neither a list nor a bytearray, holding its bytes in a dict."""

    def __init__(self, data):
        self.cells = dict(enumerate(data))

    def __getitem__(self, addr):
        return self.cells[addr]

    def __setitem__(self, addr, value):
        self.cells[addr] = value


def _loaded(cls, mem, reg, dummies=True):
    mpu = cls(_Memory(mem), pc=PC)
    mpu.bus_dummies = dummies
    mpu.a, mpu.x, mpu.y, mpu.sp = reg[:4]
    mpu.p = pack_status(reg)
    return mpu


@pytest.mark.parametrize(
    "op", [op for op in range(256) if template(op).ctrl[0] != "jam"], ids="{:02X}".format
)
def test_an_mpu_step_is_the_reference_interpreter_s(op):
    """On a memory object, one ``step`` leaves the reference interpreter's PC, registers,
    memory and cycles, making its data and stack accesses in its bus order, the dummy ones
    included (``BRK`` reads its vector off the memory, not through the VM's ``_rd``); without
    the dummies its accesses are the data accesses among them."""
    rng = random.Random(op + 512)
    for _ in range(4):
        reg, mem = random_state(rng, op, PC)
        cpu = _native.Cpu(list(reg), PC)
        want = bytearray(mem)
        pc, accesses = cpu.step_accesses(want)
        if op == 0x00:
            assert accesses[-2:] == [(0xFFFE, False), (0xFFFF, False)]
            accesses = accesses[:-2]
        mpu = _loaded(_LoggedMPU, mem, reg)
        assert mpu.step() is mpu and mpu.pc == pc and not mpu.jammed
        assert [mpu.a, mpu.x, mpu.y, mpu.sp] == cpu.reg[:4]
        assert mpu.p == cpu.status() | mpu.BREAK
        assert mpu.processorCycles == cpu.cycles
        assert bytes(mpu.memory[a] for a in range(0x10000)) == want
        assert mpu._vm.log == accesses
        bare = _loaded(_LoggedMPU, mem, reg, dummies=False)
        bare.step()
        it = iter(accesses)
        assert all(a in it for a in bare._vm.log) and bare.pc == pc


def test_an_mpu_skips_a_jam_and_takes_two_cycles():
    mpu = PcodeMPU(image(bytes([0x02, 0xA9, 0x07])), pc=0x1000)
    mpu.step()
    assert mpu.jammed and mpu.pc == 0x1001 and mpu.processorCycles == 2
    mpu.step()
    assert mpu.a == 7 and mpu.processorCycles == 4 and mpu.ProgramCounter() == 0x1003
    mpu.reset()
    assert not mpu.jammed and mpu.pc == 0x1000 and mpu.processorCycles == 0


def test_an_mpu_takes_interrupts_through_its_vectors():
    """An IRQ, unless I is set, and an NMI push the PC and the status with B clear, set I, take
    their vector and 7 cycles; RTI returns."""
    mem = image(bytes([0x40]), org=0x2000)
    mem[0xFFFE:0x10000] = bytes([0x00, 0x20])
    mem[0xFFFA:0xFFFC] = bytes([0x00, 0x20])
    mpu = PcodeMPU(mem, pc=0x1234)
    mpu.p = mpu.CARRY
    mpu.irq()
    assert (mpu.pc, mpu.sp, mpu.processorCycles) == (0x2000, 0xFC, 7)
    assert mem[0x1FF] == 0x12 and mem[0x1FE] == 0x34 and mem[0x1FD] == 0x21
    assert mpu.p & mpu.INTERRUPT
    mpu.irq()
    assert mpu.sp == 0xFC
    mpu.nmi()
    assert mpu.sp == 0xF9 and mpu.processorCycles == 14 and mem[0x1FA] == 0x25
    mpu.step()
    assert mpu.pc == 0x2000 and mpu.p & mpu.INTERRUPT
    mpu.step()
    assert mpu.pc == 0x1234 and mpu.p == mpu.CARRY | mpu.UNUSED | mpu.BREAK


def test_an_mpu_is_py65_s():
    """The py65 surface: its tables, masks, a reset from the reset vector, peeks and repr."""
    assert PcodeMPU.disassemble[0xA9] == ("LDA", "imm") and PcodeMPU.disassemble[0xB3] == (
        "LAX",
        "iny",
    )
    assert PcodeMPU.disassemble[0x02] == ("JAM", "imp") and 0x02 in JAM and len(JAM) == 12
    assert [PcodeMPU.cycletime[op] for op in (0x00, 0xA9, 0xB3, 0x20)] == [7, 2, 5, 6]
    assert [PcodeMPU.extracycles[op] for op in (0xA9, 0xBD, 0xB1, 0xD0, 0x9D)] == [0, 1, 1, 2, 0]
    assert PcodeMPU.instruct[0x10].__name__ == "inst_0x10"
    with pytest.raises(NotImplementedError):
        PcodeMPU.instruct[0x10](None)
    mpu = PcodeMPU()
    assert len(mpu.memory) == 0x10000 and mpu.memory[0x1234] == 0
    assert (mpu.byteMask, mpu.addrMask, mpu.addrHighMask, mpu.spBase) == (
        0xFF,
        0xFFFF,
        0xFF00,
        0x100,
    )
    mpu.memory[0xFFFC], mpu.memory[0xFFFD], mpu.memory[0xFFFF], mpu.memory[0] = 0x34, 0x12, 1, 2
    mpu.start_pc = None
    mpu.reset()
    assert mpu.pc == 0x1234 and mpu.WordAt(0xFFFF) == 0x0201 and mpu.ByteAt(0x1FFFF) == 1
    mpu.a, mpu.x, mpu.y, mpu.sp = 0x101, 2, 3, 0x1F4
    assert repr(mpu) == "       PC  AC XR YR SP NV-BDIZC\n6510: 1234 01 02 03 f4 00110000"
    assert mpu.bus_dummies
    mpu.bus_dummies = 0
    assert mpu._vm.dummies is False
