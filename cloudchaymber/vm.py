"""A Python P-Code interpreter and its control-flow drivers.

``PcodeVM`` executes the op lists of :func:`cloudchaymber.isa.lift` records against a flat
64 KiB address space, compiling each record once into a Python function; subclasses observe or
redirect its bus by overriding ``_rd``, ``_wr``, ``_push`` and ``_pull``. :func:`run_sub`,
:func:`run_irq` and :func:`run_irq_driven` drive a subroutine call, an interrupt handler and
interrupt-driven cadence as a 6510 would.
"""

from __future__ import annotations

from .isa import OPCODES, bus_only, lift, pack_status, template, unpack_status

__all__ = [
    "PcodeVM",
    "PcodeMPU",
    "JAM",
    "MODE_TOKEN",
    "run_sub",
    "run_irq",
    "run_irq_driven",
    "vector",
    "bus_only",
    "pack_status",
    "unpack_status",
]
_BINOP = {
    "INT_ADD": "+",
    "INT_SUB": "-",
    "INT_AND": "&",
    "INT_OR": "|",
    "INT_XOR": "^",
    "INT_LEFT": "<<",
}
_CMPOP = {"INT_EQUAL": "==", "INT_NOTEQUAL": "!=", "INT_LESS": "<", "INT_LESSEQUAL": "<="}


def _lhs(vn):
    sp, off, _sz = vn
    return ("r[%d]" if sp == "r" else "u[%d]") % off


def _rd_expr(vn):
    return str(vn[1]) if vn[0] == "c" else _lhs(vn)


def _emit_line(mn, out, ins):
    if mn == "STORE":
        return "wr(%s, %s, %d)" % (_rd_expr(ins[0]), _rd_expr(ins[1]), ins[1][2])
    if mn == "LOAD" and out is None:
        read = "rd(%s, 1)" % _rd_expr(ins[0])
        return read if len(ins) == 1 else "if %s: %s" % (_rd_expr(ins[1]), read)
    if mn == "LOAD":
        return "%s = rd(%s, %d)" % (_lhs(out), _rd_expr(ins[0]), out[2])
    lhs = _lhs(out)
    if mn in ("COPY", "INT_ZEXT"):
        return "%s = %s" % (lhs, _rd_expr(ins[0]))
    if mn == "INT_RIGHT":
        return "%s = %s >> %s" % (lhs, _rd_expr(ins[0]), _rd_expr(ins[1]))
    if mn in _BINOP:
        mask = (1 << (8 * out[2])) - 1
        return "%s = (%s %s %s) & %d" % (lhs, _rd_expr(ins[0]), _BINOP[mn], _rd_expr(ins[1]), mask)
    if mn in _CMPOP:
        return "%s = 1 if %s %s %s else 0" % (lhs, _rd_expr(ins[0]), _CMPOP[mn], _rd_expr(ins[1]))
    if mn == "INT_CARRY":
        mask0 = (1 << (8 * ins[0][2])) - 1
        return "%s = 1 if (%s + %s) > %d else 0" % (lhs, _rd_expr(ins[0]), _rd_expr(ins[1]), mask0)
    raise NotImplementedError(mn)


#: The py65 mode token of each addressing mode.
MODE_TOKEN = {
    "imm": "imm",
    "zp": "zpg",
    "zpx": "zpx",
    "zpy": "zpy",
    "abs": "abs",
    "absx": "abx",
    "absy": "aby",
    "indx": "inx",
    "indy": "iny",
    "acc": "acc",
    "impl": "imp",
    "rel": "rel",
    "ind": "ind",
}
#: The opcodes that lock the CPU up.
JAM = frozenset(op for op, (mn, _md) in OPCODES.items() if mn == "JAM")
_EXTRA = {None: 0, "ax": 1, "ay": 1, "iy": 1, "branch": 2}

# Register file indices: A X Y SP at 0..3, flags C Z I D B V N at 8..14.
_A, _X, _Y, _SP = 0, 1, 2, 3
_FC, _FZ, _FI, _FD, _FB, _FV, _FN = 8, 9, 10, 11, 12, 13, 14


class PcodeVM:
    """A 6510 over the 64 KiB ``mem``: registers ``reg`` (the P-Code register file), uniques
    ``uniq`` and the ``cycles`` run; ``step`` runs one instruction, lifting (``lifter``, such
    as :func:`cloudchaymber.isa.lift`) each ``(pc, bytes)`` once into ``cache``."""

    __slots__ = ("mem", "reg", "uniq", "cycles", "dummies")

    def __init__(self, mem_bytes):
        self.mem = bytearray(mem_bytes)
        self.reg = [0] * 16
        self.reg[3] = 0xFF
        self.uniq = {}
        self.cycles = 0
        # Whether the VM makes an instruction's dummy bus accesses (throw-away reads, RMW write).
        self.dummies = True

    def _rd(self, addr, sz):
        mem = self.mem
        if sz == 1:
            return mem[addr]
        val = 0
        for i in range(sz):
            val |= mem[(addr + i) & 0xFFFF] << (8 * i)
        return val

    def _wr(self, addr, val, sz):
        mem = self.mem
        for i in range(sz):
            mem[(addr + i) & 0xFFFF] = (val >> (8 * i)) & 0xFF

    def compile_record(self, rec):
        key = "_f" if self.dummies else "_d"
        f = rec.get(key)
        if f is not None:
            return f
        skip = frozenset() if self.dummies else bus_only(rec["ops"])
        lines = [
            _emit_line(mn, out, ins) for i, (mn, out, ins) in enumerate(rec["ops"]) if i not in skip
        ]
        src = "def _f(r,u,rd,wr):\n    " + ("\n    ".join(lines) or "pass") + "\n"
        ns = {}
        exec(src, ns)  # pylint: disable=exec-used
        f = rec[key] = ns["_f"]
        return f

    def _exec(self, rec):
        (rec.get("_f" if self.dummies else "_d") or self.compile_record(rec))(
            self.reg, self.uniq, self._rd, self._wr
        )

    def _resolve(self, rec):
        cyc = rec["cyc"]
        ctrl = rec["ctrl"]
        nxt = None
        if ctrl[0] == "br":
            _k, flag, pol, tgt, ft = ctrl
            if self.reg[flag[1]] == pol:
                cyc += 1
                if self.dummies:
                    self._rd(ft, 1)
                if (ft & 0xFF00) != (tgt & 0xFF00):
                    cyc += 1
                    if self.dummies:
                        self._rd((ft & 0xFF00) | (tgt & 0xFF), 1)
                nxt = tgt
            else:
                nxt = ft
        else:
            pen = rec["pen"]
            if pen is not None:
                k = pen[0]
                base = pen[1]
                if k == "iy":
                    base = self.mem[base] | (self.mem[(base + 1) & 0xFF] << 8)
                    idx = self.reg[2]
                elif k == "ax":
                    idx = self.reg[1]
                else:  # ay
                    idx = self.reg[2]
                if k != "branch" and (base & 0xFF00) != ((base + idx) & 0xFF00):
                    cyc += 1
        self.cycles += cyc
        return ctrl, nxt

    def step(self, pc, cache, lifter):
        """Run the instruction at ``pc``; its next PC. Besides its P-Code's accesses it reads
        the byte after a one-byte opcode first, a taken branch's next byte (and unfixed target
        on a page cross) and the address an ``RTS`` pulled, as the NMOS bus does; none of these
        dummy accesses is made when ``dummies`` is clear."""
        mem = self.mem
        k = (pc, mem[pc], mem[(pc + 1) & 0xFFFF], mem[(pc + 2) & 0xFFFF])
        rec = cache.get(k)
        if rec is None:
            if lifter is None:
                raise KeyError("cache miss at %04X (SMC needs a lifter)" % pc)
            rec = lifter(mem, pc)
            cache[k] = rec
        if self.dummies and rec["len"] == 1 and rec["ctrl"][0] != "jam":
            self._rd((pc + 1) & 0xFFFF, 1)
        self._exec(rec)
        ctrl, nxt = self._resolve(rec)
        t = ctrl[0]
        reg = self.reg
        if t == "next":
            return (pc + rec["len"]) & 0xFFFF
        if t == "br":
            return nxt
        if t == "jmp":
            return ctrl[1]
        if t == "jmpind":
            ptr = ctrl[1]
            lo = self._rd(ptr, 1)
            hi = self._rd((ptr & 0xFF00) | ((ptr + 1) & 0xFF), 1)
            return lo | (hi << 8)
        if t == "jsr":
            ret = (pc + rec["len"] - 1) & 0xFFFF
            self._push(ret >> 8)
            self._push(ret)
            return ctrl[1]
        if t == "rts":
            lo, hi = self._pull(), self._pull()
            if self.dummies:
                self._rd((hi << 8) | lo, 1)
            return ((hi << 8) | lo) + 1 & 0xFFFF
        if t == "rti":
            self._set_flags(self._pull())
            lo, hi = self._pull(), self._pull()
            return (hi << 8) | lo
        if t == "brk":
            ret = (pc + 2) & 0xFFFF
            self._push(ret >> 8)
            self._push(ret)
            self._push(self._status(brk=1))
            reg[10] = 1
            return mem[0xFFFE] | (mem[0xFFFF] << 8)
        raise RuntimeError("JAM at %04X" % pc)

    def _status(self, brk=0):
        return pack_status(self.reg, 0x20 | (brk or 0) << 4)

    def _set_flags(self, p):
        unpack_status(p, self.reg)

    def _push(self, val):
        """Push one byte to the stack (driver synthetic frames); subclass-overridable seam."""
        self.mem[0x100 + self.reg[3]] = val & 0xFF
        self.reg[3] = (self.reg[3] - 1) & 0xFF

    def _pull(self):
        self.reg[3] = (self.reg[3] + 1) & 0xFF
        return self.mem[0x100 + self.reg[3]]

    def _push_status(self):
        self._push(self._status())


_GUARD = 8_000_000


def run_sub(vm, pc, cache, lifter):
    """Run a subroutine to its balancing RTS (dummy-return convention)."""
    start = vm.reg[3]
    vm._push(0x00)
    vm._push(0x01)
    return _run_out(vm, pc, start, cache, lifter, "subroutine")


def _run_out(vm, pc, start, cache, lifter, what):
    """Step from ``pc`` until the stack climbs back to ``start``; the PC there."""
    reg = vm.reg
    n = 0
    while reg[3] < start:
        pc = vm.step(pc, cache, lifter)
        n += 1
        if n > _GUARD:
            raise RuntimeError("runaway %s at %04X" % (what, pc))
    return pc


def vector(addr):
    """Handler resolver reading the 16-bit vector at ``addr`` from ``vm.mem`` when the
    interrupt is taken, so code that rewrites its own vector is followed."""

    def resolve(vm):
        return vm.mem[addr] | (vm.mem[(addr + 1) & 0xFFFF] << 8)

    return resolve


def _handler(vm, handler):
    return handler(vm) if callable(handler) else handler


def run_irq(vm, handler, cache, lifter):
    """Enter ``handler`` like a hardware IRQ; run until its RTI unwinds the frame.

    Pushes the CPU interrupt frame (return address then status), sets I, and runs
    from ``handler`` (an address, or a resolver such as :func:`vector` called at
    entry) until the balancing RTI climbs the stack back.
    """
    reg = vm.reg
    start = reg[3]
    vm._push(0x00)  # sentinel return hi
    vm._push(0x00)  # sentinel return lo
    vm._push_status()
    reg[10] = 1  # I set on IRQ entry
    return _run_out(vm, _handler(vm, handler), start, cache, lifter, "IRQ")


def _take_irq(vm, handler, ret_pc, enter):
    reg = vm.reg
    vm._push((ret_pc >> 8) & 0xFF)
    vm._push(ret_pc & 0xFF)
    vm._push_status()
    reg[10] = 1  # I set on IRQ entry
    enter(vm)
    return _handler(vm, handler)


def run_irq_driven(vm, handler, total, sources, cache, lifter, idle_pc=0):
    """Interrupt-driven executor: multiple sources, hardware-faithful nesting.

    ``sources`` is a list of dicts ``{"period", "next", "enter"}``; ``enter(vm)``
    raises that source's flag where its handler polls it. Between handlers the CPU idles
    (skip to the next fire). While a handler runs with I clear, a due source nests, so a
    handler that clears I mid-way is interrupted as on hardware. Advances until ``total``
    cycles.
    ``handler`` is an address, or a resolver such as :func:`vector` called at each
    entry (after ``enter``), so a program that chains handlers is followed.
    """
    reg = vm.reg
    while True:
        nxt = min(s["next"] for s in sources)
        if nxt >= total:
            return
        vm.cycles = max(vm.cycles, nxt)
        idle_sp = reg[3]
        due = min((s for s in sources if s["next"] <= vm.cycles), key=lambda s: s["next"])
        pc = _take_irq(vm, handler, idle_pc, due["enter"])
        due["next"] += due["period"]
        n = 0
        while reg[3] < idle_sp:
            if reg[10] == 0:
                ready = [s for s in sources if s["next"] <= vm.cycles]
                if ready:
                    d = min(ready, key=lambda s: s["next"])
                    pc = _take_irq(vm, handler, pc, d["enter"])
                    d["next"] += d["period"]
                    continue
            pc = vm.step(pc, cache, lifter)
            n += 1
            if n > _GUARD:
                raise RuntimeError("runaway IRQ-driven at %04X" % pc)


def _stub(op):
    def inst(_self):
        raise NotImplementedError("PcodeMPU.instruct is introspection-only")

    inst.__name__ = "inst_0x%02x" % op
    return inst


class PcodeMPU:
    """py65's ``MPU`` surface over a :class:`PcodeVM` (``VM``, which a subclass may replace) on
    any memory object: every access goes through its ``__getitem__`` and ``__setitem__`` one
    by one, the dummy bus accesses only while ``bus_dummies`` is set. A JAM opcode sets
    ``jammed``, skips its byte and takes 2 cycles."""

    VM = PcodeVM

    RESET = 0xFFFC
    NMI = 0xFFFA
    IRQ = 0xFFFE

    NEGATIVE = 128
    OVERFLOW = 64
    UNUSED = 32
    BREAK = 16
    DECIMAL = 8
    INTERRUPT = 4
    ZERO = 2
    CARRY = 1

    BYTE_WIDTH = 8
    BYTE_FORMAT = "%02x"
    ADDR_WIDTH = 16
    ADDR_FORMAT = "%04x"

    #: ``(mnemonic, py65 mode token)`` per opcode.
    disassemble = [(mn, MODE_TOKEN[md]) for mn, md in (OPCODES[op] for op in range(256))]
    #: py65's instruction table, for introspection: every opcode runs on the P-Code.
    instruct = [_stub(op) for op in range(256)]
    #: Base cycles per opcode.
    cycletime = [template(op).cyc for op in range(256)]
    #: Extra cycles per opcode: 1 for a page-crossing indexed read, 2 for a branch.
    extracycles = [_EXTRA[(template(op).pen or (None,))[0]] for op in range(256)]

    pc = 0
    _memory = ()

    def __init__(self, memory=None, pc=0x0000):
        self.name = "6510"
        self.byteMask = (1 << self.BYTE_WIDTH) - 1
        self.addrMask = (1 << self.ADDR_WIDTH) - 1
        self.addrHighMask = self.byteMask << self.BYTE_WIDTH
        self.spBase = 1 << self.BYTE_WIDTH
        self.excycles = 0
        self.addcycles = False
        self.processorCycles = 0
        self.jammed = False
        self.pc = 0
        self._vm = self.VM(b"")
        self._cache = {}
        self.memory = 0x10000 * [0x00] if memory is None else memory
        self.start_pc = pc
        self.reset()

    @property
    def memory(self):
        return self._memory

    @memory.setter
    def memory(self, mem):
        self._memory = mem
        self._vm.mem = mem

    @property
    def bus_dummies(self):
        """Whether the VM makes an instruction's dummy bus accesses (the throw-away reads and a
        read-modify-write's dummy write) besides its data accesses. Clear it when the memory is
        a machine that places them on its own cycles."""
        return self._vm.dummies

    @bus_dummies.setter
    def bus_dummies(self, v):
        self._vm.dummies = bool(v)

    def _reg(i):  # pylint: disable=no-self-argument
        def get(self):
            return self._vm.reg[i]

        def put(self, v):
            self._vm.reg[i] = v & self.byteMask

        return property(get, put)

    a = _reg(_A)
    x = _reg(_X)
    y = _reg(_Y)
    sp = _reg(_SP)
    del _reg

    @property
    def p(self):
        return pack_status(self._vm.reg, self.UNUSED | self.BREAK)

    @p.setter
    def p(self, v):
        unpack_status(v, self._vm.reg)

    def reset(self):
        self.pc = self.start_pc
        if self.pc is None:
            self.pc = self.WordAt(self.RESET)
        r = self._vm.reg
        r[_A] = r[_X] = r[_Y] = 0
        r[_SP] = self.byteMask
        for i in (_FC, _FZ, _FI, _FD, _FB, _FV, _FN):
            r[i] = 0
        self._vm.cycles = 0
        self.processorCycles = 0
        self.jammed = False

    def _push(self, value):
        self._memory[self.spBase + self._vm.reg[_SP]] = value & self.byteMask
        self._vm.reg[_SP] = (self._vm.reg[_SP] - 1) & self.byteMask

    def _push_word(self, value):
        self._push(value >> self.BYTE_WIDTH)
        self._push(value)

    def irq(self):
        if self._vm.reg[_FI]:
            return
        self._interrupt(self.IRQ)

    def nmi(self):
        self._interrupt(self.NMI)

    def _interrupt(self, vector):  # pylint: disable=redefined-outer-name
        self._push_word(self.pc)
        self._push((self.p & ~self.BREAK) | self.UNUSED)
        self._vm.reg[_FI] = 1
        self.pc = self.WordAt(vector)
        self.processorCycles += 7

    def step(self):
        pc = self.pc & self.addrMask
        if self._memory[pc] in JAM:
            self.jammed = True
            self.pc = (pc + 1) & self.addrMask
            self._vm.cycles += 2
            self.processorCycles += 2
            return self
        before = self._vm.cycles
        self.pc = self._vm.step(pc, self._cache, lift)
        self.processorCycles += self._vm.cycles - before
        return self

    def ByteAt(self, addr):
        return self._memory[addr & self.addrMask]

    def WordAt(self, addr):
        return self.ByteAt(addr) + (self.ByteAt((addr + 1) & self.addrMask) << self.BYTE_WIDTH)

    def ProgramCounter(self):
        return self.pc

    def reprformat(self):
        return "%s PC  AC XR YR SP NV-BDIZC\n%s: %04x %02x %02x %02x %02x %s"

    def __repr__(self):
        flags = bin(self.p)[2:].rjust(self.BYTE_WIDTH, "0")
        indent = " " * (len(self.name) + 2)
        return self.reprformat() % (
            indent,
            self.name,
            self.pc,
            self.a,
            self.x,
            self.y,
            self.sp,
            flags,
        )
