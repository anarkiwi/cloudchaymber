# Instruction semantics

## P-Code

`cloudchaymber.isa` holds every 6502/6510 opcode's P-Code, documented and undocumented, from
the `cloudchaymber-pcode` crate's templates. `isa.lift(mem, pc)` gives one instruction's record:
its ops (`[mnemonic, out, ins]`, varnodes `[space, offset, size]` with `c` constant, `r`
register, `u` unique), length, base cycles, page-cross penalty, control transfer, stack use and
the instruction bytes each operand-derived constant comes from (`prov`). `isa.template(op)`
binds those constants to the instruction bytes (`Template`, from two lifts under sentinel
operands that must agree but for the bound constants). `isa.OPCODES` names each opcode's
mnemonic and mode, `isa.MODE_LEN` each mode's length, `isa.STATUS_BITS` each flag's bit of the
status byte (`pack_status`, `unpack_status`), and `isa.bus_only(ops)` the ops that only drive
the bus. The classification helpers (`length`, `mode`, `mnemonic`, `is_branch`, `is_read`,
`is_store`, `is_rmw`, `is_memory`, `s8`), `MEM_MODES`, the register each indexed mode adds
(`INDEX_REG`) and the modes whose index may carry into the high byte (`PAGE_CROSS`), `ILLEGAL_OPCODES`, the mnemonic families
(`READ_MNEMONICS`, `STORE_MNEMONICS`, `RMW_MNEMONICS`) and the data addresses of an instruction
(`pointer_bytes`, `addresses`), py65's token for each mode (`MODE_TOKEN`) and a linear
instruction walker (`walk`) are the ISA's tables and predicates over `OPCODES` and `MODE_LEN`,
`CYCLES` and `EXTRA` its base cycles and page-cross penalties. They live in
`cloudchaymber.opcodes`, which needs no native module, and are the stack's only copy:
jennings builds its core, assembler and disassembler from them.

The templates' source is `tools/lifter.py`, a Python lifter following "No More Secrets" with
cycle tables from `cloudchaymber.opcodes`.
- `tools/gen_pcode.py` writes `crates/cloudchaymber-pcode/src/templates_gen.rs` from its
  templates (`isa.derive_template` over its `lift`).
- `tools/gen_sem.py` writes `crates/cloudchaymber-sem/src/names_gen.rs`.

After a semantic change, edit the lifter, run both tools with `--out`, and rebuild. CI runs both
with `--check`. `tests/test_gen_pcode.py` checks the files are current and that `isa.template`
equals the lifter's for every opcode.

## ALU

`cloudchaymber.alu` states the NMOS ALU's arithmetic as Bruce Clark's "Decimal Mode" tutorial
does: `adc` and `sbc` (`(byte, carry)`, with `flags` `(byte, N, V, Z, C)`; `decimal` the D flag,
invalid BCD digits included), `arr`, `rra` and `isc` built on them, the logic operations
(`and_`, `ora`, `eor`), shifts and rotates (`asl`, `lsr`, `rol`, `ror`), `inc`, `dec`, `cmp`,
`nz` and the undocumented `slo`, `rla`, `sre`, `dcp`, `anc`, `alr` and `sbx`. Each takes ints or
numpy integer arrays broadcast together (`decimal` too) and gives ints for ints, else `int64`
arrays: a batch of states runs in one call. `tests/test_alu.py` checks every accumulator,
operand, carry and D flag against the templates, and the array form against the scalar form
element by element.

## Crates

| Crate | What it holds |
| --- | --- |
| `cloudchaymber-pcode` | the compact P-Code IR, the generated templates and the reference interpreter (`Cpu`) |
| `cloudchaymber-sem` | each opcode's roles, data dependences and bit-level dependence rules (`Sem::of`, `table()`), read off the templates |
| `cloudchaymber-flow` | the dataflow worklist and fixpoint states (`Worklist`, `Fixpoint`, `Order`) |
| `cloudchaymber-ranges` | the index-range analysis whole: states, lattice, transfers, refinements, call summaries and solve (docs/flow.md, *Solving*) |
| `cloudchaymber-py` | the Python module `cloudchaymber._native`: `lift`, `Cpu`, `sem`, `flow.solve`, `ranges.solve` |

`_native.Cpu(reg, pc, cycles)` runs the interpreter over a 64K `bytearray`: `step` executes
one instruction, `run` up to a count, a `JAM` raising or ending the run. `cargo run --release
-p cloudchaymber-pcode --example bench` measures it (`crates/cloudchaymber-pcode/examples/fixtures/bsort.hex`).

## Value sets

`cloudchaymber.vsa` executes an opcode's P-Code over sets of values: a `w`-byte value is the
set of integers it may hold, an int bitmask of `256**w` bits. `vsa.step(op, pc, regs, mem)`
updates the 16 register sets in place and returns the successors `[(kind, targets, regs)]`,
`kind` `EXEC`, `TAKEN` or `FALLTHRU`; `mem` offers `byte`, `word`, `load` and `store` over
sets. On singletons a step is the interpreter's; on sets it holds every concrete outcome
(`tests/test_vsa.py`).

## Interpreter

`cloudchaymber.vm.PcodeVM(mem)` runs lifted records in Python: `step(pc, cache, lifter)` lifts
the instruction at `pc` once per `(pc, bytes)` into `cache` (so rewritten code is lifted again),
runs its ops and returns the next PC, counting `cycles` with page-cross and branch penalties.
With `dummies` set it also makes the NMOS bus's dummy accesses (the byte after a one-byte
opcode, a taken branch's reads, a read-modify-write's first write); clear, it makes only the
data accesses. A subclass observes or redirects the bus through `_rd`, `_wr`, `_push` and
`_pull`. `run_sub` runs a subroutine to its balancing `RTS`, `run_irq` a handler to its `RTI`,
and `run_irq_driven` interrupt sources with their periods, nesting where a handler clears I;
a handler is an address or a resolver such as `vector(0xFFFE)`, read at each entry.

`PcodeMPU(memory=None, pc=0)` is py65's `MPU` over a `PcodeVM` (its class attribute `VM`, which
a subclass replaces to observe the bus) on any memory object, each access going through the
object's `__getitem__`/`__setitem__`: the registers `a`, `x`, `y`, `sp`, `p` and `pc`,
`processorCycles`, `step()`, `reset()`, `irq()`, `nmi()`, `ByteAt`/`WordAt`, py65's flag and
vector constants and its `disassemble`, `instruct`, `cycletime` and `extracycles` tables.
`bus_dummies` switches the dummy accesses, for a machine that places them on its own cycles. A
JAM opcode (`JAM`) sets `jammed`, skips its byte and takes 2 cycles.

`tests/test_vm.py` checks every opcode's step, of the VM and of the MPU on a memory object,
against `_native.Cpu`: the next PC, registers, memory, cycles and, with the dummies, the order
of the data and stack accesses (`Cpu.step_accesses`).
