# cloudchaymber

6502/6510 instruction semantics and value flow for Python, with a Rust core.

Part of the stack described in deity-informant's [docs/stack.md](https://github.com/anarkiwi/deity-informant/blob/main/docs/stack.md).

- `cloudchaymber.isa`: every opcode's P-Code templates and records, and the stack's only copy
  of the opcode tables: mnemonics, modes, lengths, cycles, page-cross penalties, the illegal
  set and the classification helpers.
- `cloudchaymber.alu`: the NMOS ADC/SBC (decimal mode included), ARR, RRA and ISC as plain
  functions, checked against the templates.
- `cloudchaymber.flow`: opcode roles and dependences, lattices, control-flow graphs (static
  successors, control dependence, the bytes of executed instructions and of decoded stores,
  copies of unrolled code by its shape, bounded loop inductions), a dataflow solver, memory
  oracles, what each register holds, each branch compares and which constants meet which
  variable (`flow.conditions`) and what each routine takes, returns and destroys
  (`flow.interfaces`).
- `cloudchaymber.ranges`: the bytes each indexed instruction's index may hold, by the code or
  in certified runs.
- `cloudchaymber.frontier`: the code runs have not reached, the branch sides unreachable by
  the code alone (`unreachable`, `unreachable_static` from decoded starts) or with the bytes
  the caller states fixed (song data varies unless named), the
  bits each side needs and the values play's stores may leave
  ([docs/frontier.md](docs/frontier.md)); `kept.Kept` shares the solutions of a program's proofs.
- `cloudchaymber.vsa`: exact value-set steps over the P-Code; `vsa.smc` the code bytes each
  store may write and their values, `vsa.resolve` computed-transfer targets from constant
  tables and a straight-line value-set `replay` ([docs/smc.md](docs/smc.md)).
- `cloudchaymber.vm`: a Python P-Code interpreter (`PcodeVM`), its subroutine and interrupt
  drivers, and py65's `MPU` over it on any memory object (`PcodeMPU`).
- `cloudchaymber.masks`, `cloudchaymber.strided`: address masks and strided intervals.
- `cloudchaymber.sleigh`: a 6510 SLEIGH module for Ghidra and pypcode, every undocumented
  opcode included (`pip install cloudchaymber[sleigh]`).

## Install

```
pip install cloudchaymber
```

Wheels carry the native extension (`cloudchaymber._native`, abi3). From source:
`maturin develop` (needs a Rust toolchain).

The templates are generated from `tools/lifter.py` (`tools/gen_pcode.py`, `tools/gen_sem.py`;
[docs/isa.md](docs/isa.md)).

## Use

```python
from cloudchaymber import isa, ranges
from cloudchaymber.flow import semantics

isa.template(0xB1)          # LDA (zp),Y's P-Code
semantics.role(0xB1)        # its roles
code = ranges.of_lift(image, starts, constant, jumps, sets, funcs, entries)
ranges.index_ranges(code)   # {pc: Range} per indexed instruction
```

## Test

```
docker build -f docker/Dockerfile -t cloudchaymber .
docker run --rm cloudchaymber
```

## Docs

- [docs/isa.md](docs/isa.md): P-Code templates, crates, value sets, the interpreter
- [docs/flow.md](docs/flow.md): the dataflow framework, index ranges and the program protocol
- [docs/smc.md](docs/smc.md): static self-modification, interrupt vectors and computed-transfer targets
- [docs/sleigh.md](docs/sleigh.md): the 6510 SLEIGH module, its build and its cross-check against the templates under icicle-emu
