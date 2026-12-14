# The SLEIGH cross-check

`tests/test_sleigh.py` steps every opcode from sampled states three ways and compares the next
PC, A, X, Y, the stack pointer, the flags N V D I Z C and the memory writes:

- deity-informant's 6510 SLEIGH module (`deity_informant/sleigh`), run by icicle-emu;
- `cloudchaymber.vm.PcodeVM`;
- `cloudchaymber._native.Cpu`.

The two template executors must agree exactly. Every disagreement with the SLEIGH module must be
a finding listed in the test's `FINDINGS`, and every finding must still occur on each of its
opcodes, so fixing either side fails the test until the finding is removed. Cycles and dummy bus
accesses are out of scope. B is not compared: the 6510 has no B register, only the bit 4 it
pushes, which the memory writes cover.

## Running it

icicle-emu's Python bindings (`icicle-emu` on PyPI) only build their bundled targets, so the
test drives icicle-emu's Rust crates through `tests/icicle`, a binary that steps one instruction
per request. Neither is a dependency of the package. The Docker image builds both inputs:

- the `sleigh` stage installs the pinned deity-informant (`docker/sleigh-requirements.txt`) and
  runs `python -m deity_informant.sleigh.build --out /sleigh`;
- the `icicle` stage builds `icicle-6510` (fmt and clippy clean).

The test stage sets `CLOUDCHAYMBER_SLEIGH` and `CLOUDCHAYMBER_ICICLE` to them; without both the
test skips. `python tests/sleigh.py [OPCODE ...] [--count N]` prints each disagreement with a
state shrunk towards zero, and `ICICLE_6510_PCODE=1` makes the harness print the P-Code icicle
lifted for each step.

icicle-emu's SLEIGH parser takes only a varnode inside a dynamic branch's brackets, so
`sleigh.prepare` first assigns each expression destination (`goto [*:2 target]`,
`return [tmp+1]`) to a local, which leaves the semantics unchanged. The harness disables icicle's
self-modifying-code check: each step starts from fresh memory and runs one instruction.

## Findings

Each row gives an opcode, a minimal state where it shows, and the triage: a bug in the SLEIGH
module, a bug in icicle-emu, or a documented difference. No template bug was found: decimal mode
(ADC, SBC, ARR, RRA, ISC) and ANE/LXA's magic constant agree.

| Finding | Triage | Opcodes | Minimal state | SLEIGH | Templates |
| --- | --- | --- | --- | --- | --- |
| `zp-pointer-wrap` | SLEIGH | `(zp,X)` and `(zp),Y` of ORA AND EOR ADC STA LDA CMP SBC (`x1`) | `B1 FF` (`LDA ($FF),Y`) | pointer from `$FF`,`$0100` | from `$FF`,`$00` |
| `stack-page-wrap` | SLEIGH | BRK PHP JSR PLP RTI PHA RTS PLA | `48`, S=`$00` | SP becomes `$00FF`; pulls at S=`$FF` read `$0200` | S wraps within page 1 |
| `brk-return` | SLEIGH | BRK | `00` at `$5AE9` | pushes `$5AEA` | pushes `$5AEB` |
| `php-b` | SLEIGH | PHP | `08`, B register clear | pushes `$20` | pushes `$30` |
| `jmp-indirect-wrap` | SLEIGH | JMP `(ind)` | `6C FF 00` | high byte from `$0100`; `6C FF FF` reads past `$FFFF` | from `$0000` |
| `address-high-page-cross` | documented | SHA `(zp),Y`, TAS, SHY, SHX, SHA `abs,Y` | `93 00`, Y=`$FF`, crossing | stores at base+Y | stores with the address high byte replaced by the value |
| `icicle-subpiece` | icicle | TAS, SHY, SHX, SHA `abs,Y` | `9E 00 75`, X=`$7F` | stores `X & 1`: icicle folds `base(1) + 1` to a wrong constant | stores `X & $76` |

- `zp-pointer-wrap`: the stock 6502 spec's `OP1` reads the pointer with `*:2`; the module's own
  `OP3` already uses `illegalReadZpPointer`.
- `stack-page-wrap`: the stock spec addresses the stack through the 16-bit `SP` (`SH:S`) and
  never keeps `SH` at `$01`.
- `brk-return`: the stock BRK pushes `inst_next`; the module patches JSR and RTS but not BRK.
- `php-b`: `popSR` loads `B` and `pushSR` pushes it, so after PLP or RTI pull a byte with bit 4
  clear, PHP pushes it clear; the NMOS PHP always pushes it set.
- `jmp-indirect-wrap`: the stock `ADDRI` reads `*:2` across the page instead of wrapping within
  it.
- `address-high-page-cross`: the module documents the page-cross instability as not modelled;
  the templates follow "No More Secrets".
- `icicle-subpiece`: Ghidra's SLEIGH (pypcode) lifts the same constructor to `SUBPIECE base, 1`
  correctly. icicle-emu folds it wrongly only when `base` is the constant operand: SHA `(zp),Y`,
  whose base is a loaded pointer, agrees.
