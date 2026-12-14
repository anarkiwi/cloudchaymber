# The 6510 SLEIGH module

`cloudchaymber.sleigh` is a SLEIGH processor module for Ghidra and pypcode, `6510:LE:16:default`.
It is Ghidra's stock 6502 spec, patched into the NMOS 6510, with every undocumented opcode
added.

## Building

```
pip install cloudchaymber[sleigh]
python -m cloudchaymber.sleigh.build --install DIR [--magic 0x00] [--volatile START-END ...] [--out DIR]
```

The build takes the stock `6502.slaspec` and the SLEIGH compiler from the Ghidra at
`$GHIDRA_INSTALL_DIR`, else from pypcode; the stock spec is Ghidra's (Apache-2.0) and is not
shipped. `stock.patch_base` patches it, copies it beside the `languages/` sources and compiles
`6510.sla`. Each patch raises where the stock text no longer matches.

- `--install DIR` copies the module and every source it includes into a languages directory,
  such as `$GHIDRA_INSTALL_DIR/Ghidra/Processors/6510/data/languages`. Under `data/languages`
  it also writes the `Module.manifest` Ghidra needs.
- `--magic` sets the ANE/LXA constant (default `$EE`).
- `--volatile` marks an inclusive I/O range the decompiler must not fold.

`build(work, ..., context="", overlay="")` and `main(argv, context="", overlay="")` include
`context` after the registers (`6510_context.sinc`) and `overlay` after the opcodes
(`6510_overlay.sinc`). deity-informant layers its self-modifying-code constructors on the
module this way.

## Patches to the stock spec

| Stock behaviour | Patched to |
| --- | --- |
| The stack through the 16-bit `SP`, leaving page 1 at its ends | `push8`/`pull8` keep `SH` at `$01` (`6510_memory.sinc`) |
| JSR pushes `inst_next`, RTS returns to the pulled address | JSR pushes PC+2, RTS returns to the pulled address + 1 |
| BRK pushes `inst_next` (PC+1) | BRK pushes PC+2 |
| PHP and BRK push the B register, which PLP and RTI load | they push bit 4 set |
| `(zp,X)` and `(zp),Y` read the pointer across `$FF`/`$0100` | the pointer wraps within the zero page |
| `JMP ($xxFF)` reads the high byte across the page | it wraps within the page |
| SBC's C is the borrow | C is not-borrow |
| ADC and SBC are binary | NMOS ADC/SBC with decimal mode (`6510_alu.sinc`) |

Dynamic branch destinations are locals (`goto [target]`, `return [ret]`), which icicle-emu's
SLEIGH parser requires.

## The cross-check

`tests/test_sleigh.py` steps every opcode from sampled states three ways:

- the module, run by icicle-emu;
- `cloudchaymber.vm.PcodeVM`;
- `cloudchaymber._native.Cpu`.

It compares the next PC, A, X, Y, the stack pointer, the flags N V D I Z C and the memory
writes. The two template executors must agree exactly. Every disagreement with the module must
be a finding in the test's `FINDINGS`, and every finding must still occur on each of its
opcodes. Cycles and dummy bus accesses are out of scope. B is not compared: the 6510 has no B
register, only the bit 4 it pushes, which the memory writes cover.

icicle-emu's Python bindings only build their bundled targets. The test therefore drives
icicle-emu's Rust crates through `tests/icicle`, a binary the Docker image builds (fmt and
clippy clean); `CLOUDCHAYMBER_ICICLE` names it, and without it the test skips. Neither is a
dependency of the package. The harness disables icicle's self-modifying-code check, since each
step starts from fresh memory and runs one instruction.

`python tests/crosscheck.py [OPCODE ...] [--count N]` prints each disagreement with a state
shrunk towards zero. `ICICLE_6510_PCODE=1` makes the harness print the P-Code icicle lifted
for each step.

### Findings

| Finding | Triage | Opcodes | Minimal state | Module | Templates |
| --- | --- | --- | --- | --- | --- |
| `address-high-page-cross` | documented | SHA `(zp),Y`, TAS, SHY, SHX, SHA `abs,Y` | `93 00`, Y=`$FF`, crossing | stores at base+Y | stores with the address high byte replaced by the value |
| `icicle-subpiece` | icicle-emu | TAS, SHY, SHX, SHA `abs,Y` | `9E 00 75`, X=`$7F` | stores `X & 1` | stores `X & $76` |

- `address-high-page-cross`: the module documents the page-cross instability as not modelled;
  the templates follow "No More Secrets".
- `icicle-subpiece`: icicle-emu folds the truncation `base(1)` of a local holding the constant
  operand with a bit offset instead of a byte offset
  ([icicle-emu#122](https://github.com/icicle-emu/icicle-emu/issues/122)). pypcode lifts it
  correctly. SHA `(zp),Y`, whose base is a loaded pointer, agrees.
