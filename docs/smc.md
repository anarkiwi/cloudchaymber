# Static self-modification and computed transfers

`cloudchaymber.vsa.smc` finds, without running the program, every instruction that can write
each code byte and the values the byte can hold. `cloudchaymber.vsa.resolve` finds the targets
of computed transfers read from constant tables. Both run `cloudchaymber.vsa`'s exact value-set
steps. Run facts enter only as oracle inputs.

## Self-modification

```python
from cloudchaymber.vsa.smc import analyze

smc = analyze(mem, {init: {"a": {0, 1}}, play: {}}, edges=edges, interrupts=interrupts,
              executed=executed)
smc.cells[cell]               # Cell(writers={pc: exact}, values, classes, insns, data_dependent, ...)
smc.unresolved_transfers      # {pc: candidate targets} not followed (e.g. PHA/PHA/RTS tables)
smc.handlers, smc.chain, smc.hazards   # interrupt vectors
```

Entries are addresses or `{addr: {"a": values, ..., "irq": bool}}`; unlisted registers and
flags may hold anything. Each entry runs with SP `sp` (default `$FD`) under a `call` frame (or
an interrupt frame), and its return to `RETURN` is an exit.

The runs' oracle inputs are all optional. Each edge `(src, dst)` of `edges` whose `dst` is a
candidate of the unresolved transfer at `src` is followed with the state propagated from `src`
(for RTS the state at `src` with SP+2 and its return addresses popped, likewise for RTI and
`JMP (ind)`). Each `(vector, handler)` of `interrupts` enters its handler in interrupt context
with the frame attributed to the vector. This runs inside the fixpoint, so transfers in newly
reached code resolve too. Only the `executed` addresses (bool [65536]) and edge and interrupt
targets that remain unreached afterwards are entered in an unknown context (any registers, SP
and stack); their stores and loads are correspondingly imprecise. They are entered at their
roots, the lowest address of each strongly connected part of their static flow that no other
part flows into, until none remains, so code below a root keeps the states that reach it.

What the caller knows of the program's surroundings is optional too:

| argument | meaning |
|---|---|
| `code` | bool [65536], the program's instructions (a finished decode). Each is entered as the `executed` ones are; any other address is a routine the image lacks (a ROM's), which returns at once with its registers and flags unknown and memory as it was |
| `unmapped` | `{pc: ((lo, hi), ...)}`, the half-open ranges that are not memory to the instruction at `pc` (device registers, a bank switched out): it stores nothing there and may load any byte |
| `stores` | `{pc: addresses}`, the addresses runs stored to (`{}` for none known). Given, a store never follows computed data either: one whose operand or pointer a computed value may patch writes only those addresses, and is in `unresolved_stores` when it may write elsewhere. Without it such a store writes everywhere its address set names, so one store through a computed pointer can leave most of memory unknown |
| `widen` | a byte a computed value may be stored to holds any value at once. Counters in memory then settle in one step, which bounds the work on a whole program; `Writer.values` keeps what each site stores |

A listing of a large program is analysed as

```python
smc = analyze(mem, [start], code=code, unmapped=unmapped, stores={}, widen=True)
[pc for pc, exact in smc.cells[cell].writers.items() if exact]   # the stores that name the cell
```

**Domain** (`cloudchaymber.vsa`). A value of `w` bytes is the exact set of integers it may
hold (a `256**w`-bit mask); each pcode op is evaluated over the product of its input sets with
the semantics of `PcodeVM`, and `step` adds the JSR/RTS/RTI/BRK stack traffic, so on singleton
sets it is the concrete machine. Operand bytes enter through the `prov` bindings of
`cloudchaymber.isa.template`, so a self-modified operand contributes every value its bytes
may hold.

**Fixpoint.** One joined state per instruction address and innermost pending return address,
so a subroutine's states stay apart per call site: register sets, the bytes written along the
paths since entry (others read the global set `VS(m)` = image byte ∪ every value any store may
put at `m`), the return addresses pushed by JSR/BRK/entry, tracked by offset above SP through
pushes and pulls, and flag origins. A flag origin records, for a branch flag set as a function
of one A/X/Y register value with scalar operands (`CPX #3`, `DEX`, `LDA mem`, ...), the
register values that give 0 and 1; a branch on the flag narrows the register on each side, so
`X` stays `{0, 1, 2}` in a `DEX`/`BPL` voice loop. A key absent on either side of a join is
dropped. Growth of `VS` re-evaluates the instructions that read it; flags are sets, so a branch
on a singleton flag has one feasible direction (`branches`).

The fixpoint is native (`_native.NativeSmc`, cloudchaymber-sem's `vsa::smc`), on the same
steps. `smc._Analysis` is its Python reference: it takes the nodes in the same order, so the two
give the same tables, and it runs instead when the native one meets a state it does not follow.

**Control flow** never follows computed data. Successors are static targets, RTS/RTI returns to
addresses pushed by JSR/BRK/entry (the calling site of the state), the variants of code bytes
that the image or constant stores put there, and the edges the runs took (`edges`). Any other target or
opcode is recorded in `unresolved_transfers`/`unresolved_opcodes` with its candidates (observed
targets stay listed there); a store whose address set is all of 64K is in `unresolved_stores`
and changes no value set (see `stores` for the others computed data addresses).

**Stack pushes** are store sites: JSR and BRK push their return address (and status) at the SP
set, and an interrupt handler's frame is a store site of its vector address (any byte), so code in the stack page has its writers too.

**Cells.** For every written code byte: its writers (`exact` when the byte is the store's only
target and the store is resolved), `values` = `VS`, `classes` (`var` opcode, `ctrl` operand of JMP/JSR/branch/JMP (ind),
`addr` operand of a memory-mode instruction, `imm` immediate) and the instructions it belongs
to. `values` is exact unless `data_dependent` (a writer stores a computed value), where it is a
sound superset.

**Patched instructions.** `patches(smc, mem, starts)` lists, for a finished decode, each byte of an
instruction that some store names alone (`exact`): `Patch(pc, offset, kind, stores, values,
complete)`, `kind` the class above of that byte (`var`: the instruction's type changes), `values`
what `stores` put there. A store that may put anything there adds no values and leaves the patch
not `complete`.

## Interrupts

`analyze(..., vectors=VECTORS)` treats the vector bytes (default the 6502's IRQ/BRK `$FFFE`
and NMI `$FFFA`; RAM vectors an OS handler jumps through, the caller adds, e.g.
`vectors=VECTORS + (0x0220,)`) like code bytes: they get cells
with writers, values and class `ctrl` (no `value` obligations). A store to a vector byte is
read against the flow-sensitive state: when its partner byte was written on the same path
the overlay holds the full new vector; a first byte stays pending until the partner write,
a point where an interrupt may be taken (I may be 0), or the entry's exit, and the vector as
then seen is installed. A constant pair (image or constant stores only) becomes an analysed
entry in interrupt context: I=1 and an interrupt frame whose RTI return exits. A
data-dependent vector lands in `unresolved_transfers` at its writers. A vector's image value
becomes a handler once it is analysed code, and a `JMP (ind)` through a vector (an OS
stub) enters its targets as their own handlers.

| `SmcMap` field | meaning |
|---|---|
| `vectors` | the analysed vector addresses |
| `handlers` | `{entry: vectors}` handlers installed by constant pairs or the image |
| `chain` | `{(source, vector, handler)}`: a vector writer reachable from `source` (a handler before its RTI, including callees, or a non-interrupt entry) installs `handler` |
| `hazards` | `[(first_pc, vector, partner_pc or None)]` torn vectors |

A torn vector is a byte written while its partner is not yet written on that path, with an
interrupt possible before the partner write (the first write or a later point has I
possibly 0): the interrupt could take a half-new vector, which is installed as a handler
too. `partner_pc` is None when no path writes the partner. Hazards are reported, not
obligations.

## Computed transfers

`Tables(m, succ, owned, image, entries, firsts, *, executed=None, code=None, written=None)`
resolves over memory `m` and decoded code `succ` (`{address: [(kind, target)]}`, kinds those of
`vsa.step`) with its instruction bytes `owned`, the program's bytes `image`, the `entries` where
backward paths stop, and `firsts`, the first byte each table load reads, shared across the
resolvers of one decode. The runs' oracle inputs are bool [65536] masks: `executed` the
instructions they ran, `code` those instructions' bytes and `written` the bytes they stored.
`transfers()` lists the computed transfers, `plan(t)` the paths to one that may resolve and
`targets(plan)` its `(targets, table cells)`. The forward run is native
(`_native.resolve_fresh`, cloudchaymber-sem's `vsa` module: the value sets, `vsa.step`, the
path overlay, flag origins and splits); `Tables._fresh_py` is its Python reference, which also
takes any run in a state the native run does not follow. Each forward run is kept, the last
`resolve.RUNS`, by its path, its splits and what it reads of the resolver (the memory, constant,
written and owned bytes), so a later resolver over the same bytes, such as the next round of
one decode, takes it rather than running it again. `tools/resolve_calls.py` records a descent's
runs and replays them cold, checking each against the recorded result (`fuzz N` compares the
native and reference runs of random paths), and
`tools/ranges_calls.py` does the same for its range analyses.

| step | rule |
|---|---|
| transfers | `JMP (ind)`, `RTS`, `RTI`, and `JMP`/`JSR`/branches with an operand byte the runs wrote (`written`) or a decoded unexecuted store may write (`abs,X`/`abs,Y` stores: base..base+255) |
| paths | every backward path of at most 16 instructions over the static predecessors, stopping at entries, callees, the edges' targets and `JSR` returns; RTS/RTI paths must push |
| constants | image bytes inside `ranges` (all memory without `ranges`) not written, outside the stack page |
| forward run | `vsa.step` from unknown A/X/Y/flags with a fixed SP; stores go to a path overlay, loads read the overlay, else constants, else any value; a branch narrows its flag-origin register to the path's direction (`CMP #n`/`BCS`, `BEQ`, ...) |
| splits | an indexed load whose value reaches the transfer (backward slice over registers and the addresses each step accessed; the index registers of such loads are followed separately, so a load that only computes an index stays a set) splits the state per index value unless its least byte is written data, so a target's low and high bytes come from one entry |
| table extent | splits in index order: leading splits reading code or non-constant bytes are skipped; the first other one starts the table (none if it reads another load's base or first byte), the next one not overlapping it sets the stride (2 for an interleaved word table); the table ends at the first split on the stride reading code, a non-constant byte, a byte the table took, or another load's base or first byte (a split table's low column ends at its high column) |
| targets | each split ending in a single target; it is decoded only if its whole descent stays inside the image with documented opcodes other than `BRK`, overlaps no listed instruction at another alignment, and covers no table byte, byte the runs read but never wrote or executed, written opcode byte or referenced object start |

Resolution repeats on the transfers of newly decoded code. A target that is not otherwise
listed gets a label and the trailing comment `; resolved from $XXXX` naming its transfers;
lines it reaches carry no mark, and all resolved edges, including those to listed code, are
in `resolved`. Bounds come only from the path (masks, shifts, compares, the image values of
constant bytes it reads); an index read from a variable is unbounded, so a dispatch indexed
by a command byte lists every entry up to the table's end.

`split_table(mem, lo, hi, n, stride=1, high=None)` gives a hand-written table's
`(words, cells)`: word `k` has its low byte at `lo + stride * k` and its high byte at
`hi + stride * k`, or `high` for every word.
