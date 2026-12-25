# Frontier

`cloudchaymber.frontier` finds the code the runs never reached, proves which branch sides
no path can take, says which bits of which bytes a side needs, and bounds the values play's
stores may leave.

## Frontier

`frontier(image, executed, edges, fetches=None, targets=None)` gives one `Frontier(branch,
target, taken, unrun)` per side of an executed conditional branch that no `(pc, next)` of
`edges` takes, and per target `targets` gives a patched transfer (*Patched transfers*):

- `taken` tells whether the side is the branch taken or its fall-through; None where a patched
  offset of zero takes the fall-through either way.
- `unrun` holds the instruction starts decoded from `target` (`unrun(image, start, executed,
  fetches)`). The decode follows both sides of each branch, a `JSR`'s target and its return,
  and a `JMP`'s target. It stops at executed code, `RTS`/`RTI`/`BRK`/`JAM`, or a computed jump.

`fetches` (`{address: values}`) are the bytes the runs fetched where they patch the code. A
patched branch has one target per offset fetched, and a patched opcode decodes in each form
fetched. Elsewhere the image's bytes hold.

The walk decodes only. It analyses no values and runs nothing, so it is deterministic and
takes time in proportion to the code.

### Patched transfers

`targets` (`{pc: addresses}`) are the targets a transfer whose operand the runs patch may
take beyond those they took, such as each entry of the dispatch tables its operand is stored
from (darc-cyty's `Layout.dispatch`). They count only for an executed `JMP abs`, `JSR abs` or
branch of one opcode some operand byte of which `fetches` holds. Each given target of a `JMP`
or `JSR` no edge takes is a taken side; each of a branch is a taken side, its fall-through one
taken either way. `unreachable` and `stored_bits` take the same `targets`: the code they lead
to is analysed, a patched transfer goes to them as well as to its run targets, and a side of
a `JMP` or `JSR`, or one taken either way, is never unreachable, its operand being data.

## Unreachable sides

`unreachable(image, executed, edges, entries, *, stored=(), volatile=(), fetches=None,
states=(), held=None, fixed=(), reads=None, only=None, targets=None, kept=None)` gives `{(branch, target): why}` for
the frontier sides (those of `only` where given) that no path from `entries` takes: before the branch, the flag the side needs holds
only the other value. `why` names the flag and its value. A side whose flag the proof leaves
open is not proven either way.

The proof runs over the executed and unrun code (each frontier side's `unrun`):

- Every byte of the code (each executed and unrun instruction's bytes, operands included)
  that does not vary, outside the stack page and the `volatile` ranges, holds its value in
  the image. A code byte varies where it is in `stored`, where the runs fetched it patched
  (`fetches`), where a store of the unrun code may write it (at its operand's address,
  through an index any of the 256 bytes from it), or where its value differs between the
  image and the other start states `states` (init varies it). For one side's proof an unrun
  store counts only where a path not taking that side reaches it: unrun code is entered only
  through frontier sides, so a store only that side's unrun code holds runs after the side
  is taken and cannot make it taken. Every unrun store counts for every side where that is
  unclear: another side's unrun code holds an indirect jump or a varying byte, or the stores
  may write an opcode or a transfer's operand. `stored_bits` counts every unrun store. A
  varying byte holds any value, so a side its test decides is not proven, and a varying opcode is each form the
  runs fetched there, or any instruction.
- A computed jump, and a jump or call whose operand is stored, goes to the targets `edges`
  record. A branch whose offset is stored goes to the targets of its fetched offsets.
- Each `JSR` is a call returning past it.

`unreachable_static(image, starts, entries, *, edges=(), written=None, volatile=(),
fetches=None)` is the proof over decoded code, with no runs and nothing held: `starts` are the
instruction starts a decode found and stand for the executed ones, so every side of each of
their branches that `edges` does not take is a candidate. `edges` are the transfers known
besides the decoded flow (computed targets resolved, the runs' edges). The stored set is
declared, not assumed: the bytes the decoded stores' operands give
(`flow.graph.store_bytes`: absolute and zero-page operands, the 256 bytes from an indexed
base) and the bool mask `written` (the runs' stores, an indirect store's targets).

### The value-range proof

The proof is the value-set analysis of `cloudchaymber.ranges`, one solve per group of sides.
A state's flags only grow as the solve joins, so a group's solve stops once every side it is
asked has its flag's value possible before its branch: none is left to prove, and the result
is the whole fixpoint's. With no `held`, `fixed` or
`reads` (the default) only the code decides a side, as deity-informant's docs/stack.md
defines unreachable; with them, it also holds those bytes to their values:

- Each byte of `fixed` holds a value it has in the image or in one of `states`
  (`unstored(image, states, stored, volatile, *, only)`). A side is proven only where every
  combination fixes its flag. Any other byte, song data among them, holds any value.
- A load through an index reads the values of the bytes its index's values reach, so a read
  of fixed data depends only on its index. A called routine keeps the registers its body
  never writes (`flow.graph.callee_writes`).
- `reads` (`{pc: addresses}`) gives each executed load the addresses the certified runs read:
  where every one holds the proof's values the load reads theirs alone.
- `held` bounds a stored byte to the values its stores may leave (each a `ByteSet`, the start
  values among them, as `stored_bits` gives them): its fixed bits are constants of the proof
  as a fixed byte's are. Every load of it at a fixed address reads those values: absolute
  or zero page, through an index the bytes its index's values reach, and an immediate whose
  operand byte it is. Where a store on every path to the load wrote it, the load reads the
  value stored.
- Branch edges refine the flags, so a test's fall-through fixes its flag for the next test.
- An immediate operand, a set bit and a compare of a bounded register each fix the flag they
  set.

Such a side depends on the data values given: it is untaken relative to the start states'
values of the code and `fixed`, `held`, and the targets in `edges` and the fetched offsets.
Code that a state reaches through a target the runs never took, or with a data byte the
runs never store changed, is outside it.

## Stored bits

`stored_bits(image, executed, edges, entries, *, stored=(), volatile=(), fetches=None,
states=(), fixed, reads=None, writes=None, start=None, kept=None)` gives `{address: ByteSet}` for each byte of
`stored` outside the stack page and the `volatile` ranges: the value it holds in the image
where every start state holds it too (else any value, since init varies it), and those each
store may leave in it. It is `unreachable`'s `held`; its other
arguments are `unreachable`'s, `fixed` required here.

- A store's values are its stored byte (`S`) by the value-set analysis of `ranges` before
  it: a register's values for `STA`/`STX`/`STY`, `A & X` for `SAX`, the operation's image of
  the loaded byte for a read-modify-write, any byte where no table models the value (`SHA`,
  `SHX`, `SHY`, `TAS`). A read-modify-write through an index reads every value its byte may
  hold, not only the one stored just before it.
- A store writes its operand's byte; through an index the bytes its index's values reach;
  else the addresses `writes` (`{pc: addresses}`, the certified stores) gives it; else any
  stored byte.
- Only code a path from `entries` reaches counts: a store behind a side the analysis proves
  untaken stores nothing.
- The bounds start from the start values and grow until no store leaves a value outside
  them, each round analysed with the stored bytes holding their bounds. A byte that grows a
  second time takes the bound the stores give with every stored byte any value. Whatever
  the rounds, the result is inductive: from bytes within it, no store leaves a byte outside
  it.
- `start` (`{address: ByteSet}`), such as the result over less of the code, is where the
  bounds start besides the start values: a caller adding code to the analysis starts from its
  last result, and the bounds take fewer rounds to grow.

Never-stored bytes have no entry: `unreachable` holds the code's that do not vary to their
image values, those of `fixed` to their start values and the others to any value.

## Kept solutions

A caller proving one program again and again, with more code or other bounds each time, gives
each call of `unreachable` and `stored_bits` one `kept.Kept()` as `kept`. It holds, by exactly
what each depends on:

- the graph, by the image, the starts, the bytes that do not vary, the computed transfers, the
  fetched opcodes and the entries;
- the solutions of `stored_bits`, by their graph, memory (volatile ranges, held bytes and
  operand values) and the solutions they went on from;
- whether a flag may hold a value before a branch, by the graph and the memory.

The answers are the same with one, none or one shared by any calls. It grows until dropped.

## Needed bits

`need(image, executed, edges, side, *, fetches=None)` gives the `Need(branch, target,
conditions, path, roots, mask, cubes, relation)` of a frontier side (a `Frontier` or
`(branch, target)`). The analysis traces each tested flag or byte back through
the opcode tables (`flow.semantics.table`). With constant operands fixed, it compares
pairs of entries that differ by one input bit and keeps the bits that can change a
requested output bit. Outputs without a table conservatively request every input bit.

The chain is evaluated on the combinations of those bits. A final comparison on this
smaller grid removes dependencies that cancel across instructions. Relation lookups
map full byte values to their representatives and expand just the requested row.

- `path` is the chain: back from the branch over the instruction of each one predecessor
  in `edges`, up to a join, a call, a return, a patched opcode or a repeat.
- From the branch's flag the chain follows data and address dependences, never control:
  registers, flags, the stack, and bytes stored and loaded on the chain at known
  addresses. A store whose address varies (indexed, indirect) ends the chain of each byte
  it may write; that byte becomes a root after it.
- A branch on the chain whose flag an instruction of the chain computes joins it: the side
  needs that branch's way too. `conditions` lists `(pc, flag, value)` for each, the side's
  own last.
- A side only a patched operand gives (a `targets` side of *Patched transfers*) needs that
  operand too: a `JMP`'s or `JSR`'s patched operand bytes holding the target's, a branch's
  offset to the target with its flag taking it, or for a fall-through taken either way, the
  flag not taking it or an offset of zero. Its `conditions` add `(pc, address, value)` per
  operand byte, every way's terms listed.
- `roots` are where the chain starts: a `cell` (a byte at a fixed address), a `load` (the
  byte read through an index or a pointer at `pc`), an `operand` (a byte of patched code), a
  `register` (a register or flag at the chain's start) or a `stack` item. Each has `uses`:
  `value` where the side depends on its value, `address` where it is an index, a pointer
  byte or a patched operand of a load. Address roots vary over the addresses the songs
  read, not over bits, so they have no cubes.
- Executed code no run patches is constant, as is the decimal flag where no executed
  instruction sets it.
- `mask` holds, per value root, the bits on which the side depends: bit `i` matters where
  flipping it changes whether the side is taken for some values of the other roots.
- With one value root, `cubes` is an irredundant cover by prime cubes of its values that
  take the side, `(mask, bits)` meaning `v & mask == bits`. `()` means no value takes it,
  and `((0, 0),)` means every value does.
- With more than one, `relation` (a `Relation`, a mapping) maps each combination of the
  other value roots' values (for example, the other byte of a `CMP abs`) to the first
  root's cover. Each cover is solved when its key is asked for, with the key's bits the side
  does not need (`mask`) ignored, so a caller pays only for the keys it looks up.
  For callers looking up specific rows, `need(..., rows=True)` returns a `Rows`
  object with the same indexing and exact covers. Each lookup evaluates the first
  root's domain with the other roots fixed to the key. Memory scales with the
  chain length and first domain alone. The global dependency `mask` is then
  unavailable (`None`) for multi-root predicates.

`cover(sat, bits=8)` is the cover itself, over a boolean array of the `2**bits` values.

What a root is (stored, init-only, song data or constant) is for the caller to decide, from
its facts: `need` only says which bits of it the side needs.
