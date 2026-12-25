# Dataflow framework

`cloudchaymber.flow` is the one framework the analyses of a program and of its certified
runs are written on: the index ranges and value flow (`cloudchaymber.ranges`) here, and in
deity-informant the reaching definitions, types and copies of table extents (`extents`) and
the stored-first bytes of the C generator (`cgen.stored_first`).

| Module | What it holds |
| --- | --- |
| `flow.semantics` | each opcode's roles and dependences, compiled from its P-Code |
| `flow.lattice` | the lattices: `ByteSet`, `Bits`, `Interval`, `MustSet`, `Tags`, `Flat`, `Why`, `Map`, `Stack`, `Product`, `Links` |
| `flow.graph` | `Graph` (`of_lift`, `of_facts`, `of_ir`) and `UnionFind` |
| `flow.solve` | `solve`, its `Result` and `Summaries` |
| `flow.conditions` | `Definitions`: what each register and flag holds at each instruction; `conditions`: what each conditional branch compares |
| `flow.interfaces` | `interfaces`: the registers each routine takes, returns and destroys |
| `flow.memory` | the memory oracles `CodeOnly` and `Facts`, and `check` |

## Semantics

`semantics.deps(op)` runs an opcode's P-Code (`isa.template`, [isa](isa.md)) symbolically once: every
register, flag and data byte it sets maps to the registers, flags, loaded bytes and operand
bytes its value came from, in the order the P-Code sets them, and each data access to the
inputs of its address. A loaded byte is a slot `("L", k)` (the `k`-th byte its data loads
read), a stored one `("S", k)`, an operand byte `("O", offset)`. A load's value depends only on
the bytes it reads, a store's byte only on the value stored, and the bus-only accesses
(`isa.bus_only`) have no data use. `semantics.instance(op, loads, stores, operands, *,
addressed=False)` binds the slots at an instruction: the locations its accesses reached (a slot
past them is none) and the operand bytes a store may patch, without lifting each instruction
again. With `addressed` a loaded value also depends on its address's inputs (the index
register, the pointer bytes): the flow a run's taint follows, where the explicit flow does
not.

`semantics.expressions(op)` gives each output's defining tree of P-Code operations from the same
run, a result the decimal flag selects (`ADC`, `SBC`, `ARR`, `ISC`, `RRA`) kept as one node of its
mnemonic over its inputs.

`semantics.role(op)` reads the opcode's roles off the same run: its mnemonic, mode and length,
the registers and flags it reads and writes, its data loads and stores (none through the stack
pointer), whether it stores where it loads, its stack use (`push`, `pull`), its control kind
(`isa.Template.ctrl`), whether it sets the carry from a register it leaves (`compares`), the
register a store copies (`stored`), the step a stored byte takes from the loaded one (`mstep`),
whether a store's address may take the stored value (`wild`: `SHA`, `SHX`, `SHY`, `TAS` on a
page cross), the outputs it sets to constants (`const`), and its value class:

| Class | Opcodes | Read off |
| --- | --- | --- |
| `inert` | stores, flag and decimal flag sets, `NOP`, jumps, calls, returns, branches | no register, carry, N or Z written |
| `load`, `lax` | `LDA`/`LDX`/`LDY`, `LAX` | a register (both `A` and `X`) set from the loaded byte or operand |
| `move` | `TAX`, `TAY`, `TXA`, `TYA` | a register set from another |
| `step` | `INX`, `INY`, `DEX`, `DEY` | a register plus or minus one |
| `logic`, `anc`, `alr` | `AND`/`ORA`/`EOR`, `ANC`, `ALR` | `A` combined with the operand by the bitwise operation (and the carry set) |
| `shift` | `ASL`/`LSR`/`ROL`/`ROR` of `A` | `A` shifted by one, through the carry where it rotates |
| `arith` | `ADC`, `SBC` | `A` with the carry, Z of a sum or a difference |
| `compare` | `CMP`, `CPX`, `CPY` | the carry from a register it leaves |
| `carry` | `CLC`, `SEC` | the carry alone, a constant |
| `nz`, `flags` | `INC`/`DEC`/`BIT`; `DCP`, shifts of memory, `RTI` | N and Z, or the carry too, but no register |
| `push`, `pull`, `sp` | `PHA`/`PHP`, `PLA`/`PLP`, `TXS`/`TAS` | stack accesses, the stack pointer set |
| `clobber` | the other undocumented opcodes, `TSX` | registers of no modelled value |

Whether an operation's result is a new value or a copy of an input's (`semantics.DERIVED`)
stays a mnemonic set: it decides where a value flow edge ends, not what the value is.
`tests/test_flow_semantics.py` checks every opcode's roles against the mnemonic tables they
replace and its value tables against the reference interpreter; `tests/test_sem.py` checks
the Rust reading of the same templates (`cloudchaymber-sem`) against this one.

## Values

`semantics.values(op)` compiles an opcode's P-Code once into a straight-line program over
named inputs: the registers `A`, `X`, `Y`, `SP`, the flags `C`, `Z`, `I`, `D`, `V`, `N` (the
decimal flag included, so `ADC`/`SBC` in decimal mode are exact) and `M`, the one byte its
data comes from (`m`: the immediate operand, the data load, or the pulled byte; the load of an
indirect mode's pointer bytes is address, not data). Each output (`A`, `X`, `Y`, `SP`, the
flags, `S` the stored byte) maps to the inputs it reads, or None where its value depends on a
byte the program does not model (another load, a patched operand): that output is any value.
`semantics.evaluate(op, env)` runs the program over numpy arrays of input values, and
`semantics.table(op, out)` is the output over every member of its inputs, one array axis per
input, built in one vectorised pass and cached.

`semantics.image(op, sets)` maps value sets of the inputs (a byte's a 256-bit int, a flag's two
bits) to each output's values over every combination of the sets' members, and gives each
branch flag's preimages: per flag `C`, `Z`, `N`, `V` the opcode sets and register it relates to
(the register it writes from the same inputs, or reads and leaves), the register's values
where the flag ends 0 and where it ends 1. A branch on the flag keeps the register's values on
each edge exactly. Input combinations past `semantics.LIMIT` give every value. The index-range
analysis (`ranges`) transfers every opcode by its image; `tests/test_flow_semantics.py` checks
each table against a concrete run of the opcode's P-Code. The image is native
(`_native.Image`, cloudchaymber-sem's `image`): one per value semantics, from its compiled
steps. An output or relation over at most `semantics.TABLE` combinations is read from a table
once the combinations it has evaluated without one reach a quarter of the table's. The tables
come from one columnar run of the steps over every combination, flags as the leading axes, and
keep per row the codes over the last byte axis's every value. Otherwise each combination of
the members runs the steps once for every output and relation over the same inputs.
`semantics.outputs(op, out, many)` gives one output's values for each of many input
tuples in one call, and `tests/test_flow_semantics.py` checks every opcode's image against a
numpy brute force. `tools/image_calls.py` records a descent's images and replays them cold,
timed and checked against an earlier replay. `semantics.member_images(op, out, sets, k)` gives
the output's values per member of input `k`'s set held alone:
a value related through a shared root takes one image per root byte, and `ranges` keeps each
byte's image per opcode, output, input and the other inputs' sets, across roots and calls.
`ranges` solves natively by default (*Solving*). Its Python analysis, the reference, keeps
per graph (the last `ranges.MEMOS` graphs, equal graphs one) each transfer, edge refinement,
join and related output by its input states, each state named by an int equal states share:
analyses of one graph whose oracles differ, as `frontier.stored_bits`' rounds and
`frontier.unreachable`'s groups are, redo only what the difference reaches, with results equal
to a cold analysis'.
`tools/bench_ranges.py` times `index_ranges` on recorded `(code, IN, ranges)` pickles from cold
caches and checks each result is the recorded one.

## Lattices

A lattice has `bottom`, `top`, `join`, `meet`, `leq` and `widen` over plain values: a
`ByteSet` is a 256-bit int (bit `v` byte `v`, with `image`, `pairs`, `roll`, `below`, `stride`),
`Bits` any int bitset, `MustSet` a frozenset (None every element, joined by intersection),
`Tags` `{tag: why}` (each tag keeps its least why), `Flat` one value (None any), `Interval`
`(lo, hi)`. `Why(L)` pairs an element of `L` with its reasons, dropped at `L`'s top: the side
channel carrying the reason strings. `Map(L)` holds an element per key (a missing key top or
bottom), `Stack(L, depth)` a bounded stack, `Product` tuples. `ranges.RegState` builds the
index-range state from them.

`Links` relates values through shared roots: `(roots, links)`, each root the bytes it may hold
and each linked slot (a register, a stack item, a stored byte) per value of its root the bytes
it may hold there. The slots linked to one root hold together their entries of one of its
values, so narrowing one slot (`narrow`) keeps the root to the values it allows and every other
slot to their entries; a slot of no link holds its values independently. `root` starts a root
at a slot, unlinking the slots of an earlier one of the same name; `mapped` carries entries
through a function of the byte. Two states join the links both hold to one root, entry by
entry: the join is sound whichever instance of the root each path holds, since each state's
values are those of some root value.

## Graphs

A `Graph` holds nodes in order with their `forms` and successors, its `entries`, its `calls`
(`{node: (callees, return node)}`), the returns of each callee (`rets`) and each callee's
`maydef` registers; `pred`, `rpo` (each entry a root, unreached nodes after), `heads` (loop
heads), `block(n)`/`blocks` (straight runs) and `reversed()` follow. `Graph.of_lift` reads a
lift's instruction starts, `Graph.of_code` the instructions of an image whose bytes are all
constant but the `patched` ones, a transfer of no known target leading to None, `Graph.of_facts` the certified runs' executed instructions and edges
(its `exits` the returns with no edge), `Graph.of_ir` a lifted function's blocks. The facts'
graph is built once (`extents.Program.graph`) and shared by the reaching definitions and the
copies; the value flow runs over its `called()` copy, whose calls are the `JSR`s of one
executed target and whose returns the `RTS`s their bodies reach, wherever every edge the runs
take from such a return reaches a return node of a caller (a routine whose return the runs
take elsewhere, having pushed another address, keeps its calls as edges), each callee's
`maydef` the registers its body and its callees' may write (`callee_writes`, an unknown
opcode any; `flow_writes` gives them per node, a backward `Bits` solve); so a register a routine never writes keeps each caller's values across its
call. The code ranges are the lift's (`Graph.of_lift`).

Over a 64K image without a `Graph`, `graph.successors(m, a)` gives one instruction's static
flow (`[(kind, target)]` with `vsa`'s `EXEC`/`TAKEN`/`FALLTHRU` kinds, its jump target and a
`JSR`'s callee), `STOPS` the opcodes that never fall through and `LEN` each opcode's length.
`instruction_bytes(mem, starts, fetches=None)` marks every byte of the instructions at
`starts`, each sized by every opcode the runs' `fetches` hold at it, else by the image's;
`control_operands` the operand bytes of the transfers among them. `return_edges(mem, succ,
calls)` routes each `RTS` reached from a callee to its callers' return sites, and
`control_dependence(edges)` gives each node the branches it is directly control dependent on
(by the postdominator tree). `stored_first(pc, edges, accesses, cand, patched=())` splits the
bytes of `cand` into those every path from `pc` stores alone before any load of them, and the
rest. `store_bytes(mem, starts, fetches=None)` marks the bytes the decoded stores among
`starts` may write by their operands (absolute and zero page, the 256 bytes from an indexed
base; not indirect, stack or unstable stores), and `successors(m, a, op=)` decodes one
instruction as another opcode form over the same operand bytes.

Two analyses over a program's code: `copies(graph, mem, keys, size=COPY)` groups the sites
`keys` (`(pc, store)`) at one place of copies of one routine, as unrolled per-voice code is, and
of one store kind. Copies are paired by the shape of the code around them, as deity-informant's
instances are:

- **Leaders.** A walk starts from executed leaders of one opcode: heads of straight runs
  (`Graph.blocks`), entries, callees, the successors of each control instruction and a call's
  return.
- **The walk.** It moves in lockstep over the code's successors at one offset from each copy's
  instruction: a branch's two sides and a `JMP`'s target from the operand, so a side one
  copy's runs never take still pairs, and a return's or computed jump's from the executed
  edges. The other targets pair in address order where every copy has as many (a computed
  jump's, one per entry of its copy's table); a call is followed by its return.
- **Pairing.** A tuple pairs where its instructions agree in each form's opcode, in which
  operands are fixed (an immediate's never counts: it is data, which one copy may patch and
  another hold) and in a `JSR`'s target. Where they differ in an instruction only some
  copies have (two opcodes, a straight one leaving the stack alone in some copies, past which
  they resume at the others' opcode), the instruction is kept for those copies.
- **Exits.** A tuple that does not pair, holds an instruction already walked, or past the
  entries holds an entry or callee ends the walk.
- **Alignment.** Each data address operand of a walk of three or more copies must be affine
  in the copy index (`base + stride * k`, copies in address order), at one offset from each
  copy's instruction, or in each copy's own code; the tuples that are not are left out and the
  walk taken again.
- **Classes.** A class holds state of its own: an address its copies differ in, an operand not
  fixed or a computed jump; copies alike in every address are one routine repeated. Per head,
  partners are added furthest walking first while the copies save more (the instructions they
  hold less the routine's and a call per copy), walking at least `COPY` instructions; three or
  more copies make a class. Entries then move back while each copy's is entered from one
  instruction only and the walk from there saves more. Two copies alone do not show their
  operands are one family, so a pair is only its heads' straight runs of the same opcodes, at
  least `COPY` long.
- **Places.** A site takes its place in the class saving the most; the places are kept on the
  graph (`copy_places`).

`inductions(P)` gives `{(pc, store): (lo, hi)}` for the
indexed accesses whose index is a loop induction the code bounds (stepped by constants around
a cycle that starts from immediates, its exit tested on it), with the facts' index range. It
reads a program's reaching definitions (*Programs*).

## Solving

The worklist is native: `solve` hands the graph, the lattice and the client's functions to
`_native.flow.solve`, which steps it on the `cloudchaymber-flow` crate's `Worklist` and calls
back into Python for each transfer, refinement, join, widening and summary; the states stay
Python values. deity-informant's native value-set analysis runs on the same crate's
`Fixpoint`.

For a completed solve on the same graph, `solve(..., previous=result)` joins additional
initial facts into the saved inputs and reuses callee summaries. Pass `changed` with nodes
whose transfers or edge refinements grew. The old result remains intact, and the new
`stats` counts only the additional work. This requires monotone growth and solves without
widening, orphan seeds or early termination.

Within `stored_bits`, each growth round invalidates loads of the changed bytes and their
downstream states, including dependent callee summaries and caller continuations. The
solver reuses unaffected states and replays the edges entering the invalidated region.
This preserves register links that can first appear when a singleton grows into a set.

The index-range analysis is native whole: `ranges.solved(code, orphans, stop, native=True)`
hands the `Code` to `_native.ranges.solve` (the `cloudchaymber-ranges` crate), which reads its
graph, forms (each role and value semantics from `ranges._native_role`, the images
`_native.Image`'s) and memory oracle once, steps the states, lattice, transfers, edge
refinements, joins, call summaries and worklist in Rust, the worklist stepped as
`_native.flow.solve` steps it, and gives `IN`, `exit` and the steps back as `ranges.State`s.
Its results equal the Python analysis' (`native=False`), reasons and links included; a `stop`'s
`until` sees each state the Python solve would, at the same moment. The opcodes' images by their
input sets (`transfer::Tables`) depend on no program: a thread's solves go on with those of the
ones before, each table emptied once past its bound. A code it does not take
(`NotImplementedError`) is solved in Python. `tests/test_ranges_native.py` checks the two
agree on every analysis of the range, unreachable and frontier tests and on stops at each
moment of a solve; `tools/ranges_calls.py replay` (`--python`, `--only`) and `stops` check
them on recorded descents, and `tools/native_profile.py` summarises a `py-spy --native`
profile of them.

`solve(graph, lattice, transfer, init, direction, refine=, calls=, widen=, order=, orphans=)`
gives the fixpoint of `transfer(node, state) -> [(tag, out)]` (one out-state per form; tag
`"return"` returns to the callers) from `init` `{node: state}`, each edge's state refined by
`refine(node, tag, successor, out, state)` (None: the edge is infeasible). `calls`
(`Summaries(enter, leave, unknown)`) starts each callee from every call's state and returns
its joined exit; a caller's return is requeued only when a callee's exit changes. Widening is
off unless asked: the fixpoints are the least. `stop=(nodes, until)` ends the solve once
`until(node, state)` holds of a state joined at one of `nodes`. Its states are then partial,
each below the fixpoint's in a lattice whose join only adds, so a fact of a partial state that
only grows with the join holds of the fixpoint's. Orders: `rpo` (a priority worklist in reverse
postorder), `fifo`, `lifo` (a stack of every change); `orphans` starts every node no
reached node leads to, again after each fixpoint. The `Result` gives `IN`, `edge(node,
successor)`, `exit` per callee and `stats`, the steps per node.

The clients (the first and last here, the others in deity-informant):

- **Code ranges and value flow** (`ranges`): forward over `of_lift`, or over
  `Code(P.graph.called(), memory.Facts(P))` for the runs, with `RegState`, calls by summaries, branch edges refined (a table load's rows narrow its index),
  orphans knowing nothing (`analyse(code, orphans=False)`: no state, as `frontier.stored_bits`
  uses it to count only code a path reaches).
- **Reaching definitions** (`extents.Program`): forward `Bits` in `rpo` over the facts' graph,
  each exit reaching the entries through memory only; a second solve refines each edge where
  the first's definitions say a branch finds a register zero to a literal zero, so both are
  plain monotone solves; `inductions` read them.
- **Types** (`extents.Flow.types`): backward `Tags` over the value flow, each tag keeping its
  least instruction, so the whys do not depend on the order.
- **Stored first** (`cgen.stored_first`): forward `MustSet` over each function's `of_ir`,
  callees by their summaries, recomputed only where a callee's summary changed.
- **Interfaces** (`interfaces`): backward and forward `Bits` over the instructions, each call an
  edge to its callees and one to its return, told apart by `refine`.

## Memory

Run facts reach an analysis only through a memory oracle: `CodeOnly(consts, volatile, data)`
knows the code's constant bytes and the bytes it follows (none of the stack page or the
volatile ranges), and `data` the values each byte no store writes may hold: a load reads them
direct, or through an index the union over the bytes its index's values reach (`read`), so an
indexed read of constant data depends only on its index; `Facts(P)` adds the value flow, per memory operand the bytes it holds in the runs,
per indexed load a row of its entries' bytes per index (`operand_values`), and per store
the bytes the bytes it writes hold (`stored_values`, the facts' cells): a store's byte is one
of them. `check(ranges,
observed)` lists the sites a run indexes outside their code range.

## Programs

`Graph.of_facts`, `memory.Facts`, `memory.operand_values`, `memory.stored_values` and
`memory.held_values` read a program's certified runs from an object `P`
holding:

| Attribute | What it holds |
| --- | --- |
| `insn` | `{pc: [{"mn", "mode"}]}`: each executed instruction's forms |
| `succ` | `{pc: {pc}}`: the executed edges |
| `entries` | the entry points |
| `mem`, `memories` | the start image, and each start state's image |
| `stored` | the addresses some run stores |
| `volatile` | `[(lo, hi)]` ranges of no followed value (`hi` exclusive) |
| `accesses(pc)` | `[(slot, store, addresses)]`: each data access slot of an instruction |
| `f.cells`, `f.fetches` | per stored address the values it holds, and per stored code byte the values it is fetched with |
| `f.states`, `f.state_slots` | per start state `{(pc, store): addresses}` of the last slot, and per slot `{(pc, store, i): addresses}` (None where the facts keep none) |
| `graph` | `Graph.of_facts(P)` |
| `ids`, `defs` | the reaching definitions: `{(pc, loc): id}` and each id's `(pc, loc)` (`pc` None at an entry); each executed form's `defs` `{loc: input locations}` |
| `reach(pc, loc)` | the ids of the definitions of `loc` reaching `pc` |
| `f.bases` | per indexed access slot `(pc, store, i)` its `(base, index)` pairs |

`flow.graph.inductions` reads the last four.

`flow.program.Program(facts, images, entries, volatile, stored, code)` is one, built from
certified run facts (awhbitahl's `facts.Facts`: `executed`, `edges`, `slots`, `accesses`,
`fetches`, `bases`), the start states' images, the entries, the volatile ranges and the masks
of the bytes the runs store and execute. Each executed instruction gets a form per opcode its
fetches held, with its dependences (`semantics.instance`), and reaching definitions are solved
over the executed edges, each exit reaching every entry through memory alone. A branch on Z
set by a register's every definition gives that register a literal zero definition on its zero
edge, where the plain solve confirms it. On top of the table:

| Method | What it gives |
| --- | --- |
| `index_defs(pc)` | the definitions of an indexed instruction's index register reaching it |
| `sources(pc, loc)` | the definitions whose value `loc` holds at `pc`, literals (unpatched immediates, entry registers) left out |
| `literal(d)`, `immediate(pc)` | whether a definition is a literal; whether an instruction takes an immediate no store writes |
| `loc(pc, i, at)` | the location an access reaches: a byte, the stack page `STK`, a volatile access `("dev", pc, i)` or one over several bytes `("s", pc, i)` |
| `device(a)`, `stack(a)` | whether a byte is volatile, on the stack page |

darc-cyty's `extents.Program` extends it with device-register names and song data;
`tests/runs.py` records one from concrete runs (`recorded`, and `facts_of` the facts
`Program` takes).

## Conditions

`flow.conditions.conditions(mem, starts, entries=(), *, patched=None, jumps=None, given=None)` gives
`{branch: (Condition, ...)}` for the conditional branches among the instructions at `starts` of a
64K image. A `Condition(setter, left, relation, right)` states that `left relation right` holds
where the branch is taken, its flag set at `setter`; a branch has one per instruction whose flag
reaches it. `relation` is `==`, `!=`, `<` or `>=`, unsigned.

```python
from cloudchaymber.flow.conditions import conditions

mem = bytearray(0x10000)
mem[0x1000:0x100A] = bytes.fromhex("bd0012290fc905f00160")  # LDA $1200,X; AND #$0F; CMP #5; BEQ
conditions(mem, [0x1000, 0x1003, 0x1005, 0x1007, 0x1009])[0x1007]
# (Condition(setter=0x1005,
#            left=("&", ("load", "absx", 0x1200, 0x1000), ("const", 0x0F)),
#            relation="==", right=("const", 5)),)
```

The flag's tree (`semantics.expressions`) is read over the reaching definitions of the registers,
flags and stacked bytes (`solve` over `Bits` and `Stack`). Values are bytes, sums modulo 256:

| Expression | What it is |
| --- | --- |
| `("const", v)` | an immediate, or a constant of the opcode |
| `("load", mode, address, pc)` | the byte the instruction at `pc` loads: its addressing mode names the index or pointer; `address` is its operand, None where `patched` |
| `("in", slot)` | the register or flag as the routine is entered |
| `("call", callee, slot, pc)` | the register or flag as the call at `pc` leaves it (`callee` None: several, or unknown) |
| `("any", e, ...)` | one of several values: a join |
| `("reg", slot, pc)` | the register as the instruction at `pc` finds it: around a loop, or past `LIMIT` nodes |
| `("pull", pc)` | a pulled byte of no known push |
| `("set", slot, pc)` | what an instruction of patched opcode leaves |
| `(op, a, b)` | `+ - & \| ^ << >>` and the comparisons `== != < <=` |
| `("ADC", a, m, c)`, ... | a sum or difference in the decimal mode in force, `("carry", e)` and `("overflow", e)` its flags |

A compare's Z and carry relate its operands. Every other flag is its value against zero: a sign
test is `value & $80`, `BVS` after `BIT` `memory & $40`, the carry of a shift the bit shifted out.
A load names where the byte came from, not that it still holds it at the branch.

`entries` are the starts entered from elsewhere; every callee, and the first start of a run or
loop nothing leads to, is one. A call sets the registers its callee may write
(`graph.callee_writes`) and every flag, so a register the callee leaves keeps the caller's value.
A callee is any code where it leaves by an unresolved transfer. `patched` are the addresses some
store writes: a patched immediate is a load of its own byte, a patched branch opcode is left out.
`jumps` gives the targets of computed transfers, an `RTS` used as one included, in place of the
operand of a `JSR`, `JMP` or branch it names.

`given` states what registers and flags hold whenever control is at an address, `{address:
{slot: expression}}`: from the instruction there on, that definition stands in place of whatever
reached it, and flows, joins and is overwritten as any other. A slot not named keeps what
reaches it. The expression is the caller's own and is given back as it is. An address outside
`starts` is ignored.

`conditions` is one use of `Definitions(mem, starts, entries=(), *, patched=None, jumps=None,
given=None)`, which answers for any instruction:

| Method | What it gives |
| --- | --- |
| `reach(pc, slot)` | the definitions of the register or flag `slot` that the instruction at `pc` finds: None the value before the code, an address the instruction there, `("given", address)` one of `given` |
| `value(pc, slot)` | the expression `slot` holds before the instruction at `pc` |
| `branch(pc)` | the `Condition`s of the branch at `pc` |
| `condition(q, flag, want=1)` | the `Condition` where `flag`, as its definition `q` leaves it, is `want`: a compare's, whether or not a branch reads it |
| `constants()` | the `Constant(pc, value, variable, site, mask)`s: the immediate `value` at `pc` is stored in the byte at `variable` by the instruction at `site`, through any register moves, or compared there (`site == pc`) with the bits `mask` of it |
| `switches()` | `{first comparison: Switch(variable, cases, default)}`, `cases` `((value, branch, target), ...)`: consecutive branches that compare one variable with different constants, each reached where the last found no match |

```python
from cloudchaymber.flow.conditions import Definitions

starts = [0x1000, 0x1003, 0x1005, 0x1007, 0x1009]
code = Definitions(mem, starts, given={0x1000: {"X": ("load", "abs", 0x7164, None)}})
code.reach(0x1007, "X")       # [("given", 0x1000)]
code.value(0x1007, "X")       # ("load", "abs", 0x7164, None)
code.condition(0x1005, "C")   # where the carry of CMP #5 is set: relation ">="
```

A variable is a byte at a fixed address no store patches. A compare meets one only if every value
that may reach it is a variable's, a store every immediate that may reach it.

`fold(expr)` sums runs of constant steps, drops `& $FF` and makes equal alternatives one;
`Condition.folded()` folds both sides and `Condition.holds()` is then True or False where both are
constants, else None. `variable(expr)` is the address of the variable an expression is, or None.

## Interfaces

`flow.interfaces.interfaces(mem, starts, entries=(), *, jumps=None, known=None)` gives `{entry:
Interface}` for the routines among the instructions at `starts` of a 64K image: `entries`, every
callee and every computed target. An `Interface` holds, over `A`, `X` and `Y`:

| Field | What it is |
| --- | --- |
| `clobbers` | the registers the routine or one it calls may write |
| `inputs` | the registers some path reads before writing them, in the routine or one it calls |
| `outputs` | the registers every path to a return writes and some caller may then read before writing them, or its own caller where it returns first |
| `direct` | the registers the routine's own instructions write |
| `callees` | the routines it calls or continues in, ascending |
| `certain` | whether every transfer it reaches, through its callees, has known targets |

```python
from cloudchaymber.flow.interfaces import interfaces

mem = bytearray(0x10000)
mem[0x1000:0x100A] = bytes.fromhex("2007108d001360a90560")  # JSR $1007; STA $1300; RTS; LDA #5; RTS
interfaces(mem, [0x1000, 0x1003, 0x1006, 0x1007, 0x1009])[0x1007]
# Interface(clobbers={"A"}, inputs=set(), outputs={"A"}, direct={"A"}, callees=(), certain=True)
```

A routine ends at a return (`RTS`, `RTI`, `BRK`) and where a jump, a branch or the next
instruction is another entry: a tail call, a callee that returns for it. Its paths go on through
that callee, and through a call only as the callee leaves the registers: one a callee writes on
some paths alone still holds the caller's value on the others, so a read after the call is an
input too, and no path goes on past a callee that never returns. `clobbers`, `callees` and
`certain` count the code past every call, whether or not its callee returns.

`jumps` `{transfer: targets}` names the targets of computed and patched transfers, in place of
their operands, used where every one is in `starts` or `known`. `known` `{address: (reads,
writes)}` gives the registers of routines outside `starts`, `writes` taken as written on every
path; they count as the instructions of the routine that calls them. Any other way out of
`starts` (an indirect jump, a transfer named with no usable targets, a call, jump, branch or run
to an address outside it) is to unknown code: it may read and write every register, writes none
for certain, and leaves the routine and its callers not `certain`.

The solves are three: the registers written and unknown code reached (`graph.flow_writes`, as
`callee_writes`), backward the registers read and those left unwritten on the paths to a return,
a call composing its callees' effect with that of the code past it, and forward from each call
to its callees the registers its caller may read after it.
