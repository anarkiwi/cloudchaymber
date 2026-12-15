# Frontier

`cloudchaymber.frontier` finds the code the runs never reached, and proves which branch sides
no path can take.

## Frontier

`frontier(image, executed, edges, fetches=None)` gives one `Frontier(branch, target, taken,
unrun)` per side of an executed conditional branch that no `(pc, next)` of `edges` takes:

- `taken` tells whether the side is the branch taken or its fall-through.
- `unrun` holds the instruction starts decoded from `target` (`unrun(image, start, executed,
  fetches)`). The decode follows both sides of each branch, a `JSR`'s target and its return,
  and a `JMP`'s target. It stops at executed code, `RTS`/`RTI`/`BRK`/`JAM`, or a computed jump.

`fetches` (`{address: values}`) are the bytes the runs fetched where they patch the code. A
patched branch has one target per offset fetched, and a patched opcode decodes in each form
fetched. Elsewhere the image's bytes hold.

The walk decodes only. It analyses no values and runs nothing, so it is deterministic and
takes time in proportion to the code.

## Infeasible sides

`infeasible(image, executed, edges, entries, stored=(), volatile=(), fetches=None,
states=(), held=None, fixed=None, reads=None)` gives `{(branch, target): why}` for the
frontier sides that no path from `entries` takes.

The proof runs the value-set analysis of `cloudchaymber.ranges` over the executed and unrun
code. Its inputs:

- Every byte not in `stored`, outside the stack page and the `volatile` ranges, holds a value
  it has in the image or in one of the other start states `states` (`unstored`): code, data
  such as song tables, and the bytes init leaves that play never stores. A byte whose values
  differ between the start states holds any of them, so a side is proven only where every
  combination fixes its flag: the bits it tests may not differ between the states.
- A load through an index reads the values of the bytes its index's values reach, so a read
  of unstored data depends only on its index. A called routine keeps the registers its body
  never writes (`flow.graph.callee_writes`).
- `fixed`, where given, limits the bytes holding their start values to the code's and its
  own: any other byte, song data among them, holds any value.
- `reads` (`{pc: addresses}`) gives each executed load the addresses the certified runs read:
  where every one holds the proof's values the load reads theirs alone.
- `held` bounds a stored byte to the values its stores may leave (each a `ByteSet`, the start
  values among them): its fixed bits are constants of the proof as an unstored byte's are.
- A computed jump, and a jump or call whose operand is stored, goes to the targets `edges`
  record. A branch whose offset is stored goes to the targets of its fetched offsets.
- Branch edges refine the flags, so a test's fall-through fixes its flag for the next test.
- An immediate operand, a set bit and a compare of a bounded register each fix the flag they
  set.

A side is infeasible where the flag it needs holds only the other value before the branch.
`why` names the flag and its value. A side whose flag the analysis leaves open is not proven
either way.

The proof holds relative to the start states' unstored bytes, `held`, and the targets in
`edges` and the fetched offsets. Code that a state reaches through a target the runs never
took, or with a data byte the runs never store changed, is outside it.
