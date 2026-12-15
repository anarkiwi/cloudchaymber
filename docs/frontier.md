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

`infeasible(image, executed, edges, entries, stored=(), volatile=(), fetches=None)` gives
`{(branch, target): why}` for the frontier sides that no path from `entries` takes.

The proof runs the value-set analysis of `cloudchaymber.ranges` over the executed and unrun
code. Its inputs:

- Every byte not in `stored`, outside the stack page and the `volatile` ranges, holds the
  image's value: code, and data such as song tables.
- A computed jump, and a jump or call whose operand is stored, goes to the targets `edges`
  record. A branch whose offset is stored goes to the targets of its fetched offsets.
- Branch edges refine the flags, so a test's fall-through fixes its flag for the next test.
- An immediate operand, a set bit and a compare of a bounded register each fix the flag they
  set.

A side is infeasible where the flag it needs holds only the other value before the branch.
`why` names the flag and its value. A side whose flag the analysis leaves open is not proven
either way.

The proof holds relative to the image's unstored bytes and to the targets in `edges` and the
fetched offsets. Code that a state reaches through a target the runs never took, or with a
data byte the runs never store changed, is outside it.
