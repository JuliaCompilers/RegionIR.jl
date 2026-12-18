# How RegionIR fits together

RegionIR is useful when a target needs structured control flow or several
passes need to edit the same program. For a single scan of a flat graph,
working directly on [Julia SSA IR](https://docs.julialang.org/en/v1/devdocs/ssair/)
saves a traversal and a second representation.

Consider a loop that returns as soon as it finds a match. Wasm can
return directly from the loop body. A target that requires a single loop exit
may need a flag and a result carried out of the loop. Encoding the flag at
import would make every backend pay for it. RegionIR delays that choice until
the caller selects a [profile](julia.md).

## One representation throughout

The [core](../src/core) defines operations, regions, values and control
transfers independently of Julia's compiler. The
[Julia layer](../src/julia) maps statements and inference facts into this
representation. The [structurizer](../src/structurize) moves operations from
basic blocks into nested regions. A consumer can keep the Julia operations,
replace them with its own [dialect](dialects.md), or mix the two.

The model follows [MLIR's hierarchical visibility](https://mlir.llvm.org/docs/LangRef/#value-scoping)
and shares ideas with Julia's [UnifiedIR proposal](https://github.com/JuliaLang/julia/pull/62334).
Each region holds an ordered list of operations ending in a terminator.
A `core.cfg` owns one such region per basic block. Within that graph, dominance
determines which definitions a block can see. In structured code, a region can
see the values available before its owner. The owner's results become visible
only after it completes.

A value is either a region argument or one result of an operation. A Julia call
returning a tuple has one result. An `if` joining two independent values has two
results. Removing the first leaves the second value's identity intact and
requires no tuple projections or edits to its users.

## What an edit costs

`Op`, `Value` and `Region` index columns in one IR. Their IDs are stable
and never reused. This makes definition lookup constant time and lets a pass keep
side tables across insertions and moves. Because an ID is local to one IR,
a pass must keep handles from different functions separate. Erased objects leave
holes. The lifts can repack operand and result storage because positions in
those pools are private.

Each region has a doubly linked list. Inserting, moving or erasing an operation
changes a constant number of links. Checking a move, inspecting uses or erasing
a subtree may cost more. Order comparisons use a numbering recomputed on
demand in the affected region.

Each operand occupies one tagged word. Literals are interned by `===`, so
`Literal(1)` and `Literal(1.0)` stay distinct. The public views decode these
words on access. An operation's attributes carry data such as an invoke target.
They cannot hide a use of an SSA value.

The first use query builds a reverse index. Each occurrence, including an edge
argument, links into its value's list. Replacing one operand unlinks the old
occurrence and links the new one. `uses` counts both occurrences in `f(x, x)`,
`users` reports the call once, and `nuses` reads a stored count. Tokens name
operations and have a separate index. See [the editing benchmark](../bench/edit.jl)
for the costs of traversal, indexing and rewriting.

Keep an operation or value handle across edits. A `Use` or `Edge` names a
position, so reacquire it after changing the operation's layout. Access
each IR from one task at a time since even queries can fill caches.

## Control flow and dataflow

Every transfer binds the values in its target's signature.

| Target | What it binds | Example |
|---|---|---|
| Region entry | Region arguments | A branch to a basic block, a loop's initial values or a `continue` |
| Operation completion | Operation results | A `yield` to the owner or a `break` to an enclosing operation |
| Function exit | No local values | A `return` |

An edge belongs to a terminator. A transfer also covers control flow implicit
in an owner, such as a counted loop skipping its body. A dialect describes
these paths through `RegionOwner`. Use `transfer(ir, edge)` for a single
edge and `incoming(ir, target)` for one join. For whole-function analysis,
[group transfers by target](emitters.md#collect-inputs-for-an-analysis)
in one walk to avoid rescanning subtrees.

Consider [`scf.while`](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scfwhile-scfwhileop).
The initial values and the body's yields feed the test region. The test
forwards its payload to the body on success and to the loop results on
failure. These two destinations share the same operand uses. Their signatures
can differ from the test region's arguments. This is why a general analysis
follows `bindings` instead of pairing loop arguments and results by position.

An owner can also produce a value itself, such as a counted loop's counter.
Its binding has no supplying use. This differs from a use of `Absent()`, which
means that a path supplies no definition. In Julia's SSA form, definedness
checks travel separately. A backend must preserve those checks and avoid
evaluating a filler on the undefined path. See [writing a pass](passes.md)
for the precise rules.

An owner can also apply a region as a function, as MLIR's `linalg.generic`
applies its body to each element. The `yield` of such a region hands its
values to the owner, which uses them like operands. No transfer binds them,
and the owner produces its own results (see
[kinds that own regions](dialects.md#a-body-applied-to-each-element)).

## Choosing the control flow

Import makes phis into block arguments and their inputs into edge arguments.
Both lifts merge equivalent arguments where the inputs can safely stand for
one another. They make irreducible control flow reducible by routing edges
through a dispatch block when needed.

- `:cfg` keeps the block graph. It is also useful for diagnosing a failed lift.
- `:exits` places loops and labelled blocks using the dominator tree. Branches
  can leave several levels of nesting. A block dominated by a loop header may
  lie in its region even when it runs only on exit. Lexical nesting alone
  cannot establish that an operation runs repeatedly.
- `:single_exit` normalizes shared continuations and loop exits before nesting
  the blocks. Values needed after an operation leave through its results.
  This can increase the number of carried values considerably. The exact
  restrictions on exits are in the [profile verifier](../src/structurize/profiles.jl).

Loop promotion must preserve the iteration sequence, including the last
increment. For example, `a:typemax(Int)` cannot use `typemax(Int) + 1` as an
exclusive bound. A positive step greater than one can overflow even when
the bound fits. The [Julia layer](julia.md) can shift or widen the counter
or peel the endpoint for a target with signed exclusive loops. A hand-written
`while` whose increment can wrap must retain that behavior.

Exceptions have a separate path. A throw can occur partway through a protected
body, so a terminator's arguments cannot describe which writes reached a
handler. In the raw graph, `julia.phic` reads the most recent of its
`julia.upsilon` writes. A lift turns the writes into cell stores and the
read into a load. An exit evaluates its operands first, then removes the
handlers it leaves, innermost first. Restoring the exception stack is a
separate operation. See [`core.try`](kinds.md#coretry) and the
[emitter guide](emitters.md#exceptions).

## Where verification stops

Editing primitives maintain storage and check local preconditions.
`batch!` delays debug verification across a sequence of edits. It does not
roll back a failed sequence. `verify` checks the resulting structure, dialect
and layer rules, and optionally the requested profile.

A verifier cannot prove that a rewrite preserves a program. For instance, an
incoming type can be wider than a Julia phi's inferred type because only a
subset of values reaches the use. Changing the incoming value can invalidate
that inference even if the transfer still has the right arity. The pass owns
that proof and must update any affected facts. [Writing a pass](passes.md)
covers `redefined!`, effects and the distinction between removing an operation
where it stands and moving it to a path where it did not run.
