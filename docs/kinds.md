# The kinds

Every operation has a *kind*, a name in a dialect: `core.if`, `scf.for`, `julia.call`.
The kind says what the operation's operands are, how many results and regions it has,
and, for a terminator, where it may transfer control. This page lists every kind of the
three dialects this package defines (`core`, `scf`, `julia`), which are all the kinds a
lift emits. A consumer may register more ([Adding a dialect](dialects.md)); cuTile's
`tile` kinds are such.

How to read the entries:

- **Operands** are named by *roles*, and a pass reads them by role:
  `operand(ir, op, :cond)` for a role of one operand, `operands(ir, op, :init)` for a
  variadic one (marked `...`, always last). `operands(ir, op)` gives them all in order.
- **Regions** are named too: `region(ir, op, :then)`. `regions(ir, op)` gives them in
  order.
- **Results** are the operation's values, `results(ir, op)`; `result(ir, op)` when there
  is exactly one. "Any number" means the count is fixed when the operation is created.
- **Edges** are the control transfers of a terminator, `edges(ir, term)`; each goes to a
  *target* and carries arguments that bind the target's slots (see
  [Reading the IR](emitters.md#control)). Three targets exist: the *entry* of a region
  (binding its arguments), the *completion* of an operation (binding its results), and the
  *function exit*.
- **Where**: the profiles whose output contains the kind. `:cfg` is the imported form;
  `:exits` and `:single_exit` are the two structured lifts ([The Julia layer](julia.md)).

A few terms. A *phi* is Julia's join of values at a merge point, one input per incoming
edge; here it is a region argument or an operation's result, and its inputs are the
arguments of the transfers into it. A loop's *carries* are the values it passes from one
iteration to the next; an `scf.while`'s *payload* is what its condition passes on. A
*world* is Julia's counter of method and binding definitions; code is valid for a range of
them.

In printed IR, `%n` is a value, `^n` a region, `#n` an operation that owns regions,
`#undef` an absent input, and `token(#n)` a reference to an operation by token.

```julia
import RegionIR as R
using RegionIR: @k_str
```

## Structured control flow (`core`)

### `core.if`

| | |
|---|---|
| Operands | `cond` |
| Regions | `then`, `else` (both always present) |
| Results | any number |
| Where | `:exits`, `:single_exit` |

Runs `then` if `cond` holds, `else` otherwise. An arm that ends in `yield` completes the
`if`, and the yielded values become its results; an arm may instead leave further out
(`break`, `continue`, `return`) or end in `unreachable`, and then contributes nothing to
the results. Under `:exits`, a `break` from deeper inside an arm may also complete the
`if` directly. The condition is a `Bool` value or a `Bool` literal under the Julia layer:
where Julia's branch condition was not known to be a `Bool`, a `julia.check_bool` before
the `if` checks it, so that `core.if` itself never throws. Neither arm has arguments.

### `core.block`

| | |
|---|---|
| Regions | `body` |
| Results | any number |
| Where | `:exits` |

A labelled region: entering runs `body` once, and the block's completion is a target that
a `yield` at the end of the body, or a `break` to the block from anywhere inside it,
reaches, with the values passed as the block's results. It is how the `:exits` lift makes a
merge point: code after the block runs once any path in it has reached the block's end. The body has no arguments.

### `core.loop`

| | |
|---|---|
| Operands | `init...` |
| Regions | `body` |
| Results | any number |
| Where | `:exits`, `:single_exit` |

A loop with its own exit conditions. Entering runs `body` with the `init` values as its
arguments; a `continue` to the loop runs the body again with the values it carries; a
`break` to the loop completes it, with the values it carries as the loop's results. The
body cannot `yield`, so every path through it ends in `continue`, `break`, `return` or
`unreachable`. The body's argument types join the initial and the back-edge values, and
are independent of the result types.

Being inside a loop's region does not mean running repeatedly: under `:exits`, code the
loop header dominates may sit inside the loop region after a `break` path (it runs once,
on the way out). An analysis that needs what repeats computes the natural loop from the
`continue` edges.

### `core.try`

| | |
|---|---|
| Operands | `scope...` (none or one) |
| Regions | `body`, `handler` (the handler is optional) |
| Results | any number |
| Where | `:exits`, `:single_exit` |

Runs `body` with a handler installed. If an operation in the body throws, control goes to
`handler` (exception transfer is implicit: no edge goes from the throwing operation to the
handler). A try without a handler only sets a scope, and a throw in its body propagates as
if the try were not there. Either region completes the try by `yield`, and a `break` to the try from
anywhere inside it does too; the values become the try's results.

Every transfer that leaves the protected body, to the try's completion or further out,
first runs the try's *leave action*: the handler and the scope are removed. The handler
itself runs with them removed already. `left_trys(ir, edge)` lists the trys whose bodies a
transfer leaves, innermost first; a target whose branch leaves the handler's scope by
itself (Wasm's `try_table`) needs no action, one that does not (C's `setjmp`) runs them in
that order after the transfer's operands are evaluated. A transfer out of the handler
leaves nothing of that try.

The `scope` operand is the dynamic scope that `ScopedValue`s read inside the body: none
means the body inherits the current scope, a literal `nothing` an empty scope. A try that
only sets a scope has no handler: ask `length(R.regions(ir, t))` before
`R.region(ir, t, :handler)`, which throws for a missing region. Neither region has
arguments: values cross into the handler through cells (below), and values computed in
the body reach code after the try through its results.

A handler typically ends with `julia.pop_exception` and then leaves (`yield`, `break`,
`return`), or rethrows (a call that never returns, followed by `unreachable`).

### `core.cell`, `core.cell_set`, `core.cell_get`

| | `core.cell` | `core.cell_set` | `core.cell_get` |
|---|---|---|---|
| Operands | none | `cell`, `value...` (none or one) | `cell` |
| Results | the cell's handle | none | the value |
| Where | `:exits`, `:single_exit` | same | same |

A cell carries a value into a handler, which no transfer can do: the handler is entered
from wherever the body throws. `%c = core.cell` declares storage, unassigned, each time it
runs; its handle has type `Cell{T}`, and `cell_content(ir, c)` gives `T`, the type to
allocate the storage as. `core.cell_set %c, %v` stores a value and `core.cell_set %c`
makes the cell unassigned again; `core.cell_get %c` reads what it holds, an undefined
value if it is unassigned. The lift declares one cell per Julia `PhiCNode` at the start of
the function body, sets it where Julia had an `UpsilonNode`, and reads it in the handler.

A `cell_get` may give a type narrower than the cell's. A `cell_set` may store a value
outside the cell's type: Julia stores values the handler never reads (one assigned after
the body's last operation that may throw), and an emitter whose storage cannot hold such a
value may skip the store when the value is not of the content type at run time. Cell
operations claim no effects, so the passes keep their order.

## Exits (`core`)

These are the terminators that leave a region. They are sealed in `core`: no other
dialect can add a way to leave a region, so whether a region can be left early is
answered by scanning for these kinds.

### `core.yield`

| | |
|---|---|
| Operands | `values...` |
| Edges | owner-directed: to what the owner says follows this region |
| Where | every profile |

Ends a region and hands `values` to the region's owner. What it means depends on the
owner:

| Owner | A `yield` of its region |
|---|---|
| `core.if`, `core.block`, `core.try` | completes the owner: `values` become its results |
| `core.cfg` | completes the `cfg` from this block: `values` become its results |
| `scf.for` | ends the iteration: `values` are the carries of the next one, or the loop's results after the last |
| `scf.while`, `after` region | `values` are the arguments of the next `before` region |
| `core.loop` | not allowed: a loop's body ends in `continue` or `break` |

`edges(ir, y)` gives one edge per target the owner names (both of an `scf.for` yield's:
the body's entry and the loop's completion), each carrying the same `values`.

### `core.break`

| | |
|---|---|
| Edges | one, to the completion of an enclosing operation |
| Where | `:exits` (to any enclosing operation), `:single_exit` (to the nearest loop, or to the nearest try from its body) |

Completes the operation its edge names, with the edge's arguments as that operation's
results. Under `:exits` it may leave any number of enclosing operations: a `block`, a
`loop`, an `if`, a `try`. It never targets an `scf.for` or `scf.while`, which cannot be
left early.

### `core.continue`

| | |
|---|---|
| Edges | one, to the entry of an enclosing `core.loop`'s body |
| Where | `:exits` (any enclosing loop), `:single_exit` (the nearest loop) |

Runs the body of the enclosing `core.loop` its edge names again, with the edge's arguments
as the body's arguments.

### `core.return`

| | |
|---|---|
| Operands | `value` |
| Edges | one, to the function exit (binding nothing) |
| Where | every profile (under `:single_exit` only outside loops, and not in a try's body) |

Returns `value` from the function. Its edge carries no arguments: what it returns is its
own operand.

### `core.unreachable`

| | |
|---|---|
| Edges | none |
| Where | every profile |

Ends a region that control never reaches the end of: after a call that never returns,
after a loop that never completes, at the end of the root region in `:cfg` form.

## Unstructured control flow (`core`, `:cfg` form)

### `core.cfg`

| | |
|---|---|
| Operands | `init...` |
| Regions | any number: the basic blocks |
| Results | any number |
| Where | `:cfg` |

An island of unstructured control flow. Its regions are basic blocks; the first is
entered with `init` as its arguments, the others are reached by branches between them.
Phis are block arguments, and a phi's inputs are the arguments of the branches into its
block. Between the blocks of a `cfg`, visibility is dominance. A block that yields
completes the `cfg`. An imported function is a root region holding one `cfg` and an
`unreachable`; the structured lifts replace it.

### `core.br`, `core.condbr`

| | `core.br` | `core.condbr` |
|---|---|---|
| Operands | none | `cond` |
| Edges | one, to a block of the enclosing `cfg` | two: taken if `cond` holds, then if it does not |
| Where | `:cfg` | `:cfg` |

Branches between the blocks of a `cfg`, carrying the arguments of the target block.

## Counted and condition loops (`scf`)

Neither loop can be left early: nothing inside may `break` to it or out of it, `continue`
it or an enclosing loop, or `return`. Its body runs to the end and yields, and the loop
decides whether it runs again. The `:single_exit` lift promotes a `core.loop` to one of
them where that is proved to do the same (`structurize(...; promote = true)`, the default
there); Julia export needs `expand_loops!` first, which turns them back into `core.loop`s.

### `scf.for`

| | |
|---|---|
| Operands | `lower`, `upper`, `step`, `init...` |
| Attributes | `inclusive::Bool` |
| Regions | `body` |
| Results | one per carry |
| Where | `:single_exit` with promotion |

Runs `body` for each value of the induction variable from `lower` by `step` up to
`upper`, which is visited if `inclusive`. The body's first argument is the induction
variable, which the loop produces itself; the others are the carries, entered with `init`
and then with what the body yields. Entering may skip the body; the loop completes with
the last carries (with `init` if the body never ran).

The contract: `step` is positive, and iteration does not wrap. An inclusive range ends on
`upper`; an exclusive one's last increment is representable. Under the Julia layer the
bounds, the step and the induction variable have one fixed-width integer type, whose
signedness orders them. The lift produces inclusive loops (Julia's ranges are);
`exclusive_loops!` rewrites them for targets whose counted loop excludes its bound and
compares signed ([The Julia layer](julia.md#counted-loops)).

### `scf.while`

| | |
|---|---|
| Operands | `init...` |
| Regions | `before`, `after` |
| Results | one per payload value |
| Where | `:single_exit` with promotion |

MLIR's `scf.while`. `before` is entered with `init`, and ends in `scf.condition %c,
%payload...`: if `%c` holds, `after` runs with the payload as its arguments, otherwise the
loop completes with the payload as its results. `after` yields the next arguments of
`before`. The two regions' signatures may differ.

### `scf.condition`

| | |
|---|---|
| Operands | `cond`, `payload...` |
| Edges | owner-directed: the entry of `after`, and the completion of the loop |
| Where | the end of an `scf.while`'s `before` region |

## Julia statements (`julia`)

Every Julia statement that is not control flow becomes one operation with one result, its
SSA value, so that the statement's type, flags, call info and source location stay
attached to it. `statement(ir, op)` gives most of them back as Julia IR (an `Expr`, a
`PiNode`, ...), for an emitter written for `IRCode`; `julia.check_bool` has no statement
form, and a token operand needs a function that names it
([Reading the IR](emitters.md#operands)).

### `julia.call`, `julia.invoke`, `julia.invoke_modify`

| | |
|---|---|
| Operands | `callee`, `args...` |
| Attributes | `invoke`, `invoke_modify`: `target`, the `MethodInstance` or `CodeInstance` |
| Results | one |

A call of the function `callee` with `args`. In imported code the callee is usually a
binding (`GlobalRef(Base, :add_int)`); `callee(ir, op)` resolves it to the function object,
`Some(f)`, when it is known over the IR's worlds. A call a pass creates may name its
function either way ([Writing a pass](passes.md#naming-a-function-or-a-global)).

### `julia.value`

| | |
|---|---|
| Operands | `value` |
| Results | one |

A statement that is just a value: a literal, a read of a global (a `GlobalRef` operand),
a copy of another value, or the `nothing` that Julia leaves for a deleted statement.

### `julia.pi`

| | |
|---|---|
| Operands | `value` |
| Attributes | `type` |
| Results | one |

Julia's `PiNode`: `value`, known to be of `type` here. It rests on where it is (a type test
dominates it), so it is never speculatable.

### `julia.check_bool`

| | |
|---|---|
| Operands | `value` |
| Results | one, a `Bool` |

Gives `value` if it is a `Bool`, and otherwise throws the `TypeError` that a Julia branch
on a non-`Bool` throws. The importer puts one in front of a branch whose condition is not
known to be a `Bool`, so that `core.if`, `core.condbr` and `scf.condition` never throw.
Export folds it back into the branch that follows it, when the branch is its only use and
has its location; any other exports as a branch of its own
([The Julia layer](julia.md#export)). It has no `statement` form: an emitter emits the
check itself.

### `julia.pop_exception`

| | |
|---|---|
| Operands | `handler`, a token |
| Results | one |

Restores the exception stack to its depth when a handler was installed. Its operand names,
by token, the `core.try` whose handler it is in (in `:cfg` form, the `julia.enter` that
installed the handler); `operand(ir, op, :handler).op` is that operation. A token is not
an SSA use, so `statement(ir, op)` refuses it: an emitter either dispatches on the kind or
passes a function that names the token.

### `julia.the_exception`

| | |
|---|---|
| Results | one |

The exception being handled, in a handler.

### Other statements

The other kinds are Julia's remaining `Expr` heads, one kind per head. Each takes the
`Expr`'s arguments as its operands, either as executable operands (an `SSAValue` or
`Argument` becomes a value, a `GlobalRef` a binding read, anything else a literal), or, for
the heads that hold only data, each as a literal:

| Kind | Head | Arguments | What it is |
|---|---|---|---|
| `julia.new` | `:new` | executable | a new object of a type, from its fields |
| `julia.splatnew` | `:splatnew` | executable | the same, from a tuple of fields |
| `julia.foreigncall` | `:foreigncall` | executable (the name, types and counts are literals) | a `ccall` |
| `julia.cfunction` | `:cfunction` | executable | a C function pointer to a Julia function |
| `julia.isdefined` | `:isdefined` | executable | whether a binding or a value is defined |
| `julia.throw_undef_if_not` | `:throw_undef_if_not` | executable | throws `UndefVarError` for the name unless the condition holds |
| `julia.copyast` | `:copyast` | executable | a copy of a quoted expression |
| `julia.gc_preserve_begin` | `:gc_preserve_begin` | executable | keeps objects alive until the matching end, which takes its result |
| `julia.gc_preserve_end` | `:gc_preserve_end` | executable | ends it, taking the begin's result |
| `julia.new_opaque_closure` | `:new_opaque_closure` | executable | an opaque closure |
| `julia.assign` | `:(=)` | executable | Julia 1.11's assignment to a global: the binding, the value |
| `julia.static_parameter` | `:static_parameter` | data | the method's static parameter of that index |
| `julia.boundscheck` | `:boundscheck` | data | whether bounds checks are on here |
| `julia.the_exception` | `:the_exception` | data | (above) |
| `julia.latestworld` | `:latestworld` | data | the world advances: later binding reads see new definitions |
| `julia.meta`, `julia.inbounds`, `julia.inline`, `julia.noinline`, `julia.loopinfo`, `julia.code_coverage_effect`, `julia.aliasscope`, `julia.popaliasscope` | the same names | data | annotations for Julia's code generator, with no value of their own |

An executable argument is an operand in any of the five forms (an `SSAValue` or `Argument`
becomes a value, a `GlobalRef` a binding read, anything else a literal); a data argument is
always a literal. All of them have the variadic role `args...` and one result. A head
without a kind is an `ImportError` at import, naming the statement. An emitter written for
`IRCode` takes these through `statement` (see [Reading the IR](emitters.md#operands)).

### Exception handling in `:cfg` form: `julia.enter`, `julia.leave`, `julia.upsilon`, `julia.phic`

| Kind | Operands | Results | Meaning |
|---|---|---|---|
| `julia.enter` | `scope...` | one | a terminator: installs a handler and branches to its first edge's block; its optional second edge is the handler block. Its result is the state it saved, a value that `leave` takes; `pop_exception` names the `enter` itself by token |
| `julia.leave` | `args...` | one | removes the handlers of the `enter`s whose results it takes |
| `julia.upsilon` | `value...` | one | writes the value (or none) a `phic` reads |
| `julia.phic` | `upsilons...`, tokens | one | reads, in the handler, what the upsilons it names wrote |

These exist only in `:cfg` form: the structured lifts turn them into `core.try`, `break`s
to the try, and cells.

## An example

A function with a `try`, lifted to `:exits` (printed on Julia 1.13, abridged):

```julia
@noinline mightthrow(x) = x < 0 ? error("negative") : x

function g(x::Int)
    v = x
    try
        v = 3x
        mightthrow(x)
        v = 5x
    catch
        return v + 1
    end
    return v
end

ir = only(R.code_structured(g, (Int,); profile = :exits))[1]
```

```text
IR ^1(%1::typeof(g), %2::Int64) {
  %16 = core.cell :: RegionIR.Cell{Int64}
  %3 = julia.value nothing :: Nothing
  core.cell_set %16, %2
  #26: %18 = core.try :: Int64 {
    ^8:
      %6 = julia.call Base.mul_int, 3, %2 :: Int64
      core.cell_set %16, %6
      %8 = julia.invoke Main.mightthrow, %2 :: Any
      %9 = julia.call Base.mul_int, 5, %2 :: Int64
      core.cell_set %16, %9
      core.yield %9
  } {
    ^9:
      %13 = core.cell_get %16 :: Int64
      %14 = julia.call Base.add_int, %13, 1 :: Int64
      %15 = julia.pop_exception token(#26) :: Nothing
      core.return %14
  }
  %12 = julia.value nothing :: Nothing
  core.return %18
}
```

The value `v` crosses into the handler through the cell `%16`; the body's last value
reaches the code after the try as its result `%18`:

```julia
trys = R.Op[]
R.walk(op -> R.kind(ir, op) == k"core.try" && push!(trys, op), ir)
t = only(trys)
@assert length(R.regions(ir, t)) == 2          # a body and a handler
handler = R.region(ir, t, :handler)

pop = only(op for op in R.ops(ir, handler) if R.kind(ir, op) == k"julia.pop_exception")
@assert R.operand(ir, pop, :handler).op == t   # the token names the try

cget = only(op for op in R.ops(ir, handler) if R.kind(ir, op) == k"core.cell_get")
cell = R.operand(ir, cget, :cell)
@assert R.cell_content(ir, cell) == Int
@assert R.kind(ir, R.defining_op(ir, cell)) == k"core.cell"

body_yield = R.terminator(ir, R.region(ir, t, :body))
@assert R.kind(ir, body_yield) == k"core.yield"
@assert length(R.operands(ir, body_yield, :values)) == length(R.results(ir, t))
```
