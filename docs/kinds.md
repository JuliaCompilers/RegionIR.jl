# Operation catalog

An operation's *kind* specifies its operands, results, regions and control
flow. The built-in dialects cover [structured control flow](#structured-control-flow-core),
[exits](#exits-core), [basic blocks](#basic-blocks-core), [loops](#loops-scf)
and [Julia statements](#julia-statements-julia). Packages can
[register more kinds](dialects.md).

| Field | How to read it |
|---|---|
| Operands | Use `operand(ir, op, :cond)` for a single operand and `operands(ir, op, :init)` for a group. Only the last role can be variadic (`...`). |
| Regions | Use `region(ir, op, :then)` for one region or `regions(ir, op)` for all of them in order. |
| Results | Use `results(ir, op)`, or `result(ir, op)` if there is exactly one. The creator chooses the count where the table says “any number”. |
| Edges | Each edge in `edges(ir, term)` targets a region entry, an operation's completion or the function exit. Its arguments supply the [target's values](emitters.md#control). |
| Where | The [profiles](julia.md#the-lifts) that produce this kind. `:cfg` is the imported graph. The two lifts produce `:exits` and `:single_exit`. |

In printed IR, `%n` denotes a value, `^n` a region and `#n` an operation
that owns regions. `#undef` marks an absent input. `token(#n)` refers to
the operation itself.

## Structured control flow (`core`)

### `core.if`

| Field | Contract |
|---|---|
| Operands | `cond` |
| Regions | `then`, `else` (both always present) |
| Results | any number |
| Where | `:exits`, `:single_exit` |

Runs `then` if `cond` is true and `else` otherwise. Neither arm takes
arguments. An arm that yields supplies the results. An arm that exits to an
outer operation, returns or ends in `unreachable` supplies none. Under
`:exits`, a nested `break` can also supply the results directly.

Julia requires a `Bool` condition. If inference cannot prove the type, the
importer inserts [`julia.check_bool`](#juliacheck_bool) before the branch.
The branch itself cannot throw.

### `core.block`

| Field | Contract |
|---|---|
| Regions | `body` |
| Results | any number |
| Where | `:exits` |

Runs `body` once, with no arguments. A final `yield` or a `break` to the
block from any depth supplies its results. The `:exits` lift uses this
operation to join paths that resume at the same point after the block.

### `core.loop`

| Field | Contract |
|---|---|
| Operands | `init...` |
| Regions | `body` |
| Results | any number |
| Where | `:exits`, `:single_exit` |

The first iteration binds the body arguments to `init`. A `continue` to the
loop supplies the next iteration's arguments. A `break` to the loop supplies
its results. The body cannot `yield`.

The argument types join the initial values with those on the backedges.
The result types depend on the exits and can differ from the argument types.

Under `:exits`, the loop region can include code that runs only on the way
out. To find the operations that can repeat, trace the natural loop back
from the `continue` edges.

### `core.try`

| Field | Contract |
|---|---|
| Operands | `scope...` (none or one) |
| Regions | `body`, `handler` (the handler is optional) |
| Results | any number |
| Where | `:exits`, `:single_exit` |

Runs `body` with an optional handler and dynamic scope. An exception in
the body transfers control to `handler` implicitly. Without a handler, the
exception propagates to the enclosing context. Either region can `yield`
the results. A `break` to the `try` can also supply them.

- **Scope.** Omitting `scope` inherits the current scope for `ScopedValue`
  lookups. Passing a literal `nothing` installs an empty scope.
- **Handler.** Check `length(regions(ir, op)) == 2` before calling
  `region(ir, op, :handler)`. The lookup throws if the handler is missing.
  Neither region takes arguments. [Cells](#corecell-corecell_set-corecell_get)
  carry values into the handler.
- **Cleanup.** Leaving the protected body removes its handler and scope.
  They are already gone when the handler runs. A transfer out of the
  handler therefore requires no further cleanup for this `try`.

For an explicit transfer, `left_trys(ir, edge)` lists the protected bodies
it leaves, innermost first. Wasm's `try_table` handles cleanup on a branch.
A C emitter using `setjmp` must evaluate the transfer operands first, then
remove each handler and scope in the order listed.

A handler usually executes `julia.pop_exception` before it exits. A rethrow
instead ends in a call followed by `unreachable`. A `break` or `continue`
from either region to an enclosing loop requires `:exits`.

### `core.cell`, `core.cell_set`, `core.cell_get`

| Field | `core.cell` | `core.cell_set` | `core.cell_get` |
|---|---|---|---|
| Operands | none | `cell`, `value...` (none or one) | `cell` |
| Results | the cell's handle | none | the value |
| Where | `:exits`, `:single_exit` | `:exits`, `:single_exit` | `:exits`, `:single_exit` |

An exception can occur between any two stores. A cell lets the handler
read the last value stored before the throw.

- `%c = core.cell` allocates a fresh unassigned cell of type `Cell{T}`.
  `cell_content(ir, c)` returns `T`.
- `core.cell_set %c, %v` stores `%v`. Omitting `%v` clears the cell.
- `core.cell_get %c` reads the cell. The result is undefined if the cell
  is unassigned.

The lift declares one cell per Julia `PhiCNode` at function entry. Each
`UpsilonNode` becomes a store and the `PhiCNode` becomes a load in the
handler. The Julia verifier allows at most one load per cell because each
exported `UpsilonNode` can feed only one `PhiCNode`.

A load can have a narrower type than `T`. A store can even write a value
outside `T` if the handler can never observe it, for example after the last
call that can throw. An emitter with storage restricted to `T` can skip the
store when the runtime value falls outside `T`. The default [effects](passes.md#effects)
keep cell operations in order and prevent elimination, merging and speculation.

## Exits (`core`)

Only `core` defines terminators that can leave an enclosing operation early.
Other dialects can define local branches and terminators whose owner
determines their targets.

### `core.yield`

| Field | Contract |
|---|---|
| Operands | `values...` |
| Edges | one per target specified by the owner |
| Where | every profile |

The owner decides where control goes and how to bind `values`.

| Owner | Destination of the yielded values |
|---|---|
| `core.if`, `core.block`, `core.try`, `core.cfg` | The owner's results |
| `scf.for` | The next iteration's carries or, after the last iteration, the results |
| `scf.while` (`after` region) | The next invocation of `before` |
| `core.loop` | `yield` is invalid here |
| A region another dialect's owner applies | The owner itself, which uses the values |

`edges(ir, y)` returns one edge per possible target. For `scf.for`, the
edges to the body and to the loop's completion share the same operands. In
an [applied region](dialects.md#a-body-applied-to-each-element) a `yield`
has no edges.

### `core.break`

| Field | Contract |
|---|---|
| Edges | one, to the completion of an enclosing operation |
| Where | `:exits`, `:single_exit` |

The edge arguments become the target operation's results. Under `:exits`,
a `break` can cross several levels to reach a `block`, `loop`, `if` or `try`.
Under `:single_exit`, a break to a loop can cross only `if` arms. A break to
a protected body's `try` can also cross nested handlers.

### `core.continue`

| Field | Contract |
|---|---|
| Edges | one, to the entry of an enclosing `core.loop`'s body |
| Where | `:exits`, `:single_exit` (nearest loop only) |

Starts another iteration with the edge arguments as the new body arguments.
Under `:single_exit`, only `if` arms may intervene.

### `core.return`

| Field | Contract |
|---|---|
| Operands | `value` |
| Edges | one, to the function exit (binding nothing) |
| Where | every profile |

Returns the operand `value`. The exit edge carries no arguments.
Under `:single_exit`, a return can cross only `if` arms and handlers.

### `core.unreachable`

| Field | Contract |
|---|---|
| Edges | none |
| Where | every profile |

Marks a point control cannot reach, such as the end of a region after a
nonreturning call or an infinite loop. It also ends the root region in
`:cfg` form.

The `:single_exit` lift can emit `unreachable` after an `if` when both
arms exit, for example if one breaks and the other continues. Even a
syntactic `yield` in an arm can be unreachable after a nested `if`. If
neither arm can complete the `if`, Julia export emits no code for the
trailing `unreachable`. Emitters whose targets allow the region to end
there can do the same.

## Basic blocks (`core`)

### `core.cfg`

| Field | Contract |
|---|---|
| Operands | `init...` |
| Regions | one per basic block |
| Results | any number |
| Where | `:cfg` |

Each region is a basic block. The first takes `init` as its arguments.
Branches supply the arguments of subsequent blocks. A block argument
represents a Julia phi, with one input per incoming edge. Dominance
determines visibility across blocks. A block that yields completes the `cfg`.

An imported function contains one resultless `cfg` followed by `unreachable`.
Both structured lifts replace this graph.

### `core.br`, `core.condbr`

| Field | `core.br` | `core.condbr` |
|---|---|---|
| Operands | none | `cond` |
| Edges | one, to a block of the enclosing `cfg` | two, true then false |
| Where | `:cfg` | `:cfg` |

Each edge supplies the arguments of its target block. `core.condbr` takes
the first edge if `cond` is true and the second otherwise.

## Loops (`scf`)

An `scf` loop controls its own exits. Its regions cannot return, break out
of the loop or continue it or an outer loop. Nested loops can still use
their own local exits.

By default, the `:single_exit` lift promotes a `core.loop` when it can prove
the new loop has the same behavior. Pass `promote = false` to disable
promotion. Before Julia export, use `expand_loops!` to restore `core.loop`.

### `scf.for`

| Field | Contract |
|---|---|
| Operands | `lower`, `upper`, `step`, `init...` |
| Attributes | `inclusive::Bool` |
| Regions | `body` |
| Results | one per carry |
| Where | `:single_exit` with promotion |

The first body argument is the induction variable. It starts at `lower`
and advances by `step`. The remaining arguments are *carries*, values
passed from one iteration to the next. They start at `init`. Each `yield`
supplies the next carries. The loop returns the last carries, or `init`
if the body never runs.

The step must be positive and iteration must never wrap.

- **Inclusive.** A nonempty range must reach `upper` exactly. Test
  `iv == upper` after the body and before incrementing. Otherwise an
  increment at `typemax` can wrap and restart the loop.
- **Exclusive.** The loop stops before `upper`. The increment after the
  last iteration must fit in the counter type.

Julia uses one fixed-width integer type for both bounds, the step and the
counter. Its signedness determines the comparison. The lift produces
inclusive loops. For targets with signed comparisons and exclusive bounds,
see [`exclusive_loops!`](julia.md#counted-loops).

### `scf.while`

| Field | Contract |
|---|---|
| Operands | `init...` |
| Regions | `before`, `after` |
| Results | one per payload value |
| Where | `:single_exit` with promotion |

As in MLIR, `before` runs first with `init`. Its terminator,
`scf.condition %c, %payload...`, sends the payload to `after` when `%c`
is true and to the loop results otherwise. The `after` region yields the
next arguments of `before`. The two regions can have different signatures.

### `scf.condition`

| Field | Contract |
|---|---|
| Operands | `cond`, `payload...` |
| Edges | the entry of `after`, and the completion of the loop |
| Where | the end of an `scf.while`'s `before` region |

## Julia statements (`julia`)

Each ordinary Julia statement becomes an operation with one SSA result.
The operation retains the statement's type, flags, call information and
source location. Use [`statement(ir, op)`](emitters.md#operands) to recover
the Julia form, such as an `Expr` or `PiNode`. Tokens require a naming
function. `julia.check_bool` has no statement form.

### `julia.call`, `julia.invoke`, `julia.invoke_modify`

| Field | Contract |
|---|---|
| Operands | `callee`, `args...` |
| Attributes | `target` (`MethodInstance` or `CodeInstance`) for `invoke` and `invoke_modify` |
| Results | one |

Calls `callee` with `args`. Imported calls often name a binding such as
`GlobalRef(Base, :add_int)`. If the binding resolves to the same function
throughout the IR's [world range](julia.md#bindings-and-worlds),
`callee(ir, op)` returns `Some(f)`. A pass can [name the function](passes.md#naming-a-function-or-a-global)
directly or through its binding.

### `julia.value`

| Field | Contract |
|---|---|
| Operands | `value` |
| Results | one |

Represents a literal, a global read, a copy of an SSA value or the `nothing`
Julia leaves in place of a deleted statement.

### `julia.pi`

| Field | Contract |
|---|---|
| Operands | `value` |
| Attributes | `type` |
| Results | one |

Refines `value` to `type` at this point, as Julia's `PiNode` does. The
refinement can depend on a dominating type test, so the operation is
never speculatable.

### `julia.check_bool`

| Field | Contract |
|---|---|
| Operands | `value` |
| Results | one, a `Bool` |

Returns a `Bool` unchanged and throws Julia's branch `TypeError` for any
other value. This keeps `core.if`, `core.condbr` and `scf.condition` free of
type checks. Emitters must implement the check explicitly.

[Julia export](julia.md#export) folds the check into the following branch
if the branch is its only use and shares its source location. Otherwise
the check becomes a separate branch.

### `julia.pop_exception`

| Field | Contract |
|---|---|
| Operands | `handler`, a token |
| Results | one |

Restores the exception stack to its depth when the handler was installed.
`operand(ir, op, :handler).op` identifies the `core.try`, or the
`julia.enter` in `:cfg` form. This reference is a token. Handle the kind
directly or supply a token naming function to `statement`.

### `julia.the_exception`

| Field | Contract |
|---|---|
| Results | one |

Returns the exception currently being handled.

### Other statements

Each remaining supported `Expr` head has one kind and one result.
Executable arguments map `SSAValue` and `Argument` to values, `GlobalRef`
to a binding read and everything else to a literal. Data arguments are
always literals. `julia.new` takes `type` followed by its fields in `args...`.
The other kinds take `args...` alone.

| Kind | Head | Arguments | What it is |
|---|---|---|---|
| `julia.new` | `:new` | executable | a new object of a type, from its fields |
| `julia.splatnew` | `:splatnew` | executable | the same, from a tuple of fields |
| `julia.foreigncall` | `:foreigncall` | executable (the name, types and counts are literals) | a `ccall` |
| `julia.cfunction` | `:cfunction` | executable | a C function pointer to a Julia function |
| `julia.foreignglobal` | `:foreignglobal` | executable (a name is a literal, a pointer a value) | the address of a C global (`cglobal`, from Julia 1.14) |
| `julia.isdefined` | `:isdefined` | executable | whether a binding or a value is defined |
| `julia.throw_undef_if_not` | `:throw_undef_if_not` | executable | throws `UndefVarError` for the name unless the condition holds |
| `julia.copyast` | `:copyast` | executable | a copy of a quoted expression |
| `julia.gc_preserve_begin` | `:gc_preserve_begin` | executable | keeps objects alive until the matching end, which takes its result |
| `julia.gc_preserve_end` | `:gc_preserve_end` | executable | ends the lifetime guarantee for the matching `gc_preserve_begin` |
| `julia.new_opaque_closure` | `:new_opaque_closure` | executable | an opaque closure |
| `julia.assign` | `:(=)` | executable | assigns a value to a global binding (Julia 1.11) |
| `julia.static_parameter` | `:static_parameter` | data | the method's static parameter of that index |
| `julia.boundscheck` | `:boundscheck` | data | whether bounds checks are on here |
| `julia.the_exception` | `:the_exception` | data | (above) |
| `julia.latestworld` | `:latestworld` | data | advances the world so later binding reads see new definitions |
| `julia.meta`, `julia.inbounds`, `julia.inline`, `julia.noinline`, `julia.loopinfo`, `julia.code_coverage_effect`, `julia.aliasscope`, `julia.popaliasscope` | the same names | data | annotations for Julia's code generator, with no value of their own |

An unsupported head raises `ImportError` with the offending statement.

### Exception handling in `:cfg` form

| Kind | Operands | Results | Meaning |
|---|---|---|---|
| `julia.enter` | `scope...` | one | installs a handler or scope and terminates the block. `leave` uses the saved state. `pop_exception` names the operation by token. |
| `julia.leave` | `args...` | one | removes the handlers identified by the saved states |
| `julia.upsilon` | `value...` | one | sets or clears a value for the handler |
| `julia.phic` | `upsilons...`, tokens | one | reads the last write among the named operations |

`julia.enter` takes at most one scope. Its first edge enters the protected
body and can pass block arguments. Its optional second edge names the
handler. Every argument on that edge must be `Absent()`.

To pass a value to the handler, write it with `julia.upsilon` and name
the write by token in `julia.phic`. Each write takes at most one value.
Its result cannot serve as an SSA input. Each token must name a live
write, and each write can occur only once across all lists. Reuse the
read's result or give a second read its own writes.

The structured lifts replace these operations with `core.try`, exits from
the protected body and cells.

## Following a value into a handler

This example uses `:exits` on Julia 1.13. The display context determines
whether the method instance prints as `mightthrow` or `Main.mightthrow`.
From Julia 1.14, a callee can print as a [binding partition](julia.md#bindings-and-worlds).

```julia
import RegionIR as R
using RegionIR: @k_str
```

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
      %8 = julia.invoke Main.mightthrow, %2 {target = CodeInstance for MethodInstance for Main.mightthrow(::Int64)} :: Any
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

If `mightthrow` throws, the handler reads `3x` from cell `%16` and
returns `3x + 1`. On success, the body yields `5x` as result `%18`.
The following checks trace the cell, handler token and yield.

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
