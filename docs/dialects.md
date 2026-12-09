# Adding a dialect

A consumer whose target has operations Julia's IR does not (cuTile's tile operations, a
hardware intrinsic, a runtime call with known effects) registers them as kinds of a
dialect of its own, and converts Julia's calls into them with a pass. Once registered, a
kind is read, edited, verified, printed and optimized like the package's own: traversal,
the use index, the verifier, `dce!`, `cse!` and `licm!` derive everything from its
description.

```julia
import RegionIR as R
using RegionIR: @k_str
```

## Registering a kind

`register_kind!(dialect, name; ...)` describes a kind once:

- `operands`: the roles, in order, each a `Symbol` or an `OperandRole`. A name ending in
  `...` (or `OperandRole(name; variadic = true)`) takes any number of operands and comes
  last; `OperandRole(name; token = true)` holds `Token`s rather than values.
- `results`: how many results, or `-1` for a number fixed when the operation is made.
- `attributes`: names and types (`[:factor => Int]`), read with `attributes(ir, op)`.
- `regions`: a count (`-1` for one fixed when the operation is made), or names
  (`[:then, :else]`), after which `min_regions` makes the trailing ones optional. `owner`:
  the region-owner interface (below), for a kind that owns regions.
- `summary`: what running an operation of the kind does ([Writing a
  pass](passes.md#effects)), a `NamedTuple` `(; removable, speculatable, repeatable,
  memory)`, or a function `(ir, op) -> NamedTuple` for a kind whose operations differ. A
  constant summary speaks of the operation's action on its operands, and `effects` adds
  what evaluating an operand in place does (a binding read makes it not removable, for
  one). A function answers for the whole evaluation, operands included: it must look at
  them itself. The default claims nothing: never removed, merged or moved.
- `check(ir, op)`: problems with an operation that the description cannot express, as
  strings. Only `verify` runs it, once the operation itself has passed the structural
  checks (its schema, its operands' definitions and visibility, its edges). Its regions
  may not have been checked yet, and other operations may have problems, so a check that
  looks beyond the operation's own operands guards what it reads.

A kind is named by `k"dialect.name"`, a constant computed from the name, so it can be
stored before its dialect is registered and survives precompilation; it compares and has a
description once it is registered. A package registers its dialect from its `__init__`
(what is registered while a package precompiles is not kept). Registering the same kind
again with the same description is a no-op.

Here `demo.clamp` limits a value to a range, and `demo.print` has an effect the passes
must keep:

```julia
const TOTAL = (; removable = true, speculatable = true, repeatable = true, memory = :none)

# A constant range that is empty is a mistake the schema cannot express.
function check_clamp(ir::R.IR, op::R.Op)
    lo, hi = R.operand(ir, op, :lo), R.operand(ir, op, :hi)
    lo isa R.Literal && hi isa R.Literal && lo.value > hi.value || return String[]
    return ["the range $(lo.value):$(hi.value) is empty"]
end

R.register_kind!(:demo, :clamp; operands = [:value, :lo, :hi], results = 1,
                 summary = TOTAL, check = check_clamp)
R.register_kind!(:demo, :print; operands = [Symbol("args...")])
```

An `IR` can be built directly, without Julia, from the types of its function arguments
and a `Builder`. `value!` adds an operation with one result and returns the result, `add!`
any operation, and the do-block builders (`if!`, `loop!`, `yield!`, `break!`, `continue!`,
`return!`, `unreachable!`) the `core` control flow:

```julia
ir = R.IR(Any[Nothing, Int])
b = R.Builder(ir)
x = R.arguments(ir, R.ROOT)[2]
c1 = R.value!(b, k"demo.clamp", x, R.Literal(0), R.Literal(10); type = Int)
c2 = R.value!(b, k"demo.clamp", x, R.Literal(0), R.Literal(10); type = Int)
unused = R.value!(b, k"demo.clamp", c1, R.Literal(1), R.Literal(2); type = Int)
R.add!(b, k"demo.print", c1, c2)
R.return!(b, c2)
R.verify(ir)

@assert R.operand(ir, R.defining_op(ir, c1), :hi) == R.Literal(10)
@assert R.dce!(ir).ops == 1          # `unused` goes; `demo.print` claims nothing and stays
@assert R.cse!(ir) == 1              # the second clamp is the first
```

```text
IR ^1(%1::Nothing, %2::Int64) {
  %3 = demo.clamp %2, 0, 10 :: Int64
  demo.print %3, %3
  core.return %3
}
```

The verifier reports what the kind's check finds:

```julia
ret = R.terminator(ir, R.ROOT)
bad = R.insert!(ir, R.before(ret), k"demo.clamp", x, R.Literal(5), R.Literal(1);
                types = (Int,))
@assert [i.message for i in R.verify(ir; throw = false)] == ["the range 5:1 is empty"]
R.erase!(ir, bad)
```

## Rules for a layer

A kind's check sees one operation. Rules that relate operations, or that are about types,
which the core stores without interpreting, belong to the *layer*: the rules that hold for
the type system the IR is in. Imported IR is in the Julia layer, whose rules are Julia's
(a counted loop's bounds and counter of one integer type, the placement of
`pop_exception`, the binding operands Julia's verifier accepts). A consumer that converts
the IR to its own types (cuTile's `Int32` becoming `Tile{Int32, ()}`) says so once with
`setlayer!(ir, rules)`, and adds a method of `layer_problems(rules, ir)` that returns
pairs of the operation at fault and a message. From then on `verify` checks those rules
instead of Julia's type rules, and what needs Julia's semantics (`IRCode(ir)`,
`expand_loops!`) refuses the IR; the Julia layer's queries keep answering.

```julia
struct DemoTypes end

# A clamp's bounds and result have its value's type.
function R.layer_problems(::DemoTypes, ir::R.IR)
    problems = Pair{R.Op, String}[]
    R.walk(ir) do op
        R.kind(ir, op) == k"demo.clamp" || return
        T = R.type(ir, R.result(ir, op))
        typeof_operand(o) = o isa R.Value ? R.type(ir, o) : typeof(o.value)
        all(o -> typeof_operand(o) == T, R.operands(ir, op)) ||
            push!(problems, op => "a clamp of mixed types")
    end
    return problems
end

R.setlayer!(ir, DemoTypes())
mixed = R.insert!(ir, R.before(ret), k"demo.clamp", x, R.Literal(0.0), R.Literal(1.0);
                  types = (Int,))
@assert any(i -> i.message == "a clamp of mixed types", R.verify(ir; throw = false))
R.erase!(ir, mixed)
R.verify(ir)
```

## Kinds that own regions

A kind that owns regions describes, with a `RegionOwner`, the transfers that no terminator
shows: where control goes when the operation is reached, where a `yield` of each of its
regions goes, which of its operands it forwards to a target's slots, which slots it
produces itself (a counted loop's counter), and which regions a `continue` may re-enter.
Generic code (the verifier, `transfers`, `dce!`, `licm!`, `add_input!`) reads only this
interface; a pass or an emitter does not call it. Each callback answers with a small
collection, a tuple or a range:

| Callback | Answers |
|---|---|
| `entry_successors(ir, op)` | the targets control can go to when `op` is reached |
| `entry_operands(ir, op, target)` | the indices of `op`'s operands it forwards to `target`'s slots, in order |
| `region_successors(ir, op, r)` | the targets a `yield` of region `r` goes to; empty if `r` cannot yield |
| `produced(ir, op, target)` | the slots of `target` that `op` produces itself |
| `reentry(ir, op)` | the regions a `continue` may re-enter |
| `grow_entry(ir, op, target, x)` | optional: `op`'s operands (as `operands` gives them) after adding `x` for a new slot of `target`, for `add_input!`, which an owner without it refuses |

A region of such a kind ends in `core.yield` (or in an exit to something further out).
The exits are sealed in `core`: only `core.break`, `core.continue` and `core.return` leave
a region for something other than its owner's targets, so whether a region can be left
early is answered by scanning for them, whatever the dialect. A dialect of another package
adds no terminators: the classes `register_kind!` takes for one (`terminator`, `edges`)
are not public names; `scf.condition` and `julia.enter` are this package's. Here `demo.scope` runs its body once
and completes with what it yields, as `core.block` does:

```julia
const SCOPE_OWNER = R.RegionOwner(
    entry_successors = (ir, op) -> (R.entry(only(R.regions(ir, op))),),
    region_successors = (ir, op, r) -> (R.completion(op),))

R.register_kind!(:demo, :scope; results = -1, regions = [:body], owner = SCOPE_OWNER,
                 summary = (; removable = true, speculatable = false, repeatable = false,
                            memory = :none))

ir2 = R.IR(Any[Nothing, Int])
b = R.Builder(ir2)
y = R.arguments(ir2, R.ROOT)[2]
scope = R.build!(b, k"demo.scope"; types = (Int,), regions = 1) do op
    inner = only(R.region_builders(b, op))
    R.yield!(inner, R.value!(inner, k"demo.clamp", y, R.Literal(0), R.Literal(3); type = Int))
end
R.return!(b, R.result(ir2, scope))
R.verify(ir2)

body = R.region(ir2, scope, :body)
@assert [tr.target for tr in R.transfers(ir2)] ==
        [R.entry(body), R.completion(scope), R.function_exit]
```

The `scf` dialect is built on this interface, as a dialect of another package would be:
`src/dialects/scf.jl` is the example to read for loops, including an owner whose `yield`
goes to two targets and one that produces a slot itself.
