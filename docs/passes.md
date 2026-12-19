# Writing a pass

A pass must preserve the program's behavior and leave accurate facts for
the next pass. This guide assumes you can [read the IR](emitters.md).
The [worked example](#specialize-and-run-a-function) specializes a function,
rewrites arithmetic, folds branches and checks the result against Julia.

```julia
import RegionIR as R
using RegionIR: @k_str
```

## The editing model

Edits take effect immediately. Each primitive maintains operation order,
definitions, edges and the use index if present. It checks local preconditions
before applying the edit.

- Handles must be live and positions in bounds.
- Operands, results, regions and attributes must match the kind's schema.
- An explicit edge must supply one argument per target slot and stay within
  the target's owner, except at function exit.
- Erasure must leave no outside reference to a deleted value or operation,
  including references by token.
- A move cannot put an operation inside itself. A region's single terminator
  must stay last.

A failed precondition leaves the program unchanged, though the IR may
retain an interned literal or reserve an ID. Builders can construct incomplete
regions and defer checks on edge destinations and arity to verification.

### Verify at pass boundaries

Call `verify(ir; profile)` after a pass. It checks structure, visibility,
transfer arity, kind and layer rules, and the requested profile. The Julia
layer checks, for instance, that branch conditions are Boolean.
The pass must still justify each transformation and keep types, flags and
inference facts accurate.

Create the IR under `DEBUG => true` to verify after each edit during
development. This check omits profile rules and leaves a failed edit in
place for inspection. Use `batch!(f, ir)` when intermediate states are
invalid. It defers debug verification until `f` returns. If `f` throws,
the edits remain and the final check does not run.

```julia
using Base.ScopedValues: with

function axpy(a::Int, x::Int, n::Int)
    s = 0
    for i in 1:n
        s += a * i + x * 1
    end
    return s
end

ir = with(R.DEBUG => true) do
    code, _ = only(Base.code_ircode(axpy, (Int, Int, Int)))
    R.structurize(code; profile = :single_exit)
end
```

## Choosing an edit

Choose an edit based on which facts remain true. Editing never reruns inference.

### Substitute an equivalent operand

Use `setoperand!(ir, use, x)` for one occurrence or
`replace_uses!(ir, v => x, ...)` for all uses. Users retain their flags
and lattice elements. A call loses its call information when its operands
change.

For example, substituting a proven constant is safe. Changing `x ÷ 2` to
`x ÷ y` this way can leave a stale guarantee that the division cannot
throw. Dead code elimination could then suppress a divide-by-zero error.

### Replace an operation

`replace!(ir, op, kind, operands...)` preserves the operation's identity,
position, source location and regions. With the same result count it also
keeps result identities and, unless you pass `types`, their types. It
discards old inference facts and call information. Supply new flags and
attributes as needed. A token reference prevents replacement.

To forward results and erase the old operation in one edit, use
`replace!(ir, op => values)`. Here `x * 1` can be replaced by `x`.

```julia
function callee_is(ir, op, f)
    c = R.callee(ir, op)
    return c !== nothing && something(c) === f
end

muls = R.Op[]
R.walk(ir) do op
    callee_is(ir, op, Base.mul_int) && push!(muls, op)
end
xone = only(op for op in muls if R.operands(ir, op, :args)[2] == R.Literal(1))
x = R.operands(ir, xone, :args)[1]
R.replace!(ir, xone => (x,))
@assert !R.isalive(ir, xone)
```

### Redefine a value that keeps its identity

A loop counter can start at a different bound. A block argument can
receive new inputs. In both cases use `redefined!(ir, v)` to invalidate
facts derived from the old definition, including Julia's lattice element
and phi flags. Queries such as `known_constant` then rely on the stored
type.

`settype!(ir, v, T)` changes the type and drops only facts that no longer
fit. It can leave a stale constant if the new value has the same type.
After any change in meaning, repair affected users before another query,
pass or export relies on them.

### Change layout or control flow

| Edit | Effect |
|---|---|
| `insert!(ir, pos, kind, operands...; types)` | Insert at `before(op)`, `after(op)`, `at_start(r)` or `at_end(r)` and return the new operation. |
| `erase!(ir, op)` | Remove an unused operation and its contents. |
| `move!(ir, op, pos)` | Relocate an operation. |
| `move_body!(ir, r, pos)` | Move everything except the region's terminator. |
| `clone!(b, src, op_or_region; map)` | Copy an operation, or a region's whole body, to the builder's position. |
| `redirect!(ir, edge, target, args)` | Change an explicit edge's destination and inputs. |
| `setattributes!` | Update attributes on an operation. |

### Copy code

`clone!` copies an operation with its regions, or every operation of a region
to the end of an unterminated one, to unroll or version a loop or to splice in code from another
IR. It returns a table from each copied operation to its copy, and records each
copied value in `map`. Before the call, `map` can substitute an operand for a
value defined outside the copy. Within one IR, other outside references stay as
they are. Copying from another IR needs a substitution for every outside value
and refuses an edge or token that leaves the copy.

A substitution must keep what the copied code assumes. In Julia IR, its
lattice element must be at least as precise as the value it replaces, since the
copied facts and flags still describe the original. Between IRs, the Julia
layer also requires the destination's worlds to lie within the source's. Other
layers allow copies between their IRs by defining
[`check_clone`](dialects.md#rules-for-a-layer). To copy a whole Julia function
and use its return value, see [`inline!`](julia.md#inline-a-julia-function).

### Change a signature

Adding a region argument or operation result changes every transfer into
the target. `add_input!(ir, target, T; value = source -> x)` asks for an
operand for each source, either an `Edge` or the owning `Op`. The function's
own argument list is fixed. Owners need a `grow_entry` callback to extend
entry operands.

A single `yield` can feed several targets. Adding an operand changes them
all, so update the other signatures in the same batch. For SCF loops use
`add_carry!` or `add_payload!` to update related slots together. To remove
a dead cycle through a loop, pass the operations and slots to
`erase!(ir, ops; inputs)`.

### Carry state through a loop

`add_loop_state!` handles `core.loop`, `scf.for` and `scf.while`. cuTile uses
it to thread memory ordering tokens through loops. Here we count iterations.

```julia
fors = R.Op[]
R.walk(op -> R.kind(ir, op) == k"scf.for" && push!(fors, op), ir)
fo = only(fors)

count, = R.add_loop_state!(ir, fo, Int, [R.Literal(0)]) do regions, args
    body, = regions
    c = only(args[1])                         # count at the start of the iteration
    inc = R.insert!(ir, R.at_start(body), k"julia.call", R.Literal(Base.add_int), c, R.Literal(1);
                    types = (Int,))
    term -> (R.result(ir, inc),)              # count after the body
end
@assert R.type(ir, count) == Int
R.verify(ir; profile = :single_exit)
```

The callback receives the new state values in each region. It can insert
operations but must preserve the loop, its regions and the new slots.
It returns a read-only function `state(term)` that supplies the state at
each continuation or completion. If either callback throws, the new slots
remain with placeholder inputs.

## Iterating while editing

`ops` and `walk` allow erasing the current operation. In that case `walk`
skips its nested regions. Both iterators remember the next operation.
Do not move or erase it or an enclosing operation. They may skip insertions
immediately after the current operation. For more extensive edits, collect
handles first and check `isalive` before each edit.

## Effects

`effects(ir, op)` describes one operation.

| Field | What a pass may assume |
|---|---|
| `removable` | An unused evaluation can be discarded where it stands. |
| `speculatable` | The operation can also run on a path that previously skipped it, with the same result. |
| `repeatable` | With the same operands and memory the operation gives the same result without side effects. It may throw. |
| `memory` | `:none`, `:read`, `:write` or `:ordered`. Operands encode ordering among `:ordered` operations of the same dialect. |

Use `removable(ir, op)` before erasing an operation. For a region owner,
the contents must also be removable and control must stay within the
owner or complete it. A `return`, `unreachable` or exit to an outer
construct prevents removal. Owners are never speculatable.
`interferes(ir, a, b)` checks for possible memory conflicts when reordering.

A terminator's summary covers operand evaluation separately from control
flow. For example, returning an SSA value adds no side effect, but
`removable(ir, op)` always returns false for a terminator.

### Imported facts and speculation

The Julia layer determines the effects of `julia.call` and `julia.invoke`
only in an IR with `JuliaInfo`, such as one imported from Julia. Without it,
their effects are unknown whatever their flags say, so passes do not remove,
merge or hoist them, or merge an owner that contains one.

On imported Julia statements the layer uses inference flags to establish
that an operation is effect-free, cannot throw and terminates. Julia 1.11
does not record termination and omits that check. A result typed `Union{}`
prevents removal. Consistent, effect-free calls are repeatable. A call that
is both removable and repeatable is also treated as independent of memory,
apart from evaluating its operands.

Flags alone cannot justify moving an operation onto a new path. For example,
a dominating zero check may be the only reason a division cannot throw.
The Julia layer proves the following calls safe to speculate from their
kind and operands.

- `===` and `Core.ifelse` with a Boolean condition.
- Integer intrinsics on a common primitive type, including `add_int`,
  `sub_int`, `mul_int`, `and_int`, `or_int`, `xor_int`, `neg_int`, `not_int`,
  `eq_int`, `ne_int`, `slt_int`, `sle_int`, `ult_int` and `ule_int`.
- `shl_int`, `lshr_int` and `ashr_int` on a fixed-width integer with a
  shift count no wider than that integer. Through Julia 1.13, wider counts
  can give different results in the runtime and compiled code.
- Fixed-width integer conversions to a constant type of the appropriate
  width. `sext_int` and `zext_int` widen, `trunc_int` narrows and `bitcast`
  preserves width.

With the right arity and no operand evaluated in place, these calls are
also repeatable, touch no memory and are removable unless typed `Union{}`.
Even a newly inserted call can qualify without flags.

```julia
inc = only(op for op in R.ops(ir, R.region(ir, fo, :body))
           if callee_is(ir, op, Base.add_int) && R.flags(ir, op) == 0)
@assert R.effects(ir, inc) == (removable = true, speculatable = true, repeatable = true,
                               memory = :none)
```

Reading a bits field of an immutable object can also be speculatable.
So can a `julia.value` holding literal data or a stable binding. The latter
is repeatable too. Removal still depends on flags.

When you build a call yourself in an IR with `JuliaInfo`, pass only the
inference flags you can justify, through `flags` on `add!` or `value!`.
With `Core.Compiler.IR_FLAGS_REMOVABLE`, `dce!` can drop the call when it
is unused. Adding `Core.Compiler.IR_FLAG_CONSISTENT` also lets `cse!` merge
it, unless an operand is evaluated in place. No flags let `licm!` hoist a
call: that needs one of the proofs above. If your dialect defines what the
operation does, register a kind of your own with an
[effect summary](dialects.md#registering-a-kind) instead.

### Operands evaluated in place

Before dropping, moving or duplicating an operand, check `evaluated(ir, x)`.
For a substitution, check both the old and new operands.

- A binding read may change, warn or fail. It prevents speculation and
  changes `:none` to `:read` or `:ordered` to `:write`.
- An unquoted expression evaluated at the use counts as a write and
  prevents repetition.
- Either case prevents removal for a kind with a fixed effect summary.
  A summary function must account for operand evaluation itself.

A [stable, silent binding](julia.md#bindings-and-worlds) adds no effects.
For example, using `Base.add_int` as the callee can preserve speculation.
A constant reference to a mutable object says nothing about reads of its
contents. Even when `known_constant` resolves a deprecated name, replacing
its read with a literal could suppress a warning.

## Absent inputs

`Absent()` means one path supplies no definition for a slot. Julia tracks
definedness separately. `@isdefined` and checks for `UndefVarError` read that
separate value, which may have its own cell in a handler. Forwarding an
undefined value through another transfer does not observe it.

In IR lifted from Julia, preserve those checks and all defined inputs.
You may fill an absent input with an available, correctly typed value if
supplying it evaluates nothing. The representation must be valid, including
for boxed values. Use an object or the target's null representation.

A slot with one defined input can be replaced by that input if it is visible
at every use and its type and inference facts imply everything users rely
on. This relies on Julia's guarantee that no operation observes the value
on an undefined path. A custom IR that tests the slot itself for definedness
needs its own rule.

The Julia layer permits absence only in transfer inputs, such as edge
arguments, yields and loop initializers. The owner of an applied region uses
what its `yield` returns, so those operands must be defined. A call argument or return value
cannot be absent. On the handler edge of `julia.enter` **all** inputs must
remain absent. Use `julia.upsilon` and `julia.phic` to reach the handler.

## Naming a function or a global

`GlobalRef(Base, :add_int)` reads a binding when the operation runs.
`Literal(Base.add_int)` embeds the object itself. IR editing primitives
require explicit operands. The rewrite driver wraps other objects in
`Literal` automatically.

Julia restricts which bindings may appear directly in value positions,
including callees and branch arguments. The exact positions depend on the
operation and Julia version.

| Julia | Bindings accepted in value positions |
|---|---|
| 1.11 | Constants |
| 1.12–1.13 | Bindings in `Core` or `Base`, or constants throughout the IR's valid worlds |
| 1.14 and later | Constants in `Core` or `Core.Intrinsics` since world 1, or constants in a top module such as `Base` |

See `Core.Compiler.IRCode(::RegionIR.IR)` for details. `verify` identifies
the offending operation and role. Embed the object when safe, or insert a
`julia.value` at the intended read and use its result. Export leaves this
repair to the pass.

## Built-in passes

The built-in optimizations work across dialects with suitable effect
summaries. Each reports how much it changed.

- **`dce!`** removes dead operations, nested contents and unused slots with
  their supplying operands. A single erasure can remove a whole dead cycle.
  Surviving [custom owners](dialects.md#kinds-that-own-regions) keep their slots.
- **`cse!`** reuses an earlier visible computation when kind, operands,
  attributes, flags and result types agree by `===`. The operation must be
  removable, repeatable and free of memory effects. A region owner can
  also be reused if everything in it qualifies, control stays inside it,
  and its regions are `isequivalent` to the earlier owner's. This covers
  `core.if`, `core.block` and `scf.for`, but not loops that may not
  terminate or `core.try`.
- **`licm!`** processes inner loops first. It hoists repeatable,
  speculatable operations whose inputs are available before the loop and
  whose reads cannot conflict with writes in the loop.

## The rewriter

`rewrite!(ir, rules; result_type, constant, context)` starts with operations
in program order, queues changed operations and repeats until a full round
makes no change. It also erases unused removable operations as it encounters
them. The return value counts successful rewrites. The driver throws after
more than `100_000 + 100 * nops` rewrites, using the initial operation count.
It leaves completed edits in place.

A pattern establishes shape. The rule must preserve both the result and
operand evaluation. For example, dropping a multiplication by one must
not also drop an observable binding read.

### Match an operation

Write `@rewrite lhs => rhs` or `@rewrite(lhs => rhs, guard)`.
Start the pattern with a function or kind. Match Julia calls by function.
Only single-result operations without regions can match. Terminators
are excluded.

| Pattern | Matches |
|---|---|
| `f(p...)` | `julia.call` or `julia.invoke` of `f` by identity, with matching arguments |
| `k"d.n"(p...)` | Operation of that kind with matching operands |
| `~x` | Any operand. Repeated names require the same operand. |
| `~x::T` | Value with type within `T`, or literal whose stored object is a `T` |
| `~x...` | Remaining operands as a vector. Must come last. |
| `one_use(p)` | A value matching `p` with exactly one use at match time |
| `$(v)` | A literal equal by `isequal` or a value resolved by `constant(driver, value)` |

### Build the replacement

| Template | Result |
|---|---|
| `f(t...)` | Call to the literal function `f` |
| `k"d.n"(t...)` | Operation of that kind |
| `~x`, `~x...` | Bound operand or operands |
| `$(v)` | The operand `v`, or `Literal(v)` for any other object |

A single `~x` at the root forwards the result to `x`. A call or kind
template replaces the root in place, retaining its result and type.
Declarative rules decline if a token names the matched operation.

Nested templates insert operations before the root. The required callback
`result_type(driver, h, operands, root)` supplies each nested result type.
Here `h` is the function or kind and `root` is the matched result. If no
template nests an operation the driver never calls this function.

### Use a guard or callback

`guard(match, driver)` must return true for the rule to fire.
`match.bindings` maps pattern names to operands. `match.ops` lists matched
operations, root first. Read the IR and optional context from `driver.ir`
and `driver.context`.

For custom edits use `@rewriter lhs => f`. Return false from
`f(driver, op, match)` to decline. Edit through the driver's `insert!`,
`replace!`, `replace_uses!` and `erase!` methods so it can revisit affected
operations. This rule replaces multiplication by a positive power of two
with a shift.

```julia
# Require a literal so the rewrite cannot discard a binding read.
power_of_two(c) = c isa R.Literal && c.value isa Int && c.value > 0 && ispow2(c.value)

function shift!(d, op, m)
    c, x = m.bindings[:c], m.bindings[:x]
    power_of_two(c) && x isa R.Value || return false
    R.replace!(d, op, Base.shl_int, x, trailing_zeros(c.value))
    return true
end

rules = R.RewriteRule[
    R.@rewrite(Base.add_int(~x, $(0)) => ~x)
    R.@rewriter(Base.mul_int(~c, ~x) => shift!)
    R.@rewriter(Base.mul_int(~x, ~c) => shift!)
]
```

## Specialize and run a function

Assume every caller passes `double = true`. Substitute that value, apply the
arithmetic rules, fold constant branches and run the built-in passes.
The exported function should match `scale(x, n, true)` regardless of its
third argument.

```julia
function scale(x::Int, n::Int, double::Bool)
    s = 0
    for i in 1:n
        t = 8i + (x + 1) * (x + 1)
        s += double ? 2t : t
    end
    return s
end

ir = with(R.DEBUG => true) do
    code, _ = only(Base.code_ircode(scale, (Int, Int, Bool)))
    R.structurize(code; profile = :single_exit)
end

double = R.arguments(ir, R.ROOT)[4]
R.replace_uses!(ir, double => R.Literal(true))

result_type(d, h, args, root) = R.type(d.ir, root)
@assert R.rewrite!(ir, rules; result_type) >= 2      # `8i` and `2t`
```

Fold a constant `if` only when the chosen arm yields values that can be
forwarded safely. A nested `break` to the `if` would bypass the yield, so
check every incoming transfer. For `:exits`, [`form_ifelse!`](julia.md#reshape-the-result)
can turn guards into branches that this pass can fold.

```julia
function fold_ifs!(ir)
    ifs = R.Op[]
    R.walk(op -> R.kind(ir, op) == k"core.if" && push!(ifs, op), ir)
    n = 0
    for op in ifs
        R.isalive(ir, op) || continue
        cond = R.operand(ir, op, :cond)
        c = R.known_constant(ir, cond)
        # Keep the branch if folding it would discard a read.
        (c === nothing || R.evaluated(ir, cond)) && continue
        arm = R.region(ir, op, something(c) ? :then : :else)
        y = R.terminator(ir, arm)
        R.kind(ir, y) == k"core.yield" && R.effects(ir, y).removable || continue
        ends = [R.terminator(ir, r) for r in R.regions(ir, op)]
        all(tr -> R.source_op(tr) in ends, R.incoming(ir, R.completion(op))) || continue
        values = collect(R.operands(ir, y, :values))
        any(v -> v isa R.Absent, values) && continue
        R.batch!(ir) do
            R.move_body!(ir, arm, R.before(op))
            R.replace!(ir, op => values)
        end
        n += 1
    end
    return n
end
@assert fold_ifs!(ir) >= 1

R.dce!(ir)
@assert R.cse!(ir) >= 1                  # the second `x + 1`
@assert R.licm!(ir) >= 1                 # hoist the sum and product
R.verify(ir; profile = :single_exit)

R.expand_loops!(ir)
out = Core.Compiler.IRCode(ir)
out.argtypes[1] = Tuple{}
g = Core.OpaqueClosure(out)
for x in -3:3, n in (-1, 0, 1, 7)
    @assert g(x, n, false) == scale(x, n, true)
end
```

## Trying a pass on Base

For a repeatable sample, choose functions and concrete argument types.
This example runs `dce!` and checks the exported IR without executing it.

```julia
for f in (+, -, *, min, max, div, rem, gcd), T in (Int16, Int32, Int64, UInt32)
    for (sample, _) in R.code_structured(f, (T, T); profile = :exits)
        R.dce!(sample)
        R.verify(sample; profile = :exits)
        Core.Compiler.verify_ir(Core.Compiler.IRCode(sample))
    end
end
```

To test behavior, choose valid inputs for each function and compare both
the return value and any exception with the original.
