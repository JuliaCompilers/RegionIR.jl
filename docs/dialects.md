# Adding a dialect

A dialect groups related operations. Register each operation kind once,
then use the same builders, queries and passes as for built-in operations.
For example, a backend can replace Julia calls with tile operations and
describe when the optimizer may move or eliminate them.

```julia
import RegionIR as R
using RegionIR: @k_str
```

## Registering a kind

This dialect has two operations. `demo.clamp` limits an integer to a range.
`demo.print` produces observable output and must survive dead code elimination.

```julia
const TOTAL = (; removable = true, speculatable = true, repeatable = true, memory = :none)

# The schema alone cannot check that lo <= hi.
function check_clamp(ir::R.IR, op::R.Op)
    lo, hi = R.operand(ir, op, :lo), R.operand(ir, op, :hi)
    lo isa R.Literal && lo.value isa Int || return String[]
    hi isa R.Literal && hi.value isa Int || return String[]
    lo.value > hi.value || return String[]
    return ["the range $(lo.value):$(hi.value) is empty"]
end

R.register_kind!(:demo, :clamp; operands = [:value, :lo, :hi], results = 1,
                 summary = TOTAL, check = check_clamp)
R.register_kind!(:demo, :print; operands = [Symbol("args...")])
```

`register_kind!` defines the operation's schema and behavior.

| Keyword | Meaning |
|---|---|
| `operands` | Ordered list of names or `OperandRole`s. Only the last role may be variadic. Use a name ending in `...` or set `variadic = true`. Set `token = true` for operation references. |
| `results` | Number of results. Use `-1` if each instance sets its own count. |
| `attributes` | Names and types, such as `[:factor => Int]`. Read them with `attributes(ir, op)`. |
| `regions` | A count, `-1` for a variable count, or names such as `[:then, :else]`. Use `min_regions` to make trailing regions optional. |
| `owner` | The [control-flow description](#kinds-that-own-regions) for a kind with regions. |
| `summary` | A named tuple describing [effects](passes.md#effects), or a function of `(ir, op)` returning one. The default prevents removal, merging and motion. |
| `check` | A function of `(ir, op)` returning a collection of error messages. Return an empty collection on success. |

A fixed summary describes the operation on already evaluated operands.
`effects` adds the cost of evaluating them, including any binding reads.
A summary function must account for **both** the operation and its operands.

`verify` calls `check` after checking the operation's schema, operand
definitions, visibility and edges. Its nested regions and other operations
may still be malformed. Validate any assumptions about them before use.

In a package, call `register_kind!` from `__init__`. Registration during
precompilation does not persist. Repeating an identical registration is
safe. You can store `k"demo.clamp"` as a constant before registration
because the name determines its ID. Until registration, diagnostics can
only display the numeric ID.

### Build and optimize an example

Pass the argument types to `IR` and use a `Builder` to insert operations.
`add!` returns the operation. For a single result, `value!` returns the
value directly. Use `if!` and `loop!` with do-blocks to build control flow.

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
@assert R.dce!(ir).ops == 1          # Remove the unused clamp and keep demo.print.
@assert R.cse!(ir) == 1              # Merge the two identical clamps.
```

After `dce!` and `cse!`, both arguments to `demo.print` refer to one result.

```text
IR ^1(%1::Nothing, %2::Int64) {
  %3 = demo.clamp %2, 0, 10 :: Int64
  demo.print %3, %3
  core.return %3
}
```

The schema requires two bounds. The custom check also catches an empty
literal range.

```julia
ret = R.terminator(ir, R.ROOT)
bad = R.insert!(ir, R.before(ret), k"demo.clamp", x, R.Literal(5), R.Literal(1);
                types = (Int,))
@assert [i.message for i in R.verify(ir; throw = false)] == ["the range 5:1 is empty"]
R.erase!(ir, bad)
```

## Rules for a layer

Use a kind's `check` for local constraints. Use a layer for rules that
relate operations or interpret types. For example, the Julia layer
checks the types of loop counters and bounds, the placement of
`pop_exception` and the validity of binding operands.

When a backend converts values to its own types, call `setlayer!(ir, rules)`.
Define `layer_problems(rules, ir)` to return pairs of the offending operation
and a message. The verifier then applies the backend's type rules. Imported
Julia facts remain available, but `Core.Compiler.IRCode(ir)` and
`expand_loops!` require Julia semantics and reject the converted IR.

The example below starts with IR built from scratch. It checks each value's
stored type and each literal's contents. It rejects absent inputs and global
bindings. Resolving a binding requires [imported Julia IR](julia.md#bindings-and-worlds).

```julia
struct DemoTypes end

# A clamp takes Int values or Int literals and produces an Int.
function R.layer_problems(::DemoTypes, ir::R.IR)
    problems = Pair{R.Op, String}[]
    R.walk(ir) do op
        R.kind(ir, op) == k"demo.clamp" || return
        isint(o) = o isa R.Value ? R.type(ir, o) === Int : o isa R.Literal && o.value isa Int
        if R.type(ir, R.result(ir, op)) !== Int || !all(isint, R.operands(ir, op))
            push!(problems, op => "a clamp needs Int values or literals and an Int result")
        end
    end
    return problems
end

R.setlayer!(ir, DemoTypes())
for lo in (R.Literal(0.0), R.Literal(nothing), GlobalRef(Base, :pi), R.Absent())
    op = R.insert!(ir, R.before(ret), k"demo.clamp", x, lo, R.Literal(1);
                   types = (Int,))
    issue = only(R.verify(ir; throw = false))
    @assert issue.op == op && startswith(issue.message, "a clamp needs Int")
    R.erase!(ir, op)
end
R.verify(ir)
```

`clone!` refuses to copy between IRs with a layer unless the layer accepts it.
Define `check_clone(dst_layer, src_layer, dst, src, ops, map)` to throw an
`ArgumentError` for copies that would break the layer's rules. It runs before
anything is written. The copies keep the kinds, types, attributes and flags of
the originals, so the types that `DemoTypes` checks stay valid as long as each
value in `map` has the type of the value it replaces. A kind's own `check`, such
as a clamp's range, still applies when you verify the result.

```julia
function R.check_clone(::DemoTypes, ::DemoTypes, dst, src, ops, map)
    for (v, x) in map
        T = x isa R.Value ? R.type(dst, x) : x isa R.Literal ? typeof(x.value) : Any
        T === R.type(src, v) ||
            throw(ArgumentError("cannot substitute a $T for a $(R.type(src, v))"))
    end
end

copy_into(dst) = R.clone!(R.Builder(dst), ir, R.ROOT;
    map = Dict{R.Value, Any}(zip(R.arguments(ir, R.ROOT), R.arguments(dst, R.ROOT))))

copied = R.setlayer!(R.IR((Nothing, Int)), DemoTypes())
copy_into(copied)
R.verify(copied)
floats = R.setlayer!(R.IR((Nothing, Float64)), DemoTypes())
@assert try copy_into(floats); false catch err; err isa ArgumentError end
```

The Julia layer stays in place when `setlayer!` installs rules on imported
code, and it refuses copies between IRs if either was converted.

## Kinds that own regions

A terminator alone cannot tell an analysis whether a loop can skip its
body or how the first iteration gets its arguments. Describe those paths
with `RegionOwner`. The verifier, `transfers`, `dce!`, `licm!` and
`add_input!` use this description. Emitters and analyses normally read
[transfers and bindings](emitters.md#control) instead of calling the
callbacks directly.

| Callback | Return value |
|---|---|
| `entry_successors(ir, op)` | Possible targets on reaching `op` |
| `entry_operands(ir, op, target)` | Indices of forwarded operands in target slot order |
| `region_successors(ir, op, r)` | Possible targets of a `yield` from `r` |
| `produced(ir, op, target)` | Slots supplied directly by `op`, such as a loop counter |
| `reentry(ir, op)` | Regions that a `continue` can re-enter |
| `applied(ir, op)` | Regions the owner applies as functions, such as a body run per element |
| `grow_entry(ir, op, target, x)` | The new operand list for `op` after adding input `x` to `target` |

Only `entry_successors` is required. The other queries default to empty
collections. Return a tuple or range when convenient. Without `grow_entry`,
`add_input!` cannot extend the owner's entry operands.

An owner's summary covers only what the owner does itself; its regions
account for their own operations. Mark an owner `repeatable` if its control
decisions, the values it passes into its regions and its results depend
only on its operands and on what its regions compute. `cse!` then merges two
[equivalent](passes.md#built-in-passes) owners whose contents are all
removable, repeatable and free of memory effects. Leave it unset for an
owner that allocates a fresh result or reads hidden state, even if its body
is pure. A pure owner summary does not vouch for its contents. A
`julia.call` or `julia.invoke` in a region must qualify by itself under the
[Julia effect rules](passes.md#imported-facts-and-speculation), so in an IR
without `JuliaInfo` it always keeps the owner from being merged.

End a region with `core.yield` for normal completion. Use `core.break`,
`core.continue` or `core.return` for an early exit. The public API keeps
terminators in the built-in dialects so a pass can identify every possible
early exit.

### A scope with one body

`demo.scope` enters its body once and returns the yielded values, like
`core.block`.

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

### A loop with a counter and a running sum

`demo.times` runs its body `n` times. If `n <= 0`, the initial values
become the results immediately. Otherwise the loop supplies the counter
and passes the initial values to the first iteration. Each `yield` feeds
either the next iteration or the results. The interface lists both
possibilities. The operation's semantics determine which path runs.

```julia
const TIMES_OWNER = R.RegionOwner(
    entry_successors = (ir, op) -> (R.entry(only(R.regions(ir, op))), R.completion(op)),
    entry_operands = (ir, op, t) -> 2:length(R.operands(ir, op)),   # `init...`
    produced = (ir, op, t) -> R.isentry(t) ? (1,) : (),            # the counter
    region_successors = (ir, op, r) -> (R.entry(r), R.completion(op)))

R.register_kind!(:demo, :times; operands = [:count, Symbol("init...")], results = -1,
                 regions = [:body], owner = TIMES_OWNER,
                 summary = (; removable = true, speculatable = false, repeatable = false,
                            memory = :none))

# Sum the integers from 0 through n - 1.
ir3 = R.IR(Any[Nothing, Int])
b = R.Builder(ir3)
n = R.arguments(ir3, R.ROOT)[2]
times = R.add!(b, k"demo.times", n, R.Literal(0); types = (Int,), regions = 1,
               region_args = ((Int, Int),))
body = R.region(ir3, times, :body)
i, acc = R.arguments(ir3, body)
bb = R.Builder(ir3, body)
R.yield!(bb, R.value!(bb, k"julia.call", R.Literal(Core.Intrinsics.add_int), acc, i;
                      type = Int))
R.return!(b, R.result(ir3, times))
R.verify(ir3)

# The loop supplies the counter on every entry. The carry comes from init
# or the previous yield. The final yield supplies the result.
into_body = R.incoming(ir3, R.entry(body))
@assert length(into_body) == 2
on_entry = only(tr for tr in into_body if R.source_op(tr) == times)
@assert [u === nothing ? nothing : R.operand(ir3, u) for (_, u) in R.bindings(ir3, on_entry)] ==
        [nothing, R.Literal(0)]
y = R.terminator(ir3, body)
@assert [R.target(ir3, e) for e in R.edges(ir3, y)] == [R.entry(body), R.completion(times)]
```

A `yield` can start the next iteration. A `continue` cannot, since
`demo.times` supplies no `reentry` callback.

### Remove an unused carry

`dce!` can erase a custom operation when its effects permit. It prunes
individual arguments and results only for built-in owners whose operands
and signatures it knows how to shrink together. For a custom owner, pass
the slot values and their supplying operands to `erase!(ir, ops; inputs)`.

```julia
# Add a second carry that only feeds itself.
ir4 = R.IR(Any[Nothing, Int])
b = R.Builder(ir4)
n = R.arguments(ir4, R.ROOT)[2]
times = R.add!(b, k"demo.times", n, R.Literal(0), R.Literal(0); types = (Int, Int),
               regions = 1, region_args = ((Int, Int, Int),))
body = R.region(ir4, times, :body)
i, acc, dead = R.arguments(ir4, body)
bb = R.Builder(ir4, body)
R.yield!(bb, R.value!(bb, k"julia.call", R.Literal(Core.Intrinsics.add_int), acc, i;
                      type = Int), dead)
R.return!(b, R.results(ir4, times)[1])
R.verify(ir4)

@assert R.dce!(ir4).slots == 0
R.erase!(ir4, R.Op[]; inputs = [dead, R.results(ir4, times)[2]])
R.verify(ir4)
@assert length(R.arguments(ir4, body)) == 2 && length(R.operands(ir4, times)) == 2
```

### A body applied to each element

Some owners treat a region as a function they call, like MLIR's
`linalg.generic` or the combiner of a reduction. `demo.map` runs its body
once per element of a vector. The body receives an element and yields
one, and the map assembles its result vector from them.

The body's `yield` therefore does not complete the map: it returns the
element to the owner. List such regions in `applied`. Their `yield` has no
edges, and the owner uses its operands directly, as `return` uses its
value. The owner enters the body and completes itself, so `entry_successors`
lists both, and the map produces the body's arguments and its own results.

```julia
const MAP_OWNER = R.RegionOwner(
    entry_successors = (ir, op) -> (R.entry(only(R.regions(ir, op))), R.completion(op)),
    produced = (ir, op, t) -> 1:length(R.signature(ir, t)),
    applied = (ir, op) -> R.regions(ir, op))

# The body takes and yields one element of the vector.
function check_map(ir, op)
    body = only(R.regions(ir, op))
    y = R.terminator(ir, body)
    y !== nothing && R.kind(ir, y) == k"core.yield" &&
        length(R.operands(ir, y)) == length(R.arguments(ir, body)) == 1 ||
        return ("the body must yield one element",)
    return ()
end

R.register_kind!(:demo, :map; operands = [:x], results = 1, regions = [:body],
                 owner = MAP_OWNER, check = check_map,
                 summary = (; removable = true, speculatable = false, repeatable = true,
                            memory = :none))

ir5 = R.IR(Any[Nothing, Vector{Float64}])
b = R.Builder(ir5)
x = R.arguments(ir5, R.ROOT)[2]
squares = R.add!(b, k"demo.map", x; types = (Vector{Float64},), regions = 1,
                 region_args = ((Float64,),))
body = R.region(ir5, squares, :body)
e = only(R.arguments(ir5, body))
bb = R.Builder(ir5, body)
R.yield!(bb, R.value!(bb, k"julia.call", R.Literal(Core.Intrinsics.mul_float), e, e;
                      type = Float64))
R.return!(b, R.result(ir5, squares))
R.verify(ir5)

# The element never binds the vector. Both come from the map itself.
@assert isempty(R.edges(ir5, R.terminator(ir5, body)))
@assert [(tr.target, tr.inputs) for tr in R.transfers(ir5) if R.source_op(tr) == squares] ==
        [(R.entry(body), [nothing]), (R.completion(squares), [nothing])]
```

The verifier rejects a `break`, `continue` or `return` that leaves an
applied region, since only the owner decides when it completes. `move!`,
`redirect!` and `replace!` refuse to create one. Control flow nested in
the body can still exit within it. Passes treat the body like any nested region: `dce!` keeps what
the yield uses while the map is live, and `cse!` makes values computed
before the map available inside it. Applying a region does not make its
owner a loop, so `licm!` leaves `demo.map` alone.

For an example with two regions, see [`scf.while`](kinds.md#scfwhile).
The same condition payload can feed either the body or the loop results,
even when the two regions have different signatures.
