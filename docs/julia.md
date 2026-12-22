# The Julia layer

The Julia layer translates between `Core.Compiler.IRCode` and RegionIR,
preserves inference results and interprets Julia operations. The core stores
a type for each value. The layer knows what that type means.

```julia
import RegionIR as R
using RegionIR: @k_str

kinds(ir) = (ks = R.Kind[]; R.walk(op -> push!(ks, R.kind(ir, op)), ir); ks)
```

## Import

Use `R.IR(code)` to import inferred Julia SSA, before or after optimization.
To select an optimization stage, pass `optimize_until` to `Base.code_ircode`.

The root contains a `core.cfg` operation followed by `core.unreachable`.
Each reachable basic block becomes a region of the CFG.

| Julia IR | RegionIR |
|---|---|
| Phi | Block argument. Each incoming edge supplies its input or `Absent()` if undefined. |
| Branch | `core.br` or `core.condbr`. A `julia.check_bool` checks a condition whose type may differ from `Bool`. |
| `ReturnNode` | `core.return` with a value, `core.unreachable` without one |
| Other statement | An operation in the [Julia dialect](kinds.md#julia-statements-julia) |

An `SSAValue` or `Argument` becomes a `Value`. A `GlobalRef` stays a binding
read. A `pop_exception` or `PhiCNode` refers to another operation by `Token`.
Other operands become `Literal`s with their original quoting.

Import preserves each value's widened type and inference lattice element
(`lattice`), statement flags, call information, source locations
(`source_location`) and metadata. `julia_info(ir)` gives access to `argtypes`
(function first), `sptypes` and `valid_worlds`.

To assemble a function from operations instead, such as a kernel that
calls Julia functions, start from
`R.IR(R.JuliaInfo, argtypes; world)`. The IR has Julia semantics in `world`,
so binding queries, `effects` and export work as for imported code.

Import discards unreachable blocks and the `IR_FLAG_UNUSED` hint, compacts
pending nodes and places non-phi statements after the block's phis.
For malformed or unsupported input, `ImportError` identifies the statement
and its location. Examples include an unknown expression head, a reference
to a missing block or value, a hidden SSA reference in an unquoted data field
and an exception token naming the wrong statement.

## The lifts

`R.structurize(code; profile, promote)` imports one function, builds the
requested form and verifies it. `R.code_structured(f, types; kwargs...)`
does this for each match from `Base.code_ircode` and pairs each IR with its
inferred return type. Use `profile = :cfg` to stop at the imported graph.

### Preserve exits with `:exits`

The default profile suits Wasm and C backends that can emit `goto`.
The lift places loops and labelled blocks using the dominator tree, following
Ramsey's *Beyond Relooper*. It turns branches into `yield`, `break`,
`continue` or `return`. A branch carries its phi inputs directly to the target,
even across several levels of nesting.

A `break` may complete an enclosing operation, a `continue` may re-enter an
enclosing `core.loop`, and a `return` may appear anywhere. Each kind still
imposes its own rules. For instance, an `scf` loop forbids early exits.

### Restrict exits with `:single_exit`

Use this profile for MLIR SCF, Tile IR or C without `goto`. The lift threads
values through the results of intervening operations and restricts where
control can go.

| Exit | Rule |
|---|---|
| `yield` | Follow the enclosing operation's normal control flow. |
| Loop `break` or `continue` | Target the nearest loop, directly or through `if` arms. Never cross a `try`. |
| `break` from a protected body | Complete the nearest `try`. The path may cross `if` arms and inner handlers, never a loop. |
| `return` | Return from the function body, an `if` arm or a handler, outside all loops and protected bodies. |
| `unreachable` | Also allowed in protected bodies and after operations that never complete. |

A C emitter can wrap a protected body in `do { ... } while (0)` so that a
`break` can leave it. This profile enables [loop promotion](#counted-loops)
by default. Pass `promote = false` to keep general loops.

### Compare the two forms

The search below returns from inside a loop. The default lift preserves the
early return. The single-exit lift moves the return outside the loop.

```julia
function search(v::Vector{Int}, x::Int)
    for (i, y) in enumerate(v)
        y == x && return i
    end
    return 0
end

exits = R.structurize(only(Base.code_ircode(search, (Vector{Int}, Int)))[1])
single = R.structurize(only(Base.code_ircode(search, (Vector{Int}, Int)))[1];
                       profile = :single_exit)
@assert k"core.block" in kinds(exits) && !(k"core.block" in kinds(single))
@assert !isempty(R.verify(exits; profile = :single_exit, throw = false))   # a `return` in a loop
```

Both lifts use an integer dispatch block when needed to make irreducible
control flow reducible. Both turn exception handling into `core.try` and
use cells to communicate with handlers. In `:exits` a protected body can
also pass a value to code after the `try` through the operation's results.

A `LiftError` reports why the lift failed. Its `reason` distinguishes
unsupported control flow (`:unsupported`), irreducible graphs
(`:irreducible`) and exception handling that cannot be nested (`:exceptions`).
For example, a normal path might reach a handler's `pop_exception`.
A backend that accepts a CFG can retry with `profile = :cfg`.

### Reshape the result

- `form_ifelse!(ir)` converts a guard and the code that follows it into
  an `if`/`else` when that eliminates a `break`. This can simplify branch
  folding or reduce the number of `goto` statements a C emitter needs.
  It can also increase nesting. The pass skips functions with a `try`,
  unfamiliar placement rules or region owners other than `if`, `block` and `loop`.
- `promote_loops!(ir)` applies the loop promotion used by `structurize`.
  Only `:single_exit` accepts `promote = true`. The standalone pass checks
  each loop directly, without checking the profile.

## Export

Call `R.verify(ir; profile)` after editing. Export assumes valid input.
If the IR contains `scf.for` or `scf.while`, first call `R.expand_loops!(ir)`
to express them in core control flow.

`Core.Compiler.IRCode(ir)` accepts all three profiles. It requires Julia
metadata and semantics. Lower custom dialects first. Both export and loop
expansion reject IR converted to another [type system](dialects.md#rules-for-a-layer).

An untouched round trip preserves the imported program and its inference
facts, subject to the normalizations listed under [Import](#import).
Export folds a `julia.check_bool` into the following branch if the branch
is its only user and both share a source location. Otherwise it emits a
separate branch to preserve Julia's `TypeError`. Export does not repair
[invalid binding operands](passes.md#naming-a-function-or-a-global).

To run the exported code, set the first argument type to the empty capture
tuple expected by this opaque closure.

```julia
code, _ = only(Base.code_ircode(search, (Vector{Int}, Int)))
out = Core.Compiler.IRCode(R.IR(code))
out.argtypes[1] = Tuple{}
run_search = Core.OpaqueClosure(out)
@assert run_search([3, 5, 7], 7) == 3
```

## Bindings and worlds

A `GlobalRef` reads a global when its operation runs. Import preserves the
reference. A pass that folds a global needs to answer two questions.

### Which object does the binding name?

`known_constant(ir, x)` follows imports. If the binding names the same
constant throughout `julia_info(ir).valid_worlds`, the query returns that
object wrapped in `Some`. Otherwise it returns `nothing`. If the IR records
no worlds, the query uses the current world.

The query also resolves quoted literals, inferred constants and singleton
types. `callee(ir, op)` uses the same logic for a call's function.

Check for `nothing` before unwrapping the result with `something`. Compare
the objects with `===`. On Julia 1.11, two `Some` wrappers with different
type parameters can compare unequal even when they hold the same object.

For a `GlobalRef`, both `known_constant` and `operand_type` require imported
Julia IR. For a `Value`, only `known_constant` needs inference facts.
`operand_type` reads the stored type. Both queries accept literals, tokens
and absent inputs in IR built from scratch.

```julia
const SCALE = 3
const TABLE = [1, 2, 3]
var = 1
uses_globals(x) = SCALE * x + TABLE[1] + var
ir = R.structurize(only(Base.code_ircode(uses_globals, (Int,)))[1])
@assert something(R.known_constant(ir, GlobalRef(@__MODULE__, :SCALE))) === 3
@assert something(R.known_constant(ir, GlobalRef(@__MODULE__, :TABLE))) === TABLE
@assert R.known_constant(ir, GlobalRef(@__MODULE__, :var)) === nothing   # read when it runs
```

A constant binding fixes the identity of `TABLE`. Its elements can still
change.

### Can the pass remove, move or repeat the read?

A read must be defined, silent and stable over the IR's valid worlds. A
deprecated constant illustrates the difference. `known_constant` can
identify the object, but dropping the read would suppress a warning.
[Effects](passes.md#effects) accounts for this distinction.

| Julia | Typical representation and validity rules |
|---|---|
| 1.11 | A separate `julia.value` reads each global. Check that the binding is defined, constant and free of deprecation warnings at query time. |
| 1.12–1.13 | A `GlobalRef` appears at the use. An import remains a read if the validity range extends into future worlds, since deprecating the imported name might leave the code valid. |
| 1.14 and later | Optimized code can hold a frozen binding partition as a `Literal`. Resolve it if constant, otherwise evaluate it in place. |

From Julia 1.12 onward, check every partition along the import path for
deprecations. The path must end at a defined constant with the same identity
in every world, and the constant cannot be backdated. Subject to the import
exception above, the layer relies on inference's invalidation guarantees for
future worlds.

If the IR contains `julia.latestworld`, treat every `GlobalRef` as a read.
Frozen partitions still stand on their own. A pass that introduces a new
binding must establish its validity independently.

## Inline a Julia function

A backend that assembles a kernel can splice in the structured body of a
Julia function. `R.inline!(b, callee, args)` copies the body at the builder's
position and returns the value the function returns. `args` starts with the
function itself.

```julia
relu(x) = x > 0 ? x : zero(x)

world = Base.get_world_counter()
callee, _ = only(R.code_structured(relu, (Float64,); profile = :single_exit, world))

kernel = R.IR(R.JuliaInfo, (Tuple{}, Float64); world)
b = R.Builder(kernel)
x = R.arguments(kernel, R.ROOT)[2]
y = R.inline!(b, callee, (R.Literal(relu), x))
z = R.value!(b, k"julia.call", R.Literal(Base.mul_float), y, R.Literal(2.0);
             type = Float64)
R.return!(b, z)
R.verify(kernel; profile = :single_exit)

double_relu = Core.OpaqueClosure(Core.Compiler.IRCode(kernel))
@assert double_relu(-1.0) == 0.0 && double_relu(3.0) == 6.0
```

`relu` returns from both arms of its `if`. In the kernel, the arms yield
to one result of the `if` instead, so no `return` is left and the copy can
sit inside a loop. This works through nested `if`s whose arms all return or
never complete. An `unreachable` on a throwing path stays, and `:single_exit`
allows it only outside loops. `inline!` refuses other returns, such as one
that skips code that another arm continues to, as well as exception
handling and code that depends on the callee's frame (static parameters,
propagated bounds checks).

The copies keep their inference facts, so the callee must have been inferred
for arguments no more precise than `args`, in the kernel's world and under
the same method tables. Choose the kernel's world first and infer each callee
in it with `code_structured(...; world)`. `inline!` checks that the callee's
world range contains the kernel's, but not that dispatch there selects the
same method.
To copy code without turning its returns into a value, use
[`clone!`](passes.md#copy-code).

## Counted loops

Promotion replaces a `core.loop` with `scf.for` only when it can prove the
iteration sequence. It recognizes constant ranges, some constant-bound
`while` loops and constant steps with Julia's emptiness and last-element
checks. The first element must be a literal or a visible value. A range
with a negative step counts from its last element up to its first, and the
body computes `first + last - counter`. A runtime step or `while k <= n`
with unknown `n` does not establish a counted range.

A loop tested at the bottom becomes an `scf.while`: its body ends in a
branch between `continue` and `break`, or in a `continue` if the loop never
completes. The before region holds the body up to that branch and ends in
the condition. If the `break` arm holds nothing else, the `continue` arm
becomes the after region, and the condition passes the values that arm
reads, followed by those of the `break`. These stay `core.loop`: a loop
whose `break` arm holds other operations or passes a binding (the lift moves
such code after the loop), a loop whose `break` lies inside an `if` that does
not end the body, as in `while a || b`, a loop left by `core.return`, and a
loop that is, or contains, an operation named by a token (for example a `try`
in its body).

The promoted [`scf.for`](kinds.md#scffor) visits its inclusive upper bound
and never wraps. To target signed loops with an exclusive upper bound, call
`exclusive_loops!(ir)`. The last increment must fit too. Tile IR wraps on
overflow, while MLIR SCF leaves this case undefined.

### Why adding one can fail

At `typemax(Int)`, computing `upper + 1` wraps to `typemin(Int)`.
Even when the bound fits, a larger step can wrap on the final increment.
A single exclusive loop with a `w`-bit counter can run at most `2^w - 1`
times, but the full integer range contains `2^w` elements.

### How RegionIR chooses a counter

The pass reads binding operands once in order and adjusts carry types to
cover the loop results. It keeps existing signed exclusive loops. It widens
unsigned counters of up to 32 bits first. For the other inclusive loops it
tries the following options in order.

1. With constant upper bound `u` and step `s`, use `u + 1` if `u + s` fits.
2. With unit step and constant start `c > typemin(T)`, count from `c - 1`
   while below the upper bound. The body reads `k + 1`.
3. For counters up to 32 bits, count in a signed type at least two bits
   wider. Truncate the counter in the body.
4. Otherwise, separate the last iteration as described below.

For a 64-bit unsigned counter, flipping the sign bit maps the unsigned order
to signed order. The body recovers the original coordinate with
`bitcast(UInt64, k) + 2^63`. A step above `typemax(Int64)` allows at most
two iterations, each represented by an empty or one-trip range.

### Separate the endpoint

An outer counted loop runs once or twice. If `upper + step` fits, its first
iteration runs the whole range. Otherwise the first iteration covers
`[lower, upper)` and the second handles `upper` alone for a nonempty range.
`Core.ifelse` selects the inner bounds and counter offset. This keeps one
copy of the body and avoids a fallback to a general loop.

For example, `1:n` uses one counted loop even at `typemax(Int)`. With
machine-width runtime bounds, `m:n` needs two nested loops. Narrower
bounds can use one wider counter.

```julia
from_one(n::Int) = (s = 0; for i in 1:n; s += i; end; s)
from_start(m::Int, n::Int) = (s = 0; for i in m:n; s += i; end; s)
narrow(m::Int32, n::Int32) = (s = Int32(0); for i in m:n; s += i; end; s)

for (f, types, nfor) in ((from_one, (Int,), 1),
                         (from_start, (Int, Int), 2),       # the endpoint peel
                         (narrow, (Int32, Int32), 1))
    lifted = R.structurize(only(Base.code_ircode(f, types))[1]; profile = :single_exit)
    @assert k"scf.for" in kinds(lifted)
    R.exclusive_loops!(lifted)
    R.verify(lifted; profile = :single_exit)
    @assert count(==(k"scf.for"), kinds(lifted)) == nfor
    @assert !(k"core.loop" in kinds(lifted))
    R.walk(lifted) do op
        R.kind(lifted, op) == k"scf.for" || return
        @assert !R.attributes(lifted, op).inclusive
        @assert R.type(lifted, R.arguments(lifted, R.region(lifted, op, :body))[1]) <: Signed
    end
end
```

The pass requires fixed-width integer counters. The producer must ensure
that a runtime step is positive and an inclusive range ends exactly on its
upper bound. The verifier can check these conditions for literal bounds.
Targets without counted loops can keep the general loops from `:exits` or
call `expand_loops!`.

The following round trips exercise empty ranges and the largest representable
endpoints.

```julia
function run_exclusive(f, types)
    lifted = R.structurize(only(Base.code_ircode(f, types))[1]; profile = :single_exit)
    R.exclusive_loops!(lifted)
    R.expand_loops!(lifted)
    out = Core.Compiler.IRCode(lifted)
    out.argtypes[1] = Tuple{}
    return Core.OpaqueClosure(out)
end

g = run_exclusive(from_one, (Int,))
@assert g(0) == 0 && g(4) == 10
g = run_exclusive(narrow, (Int32, Int32))
for (m, n) in ((typemax(Int32) - Int32(2), typemax(Int32)), (Int32(3), Int32(1)))
    @assert g(m, n) == narrow(m, n)
end
g = run_exclusive(from_start, (Int, Int))
@assert g(typemax(Int) - 2, typemax(Int)) == from_start(typemax(Int) - 2, typemax(Int))
```
