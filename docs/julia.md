# The Julia layer

The core of RegionIR knows nothing of Julia: it stores a type per value without
interpreting it, and its kinds describe their own effects. The Julia layer is what turns
Julia's `IRCode` into an `IR` and back, keeps what Julia knew about it, and answers the
questions that depend on Julia's semantics: which bindings are constants, which calls are
total, which counted loops are exact.

```julia
import RegionIR as R
using RegionIR: @k_str

kinds(ir) = (ks = R.Kind[]; R.walk(op -> push!(ks, R.kind(ir, op)), ir); ks)
```

## Import

`R.IR(code)` imports an `IRCode`: inferred Julia IR, optimized or not
(`Base.code_ircode(f, types; optimize_until)` gives either), in SSA form. The result is in
`:cfg` form:
the root region holds one `core.cfg` operation, with one block per reachable basic block,
phis as block arguments and their inputs as the arguments of the branches into the block,
followed by an `unreachable`. Every statement that is not control flow becomes an operation of the `julia` dialect
([The kinds](kinds.md#julia-statements-julia)), and each of its arguments an operand in one
of the five forms: an `SSAValue` or `Argument` a `Value`, a `GlobalRef` a binding read, a
reference by `pop_exception` or `PhiCNode` a `Token`, anything else a `Literal`, quoted
exactly as found. Branches become `core.br` and `core.condbr` (after a `julia.check_bool`
where the condition is not known to be a `Bool`), a `ReturnNode` `core.return` or
`core.unreachable`, and a phi without an input for an edge an `Absent` argument on it.

Import keeps what is needed to give the code back unchanged: the widened type on each
value and the inference lattice element beside it (`lattice`), statement flags, call
info, source locations (`source_location`), `meta`, the static parameters and the worlds
the code is valid in. It normalizes what has no meaning of its own: unreachable blocks are
dropped, statements Julia allows among a block's phis are placed after them, pending new
nodes are compacted, and the `IR_FLAG_UNUSED` hint is dropped (the one flag that does not
come back). What `julia_info(ir)` holds is the layer's: a consumer reads its `argtypes`
(as inference gave them, the function first), `sptypes` and `valid_worlds`.

Import refuses, with an `ImportError` that names the statement and its location, what it
cannot represent or what is malformed: an `Expr` head the `julia` dialect has no kind for,
a reference to a value inside an unquoted payload where no operand is declared (quoted data
is taken as it is), a reference to a statement or argument that does not exist, a branch to
a block that does not exist, a `pop_exception` or `PhiCNode` that names the wrong statement.

## The lifts

`structurize(code; profile, promote)` imports `code`, lifts it to `profile` and verifies
the result; `code_structured(f, types; profile, promote, kwargs...)` does it for each
method `Base.code_ircode` returns, with its return type.

| Profile | What it guarantees |
|---|---|
| `:cfg` | the imported form: one `cfg` with explicit branches |
| `:exits` | structured; exits stay exits: `break` to any enclosing operation, `continue` to any enclosing loop, `return` anywhere |
| `:single_exit` | structured; every region is left only through its owner |

The `:exits` lift places loops and labelled `block`s by the dominator tree and turns each
branch into a `yield`, `break`, `continue` or `return` (after Ramsey, "Beyond Relooper").
A branch's arguments are the phi inputs and nothing else, so no value is threaded through
the constructs between its definition and its use. This is the form for targets that
branch out of nested code: Wasm, and C.

The `:single_exit` lift is IRStructurizer's algorithm: a region is left only by a `yield`
to its owner, a `continue` or `break` to the nearest loop (from its body or through `if`
arms, never out of a try), a `break` to the nearest try from its body (through `if` arms
and inner handlers, never across a loop), and a `return` in the function body, an `if`
arm or a handler, outside every loop and never in a try's body. `unreachable` may also
end a try's body, and follow an operation that never completes. Values that leave a construct early are threaded through
the results of the constructs in between. With `promote` (the default for this profile),
loops become `scf.for` and `scf.while` where that is proved to do the same (below). This
is the form for MLIR-like targets.

Both lifts make irreducible control flow reducible first, with a multiplexer that
dispatches on an integer. Both turn Julia's exception handling into `core.try` operations
whose handlers read what crosses into them from cells; under `:exits` a value defined in a
protected body and read after the try leaves through the try's results.

A lift throws a `LiftError` for what it cannot structure, with a reason: `:exceptions`
(a `pop_exception` that the normal path reaches too, or one after other work following a
leave of an outer try), `:unsupported` (a terminator it does not know), `:irreducible`. A
caller that can take unstructured code asks for `profile = :cfg` instead.

Under `:exits` the profile adds no restriction to where an exit goes, but the kinds keep
theirs: an `scf` loop can never be left early, and a `continue` re-enters a `core.loop`.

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

Two passes reshape the structured forms for particular targets:

- `form_ifelse!(ir)`, under `:exits`, turns the lift's guard form (`if %c { ...; break
  #b } else { yield }` followed by the rest of block `#b`) into `if`/`else`, where that
  removes a `break`. For C, where a `break` to a block or an `if` is a `goto`; what remains
  needs one. It nests code deeper, so Wasm and MLIR emitters should not run it.
- `promote_loops!(ir)` is the promotion that `structurize` runs with `promote = true`. It
  is meant for `:single_exit` IR (`structurize` refuses `promote` with another profile),
  but has no profile check of its own: it promotes any loop of the shapes it proves.

## Export

`Core.Compiler.IRCode(ir)` exports an `IR` imported from Julia, in any profile, back to
Julia IR. It does not run `verify`; a pass verifies before. Exporting untouched imported
code reproduces it: what it executes, types, flags (but `IR_FLAG_UNUSED`), source
locations, call info and valid worlds; statement numbering and unreachable blocks are
normalized. A `julia.check_bool` right before the branch it checks, its only use, at the
same location, is folded back into the branch; any other becomes a branch of its own on the same value, so that it
still throws Julia's `TypeError`.

Export refuses:

- `scf.for` and `scf.while`, which Julia's IR cannot express: `expand_loops!(ir)` first
  replaces them by the `core` control flow that does exactly the same;
- IR without Julia's semantics: an `IR` built without importing, and one a consumer has
  converted to its own type system and marked with `setlayer!`
  ([Adding a dialect](dialects.md)), which `expand_loops!` refuses too;
- kinds of other dialects.

It does not repair what Julia's verifier would refuse: a binding in a value position that
the running Julia does not accept there is reported by `verify` before export
([Writing a pass](passes.md#naming-a-function-or-a-global)). To run exported code, make an
opaque closure of it, whose first argument type is the closure's (empty) environment:

```julia
code, _ = only(Base.code_ircode(search, (Vector{Int}, Int)))
out = Core.Compiler.IRCode(R.IR(code))
out.argtypes[1] = Tuple{}
run_search = Core.OpaqueClosure(out)
@assert run_search([3, 5, 7], 7) == 3
```

## Bindings and worlds

A `GlobalRef` operand reads a global when the operation runs. Julia's IR is valid for a
range of worlds (`julia_info(ir).valid_worlds`; Julia 1.11 records none), and the Julia
layer answers two questions about a binding over that range. They are different, and a pass
needs the second.

*Which object does it hold?* `known_constant(ir, x)` answers `Some(object)` when the binding
holds the same constant in every world of the range (following imports to the binding that
holds it), or in the current world when the IR records no worlds; `nothing` otherwise.
`callee(ir, call)` resolves a call's function the same way. For other operands it answers
for a literal (unquoted) and for a value inference typed as a constant or a singleton.

*May a pass treat the read as data?* A read is data when it is defined, silent and the same
object in every world the IR is valid for, so that evaluating it may be dropped, moved or
repeated. On Julia 1.12 and later that needs the IR's worlds: in every world of the range,
the binding, followed through its imports, ends at a defined constant that is not
backdated, the same object everywhere, and no partition on the way is deprecated. Worlds
the process has not reached yet are trusted as inference trusted them for the IR's types,
except that on 1.12 and 1.13 a read through an import stays a read in a range that reaches
past the current world (deprecating the importing name would not invalidate the code). On Julia 1.11, a
defined constant that is not deprecated now, checked at each query. Once an IR holds a
`julia.latestworld`, no `GlobalRef` in it is data; a frozen binding partition is judged on
its own. A binding that is data adds nothing to the effects of the operation that
reads it ([Writing a pass](passes.md#effects)), so `Base.add_int` as a callee leaves a call
as movable as the intrinsic itself; any other is a read. So a deprecated constant has a
`known_constant` and is still a read, whose warning a pass may not drop.

Nothing is turned into a literal at import: the binding stays in the IR, and the IR's
worlds bound the answers. A pass that introduces a binding the IR did not read takes on its
validity: the IR's worlds say nothing about it.

```julia
const SCALE = 3
const TABLE = [1, 2, 3]
var = 1
uses_globals(x) = SCALE * x + TABLE[1] + var
ir = R.structurize(only(Base.code_ircode(uses_globals, (Int,)))[1])
@assert R.known_constant(ir, GlobalRef(@__MODULE__, :SCALE)) == Some(3)
@assert R.known_constant(ir, GlobalRef(@__MODULE__, :TABLE)) == Some(TABLE)
@assert R.known_constant(ir, GlobalRef(@__MODULE__, :var)) === nothing   # read when it runs
```

How imported code names a global depends on the Julia version. Julia 1.11 reads every
global in a statement of its own (`julia.value Main.SCALE`); 1.12 and 1.13 put the
`GlobalRef` where it is used (`julia.call Base.mul_int, Main.SCALE, %2`); from 1.14,
optimized IR names a global by its frozen binding partition, a `Literal` that
`known_constant` resolves when it holds a constant, and that is read in place otherwise.
An emitter that resolves operands with `known_constant` and `callee` finds the constants
of all three; it reads at run time itself a global that is not constant, and one whose read
must still happen (a deprecated constant, whose read warns).

## Counted loops

The `:single_exit` lift turns a `core.loop` into an `scf.for` only where the counted-range
contract is proved: constant endpoints, constant-bound `while` loops, and for a positive
constant step, the emptiness test of Julia's `iterate` together with the `if` tree that
computes the last element. A runtime step, or a `while k <= n` with an unknown `n`, stays
a loop. A promoted loop starts from the range's first element when that is a literal or a
visible value. The `scf.for` it makes is inclusive, as Julia's ranges are: its counter runs
from `lower` to `upper` by `step`, visiting `upper`, and never wraps
([The kinds](kinds.md#scffor)).

A target whose counted loop excludes its bound and compares signed (Tile IR's `for`,
which increments with wrap-around, and MLIR's `scf.for`, whose behavior is undefined when
the value past the end does not fit) runs `exclusive_loops!(ir)`. Afterwards every
`scf.for` is exclusive, its counter is signed, and its last increment is representable.
Each loop is rewritten by the first form that applies:

1. exclusive with a signed counter: kept;
2. inclusive and signed, with a constant upper bound `u`, a constant step `s` and `u + s`
   representable: the bound becomes `u + 1`;
3. inclusive and signed, with a unit step and a constant lower bound `c > typemin`: the
   loop counts `k` from `c - 1` below the upper bound, and the body reads `k + 1`;
4. a counter of 32 bits or fewer: the loop counts in a signed type at least two bits wider,
   and the body reads the counter truncated to its type;
5. the rest (a counter of 64 bits or more with a runtime start or a step other than one,
   an unsigned one, a constant range whose last increment does not fit): expanded into a
   `core.loop` with the exit test before the increment, as `expand_loops!` does. <!-- task L: the owner's pending decision may replace this form by a counted nest -->

So `for i in 1:n` stays a counted loop at every `n`, `typemax(Int)` included. `upper + 1`
alone would not be exact (`a:typemax` would run zero times, and a last element within a
step of `typemax` would run on from `typemin`), nor would `upper + step`. Bounds a loop
reads from a binding are read into values once, in order, before a rewritten loop. That a
runtime step is positive and that an inclusive range ends on its upper bound is the
producer's contract, which the lift and promotion establish; `verify` checks it only where
the bounds are literals.

```julia
from_one(n::Int) = (s = 0; for i in 1:n; s += i; end; s)
from_start(m::Int, n::Int) = (s = 0; for i in m:n; s += i; end; s)
narrow(m::Int32, n::Int32) = (s = Int32(0); for i in m:n; s += i; end; s)

for (f, types, counted) in ((from_one, (Int,), true),
                            (from_start, (Int, Int), false),
                            (narrow, (Int32, Int32), true))
    lifted = R.structurize(only(Base.code_ircode(f, types))[1]; profile = :single_exit)
    @assert k"scf.for" in kinds(lifted)
    R.exclusive_loops!(lifted)
    R.verify(lifted; profile = :single_exit)
    @assert (k"scf.for" in kinds(lifted)) == counted
    R.walk(lifted) do op
        R.kind(lifted, op) == k"scf.for" || return
        @assert !R.attributes(lifted, op).inclusive
        @assert R.type(lifted, R.arguments(lifted, R.region(lifted, op, :body))[1]) <: Signed
    end
end
```

The rewritten loops run as Julia's do, at the top of the range too:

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

A target that has no counted loop (Wasm, C) keeps the `core.loop`s of `:exits`, or runs
`expand_loops!`.
