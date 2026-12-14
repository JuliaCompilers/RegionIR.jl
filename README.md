# RegionIR

RegionIR turns Julia's inferred `IRCode` into nested regions that a compiler
can inspect, transform and emit. It recovers loops and conditionals from a
control-flow graph, tracks uses as you edit the IR, and can lower the result
back to Julia.

RegionIR succeeds IRStructurizer.jl. Its API grew out of work on cuTile,
WasmCodegen, IRON and a C backend.

## Installation

Use Julia 1.11 or later. In the Julia REPL, press `]` to enter package mode.

```
pkg> add https://github.com/JuliaCompilers/RegionIR.jl
```

## Inspect and rewrite a loop

This example replaces `2i` with a left shift, then runs the edited function.
RegionIR exports no names. Use a short module alias and import the `k"…"`
macro to name operation kinds.

```julia
import RegionIR as R
using RegionIR: @k_str

function f(x::Int, n::Int)
    s = 0
    for i in 1:n
        s += 2i + x
    end
    return s
end

code, rettype = only(Base.code_ircode(f, (Int, Int)))
ir = R.structurize(code; profile = :single_exit)
```

The `:single_exit` profile lets RegionIR turn the range into a counted
`scf.for` loop. The body takes two arguments, the counter `i` and the running
sum `s`. Its final `core.yield` passes the new sum to the next iteration or
to the loop result.

<details>
<summary>Output of <code>display(ir)</code> on Julia 1.13</summary>

```text
IR ^1(%1::typeof(f), %2::Int64, %3::Int64) {
  %15 = julia.call Base.sle_int, 1, %3 :: Bool
  #27: %4 = core.if %15 :: Int64 {
    ^17:
      core.yield %3
  } {
    ^18:
      core.yield 0
  }
  %16 = julia.call Base.slt_int, %4, 1 :: Bool
  #30: %5, %6 = core.if %16 :: (Bool, Int64) {
    ^19:
      core.yield true, #undef
  } {
    ^20:
      core.yield false, 1
  }
  %17 = julia.call Base.not_int, %5 :: Bool
  #33: %14 = core.if %17 :: Int64 {
    ^21:
      #44: %24 = scf.for 1, %4, 1, 0 {inclusive = true} :: Int64 {
        ^28(%8::Int64, %10::Int64):
          %18 = julia.call Base.mul_int, 2, %8 :: Int64
          %19 = julia.call Base.add_int, %18, %2 :: Int64
          %20 = julia.call Base.add_int, %10, %19 :: Int64
          core.yield %20
      }
      core.yield %24
  } {
    ^22:
      core.yield 0
  }
  core.return %14
}
```

Here `%8` is the counter, `%10` is the running sum and `%24` is the result.
The surrounding `if` operations come from Julia's iteration protocol.
A caret identifies a region, `#` identifies its owning operation, and
`#undef` marks an input left undefined on that path. Numbering and
[global references](docs/julia.md#bindings-and-worlds) vary by Julia version.

</details>

Use `walk` to find the multiplication. Read its arguments by role so the
callee stays separate.

```julia
muls = R.Op[]
R.walk(ir) do op
    f = R.callee(ir, op)
    f !== nothing && something(f) === Base.mul_int && push!(muls, op)
end
mul = only(muls)
two, i = R.operands(ir, mul, :args)
@assert two == R.Literal(2)
@assert R.type(ir, i) == Int
```

`R.replace!` changes the operation in place. Its result keeps the same
identity, so the addition that uses it needs no edit. Verify the resulting
structure before exporting it.

```julia
R.replace!(ir, mul, k"julia.call", GlobalRef(Base, :shl_int), i, R.Literal(1))
R.verify(ir; profile = :single_exit)
```

Julia's `IRCode` has no counted loop. Expand it into branches and a general
loop, then run the result as an opaque closure.

```julia
R.expand_loops!(ir)
out = Core.Compiler.IRCode(ir)
out.argtypes[1] = Tuple{}      # The closure captures no variables.
g = Core.OpaqueClosure(out)
@assert g(3, 10) == f(3, 10)
```

## Choose a control-flow profile

Pass the same `profile` to `structurize` and `verify`. Choose the form your
target can express.

| Profile | Control flow | Typical use |
|---|---|---|
| `:exits` (default) | A branch can leave several nested regions. | Wasm or C with `goto` |
| `:single_exit` | Values leave a construct through its results. Eligible loops become `scf.for` or `scf.while`. | Tile IR, MLIR SCF or C without `goto` |
| `:cfg` | Each basic block is a region with explicit branches. | Graph analyses and debugging |

The [Julia layer](docs/julia.md#the-lifts) describes the exact exit rules,
how to recover `if`/`else` branches and how to produce signed, exclusive
loop bounds.

## Manual

- [Read the IR](docs/emitters.md) to write an analysis or emitter.
- [Write a pass](docs/passes.md) to edit the IR, reason about effects or use the rewriting API.
- [Add a dialect](docs/dialects.md) to define operations and verification rules.
- [Import and export Julia IR](docs/julia.md) to work with inference facts, global bindings and loops.

For reference, see the [operation catalog](docs/kinds.md), [API index](docs/api.md)
and [design notes](docs/design.md). Use `?RegionIR.verify` in the REPL for
help with a specific function.

Run each page's Julia examples in order in a fresh session.

## Tests

Run `using Pkg; Pkg.test()` in the package environment. The suite runs the
RegionIR examples and compares Julia functions with their round trips
through each profile, including return values, thrown exceptions and the
exception stack.
