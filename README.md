# RegionIR

A region-based intermediate representation for compilers that start from Julia's
`IRCode`, with the structurizer that produces it, an editing API with a maintained use
index, and a small library of passes (dead code, common subexpressions, loop-invariant
code motion, a pattern rewriter). It succeeds IRStructurizer.jl: cuTile, WasmCodegen, IRON
and SynchJulia have been ported to it on local branches.

RegionIR is a research prototype: it is not registered, and its name and API may still
change. It supports Julia 1.11, 1.12, 1.13 and nightly. To try it, add it by path:
`Pkg.develop(path = "/path/to/RegionIR")`.

## An example

A function is lifted from its inferred `IRCode` to nested regions: `if`s, loops and
labelled blocks that own regions of operations, ending in terminators that say where
control goes.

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

Printed (`display(ir)`, here on Julia 1.13; the numbers and the code Julia's inference
leaves around the loop vary with the version), `ir` reads:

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
  #30: %5, %6, %7 = core.if %16 :: (Bool, Int64, Int64) {
    ^19:
      core.yield true, #undef, #undef
  } {
    ^20:
      core.yield false, 1, 1
  }
  %17 = julia.call Base.not_int, %5 :: Bool
  #33: %14 = core.if %17 :: Int64 {
    ^21:
      #44: %24 = scf.for 1, %4, 1, 0 {inclusive = true} :: Int64 {
        ^28(%9::Int64, %10::Int64):
          %18 = julia.call Base.mul_int, 2, %9 :: Int64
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

`%n` is a value, `^n` a region, `#n` an operation that owns regions, and `#undef` an
input that a path leaves undefined. The `if`s are what Julia's `iterate` protocol leaves
around the loop; the loop itself became a counted `scf.for` from 1 to `%4` inclusive,
whose body's first argument `%9` is the counter and whose second `%10` carries `s`.

Reading the IR goes through functions of the `IR` and a handle. This finds the
multiplication and reads its arguments by their role:

```julia
muls = R.Op[]
R.walk(ir) do op
    R.callee(ir, op) == Some(Base.mul_int) && push!(muls, op)
end
mul = only(muls)
two, i = R.operands(ir, mul, :args)
@assert two == R.Literal(2)
@assert R.type(ir, i) == Int
```

Editing changes the IR in place. Here `2i` becomes `i << 1`: `replace!` turns the
operation into another one and keeps its result, so its users need no change. The
editing primitives keep the storage consistent but do not check the program; `verify`
checks the whole IR, and a pass calls it when it is done.

```julia
R.replace!(ir, mul, k"julia.call", GlobalRef(Base, :shl_int), i, R.Literal(1))
R.verify(ir; profile = :single_exit)
```

Julia's `IRCode` has no counted loop, so `expand_loops!` turns `scf.for` back into a plain
loop before the IR is exported. The result runs as an `OpaqueClosure`:

```julia
R.expand_loops!(ir)
out = Core.Compiler.IRCode(ir)
out.argtypes[1] = Tuple{}      # what the opaque closure captures: nothing
g = Core.OpaqueClosure(out)
@assert g(3, 10) == f(3, 10)
```

## Profiles

`structurize(code; profile)` lifts to one of three forms, each a set of rules that
`verify(ir; profile)` checks:

- `:exits` (the default): structured control flow whose exits stay exits. A `break` may
  leave any enclosing operation, a `continue` re-enter any enclosing loop, a `return` sit
  anywhere. This is the form for targets that can branch out of nested code: Wasm, and C
  (with `form_ifelse!`, which turns guards back into `if`/`else`).
- `:single_exit`: every region is left only through its owner, as IRStructurizer did it.
  Loops are promoted to `scf.for` and `scf.while` where that is proved exact. This is the
  form for MLIR-like targets (Tile IR, MLIR's `scf`); `exclusive_loops!` then makes every
  counted loop exclusive and signed, as those targets need.
- `:cfg`: the imported form, one `cfg` operation whose regions are basic blocks.

## Using the package

Nothing is exported: names like `kind`, `type`, `entry` or `walk` would clash in a
user's namespace. The public names are declared `public`, so `RegionIR.kind` is API and
documented. Import them by name (`using RegionIR: structurize, walk, kind`) or use a short
module name (`import RegionIR as R`), as the manual does. The kinds of operations are
written `k"dialect.name"` (`using RegionIR: @k_str`). `RegionIR.replace!` is the package's
own function, not `Base.replace!`; `insert!` and `parent` add methods to Base's.

## Documentation

The manual is in [`docs/`](docs), by reader:

- [The kinds](docs/kinds.md): every operation a lift emits, with its operands, regions,
  results and meaning. Start here.
- [Reading the IR](docs/emitters.md): for an emitter or an analysis. Handles, operands,
  control transfers, exceptions, and a worked emitter.
- [Writing a pass](docs/passes.md): editing and its contract, `verify`, effects, the
  passes and the rewriter, and a worked pass run to execution.
- [The Julia layer](docs/julia.md): import, the lifts and their profiles, export,
  bindings, and counted loops.
- [Adding a dialect](docs/dialects.md): registering a kind with roles, effects and a
  verifier rule.
- [Migrating from IRStructurizer](docs/migration.md): the names of 0.6 and 0.8, with
  examples from the four ports.
- [The design](docs/design.md): why the package exists and how it is built.

Every docstring of a public name says what it answers and what it does not
(`?RegionIR.verify`). Every `julia` block of this README and of the manual runs in the
tests (`test/docs.jl`).

## Tests

`Pkg.test()` runs RegionIR's tests, and IRStructurizer 0.8.1's suite (`legacy/test`)
against the registered IRStructurizer, taking each function through RegionIR as well.
