"""
    RegionIR

A region-based intermediate representation for compilers that work with Julia's
`IRCode`. Import and edit IR, lift control flow with [`structurize`](@ref), and
export the result back to Julia. The passes [`dce!`](@ref), [`cse!`](@ref),
[`licm!`](@ref) and [`rewrite!`](@ref) work across dialects.

Use `import RegionIR as R` or import individual names. RegionIR exports no names.
Run `names(RegionIR)` to list the public API. The package README links to the
manual in `docs/`.
"""
module RegionIR

# Keep generic names such as `kind`, `type` and `entry` out of the caller's namespace.
public IR, Op, Value, Region, Use, Edge, Target, Kind, Literal, Absent, Token, OpMap,
       ValueMap, entry, completion, function_exit, isentry, iscompletion, isexit,
       entry_region, completed_op,
       kind, operands, operand, results, attributes, regions, region, owner, arguments, ops,
       terminator, def, def_region, ResultOf, ArgumentOf, type, flags, encloses, walk, isalive,
       defining_op, next_op, prev_op, first_op, ROOT,
       edges, target, signature, incoming, transfers, transfer, bindings, Transfer, source_op, left_trys, cell_content,
       register_kind!, OperandRole, RegionOwner, @k_str, isterminator, ownsregions,
       Position, before, after, at_start, at_end, Builder, add!, build!, value!, result,
       region_builders, return!, if!, loop!, yield!, break!, continue!, unreachable!, verify,
       uses, users, nuses, token_uses, VerifierError, Cell, isequivalent, structural_hash,
       setoperand!, replace_uses!, replace!, erase!, move!, move_body!,
       redirect!, add_input!, settype!, redefined!, setattributes!, batch!, DEBUG, clone!,
       setlayer!, layer_problems, check_clone, effects, evaluated, removable, speculatable, interferes,
       dce!, cse!, licm!, rewrite!, RewriteRule, @rewrite, @rewriter,
       JuliaInfo, julia_info, ImportError, structurize, code_structured, lattice,
       known_constant, operand_type, callee, source_location, SourceLocation, statement,
       hasstatement,
       LiftError, expand_loops!, exclusive_loops!, promote_loops!, add_carry!, add_payload!,
       add_loop_state!, form_ifelse!, inline!

# Print `x` for an error message in the latest world, by a call that inference does not
# follow. Code that prints a type, or a value with the default `show` of a struct, depends
# on every `show(::IO, ::Type{...})` method otherwise, and a package that defines one for a
# type of its own invalidates the compiled code of every caller.
latest_string(@nospecialize(x)) = Base.invokelatest(sprint, print, x)::String

# The core is independent of Julia's compiler.
include("core/ids.jl")
include("core/operands.jl")
include("core/kinds.jl")
include("core/ir.jl")
include("core/read.jl")
include("core/control.jl")
include("core/builder.jl")
include("core/cfg.jl")
include("core/verify.jl")
include("core/useindex.jl")
include("core/edit.jl")
include("core/clone.jl")
include("core/print.jl")
include("core/equiv.jl")

# Built-in dialects
include("dialects/core.jl")
include("dialects/scf.jl")

# Control-flow lifts, profiles and loop analysis
include("structurize/exceptions.jl")
include("structurize/cfg.jl")
include("structurize/exits.jl")
include("structurize/multiplex.jl")
include("structurize/normalize.jl")
include("structurize/single.jl")
include("structurize/profiles.jl")
include("structurize/loops.jl")
include("structurize/ifelse.jl")

# Julia dialect, IRCode conversion and compiler queries
using Compiler: Compiler as CC
include("julia/dialect.jl")
include("julia/import.jl")
include("julia/facts.jl")
include("julia/export.jl")
include("julia/exceptions.jl")
include("julia/expand.jl")
include("julia/promote.jl")
include("julia/queries.jl")
include("julia/interface.jl")
include("julia/inline.jl")

# Dialect-independent passes
include("passes/dce.jl")
include("passes/rewrite.jl")
include("passes/cse.jl")
include("passes/licm.jl")

include("precompile.jl")

end
