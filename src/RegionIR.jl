"""
    RegionIR

A region-based intermediate representation for compilers that start from Julia's
`IRCode`: the IR and its editing API, the importer and exporter, the structurizer
([`structurize`](@ref)), and passes over any dialect ([`dce!`](@ref), [`cse!`](@ref),
[`licm!`](@ref), [`rewrite!`](@ref)).

Nothing is exported; the public names are declared `public` (see `names(RegionIR)`):
import them by name, or use `import RegionIR as R`. The manual is in the package's `docs/`
directory, starting from its `README.md`.
"""
module RegionIR

# Nothing is exported: names such as `kind`, `type` and `entry` are too generic to put in
# a user's namespace. The public API is declared below.
public IR, Op, Value, Region, Use, Edge, Target, Kind, Literal, Absent, Token, OpMap,
       ValueMap, entry, completion, function_exit, isentry, iscompletion, isexit,
       entry_region, completed_op,
       kind, operands, operand, results, attributes, regions, region, owner, arguments, ops,
       terminator, def, def_region, ResultOf, ArgumentOf, type, flags, encloses, walk, isalive,
       defining_op, next_op, prev_op, first_op, ROOT,
       edges, target, signature, incoming, transfers, Transfer, source_op, left_trys, cell_content,
       register_kind!, OperandRole, RegionOwner, @k_str, isterminator, ownsregions,
       Position, before, after, at_start, at_end, Builder, add!, build!, value!, result,
       region_builders, return!, if!, loop!, yield!, break!, continue!, unreachable!, verify,
       uses, users, nuses, token_uses,
       setoperand!, replace_uses!, replace!, erase!, move!, move_body!,
       redirect!, add_input!, settype!, setattributes!, batch!, DEBUG,
       setlayer!, layer_problems, effects, removable, speculatable, interferes,
       dce!, cse!, licm!, rewrite!, RewriteRule, @rewrite, @rewriter,
       JuliaInfo, julia_info, ImportError, structurize, code_structured, lattice,
       known_constant, operand_type, callee, source_location, SourceLocation, statement,
       LiftError, expand_loops!, exclusive_loops!, promote_loops!, add_carry!, add_payload!,
       add_loop_state!, form_ifelse!

# the core: no dependency on the Julia compiler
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
include("core/print.jl")

# dialects
include("dialects/core.jl")
include("dialects/scf.jl")

# structurization: lifts from the `cfg` form, profiles, loop analysis
include("structurize/exceptions.jl")
include("structurize/cfg.jl")
include("structurize/exits.jl")
include("structurize/multiplex.jl")
include("structurize/normalize.jl")
include("structurize/single.jl")
include("structurize/profiles.jl")
include("structurize/loops.jl")
include("structurize/ifelse.jl")

# the Julia layer: the `julia` dialect, import from and export to `IRCode`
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

# passes over any IR
include("passes/dce.jl")
include("passes/rewrite.jl")
include("passes/cse.jl")
include("passes/licm.jl")

include("precompile.jl")

end
