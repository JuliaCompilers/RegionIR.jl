module RegionIR

# Nothing is exported: names such as `kind`, `type` and `entry` are too generic to put in
# a user's namespace. The public API is declared below.
public IR, Op, Value, Region, Use, Edge, Target, Slot, Kind, Operand,
       Literal, Absent, Token, OpMap, ValueMap, RegionMap,
       entry, completion, function_exit, isentry, iscompletion, isexit,
       entry_region, completed_op,
       kind, operands, all_operands, operand, results, attributes, regions, owner,
       parent_region, arguments, ops, terminator, def, ResultOf, ArgumentOf, type, flags,
       location, literal, globalref, token, unpack, isvalue, isliteral, isbinding,
       isabsent, istoken, value, encloses, walk, next_op, prev_op, first_op, last_op,
       edges, target, source, signature, binding, incoming, transfers, Transfer, entry_successors,
       region_successors, entry_operands, produced, reentry_regions, transfer_inputs,
       left_trys,
       register_kind!, OperandRole, RegionOwner, KindInfo, kindinfo, dialect, kindname,
       EdgeClass, TerminatorClass, @k_str, isterminator, ownsregions,
       Position, before, after, at_start, at_end_of_body, at_end,
       Builder, add!, build!, value!, result, region_builders,
       if!, loop!, block!, cfg!, try!, cell!, cell_set!, cell_get!, Cell, yield!, br!, condbr!, continue!, break!, return!,
       unreachable!,
       verify, VerifierError, VerifierIssue, ROOT,
       uses, users, nuses, has_useindex, drop_useindex!, token_uses,
       setoperand!, replace_uses!, replace!, replace_terminator!, erase!, move!,
       redirect!, add_input!, remove_input!, settype!, setattributes!,
       listen!, unlisten!, EditEvent,
       invalidate_facts!, refines, CHECK_EDITS, forget_facts!,
       JuliaInfo, julia_info, ImportError, structurize, code_structured, lattice,
       known_constant, callee, source_location, SourceLocation, imported_statement,
       statement,
       LiftError, natural_loop, expand_loops!, expand_loop!, promote_loops!,
       add_carry!, remove_carry!, add_payload!, remove_payload!, extract_continuations!,
       form_ifelse!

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
include("dialects/test.jl")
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
include("structurize/extract.jl")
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

include("precompile.jl")

end
