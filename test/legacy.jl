# IRStructurizer 0.8.1's test suite, run against the registered IRStructurizer with the
# shared harness. Every `@roundtrip` also takes the function's `IRCode` through RegionIR's
# `:cfg` round trip. The execution tests (`rt_lower`, `rt_compare`) only have the
# structured IR, so they also take the `IRCode` IRStructurizer exports from it through
# RegionIR. The files stay under legacy/ until they are ported.

module LegacyTests

using Test
using FileCheck
using InteractiveUtils: code_llvm

using Core: SSAValue, ReturnNode, GotoNode, GotoIfNot, PhiNode, PiNode
using Base: code_ircode
const CC = Core.Compiler

include(joinpath(@__DIR__, "setup.jl"))

using IRStructurizer
using IRStructurizer: Block, ControlFlowOp, IfOp, ForOp, WhileOp, LoopOp,
                      YieldOp, ContinueOp, BreakOp, ConditionOp,
                      validate_scf, validate_terminators, validate_ssa_defs,
                      statements, BlockArgument, SourceLocation

"""IRStructurizer's lowering of a function, and RegionIR's round trips of that."""
struct BothLowered
    legacy::Core.OpaqueClosure
    cfg::Core.OpaqueClosure
    exits::Core.OpaqueClosure
    single::Core.OpaqueClosure
    extract::Core.OpaqueClosure
    ifelse::Core.OpaqueClosure
end
(l::BothLowered)(args...) = l.legacy(args...)

function rt_lower(sci::IRStructurizer.StructuredIRCode)
    ir = CC.IRCode(sci)
    return BothLowered(rt_lower(ir), rt_lower(roundtrip(CFG, ir)), rt_lower(roundtrip(EXITS, ir)),
                       rt_lower(roundtrip(SINGLE, ir)), rt_lower(roundtrip(EXTRACT, ir)),
                       rt_lower(roundtrip(IFELSE, ir)))
end

function rt_compare(log::Vector{Any}, f, oc::BothLowered, inputs)
    problems = rt_compare(log, f, oc.legacy, inputs)
    append!(problems, ["cfg: " * p for p in rt_compare(log, f, oc.cfg, inputs)])
    append!(problems, ["exits: " * p for p in rt_compare(log, f, oc.exits, inputs)])
    append!(problems, ["single: " * p for p in rt_compare(log, f, oc.single, inputs)])
    append!(problems, ["extract: " * p for p in rt_compare(log, f, oc.extract, inputs)])
    append!(problems, ["ifelse: " * p for p in rt_compare(log, f, oc.ifelse, inputs)])
    return problems
end

function execute(sci::IRStructurizer.StructuredIRCode, args...)
    ir = CC.copy(CC.IRCode(sci))
    ir.argtypes[1] = Tuple{}
    @static if VERSION >= v"1.12-"
        ir.debuginfo.def = Symbol("unstructurized")
    end
    return Core.OpaqueClosure(ir)(args...)
end

# Used by "step defined inside loop body" test — must be module-level const
const _STEP_REF = Ref(2)

# Total emitted occurrences of each statement matching `pred`, recursively
# across all nested control-flow blocks (invariant I2: no duplication).
function count_stmts(blk::Block, pred)
    n = 0
    for (_, entry) in blk.body
        pred(entry.stmt) && (n += 1)
        if entry.stmt isa ControlFlowOp
            for sub in IRStructurizer.blocks(entry.stmt)
                n += count_stmts(sub, pred)
            end
        end
    end
    return n
end

# The name of the global a call head reads: a `GlobalRef`, or the binding
# partition Julia 1.14 resolves one to.
callee_name(ref::GlobalRef) = ref.name
callee_name(@nospecialize(ref)) = IRStructurizer.is_binding_partition(ref) ?
    Base.partition_owner(ref).globalref.name : nothing

iscall_to(stmt, fname::Symbol) =
    stmt isa Expr && stmt.head === :call && !isempty(stmt.args) &&
    callee_name(stmt.args[1]) === fname

# A partition held as a constant: inference types `holds_partition`'s
# statements `Const(COPY_PARTITION)`.
const COPY_PARTITION = isdefined(Core, :getglobal_partition) ?
    Base.lookup_binding_partition(Base.get_world_counter(), GlobalRef(Base, :Inf)) : nothing
@noinline fetch_partition() = (print(devnull, ""); COPY_PARTITION)
holds_partition(x) = (fetch_partition(), x)

# Globals holding a function, for `resolve_callee` on binding partitions.
partition_callee(x) = x + 1
const partition_callee_const = partition_callee
global partition_callee_typed::typeof(partition_callee) = partition_callee
partition_callee_untyped = partition_callee
const LEGACY_TESTS = joinpath(@__DIR__, "..", "legacy", "test")

@testset "IRStructurizer 0.8 suite, with RegionIR round trips" verbose=true begin
    for file in ("interface.jl", "structurize.jl", "multiplex.jl", "ir.jl",
                 "unstructurize.jl", "tryop.jl", "julialowering_cases.jl", "exceptions.jl",
                 "julialowering_exceptions.jl", "debuginfo.jl", "regression.jl")
        include(joinpath(LEGACY_TESTS, file))
    end
end

end
