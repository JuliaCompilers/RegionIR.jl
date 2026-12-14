# Julia exception-handling operations in `:cfg` form
const EH_KINDS = (K_JL_ENTER, K_JL_LEAVE, K_JL_POP_EXCEPTION, K_JL_THE_EXCEPTION,
                  K_JL_UPSILON, K_JL_PHIC)

"""
    lift!(ir; profile=:exits, promote=profile === :single_exit) -> LiftStats

Lift imported `:cfg` IR to `:exits` or `:single_exit` in place.

Both lifts first merge interchangeable block arguments that receive identical
inputs on every edge, provided the edge does not evaluate those inputs.
`LiftStats.merged` counts the merges.

The lifts use multiplexers to make irreducible control flow reducible. Each
multiplexer dispatches on a discriminator. `:single_exit` also uses them for
multi-entry continuations, multi-exit loops and the exits of each `try`.
`LiftStats.muxes` counts the multiplexers.

Both lifts represent exception handling with `try` operations and cells. In
`:exits`, a value defined in a protected body and read after its `try` becomes
a result of the `try`. `LiftStats.try_carries` counts these values. If a lift
cannot structure exception handling, it throws a [`LiftError`](@ref). Use the
partially lifted `ir` only for diagnosis.

Only `:single_exit` supports `promote`. When enabled, [`promote_loops!`](@ref)
converts loops to `scf.while` or `scf.for` where it can prove equivalence.
"""
function lift!(ir::IR; profile::Symbol = :exits, promote::Bool = profile === :single_exit)
    check_profile_args(profile, promote)
    profile in (:exits, :single_exit) ||
        throw(ArgumentError("lift! lifts to :exits or :single_exit, not :$profile"))
    os = collect(ops(ir, ROOT))
    length(os) == 2 && ir.op_kind[os[1].id] == K_CFG ||
        throw(ArgumentError("only IR in :cfg form, as imported, can be lifted"))
    cfg = os[1]
    eh = nothing
    walk(ir, ROOT) do op
        eh === nothing && ir.op_kind[op.id] in EH_KINDS && (eh = op)
    end
    a = CFGBlocks(ir, cfg)
    check_terminators(ir, a; handlers = julia_enters(ir, cfg))
    reducible = isreducible(a)
    st = batch!(ir) do
        merged = merge_same_args!(ir, cfg)
        H = eh === nothing ? nothing : prepare_handlers!(ir, cfg)
        if profile === :single_exit
            st = lift_single!(ir, cfg, H)
        else
            muxes = 0
            reducible || (muxes = make_reducible!(ir, cfg))
            st = lift_exits!(ir, cfg, H)
            st.muxes = muxes
        end
        st.merged = merged
        eh === nothing || check_pops(ir)
        promote && ((st.whiles, st.fors) = promote_loops!(ir))
        st
    end
    compact!(ir)
    return st
end

"""
    structurize(code::IRCode; profile=:exits, promote=profile === :single_exit) -> IR

Import `code`, transform it to the requested control-flow profile and verify the
result.

- `:exits` (default) allows `break` to complete any enclosing operation,
  `continue` to target any enclosing loop and `return` to exit from anywhere.
- `:single_exit` routes each region's exits through its owner. A `yield`
  returns to the owner, `continue` and `break` target the nearest loop, and
  `return` occurs outside loops. By default, `promote` converts loops to
  `scf.for` or `scf.while` where it can prove equivalence. Call
  [`expand_loops!`](@ref) before exporting promoted loops.
- `:cfg` keeps the imported form, a single `cfg` operation with one region per
  reachable basic block.

Both structured profiles use multiplexers to make irreducible control flow
reducible. They represent exception handling with `try` operations whose
handlers read incoming values from cells. If the lift cannot structure a
handler, it throws a [`LiftError`](@ref). Use `:cfg` to keep raw handlers.
"""
function structurize(code::CC.IRCode; profile::Symbol = :exits,
                     promote::Bool = profile === :single_exit)
    check_profile_args(profile, promote)
    ir = IR(code)
    profile === :cfg || lift!(ir; profile, promote)
    verify(ir; profile)
    return ir
end

"""
    code_structured(f, argtypes; profile=:exits, promote=profile === :single_exit,
                    kwargs...) -> Vector{Pair{IR, Any}}

Apply [`structurize`](@ref) to each result of `Base.code_ircode(f, argtypes; kwargs...)`.
Return one pair of IR and return type per matching method.
"""
function code_structured(@nospecialize(f), @nospecialize(argtypes = Tuple);
                         profile::Symbol = :exits, promote::Bool = profile === :single_exit,
                         kwargs...)
    return Pair{IR, Any}[structurize(code; profile, promote) => rt
                         for (code, rt) in Base.code_ircode(f, argtypes; kwargs...)]
end

# Check that each `pop_exception` remains inside its handler after lifting.
function check_pops(ir::IR)
    doms = Dict{Op, Dict{Region, Region}}()
    walk(ir) do op
        ir.op_kind[op.id] == K_JL_POP_EXCEPTION || return
        isempty(pop_problems(ir, op, doms)) ||
            throw(LiftError(ir, :exceptions, "a pop_exception is not in the handler of " *
                                             "the try it names", op))
    end
end
