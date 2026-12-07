# The entry points of the Julia layer.

# The operations of Julia's exception handling, which the lifts do not structure yet.
const EH_KINDS = (K_JL_ENTER, K_JL_LEAVE, K_JL_POP_EXCEPTION, K_JL_THE_EXCEPTION,
                  K_JL_UPSILON, K_JL_PHIC)

"""
    lift!(ir; profile=:exits, islands=:forbid) -> Union{LiftStats, Nothing}

Lift imported IR (in `:cfg` form) to `profile`, `:exits` or `:single_exit`. With
`islands=:allow`, exception handling and irreducible control flow are kept as one `cfg`
island (returning `nothing`). Otherwise exception handling is a `LiftError`, and
irreducible control flow is made reducible with multiplexers (counted in
`LiftStats.muxes`), whose dispatch tests a discriminator: for `:exits` only such input
gets one; `:single_exit` also routes multi-entry continuations and multi-exit loops
through multiplexers.
"""
function lift!(ir::IR; profile::Symbol = :exits, islands::Symbol = :forbid)
    check_profile_args(profile, islands)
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
    if eh !== nothing
        islands === :allow && return nothing
        throw(LiftError(ir, :exceptions, "exception handling is not lifted yet", eh))
    end
    a = CFGAnalysis(ir, cfg)
    check_terminators(ir, a)
    !a.reducible && islands === :allow && return nothing
    profile === :single_exit && return lift_single!(ir, cfg)
    muxes = 0
    if !a.reducible
        islands === :allow && return nothing
        drop_useindex!(ir)
        ir.sealing += 1             # hold back the events of half-done edits
        try
            muxes = make_reducible!(ir, cfg)
        finally
            ir.sealing -= 1
            empty!(ir.pending)
        end
    end
    st = lift_exits!(ir, cfg)
    st.muxes = muxes
    return st
end

"""
    structurize(code::IRCode; profile=:exits, islands=:forbid) -> IR

Import `code` and bring it to `profile`, verifying the result:

- `:exits` (the default): structured control flow whose exits stay exits: `break` to the
  completion of any enclosing operation, `continue` to any enclosing loop, `return`
  anywhere. Irreducible control flow and
  exception handling cannot be lifted yet: with `islands=:allow` the function stays one
  unstructured `cfg` island, otherwise they are a [`LiftError`](@ref).
- `:cfg`: the imported form, one `cfg` operation with a block per basic block.
"""
function structurize(code::CC.IRCode; profile::Symbol = :exits, islands::Symbol = :forbid)
    check_profile_args(profile, islands)
    ir = IR(code)
    profile === :cfg || lift!(ir; profile, islands)
    verify(ir; profile, islands)
    return ir
end

"""
    code_structured(f, argtypes; profile=:exits, islands=:forbid, kwargs...) -> Vector{Pair{IR, Any}}

[`structurize`](@ref) the result of `Base.code_ircode(f, argtypes; kwargs...)`: one `IR`
and return type per matching method.
"""
function code_structured(@nospecialize(f), @nospecialize(argtypes = Tuple);
                         profile::Symbol = :exits, islands::Symbol = :forbid, kwargs...)
    return Pair{IR, Any}[structurize(code; profile, islands) => rt
                         for (code, rt) in Base.code_ircode(f, argtypes; kwargs...)]
end
