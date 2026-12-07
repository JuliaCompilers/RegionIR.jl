# The entry points of the Julia layer.

# The operations of Julia's exception handling, which the lifts do not structure yet.
const EH_KINDS = (K_JL_ENTER, K_JL_LEAVE, K_JL_POP_EXCEPTION, K_JL_THE_EXCEPTION,
                  K_JL_UPSILON, K_JL_PHIC)

"""
    lift!(ir; profile=:exits, islands=:forbid, promote=profile === :single_exit)
        -> Union{LiftStats, Nothing}

Lift imported IR (in `:cfg` form) to `profile`, `:exits` or `:single_exit`. With
`islands=:allow`, exception handling and irreducible control flow are kept as one `cfg`
island (returning `nothing`). Otherwise exception handling is a `LiftError`, and
irreducible control flow is made reducible with multiplexers (counted in
`LiftStats.muxes`), whose dispatch tests a discriminator: for `:exits` only such input
gets one; `:single_exit` also routes multi-entry continuations and multi-exit loops
through multiplexers. With `promote`, which only `:single_exit` takes, its loops then
become `scf.while` and `scf.for` where that is proved to do the same
([`promote_loops!`](@ref)).
"""
function lift!(ir::IR; profile::Symbol = :exits, islands::Symbol = :forbid,
               promote::Bool = profile === :single_exit)
    check_profile_args(profile, islands, promote)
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
    if profile === :single_exit
        st = lift_single!(ir, cfg)
        promote && ((st.whiles, st.fors) = promote_loops!(ir))
        return st
    end
    muxes = 0
    if !a.reducible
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
    structurize(code::IRCode; profile=:exits, islands=:forbid,
                promote=profile === :single_exit) -> IR

Import `code` and bring it to `profile`, verifying the result:

- `:exits` (the default): structured control flow whose exits stay exits: `break` to the
  completion of any enclosing operation, `continue` to any enclosing loop, `return`
  anywhere.
- `:single_exit`: structured control flow every region of which is left only through its
  owner (`yield` to it, `continue` and `break` to the nearest loop, `return` outside
  loops). With `promote` (the default for it), loops become `scf.for` and `scf.while`
  where that is proved to do the same; export needs [`expand_loops!`](@ref) then.
- `:cfg`: the imported form, one `cfg` operation with a block per basic block.

Irreducible control flow is made reducible first, with multiplexers that dispatch on a
discriminator. Exception handling cannot be lifted yet: it is a [`LiftError`](@ref).
With `islands=:allow`, a function with either stays one unstructured `cfg` island
instead.
"""
function structurize(code::CC.IRCode; profile::Symbol = :exits, islands::Symbol = :forbid,
                     promote::Bool = profile === :single_exit)
    check_profile_args(profile, islands, promote)
    ir = IR(code)
    profile === :cfg || lift!(ir; profile, islands, promote)
    verify(ir; profile, islands)
    return ir
end

"""
    code_structured(f, argtypes; profile=:exits, islands=:forbid,
                    promote=profile === :single_exit, kwargs...) -> Vector{Pair{IR, Any}}

[`structurize`](@ref) the result of `Base.code_ircode(f, argtypes; kwargs...)`: one `IR`
and return type per matching method.
"""
function code_structured(@nospecialize(f), @nospecialize(argtypes = Tuple);
                         profile::Symbol = :exits, islands::Symbol = :forbid,
                         promote::Bool = profile === :single_exit, kwargs...)
    return Pair{IR, Any}[structurize(code; profile, islands, promote) => rt
                         for (code, rt) in Base.code_ircode(f, argtypes; kwargs...)]
end
