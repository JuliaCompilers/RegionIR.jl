# The entry points of the Julia layer.

# The operations of Julia's exception handling in `:cfg` form.
const EH_KINDS = (K_JL_ENTER, K_JL_LEAVE, K_JL_POP_EXCEPTION, K_JL_THE_EXCEPTION,
                  K_JL_UPSILON, K_JL_PHIC)

"""
    lift!(ir; profile=:exits, islands=:forbid, promote=profile === :single_exit)
        -> Union{LiftStats, Nothing}

Lift imported IR (in `:cfg` form) to `profile`, `:exits` or `:single_exit`. Irreducible
control flow is made reducible with multiplexers (counted in `LiftStats.muxes`), whose
dispatch tests a discriminator: for `:exits` only such input gets one; `:single_exit`
also routes multi-entry continuations, multi-exit loops and the exits of each try
through multiplexers. Exception handling becomes `try`s and cells (see
src/structurize/exceptions.jl and src/julia/exceptions.jl). With `islands=:allow`,
irreducible control flow, and exception handling the lift cannot structure, are kept as
one `cfg` island (returning `nothing`); otherwise they are a [`LiftError`](@ref), and
`ir` is left as it was. With `promote`, which only `:single_exit` takes, its loops then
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
    a = CFGBlocks(ir, cfg)
    check_terminators(ir, a; handlers = true)
    reducible = isreducible(a)
    !reducible && islands === :allow && return nothing
    if eh !== nothing
        if profile === :exits
            islands === :allow && return nothing
            throw(LiftError(ir, :exceptions, "exception handling is not lifted to :exits yet", eh))
        end
        # on a copy, so that a shape the lift cannot structure leaves `ir` as it was
        # (and with `islands = :allow` one `cfg` island)
        work = copy_ir(ir)
        st = try
            batch!(work) do
                prepare_handlers!(work, cfg)
                st = lift_single!(work, cfg)
                check_pops(work)
                promote && ((st.whiles, st.fors) = promote_loops!(work))
                st
            end
        catch err
            err isa LiftError && err.reason === :exceptions && islands === :allow || rethrow()
            return nothing
        end
        compact!(work)
        # (the copy has no use index: one the caller had is built again)
        has_useindex(ir) && useindex!(work)
        transplant!(ir, work)
        return st
    end
    st = batch!(ir) do
        if profile === :single_exit
            st = lift_single!(ir, cfg)
            promote && ((st.whiles, st.fors) = promote_loops!(ir))
            return st
        end
        muxes = 0
        reducible || (muxes = make_reducible!(ir, cfg))
        st = lift_exits!(ir, cfg)
        st.muxes = muxes
        st
    end
    compact!(ir)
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
discriminator. Exception handling becomes `try`s, whose handlers read what crosses into
them from cells, under `:single_exit`; under `:exits` it cannot be lifted yet. Exception
handling the lift cannot structure is a [`LiftError`](@ref). With `islands=:allow`, a
function with irreducible control flow, or with exception handling that is not lifted,
stays one unstructured `cfg` island instead.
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

# Every `pop_exception` where Julia keeps the state it restores (see `pop_problems`).
function check_pops(ir::IR)
    doms = Dict{Op, Dict{Region, Region}}()
    walk(ir) do op
        ir.op_kind[op.id] == K_JL_POP_EXCEPTION || return
        isempty(pop_problems(ir, op, doms)) ||
            throw(LiftError(ir, :exceptions, "a pop_exception ends up where the state it " *
                                             "restores is not kept", op))
    end
end
