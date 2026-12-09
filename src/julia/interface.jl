# The entry points of the Julia layer.

# The operations of Julia's exception handling in `:cfg` form.
const EH_KINDS = (K_JL_ENTER, K_JL_LEAVE, K_JL_POP_EXCEPTION, K_JL_THE_EXCEPTION,
                  K_JL_UPSILON, K_JL_PHIC)

"""
    lift!(ir; profile=:exits, promote=profile === :single_exit) -> LiftStats

Lift imported IR (in `:cfg` form) to `profile`, `:exits` or `:single_exit`. Irreducible
control flow is made reducible with multiplexers (counted in `LiftStats.muxes`), whose
dispatch tests a discriminator: for `:exits` only such input gets one; `:single_exit`
also routes multi-entry continuations, multi-exit loops and the exits of each try
through multiplexers. Exception handling becomes `try`s and cells (see
src/structurize/exceptions.jl and src/julia/exceptions.jl); under `:exits`, a value
defined in a protected body and read after its `try` leaves through the try's results
(counted in `LiftStats.try_carries`). Exception handling a lift cannot structure is a
[`LiftError`](@ref), found while lifting: `ir` is then partly lifted, and only good for
diagnosis. With `promote`, which only `:single_exit` takes, its loops then become
`scf.while` and `scf.for` where that is proved to do the same ([`promote_loops!`](@ref)).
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
        H = eh === nothing ? nothing : prepare_handlers!(ir, cfg)
        if profile === :single_exit
            st = lift_single!(ir, cfg, H)
        else
            muxes = 0
            reducible || (muxes = make_reducible!(ir, cfg))
            st = lift_exits!(ir, cfg, H)
            st.muxes = muxes
        end
        eh === nothing || check_pops(ir)
        promote && ((st.whiles, st.fors) = promote_loops!(ir))
        st
    end
    compact!(ir)
    return st
end

"""
    structurize(code::IRCode; profile=:exits, promote=profile === :single_exit) -> IR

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
them from cells. Exception handling the lift cannot structure is a
[`LiftError`](@ref) (a caller that can take the `:cfg` form instead asks for it).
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

[`structurize`](@ref) the result of `Base.code_ircode(f, argtypes; kwargs...)`: one `IR`
and return type per matching method.
"""
function code_structured(@nospecialize(f), @nospecialize(argtypes = Tuple);
                         profile::Symbol = :exits, promote::Bool = profile === :single_exit,
                         kwargs...)
    return Pair{IR, Any}[structurize(code; profile, promote) => rt
                         for (code, rt) in Base.code_ircode(f, argtypes; kwargs...)]
end

# Every `pop_exception` in the handler of its try (see `pop_problems`).
function check_pops(ir::IR)
    doms = Dict{Op, Dict{Region, Region}}()
    walk(ir) do op
        ir.op_kind[op.id] == K_JL_POP_EXCEPTION || return
        isempty(pop_problems(ir, op, doms)) ||
            throw(LiftError(ir, :exceptions, "a pop_exception is not in the handler of " *
                                             "the try it names", op))
    end
end
