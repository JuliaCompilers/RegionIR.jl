# The entry points of the Julia layer.

# The operations of Julia's exception handling, which the lifts do not structure yet.
const EH_KINDS = (K_JL_ENTER, K_JL_LEAVE, K_JL_POP_EXCEPTION, K_JL_THE_EXCEPTION,
                  K_JL_UPSILON, K_JL_PHIC)

"""
    lift!(ir; islands=:forbid) -> Union{LiftStats, Nothing}

Lift imported IR (in `:cfg` form) to the `:exits` profile. Exception handling and
irreducible control flow are kept as one `cfg` island with `islands=:allow` (returning
`nothing`), and are a `LiftError` otherwise.
"""
function lift!(ir::IR; islands::Symbol = :forbid)
    check_profile_args(:exits, islands)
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
    try
        return lift_exits!(ir, cfg)
    catch err
        err isa LiftError && err.reason === :irreducible && islands === :allow && return nothing
        rethrow()
    end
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
    profile === :exits && lift!(ir; islands)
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
