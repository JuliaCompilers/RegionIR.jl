# The entry points of the Julia layer.

"""
    structurize(code::IRCode; profile=:cfg) -> IR

Import `code` and bring it to `profile`, verifying the result. Only `:cfg`, the imported
form, exists so far.
"""
function structurize(code::CC.IRCode; profile::Symbol = :cfg)
    profile === :cfg || throw(ArgumentError("profile :$profile is not implemented yet"))
    ir = IR(code)
    verify(ir)
    return ir
end

"""
    code_structured(f, argtypes; profile=:cfg, kwargs...) -> Vector{Pair{IR, Any}}

[`structurize`](@ref) the result of `Base.code_ircode(f, argtypes; kwargs...)`: one `IR`
and return type per matching method.
"""
function code_structured(@nospecialize(f), @nospecialize(argtypes = Tuple);
                         profile::Symbol = :cfg, kwargs...)
    return Pair{IR, Any}[structurize(code; profile) => rt
                         for (code, rt) in Base.code_ircode(f, argtypes; kwargs...)]
end
