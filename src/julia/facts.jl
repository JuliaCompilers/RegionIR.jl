# Passes must preserve the types, lattice elements, call information and effect
# flags that Julia inferred. Edits discard facts known to be stale (`drop_facts!`)
# without rerunning inference. Call `redefined!` when a pass changes what an
# existing value means.

# Julia's `irinterp` can delete a removable statement marked `IR_FLAG_UNUSED`
# even if an edit has since added uses. Strip this flag on import and export.
const UNUSED_FLAG = isdefined(CC, :IR_FLAG_UNUSED) ? UInt32(CC.IR_FLAG_UNUSED) : UInt32(0)

# Mirror `Compiler.argextype` for expressions Julia evaluates at the use site.
# Other expressions represent syntax. Absent operands have no lattice element.
function operand_lattice(info::JuliaInfo, ir::IR, o::Operand)
    isvalue(o) && return lattice(ir, value(o))
    if isliteral(o)
        x = literal(ir, o)
        x isa QuoteNode && return Core.Const(x.value)
        if x isa Expr
            x.head === :static_parameter && return info.sptypes[x.args[1]::Int].typ
            x.head === :boundscheck && return Bool
        end
        l = partition_element(x)
        return l === nothing ? Core.Const(x) : l
    elseif isbinding(o)
        c = known_constant(ir, o)
        return c === nothing ? Any : Core.Const(something(c))
    end
    return nothing
end

# Keep the imported facts when `setlayer!` installs a consumer's verification rules.
function install_layer(info::JuliaInfo, rules)
    rules === nothing && throw(ArgumentError("a conversion cannot be undone"))
    info.rules = rules
    return info
end

# Changing a callee or operand invalidates the call info. Replacing the whole
# operation also invalidates the statement type and `GotoNode` origin.
function drop_facts!(info::JuliaInfo, ir::IR, op::Op, fits::Bool)
    delete!(info.info, op)
    fits && return
    ir.op_kind[op.id] == K_JL_LATESTWORLD && (info.advances_world = true)
    delete!(info.stmt_type, op)
    delete!(info.goto, op)
    return
end

# Redefining a value drops its lattice element and phi flags but preserves its
# location. Retyping it preserves the lattice element if it fits the new Julia type.
function drop_facts!(info::JuliaInfo, ir::IR, v::Value, fits::Bool)
    if !fits
        delete!(info.arg_flags, v)
    end
    l = info.lattice[v]
    l === nothing && return
    T = ir.val_type[v.id]
    fits && T isa Type && CC.widenconst(l) <: T && return
    info.lattice[v] = nothing
    return
end

# A lift can replace a block argument with its sole input if the input is at
# least as precise in Julia's lattice. Substitution must also preserve when and
# how often Julia evaluates the input. Reject expressions that would run at each
# use instead of once on the edge. Exclude all bindings and binding partitions,
# even constant ones, so the lift is independent of binding facts and branch
# conditions remain values or `Bool` literals.
function aliasable(info::JuliaInfo, ir::IR, arg::Value, input::Operand)
    if !isvalue(input)
        isliteral(input) || return false
        x = literal(ir, input)
        in_place(info, x) === nothing && !is_partition(x) || return false
    end
    input == Operand(arg) && return true
    return CC.:⊑(CC.fallback_lattice, operand_lattice(info, ir, input),
                 operand_lattice(info, ir, Operand(arg)))
end

# Escape analysis and codegen require `gc_preserve_end` to refer directly to
# `gc_preserve_begin`. Passing the token through a phi would break that link.
carriable(info::JuliaInfo, ir::IR, v::Value) =
    !(ir.val_def[v.id] > 0 && ir.op_kind[ir.val_def[v.id]] == K_JL_GC_PRESERVE_BEGIN)

# Create a fresh `gc_preserve_begin` for the same objects. As in Julia's LICM,
# the original preservation region stays open on this path. Reuse values and
# plain data directly. For a binding read or an expression such as
# `static_parameter`, evaluate it once before the original operation and have
# both operations preserve that value.
function rematerialize!(info::JuliaInfo, b::Builder, v::Value)
    ir = b.ir
    d = ir.val_def[v.id]
    d > 0 && ir.op_kind[d] == K_JL_GC_PRESERVE_BEGIN || return nothing
    def = Op(d)
    all(o -> isvalue(o) || isbinding(o) || isliteral(o) && evaluable(ir, o),
        words(ir, def)) || return nothing
    os = collect(words(ir, def))
    for (i, o) in enumerate(os)
        before_def = Builder(ir, before(def); loc = ir.op_loc[d])
        if isbinding(o) && !data_binding(ir, payload(o))
            x = value!(before_def, K_JL_VALUE, o; type = Any)
        elseif isliteral(o) && in_place(info, literal(ir, o)) === :read
            x = value!(before_def, K_JL_VALUE, o;
                       type = CC.widenconst(operand_lattice(info, ir, o)))
        elseif isliteral(o) && literal(ir, o) isa Expr
            e = literal(ir, o)
            x = value!(before_def, CODECS[e.head::Symbol].kind, map(Literal, e.args)...;
                       type = CC.widenconst(operand_lattice(info, ir, o)))
        else
            continue
        end
        os[i] = Operand(x)
        write_word!(ir, Use(def, i), os[i])
    end
    return value!(b, K_JL_GC_PRESERVE_BEGIN, os...; type = type(ir, v),
                  flags = ir.op_flags[d], loc = ir.op_loc[d])
end

# A literal expression can become a separate statement if all its arguments
# are data fields.
function evaluable(ir::IR, o::Operand)
    x = literal(ir, o)
    x isa Expr || return true
    c = get(CODECS, x.head, nothing)
    return c !== nothing && c.class == FIELDS
end

# Use the builtin `===` directly so the dispatch test is total
# (`julia_call_summary`) and independent of the binding's valid worlds.
discriminator_test!(info::JuliaInfo, b::Builder, d::Value, k::Int) =
    value!(b, K_JL_CALL, Literal(Core.:(===)), d, Literal(k); type = Bool)
