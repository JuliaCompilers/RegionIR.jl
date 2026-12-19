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
        return literal_lattice(info, literal(ir, o))
    elseif isbinding(o)
        c = known_constant(ir, o)
        return c === nothing ? Any : Core.Const(something(c))
    end
    return nothing
end

function literal_lattice(info::JuliaInfo, @nospecialize(x))
    x isa QuoteNode && return Core.Const(x.value)
    if x isa Expr
        x.head === :static_parameter && return info.sptypes[x.args[1]::Int].typ
        x.head === :boundscheck && return Bool
    end
    l = partition_element(x)
    return l === nothing ? Core.Const(x) : l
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

# Copied code keeps the inference results of its source, so it must run under the
# same semantics, in worlds where those results hold, and on operands at least as
# precise as the values they replace. It also leaves the frame it was inferred in.
# Within one IR, a consumer's rules installed by `setlayer!` define what a
# substitution must preserve.
function check_clone(dinfo::JuliaInfo, sinfo::JuliaInfo, dst::IR, src::IR, ops, map)
    if dst !== src
        julia_semantics(src)
        julia_semantics(dst)
        @static if VERSION >= v"1.12-"
            sw, dw = sinfo.valid_worlds, dinfo.valid_worlds
            sw !== nothing && dw !== nothing && sw.min_world <= dw.min_world &&
                dw.max_world <= sw.max_world ||
                throw(ArgumentError("the destination's worlds $dw are not within the " *
                                    "source's worlds $sw; use the same `world` for " *
                                    "`IR(JuliaInfo, argtypes; world)` and " *
                                    "`code_structured(f, types; world)`"))
        end
        (advances_world(src, sinfo) || advances_world(dst, dinfo)) &&
            throw(ArgumentError("cannot clone between IRs once either advances the world"))
        for op in ops
            check_frame(src, sinfo, op)
        end
    end
    dinfo.rules === nothing || return
    for (v, x) in map
        # Julia rejects some constant bindings in value positions.
        x isa GlobalRef &&
            throw(ArgumentError("substitute $x for $v reads a binding; pass its value as a Literal"))
        evaluated(dst, x) &&
            throw(ArgumentError("substitute $(repr(x)) for $v is evaluated where it is used"))
        l = x isa Value ? lattice(dst, x) : literal_lattice(dinfo, x.value)
        CC.:⊑(CC.fallback_lattice, l, lattice(src, v)) ||
            throw(ArgumentError("substitute $(repr(x)) for $v is less precise " *
                                "($l, not $(lattice(src, v)))"))
    end
end

check_clone(::Nothing, ::JuliaInfo, dst::IR, src::IR, ops, map) =
    throw(ArgumentError("cannot clone Julia code into an IR without Julia semantics; " *
                        "create it with `IR(JuliaInfo, argtypes)`"))

const K_JL_STATIC_PARAMETER = Kind(:julia, :static_parameter)
const K_JL_BOUNDSCHECK = Kind(:julia, :boundscheck)
# Julia instantiates foreign call signatures in the environment of the function.
const SIGNATURE_KINDS = (Kind(:julia, :foreigncall), Kind(:julia, :cfunction))

# Static parameters, and a bounds check that follows the caller's setting, refer
# to the frame of the function they were inferred in.
function check_frame(src::IR, info::JuliaInfo, op::Op)
    k = src.op_kind[op.id]
    if k == K_JL_STATIC_PARAMETER || k in SIGNATURE_KINDS && !isempty(info.sptypes) ||
       any(o -> isliteral(o) && frame_expr(literal(src, o)), all_words(src, op))
        throw(ArgumentError("cannot move $op ($k) out of its function, whose static " *
                            "parameters it uses"))
    end
    k == K_JL_BOUNDSCHECK && src.op_nopnd[op.id] == 0 &&
        throw(ArgumentError("cannot move $op out of its function, whose caller's bounds " *
                            "checking it follows"))
end

substituted(cl, op::Op) =
    any(o -> isvalue(o) && !(payload(o) in cl.defs) && haskey(cl.map, value(o)),
        all_words(cl.src, op))

frame_expr(@nospecialize(x)) =
    x isa Expr && (x.head === :static_parameter || x.head === :boundscheck && isempty(x.args) ||
                   any(frame_expr, x.args))

# Copy facts only onto new definitions. Call info stays valid because each
# substitution is at least as precise as the operand it replaces. After
# `setlayer!` nothing checks that, so drop it as `setoperand!` does.
function copy_facts!(dinfo::JuliaInfo, sinfo::JuliaInfo, cl)
    checked = dinfo.rules === nothing
    for (s, d) in cl.ops
        haskey(sinfo.info, s) && (checked || !substituted(cl, s)) &&
            (dinfo.info[d] = sinfo.info[s])
        haskey(sinfo.stmt_type, s) && (dinfo.stmt_type[d] = sinfo.stmt_type[s])
        haskey(sinfo.goto, s) && (dinfo.goto[d] = sinfo.goto[s])
    end
    for id in cl.defs
        v = Value(id)
        d = cl.map[v]::Value
        l = sinfo.lattice[v]
        l === nothing || (dinfo.lattice[d] = l)
        haskey(sinfo.arg_flags, v) && (dinfo.arg_flags[d] = sinfo.arg_flags[v])
        cl.src === cl.dst && haskey(sinfo.arg_loc, v) && (dinfo.arg_loc[d] = sinfo.arg_loc[v])
    end
end
