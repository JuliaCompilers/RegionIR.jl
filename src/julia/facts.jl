# What inference derived for an imported function: the stored types of results and block
# arguments, lattice elements, call info and effect flags. They are the editor's to keep
# true (PLAN §3.7), as in Julia's own passes: edits are not checked against them. What an
# edit evidently makes stale goes (`drop_facts!`): a lattice element that no longer fits
# its value's type, those of results a replacement keeps, the call info of an operation
# whose operands change, and everything about an operation replaced. Nothing is inferred
# again.

# `IR_FLAG_UNUSED` says a statement's result has no use. It describes the IR rather than
# the value, so the layer does not keep it as a flag: where import finds it, it is
# recorded apart, and export sets it again only if the statement's values still have no
# use (Julia's `irinterp` deletes a removable statement so flagged, used or not). Export
# never copies it from an operation's flags.
const UNUSED_FLAG = isdefined(CC, :IR_FLAG_UNUSED) ? UInt32(CC.IR_FLAG_UNUSED) : UInt32(0)

# What the layer knows an operand to be, as a lattice element; `nothing` for absent. An
# unquoted expression that Julia evaluates in place of an argument stands for its value
# (`Compiler.argextype`); any other expression is syntax, compared as such.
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

# A consumer that converts imported IR marks the Julia layer's data, which stays (see
# `setlayer!`): `rules` is what `verify` then checks in place of Julia's type rules.
function install_layer(info::JuliaInfo, rules)
    rules === nothing && throw(ArgumentError("a conversion cannot be undone"))
    info.rules = rules
    return info
end

# A call's call info rests on its callee and operands. A replaced operation keeps
# nothing that inference or import said about the statement it was: no call info,
# terminator type, `GotoNode` origin or unused mark. (Which statement it was imported from
# stays: `imported_statement` answers for the life of the id.)
function drop_facts!(info::JuliaInfo, ir::IR, op::Op, fits::Bool)
    delete!(info.info, op)
    fits && return
    delete!(info.stmt_type, op)
    delete!(info.goto, op)
    delete!(info.unused, op)
    return
end

# A redefined value keeps no lattice element, nor the flags and unused mark of the phi
# it stood for (its location, like an operation's import origin, stays); a retyped one
# keeps a lattice element within its new type (any type: one from another type system
# is not a Julia lattice's).
function drop_facts!(info::JuliaInfo, ir::IR, v::Value, fits::Bool)
    if !fits
        delete!(info.arg_flags, v)
        delete!(info.arg_unused, v)
    end
    l = info.lattice[v]
    l === nothing && return
    T = ir.val_type[v.id]
    fits && T isa Type && CC.widenconst(l) <: T && return
    info.lattice[v] = nothing
    return
end

# The values something uses, phic tokens included (they name an upsilon, whose value
# the phic takes; a `pop_exception`'s token names a handler, not a value).
function used_values(ir::IR)
    used = falses(nvalues(ir))
    walk(ir) do op
        for o in all_words(ir, op)
            if isvalue(o)
                used[value(o).id] = true
            elseif istoken(o) && ir.op_kind[token(o).id] == K_JL_UPSILON
                foreach(v -> used[v.id] = true, results(ir, token(o)))
            end
        end
    end
    return used
end

# A block argument with one input is replaced by it (by a lift) only where the input is a
# value or plain data that claims no less than the argument: its lattice element is
# below the argument's. What Julia evaluates where it is used (a binding, a binding
# partition, an expression such as `boundscheck` or `static_parameter`) would then be
# evaluated at every use of the argument instead of once on the edge, so it is not.
function aliasable(info::JuliaInfo, ir::IR, arg::Value, input::Operand)
    isvalue(input) || isliteral(input) && in_place(info, literal(ir, input)) === nothing ||
        return false
    input == Operand(arg) && return true
    return CC.:⊑(CC.fallback_lattice, operand_lattice(info, ir, input),
                 operand_lattice(info, ir, Operand(arg)))
end

# `gc_preserve_end` must name its `gc_preserve_begin` directly (escape analysis and
# codegen look for it), so the token cannot become a phi.
carriable(info::JuliaInfo, ir::IR, v::Value) =
    !(ir.val_def[v.id] > 0 && ir.op_kind[ir.val_def[v.id]] == K_JL_GC_PRESERVE_BEGIN)

# A new token preserving the same objects: those the original one preserves stay
# preserved too, since its region is then never ended on that path (as Julia's LICM
# leaves it when it hoists a `gc_preserve_begin` out of a loop). The objects are those
# the original read: a value or plain literal is read again, and so is a binding that is
# constant over the IR's worlds; any other binding, and an expression Julia evaluates in
# place of an argument (`static_parameter`), is first evaluated into a value just before
# the original, which then preserves that value.
function rematerializable(info::JuliaInfo, ir::IR, v::Value)
    d = ir.val_def[v.id]
    d > 0 && ir.op_kind[d] == K_JL_GC_PRESERVE_BEGIN || return false
    return all(o -> isvalue(o) || isbinding(o) || isliteral(o) && evaluable(ir, o),
               words(ir, Op(d)))
end

# A literal operand that is data, or an expression that a statement of its own can
# evaluate (one whose arguments are all fields).
function evaluable(ir::IR, o::Operand)
    x = literal(ir, o)
    x isa Expr || return true
    c = get(CODECS, x.head, nothing)
    return c !== nothing && c.class == FIELDS
end

function rematerialize!(info::JuliaInfo, b::Builder, v::Value)
    ir = b.ir
    rematerializable(info, ir, v) || return nothing
    d = ir.val_def[v.id]
    def = Op(d)
    os = collect(words(ir, def))
    for (i, o) in enumerate(os)
        before_def = Builder(ir, before(def); loc = ir.op_loc[d])
        if isbinding(o) && known_constant(ir, o) === nothing
            x = value!(before_def, K_JL_VALUE, o; type = Any)
        elseif isliteral(o) && literal(ir, o) isa Expr
            e = literal(ir, o)
            x = value!(before_def, CODECS[e.head].kind, map(Literal, e.args)...;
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

# The multiplexer's dispatch: `d === k`, a builtin call that has no effect and cannot
# throw.
discriminator_test!(info::JuliaInfo, b::Builder, d::Value, k::Int) =
    value!(b, K_JL_CALL, GlobalRef(Core, :(===)), d, Literal(k); type = Bool,
           flags = ARITH_FLAGS)
