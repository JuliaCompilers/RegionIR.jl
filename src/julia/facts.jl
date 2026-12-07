# What inference derived for an imported function: the stored types of results and block
# arguments, lattice elements, call info and effect flags. Editing treats them as claims
# (PLAN §3.6): an edit must keep them true, nothing drops them on its own, and with checks
# on, an operand that is not evidently the value it replaces, or a refinement of it, is
# refused. That check is not a proof: a value of the same type can still differ. An edit
# that changes what the function computes is made after `forget_facts!`.

# The flags that come from the source (`@inbounds`, inlining hints). Every other flag is
# something the compiler derived (effects, throw blocks, refinement hints, ..., whatever a
# Julia version adds), and goes when facts are forgotten.
const SOURCE_FLAGS = UInt32(CC.IR_FLAG_INBOUNDS | CC.IR_FLAG_INLINE | CC.IR_FLAG_NOINLINE)

# `IR_FLAG_UNUSED` says a statement's result has no use. It describes the IR rather than
# the value, so the layer does not keep it as a flag: where an operation is created with
# it (on import, or by an editor), it is recorded apart, and export sets it again only if
# the statement's values still have no use (Julia's `irinterp` deletes a removable
# statement so flagged, used or not).
const UNUSED_FLAG = isdefined(CC, :IR_FLAG_UNUSED) ? UInt32(CC.IR_FLAG_UNUSED) : UInt32(0)

function take_unused!(info::JuliaInfo, ir::IR, op::Op)
    ir.op_flags[op.id] & UNUSED_FLAG == 0 && return
    info.unused[op] = true
    ir.op_flags[op.id] &= ~UNUSED_FLAG
end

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

# Evidently the same value as `old`, or a refinement of it: its lattice element is below
# `old`'s, or once facts are forgotten and only types are claimed, its type is within
# `old`'s. An absent input may be replaced by anything, and nothing by an absent input.
function refines(info::JuliaInfo, ir::IR, new::Operand, old::Operand)
    new == old && return true
    istoken(new) && return true             # a token role has its own verification
    a, b = operand_lattice(info, ir, new), operand_lattice(info, ir, old)
    b === nothing && return true
    a === nothing && return false
    info.forgotten && return CC.widenconst(a) <: CC.widenconst(b)
    return CC.:⊑(CC.fallback_lattice, a, b)
end

# A new type for a value narrows what is claimed of it: the lattice element becomes its
# meet with the type, so no claim widens (a function argument's is the entry contract
# that the claims about the body rest on). A new operation's `IR_FLAG_UNUSED` is recorded
# apart, for export to check.
function narrow!(info::JuliaInfo, ir::IR, v::Value)
    l = info.lattice[v]
    l === nothing || (info.lattice[v] = CC.tmeet(CC.fallback_lattice, l, ir.val_type[v.id]))
end

function invalidate_facts!(info::JuliaInfo, ir::IR, ev::EditEvent)
    if ev.kind === :type
        narrow!(info, ir, ev.aux::Value)
    elseif ev.kind === :replaced
        new = ev.aux::Op
        take_unused!(info, ir, new)
        foreach(v -> narrow!(info, ir, v), results(ir, new))
    elseif ev.kind === :inserted
        take_unused!(info, ir, ev.op)
    end
    return
end

"""
    forget_facts!(ir)

Drop what inference derived for `ir`, before edits that change what it computes: every
result and block argument (not the function's arguments, nor the induction variable of
an `scf.for`, whose type orders its range) gets type `Any` (a cell's handle
`Cell{Any}`), and lattice
elements, call info and the flags the compiler derived go; the flags from the source
(`inbounds`, inlining hints) and the function's argument types, lattice elements
included, stay. Queries and export then answer from what is left; listeners hear
`:forgotten`, and `:type` for each value whose type changed. From then on
only types are claimed: an operand may be replaced by any value whose type is within
the old one's, a literal by another of its type. Nothing infers again: an editor that
knows better types sets them with [`settype!`](@ref).
"""
function forget_facts!(ir::IR)
    check_idle(ir)
    info = julia_info(ir)
    info.forgotten = true
    changed = Value[]
    function forget(v::Value)
        info.lattice[v] = nothing
        # a cell's handle stays one: what it holds is forgotten
        d = ir.val_def[v.id]
        T = d > 0 && ir.op_kind[d] == K_CELL ? Cell{Any} : Any
        ir.val_type[v.id] === T && return
        ir.val_type[v.id] = T
        push!(changed, v)
    end
    walk(ir) do op
        for v in results(ir, op)
            forget(v)
            info.arg_flags[v] &= SOURCE_FLAGS       # a phi that became a `block`'s result
        end
        for r in regions(ir, op), a in arguments(ir, r)
            # a counted loop's type orders its range: part of the operation, not a fact
            if ir.op_kind[op.id] == K_SCF_FOR && a == first(arguments(ir, r))
                info.lattice[a] = nothing
            else
                forget(a)
            end
            info.arg_flags[a] &= SOURCE_FLAGS
        end
        ir.op_flags[op.id] &= SOURCE_FLAGS
        info.info[op] = CC.NoCallInfo()
    end
    notify!(ir, EditEvent[EditEvent(:forgotten, NO_OP, nothing);
                          [EditEvent(:type, NO_OP, v) for v in changed]])
    return ir
end

# The values something uses, phic tokens included (they name an upsilon, whose value
# the phic takes; a `pop_exception`'s token names a handler, not a value).
function used_values(ir::IR)
    used = falses(nvalues(ir))
    walk(ir) do op
        for o in all_operands(ir, op)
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
# value or plain data that claims no less than the argument: a binding is read where it
# is used, and an expression Julia evaluates in place of an argument (`boundscheck`,
# `static_parameter`) is evaluated there too.
aliasable(info::JuliaInfo, ir::IR, arg::Value, input::Operand) =
    (isvalue(input) || isliteral(input) && !(literal(ir, input) isa Expr)) &&
    refines(info, ir, input, Operand(arg))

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
               operands(ir, Op(d)))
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
    os = collect(operands(ir, def))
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
        ir.operands[ir.op_opnd[d] + i] = os[i]
    end
    return value!(b, K_JL_GC_PRESERVE_BEGIN, os...; type = type(ir, v),
                  flags = ir.op_flags[d], loc = ir.op_loc[d])
end

# The multiplexer's dispatch: `d === k`, a builtin call that has no effect and cannot
# throw.
discriminator_test!(info::JuliaInfo, b::Builder, d::Value, k::Int) =
    value!(b, K_JL_CALL, GlobalRef(Core, :(===)), d, Literal(k); type = Bool,
           flags = ARITH_FLAGS)
