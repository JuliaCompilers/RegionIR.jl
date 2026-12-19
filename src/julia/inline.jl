# Inline a structured Julia function by copying its body and turning its returns
# into the value of the copy.
#
# A `return` at the end of the body gives the value directly. An `if` whose arms
# all end by returning or never complete, followed by `unreachable`, becomes an
# `if` with one result that each returning arm yields. This applies through any
# depth of such `if`s, as the `:single_exit` lift produces for `c ? x : y`. Any
# other return would need its continuation guarded, which this does not do.

const HANDLER_KINDS = (K_TRY, K_CELL, K_CELL_SET, K_CELL_GET, EH_KINDS...)

"""
    inline!(b, src, args) -> Union{Value, Literal}

Insert the body of the function `src` at the position of builder `b` and return the
value it returns. `args` supplies one operand per argument of `src`, starting with the
function itself. Each must be a `Value` of `b.ir`, a `Literal` that requires no
evaluation (see [`evaluated`](@ref)) or a binding to a constant that reads silently,
which is passed as its value. Each must be at least as precise as the inferred argument
(see [`lattice`](@ref)), since `src` may have been optimized for it. `src` is left
unchanged.

Both IRs need Julia semantics. Create the destination with
`IR(JuliaInfo, argtypes; world)` if it was not imported, and infer the callee in the same
world with `code_structured(f, types; world)`. Its world range must contain the
destination's, but that alone does not show that dispatch in the destination's world
selects the same method, nor that both used the same method tables. The caller
establishes both. The copies keep their inference facts and flags and take the builder's
source location.

The callee may return from the end of its body and from `if` arms that all return or
never complete, as `:single_exit` produces for `x > 0 ? x : -x`. The returning `if`s
then yield the value, so no return is left. An `unreachable` stays where it is, which
`:single_exit` allows only outside loops. `inline!` throws an `ArgumentError` without
changing `b.ir` for a callee that

- returns elsewhere, such as from one arm of an `if` whose other arm continues,
- never returns,
- has a `break` that completes one of the returning `if`s,
- handles exceptions (`try`, cells or Julia's handler operations),
- refers to its static parameters, or propagates the caller's bounds checking
  (see [`clone!`](@ref)).
"""
function inline!(b::Builder, src::IR, args)
    dst = b.ir
    dst === src && throw(ArgumentError("inline! copies a function into another IR"))
    dst.ext isa JuliaInfo ||
        throw(ArgumentError("cannot inline Julia code into an IR without Julia semantics; " *
                            "create it with `IR(JuliaInfo, argtypes)`"))
    info = julia_semantics(src)
    params = arguments(src, ROOT)
    args = anyvec(args)
    length(args) == length(params) ||
        throw(ArgumentError("the function takes $(length(params)) arguments including " *
                            "itself, but got $(length(args))"))
    args = Any[inline_argument(dst, x) for x in args]
    check_handlers(src)
    plan = Dict{Op, Any}()
    return_type!(plan, src, info, ROOT) === nothing &&
        throw(ArgumentError("the function never returns"))
    check_no_breaks(src, plan)
    cl = Cloner(b, src, Dict{Value, Any}(zip(params, args)), ops(src, ROOT))
    x = inline_region!(cl, b, ROOT, plan)
    finish!(cl)
    return x
end

function check_handlers(src::IR)
    walk(src) do op
        k = src.op_kind[op.id]
        k in HANDLER_KINDS &&
            throw(ArgumentError("cannot inline $k at $op: exception handling is not supported"))
    end
end

# A returning `if` gains a result, and the code after it is dropped, so no other
# transfer may complete it.
function check_no_breaks(src::IR, plan::Dict{Op, Any})
    walk(src) do op
        row = src.op_edges[op.id]
        for k in 1:src.op_nedges[op.id]
            t = src.edge_target[row + k]
            iscompletion(t) && haskey(plan, Op(t.id)) &&
                throw(ArgumentError("cannot inline the if at $(Op(t.id)), which $op " *
                                    "completes as well as returning"))
        end
    end
end

# Return the type of the values that region `r` returns, or `nothing` if it never
# completes. Record each returning `if` with its result type in `plan`. Such an `if`
# never completes, so the terminator after it, often a `yield`, is dead.
function return_type!(plan::Dict{Op, Any}, src::IR, info::JuliaInfo, r::Region)
    t = terminator(src, r)
    k = src.op_kind[t.id]
    p = prev_op(src, t)
    tail = p !== nothing && src.op_kind[p.id] == K_IF && isempty(results(src, p)) &&
           returns_within(src, p)
    for op in ops(src, r)
        (op == t || tail && op == p) && break
        returns_within(src, op) && throw(ArgumentError(
            "cannot inline the return in $op: a return must end the function or every " *
            "arm of `if`s that end it"))
    end
    if tail
        T = nothing
        for arm in regions(src, p)
            S = return_type!(plan, src, info, arm)
            S === nothing || (T = T === nothing ? S : Union{T, S})
        end
        plan[p] = T
        return T
    elseif k == K_RETURN
        return CC.widenconst(operand_lattice(info, src, words(src, t)[1]))
    elseif k == K_UNREACHABLE
        return nothing
    end
    throw(ArgumentError("cannot inline the return in $(owner(src, r)): one arm of an " *
                        "`if` returns and another continues"))
end

# A call's callee is often a constant binding. Pass its value, as Julia rejects some
# bindings where the callee uses its argument.
function inline_argument(dst::IR, @nospecialize(x))
    x isa Union{Value, Literal} && return x
    x isa GlobalRef && literal_repair(dst, x) && return Literal(something(known_constant(dst, x)))
    throw(ArgumentError("an argument must be a Value, a Literal or a constant binding " *
                        "that is read silently, not $(repr(x))"))
end

function returns_within(src::IR, op::Op)
    found = false
    for r in regions(src, op)
        walk(o -> found |= src.op_kind[o.id] == K_RETURN, src, r)
    end
    return found
end

function inline_region!(cl::Cloner, b::Builder, r::Region, plan::Dict{Op, Any})
    src, dst = cl.src, cl.dst
    t = terminator(src, r)
    for op in ops(src, r)
        op == t && break
        T = get(plan, op, nothing)
        if T === nothing
            clone_op!(cl, b, op)
            continue
        end
        new = emit!(b, K_IF, Any[copied(cl, words(src, op)[1])], Any[T]; regions = 2,
                    flags = src.op_flags[op.id])
        cl.ops[op] = new
        for (arm, d) in zip(regions(src, op), regions(dst, new))
            cl.regions[arm] = d
            ab = Builder(dst, at_end(d); loc = b.loc)
            x = inline_region!(cl, ab, arm, plan)
            x === nothing || emit!(ab, K_YIELD, Any[x])
        end
        return result(dst, new)
    end
    src.op_kind[t.id] == K_RETURN || (clone_op!(cl, b, t); return nothing)
    o = words(src, t)[1]
    w = copied(cl, o)
    isvalue(w) && return value(w)
    if isliteral(w)
        x = literal(dst, w)
        evaluated(dst, Literal(x)) || return Literal(x)
    end
    T = CC.widenconst(operand_lattice(julia_info(src), src, o))
    return value!(b, K_JL_VALUE, w; type = T)
end

function copied(cl::Cloner, o::Operand)
    w, pending = clone_word(cl, o)
    pending && error("a returned value is defined after its use")
    return w
end
