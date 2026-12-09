# Exact expansion of `scf` loops into `core` control flow (PLAN task 5, after the shared
# expansion of IRStructurizer's counted-loop plan, §5): what export to Julia IR runs on,
# and the fallback for a consumer whose target cannot express a loop as it is.
#
#     scf.while %init { before(%a): ...; scf.condition %c, %p } { after(%b): ...; yield %n }
#   =>
#     loop %init { (%a): ...; if %c { yield } else { break %p }; <after, %b = %p>; continue %n }
#
# A counted loop becomes a loop that carries the induction variable. An inclusive one
# (`lower:step:upper`, visiting `upper`) is entered only if `lower <= upper` and tests
# for `upper` after the body, before an increment that is only made when the loop goes
# on, so no increment past `upper` is ever computed:
#
#     if upper < lower { yield %init } else {
#       loop %lower, %init { (%iv, %c): ...body...; if %iv === %upper { break %n } else { yield }
#                            continue %iv + %step, %n }
#       yield <its results> }
#
# An exclusive one tests at the top: `if %iv < %upper { yield } else { break %c }`, then
# the body, then the increment, which its contract makes representable. Comparisons
# are signed or unsigned as the induction variable's type is. The results of the loop
# operations keep their ids, and so do the region arguments and the operations moved.
#
# `exclusive_loops!` (at the end) is for a target with a counted loop of its own: it
# leaves counted loops that such a loop runs exactly and expands only the others.

# The types a counted loop counts in, which order its range: fixed-width integers. The
# bounds and the step have the induction variable's type.
counted_type(@nospecialize(T)) = T isa DataType && T <: Base.BitInteger

function for_problems(ir::IR, op::Op)
    problems = String[]
    args = arguments(ir, region(ir, op, :body))
    isempty(args) && return problems           # the kind's check reports it
    T = type(ir, first(args))
    counted_type(T) ||
        push!(problems, "the induction variable's type $T is not a fixed-width integer")
    for name in (:lower, :upper, :step)
        o = operand(ir, op, name)
        o isa Absent && continue
        S = operand_type(ir, o)
        S isa Type && T isa Type && S !== Any && T !== Any && S != T &&
            push!(problems, "`$name` has type $S, the induction variable $T")
    end
    return problems
end

const ARITH_FLAGS = UInt32((isdefined(CC, :IR_FLAGS_REMOVABLE) ? CC.IR_FLAGS_REMOVABLE : 0) |
                           (isdefined(CC, :IR_FLAG_CONSISTENT) ? CC.IR_FLAG_CONSISTENT : 0))

"""
    expand_loops!(ir) -> ir

Replace every `scf.for` and `scf.while` in `ir` by the `core` control flow that does
exactly the same (see the top of `src/julia/expand.jl`). Export to Julia IR
([`IRCode`](@ref)) requires it. Refused for IR that has left
Julia's semantics (see [`setlayer!`](@ref)).
"""
function expand_loops!(ir::IR)
    loops = Op[]
    walk(ir) do op
        k = ir.op_kind[op.id]
        (k == K_SCF_FOR || k == K_SCF_WHILE) && push!(loops, op)
    end
    return expand!(ir, loops)
end

# The operations that a token operand names.
function token_targets(ir::IR)
    named = Set{Op}()
    walk(ir) do op
        for o in all_words(ir, op)
            istoken(o) && push!(named, token(o))
        end
    end
    return named
end

# `loops` in preorder
function expand!(ir::IR, loops::Vector{Op})
    julia_semantics(ir)             # Julia semantics, which this expansion has
    isempty(loops) && return ir
    # (refused before anything changes)
    named = token_targets(ir)
    for op in loops
        # the loop and the terminators of its regions go; the rest moves
        gone = [op; [terminator(ir, r) for r in regions(ir, op)]]
        any(in(named), gone) &&
            throw(ArgumentError("cannot expand $op: a token names it or a terminator in it"))
        ir.op_kind[op.id] == K_SCF_FOR || continue
        T = type(ir, first(arguments(ir, region(ir, op, :body))))
        counted_type(T) ||
            throw(ArgumentError("cannot expand $op: its induction variable's type $T is not a fixed-width integer"))
    end
    subst = Dict{Value, Operand}()
    batch!(ir) do
        # innermost first, while the operands of each are still its own
        for op in Iterators.reverse(loops)
            ir.op_kind[op.id] == K_SCF_FOR ? expand_for!(ir, op) : expand_while!(ir, op, subst)
        end
        substitute_values!(ir, subst)
    end
    return ir
end

function jl_call!(b::Builder, @nospecialize(f), args...; type)
    return value!(b, K_JL_CALL, Literal(f), args...; type, flags = ARITH_FLAGS)
end

function expand_while!(ir::IR, wh::Op, subst::Dict{Value, Operand})
    test_r, after = regions(ir, wh)
    loc = ir.op_loc[wh.id]
    b = Builder(ir, before(wh); loc)
    args = collect(arguments(ir, test_r))
    nres = length(results(ir, wh))
    lp = add!(b, K_LOOP, words(ir, wh)...; types = Any[type(ir, v) for v in results(ir, wh)],
              regions = 1, region_args = (Any[type(ir, v) for v in args],))
    swap_bindings!(ir, completion(wh), 1:nres, completion(lp), 1:nres)
    body = region(ir, lp, :body)
    swap_bindings!(ir, entry(test_r), eachindex(args), entry(body), eachindex(args))
    bb = Builder(ir, at_end(body); loc)
    move_ops!(ir, test_r, bb)
    cond = terminator(ir, test_r)
    cloc = ir.op_loc[cond.id]
    payload = collect(words(ir, cond))[2:end]
    iff = add!(bb, K_IF, words(ir, cond)[1]; regions = 2, loc = cloc)
    then_r, else_r = regions(ir, iff)
    add!(Builder(ir, at_end(then_r)), K_YIELD; loc = cloc)
    add!(Builder(ir, at_end(else_r)), K_BREAK; edges = ((completion(lp), payload),), loc = cloc)
    # the after region's arguments are the payload
    bargs = collect(arguments(ir, after))
    kept = Int[]
    for (k, (v, o)) in enumerate(zip(bargs, payload))
        !isabsent(o) && aliasable(ir.ext, ir, v, o) ? (subst[v] = o) : push!(kept, k)
    end
    if !isempty(kept)
        blk = add!(bb, K_BLOCK; types = Any[type(ir, bargs[k]) for k in kept], regions = 1,
                   loc = cloc)
        add!(Builder(ir, at_end(region(ir, blk, :body))), K_YIELD, payload[kept]...; loc = cloc)
        swap_bindings!(ir, entry(after), kept, completion(blk), eachindex(kept))
    end
    move_ops!(ir, after, bb)
    y = terminator(ir, after)
    add!(bb, K_CONTINUE; edges = ((entry(body), collect(words(ir, y))),),
         loc = ir.op_loc[y.id])
    discard!(ir, wh)
end

# Read the operands of counted loop `fo` that the layer evaluates in place (a binding, an
# expression) into values just before it, in operand order: the loop evaluates each once,
# on entry, and its expansion or a wider counter reads a bound more than once, or later.
function materialize_operands!(ir::IR, fo::Op)
    T = type(ir, first(arguments(ir, region(ir, fo, :body))))
    b = Builder(ir, before(fo); loc = ir.op_loc[fo.id])
    for (i, o) in enumerate(collect(operands(ir, fo)))
        evaluated(ir, o) || continue
        x = value!(b, K_JL_VALUE, o; type = i <= 3 ? T : operand_type(ir, o))
        setoperand!(ir, Use(fo, i), x)
    end
end

function expand_for!(ir::IR, fo::Op)
    materialize_operands!(ir, fo)
    lower, upper, step = words(ir, fo)[1:3]
    init = collect(words(ir, fo))[4:end]
    body = region(ir, fo, :body)
    args = collect(arguments(ir, body))
    iv = first(args)
    T = type(ir, iv)
    less = T <: Unsigned ? Core.Intrinsics.ult_int : Core.Intrinsics.slt_int
    restypes = Any[type(ir, v) for v in results(ir, fo)]
    loc = ir.op_loc[fo.id]
    b = Builder(ir, before(fo); loc)
    y = terminator(ir, body)
    next = collect(words(ir, y))
    yloc = ir.op_loc[y.id]

    # the loop over the body, from `b`; `test!` adds the exit test at a builder
    function counted_loop!(b, types, test_first::Bool)
        lp = add!(b, K_LOOP, lower, init...; types, regions = 1,
                  region_args = (Any[type(ir, v) for v in args],))
        lbody = region(ir, lp, :body)
        swap_bindings!(ir, entry(body), eachindex(args), entry(lbody), eachindex(args))
        bb = Builder(ir, at_end(lbody); loc)
        # the tests are the loop's (its location), the increment is the yield's
        function exit_if!(c, on_true, vals)
            test = add!(bb, K_IF, c; regions = 2, loc)
            leave, stay = on_true ? regions(ir, test) : reverse(regions(ir, test))
            add!(Builder(ir, at_end(stay)), K_YIELD; loc)
            add!(Builder(ir, at_end(leave)), K_BREAK; edges = ((completion(lp), vals),), loc)
        end
        if test_first
            exit_if!(jl_call!(bb, less, iv, upper; type = Bool), false, args[2:end])
        end
        move_ops!(ir, body, bb)
        bb.loc = loc
        test_first || exit_if!(jl_call!(bb, Core.:(===), iv, upper; type = Bool), true, next)
        bb.loc = yloc
        iv2 = jl_call!(bb, Core.Intrinsics.add_int, iv, step; type = T)
        add!(bb, K_CONTINUE; edges = ((entry(lbody), Any[iv2; next]),), loc = yloc)
        return lp
    end

    if attributes(ir, fo).inclusive
        empty_range = jl_call!(b, less, upper, lower; type = Bool)
        iff = add!(b, K_IF, empty_range; types = restypes, regions = 2)
        then_r, else_r = regions(ir, iff)
        add!(Builder(ir, at_end(then_r)), K_YIELD, init...)
        eb = Builder(ir, at_end(else_r); loc)
        lp = counted_loop!(eb, restypes, false)
        add!(eb, K_YIELD, results(ir, lp)...)
        swap_bindings!(ir, completion(fo), eachindex(restypes), completion(iff), eachindex(restypes))
    else
        lp = counted_loop!(b, restypes, true)
        swap_bindings!(ir, completion(fo), eachindex(restypes), completion(lp), eachindex(restypes))
    end
    discard!(ir, fo)
end


## counted loops for a target's exclusive loop

# The signed type a counter of type `T` (32 bits or fewer) counts in exactly: with at
# least two more bits, it holds every element of a range of `T` and the increment past
# the last, `typemax(T) + typemax(T)` at most.
const WIDER_COUNTER = Dict{DataType, DataType}(Int8 => Int16, UInt8 => Int16,
    Int16 => Int32, UInt16 => Int32, Int32 => Int64, UInt32 => Int64)

"""
    exclusive_loops!(ir) -> ir

Lower the counted loops of `ir` for a target whose counted loop excludes its upper bound
and compares signed: Tile IR's `for`, which increments with wrap-around, and MLIR's
`scf.for`, whose behavior is undefined when the first value past the end does not fit.
Afterwards every `scf.for` is exclusive, its induction variable's type is signed, and its
last increment is representable (the exclusive contract of `scf.for`), so either loop
runs it exactly; `scf.while` is left as it is. A loop is rewritten by the first of:

- exclusive with a signed induction variable: kept;
- inclusive and signed, with a constant upper bound `u`, a constant positive step `s` and
  `u + s` representable: the bound becomes `u + 1`;
- inclusive and signed, with a unit step and a constant lower bound `c > typemin`: the
  loop counts `k` from `c - 1` below the upper bound, and the body reads `k + 1`;
- of 32 bits or fewer: the loop counts in a signed type at least two bits wider (bounds
  and step sign- or zero-extended, the upper bound plus one if inclusive), and the body
  reads the counter truncated to its type;
- the rest (a counter of 64 bits or more with a runtime start or step, an unsigned one,
  a constant range whose last increment does not fit): it is expanded into `core`
  control flow as by [`expand_loops!`](@ref), which compares unsigned counters with
  Julia's unsigned intrinsics.

So `for i in 1:n` stays a counted loop at any `n`, and no target needs a counted loop
that compares unsigned. Operands the layer evaluates in place (a binding) are read into
values just before a loop that is widened or expanded, once and in order, as the loop
reads them. What a body reads in place of its induction variable is a new operation at its
start; the loop's results, carries and the other ids stay. Running it again changes
nothing. Refused for IR that has left Julia's semantics (see [`setlayer!`](@ref)).
"""
function exclusive_loops!(ir::IR)
    julia_semantics(ir)
    fors = Op[]
    walk(op -> ir.op_kind[op.id] == K_SCF_FOR && push!(fors, op), ir)
    # (decided before anything changes: a rewrite of an outer loop changes what an inner
    # one's bounds are known to be)
    forms = [for_form(ir, op) for op in fors]
    # (expansion refuses before it changes anything)
    expand!(ir, [op for (op, (form, _)) in zip(fors, forms) if form === :expand])
    batch!(ir) do
        for (op, (form, c)) in zip(fors, forms)
            form === :shift ? shift_for!(ir, op, c) :
            form === :bound ? bound_for!(ir, op, c) :
            form === :widen ? widen_for!(ir, op) : nothing
        end
    end
    return ir
end

# The constant operand `o` holds if it is one of type `T` and reads nothing in place.
for_const(ir::IR, @nospecialize(o), ::Type{T}) where {T} =
    evaluated(ir, o) ? nothing : typed_const(ir, o, T)

# How `exclusive_loops!` lowers counted loop `op` (see there), and the constant bound the
# form rests on.
function for_form(ir::IR, op::Op)
    T = type(ir, first(arguments(ir, region(ir, op, :body))))
    counted_type(T) || return (:expand, nothing)      # which `expand!` refuses
    inclusive = attributes(ir, op).inclusive
    if T <: Signed
        inclusive || return (:keep, nothing)
        s = for_const(ir, operand(ir, op, :step), T)
        u = for_const(ir, operand(ir, op, :upper), T)
        s !== nothing && u !== nothing && s > zero(T) && !Base.add_with_overflow(u, s)[2] &&
            return (:bound, u)
        c = for_const(ir, operand(ir, op, :lower), T)
        s == one(T) && c !== nothing && c > typemin(T) && return (:shift, c)
    end
    haskey(WIDER_COUNTER, T) && return (:widen, nothing)
    return (:expand, nothing)
end

# Make the body of `fo` read what `f(iv, args...)` (or `f(args..., iv)` unless `iv_first`)
# computes where it read the induction variable `iv`, which now counts something else: what
# the layer knew about it goes.
function rebind_iv!(ir::IR, fo::Op, @nospecialize(f), args...; type, iv_first::Bool = true)
    body = region(ir, fo, :body)
    iv = first(arguments(ir, body))
    drop_facts!(ir.ext, ir, iv, false)
    b = Builder(ir, at_start(body); loc = ir.op_loc[fo.id])
    ops = iv_first ? (iv, args...) : (args..., iv)
    x = jl_call!(b, f, ops...; type)
    substitute!(ir, Dict{Value, Any}(iv => x), body)
    # (which made `x` read itself)
    setoperand!(ir, Use(defining_op(ir, x), iv_first ? 2 : 2 + length(args)), iv)
    return x
end

# A constant upper bound `u`: `u + 1`, exclusive.
function bound_for!(ir::IR, fo::Op, u)
    setoperand!(ir, Use(fo, 2), Literal(u + one(u)))
    setattributes!(ir, fo; inclusive = false)
end

# A unit step from a constant `c`: count `k` from `c - 1` below the upper bound, and give
# the body `k + 1`.
function shift_for!(ir::IR, fo::Op, c)
    setoperand!(ir, Use(fo, 1), Literal(c - one(c)))
    setattributes!(ir, fo; inclusive = false)
    rebind_iv!(ir, fo, Core.Intrinsics.add_int, Literal(one(c)); type = typeof(c))
end

# A counter of 32 bits or fewer: count in a wider signed type.
function widen_for!(ir::IR, fo::Op)
    materialize_operands!(ir, fo)
    body = region(ir, fo, :body)
    iv = first(arguments(ir, body))
    T = type(ir, iv)
    W = WIDER_COUNTER[T]
    ext = T <: Signed ? Core.Intrinsics.sext_int : Core.Intrinsics.zext_int
    b = Builder(ir, before(fo); loc = ir.op_loc[fo.id])
    function widen(o)
        c = for_const(ir, o, T)
        return c === nothing ? jl_call!(b, ext, Literal(W), o; type = W) : Literal(W(c))
    end
    lower, upper, step = (widen(operand(ir, fo, name)) for name in (:lower, :upper, :step))
    if attributes(ir, fo).inclusive
        upper = upper isa Literal ? Literal(upper.value + one(W)) :
                jl_call!(b, Core.Intrinsics.add_int, upper, Literal(one(W)); type = W)
    end
    for (i, o) in enumerate((lower, upper, step))
        setoperand!(ir, Use(fo, i), o)
    end
    setattributes!(ir, fo; inclusive = false)
    settype!(ir, iv, W)
    rebind_iv!(ir, fo, Core.Intrinsics.trunc_int, Literal(T); type = T, iv_first = false)
end
