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
