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
    args = arguments(ir, only(regions(ir, op)))
    isempty(args) && return problems           # the kind's check reports it
    T = type(ir, first(args))
    counted_type(T) ||
        push!(problems, "the induction variable's type $T is not a fixed-width integer")
    for (name, o) in zip((:lower, :upper, :step), operands(ir, op))
        isabsent(o) && continue
        S = operand_type(ir, unpack(ir, o))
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
([`IRCode`](@ref)) requires it. The use index is dropped. Refused for IR that has left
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

"""
    expand_loop!(ir, op) -> ir

Replace `scf.for` or `scf.while` `op` alone by the `core` control flow that does exactly
the same, as [`expand_loops!`](@ref) does for all of them; the loops inside it stay. A
consumer that can express some counted loops natively expands the others.
"""
function expand_loop!(ir::IR, op::Op)
    checkop(ir, op)
    k = ir.op_kind[op.id]
    k == K_SCF_FOR || k == K_SCF_WHILE ||
        throw(ArgumentError("$op is a $k, not an scf.for or scf.while"))
    return expand!(ir, [op])
end

# The operations that a token operand names.
function token_targets(ir::IR)
    named = Set{Op}()
    walk(ir) do op
        for o in all_operands(ir, op)
            istoken(o) && push!(named, token(o))
        end
    end
    return named
end

# `loops` in preorder
function expand!(ir::IR, loops::Vector{Op})
    julia_info(ir)                  # Julia semantics, which this expansion has
    isempty(loops) && return ir
    # (refused before anything changes)
    named = token_targets(ir)
    for op in loops
        # the loop and the terminators of its regions go; the rest moves
        gone = [op; [terminator(ir, r) for r in regions(ir, op)]]
        any(in(named), gone) &&
            throw(ArgumentError("cannot expand $op: a token names it or a terminator in it"))
        ir.op_kind[op.id] == K_SCF_FOR || continue
        T = type(ir, first(arguments(ir, only(regions(ir, op)))))
        counted_type(T) ||
            throw(ArgumentError("cannot expand $op: its induction variable's type $T is not a fixed-width integer"))
    end
    drop_useindex!(ir)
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

# Remove loop `op`, whose results and region arguments its replacement took over or that
# were substituted; the rest of what it held goes with it.
function retire!(ir::IR, op::Op)
    for v in results(ir, op)
        ir.val_def[v.id] == op.id && (ir.val_def[v.id] = 0)
    end
    ir.op_nres[op.id] = 0
    for r in regions(ir, op)
        filter!(v -> ir.val_def[v.id] == -r.id, ir.reg_args[r.id])
    end
    unlink!(ir, op)
    kill!(ir, op)
end

function expand_while!(ir::IR, wh::Op, subst::Dict{Value, Operand})
    test_r, after = regions(ir, wh)
    loc = ir.op_loc[wh.id]
    b = Builder(ir, before(wh); loc)
    args = collect(arguments(ir, test_r))
    lp = add!(b, K_LOOP, operands(ir, wh)...; types = Any[type(ir, v) for v in results(ir, wh)],
              regions = 1, region_args = (Any[type(ir, v) for v in args],))
    adopt_results!(ir, lp, collect(results(ir, wh)))
    body = only(regions(ir, lp))
    adopt_arguments!(ir, body, args)
    bb = Builder(ir, at_end(body); loc)
    move_body!(ir, test_r, bb)
    cond = terminator(ir, test_r)
    cloc = ir.op_loc[cond.id]
    payload = collect(operands(ir, cond))[2:end]
    iff = add!(bb, K_IF, operands(ir, cond)[1]; regions = 2, loc = cloc)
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
        add!(Builder(ir, at_end(only(regions(ir, blk)))), K_YIELD, payload[kept]...; loc = cloc)
        adopt_results!(ir, blk, bargs[kept])
    end
    move_body!(ir, after, bb)
    y = terminator(ir, after)
    add!(bb, K_CONTINUE; edges = ((entry(body), collect(operands(ir, y))),),
         loc = ir.op_loc[y.id])
    retire!(ir, wh)
end

function expand_for!(ir::IR, fo::Op)
    lower, upper, step = operands(ir, fo)[1:3]
    init = collect(operands(ir, fo))[4:end]
    body = only(regions(ir, fo))
    args = collect(arguments(ir, body))
    iv = first(args)
    T = type(ir, iv)
    less = T <: Unsigned ? Core.Intrinsics.ult_int : Core.Intrinsics.slt_int
    restypes = Any[type(ir, v) for v in results(ir, fo)]
    loc = ir.op_loc[fo.id]
    b = Builder(ir, before(fo); loc)
    y = terminator(ir, body)
    next = collect(operands(ir, y))
    yloc = ir.op_loc[y.id]

    # the loop over the body, from `b`; `test!` adds the exit test at a builder
    function counted_loop!(b, types, test_first::Bool)
        lp = add!(b, K_LOOP, lower, init...; types, regions = 1,
                  region_args = (Any[type(ir, v) for v in args],))
        lbody = only(regions(ir, lp))
        adopt_arguments!(ir, lbody, args)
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
        move_body!(ir, body, bb)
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
        adopt_results!(ir, iff, collect(results(ir, fo)))
    else
        lp = counted_loop!(b, restypes, true)
        adopt_results!(ir, lp, collect(results(ir, fo)))
    end
    retire!(ir, fo)
end
