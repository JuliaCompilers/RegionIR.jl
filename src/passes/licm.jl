# Loop-invariant code motion over any IR whose kinds describe their effects (`effects`)
# and whose owners describe their transfers, after LLVM's and MLIR's LICM. A loop is an
# operation whose regions can be entered again (`isloop`).
# Loops are visited innermost first; an operation directly in a loop's regions moves to
# just before the loop when it may run where it did not (speculatable: the loop may not
# run at all), one evaluation serves every iteration (repeatable), every operand is
# defined before the loop, and nothing the loop does (the loop itself or anything in its
# regions) may write what it reads (`interferes`; an operation whose memory order is
# carried by its operands, `:ordered`, is then held by those operands). An operation
# that moves can let the ones after it move too; a loop is visited again until nothing
# moves.

"""
    licm!(ir) -> Int

Move loop-invariant operations out of loops (see the top of `src/passes/licm.jl`).
Returns how many moved.

It moves what [`effects`](@ref) says is speculatable and repeatable. Of Julia's
statements as imported, the speculatable ones are total intrinsics, `===`, reads of a
bits field of an immutable object, and value statements of literals and constants, all
of them only where every operand is a value or data (a binding the Julia layer proves
constant and silent over the IR's worlds); a consumer's own kinds move as their
summaries say (cuTile's).
"""
function licm!(ir::IR)
    loops = Op[]
    collect_loops!(loops, ir, ROOT)
    n = 0
    batch!(ir) do
        for lp in loops
            while true
                moved = hoist!(ir, lp)
                moved == 0 && break
                n += moved
            end
        end
    end
    return n
end

# The loops in `r`, innermost first.
function collect_loops!(out::Vector{Op}, ir::IR, r::Region)
    for op in ops(ir, r)
        ir.op_regions[op.id] == 0 && continue
        foreach(sub -> collect_loops!(out, ir, sub), regions(ir, op))
        isloop(ir, op) && push!(out, op)
    end
    return out
end

function hoist!(ir::IR, lp::Op)
    classes = nothing       # the memory classes of the loop and what it holds
    moved = 0
    for r in regions(ir, lp), op in collect(ops(ir, r))
        s = invariant(ir, op, lp)
        s === nothing && continue
        m = s.memory
        if m !== :none
            classes === nothing && (classes = memory_classes(ir, lp))
            mine = (m, kindinfo(ir.op_kind[op.id]).dialect)
            any(c -> conflict(mine, c), classes) && continue
        end
        move!(ir, op, before(lp))
        moved += 1
    end
    return moved
end

# The effects of `op`, in a region of `lp`, if it could run once before it instead;
# otherwise `nothing`.
function invariant(ir::IR, op::Op, lp::Op)
    isterminator(ir.op_kind[op.id]) && return nothing
    ir.op_regions[op.id] == 0 || return nothing
    s = effects(ir, op)
    s.speculatable && s.repeatable || return nothing
    for o in all_words(ir, op)
        if isvalue(o)
            r = def_region(ir, value(o))
            any(lr -> encloses(ir, lr, r), regions(ir, lp)) && return nothing
        elseif istoken(o)
            return nothing
        end
    end
    return s
end
