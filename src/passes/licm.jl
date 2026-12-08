# Loop-invariant code motion over any IR whose kinds describe their effects
# (`register_kind!`'s summary) and whose owners describe their transfers, after LLVM's and
# MLIR's LICM. A loop is an operation whose regions can be entered again (`isloop`).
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
    writes = nothing        # the memory classes in the loop, with their operations
    moved = 0
    for r in regions(ir, lp), op in collect(ops(ir, r))
        invariant(ir, op, lp) || continue
        m = effect_summary(ir, op).memory
        if m !== :none
            writes === nothing && (writes = loop_memory(ir, lp))
            mine = (m, kindinfo(ir.op_kind[op.id]).dialect)
            any(((x, c),) -> x != op && conflict(mine, c), writes) && continue
        end
        move!(ir, op, before(lp))
        moved += 1
    end
    return moved
end

# Whether `op`, in a region of `lp`, could run once before it instead.
function invariant(ir::IR, op::Op, lp::Op)
    isterminator(ir.op_kind[op.id]) && return false
    ir.op_regions[op.id] == 0 || return false
    s = effect_summary(ir, op)
    s.speculatable && s.repeatable || return false
    for o in all_operands(ir, op)
        if isvalue(o)
            d = def(ir, value(o))
            r = d isa ResultOf ? ir.op_parent[d.op.id] : d.region
            any(lr -> encloses(ir, lr, r), regions(ir, lp)) && return false
        elseif istoken(o) || !evaluated_once(ir, o)
            return false
        end
    end
    return true
end

# The operations that touch memory while `lp` runs, with their class and dialect: `lp`
# itself (what it does on entry and between its regions) and everything in its regions.
function loop_memory(ir::IR, lp::Op)
    out = Tuple{Op, Tuple{Symbol, Symbol}}[]
    add(op) = (m = effect_summary(ir, op).memory;
               m === :none || push!(out, (op, (m, kindinfo(ir.op_kind[op.id]).dialect))))
    add(lp)
    foreach(r -> walk(add, ir, r), regions(ir, lp))
    return out
end
