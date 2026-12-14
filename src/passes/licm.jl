"""
    licm!(ir) -> Int

Move loop-invariant operations immediately before their loops. Return the number of
moves. The pass visits loops innermost first and revisits each loop until no further
operations can move. A loop is an operation that can reenter its regions.

The pass considers operations directly in a loop's regions. It skips terminators,
operations with nested regions and operations with token operands. All operands must
be available before the loop. Memory accesses must be compatible with the loop and
all operations inside it (see [`interferes`](@ref)).

[`effects`](@ref) must mark the operation as speculatable, since the loop might run
zero times, and repeatable, since one evaluation must serve every iteration. Custom
dialects supply these properties through their effect summaries. In imported Julia
IR, candidates include total intrinsics, `===`, reads of bits fields of immutable
objects, and value statements for literals and constants. Every operand must be
an SSA value or data. A global binding qualifies as data only if it is constant and
reading it has no observable effects throughout the IR's world range.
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

# Visit nested loops before their enclosing loop.
function collect_loops!(out::Vector{Op}, ir::IR, r::Region)
    for op in ops(ir, r)
        ir.op_regions[op.id] == 0 && continue
        foreach(sub -> collect_loops!(out, ir, sub), regions(ir, op))
        isloop(ir, op) && push!(out, op)
    end
    return out
end

function hoist!(ir::IR, lp::Op)
    classes = nothing       # compute memory classes only if a candidate needs them
    moved = 0
    for r in regions(ir, lp), op in ops(ir, r)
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

# Return the candidate's effects if its operands and evaluation permit hoisting.
# The caller checks for conflicting memory accesses.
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
