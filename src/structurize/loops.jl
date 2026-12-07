# Loop analysis. In structured IR with exits, being inside a loop's region does not mean
# running repeatedly: code that follows the loop in the source may sit there when the
# loop's header dominates it (PLAN §3.5). The natural loop is what runs repeatedly.

"""
    natural_loop(ir, loop::Op) -> Set{Op}

The operations of `loop`'s natural loop: those inside its regions that are reachable from
its entry and from which a `continue` to `loop` is reachable without leaving it, the
`continue`s included. An operation that owns regions is in it if a path through its
regions is. Control follows the operations of a region in order, each region owner's
entry successors, and terminator edges, where completing an operation resumes after it.
"""
natural_loop(ir::IR, loop::Op) = last(loop_reach(ir, loop))

# The operations inside `loop` that control reaches from its entry, and those of them in
# its natural loop.
function loop_reach(ir::IR, loop::Op)
    checkop(ir, loop)
    heads = reentry_regions(ir, loop)
    isempty(heads) && throw(ArgumentError("$loop ($(ir.op_kind[loop.id])) is not a loop"))
    own = regions(ir, loop)
    inside(op::Op) = (r = ir.op_parent[op.id]; any(o -> encloses(ir, o, r), own))
    # where control goes on to; `nothing` when it leaves the function
    start_of(t::Target) = isentry(t) ? first_op(ir, entry_region(t)) :
                          iscompletion(t) ? next_op(ir, completed_op(t)) : nothing

    # forward from the entry, recording the edges between operations inside the loop
    preds = Dict{Op, Vector{Op}}()
    seen = Set{Op}()
    work = Op[]
    latches = Op[]
    function reach(from::Union{Op, Nothing}, to::Union{Op, Nothing})
        (to === nothing || !inside(to)) && return
        from === nothing || push!(get!(Vector{Op}, preds, to), from)
        to in seen || (push!(seen, to); push!(work, to))
    end
    for t in entry_successors(ir, loop)
        isentry(t) && reach(nothing, start_of(t))
    end
    while !isempty(work)
        op = pop!(work)
        k = ir.op_kind[op.id]
        if isterminator(k)
            for e in edges(ir, op)
                t = target(ir, e)
                if isentry(t) && entry_region(t) in heads
                    push!(latches, op)
                else
                    reach(op, start_of(t))
                end
            end
        elseif ownsregions(k)
            for t in entry_successors(ir, op)
                reach(op, start_of(t))
            end
        else
            reach(op, next_op(ir, op))
        end
    end

    # backward from the latches, along those edges
    result = Set{Op}(latches)
    stack = collect(result)
    while !isempty(stack)
        op = pop!(stack)
        for p in get(preds, op, Op[])
            p in result || (push!(result, p); push!(stack, p))
        end
    end
    return seen, result
end
