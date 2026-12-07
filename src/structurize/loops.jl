# Loop analysis. In structured IR with exits, being inside a loop's region does not mean
# running repeatedly: code that follows the loop in the source may sit there when the
# loop's header dominates it (PLAN §3.5). The natural loop is what runs repeatedly.

"""
    natural_loop(ir, loop::Op) -> Set{Op}

The operations of `loop`'s natural loop, those that run repeatedly. A latch is a transfer
back to the entry of one of its regions whose first operation, the latch's header,
dominates it. For a `loop`, a latch is a `continue`; for a loop whose regions hand
control back to themselves through their owner, such as `scf.for` and `scf.while`, it is
a `yield` or `scf.condition`. The natural loop holds, for each latch that control
reaches from the loop's entry, its header and the operations inside the loop's regions
from which the latch is reachable without leaving them or passing through the header,
the latch included. An operation that owns regions is in it if a path through its
regions is. Control follows the operations of a region in order, each region owner's
entry successors, and terminator edges, where completing an operation resumes after it.
An operation that neither names regions for `continue` nor hands control from its
regions back around to one of them is not a loop; a loop none of whose latches control
reaches has an empty natural loop.
"""
natural_loop(ir::IR, loop::Op) = last(loop_reach(ir, loop))

# The operations inside `loop` that control reaches from its entry, and those of them in
# its natural loop.
function loop_reach(ir::IR, loop::Op)
    checkop(ir, loop)
    isloop(ir, loop) || throw(ArgumentError("$loop ($(ir.op_kind[loop.id])) is not a loop"))
    own = regions(ir, loop)
    heads = reentry_regions(ir, loop)
    inside(op::Op) = (r = ir.op_parent[op.id]; any(o -> encloses(ir, o, r), own))
    # where control goes on to; `nothing` when it leaves the function
    start_of(t::Target) = isentry(t) ? first_op(ir, entry_region(t)) :
                          iscompletion(t) ? next_op(ir, completed_op(t)) : nothing

    # forward from the entry, recording the edges between operations inside the loop and
    # the transfers that may go back into one of its regions: a `continue` to one it names
    # for re-entry, or a terminator that hands control back to its owner (`yield`), which
    # sends it to the entry of one of its regions
    preds = Dict{Op, Vector{Op}}()
    succs = Dict{Op, Vector{Op}}()
    seen = Set{Op}()
    work = Op[]
    entries = Tuple{Op, Region}[]
    function reach(from::Union{Op, Nothing}, to::Union{Op, Nothing})
        (to === nothing || !inside(to)) && return
        if from !== nothing
            push!(get!(Vector{Op}, preds, to), from)
            push!(get!(Vector{Op}, succs, from), to)
        end
        to in seen || (push!(seen, to); push!(work, to))
    end
    starts = Op[]
    for t in entry_successors(ir, loop)
        isentry(t) || continue
        o = start_of(t)
        o === nothing || push!(starts, o)
        reach(nothing, o)
    end
    while !isempty(work)
        op = pop!(work)
        k = ir.op_kind[op.id]
        if isterminator(k)
            for e in edges(ir, op)
                t = target(ir, e)
                if isentry(t) && entry_region(t) in own &&
                   (entry_region(t) in heads || !isexplicit(ir, op))
                    push!(entries, (op, entry_region(t)))
                end
                reach(op, start_of(t))
            end
        elseif ownsregions(k)
            for t in entry_successors(ir, op)
                reach(op, start_of(t))
            end
        else
            reach(op, next_op(ir, op))
        end
    end

    # the latches: those transfers into the entry of a region whose first operation, the
    # latch's header, dominates them (from the loop's entry): they close a cycle
    # (the loop's only start dominates whatever is reached, as for a `loop`'s body or an
    # `scf.for`'s; otherwise the dominators are computed)
    idom = nothing
    function dominates(h::Op, x::Op)
        starts == [h] && return true
        idom === nothing && (idom = op_dominators(starts, succs, preds))
        haskey(idom, h) || return false
        while true
            x == h && return true
            x == NO_OP && return false
            x = idom[x]
        end
    end
    latches = Dict{Op, Vector{Op}}()       # per header
    for (op, r) in entries
        h = first_op(ir, r)
        h !== nothing && dominates(h, op) && push!(get!(Vector{Op}, latches, h), op)
    end

    # for each header, backward from its latches to it, along those edges
    result = Set{Op}()
    for (h, ls) in latches
        inloop = Set{Op}([h; ls])
        stack = filter(!=(h), ls)
        while !isempty(stack)
            for p in get(preds, pop!(stack), Op[])
                p in inloop || (push!(inloop, p); push!(stack, p))
            end
        end
        union!(result, inloop)
    end
    return seen, result
end

# Whether control can come back into a region of `loop` from inside it, judged from its
# region-owner interface: it names regions for `continue`, or its regions' `yield`s lead
# from one of them back to itself through its regions' entries.
function isloop(ir::IR, loop::Op)
    isempty(reentry_regions(ir, loop)) || return true
    own = collect(regions(ir, loop))
    next = [Int[k for t in region_successors(ir, loop, r) if isentry(t)
                for k in findall(==(entry_region(t)), own)] for r in own]
    # a cycle among them: depth first, 1 on the path, 2 done
    state = zeros(Int, length(own))
    for s in eachindex(own)
        state[s] == 0 || continue
        stack = [(s, 1)]
        state[s] = 1
        while !isempty(stack)
            i, k = stack[end]
            if k > length(next[i])
                state[i] = 2
                pop!(stack)
                continue
            end
            stack[end] = (i, k + 1)
            j = next[i][k]
            state[j] == 1 && return true
            state[j] == 0 && (state[j] = 1; push!(stack, (j, 1)))
        end
    end
    return false
end

# The immediate dominator of each operation reached from `starts` along `succs` (Cooper,
# Harvey and Kennedy): `NO_OP` stands for the entry that leads to every start.
function op_dominators(starts::Vector{Op}, succs::Dict{Op, Vector{Op}},
                       preds::Dict{Op, Vector{Op}})
    order = Op[]
    visited = Set{Op}()
    for r in starts
        r in visited && continue
        push!(visited, r)
        stack = [(r, 1)]
        while !isempty(stack)
            x, i = stack[end]
            ss = get(succs, x, Op[])
            if i <= length(ss)
                stack[end] = (x, i + 1)
                y = ss[i]
                y in visited || (push!(visited, y); push!(stack, (y, 1)))
            else
                push!(order, x)
                pop!(stack)
            end
        end
    end
    reverse!(order)
    rpo = Dict{Op, Int}(x => i for (i, x) in enumerate(order))
    rpo[NO_OP] = 0
    idom = Dict{Op, Op}(NO_OP => NO_OP)
    isstart = Set(starts)
    function intersect(a, b)
        while a != b
            while rpo[a] > rpo[b]; a = idom[a]; end
            while rpo[b] > rpo[a]; b = idom[b]; end
        end
        return a
    end
    changed = true
    while changed
        changed = false
        for x in order
            new = x in isstart ? NO_OP : nothing
            for p in get(preds, x, Op[])
                haskey(idom, p) || continue
                new = new === nothing ? p : intersect(p, new)
            end
            if new !== nothing && get(idom, x, nothing) != new
                idom[x] = new
                changed = true
            end
        end
    end
    return idom
end
