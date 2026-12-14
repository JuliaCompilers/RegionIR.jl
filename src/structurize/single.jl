# Build single-exit control flow in place using IRStructurizer's CFGToSCF
# walk. Normalization gives every branch at most one continuation and each
# loop one entry, one latch and at most one exit.
#
# Move each block's operations into the current region. Follow an ordinary
# branch to the next block. At a structured construct, walk each nested
# region and resume at the continuation, if any.
#
# * For an `if`, each arm contains the blocks dominated by its successor if
#   the branch is that successor's sole forward predecessor. Otherwise the
#   arm is empty. The arms yield the continuation's arguments as `if` results.
#   A continuation outside this region belongs to the enclosing `if`.
# * A loop header becomes a `loop` initialized by the entry edge. The latch
#   supplies the `continue` values. An exit becomes a `break` carrying values
#   defined inside the loop and used outside it. Uses after the loop read
#   its results.
# * A terminator that installs a handler starts a `try`. Walk the protected
#   body and handler separately. The continuation's arguments become `try`
#   results. Exit the protected body with `yield`, or with `break` from an
#   `if` arm or a nested handler. The handler ends like an `if` arm.
#
# Block arguments keep their IDs when they become results or loop arguments.
# For a sole incoming edge, substitute its values wherever `aliasable` allows.
# Bind the rest with a `block` that yields them, as in the exits lift.

struct MergeInfo
    block::Int
    args::Vector{Value}
end

struct LoopFrame
    header::Int
    blocks::Set{Int}
    op::Op
    escapes::Vector{Value}
end

# Track the protected body and continuation (0 if absent) of the current `try`.
struct TryFrame
    op::Op
    cont::Int
    body::Set{Int}
end

mutable struct SingleLift
    ir::IR
    g::BlockGraph
    subst::Dict{Value, Operand}
    wrap::Op
    frames::Vector{LoopFrame}       # active loops, outermost first
    trys::Vector{TryFrame}          # active protected bodies, outermost first
    bound::Set{Int}                 # blocks whose arguments already became `try` results
    stats::LiftStats
end

"""
    lift_single!(ir, cfg, H=nothing) -> LiftStats

Normalize `cfg` and replace it with single-exit structured control flow.
Pass the handlers collected by `take_handlers!` as `H`, or `nothing` if there
are none.

Blocks must be flat and end in a branch between blocks, a `yield`, an exit
or, with `H`, a terminator that installs a handler. Explicit breaks to `cfg`
are unsupported. A [`LiftError`](@ref) from these initial checks leaves `ir`
unchanged.
"""
function lift_single!(ir::IR, cfg::Op, H::Union{Handlers, Nothing} = nothing)
    checkop(ir, cfg)
    ir.op_kind[cfg.id] == K_CFG || throw(ArgumentError("$cfg is not a cfg operation"))
    check_terminators(ir, CFGBlocks(ir, cfg); handlers = H === nothing ? () : keys(H.tokens))
    for r in regions(ir, cfg), op in ops(ir, r)
        ownsregions(ir.op_kind[op.id]) &&
            throw(LiftError(ir, :unsupported, "the single-exit lift takes flat blocks only", op))
        isterminator(ir.op_kind[op.id]) && isexplicit(ir, op) &&
            any(e -> target(ir, e) == completion(cfg), edges(ir, op)) &&
            throw(LiftError(ir, :unsupported, "a block breaks out of the cfg", op))
    end
    stats = LiftStats()
    batch!(ir) do
        stats.muxes = normalize_single_exit!(ir, cfg, H)
        g = BlockGraph(ir, cfg, H)
        S = SingleLift(ir, g, Dict{Value, Operand}(), NO_OP, LoopFrame[], TryFrame[],
                       Set{Int}(), stats)
        completes = !isempty(results(ir, cfg)) ||
                    any(r -> ir.op_kind[terminator(ir, r).id] == K_YIELD, g.blocks)
        b = Builder(ir, before(cfg); loc = ir.op_loc[cfg.id])
        if completes
            nres = length(results(ir, cfg))
            S.wrap = add!(b, K_BLOCK; regions = 1)
            move_bindings!(ir, completion(cfg), 1:nres, completion(S.wrap))
            b = Builder(ir, at_end(region(ir, S.wrap, :body)); loc = b.loc)
        else
            # The CFG never completes, so its replacement ends the enclosing region.
            foreach(op -> discard!(ir, op), collect_after(ir, cfg))
            b = Builder(ir, at_end(ir.op_parent[cfg.id]); loc = b.loc)
        end
        region!(S, 1, Set(1:length(g.blocks)), b, nothing, nothing)
        r_end = resolve(ir, b.pos)[1]
        substitute_values!(ir, S.subst)
        discard!(ir, cfg)
        end_region!(ir, r_end, b)
    end
    return stats
end


# Walk from `entry` within `blocks` and return the last block visited.
# The caller supplies a terminator if the walk leaves the region open.
function region!(S::SingleLift, entry::Int, blocks::Set{Int}, b::Builder,
                 merge::Union{Nothing, MergeInfo}, loop::Union{Nothing, LoopFrame})
    ir, g = S.ir, S.g
    current = entry
    last = entry
    while current !== nothing && current in blocks
        last = current
        bind_one_pred!(S, current, b)
        if (loop === nothing || current != loop.header) && haskey(g.loops, current) &&
           issubset(g.loops[current], blocks)
            x = emit_loop!(S, current, b)
            x === nothing && return last
            for bb in g.loops[current]
                x in g.succs[bb] && (last = bb)
            end
            current = advance!(S, last, x, blocks, b, loop)
            continue
        end
        r = g.blocks[current]
        move_ops!(ir, r, b)
        t = terminator(ir, r)
        k = ir.op_kind[t.id]
        if g.eh !== nothing && haskey(g.eh.tries, current)
            next = emit_try!(S, current, b)
            (next === nothing || !(next in blocks)) && return last
            current = next
        elseif k == K_BR
            current = advance!(S, current, only(g.succs[current]), blocks, b, loop)
        elseif k == K_CONDBR
            next = emit_branch!(S, current, blocks, merge, loop, b)
            next === nothing && return last
            current = advance!(S, current, next, blocks, b, loop)
        elseif k == K_YIELD
            # The wrapper takes over the results of the CFG.
            add!(b, K_BREAK; edges = ((completion(S.wrap), collect(words(ir, t))),),
                 loc = ir.op_loc[t.id])
            return last
        else
            move_ops!(ir, t, nothing, b)
            return last
        end
    end
    return last
end

# A backedge becomes a `continue` carrying the edge operands. A loop exit
# becomes a `break` carrying escaping values. Return the next block or
# `nothing` when the walk ends.
function advance!(S::SingleLift, src::Int, dst::Int, blocks::Set{Int}, b::Builder,
                  loop::Union{Nothing, LoopFrame})
    ir, g = S.ir, S.g
    # An edge from a protected body to its continuation completes the `try`.
    if !isempty(S.trys) && (f = S.trys[end]; dst == f.cont && src in f.body)
        e = first(edges_between(g, src, dst))
        args = collect(edge_words(ir, e))
        transfer_to!(S, b, f.op, args, ir.op_loc[e.op.id], ir.op_flags[e.op.id])
        return nothing
    end
    if loop !== nothing
        if dst == loop.header
            e = only(edges_between(g, src, dst))
            args = collect(edge_words(ir, e))
            add!(b, K_CONTINUE; edges = ((entry(region(ir, loop.op, :body)), args),),
                 loc = ir.op_loc[e.op.id], flags = ir.op_flags[e.op.id])
            count_args!(S, args)
            return nothing
        elseif !(dst in loop.blocks)
            e = first(edges_between(g, src, dst))
            add!(b, K_BREAK; edges = ((completion(loop.op), loop.escapes),),
                 loc = ir.op_loc[e.op.id], flags = ir.op_flags[e.op.id])
            S.stats.branch_slots += length(loop.escapes)
            return nothing
        end
    end
    return dst in blocks ? dst : nothing
end

function count_args!(S::SingleLift, args)
    S.stats.branch_slots += length(args)
    S.stats.absent += count(x -> x isa Absent || x isa Operand && isabsent(x), args)
end

# The entry block can receive its inputs directly from `cfg`.
function bind_one_pred!(S::SingleLift, x::Int, b::Builder)
    ir, g = S.ir, S.g
    r = g.blocks[x]
    args = collect(arguments(ir, r))
    (isempty(args) || x in S.bound) && return
    if x == 1
        isempty(g.preds[x]) || return
        init = collect(words(ir, owner(ir, r)))
        loc = b.loc
    else
        length(g.preds[x]) == 1 || return
        edge = only(edges_between(g, only(g.preds[x]), x))
        init = collect(edge_words(ir, edge))
        loc = ir.op_loc[edge.op.id]
    end
    bind_inputs!(ir, S.subst, S.stats, r, args, init, loc, b)
end

## Loops

function emit_loop!(S::SingleLift, h::Int, b::Builder)
    ir, g = S.ir, S.g
    body_blocks = g.loops[h]
    exits = Edge[]
    for x in sort!(collect(body_blocks)), (e, s) in zip(g.edges[x], g.succs[x])
        s in body_blocks || push!(exits, e)
    end
    length(exits) <= 1 ||
        error("internal error: the loop at $(g.blocks[h]) has $(length(exits)) exit edges")
    xdst = isempty(exits) ? nothing : entry_region(target(ir, only(exits)))
    x = xdst === nothing ? nothing : g.index[xdst]
    # The loop header can also be the entry of the CFG.
    outside = [p for p in g.preds[h] if !(p in body_blocks)]
    if h == 1 && isempty(outside)
        init = collect(words(ir, owner(ir, g.blocks[h])))
    else
        length(outside) == 1 ||
            error("internal error: the loop at $(g.blocks[h]) has $(length(outside)) entry edges")
        init = collect(edge_words(ir, only(edges_between(g, only(outside), h))))
    end
    S.stats.init_slots += length(init)
    S.stats.absent += count(isabsent, init)
    # Find loop definitions used outside the loop or on the exit edge.
    defs = defined_in(ir, g, body_blocks)
    escapes = Value[]
    note(o) = isvalue(o) && haskey(defs, value(o)) && !(value(o) in escapes) &&
              push!(escapes, value(o))
    for y in 1:length(g.blocks)
        y in body_blocks && continue
        for (op, i) in block_words(ir, g.blocks[y])
            note(word(ir, op, i))
        end
    end
    isempty(exits) || foreach(note, edge_words(ir, only(exits)))
    # Pending breaks from enclosing loops also count as outside uses.
    for f in S.frames, v in f.escapes
        haskey(defs, v) && !(v in escapes) && push!(escapes, v)
    end
    args = collect(arguments(ir, g.blocks[h]))
    loc = loc_of_block(ir, g.blocks[h], b.loc)
    lp = add!(b, K_LOOP, init...; types = Any[type(ir, v) for v in escapes], regions = 1, loc)
    S.stats.loops += 1
    body = region(ir, lp, :body)
    move_bindings!(ir, entry(g.blocks[h]), eachindex(args), entry(body))
    # Rewrite outside uses to read the loop results.
    res = Dict(zip(escapes, results(ir, lp)))
    if !isempty(res)
        for y in 1:length(g.blocks)
            y in body_blocks && continue
            for (op, i) in block_words(ir, g.blocks[y])
                o = word(ir, op, i)
                isvalue(o) && haskey(res, value(o)) &&
                    write_word!(ir, Use(op, i), Operand(res[value(o)]))
            end
        end
        # Edit the exit edge in place. Its target may be a header whose
        # arguments have already moved to an enclosing loop.
        if !isempty(exits)
            e = only(exits)
            for p in edge_slots(ir, e)
                o = all_words(ir, e.op)[p]
                isvalue(o) && haskey(res, value(o)) &&
                    write_word!(ir, Use(e.op, p), Operand(res[value(o)]))
            end
        end
        # Update pending breaks before emitting the enclosing loops' exits.
        for f in S.frames, (k, v) in enumerate(f.escapes)
            haskey(res, v) && (f.escapes[k] = res[v])
        end
    end
    frame = LoopFrame(h, body_blocks, lp, escapes)
    bb = Builder(ir, at_end(body); loc)
    push!(S.frames, frame)
    region!(S, h, body_blocks, bb, nothing, frame)
    pop!(S.frames)
    end_region!(ir, body, bb)
    return x
end

## Branches

function emit_branch!(S::SingleLift, x::Int, blocks::Set{Int},
                      outer::Union{Nothing, MergeInfo}, loop::Union{Nothing, LoopFrame},
                      b::Builder)
    ir, g = S.ir, S.g
    t = terminator(ir, g.blocks[x])
    (e1, e2), (s1, s2) = g.edges[x], g.succs[x]
    then_b, else_b = branch_arms(g, s1, s2, blocks)
    entries, _ = branch_continuation(g, x, then_b, else_b,
                                     loop === nothing ? nothing : (loop.header, loop.blocks))
    merge = length(entries) == 1 ? only(entries) : nothing
    inside = merge !== nothing && merge in blocks
    info = inside && !haskey(g.loops, merge) && !isempty(arguments(ir, g.blocks[merge])) ?
           MergeInfo(merge, collect(arguments(ir, g.blocks[merge]))) : nothing
    sub = inside ? info : outer
    types = sub === nothing ? Any[] : Any[type(ir, v) for v in sub.args]
    loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
    # Build the arms first. Their yields determine which results we need.
    iff = add!(b, K_IF, words(ir, t)[1]; regions = 2, loc, flags)
    S.stats.ifs += 1
    then_r, else_r = regions(ir, iff)
    arm!(S, then_r, s1, e1, x, then_b, sub, loop)
    arm!(S, else_r, s2, e2, x, else_b, sub, loop)
    if inside && info !== nothing
        move_bindings!(ir, entry(g.blocks[merge]), eachindex(info.args), completion(iff))
        return merge
    elseif inside
        return merge
    elseif sub !== nothing
        # Forward results to the enclosing continuation. If neither arm
        # supplies a value, leave its slot absent in the enclosing yield.
        ys = [terminator(ir, r) for r in (then_r, else_r)
              if ir.op_kind[terminator(ir, r).id] == K_YIELD]
        live = [any(y -> !isabsent(words(ir, y)[k]), ys) for k in eachindex(types)]
        all(live) || foreach(y -> drop_words!(ir, y, findall(!, live)), ys)
        foreach(k -> add_slot!(ir, completion(iff), types[k]), findall(live))
        res = results(ir, iff)
        vals = Any[live[k] ? res[count(live[1:k])] : Absent() for k in eachindex(types)]
        add!(b, K_YIELD, vals...; loc)
        count_args!(S, vals)
    end
    return nothing
end

# Lift the arm reached by edge `e`. If the walk leaves it open, yield
# the operands of the outgoing edge to the continuation.
function arm!(S::SingleLift, r::Region, dst::Int, e::Edge, x::Int, arm::Set{Int},
              merge::Union{Nothing, MergeInfo}, loop::Union{Nothing, LoopFrame})
    ir, g = S.ir, S.g
    b = Builder(ir, at_end(r); loc = ir.op_loc[e.op.id])
    if isempty(arm)
        # A direct edge to the loop boundary or continuation needs only a terminator.
        if loop !== nothing && (dst == loop.header || !(dst in loop.blocks))
            if dst == loop.header
                args = collect(edge_words(ir, e))
                add!(b, K_CONTINUE; edges = ((entry(region(ir, loop.op, :body)), args),))
                count_args!(S, args)
            else
                add!(b, K_BREAK; edges = ((completion(loop.op), loop.escapes),))
                S.stats.branch_slots += length(loop.escapes)
            end
            return
        end
        vals = merge !== nothing && merge.block == dst ? collect(edge_words(ir, e)) :
               merge !== nothing ? Any[Absent() for _ in merge.args] : Any[]
        add!(b, K_YIELD, vals...)
        count_args!(S, vals)
        return
    end
    last = region!(S, dst, arm, b, merge, loop)::Int
    terminator(ir, r) === nothing || return
    if merge === nothing
        add!(b, K_YIELD)
        return
    end
    # Prefer the last visited block when looking for the edge to the continuation.
    cands = pushfirst!(sort!(collect(arm)), last)
    k = findfirst(y -> merge.block in g.succs[y], cands)
    vals = k === nothing ? Any[Absent() for _ in merge.args] :
        collect(edge_words(ir, first(edges_between(g, cands[k], merge.block))))
    add!(b, K_YIELD, vals...)
    count_args!(S, vals)
end

# A region ending in an operation that never completes still needs a terminator.
end_region!(ir::IR, r::Region, b::Builder) =
    terminator(ir, r) === nothing && unreachable!(b)

## Exception handlers

# Use `yield` directly inside `op` and `break` from a nested region.
function transfer_to!(S::SingleLift, b::Builder, op::Op, args, loc, flags)
    ir = S.ir
    r, _, _ = resolve(ir, b.pos)
    if ir.reg_owner[r.id] == op
        add!(b, K_YIELD, args...; loc, flags)
    else
        add!(b, K_BREAK; edges = ((completion(op), args),), loc, flags)
    end
    count_args!(S, args)
end

# Lift the `try` installed at the end of block `x`. Return its continuation
# or `nothing` if neither the body nor the handler can complete.
function emit_try!(S::SingleLift, x::Int, b::Builder)
    ir, g = S.ir, S.g
    ti = g.eh.tries[x]
    E = ti.enter
    K = ti.cont
    kargs = K == 0 ? Value[] : collect(arguments(ir, g.blocks[K]))
    loc, flags = ir.op_loc[E.id], ir.op_flags[E.id]
    op = add!(b, K_TRY, words(ir, E)...; regions = ti.handler == 0 ? 1 : 2, loc, flags)
    S.stats.trys += 1
    retoken!(ir, g.eh.handlers, E, op)
    rs = regions(ir, op)
    push!(S.trys, TryFrame(op, K, ti.R))
    bb = Builder(ir, at_end(rs[1]); loc)
    region!(S, ti.body, ti.R, bb, nothing, nothing)
    end_region!(ir, rs[1], bb)
    pop!(S.trys)
    if ti.handler != 0
        hb = Builder(ir, at_end(rs[2]); loc)
        merge = K == 0 ? nothing : MergeInfo(K, kargs)
        last = region!(S, ti.handler, ti.H, hb, merge, nothing)
        if terminator(ir, rs[2]) === nothing && K != 0 && K in g.succs[last]
            args = collect(edge_words(ir, first(edges_between(g, last, K))))
            add!(hb, K_YIELD, args...)
            count_args!(S, args)
        end
        end_region!(ir, rs[2], hb)
    end
    K == 0 && return nothing
    # Every incoming edge to K now supplies the corresponding `try` results.
    move_bindings!(ir, entry(g.blocks[K]), eachindex(kargs), completion(op))
    push!(S.bound, K)
    return K
end
