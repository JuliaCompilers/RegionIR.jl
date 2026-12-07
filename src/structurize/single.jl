# The single-exit lift (PLAN §3.8): IRStructurizer's CFGToSCF walk, ported to run on a
# `cfg` operation normalized by `normalize.jl`, building the structured operations in
# place. Every region it builds is left only through its owner: an `if`'s arms yield
# its results, a loop is continued or broken out of from its own body or through `if`
# arms, and a function returns from its body or an `if` arm outside any loop.
#
# The walk goes through a region's blocks in order. A block's operations move into the
# region being built; its terminator decides what follows:
#
# - a branch to the next block of the region continues the walk there;
# - a conditional branch becomes an `if`. Each arm is the blocks its successor
#   dominates if it is the successor's one forward predecessor, else empty. The
#   continuation (the one block the edges leaving the branch and its arms reach;
#   normalization made it unique) is where the walk goes on; its arguments become the
#   `if`'s results, which each arm yields. A continuation outside the region (the
#   enclosing `if`'s) makes the `if` yield the enclosing one's values instead;
# - a loop header (normalization gave it one entry edge and one latch) becomes a
#   `loop` entered with its entry edge's values and continued with the latch's; its one
#   exit edge becomes a `break`. The loop's results are the values defined in it that
#   are used after it, which every exit dominates (the latch made them its arguments if
#   the loop had several exits), and the uses after the loop read the results.
# - a block whose terminator installs a handler becomes a `try` (see `exceptions.jl`):
#   its body is the walk of the protected body's blocks, its handler that of the
#   handler region's, and its results the arguments of its continuation, where the walk
#   goes on. An edge into the continuation from the protected body is a `yield` to the
#   try, or a `break` to it from an `if` arm or an inner try's handler; the handler
#   region ends where it reaches the continuation, as an `if` arm does.
#
# A block with one predecessor edge has its arguments replaced by that edge's values
# where the layer allows it (`aliasable`), else defined by a `block` that yields them,
# as in the exits lift. Block arguments that become results or loop-body arguments keep
# their ids.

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

# A try being built: its op, its continuation K (0 if none) and protected body R.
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
    frames::Vector{LoopFrame}       # the loops being built, outermost first
    trys::Vector{TryFrame}          # the trys being built, outermost first
    stats::LiftStats
end

"""
    lift_single!(ir, cfg) -> LiftStats

Normalize `cfg` (`normalize_single_exit!`) and replace it by single-exit structured
control flow (see the top of this file). The blocks must end in branches between them,
`yield` or exits, which is checked first: a [`LiftError`](@ref) leaves `ir` unchanged.
"""
function lift_single!(ir::IR, cfg::Op)
    checkop(ir, cfg)
    check_idle(ir)
    ir.op_kind[cfg.id] == K_CFG || throw(ArgumentError("$cfg is not a cfg operation"))
    check_terminators(ir, CFGAnalysis(ir, cfg); handlers = true)
    for r in regions(ir, cfg), op in ops(ir, r)
        ownsregions(ir.op_kind[op.id]) &&
            throw(LiftError(ir, :unsupported, "the single-exit lift takes flat blocks only", op))
        # a value that may not cross a transfer, used in another block, may have to be
        # evaluated again there (`localize_uncarriable!`)
        for v in results(ir, op)
            carriable(ir.ext, ir, v) || rematerializable(ir.ext, ir, v) ||
                !used_elsewhere(ir, cfg, r, v) ||
                throw(LiftError(ir, :unsupported, "$v may not cross a transfer, and the " *
                                "layer cannot evaluate it again", op))
        end
        isterminator(ir.op_kind[op.id]) && isexplicit(ir, op) &&
            any(e -> target(ir, e) == completion(cfg), edges(ir, op)) &&
            throw(LiftError(ir, :unsupported, "a block breaks out of the cfg", op))
    end
    drop_useindex!(ir)
    empty!(ir.domcache)
    stats = LiftStats()
    ir.sealing += 1
    try
        H = take_handlers!(ir, cfg)
        stats.muxes = normalize_single_exit!(ir, cfg, H)
        g = BlockGraph(ir, cfg, H)
        S = SingleLift(ir, g, Dict{Value, Operand}(), NO_OP, LoopFrame[], TryFrame[], stats)
        completes = !isempty(results(ir, cfg)) ||
                    any(r -> ir.op_kind[terminator(ir, r).id] == K_YIELD, g.blocks)
        b = Builder(ir, before(cfg); loc = ir.op_loc[cfg.id])
        if completes
            S.wrap = add!(b, K_BLOCK; types = Any[type(ir, v) for v in results(ir, cfg)],
                          regions = 1)
            adopt_results!(ir, S.wrap, collect(results(ir, cfg)))
            ir.op_nres[cfg.id] = 0
            b = Builder(ir, at_end(only(regions(ir, S.wrap))); loc = b.loc)
        end
        region!(S, 1, Set(1:length(g.blocks)), b, nothing, nothing)
        r_end = resolve(ir, b.pos)[1]
        completes && end_region!(ir, r_end, b)
        substitute_values!(ir, S.subst)
        for r in regions(ir, cfg)
            filter!(v -> ir.val_def[v.id] == -r.id, ir.reg_args[r.id])
        end
        tail = completes ? Op[] : collect_after(ir, cfg)
        unlink!(ir, cfg)
        kill!(ir, cfg)
        for op in tail
            unlink!(ir, op)
            kill!(ir, op)
        end
        completes || end_region!(ir, r_end, Builder(ir, at_end(r_end); loc = b.loc))
    finally
        ir.sealing -= 1
        empty!(ir.pending)
    end
    notify!(ir, :restructured, NO_OP)
    return stats
end

# Whether a block of `cfg` other than `r` reads `v`.
function used_elsewhere(ir::IR, cfg::Op, r::Region, v::Value)
    for b in regions(ir, cfg)
        b == r && continue
        for (op, i) in block_words(ir, b)
            o = word(ir, op, i)
            isvalue(o) && value(o) == v && return true
        end
    end
    return false
end

# Walk the blocks of `blocks` from `entry`, building at `b`; returns the last block
# walked. The region may be left without a terminator, for the caller to end.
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
        move_body!(ir, r, b)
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
            # the `cfg` completes
            add!(b, K_BREAK; edges = ((completion(S.wrap), collect(operands(ir, t))),),
                 loc = ir.op_loc[t.id])
            return last
        else
            unlink!(ir, t)
            link!(ir, t, b.pos)
            advance!(b, t)
            return last
        end
    end
    return last
end

# Go on from block `src` to `dst`: a back edge to the loop's header is a `continue`
# with the edge's values and an edge out of the loop a `break` with its escaping
# values (both end the walk: `nothing`); otherwise `dst` if it is in the region.
function advance!(S::SingleLift, src::Int, dst::Int, blocks::Set{Int}, b::Builder,
                  loop::Union{Nothing, LoopFrame})
    ir, g = S.ir, S.g
    # an exit of a protected body completes its try
    if !isempty(S.trys) && (f = S.trys[end]; dst == f.cont && src in f.body)
        e = first(edges_between(g, src, dst))
        args = collect(arguments(ir, e))
        transfer_to!(S, b, f.op, args, ir.op_loc[e.op.id], ir.op_flags[e.op.id])
        return nothing
    end
    if loop !== nothing
        if dst == loop.header
            e = only(edges_between(g, src, dst))
            args = collect(arguments(ir, e))
            add!(b, K_CONTINUE; edges = ((entry(only(regions(ir, loop.op))), args),),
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

# A block with arguments and one predecessor edge (or the cfg's entry): its arguments
# take that edge's values.
function bind_one_pred!(S::SingleLift, x::Int, b::Builder)
    ir, g = S.ir, S.g
    r = g.blocks[x]
    args = collect(arguments(ir, r))
    isempty(args) && return
    if x == 1
        isempty(g.preds[x]) || return
        init = collect(operands(ir, owner(ir, r)))
        edge = NO_EDGE_
    else
        length(g.preds[x]) == 1 || return
        edge = only(edges_between(g, only(g.preds[x]), x))
        init = collect(arguments(ir, edge))
    end
    kept = Int[]
    for (k, (v, o)) in enumerate(zip(args, init))
        if !isabsent(o) && aliasable(ir.ext, ir, v, o)
            S.subst[v] = o
            S.stats.aliased += 1
        else
            push!(kept, k)
        end
    end
    isempty(kept) && return
    loc = edge == NO_EDGE_ ? b.loc : ir.op_loc[edge.op.id]
    blk = add!(b, K_BLOCK; types = Any[type(ir, args[k]) for k in kept], regions = 1, loc)
    add!(Builder(ir, at_end(only(regions(ir, blk)))), K_YIELD, init[kept]...; loc)
    adopt_results!(ir, blk, args[kept])
    S.stats.retaining += 1
    S.stats.retained += length(kept)
    S.stats.absent += count(isabsent, init[kept])
end

## loops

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
    # its entry
    outside = [p for p in g.preds[h] if !(p in body_blocks)]
    if h == 1 && isempty(outside)
        init = collect(operands(ir, owner(ir, g.blocks[h])))
    else
        length(outside) == 1 ||
            error("internal error: the loop at $(g.blocks[h]) has $(length(outside)) entry edges")
        init = collect(arguments(ir, only(edges_between(g, only(outside), h))))
    end
    S.stats.init_slots += length(init)
    S.stats.absent += count(isabsent, init)
    # the values defined in it and used after it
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
    isempty(exits) || foreach(note, arguments(ir, only(exits)))
    # what an enclosing loop breaks with is used after this one, too
    for f in S.frames, v in f.escapes
        haskey(defs, v) && !(v in escapes) && push!(escapes, v)
    end
    args = collect(arguments(ir, g.blocks[h]))
    loc = loc_of_block(ir, g.blocks[h], b.loc)
    lp = add!(b, K_LOOP, init...; types = Any[type(ir, v) for v in escapes], regions = 1,
              region_args = (Any[type(ir, v) for v in args],), loc)
    S.stats.loops += 1
    body = only(regions(ir, lp))
    adopt_arguments!(ir, body, args)
    # after the loop, its results stand for the escaping values
    res = Dict(zip(escapes, results(ir, lp)))
    if !isempty(res)
        for y in 1:length(g.blocks)
            y in body_blocks && continue
            for (op, i) in block_words(ir, g.blocks[y])
                o = word(ir, op, i)
                isvalue(o) && haskey(res, value(o)) && setword!(ir, op, i, Operand(res[value(o)]))
            end
        end
        if !isempty(exits)
            e = only(exits)
            set_edge!(ir, e, target(ir, e),
                      Any[isvalue(o) && haskey(res, value(o)) ? res[value(o)] : unpack(ir, o)
                          for o in arguments(ir, e)])
        end
        # so do they for the enclosing loops that break with them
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

## branches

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
    iff = add!(b, K_IF, operands(ir, t)[1]; types, regions = 2, loc, flags)
    S.stats.ifs += 1
    then_r, else_r = regions(ir, iff)
    arm!(S, then_r, s1, e1, x, then_b, sub, loop)
    arm!(S, else_r, s2, e2, x, else_b, sub, loop)
    if inside && info !== nothing
        adopt_results!(ir, iff, info.args)
        return merge
    elseif inside
        return merge
    elseif sub !== nothing
        # the arms yield the enclosing continuation's values: so does this region, those
        # no arm gives a value being absent
        ys = [terminator(ir, r) for r in (then_r, else_r)
              if ir.op_kind[terminator(ir, r).id] == K_YIELD]
        live = [any(y -> !isabsent(operands(ir, y)[k]), ys) for k in eachindex(types)]
        keep = findall(live)
        if length(keep) < length(types)
            for y in ys
                set_words!(ir, y, collect(operands(ir, y))[keep], Int[])
            end
            drop_results!(ir, iff, keep)
        end
        res = results(ir, iff)
        vals = Any[live[k] ? res[count(live[1:k])] : Absent() for k in eachindex(types)]
        add!(b, K_YIELD, vals...; loc)
        count_args!(S, vals)
    end
    return nothing
end

# Keep only the results `keep` of `op`, which nothing uses.
function drop_results!(ir::IR, op::Op, keep::Vector{Int})
    rs = collect(results(ir, op))
    base = ir.op_res[op.id]
    for (j, k) in enumerate(keep)
        ir.results[base + j] = rs[k]
        ir.val_index[rs[k].id] = j
    end
    for k in setdiff(eachindex(rs), keep)
        ir.val_def[rs[k].id] = 0
    end
    ir.op_nres[op.id] = length(keep)
end

# Fill arm region `r` of the branch from `x`, whose edge `e` goes to `dst`, with the
# blocks `arm` (the blocks `dst` dominates, or none), ending it in a yield of the
# continuation's values from the arm's last block if the walk leaves it open.
function arm!(S::SingleLift, r::Region, dst::Int, e::Edge, x::Int, arm::Set{Int},
              merge::Union{Nothing, MergeInfo}, loop::Union{Nothing, LoopFrame})
    ir, g = S.ir, S.g
    b = Builder(ir, at_end(r); loc = ir.op_loc[e.op.id])
    if isempty(arm)
        # the edge itself: a loop boundary, or the continuation's values
        if loop !== nothing && (dst == loop.header || !(dst in loop.blocks))
            if dst == loop.header
                args = collect(arguments(ir, e))
                add!(b, K_CONTINUE; edges = ((entry(only(regions(ir, loop.op))), args),))
                count_args!(S, args)
            else
                add!(b, K_BREAK; edges = ((completion(loop.op), loop.escapes),))
                S.stats.branch_slots += length(loop.escapes)
            end
            return
        end
        vals = merge !== nothing && merge.block == dst ? collect(arguments(ir, e)) :
               merge !== nothing ? Any[Absent() for _ in merge.args] : Any[]
        add!(b, K_YIELD, vals...)
        count_args!(S, vals)
        return
    end
    last = region!(S, dst, arm, b, merge, loop)
    terminator(ir, r) === nothing || return
    if merge === nothing
        add!(b, K_YIELD)
        return
    end
    # the arm's block that branches to the continuation
    k = findfirst(y -> merge.block in g.succs[y], [last; sort!(collect(arm))])
    vals = k === nothing ? Any[Absent() for _ in merge.args] :
        collect(arguments(ir, first(edges_between(g, [last; sort!(collect(arm))][k], merge.block))))
    add!(b, K_YIELD, vals...)
    count_args!(S, vals)
end

# End region `r`, which the walk left open after an operation that never completes (an
# `if` whose arms both leave, a loop without an exit), with `unreachable`.
end_region!(ir::IR, r::Region, b::Builder) =
    terminator(ir, r) === nothing && unreachable!(b)

## trys

# `yield` to `op` where `b` is in one of its regions, otherwise `break`.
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

# Lift the try whose handler block `x`'s terminator installs, at `b`: its body is the
# blocks of its protected body, its handler those of its handler region, its results
# the arguments of its continuation, which the walk goes on with (returned; `nothing`
# if it has none).
function emit_try!(S::SingleLift, x::Int, b::Builder)
    ir, g = S.ir, S.g
    ti = g.eh.tries[x]
    E = ti.enter
    K = ti.cont
    kargs = K == 0 ? Value[] : collect(arguments(ir, g.blocks[K]))
    loc, flags = ir.op_loc[E.id], ir.op_flags[E.id]
    op = add!(b, K_TRY, operands(ir, E)...; types = Any[type(ir, v) for v in kargs],
              regions = ti.handler == 0 ? 1 : 2, loc, flags)
    S.stats.trys += 1
    adopt_handler!(ir.ext, ir, E, op)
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
            args = collect(arguments(ir, first(edges_between(g, last, K))))
            add!(hb, K_YIELD, args...)
            count_args!(S, args)
        end
        end_region!(ir, rs[2], hb)
    end
    K == 0 && return nothing
    # the try's results stand for K's arguments, which every edge into K bound
    adopt_results!(ir, op, kargs)
    ir.reg_args[g.blocks[K].id] = Value[]
    return K
end
