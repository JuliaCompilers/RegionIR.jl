# Normalization for the single-exit lift (ported from IRStructurizer's `normalize.jl`,
# after MLIR CFGToSCF, onto a `cfg` operation's blocks): edit the blocks until every
# region the lift structures has one entry and every loop one exit. One round finds one
# situation and collapses it with a multiplexer (`multiplex.jl`):
#
# - an irreducible cycle: its entries, through a multiplexer that absorbs their
#   arguments and becomes the cycle's header;
# - a loop with two or more exit edges or back edges: all of them through one latch
#   (MLIR's single-exiting latch), which branches back to the header or to a dispatch
#   to the exits, on an extra `Int` argument (1 to repeat); each value defined in the
#   loop and used after it becomes an argument of the latch, fed by the exit edges
#   that can reach such a use (reduce form);
# - a conditional branch whose continuation has more than one entry (a short-circuit
#   shape): the edges into the continuation, through one multiplexer;
# - a loop header with two or more entry edges: those, through a pre-header.
#
# With exception handling, every try first gets a continuation of its own
# (`exceptions.jl`); the rounds then treat a loop around a try as holding all of it, and
# an edge out of a protected body as a `break` to its try rather than a continuation.
# Afterwards, block arguments that every incoming edge leaves absent and nothing uses
# are dropped (a multiplexer leaves them).

# A snapshot of the blocks of a `cfg`, numbered by their position in its region list;
# rebuilt after every edit.
struct BlockGraph
    cfg::Op
    blocks::Vector{Region}
    index::Dict{Region, Int}
    succs::Vector{Vector{Int}}          # one entry per edge
    edges::Vector{Vector{Edge}}         # the edges, parallel to `succs`
    preds::Vector{Vector{Int}}          # one entry per edge
    rpo::Vector{Int}                    # position in reverse postorder, 0 if unreachable
    idom::Vector{Int}                   # the entry is its own; 0 if unreachable
    children::Vector{Vector{Int}}       # in the dominator tree, by block number
    loops::Dict{Int, Set{Int}}          # header => natural loop, grown by the trys in it
    eh::Union{Nothing, EHGraph}         # the handlers, if `cfg` has any
end

function BlockGraph(ir::IR, cfg::Op, H::Union{Nothing, Handlers} = nothing)
    blocks = collect(regions(ir, cfg))
    n = length(blocks)
    index = Dict(r => i for (i, r) in enumerate(blocks))
    succs = [Int[] for _ in 1:n]
    edges_ = [Edge[] for _ in 1:n]
    for (i, r) in enumerate(blocks), e in block_edges(ir, cfg, r)
        push!(succs[i], index[entry_region(target(ir, e))])
        push!(edges_[i], e)
    end
    preds = [Int[] for _ in 1:n]
    for i in 1:n, j in succs[i]
        push!(preds[j], i)
    end
    # reverse postorder and dominators
    order = Int[]
    seen = falses(n)
    seen[1] = true
    stack = [(1, 1)]
    while !isempty(stack)
        b, k = stack[end]
        if k <= length(succs[b])
            stack[end] = (b, k + 1)
            s = succs[b][k]
            seen[s] || (seen[s] = true; push!(stack, (s, 1)))
        else
            push!(order, b)
            pop!(stack)
        end
    end
    reverse!(order)
    rpo = zeros(Int, n)
    for (k, b) in enumerate(order)
        rpo[b] = k
    end
    idom = zeros(Int, n)
    idom[1] = 1
    changed = true
    while changed
        changed = false
        for b in order
            b == 1 && continue
            new = 0
            for p in preds[b]
                idom[p] == 0 && continue
                new = new == 0 ? p : intersect_rpo(idom, rpo, p, new)
            end
            new != idom[b] && (idom[b] = new; changed = true)
        end
    end
    children = [Int[] for _ in 1:n]
    for b in 1:n
        b != 1 && idom[b] != 0 && push!(children[idom[b]], b)
    end
    loops = Dict{Int, Set{Int}}()
    for src in 1:n, h in succs[src]
        dominates(idom, h, src) || continue
        body = get!(Set{Int}, loops, h)
        push!(body, h)
        work = [src]
        while !isempty(work)
            b = pop!(work)
            b in body && continue
            push!(body, b)
            append!(work, preds[b])
        end
    end
    eh = H === nothing ? nothing : eh_graph(ir, H, blocks, index, succs, preds, children, idom, loops)
    return BlockGraph(cfg, blocks, index, succs, edges_, preds, rpo, idom, children, loops, eh)
end

function intersect_rpo(idom, rpo, a, b)
    while a != b
        while rpo[a] > rpo[b]; a = idom[a]; end
        while rpo[b] > rpo[a]; b = idom[b]; end
    end
    return a
end

"""Whether block `a` dominates block `b`."""
dominates(g::BlockGraph, a::Int, b::Int) = dominates(g.idom, a, b)
function dominates(idom::Vector{Int}, a::Int, b::Int)
    idom[b] == 0 && return false
    while true
        a == b && return true
        b == 1 && return false
        b = idom[b]
    end
end

# The edges from block `src` to block `dst`.
edges_between(g::BlockGraph, src::Int, dst::Int) =
    Edge[e for (e, s) in zip(g.edges[src], g.succs[src]) if s == dst]

# The blocks dominated by `root` within `region`, `root` included.
function dominated(g::BlockGraph, root::Int, region)
    out = Set{Int}()
    root in region || return out
    work = [root]
    while !isempty(work)
        b = pop!(work)
        push!(out, b)
        for c in g.children[b]
            c in region && push!(work, c)
        end
    end
    return out
end

# Predecessor edges of `b` from `region` that are not back edges to it.
count_forward_preds(g::BlockGraph, b::Int, region) =
    count(p -> p in region && !dominates(g, b, p), g.preds[b])

# The arms of a conditional branch from `x` to `t` (true) and `f` (false): the blocks
# each dominates, if it has one forward predecessor in `region` (the branch).
function branch_arms(g::BlockGraph, t::Int, f::Int, region)
    then_b = t in region && count_forward_preds(g, t, region) == 1 ? dominated(g, t, region) : Set{Int}()
    else_b = f in region && count_forward_preds(g, f, region) == 1 ? dominated(g, f, region) : Set{Int}()
    setdiff!(then_b, else_b)
    return then_b, else_b
end

# The continuation of a conditional branch from `x`: the distinct targets, in order, of
# the edges that leave `x` and its arms, other than loop boundaries (a back edge, an
# edge to the header of `loop` or out of it) and exits of a protected body around `x`,
# with the set of blocks left (`x` and the arms).
function branch_continuation(g::BlockGraph, x::Int, then_b, else_b,
                             loop::Union{Nothing, Tuple{Int, Set{Int}}})
    notcont = Set{Int}((x,))
    union!(notcont, then_b, else_b)
    entries = Int[]
    for b in [x; sort!(collect(then_b)); sort!(collect(else_b))], s in g.succs[b]
        s in notcont && continue
        loop !== nothing && (s == loop[1] || !(s in loop[2])) && continue
        dominates(g, s, b) && continue
        leaves_body(g, x, s) && continue
        s in entries || push!(entries, s)
    end
    return entries, notcont
end

# The innermost loop holding block `b`: `(header, blocks)` or `nothing`.
function innermost_loop(g::BlockGraph, b::Int)
    best = nothing
    for (h, body) in g.loops
        b in body && (best === nothing || length(body) < length(best[2])) && (best = (h, body))
    end
    return best
end


## the rounds

# A multiplexer for the edges `es`, absorbing nothing, and its dispatch.
function single_entry_mux!(ir::IR, cfg::Op, es::Vector{Edge})
    m = create_mux!(ir, cfg, [entry_region(target(ir, e)) for e in es])
    for e in es
        redirect_edge!(ir, m, e)
    end
    dispatch!(ir, m; live = live_positions(ir, m))
    return m
end

# One loop with several exit edges or back edges, through a latch in reduce form.
function normalize_one_latch!(ir::IR, g::BlockGraph)
    for h in sort!(collect(keys(g.loops)))
        body = g.loops[h]
        back = Edge[]
        exits = Edge[]
        for src in sort!(collect(body)), (e, s) in zip(g.edges[src], g.succs[src])
            s == h ? push!(back, e) : (s in body || push!(exits, e))
        end
        (length(exits) >= 2 || length(back) >= 2) || continue
        exit_targets = Dict(e => g.succs[g.index[ir.op_parent[e.op.id]]][e.k] for e in exits)
        latch = single_exiting_latch!(ir, g, h, back, exits)
        reduce_loop!(ir, g, body, latch, exit_targets)
        return true
    end
    return false
end

function single_exiting_latch!(ir::IR, g::BlockGraph, h::Int, back::Vector{Edge},
                               exits::Vector{Edge})
    cfg = g.cfg
    targets = [g.blocks[h]]
    for e in exits
        t = entry_region(target(ir, e))
        t in targets || push!(targets, t)
    end
    m = create_mux!(ir, cfg, targets; extra_types = (Int,))
    for e in back
        redirect_edge!(ir, m, e; extra = (Literal(1),))
    end
    for e in exits
        redirect_edge!(ir, m, e; extra = (Literal(0),))
    end
    live = live_positions(ir, m)
    b = Builder(ir, at_end(m.block))
    repeat = arguments(ir, m.block)[only(m.extra)]
    c = discriminator_test!(ir.ext, b, repeat, 1)
    exitblk = add_block!(ir, cfg)
    add!(b, K_CONDBR, c; edges = ((entry(g.blocks[h]), slice(ir, m, g.blocks[h], live)),
                                  (entry(exitblk), ())))
    if length(targets) == 1
        unreachable!(Builder(ir, at_end(exitblk)))      # an infinite loop
    else
        dispatch!(ir, m; excluded = (g.blocks[h],), live, from = exitblk)
    end
    return m.block
end

# The values defined in the blocks of `body` (arguments and results of their
# operations), with the block they are defined in.
function defined_in(ir::IR, g::BlockGraph, blocks)
    out = Dict{Value, Int}()
    for b in blocks
        r = g.blocks[b]
        foreach(v -> out[v] = b, arguments(ir, r))
        for op in ops(ir, r), v in results(ir, op)
            out[v] = b
        end
    end
    return out
end

# Every operand word of the operations of block `r`, nested ones included, as
# `(op, index)` pairs.
function block_words(ir::IR, r::Region)
    out = Tuple{Op, Int}[]
    walk(ir, r) do op
        for i in 1:ir.op_nopnd[op.id]
            push!(out, (op, i))
        end
    end
    return out
end

word(ir::IR, op::Op, i::Int) = ir.operands[ir.op_opnd[op.id] + i]
setword!(ir::IR, op::Op, i::Int, o::Operand) = (ir.operands[ir.op_opnd[op.id] + i] = o)

# Reduce form (the latch half of MLIR's `transformToReduceLoop`): every value defined in
# the loop `body` and used outside it becomes an argument of `latch`, and the uses
# outside read that. An edge into the latch feeds the value only if it was an exit edge
# (`exit_targets`, its original target), the value's definition dominates it, and its
# original target reaches a use without entering the loop again; every other edge feeds
# absent.
function reduce_loop!(ir::IR, g0::BlockGraph, body::Set{Int}, latch::Region,
                      exit_targets::Dict{Edge, Int})
    g = BlockGraph(ir, g0.cfg)
    lb = g.index[latch]
    loop = Set{Int}(g.index[g0.blocks[b]] for b in body)
    push!(loop, lb)
    defs = defined_in(ir, g, loop)
    latch_args = Set(arguments(ir, latch))
    escaping = Value[]
    used_at = Dict{Value, Set{Int}}()
    for b in 1:length(g.blocks)
        b in loop && continue
        for (op, i) in block_words(ir, g.blocks[b])
            o = word(ir, op, i)
            isvalue(o) || continue
            v = value(o)
            haskey(defs, v) && !(v in latch_args) || continue
            haskey(used_at, v) || push!(escaping, v)
            push!(get!(Set{Int}, used_at, v), b)
        end
    end
    isempty(escaping) && return
    # the blocks each original exit target reaches without entering the loop again
    reach = Dict{Int, Set{Int}}()
    for t0 in unique(values(exit_targets))
        t = g.index[g0.blocks[t0]]
        seen = Set{Int}()
        work = [t]
        while !isempty(work)
            b = pop!(work)
            (b in seen || b in loop) && continue
            push!(seen, b)
            append!(work, g.succs[b])
        end
        reach[t0] = seen
    end
    into = [(src, e) for src in 1:length(g.blocks) for (e, s) in zip(g.edges[src], g.succs[src]) if s == lb]
    newargs = [Any[unpack(ir, o) for o in arguments(ir, e)] for (_, e) in into]
    newarg = Dict{Value, Value}()
    for v in escaping
        newarg[v] = add_region_arg!(ir, latch, type(ir, v))
        for ((src, e), args) in zip(into, newargs)
            t = get(exit_targets, e, 0)
            feed = t != 0 && dominates(g, defs[v], src) && !isdisjoint(reach[t], used_at[v])
            push!(args, feed ? v : Absent())
        end
    end
    for ((_, e), args) in zip(into, newargs)
        set_edge!(ir, e, entry(latch), args)
    end
    for b in 1:length(g.blocks)
        b in loop && continue
        for (op, i) in block_words(ir, g.blocks[b])
            o = word(ir, op, i)
            isvalue(o) && haskey(newarg, value(o)) && setword!(ir, op, i, Operand(newarg[value(o)]))
        end
    end
end

"""
    rematerialize!(ext, b::Builder, v::Value) -> Union{Value, Nothing}

Asked, of the layer whose data `ir.ext` is, for a value `v` that may not reach a use
through a transfer ([`carriable`](@ref)) but has to: build at `b` an operation that
stands for `v` at that use, evaluating its definition again, and return its value; or
`nothing` if that cannot be done. The core does not know how.
"""
rematerialize!(@nospecialize(ext), b::Builder, v::Value) = nothing

"""
    rematerializable(ext, ir, v::Value) -> Bool

Whether [`rematerialize!`](@ref) can stand in for `v`, asked before anything changes.
"""
rematerializable(@nospecialize(ext), ir::IR, v::Value) = false

# The single-exit lift makes a value defined in a loop and used after it a result of the
# loop. A value the layer says must not cross a transfer (`carriable`) is evaluated again
# (`rematerialize!`) right before each use outside a loop it is defined in instead, so
# that only what its definition reads crosses the loop's exit.
function localize_uncarriable!(ir::IR, cfg::Op)
    vals = Value[]
    for r in regions(ir, cfg), op in ops(ir, r), v in results(ir, op)
        carriable(ir.ext, ir, v) || push!(vals, v)
    end
    isempty(vals) && return
    g = BlockGraph(ir, cfg)
    for v in vals
        d = g.index[ir.op_parent[ir.val_def[v.id]]]
        around = [body for body in values(g.loops) if d in body]
        isempty(around) && continue
        for (u, r) in enumerate(g.blocks)
            any(body -> !(u in body), around) || continue
            for (op, i) in block_words(ir, r)
                o = word(ir, op, i)
                isvalue(o) && value(o) == v || continue
                b = Builder(ir, before(op); loc = ir.op_loc[op.id])
                w = rematerialize!(ir.ext, b, v)
                w === nothing || setword!(ir, op, i, Operand(w))
            end
        end
    end
end

# The first conditional branch, in dominator-tree preorder (children by block number)
# from `start`, whose continuation has more than one entry; with the edges into it.
function find_continuation(ir::IR, g::BlockGraph, start::Int)
    order = Int[]
    stack = [1]
    while !isempty(stack)
        b = pop!(stack)
        push!(order, b)
        append!(stack, sort(g.children[b]; rev = true))
    end
    k = findfirst(==(start), order)
    k === nothing && (k = 1)
    all_blocks = Set(1:length(g.blocks))
    for x in @view order[k:end]
        t = terminator(ir, g.blocks[x])
        (t !== nothing && ir.op_kind[t.id] == K_CONDBR && length(g.succs[x]) == 2) || continue
        then_b, else_b = branch_arms(g, g.succs[x][1], g.succs[x][2],
                                     g.eh === nothing ? all_blocks : arm_region(g, x))
        loop = innermost_loop(g, x)
        entries, notcont = branch_continuation(g, x, then_b, else_b, loop)
        length(entries) > 1 || continue
        es = Edge[]
        for b in sort!(collect(notcont)), (e, s) in zip(g.edges[b], g.succs[b])
            s in entries && push!(es, e)
        end
        srcs = [g.index[ir.op_parent[e.op.id]] for e in es]
        (all(in(then_b), srcs) || all(in(else_b), srcs)) &&
            error("the continuation of block $(g.blocks[x]) would be absorbed by one of its arms")
        return x, es
    end
    return nothing
end

# One loop header with two or more entry edges, through a pre-header.
function normalize_one_preheader!(ir::IR, g::BlockGraph)
    for h in sort!(collect(keys(g.loops)))
        body = g.loops[h]
        es = Edge[]
        for p in sort!(unique(g.preds[h]))
            p in body && continue
            append!(es, edges_between(g, p, h))
        end
        length(es) > 1 || continue
        single_entry_mux!(ir, g.cfg, es)
        return true
    end
    return false
end

"""
    normalize_single_exit!(ir, cfg) -> Int

Edit the blocks of `cfg` until the single-exit lift can structure them (see the top of
`normalize.jl`). Returns the number of multiplexers made.
"""
function normalize_single_exit!(ir::IR, cfg::Op, H::Union{Nothing, Handlers} = nothing)
    n = make_reducible!(ir, cfg)
    localize_uncarriable!(ir, cfg)
    if H !== nothing
        split_removals!(ir, cfg, H)
        n += normalize_trys!(ir, cfg, H)
    end
    cursor = first(regions(ir, cfg))
    rounds = 0
    budget = 8 * (length(regions(ir, cfg)) + 16)
    while true
        g = BlockGraph(ir, cfg, H)
        (rounds += 1) > budget && error("normalize_single_exit! does not converge")
        normalize_one_latch!(ir, g) && (n += 1; cursor = first(regions(ir, cfg)); continue)
        found = find_continuation(ir, g, get(g.index, cursor, 1))
        found === nothing && cursor != first(regions(ir, cfg)) &&
            (found = find_continuation(ir, g, 1))
        if found !== nothing
            x, es = found
            single_entry_mux!(ir, cfg, es)
            n += 1
            cursor = g.blocks[x]
            continue
        end
        normalize_one_preheader!(ir, g) && (n += 1; cursor = first(regions(ir, cfg)); continue)
        break
    end
    drop_absent_args!(ir, cfg)
    return n
end

# Drop the block arguments that every incoming edge leaves absent and nothing uses,
# with their operands on those edges.
function drop_absent_args!(ir::IR, cfg::Op)
    g = BlockGraph(ir, cfg)
    used = Set{Value}()
    for r in g.blocks, (op, i) in block_words(ir, r)
        o = word(ir, op, i)
        isvalue(o) && push!(used, value(o))
    end
    for (b, r) in enumerate(g.blocks)
        args = collect(arguments(ir, r))
        isempty(args) && continue
        into = Edge[e for p in unique(g.preds[b]) for e in edges_between(g, p, b)]
        inputs = [collect(arguments(ir, e)) for e in into]
        b == 1 && push!(inputs, collect(operands(ir, cfg)))
        keep = [k for k in eachindex(args) if args[k] in used || any(xs -> !isabsent(xs[k]), inputs)]
        length(keep) == length(args) && continue
        for e in into
            set_edge!(ir, e, entry(r), Any[unpack(ir, o) for o in arguments(ir, e)][keep])
        end
        b == 1 && set_words!(ir, cfg, collect(operands(ir, cfg))[keep], Int[])
        for k in setdiff(eachindex(args), keep)
            ir.val_def[args[k].id] = 0
        end
        ir.reg_args[r.id] = args[keep]
        for (k, v) in enumerate(ir.reg_args[r.id])
            ir.val_index[v.id] = k
        end
    end
end
