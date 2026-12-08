# The blocks of a `cfg` operation as a graph (`CFGBlocks`): the one analysis of
# block-level control flow, which the verifier, the lifts and normalization share. The
# functions after it work on any graph given as successor lists.

# The number of each block of a cfg, by region: `index[r]`, `get(index, r, 0)` and
# `haskey(index, r)` as for a `Dict{Region, Int}`, without hashing.
struct BlockIndex
    lo::Int32                   # the smallest region id among the blocks
    number::Vector{Int32}       # by region id from `lo`; 0 for a region that is no block
end

function Base.get(x::BlockIndex, r::Region, default)
    i = r.id - x.lo + 1
    k = 1 <= i <= length(x.number) ? x.number[i] : Int32(0)
    return k == 0 ? default : Int(k)
end
Base.getindex(x::BlockIndex, r::Region) =
    (k = get(x, r, 0); k == 0 ? throw(KeyError(r)) : k)
Base.haskey(x::BlockIndex, r::Region) = get(x, r, 0) != 0

# A list per node, stored in one vector: `l[i]` is a view of node `i`'s list.
struct Lists{T}
    data::Vector{T}
    start::Vector{Int}          # node `i`'s list is `data[start[i]:start[i+1]-1]`
end

Base.getindex(l::Lists, i::Integer) = view(l.data, l.start[i]:l.start[i+1]-1)
Base.length(l::Lists) = length(l.start) - 1
Base.eachindex(l::Lists) = Base.OneTo(length(l))
Base.iterate(l::Lists, i::Int = 1) = i > length(l) ? nothing : (l[i], i + 1)

# The lists of nodes `1:n` that the `(node, item)` pairs give, each in the order of
# `pairs`, which is iterated twice.
function Lists{T}(n::Int, pairs) where {T}
    start = zeros(Int, n + 2)
    for (k, _) in pairs
        start[k + 2] += 1
    end
    start[1] = 1
    for k in 2:n+1
        start[k] += start[k - 1]
    end
    # (start[k + 1] is now where list k's next entry goes)
    data = Vector{T}(undef, start[n + 1] - 1 + start[n + 2])
    for (k, x) in pairs
        data[start[k + 1]] = x
        start[k + 1] += 1
    end
    return Lists(data, resize!(start, n + 1))
end

"""
    CFGBlocks(ir, cfg)

The blocks of `cfg` as a graph. `blocks` are in region-list order and numbered by it
(`index`), so the entry is 1. Per block, `succs` are the blocks of `cfg` its
terminator's edges branch to and `edges` those edges (parallel lists, one entry per
edge, in edge order), and `preds` the blocks that branch to it (one per edge, in block
order). `order` holds the blocks the entry reaches in reverse postorder, `rank` the
position of each block in it (0 if not reached), and `idom` the immediate dominator of
each (the entry is its own, 0 if not reached).
"""
struct CFGBlocks
    cfg::Op
    blocks::Vector{Region}
    index::BlockIndex
    succs::Lists{Int}
    edges::Lists{Edge}
    preds::Lists{Int}
    order::Vector{Int}
    rank::Vector{Int}
    idom::Vector{Int}
end

function CFGBlocks(ir::IR, cfg::Op)
    blocks = collect(regions(ir, cfg))
    n = length(blocks)
    lo, hi = n == 0 ? (1, 0) : extrema(r -> r.id, blocks)
    number = zeros(Int32, hi - lo + 1)
    for (i, r) in enumerate(blocks)
        number[r.id - lo + 1] = i
    end
    index = BlockIndex(lo, number)
    start = Vector{Int}(undef, n + 1)
    succs = Int[]
    edges_ = Edge[]
    for (i, r) in enumerate(blocks)
        start[i] = length(succs) + 1
        t = terminator(ir, r)
        (t === nothing || !isexplicit(ir, t)) && continue
        base = ir.op_edges[t.id]
        for k in 1:ir.op_nedges[t.id]
            tg = ir.edge_target[base + k]
            isentry(tg) || continue
            d = get(index, Region(tg.id), 0)
            d == 0 && continue
            push!(succs, d)
            push!(edges_, Edge(t, k))
        end
    end
    start[n + 1] = length(succs) + 1
    succs = Lists(succs, start)
    preds = predecessors(succs)
    order, rank = reverse_postorder(succs)
    idom = immediate_dominators(preds, order, rank)
    return CFGBlocks(cfg, blocks, index, succs, Lists(edges_, copy(start)), preds, order,
                     rank, idom)
end

"""The predecessors of each node of a graph given by its successor lists, one per edge."""
predecessors(succs) =
    Lists{Int}(length(succs), ((j, i) for i in eachindex(succs) for j in succs[i]))

"""
    reverse_postorder(succs, root=1) -> (order, rank)

The nodes `root` reaches, in reverse postorder of a depth-first search that takes the
successors in order, and the position of each node in it (0 if not reached).
"""
function reverse_postorder(succs, root::Int = 1)
    n = length(succs)
    order = Int[]
    rank = zeros(Int, n)        # (marks the nodes seen until it is filled in)
    n == 0 && return order, rank
    rank[root] = -1
    stack = [(root, 1)]
    while !isempty(stack)
        b, k = stack[end]
        ss = succs[b]
        if k <= length(ss)
            stack[end] = (b, k + 1)
            s = ss[k]
            rank[s] == 0 && (rank[s] = -1; push!(stack, (s, 1)))
        else
            push!(order, b)
            pop!(stack)
        end
    end
    reverse!(order)
    for (k, b) in enumerate(order)
        rank[b] = k
    end
    return order, rank
end

"""
    immediate_dominators(preds, order, rank) -> Vector{Int}

The immediate dominator of each node in `order`, a reverse postorder from its first
node (Cooper, Harvey and Kennedy): the first node is its own, a node not in `order` has
0.
"""
function immediate_dominators(preds, order::Vector{Int}, rank::Vector{Int})
    idom = zeros(Int, length(preds))
    isempty(order) && return idom
    root = order[1]
    idom[root] = root
    changed = true
    while changed
        changed = false
        for b in order
            b == root && continue
            new = 0
            for p in preds[b]
                idom[p] == 0 && continue
                new = new == 0 ? p : common_dominator(idom, rank, p, new)
            end
            new != idom[b] && (idom[b] = new; changed = true)
        end
    end
    return idom
end

function common_dominator(idom::Vector{Int}, rank::Vector{Int}, a::Int, b::Int)
    while a != b
        while rank[a] > rank[b]; a = idom[a]; end
        while rank[b] > rank[a]; b = idom[b]; end
    end
    return a
end

"""Whether node `a` dominates node `b`, by immediate dominators `idom`; false if `b` is not reached."""
function dominates(idom::Vector{Int}, a::Int, b::Int)
    idom[b] == 0 && return false
    while true
        a == b && return true
        p = idom[b]
        p == b && return false
        b = p
    end
end

"""
    cfg_dominators(ir, cfg) -> Dict{Region, Region}

The immediate dominator of each block of `cfg` that its entry reaches; the entry is its
own.
"""
function cfg_dominators(ir::IR, cfg::Op)
    g = CFGBlocks(ir, cfg)
    return Dict{Region, Region}(g.blocks[b] => g.blocks[g.idom[b]] for b in g.order)
end

"""
    block_dominates(idom::Dict{Region, Region}, a, b) -> Bool

Whether block `a` dominates block `b` by `cfg_dominators`. A block the entry does not
reach is dominated by every block, so that nothing is reported inside dead code.
"""
function block_dominates(idom::Dict{Region, Region}, a::Region, b::Region)
    haskey(idom, b) || return true
    while true
        a == b && return true
        p = idom[b]
        p == b && return false
        b = p
    end
end

# The same, by the dominators cached in `ir.domcache`.
block_dominates(ir::IR, cfg::Op, a::Region, b::Region) =
    block_dominates(get!(() -> cfg_dominators(ir, cfg), ir.domcache, cfg), a, b)
