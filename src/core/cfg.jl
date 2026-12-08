# The blocks of a `cfg` operation as a graph: the one analysis of block-level control
# flow, which the verifier, the lifts and normalization share. Blocks are numbered by
# their position in the cfg's region list, so the entry is 1. A block's successors are
# the targets of its terminator's edges that are blocks of the same cfg, one per edge,
# in edge order. Reverse postorder and immediate dominators cover the blocks the entry
# reaches; the functions work on any graph given as successor lists.

"""
    block_edges(ir, cfg, r) -> Vector{Edge}

The edges of block `r`'s terminator that branch to blocks of `cfg`, in order.
"""
function block_edges(ir::IR, cfg::Op, r::Region)
    t = terminator(ir, r)
    out = Edge[]
    (t === nothing || !isexplicit(ir, t)) && return out
    base = ir.op_edges[t.id]
    for k in 1:ir.op_nedges[t.id]
        tg = ir.edge_target[base + k]
        isentry(tg) && valid_region(ir, tg.id) && ir.reg_owner[tg.id] == cfg && push!(out, Edge(t, k))
    end
    return out
end

# The number of each block of a cfg, by region: `index[r]`, `get(index, r, 0)` and
# `haskey(index, r)` as for a `Dict{Region, Int}`, without hashing.
struct BlockIndex
    number::Vector{Int32}       # by region id; 0 for a region that is not a block
end

function Base.get(x::BlockIndex, r::Region, default)
    k = 1 <= r.id <= length(x.number) ? x.number[r.id] : Int32(0)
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

# Lists of the nodes `1:n` such that node `i` is in the list of `key(i)` (none if 0), in
# increasing order.
function group_by(key, n::Int)
    start = zeros(Int, n + 2)
    for i in 1:n
        k = key(i)
        k == 0 || (start[k + 2] += 1)
    end
    start[1] = 1
    for k in 2:n+1
        start[k] += start[k - 1]
    end
    # (start[k + 1] is now where list k's next entry goes)
    data = Vector{Int}(undef, start[n + 1] - 1 + start[n + 2])
    for i in 1:n
        k = key(i)
        k == 0 && continue
        data[start[k + 1]] = i
        start[k + 1] += 1
    end
    return Lists(data, resize!(start, n + 1))
end

"""
    cfg_blocks(ir, cfg) -> (blocks, index, succs, edges)

The blocks of `cfg` in region-list order, the number of each (`index`), and per block
its successors and the edges to them (parallel lists, one entry per edge).
"""
function cfg_blocks(ir::IR, cfg::Op)
    blocks = collect(regions(ir, cfg))
    n = length(blocks)
    number = zeros(Int32, nregions(ir))
    for (i, r) in enumerate(blocks)
        number[r.id] = i
    end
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
            # (a block of `cfg` has a number; an entry of any other region does not)
            isentry(tg) && 1 <= tg.id <= length(number) && number[tg.id] != 0 || continue
            push!(succs, number[tg.id])
            push!(edges_, Edge(t, k))
        end
    end
    start[n + 1] = length(succs) + 1
    return blocks, BlockIndex(number), Lists(succs, start), Lists(edges_, copy(start))
end

"""The predecessors of each node of a graph given by its successor lists, one per edge."""
function predecessors(succs)
    n = length(succs)
    start = zeros(Int, n + 2)
    for ss in succs, j in ss
        start[j + 2] += 1
    end
    start[1] = 1
    for j in 2:n+1
        start[j] += start[j - 1]
    end
    data = Vector{Int}(undef, start[n + 1] - 1 + start[n + 2])
    for i in 1:n, j in succs[i]
        data[start[j + 1]] = i
        start[j + 1] += 1
    end
    return Lists(data, resize!(start, n + 1))
end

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
    blocks, _, succs, _ = cfg_blocks(ir, cfg)
    order, rank = reverse_postorder(succs)
    idom = immediate_dominators(predecessors(succs), order, rank)
    return Dict{Region, Region}(blocks[b] => blocks[idom[b]] for b in order)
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
