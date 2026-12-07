# What the lifts need to know about the blocks of a `cfg` operation: the reachable blocks
# in reverse postorder, their edges, dominators and loop headers. Blocks are numbered by
# their position in reverse postorder; the entry block is 1.

struct CFGEdge
    edge::Edge                  # the terminator edge
    to::Int                     # the block it reaches
end

struct CFGAnalysis
    cfg::Op
    blocks::Vector{Region}      # reachable blocks, in reverse postorder
    succs::Vector{Vector{CFGEdge}}
    idom::Vector{Int}           # the entry is its own
    header::BitVector           # the target of a back edge
    nforward::Vector{Int}       # forward edges in, the entry's from the `cfg` counted
    reducible::Bool
end

# The edges of a block's terminator that branch to blocks of `cfg`.
function block_edges(ir::IR, cfg::Op, r::Region)
    t = terminator(ir, r)
    out = Edge[]
    (t === nothing || !isexplicit(ir, t)) && return out
    for e in edges(ir, t)
        tg = target(ir, e)
        isentry(tg) && valid_region(ir, tg.id) && ir.reg_owner[tg.id] == cfg && push!(out, e)
    end
    return out
end

function CFGAnalysis(ir::IR, cfg::Op)
    rs = regions(ir, cfg)
    entry_block = first(rs)
    # depth-first, for the postorder
    order = Region[]
    seen = Set{Region}([entry_block])
    stack = [(entry_block, block_edges(ir, cfg, entry_block), 1)]
    while !isempty(stack)
        b, es, i = stack[end]
        if i <= length(es)
            stack[end] = (b, es, i + 1)
            s = entry_region(target(ir, es[i]))
            if !(s in seen)
                push!(seen, s)
                push!(stack, (s, block_edges(ir, cfg, s), 1))
            end
        else
            push!(order, b)
            pop!(stack)
        end
    end
    reverse!(order)
    n = length(order)
    number = Dict(b => i for (i, b) in enumerate(order))
    succs = [CFGEdge[CFGEdge(e, number[entry_region(target(ir, e))])
                     for e in block_edges(ir, cfg, b)] for b in order]
    preds = [Int[] for _ in 1:n]
    for i in 1:n, e in succs[i]
        push!(preds[e.to], i)
    end
    # immediate dominators (Cooper, Harvey and Kennedy); in reverse postorder a block's
    # number is larger than its dominators'
    idom = zeros(Int, n)
    idom[1] = 1
    changed = true
    while changed
        changed = false
        for b in 2:n
            new = 0
            for p in preds[b]
                idom[p] == 0 && continue
                new = new == 0 ? p : common_dominator(idom, p, new)
            end
            if new != idom[b]
                idom[b] = new
                changed = true
            end
        end
    end
    header = falses(n)
    nforward = zeros(Int, n)
    nforward[1] = 1
    reducible = true
    for u in 1:n, e in succs[u]
        v = e.to
        if v <= u
            header[v] = true
            block_dominates(idom, v, u) || (reducible = false)
        else
            nforward[v] += 1
        end
    end
    return CFGAnalysis(cfg, order, succs, idom, header, nforward, reducible)
end

function common_dominator(idom::Vector{Int}, a::Int, b::Int)
    while a != b
        while a > b; a = idom[a]; end
        while b > a; b = idom[b]; end
    end
    return a
end

"""Whether block `a` dominates block `b` (both numbered in reverse postorder)."""
function block_dominates(idom::Vector{Int}, a::Int, b::Int)
    while b > a
        b = idom[b]
    end
    return a == b
end

isback(a::CFGAnalysis, from::Int, to::Int) = to <= from
ismerge(a::CFGAnalysis, b::Int) = a.nforward[b] >= 2
