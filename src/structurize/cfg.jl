# What the lifts know about the blocks of a `cfg` operation: the graph of `core/cfg.jl`
# with the dominator tree, the natural loops and, with exception handling, the handlers
# (`exceptions.jl`). Normalization takes a snapshot after every edit.

struct BlockGraph
    cfg::Op
    blocks::Vector{Region}              # numbered by their position in the region list
    index::BlockIndex
    succs::Vector{Vector{Int}}          # one entry per edge
    edges::Vector{Vector{Edge}}         # the edges, parallel to `succs`
    preds::Vector{Vector{Int}}          # one entry per edge
    order::Vector{Int}                  # the blocks the entry reaches, in reverse postorder
    rank::Vector{Int}                   # position in `order`, 0 if unreachable
    idom::Vector{Int}                   # the entry is its own; 0 if unreachable
    children::Vector{Vector{Int}}       # in the dominator tree, by block number
    loops::Dict{Int, Set{Int}}          # header => natural loop, grown by the trys in it
    eh::Union{Nothing, EHGraph}         # the handlers, if `cfg` has any
end

function BlockGraph(ir::IR, cfg::Op, H::Union{Nothing, Handlers} = nothing)
    blocks, index, succs, edges_ = cfg_blocks(ir, cfg)
    n = length(blocks)
    preds = predecessors(succs)
    order, rank = reverse_postorder(succs)
    idom = immediate_dominators(preds, order, rank)
    children = [Int[] for _ in 1:n]
    for b in 1:n
        b != 1 && idom[b] != 0 && push!(children[idom[b]], b)
    end
    loops = natural_loops(succs, preds, rank, idom)
    eh = H === nothing ? nothing : eh_graph(ir, H, blocks, index, succs, preds, children, idom, loops)
    return BlockGraph(cfg, blocks, index, succs, edges_, preds, order, rank, idom, children,
                      loops, eh)
end

# The natural loop of each header: the blocks from which a back edge to it (from a block
# it dominates) is reachable backwards without passing through it.
function natural_loops(succs, preds, rank, idom)
    loops = Dict{Int, Set{Int}}()
    for src in eachindex(succs), h in succs[src]
        # (a header that dominates `src` comes before it in reverse postorder)
        rank[src] != 0 && rank[h] <= rank[src] && dominates(idom, h, src) || continue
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
    return loops
end

"""Whether block `a` dominates block `b`."""
dominates(g::BlockGraph, a::Int, b::Int) = dominates(g.idom, a, b)

# Whether the edge from block `u` to block `v` goes back in reverse postorder (both
# reachable): to a loop header, if the graph is reducible.
isretreating(g::BlockGraph, u::Int, v::Int) = g.rank[v] <= g.rank[u]

"""Whether every cycle of the reachable blocks is entered through one block, its header."""
isreducible(g::BlockGraph) =
    all(u -> all(v -> !isretreating(g, u, v) || dominates(g, v, u), g.succs[u]), g.order)
