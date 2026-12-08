# What the single-exit lift knows about the blocks of a `cfg` operation: the graph of
# `core/cfg.jl` with the dominator tree, the natural loops and, with exception handling,
# the handlers (`exceptions.jl`). Normalization takes a snapshot after every edit.

struct BlockGraph
    graph::CFGBlocks                    # whose fields read as the BlockGraph's own
    children::Lists{Int}                # in the dominator tree, by block number
    loops::Dict{Int, Set{Int}}          # header => natural loop, grown by the trys in it
    eh::Union{Nothing, EHGraph}         # the handlers, if `cfg` has any
end

function BlockGraph(ir::IR, cfg::Op, H::Union{Nothing, Handlers} = nothing)
    g = CFGBlocks(ir, cfg)
    n = length(g.blocks)
    children = Lists{Int}(n, ((g.idom[b], b) for b in 2:n if g.idom[b] != 0))
    loops = natural_loops(g.succs, g.preds, g.rank, g.idom)
    eh = H === nothing ? nothing :
         eh_graph(ir, H, g.blocks, g.index, g.succs, g.preds, children, g.idom, loops)
    return BlockGraph(g, children, loops, eh)
end

Base.getproperty(g::BlockGraph, f::Symbol) =
    hasfield(CFGBlocks, f) ? getfield(getfield(g, :graph), f) : getfield(g, f)

# The natural loop of each header: the header, and the blocks that reach the source of a
# back edge to it (an edge from a block it dominates) without passing through it, found
# by walking predecessors back from that source.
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

const AnyBlockGraph = Union{CFGBlocks, BlockGraph}

"""Whether block `a` dominates block `b`."""
dominates(g::AnyBlockGraph, a::Int, b::Int) = dominates(g.idom, a, b)

# Whether the edge from block `u` to block `v` goes back in reverse postorder (both
# reachable): to a loop header, if the graph is reducible.
isretreating(g::AnyBlockGraph, u::Int, v::Int) = g.rank[v] <= g.rank[u]

"""Whether every cycle of the reachable blocks is entered through one block, its header."""
isreducible(g::AnyBlockGraph) =
    all(u -> all(v -> !isretreating(g, u, v) || dominates(g, v, u), g.succs[u]), g.order)
