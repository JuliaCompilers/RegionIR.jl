# The single-exit lift needs the dominator tree, natural loops and exception
# handlers in addition to the CFG. Normalization rebuilds this snapshot after
# each edit.

struct BlockGraph
    graph::CFGBlocks                    # fields accessible directly on BlockGraph
    children::Lists{Int}                # dominator tree children by block number
    loops::Dict{Int, Set{Int}}          # header => natural loop including enclosed try regions
    eh::Union{Nothing, EHGraph}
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

# For each backedge src → h where h dominates src, walk backwards from src
# to h. The natural loop of h contains the header and every block visited
# across all its backedges.
function natural_loops(succs, preds, rank, idom)
    loops = Dict{Int, Set{Int}}()
    for src in eachindex(succs), h in succs[src]
        # A header precedes every other block it dominates in reverse postorder.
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

# Both blocks must be reachable. In a reducible graph, edges that go backwards
# in reverse postorder (including self-edges) always target a loop header.
isretreating(g::AnyBlockGraph, u::Int, v::Int) = g.rank[v] <= g.rank[u]

"""Whether every cycle of the reachable blocks is entered through one block, its header."""
isreducible(g::AnyBlockGraph) =
    all(u -> all(v -> !isretreating(g, u, v) || dominates(g, v, u), g.succs[u]), g.order)

# Merge block arguments that receive identical inputs on every incoming edge.
# Julia's optimizer can leave many duplicate phis at a join. Merging them before
# either lift avoids extra loop carries and results on every intervening `if`.
#
# Require `aliasable` in both directions. A phi can receive a value outside its
# type on a path where nobody reads it, so a narrower phi cannot safely replace
# a wider one. Keep inputs evaluated at the transfer site distinct. For
# example, two reads of a global can give different values.
#
# Merging one pair can expose duplicates in another block. Repeat to a fixed
# point and return the total number of arguments removed.
function merge_same_args!(ir::IR, cfg::Op)
    blocks = collect(regions(ir, cfg))
    inside(t::Target) = isentry(t) && ir.reg_owner[t.id] == cfg
    n = 0
    while true
        into = Dict{Target, Vector{Transfer}}()
        trs = collect_incoming!(Transfer[], ir, cfg, inside, false)
        for tr in trs
            push!(get!(Vector{Transfer}, into, tr.target), tr)
        end
        subst = Dict{Value, Operand}()
        dead = Slot[]
        for r in blocks
            args = arguments(ir, r)
            rows = get(into, entry(r), nothing)
            length(args) >= 2 && rows !== nothing || continue
            # For each input vector, keep one argument per group of interchangeable values.
            seen = Dict{Vector{Operand}, Vector{Value}}()
            for (k, v) in enumerate(args)
                any(tr -> tr.inputs[k] === nothing, rows) && continue
                key = Operand[word(ir, tr.inputs[k]::Use) for tr in rows]
                any(o -> evaluation(ir, o) !== nothing, key) && continue
                kept = get!(Vector{Value}, seen, key)
                i = findfirst(u -> aliasable(ir.ext, ir, v, Operand(u)) &&
                                   aliasable(ir.ext, ir, u, Operand(v)), kept)
                if i === nothing
                    push!(kept, v)
                else
                    subst[v] = Operand(kept[i])
                    push!(dead, Slot(entry(r), k))
                end
            end
        end
        isempty(dead) && return n
        substitute_values!(ir, subst)
        remove_slots!(ir, dead)
        n += length(dead)
    end
end
