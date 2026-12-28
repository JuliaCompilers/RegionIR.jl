# Route several edges through one block, following MLIR CFGToSCF's
# EdgeMultiplexer and IRStructurizer's implementation. Each distinct target
# (entry) gets a slice of the block arguments. An `Int` discriminator follows
# the slices if there are multiple entries. Extra arguments come last.
#
# A redirected edge fills its target's slice, leaves other slices absent and
# supplies the target's zero-based index as the discriminator. A chain of
# `discriminator_test!` operations selects the entry and forwards its slice.
# The last entry is the default.
#
# If all paths to the entries go through this block, `absorb=true` can move
# the entry arguments here, preserving their IDs. The entries then read
# them directly and take no arguments.
#
# Run these edits inside `batch!`. Edge operands match block signatures
# again once the caller redirects the edges and builds the dispatch.

"""
    discriminator_test!(ext, b::Builder, d::Value, k::Int) -> Value

Use `b` to test whether the `Int` discriminator `d` equals `k`. Return the `Bool`
result. The multiplexer calls this hook with `ext = ir.ext`. See `julia/facts.jl`
for the Julia implementation.
"""
discriminator_test!(@nospecialize(ext), b::Builder, d::Value, k::Int) =
    error("the multiplexer needs `discriminator_test!` for $(latest_string(typeof(ext)))")

## Multiplexer

struct Mux
    block::Region
    entries::Vector{Region}
    pos::Dict{Region, Vector{Int}}  # position per entry argument, 0 if always absent
    disc::Int                       # discriminator position, 0 for a single entry
    extra::Vector{Int}              # extra argument positions
    absorb::Bool
end

entry_index(m::Mux, e::Region) = findfirst(==(e), m.entries) - 1

"""
    create_mux!(ir, cfg, entries, edges; absorb=false, extra_types=()) -> Mux

Create a multiplexer block for `edges` to the distinct blocks in `entries`.
Call `redirect_edge!` and `dispatch!` separately. By default, the multiplexer
omits arguments that every edge to an entry leaves absent. With `absorb=true`,
it takes over all entry arguments.
"""
function create_mux!(ir::IR, cfg::Op, entry_list, es::Vector{Edge}; absorb::Bool = false,
                     extra_types = ())
    entries = unique(entry_list)
    m = add_block!(ir, cfg)
    live = Set{Tuple{Region, Int}}()
    absorb || for e in es, (k, o) in enumerate(edge_words(ir, e))
        isabsent(o) || push!(live, (entry_region(target(ir, e)), k))
    end
    pos = Dict{Region, Vector{Int}}()
    for e in entries
        n = length(arguments(ir, m))
        if absorb
            pos[e] = collect(n .+ eachindex(arguments(ir, e)))
            move_bindings!(ir, entry(e), eachindex(arguments(ir, e)), entry(m))
        else
            pos[e] = Int[(e, k) in live ? (add_slot!(ir, entry(m), type(ir, v)); length(arguments(ir, m))) : 0
                         for (k, v) in enumerate(arguments(ir, e))]
        end
    end
    disc = 0
    if length(entries) > 1
        add_slot!(ir, entry(m), Int)
        disc = length(arguments(ir, m))
    end
    extra = Int[]
    for T in extra_types
        add_slot!(ir, entry(m), T)
        push!(extra, length(arguments(ir, m)))
    end
    return Mux(m, entries, pos, disc, extra, absorb)
end

# Pack the original arguments for entry `e` into its slice of the multiplexer.
function mux_args(ir::IR, m::Mux, e::Region, args, extra = ())
    out = Any[Absent() for _ in arguments(ir, m.block)]
    for (k, p) in enumerate(m.pos[e])
        p == 0 || (out[p] = unpack(ir, args[k]))
    end
    m.disc == 0 || (out[m.disc] = Literal(entry_index(m, e)))
    for (j, x) in zip(m.extra, extra)
        out[j] = x
    end
    return out
end

"""Route edge `e`, whose target is an entry of `m`, through `m`."""
function redirect_edge!(ir::IR, m::Mux, e::Edge; extra = ())
    t = entry_region(target(ir, e))
    redirect!(ir, e, entry(m.block), mux_args(ir, m, t, collect(edge_words(ir, e)), extra))
end

# Restore absent operands when forwarding the slice to `e`. An entry whose
# arguments moved to the multiplexer needs no operands.
function slice(ir::IR, m::Mux, e::Region)
    m.absorb && return Any[]
    args = arguments(ir, m.block)
    return Any[p == 0 ? Absent() : args[p] for p in m.pos[e]]
end

"""
    dispatch!(ir, m; excluded=(), from=m.block)

End `from` with a chain of discriminator tests for entries outside `excluded`.
Use the last remaining entry as the default.
"""
function dispatch!(ir::IR, m::Mux; excluded = (), from::Region = m.block)
    cfg = owner(ir, m.block)
    targets = [e for e in m.entries if !(e in excluded)]
    isempty(targets) && error("a dispatch needs a target")
    cur = from
    for (i, e) in enumerate(targets)
        b = Builder(ir, at_end(cur))
        if i == length(targets)
            add!(b, K_BR; edges = ((entry(e), slice(ir, m, e)),))
        else
            c = discriminator_test!(ir.ext, b, arguments(ir, m.block)[m.disc], entry_index(m, e))
            if i == length(targets) - 1
                last_e = targets[end]
                add!(b, K_CONDBR, c; edges = ((entry(e), slice(ir, m, e)),
                                              (entry(last_e), slice(ir, m, last_e))))
                return
            end
            nxt = add_block!(ir, cfg)
            add!(b, K_CONDBR, c; edges = ((entry(e), slice(ir, m, e)), (entry(nxt), ())))
            cur = nxt
        end
    end
end

## Irreducible control flow

# Use iterative Tarjan on the subgraph induced by `nodes`, ignoring edges
# into `cut`. Return each strongly connected component as a sorted vector.
# Omit single nodes without a self-edge.
function cycles(succs, nodes::Set{Int}, cut::Set{Int})
    index = Dict{Int, Int}()
    low = Dict{Int, Int}()
    onstack = Set{Int}()
    stack = Int[]
    out = Vector{Int}[]
    n = 0
    for root in sort!(collect(nodes))
        haskey(index, root) && continue
        work = [(root, 1)]
        index[root] = low[root] = (n += 1)
        push!(stack, root); push!(onstack, root)
        while !isempty(work)
            v, i = work[end]
            ss = succs[v]
            if i <= length(ss)
                work[end] = (v, i + 1)
                w = ss[i]
                (w in nodes && !(w in cut)) || continue
                if !haskey(index, w)
                    index[w] = low[w] = (n += 1)
                    push!(stack, w); push!(onstack, w)
                    push!(work, (w, 1))
                elseif w in onstack
                    low[v] = min(low[v], index[w])
                end
            else
                pop!(work)
                isempty(work) || (low[work[end][1]] = min(low[work[end][1]], low[v]))
                if low[v] == index[v]
                    comp = Int[]
                    while true
                        w = pop!(stack); delete!(onstack, w)
                        push!(comp, w)
                        w == v && break
                    end
                    if length(comp) > 1 || any(w -> w == v && !(w in cut), succs[v])
                        push!(out, sort!(comp))
                    end
                end
            end
        end
    end
    return sort!(out; by = first)
end

# Find the first cycle with multiple entries, returning the cycle and its
# entries in sorted order, or `nothing`. To find nested cycles, search each
# single-entry cycle again after cutting edges back to its entry.
#
# A cycle containing the function entry has no other reachable entry. A
# reachable predecessor of any block in it also belongs to the cycle.
function irreducible_cycle(succs, nodes::Set{Int}, cut::Set{Int})
    preds = [Int[] for _ in succs]
    for (v, ss) in enumerate(succs), w in ss
        push!(preds[w], v)
    end
    for comp in cycles(succs, nodes, cut)
        S = Set(comp)
        entries = [v for v in comp if v == 1 || any(p -> !(p in S), preds[v])]
        length(entries) > 1 && return comp, entries
        found = irreducible_cycle(succs, S, Set(entries))
        found === nothing || return found
    end
    return nothing
end

"""
    make_reducible!(ir, cfg) -> Int

Give each cycle in `cfg` a single entry. For each cycle with multiple entries,
route all edges to those entries through a multiplexer that takes over their
arguments. Return the number of multiplexers created.
"""
function make_reducible!(ir::IR, cfg::Op)
    n = 0
    budget = 4 * length(regions(ir, cfg)) + 16     # each multiplexer removes an entry
    while true
        g = CFGBlocks(ir, cfg)
        rs = g.blocks
        found = irreducible_cycle(g.succs, Set(1:length(rs)), Set{Int}())
        found === nothing && return n
        comp, entries = found
        n += 1
        n > budget && error("make_reducible! does not converge")
        targets = rs[entries]
        m = create_mux!(ir, cfg, targets, Edge[]; absorb = true)
        # Include edges from inside the cycle so the new header dominates it.
        for r in rs
            t = terminator(ir, r)
            (t === nothing || !isexplicit(ir, t)) && continue
            for e in edges(ir, t)
                tg = target(ir, e)
                isentry(tg) && entry_region(tg) in targets && redirect_edge!(ir, m, e)
            end
        end
        dispatch!(ir, m)
    end
end
