# Editing a `cfg` operation's blocks, and the edge multiplexer (after MLIR CFGToSCF's
# `EdgeMultiplexer`, ported from IRStructurizer's `multiplex.jl` onto RegionIR's blocks).
#
# A multiplexer is one new block that a set of edges is routed through. Its arguments
# are the arguments of each of the edges' distinct targets (its *entries*), one slice
# per entry, then an `Int` discriminator if there is more than one entry, then any
# extra arguments. An edge redirected through it carries its own arguments in its
# target's slice, the target's index in the discriminator, and nothing (absent) in the
# other slices. The multiplexer then dispatches on the discriminator, by a chain of
# tests that the layer supplies (`discriminator_test!`), to each entry with its slice;
# the last entry is the default. With `absorb`, the entries' own arguments become the
# multiplexer's (keeping their ids) and the entries are left without arguments: an entry
# reached only through the multiplexer then reads them directly.
#
# These are bulk edits for the lifts: they write storage directly, with the use index
# dropped, and are not checked one by one.

"""
    discriminator_test!(ext, b::Builder, d::Value, k::Int) -> Value

Add, through `b`, an operation testing whether the `Int` value `d` is `k`, with a
`Bool` result; called by the multiplexer of the lifts for the layer whose data
`ir.ext` is. The core provides it for IR of the `test` dialect (`ext === nothing`).
"""
function discriminator_test!(@nospecialize(ext), b::Builder, d::Value, k::Int)
    ext === nothing || error("the multiplexer needs `discriminator_test!` for $(typeof(ext))")
    return value!(b, K_TEST_EQ, d, Literal(k); type = Bool)
end

## blocks

# A new block of `cfg`, after its others, with arguments of these types.
function add_block!(ir::IR, cfg::Op, types = ())
    r = new_region!(ir, cfg)
    push!(ir.region_lists[ir.op_regions[cfg.id]], r)
    for T in types
        add_region_arg!(ir, r, T)
    end
    return r
end

# Point edge `e` at `t` with arguments `args`.
function set_edge!(ir::IR, e::Edge, t::Target, args::AbstractVector)
    op = e.op
    words = Operand[]
    append!(words, operands(ir, op))
    lens = Int[]
    for k in 1:ir.op_nedges[op.id]
        a = k == e.k ? Operand[encode!(ir, x) for x in args] : collect(arguments(ir, Edge(op, k)))
        append!(words, a)
        push!(lens, length(a))
    end
    set_words!(ir, op, words, lens)
    ir.edge_target[edge_row(ir, e)] = t
    empty!(ir.domcache)
end

## the multiplexer

struct Mux
    block::Region
    entries::Vector{Region}
    offset::Dict{Region, Int}
    nargs::Dict{Region, Int}
    disc::Int                   # position of the discriminator among the arguments, or 0
    extra::Vector{Int}          # positions of the extra arguments
    absorb::Bool
end

entry_index(m::Mux, e::Region) = findfirst(==(e), m.entries) - 1

"""
    create_mux!(ir, cfg, entries; absorb=false, extra_types=()) -> Mux

A multiplexer block for the distinct blocks `entries` (see the top of this file); the
edges are redirected and the dispatch made separately.
"""
function create_mux!(ir::IR, cfg::Op, entry_list; absorb::Bool = false, extra_types = ())
    entries = unique(entry_list)
    m = add_block!(ir, cfg)
    offset = Dict{Region, Int}()
    nargs = Dict{Region, Int}()
    for e in entries
        offset[e] = length(ir.reg_args[m.id])
        ea = collect(arguments(ir, e))
        nargs[e] = length(ea)
        if absorb
            for v in ea
                push!(ir.reg_args[m.id], v)
                ir.val_def[v.id] = -m.id
                ir.val_index[v.id] = length(ir.reg_args[m.id])
            end
            empty!(ir.reg_args[e.id])
        else
            for v in ea
                add_region_arg!(ir, m, type(ir, v))
            end
        end
    end
    disc = 0
    if length(entries) > 1
        add_region_arg!(ir, m, Int)
        disc = length(ir.reg_args[m.id])
    end
    extra = Int[]
    for T in extra_types
        add_region_arg!(ir, m, T)
        push!(extra, length(ir.reg_args[m.id]))
    end
    return Mux(m, entries, offset, nargs, disc, extra, absorb)
end

# The arguments an edge to entry `e` with `args` (and `extra`) carries to the multiplexer.
function mux_args(ir::IR, m::Mux, e::Region, args, extra = ())
    out = Any[Absent() for _ in arguments(ir, m.block)]
    for k in 1:m.nargs[e]
        out[m.offset[e] + k] = unpack(ir, args[k])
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
    set_edge!(ir, e, entry(m.block), mux_args(ir, m, t, collect(arguments(ir, e)), extra))
end

# What the dispatch passes to entry `e`: its slice, except where `live` says no edge
# into the multiplexer carries a value (absent then); nothing if the entry absorbed
# its arguments.
function slice(ir::IR, m::Mux, e::Region, live)
    m.absorb && return Any[]
    args = arguments(ir, m.block)
    return Any[live === nothing || (m.offset[e] + k) in live ? args[m.offset[e] + k] : Absent()
               for k in 1:m.nargs[e]]
end

"""
    dispatch!(ir, m; excluded=(), live=nothing, from=m.block)

End block `from` (the multiplexer's, by default) in the dispatch to the entries of `m`
not in `excluded`: a chain of discriminator tests, the last entry the default.
"""
function dispatch!(ir::IR, m::Mux; excluded = (), live = nothing, from::Region = m.block)
    cfg = owner(ir, m.block)
    targets = [e for e in m.entries if !(e in excluded)]
    isempty(targets) && error("a dispatch needs a target")
    cur = from
    for (i, e) in enumerate(targets)
        b = Builder(ir, at_end(cur))
        if i == length(targets)
            br!(b, e, slice(ir, m, e, live)...)
        else
            c = discriminator_test!(ir.ext, b, arguments(ir, m.block)[m.disc], entry_index(m, e))
            if i == length(targets) - 1
                last_e = targets[end]
                add!(b, K_CONDBR, c; edges = ((entry(e), slice(ir, m, e, live)),
                                              (entry(last_e), slice(ir, m, last_e, live))))
                return
            end
            nxt = add_block!(ir, cfg)
            add!(b, K_CONDBR, c; edges = ((entry(e), slice(ir, m, e, live)), (entry(nxt), ())))
            cur = nxt
        end
    end
end

# The positions among `m`'s arguments that some edge into it gives a value.
function live_positions(ir::IR, m::Mux)
    live = Set{Int}()
    cfg = owner(ir, m.block)
    note(args) = for (i, o) in enumerate(args)
        isabsent(o) || push!(live, i)
    end
    first(regions(ir, cfg)) == m.block && note(operands(ir, cfg))
    for r in regions(ir, cfg)
        t = terminator(ir, r)
        (t === nothing || !isexplicit(ir, t)) && continue
        for e in edges(ir, t)
            target(ir, e) == entry(m.block) && note(arguments(ir, e))
        end
    end
    return live
end


## irreducible control flow

# The blocks of a `cfg` as a graph: successors per block (one entry per edge).
function block_graph(ir::IR, cfg::Op)
    rs = collect(regions(ir, cfg))
    index = Dict(r => i for (i, r) in enumerate(rs))
    succs = [Int[] for _ in rs]
    for (i, r) in enumerate(rs)
        t = terminator(ir, r)
        (t === nothing || !isexplicit(ir, t)) && continue
        for e in edges(ir, t)
            tg = target(ir, e)
            isentry(tg) && haskey(index, Region(tg.id)) && push!(succs[i], index[Region(tg.id)])
        end
    end
    return rs, succs
end

# Strongly connected components of the subgraph on `nodes`, without the edges into
# `cut` (Tarjan, iterative). Each is a sorted vector; trivial ones (one node, no self
# edge) are left out.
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

# The first cycle of the graph with more than one entry, nested ones included: a cycle
# with one entry is searched again without the edges back into that entry. Returns the
# cycle and its entries (sorted), or `nothing`. The cfg's first block, which the
# function enters, is never one of several entries: whatever branches into a cycle
# holding it is reached from it, so is in the cycle too.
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

Route the edges into each cycle of `cfg`'s blocks that has more than one entry
(irreducible control flow) through a multiplexer that absorbs the entries' arguments,
until none is left. Returns how many multiplexers it made.
"""
function make_reducible!(ir::IR, cfg::Op)
    n = 0
    budget = 4 * length(regions(ir, cfg)) + 16     # each multiplexer removes an entry
    while true
        rs, succs = block_graph(ir, cfg)
        found = irreducible_cycle(succs, Set(1:length(rs)), Set{Int}())
        found === nothing && return n
        comp, entries = found
        n += 1
        n > budget && error("make_reducible! does not converge")
        targets = rs[entries]
        m = create_mux!(ir, cfg, targets; absorb = true)
        # every edge into an entry, from outside the cycle and inside, in block order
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
