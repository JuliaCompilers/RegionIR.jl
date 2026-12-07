# Control transfer. A terminator has edges; an edge names a target and carries arguments
# that bind the target's slots. An explicit terminator (`br`, `continue`, `break`,
# `return`) stores its edges. An owner-directed terminator (`yield`) hands its forwarded
# operands to its region's owner, and the owner's `RegionOwner` interface says where they
# go: it has one edge per successor the interface names, all carrying the same operands.
# Owners also make transfers no terminator shows: entering an operation's first region,
# dispatching into the arms of an `if`. `incoming` reports both kinds.

function owner_interface(ir::IR, op::Op)
    o = kindinfo(ir.op_kind[op.id]).owner
    o === nothing && throw(ArgumentError("$(ir.op_kind[op.id]) does not own regions"))
    return o
end

"""
    entry_successors(ir, op) -> Vector{Target}

Where control can go when `op`, which owns regions, is reached.
"""
entry_successors(ir::IR, op::Op) =
    Target[owner_interface(ir, op).entry_successors(ir, op)...]

"""
    region_successors(ir, op, r) -> Vector{Target}

Where control can go when region `r` of `op` ends in its owner-directed terminator.
"""
region_successors(ir::IR, op::Op, r::Region) =
    Target[owner_interface(ir, op).region_successors(ir, op, r)...]

"""The indices of the operands `op` forwards when it transfers to entry successor `t`."""
entry_operands(ir::IR, op::Op, t::Target) =
    Int[owner_interface(ir, op).entry_operands(ir, op, t)...]

"""The slots of `t` that `op` produces itself when it transfers control there."""
produced(ir::IR, op::Op, t::Target) = Int[owner_interface(ir, op).produced(ir, op, t)...]

"""The regions of `op` that a `continue` may re-enter."""
reentry_regions(ir::IR, op::Op) =
    ownsregions(ir.op_kind[op.id]) ? Region[owner_interface(ir, op).reentry(ir, op)...] :
                                     Region[]

"""
    edges(ir, term) -> Vector{Edge}

The edges of terminator `term`, one per successor occurrence. Empty for `unreachable`.
"""
function edges(ir::IR, term::Op)
    ki = kindinfo(kind(ir, term))
    if ki.terminator == EXPLICIT
        return [Edge(term, k) for k in 1:ir.op_nedges[term.id]]
    elseif ki.terminator == OWNER_DIRECTED
        n = length(yield_successors(ir, term))
        return [Edge(term, k) for k in 1:n]
    end
    throw(ArgumentError("$term is not a terminator"))
end

function yield_successors(ir::IR, term::Op)
    r = ir.op_parent[term.id]
    o = owner(ir, r)
    o === nothing && return Target[]
    ownsregions(ir.op_kind[o.id]) || return Target[]
    return region_successors(ir, o, r)
end

isexplicit(ir::IR, term::Op) = kindinfo(ir.op_kind[term.id]).terminator == EXPLICIT

edge_row(ir::IR, e::Edge) = ir.op_edges[e.op.id] + e.k

"""The target of edge `e`."""
function target(ir::IR, e::Edge)
    if isexplicit(ir, e.op)
        1 <= e.k <= ir.op_nedges[e.op.id] || throw(BoundsError(edges(ir, e.op), e.k))
        return ir.edge_target[edge_row(ir, e)]
    end
    return yield_successors(ir, e.op)[e.k]
end

"""The terminator edge `e` leaves from."""
source(ir::IR, e::Edge) = e.op

"""The indices into `op`'s operand words (see [`Use`](@ref)) that carry `e`'s arguments."""
function edge_slots(ir::IR, e::Edge)
    if isexplicit(ir, e.op)
        row = edge_row(ir, e)
        off = ir.edge_off[row]
        return (off + 1):(off + ir.edge_len[row])
    end
    fwd = kindinfo(ir.op_kind[e.op.id]).forwarded
    return fwd:Int(ir.op_nown[e.op.id])
end

"""The arguments `e` carries."""
function arguments(ir::IR, e::Edge)
    s = edge_slots(ir, e)
    return ReadView(ir.operands, ir.op_opnd[e.op.id] + Int32(first(s) - 1), Int32(length(s)))
end

"""The uses that `e`'s arguments are."""
edge_uses(ir::IR, e::Edge) = [Use(e.op, i) for i in edge_slots(ir, e)]

"""
    signature(ir, target) -> Vector{Slot}

The slots a transfer to `target` binds: a region's arguments, an operation's results,
nothing for the function exit.
"""
function signature(ir::IR, t::Target)
    n = if isentry(t)
        length(ir.reg_args[t.id])
    elseif iscompletion(t)
        Int(ir.op_nres[t.id])
    else
        0
    end
    return [Slot(t, k) for k in 1:n]
end

"""The value slot `s` binds."""
function binding(ir::IR, s::Slot)
    t = s.target
    isentry(t) && return ir.reg_args[t.id][s.k]
    iscompletion(t) && return results(ir, Op(t.id))[s.k]
    throw(ArgumentError("the function exit has no slots"))
end

type(ir::IR, s::Slot) = type(ir, binding(ir, s))

"""
    Incoming

One transfer into a target. `source` is the terminator `Edge` or, for a transfer the
owner makes itself, the owning `Op`. `inputs` has one entry per slot of the target: the
`Use` whose operand is forwarded there, or `nothing` where the owner produces the value.
"""
struct Incoming
    source::Union{Edge, Op}
    inputs::Vector{Union{Use, Nothing}}
end
Base.:(==)(a::Incoming, b::Incoming) = a.source == b.source && a.inputs == b.inputs
Base.hash(a::Incoming, h::UInt) = hash(a.inputs, hash(a.source, h))

# Map the forwarded uses onto `t`'s slots, skipping the ones `o` produces. Returns
# `nothing` when the counts do not match, which the verifier reports.
function forward(ir::IR, o::Union{Op, Nothing}, t::Target, uses::Vector{Use})
    n = length(signature(ir, t))
    prod = o === nothing ? Int[] : produced(ir, o, t)
    allunique(prod) && all(k -> 1 <= k <= n, prod) || return nothing
    n - length(prod) == length(uses) || return nothing
    inputs = Vector{Union{Use, Nothing}}(undef, n)
    j = 0
    for k in 1:n
        if k in prod
            inputs[k] = nothing
        else
            j += 1
            inputs[k] = uses[j]
        end
    end
    return inputs
end

"""
    transfer_inputs(ir, edge) -> Union{Vector{Union{Use,Nothing}}, Nothing}

What `edge` binds to each slot of its target, as in [`Incoming`](@ref); `nothing` if the
number of arguments does not fit the target.
"""
function transfer_inputs(ir::IR, e::Edge)
    t = target(ir, e)
    o = isexplicit(ir, e.op) ? nothing : owner(ir, ir.op_parent[e.op.id])
    return forward(ir, o, t, edge_uses(ir, e))
end

"""What `op` binds to the slots of entry successor `t`, or `nothing` on a mismatch."""
function entry_inputs(ir::IR, op::Op, t::Target)
    uses = [Use(op, i) for i in entry_operands(ir, op, t)]
    return forward(ir, op, t, uses)
end

"""
    incoming(ir, target) -> Vector{Incoming}

Every transfer into `target`: the owner's own transfers and every terminator edge.
"""
function incoming(ir::IR, t::Target)
    result = Incoming[]
    scope = if isentry(t)
        o = owner(ir, Region(t.id))
        o === nothing && return result      # the root is entered by the caller
        o
    elseif iscompletion(t)
        Op(t.id)
    else
        nothing
    end
    if scope !== nothing && t in entry_successors(ir, scope)
        inputs = entry_inputs(ir, scope, t)
        inputs === nothing || push!(result, Incoming(scope, inputs))
    end
    visit = function (op)
        isterminator(ir.op_kind[op.id]) || return
        for e in edges(ir, op)
            target(ir, e) == t || continue
            inputs = transfer_inputs(ir, e)
            inputs === nothing || push!(result, Incoming(e, inputs))
        end
    end
    if scope === nothing
        walk(visit, ir)
    else
        for r in regions(ir, scope)
            walk(visit, ir, r)
        end
    end
    return result
end
