# Each terminator edge carries arguments to a target. Explicit terminators store their
# edges. For a `yield`, the owner supplies the targets and the terminator forwards the
# same operands to each. Owners can also transfer control directly, for example when an
# `if` enters an arm. `transfers` and `incoming` include both sources.

function owner_interface(ir::IR, op::Op)
    o = kindinfo(ir.op_kind[op.id]).owner
    o === nothing && throw(ArgumentError("$(ir.op_kind[op.id]) does not own regions"))
    return o
end

# These calls return collections from the dialect without copying them. Passes use
# `transfers`, `incoming` and `edges` to interpret them.
entry_successors(ir::IR, op::Op) = owner_interface(ir, op).entry_successors(ir, op)
region_successors(ir::IR, op::Op, r::Region) =
    owner_interface(ir, op).region_successors(ir, op, r)
entry_operands(ir::IR, op::Op, t::Target) = owner_interface(ir, op).entry_operands(ir, op, t)
produced(ir::IR, op::Op, t::Target) = owner_interface(ir, op).produced(ir, op, t)
reentry_regions(ir::IR, op::Op) =
    ownsregions(ir.op_kind[op.id]) ? owner_interface(ir, op).reentry(ir, op) : ()
applied_regions(ir::IR, op::Op) =
    ownsregions(ir.op_kind[op.id]) ? owner_interface(ir, op).applied(ir, op) : ()

# Whether a callback's collection names region `r`. Avoid `in`, as for `has_slot`.
function has_region(rs, r::Region)
    for i in 1:length(rs)::Int
        rs[i] == r && return true
    end
    return false
end

# The applied region that an edge from region `r` to target `t` would leave, or `nothing`.
# Walk outward from `r` only as far as the owner of `t`.
function applied_exit(ir::IR, t::Target, r::Region)
    o = owner(ir, t)
    while r != NO_REGION
        own = owner(ir, r)
        own === nothing && return nothing
        has_region(applied_regions(ir, own), r) && return r
        own == o && return nothing
        r = ir.op_parent[own.id]
    end
    return nothing
end

"""The edges of a terminator, `Edge(term, 1)` to `Edge(term, n)`."""
struct EdgeList <: AbstractVector{Edge}
    op::Op
    n::Int32
end
Base.size(es::EdgeList) = (Int(es.n),)
Base.@propagate_inbounds function Base.getindex(es::EdgeList, k::Int)
    @boundscheck checkbounds(es, k)
    return Edge(es.op, k)
end
Base.IndexStyle(::Type{EdgeList}) = IndexLinear()

"""
    edges(ir, term) -> AbstractVector{Edge}

Return one edge per successor occurrence of `term`, in order. An `unreachable` and the
`yield` of an applied region (see [`RegionOwner`](@ref)) have no edges.
"""
function edges(ir::IR, term::Op)
    ki = kindinfo(kind(ir, term))
    if ki.terminator == EXPLICIT
        return EdgeList(term, ir.op_nedges[term.id])
    elseif ki.terminator == OWNER_DIRECTED
        return EdgeList(term, length(yield_successors(ir, term))::Int)
    end
    throw(ArgumentError("$term is not a terminator"))
end

function yield_successors(ir::IR, term::Op)
    r = ir.op_parent[term.id]
    o = owner(ir, r)
    o === nothing && return ()
    ownsregions(ir.op_kind[o.id]) || return ()
    return region_successors(ir, o, r)
end

isexplicit(ir::IR, term::Op) = kindinfo(ir.op_kind[term.id]).terminator == EXPLICIT

# The first operand that an owner-directed terminator forwards. On verified IR, one without
# successors yields from an applied region, and its owner uses all its operands.
function first_forwarded(ir::IR, term::Op, ki::KindInfo)
    length(yield_successors(ir, term))::Int == 0 && return Int(ir.op_nown[term.id]) + 1
    return ki.forwarded
end

edge_row(ir::IR, e::Edge) = ir.op_edges[e.op.id] + e.k

"""
    target(ir, e) -> Target

The target of edge `e`.
"""
function target(ir::IR, e::Edge)
    if isexplicit(ir, e.op)
        1 <= e.k <= ir.op_nedges[e.op.id] || throw(BoundsError(edges(ir, e.op), e.k))
        return ir.edge_target[edge_row(ir, e)]
    end
    return yield_successors(ir, e.op)[e.k]::Target
end

"""Indices of the operands that carry the arguments of `e` (see [`Use`](@ref))."""
function edge_slots(ir::IR, e::Edge)
    if isexplicit(ir, e.op)
        row = edge_row(ir, e)
        off = ir.edge_off[row]
        return (off + 1):(off + ir.edge_len[row])
    end
    fwd = kindinfo(ir.op_kind[e.op.id]).forwarded
    return fwd:Int(ir.op_nown[e.op.id])
end

# The operand words that carry `e`'s arguments.
function edge_words(ir::IR, e::Edge)
    s = edge_slots(ir, e)
    return ReadView(ir.operands, ir.op_opnd[e.op.id] + Int32(first(s) - 1), Int32(length(s)))
end

"""
    arguments(ir, e::Edge) -> AbstractVector

Return the arguments of edge `e` in the same form as [`operands`](@ref). All edges of an
owner-directed terminator such as `yield` carry the same arguments.

An `Edge` expires when its terminator changes. If the terminator no longer has the
requested edge, this throws a `BoundsError`.
"""
function arguments(ir::IR, e::Edge)
    checkop(ir, e.op)
    if isexplicit(ir, e.op)
        1 <= e.k <= ir.op_nedges[e.op.id] || throw(BoundsError(edges(ir, e.op), e.k))
    else
        isterminator(ir.op_kind[e.op.id]) || throw(ArgumentError("$(e.op) is not a terminator"))
        1 <= e.k <= length(yield_successors(ir, e.op))::Int ||
            throw(BoundsError(edges(ir, e.op), e.k))
    end
    s = edge_slots(ir, e)
    return OperandView(ir, ir.op_opnd[e.op.id] + Int32(first(s) - 1), Int32(length(s)))
end


const NO_VALUES = Value[]

"""
    signature(ir, target) -> AbstractVector{Value}

Return a view of the values bound by a transfer to `target`. A region entry binds
arguments, an operation's completion binds results, and the function exit binds nothing.
[`def`](@ref) gives the inverse mapping. The view expires when the signature changes.
"""
function signature(ir::IR, t::Target)
    isentry(t) && return arguments(ir, Region(t.id))
    iscompletion(t) && return results(ir, Op(t.id))
    return ReadView(NO_VALUES, Int32(0), Int32(0))
end

# The value slot `s` binds.
function binding(ir::IR, s::Slot)
    t = s.target
    isentry(t) && return ir.reg_args[t.id][s.k]
    iscompletion(t) && return results(ir, Op(t.id))[s.k]
    throw(ArgumentError("the function exit has no slots"))
end

"""
    owner(ir, t::Target) -> Union{Op, Nothing}

For a [`completion`](@ref), return the operation that completes at `t`. For an
[`entry`](@ref), return the owner of the region. For example, an arm belongs to its
`if`, a loop body to its loop and a basic block to its `cfg`. The root entry and
[`function_exit`](@ref) have no owner and return `nothing`.

Use a target of a live operation or region, such as one returned by [`target`](@ref).
"""
function owner(ir::IR, t::Target)
    iscompletion(t) && return Op(t.id)
    isentry(t) && return owner(ir, Region(t.id))
    return nothing
end

"""
    Transfer

One control transfer. Read its three properties directly.

- `source` is a terminator's `Edge` or the `Op` that enters a region or completes
  directly.
- `target` is the destination.
- `inputs` has one entry for each slot of the destination's [`signature`](@ref). A `Use`
  identifies the operand passed to that slot (possibly `Absent`). Read it with
  [`operand`](@ref). A `nothing` entry means the owner produces the value itself, as a
  counted loop does for its induction variable.

A transfer to a target without slots has no inputs. For example, `return` takes the
returned value as its own operand. Use [`transfer`](@ref) to inspect a terminator edge and
[`bindings`](@ref) to pair inputs with their destination values.

Treat a transfer as a read-only snapshot. Query again after any edit. Even
[`setoperand!`](@ref) and [`replace_uses!`](@ref), which preserve operand positions, can
change which operands an owner forwards. The constructor, field order and container type
of `inputs` are private.
"""
struct Transfer
    source::Union{Edge, Op}
    target::Target
    inputs::Vector{Union{Use, Nothing}}
end
Base.:(==)(a::Transfer, b::Transfer) =
    a.source == b.source && a.target == b.target && a.inputs == b.inputs
Base.hash(a::Transfer, h::UInt) = hash(a.inputs, hash(a.target, hash(a.source, h)))

"""
    source_op(x::Union{Transfer, Edge, Op}) -> Op

Return the operation that initiates a transfer. For an edge this is its terminator. For a
direct transfer this is the owner itself. Also accepts the source passed to the `value`
callback of [`add_input!`](@ref).
"""
source_op(tr::Transfer) = source_op(tr.source)
source_op(e::Edge) = e.op
source_op(op::Op) = op

"""
    bindings(ir, tr::Transfer)

Iterate over `(v, u)` pairs in [`signature`](@ref) order. This is equivalent to
`zip(signature(ir, tr.target), tr.inputs)`. Each destination value `v` receives the
[`operand`](@ref) at use `u`, possibly `Absent()`. If `u === nothing`, the owner
produces the value itself (for example, a counted loop's induction variable).

An emitter can use these pairs for assignments and an analysis for joins. Query again
after editing the IR.
"""
bindings(ir::IR, tr::Transfer) = zip(signature(ir, tr.target), tr.inputs)

# Match forwarded operand indices to target slots, skipping slots that the owner produces.
# Return `nothing` on an arity mismatch so the verifier can report it.
function forward(ir::IR, o::Union{Op, Nothing}, t::Target, src::Op, idx)
    n = nslots(ir, t)
    if o === nothing
        n == length(idx) || return nothing
        inputs = Vector{Union{Use, Nothing}}(undef, n)
        for (k, i) in enumerate(idx)
            inputs[k] = Use(src, i)
        end
        return inputs
    end
    return forward(src, n, idx, produced(ir, o, t))
end

# Specialize here on the collections returned by the dialect callbacks.
function forward(src::Op, n::Int, idx, prod)
    valid_slots(prod, n) || return nothing
    n - length(prod)::Int == length(idx)::Int || return nothing
    inputs = Vector{Union{Use, Nothing}}(undef, n)
    j = 0
    for k in 1:n
        if has_slot(prod, k)
            inputs[k] = nothing
        else
            j += 1
            i = idx[j]
            i isa Int || return nothing
            inputs[k] = Use(src, i)
        end
    end
    return inputs
end

# Use length and indexing on callback results of unknown type. Calls to `all` or `in` here
# can specialize on the current method set and trigger recompilation when a package such
# as GPUArrays adds a method.

# Check that `prod` names distinct slots in a signature of length `n`.
function valid_slots(prod, n::Int)
    for i in 1:length(prod)::Int
        k = prod[i]
        k isa Int && 1 <= k <= n || return false
        for j in 1:i-1
            prod[j] === k && return false
        end
    end
    return true
end

function has_slot(prod, k::Int)
    for i in 1:length(prod)::Int
        prod[i] === k && return true
    end
    return false
end

# Return the inputs for `e` in signature order, or `nothing` if the arity is wrong.
function transfer_inputs(ir::IR, e::Edge)
    t = target(ir, e)
    o = isexplicit(ir, e.op) ? nothing : owner(ir, ir.op_parent[e.op.id])
    return forward(ir, o, t, e.op, edge_slots(ir, e))
end

# Does a transfer use operand `i` to fill a slot? Include explicit edge arguments,
# terminator operands forwarded to the owner and operands the owner forwards on entry.
# Assumes valid edges and owners.
function transfer_input(ir::IR, op::Op, i::Integer)
    i > ir.op_nown[op.id] && return true
    ki = kindinfo(ir.op_kind[op.id])
    ki.terminator == OWNER_DIRECTED && i >= first_forwarded(ir, op, ki) && return true
    ki.owner === nothing && return false
    succs = entry_successors(ir, op)
    for j in 1:length(succs)::Int
        idx = entry_operands(ir, op, succs[j]::Target)
        for k in 1:length(idx)::Int
            idx[k] === Int(i) && return true
        end
    end
    return false
end

"""
    transfer(ir, e::Edge) -> Transfer

Return the [`Transfer`](@ref) for edge `e`, as in [`transfers`](@ref). Use
[`bindings`](@ref) to see which operands supply each slot of the destination.

For a terminator `t` with one edge, use `only(edges(ir, t))`. The `yield` of an `scf.for`
has two edges. The entry edge (test the target with [`isentry`](@ref)) feeds the next
iteration. The loop supplies the induction variable and the yielded operands supply the
remaining arguments. The completion edge passes the same operands to the loop results.

Throws a `BoundsError` for a missing edge or an `ArgumentError` if the arguments do not
fit the target (also reported by [`verify`](@ref)).
"""
function transfer(ir::IR, e::Edge)
    checkop(ir, e.op)
    isterminator(ir.op_kind[e.op.id]) || throw(ArgumentError("$(e.op) is not a terminator"))
    t = target(ir, e)
    inputs = transfer_inputs(ir, e)
    inputs === nothing && throw(ArgumentError("the arguments of $e do not fit $t"))
    return Transfer(e, t, inputs)
end

"""Return the inputs that `op` supplies to entry successor `t`, or `nothing` on a mismatch."""
function entry_inputs(ir::IR, op::Op, t::Target)
    return forward(ir, op, t, op, entry_operands(ir, op, t))
end

# Append one transfer for each edge of `term` whose target satisfies `want`. Skip
# transfers with mismatched arguments unless `strict` requires an error (see
# `strict_incoming`).
function push_edge_transfers!(out::Vector{Transfer}, ir::IR, term::Op, want::F,
                              strict::Bool = false) where {F}
    if isexplicit(ir, term)
        for k in 1:ir.op_nedges[term.id]
            e = Edge(term, k)
            t = ir.edge_target[edge_row(ir, e)]
            want(t) || continue
            inputs = forward(ir, nothing, t, term, edge_slots(ir, e))
            inputs === nothing ? malformed(strict, e, t) : push!(out, Transfer(e, t, inputs))
        end
    else
        r = ir.op_parent[term.id]
        o = owner(ir, r)
        o === nothing && return out
        ownsregions(ir.op_kind[o.id]) || return out
        for (k, t) in enumerate(region_successors(ir, o, r))
            want(t::Target) || continue
            e = Edge(term, k)
            inputs = forward(ir, o, t, term, edge_slots(ir, e))
            inputs === nothing ? malformed(strict, e, t) : push!(out, Transfer(e, t, inputs))
        end
    end
    return out
end

# Append one transfer per distinct entry successor. An owner supplies one set of operands
# per target, even if it names the same target several times.
function push_entry_transfers!(out::Vector{Transfer}, ir::IR, op::Op, want::F,
                               strict::Bool = false) where {F}
    return push_entry_transfers!(out, ir, op, want, strict, entry_successors(ir, op))
end
function push_entry_transfers!(out::Vector{Transfer}, ir::IR, op::Op, want::F, strict::Bool,
                               succs) where {F}
    for j in 1:length(succs)::Int
        t = succs[j]::Target
        named = false
        for u in 1:j-1
            succs[u]::Target == t && (named = true; break)
        end
        named && continue
        want(t) || continue
        idx = entry_operands(ir, op, t)
        own = true
        for k in 1:length(idx)::Int
            i = idx[k]
            own = i isa Int && 1 <= i <= ir.op_nown[op.id] && !istoken(words(ir, op)[i])
            own || break
        end
        inputs = own ? forward(ir, op, t, op, idx) : nothing
        inputs === nothing ? malformed(strict, op, t) : push!(out, Transfer(op, t, inputs))
    end
    return out
end

malformed(strict::Bool, @nospecialize(src), t::Target) =
    strict && throw(ArgumentError("the transfer from $src does not fit $t"))

"""
    transfers(ir) -> Vector{Transfer}

Collect all control transfers in [`walk`](@ref) order. Each owner contributes one direct
transfer per distinct entry successor, including direct completion. Each terminator
contributes one transfer per edge in edge order, even when two edges have the same target.

Include targets without slots, such as a `return`, a `yield` from an `if` without results
or a `break` to a `block` without results. The caller enters the root region, so that
entry has no transfer in the IR.

Skip transfers whose arguments do not fit the target. On verified IR, filtering by target
`t` gives exactly [`incoming(ir, t)`](@ref incoming), in the same order.
"""
function transfers(ir::IR)
    out = Transfer[]
    any_target = Returns(true)
    walk(ir) do op
        # An explicit terminator can also own regions.
        k = ir.op_kind[op.id]
        ownsregions(k) && push_entry_transfers!(out, ir, op, any_target)
        isterminator(k) && push_edge_transfers!(out, ir, op, any_target)
    end
    return out
end

"""
    incoming(ir, target) -> Vector{Transfer}

Return the transfers into `target` from its owner and from terminator edges. This walks
the owner's regions, or the whole IR for the function exit. To inspect many targets, use
[`transfers`](@ref) to collect all transfers in one walk.
"""
function incoming(ir::IR, t::Target)
    result = Transfer[]
    collect_incoming!(result, ir, t, false)
    return result
end

function collect_incoming!(result::Vector{Transfer}, ir::IR, t::Target, strict::Bool)
    # The caller enters the root region.
    isentry(t) && owner(ir, Region(t.id)) === nothing && return result
    return collect_incoming!(result, ir, owner(ir, t), ==(t), strict)
end

# Collect transfers to targets selected by `want` in one walk of their owner. For the
# function exit, walk the whole IR.
function collect_incoming!(result::Vector{Transfer}, ir::IR, scope::Union{Op, Nothing}, want::F,
                           strict::Bool) where {F}
    scope === nothing || !ownsregions(ir.op_kind[scope.id]) ||
        push_entry_transfers!(result, ir, scope, want, strict)
    visit = function (op)
        isterminator(ir.op_kind[op.id]) && push_edge_transfers!(result, ir, op, want, strict)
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
