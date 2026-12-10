# Control transfer. A terminator has edges; an edge names a target and carries arguments
# that bind the target's slots. An explicit terminator (`br`, `continue`, `break`,
# `return`) stores its edges. An owner-directed terminator (`yield`) hands its forwarded
# operands to its region's owner, and the owner's `RegionOwner` interface says where they
# go: it has one edge per successor the interface names, all carrying the same operands.
# Owners also make transfers no terminator shows: entering an operation's first region,
# dispatching into the arms of an `if`. `transfers` and `incoming` report both kinds.

function owner_interface(ir::IR, op::Op)
    o = kindinfo(ir.op_kind[op.id]).owner
    o === nothing && throw(ArgumentError("$(ir.op_kind[op.id]) does not own regions"))
    return o
end

# What the region-owner interface of `op`'s kind answers (see `RegionOwner`), as the
# dialect gives it: a tuple, range or view (or any collection), not copied. These are the
# contract of a dialect author; passes ask `transfers`, `incoming` and `edges`.
# Where control can go when `op` is reached:
entry_successors(ir::IR, op::Op) = owner_interface(ir, op).entry_successors(ir, op)
# where it can go when region `r` of `op` ends in its owner-directed terminator:
region_successors(ir::IR, op::Op, r::Region) =
    owner_interface(ir, op).region_successors(ir, op, r)
# the indices of the operands `op` forwards when it transfers to entry successor `t`:
entry_operands(ir::IR, op::Op, t::Target) = owner_interface(ir, op).entry_operands(ir, op, t)
# the slots of `t` that `op` produces itself when it transfers control there:
produced(ir::IR, op::Op, t::Target) = owner_interface(ir, op).produced(ir, op, t)
# the regions of `op` that a `continue` may re-enter:
reentry_regions(ir::IR, op::Op) =
    ownsregions(ir.op_kind[op.id]) ? owner_interface(ir, op).reentry(ir, op) : ()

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

The edges of terminator `term`, one per successor occurrence. Empty for `unreachable`.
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

# The operand words that carry `e`'s arguments.
function edge_words(ir::IR, e::Edge)
    s = edge_slots(ir, e)
    return ReadView(ir.operands, ir.op_opnd[e.op.id] + Int32(first(s) - 1), Int32(length(s)))
end

"""
    arguments(ir, e::Edge) -> AbstractVector

The arguments `e` carries, as [`operands`](@ref) gives them. Throws a `BoundsError` for an
edge an explicit terminator no longer has (an `Edge` expires when the terminator is
edited). Every edge of an owner-directed terminator (`yield`) carries the same operands,
those it forwards, which are what this gives for any of them.
"""
function arguments(ir::IR, e::Edge)
    checkop(ir, e.op)
    if isexplicit(ir, e.op)
        1 <= e.k <= ir.op_nedges[e.op.id] || throw(BoundsError(edges(ir, e.op), e.k))
    else
        isterminator(ir.op_kind[e.op.id]) || throw(ArgumentError("$(e.op) is not a terminator"))
    end
    s = edge_slots(ir, e)
    return OperandView(ir, ir.op_opnd[e.op.id] + Int32(first(s) - 1), Int32(length(s)))
end


const NO_VALUES = Value[]

"""
    signature(ir, target) -> AbstractVector{Value}

The values a transfer to `target` binds, in order: a region's arguments (its entry), an
operation's results (its completion), none for the function exit. [`def`](@ref) is the
inverse. A view, which expires when the target's signature is edited.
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

The operation target `t` belongs to: the one it completes ([`completion`](@ref)), or the
one that owns the region it enters ([`entry`](@ref)): the `if` of an arm, the loop a
`continue` re-enters, the `cfg` of a block. `nothing` for the entry of the function's
root region and for the [`function_exit`](@ref), which belong to no operation. `t` is a
target of `ir`'s live operations and regions (as [`target`](@ref) gives them).
"""
function owner(ir::IR, t::Target)
    iscompletion(t) && return Op(t.id)
    isentry(t) && return owner(ir, Region(t.id))
    return nothing
end

"""
    Transfer

One control transfer. `source` is the terminator `Edge` it leaves by or, for a transfer
an operation that owns regions makes itself (entering a region, or completing without
entering one), that `Op`. `target` is where it goes. `inputs` has one entry per value of
the target's [`signature`](@ref): the `Use` whose operand ([`operand`](@ref)) is passed
to it (which may be `Absent`), or `nothing` where the owner produces the value itself
(the induction variable of a counted loop). A transfer into a target without slots, such as a `return`
to the function exit, has no inputs; what a `return` returns is an operand of its own.

`t.source`, `t.target` and `t.inputs` (indexed like the signature) are what a client
reads; the constructor, the field order and the container type of `inputs` are not part
of the API, and a client does not modify them. A `Transfer` describes the IR as it was
when it was found: ask again after an edit.
Operand edits ([`setoperand!`](@ref), [`replace_uses!`](@ref)) leave the positions its
`Use`s name in place, but which of an owner's operands it forwards where may depend on
them.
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

The operation a transfer leaves from: the terminator of its `Edge`, or the operation that
owns regions and makes it itself. Also for the source [`add_input!`](@ref) hands its
`value` callback.
"""
source_op(tr::Transfer) = source_op(tr.source)
source_op(e::Edge) = e.op
source_op(op::Op) = op

# Map operands `idx` of `src`, which are forwarded, onto `t`'s slots, skipping the ones
# `o` produces. Returns `nothing` when the counts do not match, which the verifier reports.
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

# (a function barrier: what a dialect's callbacks answer has a type known only here)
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

# What an owner's callbacks answer (indices, slots) is read by `length` and indexing alone
# where its type is not known: inference compiles a call on an argument of unknown type
# against the methods that could take it when they are few (`all`, `in`), and a package
# that adds one more of those (GPUArrays' `all` for its arrays) invalidates that code.

# Whether `prod` names distinct slots of a signature of `n`.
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

# What `edge` binds to each slot of its target, as in `Transfer`; `nothing` if the number
# of arguments does not fit the target.
function transfer_inputs(ir::IR, e::Edge)
    t = target(ir, e)
    o = isexplicit(ir, e.op) ? nothing : owner(ir, ir.op_parent[e.op.id])
    return forward(ir, o, t, e.op, edge_slots(ir, e))
end

"""What `op` binds to the slots of entry successor `t`, or `nothing` on a mismatch."""
function entry_inputs(ir::IR, op::Op, t::Target)
    return forward(ir, op, t, op, entry_operands(ir, op, t))
end

# Push to `out` the transfers terminator `term` makes into targets `want` accepts. One per
# edge: an owner-directed terminator forwards the same operands to each of its owner's
# successors. A transfer whose arguments do not fit its target is left out, or with
# `strict` refused (see `strict_incoming`).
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

# Push the transfers `op`, which owns regions, makes when it is reached: one per distinct
# entry successor (`entry_operands` names one set of operands per target).
function push_entry_transfers!(out::Vector{Transfer}, ir::IR, op::Op, want::F,
                               strict::Bool = false) where {F}
    return push_entry_transfers!(out, ir, op, want, strict, entry_successors(ir, op))
end
function push_entry_transfers!(out::Vector{Transfer}, ir::IR, op::Op, want::F, strict::Bool,
                               succs) where {F}
    for j in 1:length(succs)::Int
        t = succs[j]::Target
        # (once per target, however often the owner names it)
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

Every control transfer in `ir`, in one walk: the transfers operations that own regions
make when they are reached (entering a region, or completing directly), one per target
however often the owner names it, and one per edge of every terminator, including those
into targets without slots (a `yield` from an `if` without results, a `break` to a
`block` without results, a `return`) and each of two edges to the same target. A
transfer whose arguments do not fit its target, which the verifier reports, is left out.
They come in the order of [`walk`](@ref): an owner's own transfers when it is reached,
then those of the terminators inside it; a terminator's in the order of its edges. On
verified IR,
the transfers whose target is `t` are exactly [`incoming(ir, t)`](@ref incoming), in the
same order. The function's root region is entered by its caller, which is not a
transfer here.
"""
function transfers(ir::IR)
    out = Transfer[]
    any_target = Returns(true)
    walk(ir) do op
        # (a dialect's explicit terminator may own regions too)
        k = ir.op_kind[op.id]
        ownsregions(k) && push_entry_transfers!(out, ir, op, any_target)
        isterminator(k) && push_edge_transfers!(out, ir, op, any_target)
    end
    return out
end

"""
    incoming(ir, target) -> Vector{Transfer}

Every transfer into `target`: those its owner makes itself and every terminator edge.
Walks what the target's owner holds (all of `ir` for the function exit); to look at the
transfers into many targets, [`transfers`](@ref) finds them all in one walk.
"""
function incoming(ir::IR, t::Target)
    result = Transfer[]
    collect_incoming!(result, ir, t, false)
    return result
end

function collect_incoming!(result::Vector{Transfer}, ir::IR, t::Target, strict::Bool)
    # (the root is entered by the caller)
    isentry(t) && owner(ir, Region(t.id)) === nothing && return result
    return collect_incoming!(result, ir, owner(ir, t), ==(t), strict)
end

# The transfers into the targets `want` accepts, all of which belong to `scope` (or to
# nothing: the function exit), in one walk of what it holds.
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
