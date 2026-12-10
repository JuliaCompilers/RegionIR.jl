# Handles. Each is a 32-bit id that means something only together with its `IR`. Ids are
# never reused within an `IR`, so a side table keyed by a handle stays valid for the life
# of the `IR`; id 0 means "none".

"""
    Op

An operation of an [`IR`](@ref). Terminators are operations too.

Handles of one kind compare with `isless`, so a pass can sort them (`sort(ops)`). The
order is deterministic for the handles of one `IR` and means nothing else: not
dominance, not source order, and nothing across two `IR`s.
"""
struct Op
    id::Int32
end

"""
    Value

An SSA value: result *k* of an operation, or argument *k* of a region. Function arguments
are the root region's arguments. Ordered as [`Op`](@ref)s are.
"""
struct Value
    id::Int32
end

"""
    Region

An ordered list of operations, with arguments, that ends in exactly one terminator.
Every region except the root is owned by an operation. Ordered as [`Op`](@ref)s are.
"""
struct Region
    id::Int32
end

const NO_OP = Op(0)
const NO_REGION = Region(0)
"""
    ROOT

The function's own region, which no operation owns: its arguments are the function's
arguments, and an imported or lifted function's body starts there.
"""
const ROOT = Region(1)

for T in (:Op, :Value, :Region)
    @eval begin
        Base.isless(a::$T, b::$T) = isless(a.id, b.id)
        Base.hash(x::$T, h::UInt) = hash(x.id, hash($(QuoteNode(T)), h))
    end
end

Base.show(io::IO, op::Op) = print(io, "Op(", op.id, ")")
Base.show(io::IO, v::Value) = print(io, "%", v.id)
Base.show(io::IO, r::Region) = print(io, "^", r.id)

"""
    Use(op, index)

One operand occurrence: slot `index` of `op`'s operand list, counting the operation's own
operands first and then the arguments of each of its edges in order. Each occurrence of
a value, including each argument on a control edge, is exactly one use.
"""
struct Use
    op::Op
    index::Int32
end
Use(op::Op, i::Integer) = Use(op, Int32(i))

"""
    Edge(op, k)

The `k`-th edge of terminator `op`: a transfer to a target, carrying arguments that bind
the target's slots.
"""
struct Edge
    op::Op
    k::Int32
end
Edge(op::Op, k::Integer) = Edge(op, Int32(k))

Base.show(io::IO, e::Edge) = print(io, "Edge(", e.op, ", ", e.k, ")")

"""
    Target

Where control can go. One of

- [`entry(r)`](@ref entry): the start of region `r`, binding its arguments;
- [`completion(op)`](@ref completion): the end of operation `op`, binding its results;
- [`function_exit`](@ref): leaving the function; binds nothing.
"""
struct Target
    tag::UInt8
    id::Int32
end

const TARGET_ENTRY = 0x01
const TARGET_COMPLETION = 0x02
const TARGET_EXIT = 0x03

"""
    entry(r) -> Target

The start of region `r`: reached by its owner, a branch, or a `continue`.
"""
entry(r::Region) = Target(TARGET_ENTRY, r.id)
"""
    completion(op) -> Target

The end of operation `op`: reached by a `yield` from one of its regions or a `break`.
"""
completion(op::Op) = Target(TARGET_COMPLETION, op.id)
"""
    function_exit

Leaving the function, through `return`.
"""
const function_exit = Target(TARGET_EXIT, 0)

"""
    isentry(t) -> Bool

Whether target `t` is the entry of a region (see [`entry_region`](@ref)).
"""
isentry(t::Target) = t.tag == TARGET_ENTRY
"""
    iscompletion(t) -> Bool

Whether target `t` is the completion of an operation (see [`completed_op`](@ref)).
"""
iscompletion(t::Target) = t.tag == TARGET_COMPLETION
"""
    isexit(t) -> Bool

Whether target `t` is the [`function_exit`](@ref).
"""
isexit(t::Target) = t.tag == TARGET_EXIT

"""
    entry_region(t) -> Region

The region whose entry `t` is.
"""
function entry_region(t::Target)
    isentry(t) || throw(ArgumentError("$t is not a region entry"))
    return Region(t.id)
end
"""
    completed_op(t) -> Op

The operation whose completion `t` is.
"""
function completed_op(t::Target)
    iscompletion(t) || throw(ArgumentError("$t is not an operation's completion"))
    return Op(t.id)
end

function Base.show(io::IO, t::Target)
    if isentry(t)
        print(io, "entry(^", t.id, ")")
    elseif iscompletion(t)
        print(io, "completion(#", t.id, ")")
    else
        print(io, "function_exit")
    end
end

"""
    Slot(target, k)

Slot `k` of `target`'s signature: argument `k` of a region, result `k` of an operation.
"""
struct Slot
    target::Target
    k::Int32
end
Slot(t::Target, k::Integer) = Slot(t, Int32(k))


## side tables

"""
    IdMap{H, T}(default)

A side table keyed by handles of type `H` (`Op`, `Value` or `Region`): a dense vector
that grows on demand and answers `default` for ids it has not stored (id 0, the handle
of nothing, included). Ids are never
reused, so an entry stays attached to its handle for the life of the `IR`.
"""
mutable struct IdMap{H, T} <: AbstractDict{H, T}
    data::Vector{T}
    set::BitVector
    default::T
end
IdMap{H, T}(default) where {H, T} = IdMap{H, T}(T[], falses(0), convert(T, default))

"""
    OpMap{T}(default)

A side table from operations to `T`s, for data a pass or an emitter keeps per operation:
a dense vector that answers `default` for an operation it holds nothing for. An entry
stays attached to its `Op` for the life of the `IR`, through every edit, since ids are
never reused; erasing an operation does not remove its entry.
"""
const OpMap{T} = IdMap{Op, T}
"""
    ValueMap{T}(default)

A side table from values to `T`s, as [`OpMap`](@ref) is for operations: what an emitter
keeps per value (a local, a register) or an analysis per value (a lattice element).
"""
const ValueMap{T} = IdMap{Value, T}

Base.haskey(m::IdMap{H}, h::H) where {H} = 1 <= h.id <= length(m.data) && m.set[h.id]
Base.getindex(m::IdMap{H}, h::H) where {H} = haskey(m, h) ? m.data[h.id] : m.default
Base.get(m::IdMap{H}, h::H, default) where {H} = haskey(m, h) ? m.data[h.id] : default
function Base.setindex!(m::IdMap{H, T}, x, h::H) where {H, T}
    h.id >= 1 || throw(ArgumentError("cannot store a value for id 0"))
    if h.id > length(m.data)
        n = max(h.id, 2 * length(m.data))
        old = length(m.data)
        resize!(m.data, n)
        resize!(m.set, n)
        for i in old+1:n
            m.data[i] = m.default
            m.set[i] = false
        end
    end
    m.data[h.id] = T === Any ? x : convert(T, x)
    m.set[h.id] = true
    return m
end
function Base.delete!(m::IdMap{H}, h::H) where {H}
    if haskey(m, h)
        m.set[h.id] = false
        m.data[h.id] = m.default
    end
    return m
end
Base.length(m::IdMap) = count(m.set)
Base.copy(m::IdMap{H, T}) where {H, T} = IdMap{H, T}(copy(m.data), copy(m.set), m.default)
function Base.iterate(m::IdMap{H}, i::Int = 1) where {H}
    i = findnext(m.set, i)
    i === nothing && return nothing
    return (H(Int32(i)) => m.data[i]), i + 1
end
