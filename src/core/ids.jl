# Each 32-bit handle belongs to a single `IR`. Zero means no handle. IDs are never reused,
# so edits preserve the keys of side tables.

"""
    Op

An operation of an [`IR`](@ref), including a terminator.

You can sort handles of the same kind with `isless` (for example, `sort(ops)`). This order
is deterministic within one `IR`. It carries no information about dominance, source order
or handles in another `IR`.
"""
struct Op
    id::Int32
end

"""
    Value

An SSA value is either a result of an operation or an argument of a region. Function
arguments belong to the root region. Values support the same ordering as [`Op`](@ref)
handles.
"""
struct Value
    id::Int32
end

"""
    Region

An ordered list of operations with arguments and exactly one terminator at the end. Every
region except the root belongs to an operation. Regions support the same ordering as
[`Op`](@ref) handles.
"""
struct Region
    id::Int32
end

const NO_OP = Op(0)
const NO_REGION = Region(0)
"""
    ROOT

The root region contains the function body and binds its arguments. It has no owner.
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

One occurrence of an operand. Count `index` from 1, starting with the operands of `op`
itself and then the arguments of each edge in order. To refer to an operand by role, use
`Use(ir, op, name[, i])`. Ask again after editing the operand list.
"""
struct Use
    op::Op
    index::Int32
end
Use(op::Op, i::Integer) = Use(op, Int32(i))

"""
    Edge(op, k)

The `k`-th edge of terminator `op`. It carries arguments to the slots of its target.
"""
struct Edge
    op::Op
    k::Int32
end
Edge(op::Op, k::Integer) = Edge(op, Int32(k))

Base.show(io::IO, e::Edge) = print(io, "Edge(", e.op, ", ", e.k, ")")

"""
    Target

The destination of a control transfer.

- [`entry(r)`](@ref entry) starts region `r` and binds its arguments.
- [`completion(op)`](@ref completion) finishes operation `op` and binds its results.
- [`function_exit`](@ref) leaves the function and binds nothing.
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

The start of region `r`, reached from its owner, a branch or a `continue`.
"""
entry(r::Region) = Target(TARGET_ENTRY, r.id)
"""
    completion(op) -> Target

The end of operation `op`, reached by a `yield` from one of its regions or a `break` from
inside it.
"""
completion(op::Op) = Target(TARGET_COMPLETION, op.id)
"""
    function_exit

The destination of a `return`.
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

Return the region that starts at `t`. Throw an `ArgumentError` if `t` is not a region
entry (check [`isentry`](@ref) first). This is the inverse of [`entry`](@ref).
"""
function entry_region(t::Target)
    isentry(t) || throw(ArgumentError("$t is not a region entry"))
    return Region(t.id)
end
"""
    completed_op(t) -> Op

Return the operation that completes at `t`. Throw an `ArgumentError` for any other target.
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

Slot `k` in the signature of `target` binds a region argument on entry or an operation
result on completion.
"""
struct Slot
    target::Target
    k::Int32
end
Slot(t::Target, k::Integer) = Slot(t, Int32(k))


## Side tables

"""
    IdMap{H, T}(default)

A dense side table keyed by handles of type `H` (`Op`, `Value` or `Region`). It grows on
demand and returns `default` for missing keys, including ID 0. Keys remain valid
throughout the lifetime of the IR.
"""
mutable struct IdMap{H, T} <: AbstractDict{H, T}
    data::Vector{T}
    set::BitVector
    default::T
end
IdMap{H, T}(default) where {H, T} = IdMap{H, T}(T[], falses(0), convert(T, default))

"""
    OpMap{T}(default)

A dense side table for per-operation data. Missing keys return `default`. An entry follows
its `Op` through every edit. Erasing the operation leaves the entry in place because the
IR never reuses IDs.
"""
const OpMap{T} = IdMap{Op, T}
"""
    ValueMap{T}(default)

A side table like [`OpMap`](@ref), keyed by values. An emitter can use it to assign
registers, or an analysis to record lattice elements.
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
