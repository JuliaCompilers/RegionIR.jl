# Compare and hash operations and regions by structure. Values, operations and regions
# defined inside a fragment correspond by position, so neither handle numbers nor the
# order in which IDs were allocated matter. Everything defined outside is free.
#
# Collect each fragment in preorder before reading any operand. A block of a `cfg` can use
# a value that a later block defines, and a token or an edge can name a later operation or
# region.

# The operations and regions of a fragment in preorder. An operation contributes its
# regions when the walk reaches it. An operation fragment starts with the operation and a
# region fragment with the region.
struct Fragment
    ops::Vector{Op}
    regions::Vector{Region}
end

function Fragment(ir::IR, x::Op)
    checkop(ir, x)
    f = Fragment(Op[x], Region[])
    for r in regions(ir, x)
        push!(f.regions, r)
    end
    for r in regions(ir, x)
        collect_fragment!(f, ir, r)
    end
    return f
end

function Fragment(ir::IR, x::Region)
    isalive(ir, x) || throw(ArgumentError("$x does not exist or was erased"))
    return collect_fragment!(Fragment(Op[], Region[x]), ir, x)
end

function collect_fragment!(f::Fragment, ir::IR, r::Region)
    walk(ir, r) do op
        push!(f.ops, op)
        for sub in regions(ir, op)
            push!(f.regions, sub)
        end
    end
    return f
end

# How the handles of fragment `a` map to those of fragment `b`, in both directions. With
# `free`, a handle from outside `a` pairs with the handle that takes its place in `b` at
# its first use. Otherwise both fragments must name the same outside handle.
struct Correspondence
    free::Bool
    values::Dict{Value, Value}
    values_back::Dict{Value, Value}
    ops::Dict{Op, Op}
    ops_back::Dict{Op, Op}
    regions::Dict{Region, Region}
    regions_back::Dict{Region, Region}
end
Correspondence(free::Bool) =
    Correspondence(free, Dict{Value, Value}(), Dict{Value, Value}(), Dict{Op, Op}(),
                   Dict{Op, Op}(), Dict{Region, Region}(), Dict{Region, Region}())

function pair!(to::Dict{T, T}, back::Dict{T, T}, a::T, b::T) where {T}
    to[a] = b
    back[b] = a
    return
end

function corresponds!(to::Dict{T, T}, back::Dict{T, T}, a::T, b::T, free::Bool) where {T}
    x = get(to, a, nothing)
    x === nothing || return x == b
    haskey(back, b) && return false
    free || return a == b
    pair!(to, back, a, b)
    return true
end

function same_operand(c::Correspondence, ira::IR, o::Operand, irb::IR, p::Operand)
    tag(o) == tag(p) || return false
    if isvalue(o)
        v, w = value(o), value(p)
        return corresponds!(c.values, c.values_back, v, w, c.free) &&
               ira.val_type[v.id] === irb.val_type[w.id]
    elseif isliteral(o)
        return literal(ira, o) === literal(irb, p)
    elseif isbinding(o)
        return globalref(ira, o) === globalref(irb, p)
    elseif istoken(o)
        return corresponds!(c.ops, c.ops_back, token(o), token(p), c.free)
    end
    return true
end

function same_target(c::Correspondence, t::Target, u::Target)
    t.tag == u.tag || return false
    isentry(t) &&
        return corresponds!(c.regions, c.regions_back, Region(t.id), Region(u.id), c.free)
    iscompletion(t) && return corresponds!(c.ops, c.ops_back, Op(t.id), Op(u.id), c.free)
    return true
end

# Compare everything about `x` and `y` except their nested operations. The first pass has
# already matched their kinds and their numbers of results and regions.
function same_operation(c::Correspondence, ira::IR, x::Op, irb::IR, y::Op)
    ira.op_attrs[x.id] === irb.op_attrs[y.id] || return false
    for (v, w) in zip(results(ira, x), results(irb, y))
        ira.val_type[v.id] === irb.val_type[w.id] || return false
    end
    ira.op_nown[x.id] == irb.op_nown[y.id] && ira.op_nopnd[x.id] == irb.op_nopnd[y.id] &&
        ira.op_nedges[x.id] == irb.op_nedges[y.id] || return false
    for k in 1:ira.op_nedges[x.id]
        i, j = ira.op_edges[x.id] + k, irb.op_edges[y.id] + k
        ira.edge_len[i] == irb.edge_len[j] &&
            same_target(c, ira.edge_target[i], irb.edge_target[j]) || return false
    end
    for (o, p) in zip(all_words(ira, x), all_words(irb, y))
        same_operand(c, ira, o, irb, p) || return false
    end
    return true
end

function equivalent(ira::IR, a::Union{Op, Region}, irb::IR, b::Union{Op, Region},
                    free::Bool)
    fa, fb = Fragment(ira, a), Fragment(irb, b)
    length(fa.ops) == length(fb.ops) || return false
    c = Correspondence(free)
    # Pair the definitions inside the fragments by position.
    for (x, y) in zip(fa.ops, fb.ops)
        ira.op_kind[x.id] == irb.op_kind[y.id] && ira.op_nres[x.id] == irb.op_nres[y.id] &&
            length(regions(ira, x)) == length(regions(irb, y)) || return false
        pair!(c.ops, c.ops_back, x, y)
        for (v, w) in zip(results(ira, x), results(irb, y))
            pair!(c.values, c.values_back, v, w)
        end
    end
    for (r, s) in zip(fa.regions, fb.regions)
        length(ira.reg_args[r.id]) == length(irb.reg_args[s.id]) || return false
        pair!(c.regions, c.regions_back, r, s)
        for (v, w) in zip(ira.reg_args[r.id], irb.reg_args[s.id])
            ira.val_type[v.id] === irb.val_type[w.id] || return false
            pair!(c.values, c.values_back, v, w)
        end
    end
    for (i, (x, y)) in enumerate(zip(fa.ops, fb.ops))
        # Equal counts leave the nesting open. An operation fragment has its root outside.
        (a isa Op && i == 1) || c.regions[ira.op_parent[x.id]] == irb.op_parent[y.id] ||
            return false
        same_operation(c, ira, x, irb, y) || return false
    end
    return true
end

"""
    isequivalent(ir, a, b) -> Bool
    isequivalent(ira, a, irb, b) -> Bool
    isequivalent(ira, irb) -> Bool

Return whether two operations or two regions have the same structure. The last form
compares the root regions of two IRs.

Two operations match if they agree in kind, operands, explicit edges, attributes, result
types and regions. Two regions match if they agree in argument types and hold matching
operations in the same order. Nested regions are compared the same way.

- **Defined inside.** Region arguments, results and operations inside `a` correspond to
  those at the same position in `b`. Handle numbers and the order in which the IDs were
  allocated do not matter.
- **Defined outside.** The first form requires `a` and `b` to use the same outside values
  and to name the same outside operations and regions in tokens and edges. It tells
  whether `a` and `b` compute the same thing. The second form pairs each outside value of
  `a` with the value that takes its place in `b`. The pairing must be one to one and
  consistent, and paired values must have the same type. Outside operations and regions
  pair the same way. It tells whether `a` and `b` have the same shape, also within a
  single IR.
- **Data.** Literals, attributes and types match by `===`, as in [`cse!`](@ref), so
  `Literal(1)` differs from `Literal(1.0)`. Mutable data, such as an array or an `Expr`,
  therefore matches only the same object. A `GlobalRef` matches the same binding. Two
  IRs that read the binding in different worlds can still see different objects.
  `Absent()` matches only `Absent()`.

Flags, source locations and the facts of a layer, such as Julia's lattice elements and
call information, describe an operation without being part of it. They are not compared.
"""
isequivalent(ir::IR, a::Op, b::Op) = equivalent(ir, a, ir, b, false)
isequivalent(ir::IR, a::Region, b::Region) = equivalent(ir, a, ir, b, false)
isequivalent(ira::IR, a::Op, irb::IR, b::Op) = equivalent(ira, a, irb, b, true)
isequivalent(ira::IR, a::Region, irb::IR, b::Region) = equivalent(ira, a, irb, b, true)
isequivalent(ira::IR, irb::IR) = equivalent(ira, ROOT, irb, ROOT, true)

# Number the handles defined outside a fragment in the order of their first use.
function free_number!(numbers::Dict{T, Int}, x::T) where {T}
    return get!(numbers, x, length(numbers) + 1)
end

# Tags keep an inside definition, an outside one and the other operand forms apart.
const HASH_INSIDE = 0x01
const HASH_OUTSIDE = 0x02
const HASH_LITERAL = 0x03
const HASH_BINDING = 0x04
const HASH_ABSENT = 0x05

# Hash a fragment so that fragments which are `equivalent` with `free` get the same hash.
# Outside handles hash by the order of their first use, and outside values also by type.
function structure_hash(ir::IR, x::Union{Op, Region}, h::UInt)
    f = Fragment(ir, x)
    values = Dict{Value, Int}()
    ops = Dict{Op, Int}()
    rs = Dict{Region, Int}()
    for (i, op) in enumerate(f.ops)
        ops[op] = i
        for v in results(ir, op)
            values[v] = length(values) + 1
        end
    end
    for (i, r) in enumerate(f.regions)
        rs[r] = i
        for v in ir.reg_args[r.id]
            values[v] = length(values) + 1
        end
    end
    outside_values = Dict{Value, Int}()
    outside_ops = Dict{Op, Int}()
    outside_regions = Dict{Region, Int}()
    function reference(h::UInt, inside::Dict{T, Int}, outside::Dict{T, Int}, y::T) where {T}
        n = get(inside, y, 0)
        n == 0 || return hash(n, hash(HASH_INSIDE, h))
        return hash(free_number!(outside, y), hash(HASH_OUTSIDE, h))
    end
    h = hash(x isa Op, hash(length(f.ops), h))
    for (i, op) in enumerate(f.ops)
        id = op.id
        h = hash(ir.op_kind[id].id, h)
        h = hash(x isa Op && i == 1 ? 0 : rs[ir.op_parent[id]], h)
        h = hash(objectid(ir.op_attrs[id]), h)
        h = hash(ir.op_nres[id], h)
        for v in results(ir, op)
            h = hash(objectid(ir.val_type[v.id]), h)
        end
        h = hash(length(regions(ir, op)), h)
        h = hash(ir.op_nown[id], h)
        for o in all_words(ir, op)
            if isvalue(o)
                v = value(o)
                h = reference(h, values, outside_values, v)
                haskey(values, v) || (h = hash(objectid(ir.val_type[v.id]), h))
            elseif isliteral(o)
                h = hash(objectid(literal(ir, o)), hash(HASH_LITERAL, h))
            elseif isbinding(o)
                g = globalref(ir, o)
                h = hash(g.name, hash(fullname(g.mod), hash(HASH_BINDING, h)))
            elseif istoken(o)
                h = reference(h, ops, outside_ops, token(o))
            else
                h = hash(HASH_ABSENT, h)
            end
        end
        h = hash(ir.op_nedges[id], h)
        for k in 1:ir.op_nedges[id]
            row = ir.op_edges[id] + k
            t = ir.edge_target[row]
            h = hash(t.tag, hash(ir.edge_len[row], h))
            isentry(t) && (h = reference(h, rs, outside_regions, Region(t.id)))
            iscompletion(t) && (h = reference(h, ops, outside_ops, Op(t.id)))
        end
    end
    for r in f.regions
        h = hash(length(ir.reg_args[r.id]), h)
        for v in ir.reg_args[r.id]
            h = hash(objectid(ir.val_type[v.id]), h)
        end
    end
    return h
end

"""
    structural_hash(ir, x::Union{Op, Region} = ROOT, h::UInt = zero(UInt)) -> UInt

Hash the structure of an operation or a region, by default the whole function. Two
fragments that are equivalent under `isequivalent(ira, a, irb, b)` have the same hash, so
equal structure built in two IRs hashes alike (see [`isequivalent`](@ref)).

The hash covers what `isequivalent` compares. It numbers the values, operations and
regions defined inside `x` by position. It numbers those defined outside by their first
use and adds the types of outside values. Flags, source locations and layer facts do not
enter.

Literals, attributes and types enter through `objectid`, which agrees with `===`. A
`GlobalRef` enters through the names of its module and binding. The hash is therefore as
stable across sessions as the `objectid` of that data, and mutable data hashes by
identity. Mix in `h` to combine hashes.
"""
structural_hash(ir::IR, x::Union{Op, Region} = ROOT, h::UInt = zero(UInt)) =
    structure_hash(ir, x, h)
