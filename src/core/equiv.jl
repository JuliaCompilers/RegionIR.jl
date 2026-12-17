# Structural equivalence and hashing walk a subtree in one order: an operation, its
# results, then each of its regions with its arguments and operations. This order numbers
# every handle the subtree defines, so two subtrees pair their contents by position.
# References are compared in a second pass, since a token, a `cfg` block or an edge can
# refer to a handle that the walk reaches later.

# The handles a subtree defines, in walk order.
struct Shape
    ops::Vector{Op}
    values::Vector{Value}
    regions::Vector{Region}
    counts::Vector{NTuple{2, Int32}}    # per region: arguments and operations
end
Shape() = Shape(Op[], Value[], Region[], NTuple{2, Int32}[])

# Visit an operation, or a region given by its negated ID, and everything it defines in
# preorder. An explicit stack handles deeply nested IR.
function shape!(s::Shape, ir::IR, root::Int32)
    stack = Int32[root]
    while !isempty(stack)
        x = pop!(stack)
        if x > 0
            push!(s.ops, Op(x))
            append!(s.values, results(ir, Op(x)))
            l = ir.op_regions[x]
            l == 0 && continue
            rs = ir.region_lists[l]
            for k in length(rs):-1:1
                push!(stack, -rs[k].id)
            end
        else
            r = Region(-x)
            push!(s.regions, r)
            args = arguments(ir, r)
            append!(s.values, args)
            n = 0
            cur = ir.reg_last[r.id]
            while cur != 0
                push!(stack, cur)
                n += 1
                cur = ir.op_prev[cur]
            end
            push!(s.counts, (Int32(length(args)), Int32(n)))
        end
    end
    return s
end
shape(ir::IR, op::Op) = shape!(Shape(), ir, op.id)
shape(ir::IR, r::Region) = shape!(Shape(), ir, -r.id)

# The position of each handle in the walk, by ID.
struct Numbering
    ops::Dict{Int32, Int32}
    values::Dict{Int32, Int32}
    regions::Dict{Int32, Int32}
end
function Numbering(s::Shape)
    number(hs) = Dict{Int32, Int32}(h.id => Int32(i) for (i, h) in enumerate(hs))
    return Numbering(number(s.ops), number(s.values), number(s.regions))
end

"""
    isequivalent(ir, a::Op, b::Op) -> Bool
    isequivalent(a::IR, b::IR) -> Bool

Return whether two operations, or two whole IRs, have the same structure. Corresponding
operations must have the same kind, attributes, flags and result types, and the same
operands and explicit edges. Corresponding regions must have the same argument types and
operations. Two IRs also need the same root argument types.

Handles that the compared subtrees define correspond by position: the `i`-th result of
corresponding operations, the `i`-th region of an owner, and the `i`-th argument and
`i`-th operation of corresponding regions. Within one IR, a handle defined outside the
subtrees, such as a value both operations use or the target of a `break` out of them,
must be the same handle on both sides.

Literals and attributes match by `===`, as in [`cse!`](@ref). Bindings match when they
name the same `GlobalRef`. The comparison ignores source locations and the data of the
layer, such as the lattice elements and world range of IR imported from Julia. Equivalent
structure therefore need not compile to the same code. A `yield` is compared by its
operands, without the owner that interprets it.

[`structural_hash`](@ref) is consistent with this function.
"""
function isequivalent(ir::IR, a::Op, b::Op)
    checkop(ir, a)
    checkop(ir, b)
    a == b && return true
    return equivalent(ir, shape(ir, a), ir, shape(ir, b))
end
isequivalent(a::IR, b::IR) =
    a === b || equivalent(a, shape(a, ROOT), b, shape(b, ROOT))

function equivalent(ia::IR, sa::Shape, ib::IR, sb::Shape)
    length(sa.ops) == length(sb.ops) && length(sa.values) == length(sb.values) &&
        sa.counts == sb.counts || return false
    for (x, y) in zip(sa.values, sb.values)
        ia.val_type[x.id] === ib.val_type[y.id] || return false
    end
    na, nb = Numbering(sa), Numbering(sb)
    for (x, y) in zip(sa.ops, sb.ops)
        same_op(ia, na, x, ib, nb, y) || return false
    end
    return true
end

# Handles correspond if both have the same position in their subtrees, or if neither is in
# its subtree and they are the same handle.
function same_handle(ma::Dict{Int32, Int32}, a::Int32, mb::Dict{Int32, Int32}, b::Int32)
    i, j = get(ma, a, Int32(0)), get(mb, b, Int32(0))
    return i == j && (i != 0 || a == b)
end

function same_op(ia::IR, na::Numbering, x::Op, ib::IR, nb::Numbering, y::Op)
    ia.op_kind[x.id] == ib.op_kind[y.id] &&
        ia.op_nown[x.id] == ib.op_nown[y.id] &&
        ia.op_nopnd[x.id] == ib.op_nopnd[y.id] &&
        ia.op_nres[x.id] == ib.op_nres[y.id] &&
        ia.op_nedges[x.id] == ib.op_nedges[y.id] &&
        region_count(ia, x) == region_count(ib, y) &&
        ia.op_flags[x.id] == ib.op_flags[y.id] &&
        ia.op_attrs[x.id] === ib.op_attrs[y.id] || return false
    for (o, p) in zip(all_words(ia, x), all_words(ib, y))
        same_operand(ia, na, o, ib, nb, p) || return false
    end
    # With the own operands and the edge lengths, the words determine each edge's arguments.
    for k in 1:ia.op_nedges[x.id]
        ea, eb = ia.op_edges[x.id] + k, ib.op_edges[y.id] + k
        ia.edge_len[ea] == ib.edge_len[eb] &&
            same_target(na, ia.edge_target[ea], nb, ib.edge_target[eb]) || return false
    end
    return true
end

region_count(ir::IR, op::Op) = (l = ir.op_regions[op.id]; l == 0 ? 0 : length(ir.region_lists[l]))

function same_operand(ia::IR, na::Numbering, o::Operand, ib::IR, nb::Numbering, p::Operand)
    t = tag(o)
    t == tag(p) || return false
    t == TAG_VALUE && return same_handle(na.values, payload(o), nb.values, payload(p))
    t == TAG_TOKEN && return same_handle(na.ops, payload(o), nb.ops, payload(p))
    t == TAG_LITERAL && return literal(ia, o) === literal(ib, p)
    t == TAG_BINDING && return globalref(ia, o) === globalref(ib, p)
    return true
end

function same_target(na::Numbering, s::Target, nb::Numbering, t::Target)
    s.tag == t.tag || return false
    s.tag == TARGET_ENTRY && return same_handle(na.regions, s.id, nb.regions, t.id)
    s.tag == TARGET_COMPLETION && return same_handle(na.ops, s.id, nb.ops, t.id)
    return true
end

"""
    structural_hash(ir[, op], h::UInt = zero(UInt)) -> UInt

Hash the structure of operation `op`, or of the whole IR, consistently with
[`isequivalent`](@ref): equivalent operations or IRs have equal hashes. The hash does not
depend on handle numbers or the order in which they were allocated, so the same
structure built in two IRs hashes the same. Mix in `h` as with `hash`.

Handles that `op` uses without defining them hash by the order of their first use.
Literals and attributes that are built-in integers, floating-point numbers, booleans,
characters, symbols, strings, `nothing` or `missing` hash with `hash`, and tuples and
named tuples by their elements. Other objects, including types and functions, hash with
`objectid`, which agrees with the `===` that `isequivalent` compares them by. A binding hashes by the full name
of its module and its name. The hash of an IR built in another Julia session is therefore
the same only as far as `hash` of these objects is.

Use the hash to find candidates, and confirm a match with `isequivalent`.
"""
structural_hash(ir::IR, op::Op, h::UInt = zero(UInt)) =
    (checkop(ir, op); hash_shape(ir, shape(ir, op), hash(:op, h), false))
structural_hash(ir::IR, h::UInt = zero(UInt)) = hash_shape(ir, shape(ir, ROOT), hash(:ir, h), false)

# Within one IR, `isequivalent` requires handles from outside to be identical. A key for
# that case can hash them by ID, so that operations using different values hash apart.
same_ir_hash(ir::IR, op::Op) = hash_shape(ir, shape(ir, op), hash(:op), true)

# Number handles defined outside the subtree by first use, separately from the subtree's
# own, which hash by position, unless `by_id`.
struct Hasher
    ir::IR
    inner::Numbering
    outer::Numbering
    by_id::Bool
end

function hash_shape(ir::IR, s::Shape, h::UInt, by_id::Bool)
    hs = Hasher(ir, Numbering(s), Numbering(Dict{Int32, Int32}(), Dict{Int32, Int32}(),
                                            Dict{Int32, Int32}()), by_id)
    h = hash(length(s.ops), hash(length(s.values), h))
    for (nargs, nops) in s.counts
        h = hash(nops, hash(nargs, h))
    end
    for v in s.values
        h = hash_payload(ir.val_type[v.id], h)
    end
    for op in s.ops
        h = hash_op(hs, op, h)
    end
    return h
end

function hash_handle(hs::Hasher, inner::Dict{Int32, Int32}, outer::Dict{Int32, Int32},
                     id::Int32, h::UInt)
    i = get(inner, id, Int32(0))
    i == 0 || return hash(i, h)
    hs.by_id && return hash(id, hash(:outside, h))
    return hash(get!(outer, id, Int32(length(outer) + 1)), hash(:outside, h))
end

# Hash by content only objects whose `hash` is known to work and to stay within them.
# `hash` can follow mutable objects, which may be cyclic or change while the IR holds them,
# and can throw, for example for a `Real` that cannot be decomposed. Mix in the type, since
# `hash(1) == hash(1.0)`.
function hash_payload(@nospecialize(x), h::UInt)
    h = hash(typeof(x), h)
    if x isa Union{Tuple, NamedTuple}
        for y in x
            h = hash_payload(y, h)
        end
        return h
    end
    x isa Union{Base.BitInteger, Base.IEEEFloat, Bool, Char, Symbol, String, Nothing,
                Missing} && return hash(x, h)
    return hash(objectid(x), h)
end

function hash_op(hs::Hasher, op::Op, h::UInt)
    ir, (; inner, outer) = hs.ir, hs
    i = op.id
    h = hash(ir.op_kind[i].id, h)
    h = hash(ir.op_nown[i], hash(ir.op_nopnd[i], hash(ir.op_nres[i], h)))
    h = hash(region_count(ir, op), hash(ir.op_flags[i], h))
    h = hash_payload(ir.op_attrs[i], h)
    for o in all_words(ir, op)
        t = tag(o)
        h = hash(t, h)
        if t == TAG_VALUE
            h = hash_handle(hs, inner.values, outer.values, payload(o), h)
        elseif t == TAG_TOKEN
            h = hash_handle(hs, inner.ops, outer.ops, payload(o), h)
        elseif t == TAG_LITERAL
            h = hash_payload(literal(ir, o), h)
        elseif t == TAG_BINDING
            g = globalref(ir, o)
            h = hash(g.name, hash(fullname(g.mod), h))
        end
    end
    h = hash(ir.op_nedges[i], h)
    for k in 1:ir.op_nedges[i]
        e = ir.op_edges[i] + k
        t = ir.edge_target[e]
        h = hash(t.tag, hash(ir.edge_len[e], h))
        if t.tag == TARGET_ENTRY
            h = hash_handle(hs, inner.regions, outer.regions, t.id, h)
        elseif t.tag == TARGET_COMPLETION
            h = hash_handle(hs, inner.ops, outer.ops, t.id, h)
        end
    end
    return h
end
