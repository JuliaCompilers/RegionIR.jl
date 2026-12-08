# Reading. Views returned here are read-only and share storage with the `IR`: a view of
# an operation's operands or results, or of a region's arguments, expires when that
# operation or region is edited. Copy it (`collect`) to keep it across an edit.

"""A read-only window onto one of the `IR`'s pools."""
struct ReadView{T} <: AbstractVector{T}
    parent::Vector{T}
    offset::Int32
    len::Int32
end
Base.size(v::ReadView) = (Int(v.len),)
Base.@propagate_inbounds function Base.getindex(v::ReadView, i::Int)
    @boundscheck checkbounds(v, i)
    return @inbounds v.parent[v.offset + i]
end
Base.IndexStyle(::Type{<:ReadView}) = IndexLinear()

const EMPTY_REGIONS = Region[]

checkop(ir::IR, op::Op) =
    isalive(ir, op) || throw(ArgumentError("$op does not exist or was erased"))

"""The kind of `op`."""
kind(ir::IR, op::Op) = (checkop(ir, op); @inbounds ir.op_kind[op.id])

"""
    operands(ir, op) -> AbstractVector{Operand}

`op`'s own operands, excluding edge arguments (see [`arguments`](@ref)). Use
[`unpack`](@ref) or the predicates `isvalue`, `isliteral`, `isbinding`, `isabsent` and
`istoken` to read one.
"""
function operands(ir::IR, op::Op)
    checkop(ir, op)
    return ReadView(ir.operands, ir.op_opnd[op.id], ir.op_nown[op.id])
end

"""Every operand word of `op`: its own operands, then each edge's arguments."""
function all_operands(ir::IR, op::Op)
    checkop(ir, op)
    return ReadView(ir.operands, ir.op_opnd[op.id], ir.op_nopnd[op.id])
end

"""The operand at `use`."""
operand(ir::IR, u::Use) = all_operands(ir, u.op)[u.index]

"""The results of `op`, in order."""
function results(ir::IR, op::Op)
    checkop(ir, op)
    return ReadView(ir.results, ir.op_res[op.id], ir.op_nres[op.id])
end

"""The attributes of `op`, as a NamedTuple."""
attributes(ir::IR, op::Op) = (checkop(ir, op); ir.op_attrs[op.id])

"""The regions `op` owns, in order."""
function regions(ir::IR, op::Op)
    checkop(ir, op)
    i = ir.op_regions[op.id]
    i == 0 && return ReadView(EMPTY_REGIONS, Int32(0), Int32(0))
    rs = ir.region_lists[i]
    return ReadView(rs, Int32(0), Int32(length(rs)))
end

"""The region `op` sits in, or `NO_REGION` if it is not placed."""
Base.parent(ir::IR, op::Op) = (checkop(ir, op); ir.op_parent[op.id])

"""The operation that owns `r`, or `nothing` for the root region."""
function owner(ir::IR, r::Region)
    o = ir.reg_owner[r.id]
    return o == NO_OP ? nothing : o
end

"""The region enclosing `r`, or `NO_REGION` for the root."""
function parent_region(ir::IR, r::Region)
    o = ir.reg_owner[r.id]
    return o == NO_OP ? NO_REGION : ir.op_parent[o.id]
end

"""The arguments of region `r`."""
function arguments(ir::IR, r::Region)
    args = ir.reg_args[r.id]
    return ReadView(args, Int32(0), Int32(length(args)))
end

"""
    ops(ir, r)

The operations of region `r` in order, its terminator included. The iterator holds on to
the operation after the current one: erasing or moving the current operation while
iterating is fine, erasing or moving the next one is not.
"""
ops(ir::IR, r::Region) = RegionOps(ir, r)

struct RegionOps
    ir::IR
    r::Region
end
Base.IteratorSize(::Type{RegionOps}) = Base.SizeUnknown()
Base.eltype(::Type{RegionOps}) = Op
function Base.iterate(it::RegionOps, cur::Int32 = it.ir.reg_first[it.r.id])
    cur == 0 && return nothing
    return Op(cur), it.ir.op_next[cur]
end

"""The operation after `op` in its region, or `nothing`."""
function next_op(ir::IR, op::Op)
    n = ir.op_next[op.id]
    return n == 0 ? nothing : Op(n)
end
"""The operation before `op` in its region, or `nothing`."""
function prev_op(ir::IR, op::Op)
    p = ir.op_prev[op.id]
    return p == 0 ? nothing : Op(p)
end
"""The first operation of `r`, or `nothing`."""
first_op(ir::IR, r::Region) = (f = ir.reg_first[r.id]; f == 0 ? nothing : Op(f))
"""The last operation of `r`, or `nothing`."""
last_op(ir::IR, r::Region) = (l = ir.reg_last[r.id]; l == 0 ? nothing : Op(l))

"""The terminator of `r`, or `nothing` if `r` does not end in one."""
function terminator(ir::IR, r::Region)
    l = ir.reg_last[r.id]
    return l != 0 && isterminator(ir.op_kind[l]) ? Op(l) : nothing
end

"""
    ResultOf(op, k)
    ArgumentOf(region, k)

The definition of a value: result `k` of an operation, or argument `k` of a region.
"""
struct ResultOf
    op::Op
    k::Int
end
struct ArgumentOf
    region::Region
    k::Int
end

"""The definition of `v`: a [`ResultOf`](@ref) or an [`ArgumentOf`](@ref)."""
function def(ir::IR, v::Value)
    isalive(ir, v) || throw(ArgumentError("$v does not exist or was erased"))
    d = ir.val_def[v.id]
    k = Int(ir.val_index[v.id])
    return d > 0 ? ResultOf(Op(d), k) : ArgumentOf(Region(-d), k)
end

"""The region in which `v` is defined."""
function def_region(ir::IR, v::Value)
    d = ir.val_def[v.id]
    return d > 0 ? ir.op_parent[d] : Region(-d)
end

"""The type of `v`. The core stores it and does not interpret it."""
type(ir::IR, v::Value) = (isalive(ir, v) || throw(ArgumentError("$v was erased"));
                          ir.val_type[v.id])

"""The flags of `op`: its kind's default effects, or the flags it was created with."""
flags(ir::IR, op::Op) = (checkop(ir, op); ir.op_flags[op.id])

"""The source location of `op`."""
location(ir::IR, op::Op) = (checkop(ir, op); ir.op_loc[op.id])

"""The object a literal operand stands for. Throws if `o` is not a literal."""
function literal(ir::IR, o::Operand)
    isliteral(o) || throw(ArgumentError("operand is not a literal"))
    return ir.literals[payload(o)]
end

"""The binding a binding-reference operand names. Throws if `o` is not one."""
function globalref(ir::IR, o::Operand)
    isbinding(o) || throw(ArgumentError("operand is not a binding reference"))
    return ir.bindings[payload(o)]
end

"""The operation a token operand refers to."""
function token(o::Operand)
    istoken(o) || throw(ArgumentError("operand is not a token"))
    return Op(payload(o))
end

"""
    unpack(ir, o) -> Value | Literal | GlobalRef | Absent | Token

An operand in its public spelling, the same one the builder and `insert!` accept.
"""
function unpack(ir::IR, o::Operand)
    t = tag(o)
    t == TAG_VALUE && return Value(payload(o))
    t == TAG_LITERAL && return Literal(ir.literals[payload(o)])
    t == TAG_BINDING && return ir.bindings[payload(o)]
    t == TAG_ABSENT && return Absent()
    t == TAG_TOKEN && return Token(Op(payload(o)))
    error("corrupt operand word")
end

"""Whether region `a` is `b` or encloses it."""
function encloses(ir::IR, a::Region, b::Region)
    while b != NO_REGION
        a == b && return true
        b = parent_region(ir, b)
    end
    return false
end

"""Every operation nested in `r`, in preorder (an operation before its regions' contents)."""
function walk(f, ir::IR, r::Region)
    # With a stack of its own, so that how deeply the IR nests is not limited by Julia's.
    # A frame per operation whose regions are being walked: the operation to resume with
    # after them, its regions as they were when it was visited, and the next of them.
    stack = Tuple{Int32, Vector{Region}, Int}[]
    cur = ir.reg_first[r.id]
    while true
        if cur != 0
            op = cur
            cur = ir.op_next[op]
            f(Op(op))
            checkop(ir, Op(op))
            i = ir.op_regions[op]
            if i != 0
                push!(stack, (cur, ir.region_lists[i], 1))
                cur = Int32(0)
            end
        elseif isempty(stack)
            return
        else
            resume, rs, k = stack[end]
            if k <= length(rs)
                stack[end] = (resume, rs, k + 1)
                cur = ir.reg_first[rs[k].id]
            else
                pop!(stack)
                cur = resume
            end
        end
    end
end
walk(f, ir::IR) = walk(f, ir, ROOT)


"""
    removable(ir, op) -> Bool

Whether `op` may be erased when nothing uses its results: running it has no effect, does
not throw and terminates. Its kind answers (see [`register_kind!`](@ref)); a kind that
does not answer is not removable. An operation that owns regions is removable only if
everything nested in it is, and nothing inside leaves it other than to complete it or an
operation inside it: no `return`, no `unreachable`, no exit to an enclosing operation.
A terminator is not removable.
"""
function removable(ir::IR, op::Op)
    checkop(ir, op)
    isterminator(ir.op_kind[op.id]) && return false
    removable_itself(ir, op) || return false
    ir.op_regions[op.id] == 0 && return true
    ok = true
    for r in regions(ir, op)
        walk(ir, r) do inner
            ok || return
            ok = isterminator(ir.op_kind[inner.id]) ? stays_inside(ir, inner, op) :
                                                       removable_itself(ir, inner)
        end
        ok || return false
    end
    return true
end

# What the kind of `op` answers for `op` itself.
function removable_itself(ir::IR, op::Op)
    r = kindinfo(ir.op_kind[op.id]).removable
    return r isa Bool ? r : r(ir, op)::Bool
end

# Whether terminator `t`, inside `op`, transfers only to targets inside `op` or to its
# completion. One without edges (`unreachable`) does not complete anything.
function stays_inside(ir::IR, t::Op, op::Op)
    isexplicit(ir, t) || return true            # to its own region's owner
    ir.op_nedges[t.id] == 0 && return false
    for e in edges(ir, t)
        tg = target(ir, e)
        isexit(tg) && return false
        o = iscompletion(tg) ? Op(tg.id) : owner(ir, Region(tg.id))
        o === nothing && return false
        o == op || any(r -> encloses(ir, r, ir.op_parent[o.id]), regions(ir, op)) ||
            return false
    end
    return true
end
