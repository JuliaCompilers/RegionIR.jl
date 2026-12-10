# Reading. Views returned here are read-only and share storage with the `IR`: a view of
# an operation's operands or results, or of a region's arguments, expires when that
# operation or region is edited. Copy it (`collect`) to keep it across an edit. An
# expired view stays memory-safe: it indexes its pool with a bounds check that an
# `@inbounds` caller does not remove (only the view's own check goes), so it reads words
# of the pool as it is now (or was, if the pool was replaced) or throws a `BoundsError`,
# never memory outside the pool.

"""A read-only window onto one of the `IR`'s pools."""
struct ReadView{T} <: AbstractVector{T}
    parent::Vector{T}
    offset::Int32
    len::Int32
end
Base.size(v::ReadView) = (Int(v.len),)
@inline function Base.getindex(v::ReadView, i::Int)
    @boundscheck checkbounds(v, i)
    return v.parent[v.offset + i]
end
Base.IndexStyle(::Type{<:ReadView}) = IndexLinear()

const EMPTY_REGIONS = Region[]

checkop(ir::IR, op::Op) =
    isalive(ir, op) || throw(ArgumentError("$op does not exist or was erased"))

"""
    kind(ir, op) -> Kind

The kind of `op`.
"""
kind(ir::IR, op::Op) = (checkop(ir, op); @inbounds ir.op_kind[op.id])

# `op`'s own operand words (excluding edge arguments), and all of them (its own, then
# each edge's arguments): the packed form, for this package's own loops.
function words(ir::IR, op::Op)
    checkop(ir, op)
    return ReadView(ir.operands, ir.op_opnd[op.id], ir.op_nown[op.id])
end
function all_words(ir::IR, op::Op)
    checkop(ir, op)
    return ReadView(ir.operands, ir.op_opnd[op.id], ir.op_nopnd[op.id])
end
word(ir::IR, u::Use) = all_words(ir, u.op)[u.index]

"""
    OperandView

A read-only view of operands in their public spelling: each element is a `Value`, a
[`Literal`](@ref), a `GlobalRef` (a binding read), [`Absent`](@ref) or a
[`Token`](@ref), decoded when it is indexed. What it gives can be handed back to an edit
or a builder as it is. Like the other views, it expires when its operation is edited.
"""
struct OperandView <: AbstractVector{OperandSpec}
    ir::IR
    offset::Int32
    len::Int32
end
Base.size(v::OperandView) = (Int(v.len),)
@inline function Base.getindex(v::OperandView, i::Int)
    @boundscheck checkbounds(v, i)
    return unpack(v.ir, v.ir.operands[v.offset + i])
end
Base.IndexStyle(::Type{OperandView}) = IndexLinear()

"""
    operands(ir, op) -> AbstractVector

`op`'s own operands, excluding edge arguments (see [`arguments`](@ref)), each a `Value`,
a [`Literal`](@ref), a `GlobalRef` (a binding read), [`Absent`](@ref) or a
[`Token`](@ref): the forms [`insert!`](@ref), the builder and the other edits take.
"""
function operands(ir::IR, op::Op)
    checkop(ir, op)
    return OperandView(ir, ir.op_opnd[op.id], ir.op_nown[op.id])
end

"""
    operand(ir, use) -> Union{Value, Literal, GlobalRef, Absent, Token}

The operand at `use`, as [`operands`](@ref) gives it.
"""
operand(ir::IR, u::Use) = unpack(ir, word(ir, u))

# The index of the operand role `name` of `op`'s kind, and the role.
function role_index(ir::IR, op::Op, name::Symbol)
    roles = kindinfo(ir.op_kind[op.id]).operands
    for i in eachindex(roles)
        @inbounds roles[i].name === name && return i, roles[i]
    end
    throw(ArgumentError("$(ir.op_kind[op.id]) has no operand role `$name`"))
end

"""
    operand(ir, op, name::Symbol)

The operand of `op` in the role its kind names `name` (see [`register_kind!`](@ref)):
`operand(ir, iff, :cond)`, `operand(ir, fo, :upper)`. Throws for a name the kind does not
have and for a variadic role, whose operands [`operands(ir, op, name)`](@ref operands)
gives.
"""
function operand(ir::IR, op::Op, name::Symbol)
    checkop(ir, op)
    i, role = role_index(ir, op, name)
    role.variadic &&
        throw(ArgumentError("`$name` of $(ir.op_kind[op.id]) is variadic: ask `operands`"))
    return operands(ir, op)[i]
end

"""
    operands(ir, op, name::Symbol) -> AbstractVector

The operands of `op` in its kind's variadic role `name`, which comes last: the initial
values of a loop, `operands(ir, lp, :init)`. A view, possibly empty, like
[`operands(ir, op)`](@ref operands). Throws for a name the kind does not have and for a
role of one operand, which [`operand(ir, op, name)`](@ref operand) gives.
"""
function operands(ir::IR, op::Op, name::Symbol)
    checkop(ir, op)
    i, role = role_index(ir, op, name)
    role.variadic ||
        throw(ArgumentError("`$name` of $(ir.op_kind[op.id]) is one operand: ask `operand`"))
    return OperandView(ir, ir.op_opnd[op.id] + Int32(i - 1), ir.op_nown[op.id] - Int32(i - 1))
end

"""
    results(ir, op) -> AbstractVector{Value}

The results of `op`, in order.
"""
function results(ir::IR, op::Op)
    checkop(ir, op)
    return ReadView(ir.results, ir.op_res[op.id], ir.op_nres[op.id])
end

"""
    attributes(ir, op) -> NamedTuple

The attributes of `op`, as a NamedTuple.
"""
attributes(ir::IR, op::Op) = (checkop(ir, op); ir.op_attrs[op.id])

"""
    regions(ir, op) -> AbstractVector{Region}

The regions `op` owns, in order.
"""
function regions(ir::IR, op::Op)
    checkop(ir, op)
    i = ir.op_regions[op.id]
    i == 0 && return ReadView(EMPTY_REGIONS, Int32(0), Int32(0))
    rs = ir.region_lists[i]
    return ReadView(rs, Int32(0), Int32(length(rs)))
end

"""
    region(ir, op, name::Symbol) -> Region

The region of `op` its kind names `name`: `region(ir, iff, :then)`,
`region(ir, wh, :after)`, `region(ir, lp, :body)`. Throws for a name the kind does not
have, and for an optional region `op` does not have (the handler of a `try` that only
sets a scope: ask `length(regions(ir, op))` first).
"""
function region(ir::IR, op::Op, name::Symbol)
    checkop(ir, op)
    names = kindinfo(ir.op_kind[op.id]).region_names
    for i in eachindex(names)
        if @inbounds names[i] === name
            rs = regions(ir, op)
            i <= length(rs) ||
                throw(ArgumentError("this $(ir.op_kind[op.id]) has no region `$name`"))
            return rs[i]
        end
    end
    throw(ArgumentError("$(ir.op_kind[op.id]) has no region `$name`"))
end

"""
    parent(ir, op) -> Region

The region `op` is in.
"""
Base.parent(ir::IR, op::Op) = (checkop(ir, op); ir.op_parent[op.id])

"""
    owner(ir, r::Region) -> Union{Op, Nothing}

The operation that owns `r`, or `nothing` for the root region.
"""
function owner(ir::IR, r::Region)
    o = ir.reg_owner[r.id]
    return o == NO_OP ? nothing : o
end

"""The region enclosing `r`, or `NO_REGION` for the root."""
function parent_region(ir::IR, r::Region)
    o = ir.reg_owner[r.id]
    return o == NO_OP ? NO_REGION : ir.op_parent[o.id]
end

"""
    arguments(ir, r::Region) -> AbstractVector{Value}

The arguments of region `r`.
"""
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

"""
    next_op(ir, op) -> Union{Op, Nothing}

The operation after `op` in its region, or `nothing`.
"""
function next_op(ir::IR, op::Op)
    n = ir.op_next[op.id]
    return n == 0 ? nothing : Op(n)
end
"""
    prev_op(ir, op) -> Union{Op, Nothing}

The operation before `op` in its region, or `nothing`.
"""
function prev_op(ir::IR, op::Op)
    p = ir.op_prev[op.id]
    return p == 0 ? nothing : Op(p)
end
"""
    first_op(ir, r) -> Union{Op, Nothing}

The first operation of `r`, or `nothing`.
"""
first_op(ir::IR, r::Region) = (f = ir.reg_first[r.id]; f == 0 ? nothing : Op(f))
"""The last operation of `r`, or `nothing`."""
last_op(ir::IR, r::Region) = (l = ir.reg_last[r.id]; l == 0 ? nothing : Op(l))

"""
    terminator(ir, r) -> Union{Op, Nothing}

The terminator of `r`, or `nothing` if `r` does not end in one.
"""
function terminator(ir::IR, r::Region)
    l = ir.reg_last[r.id]
    return l != 0 && isterminator(ir.op_kind[l]) ? Op(l) : nothing
end

"""
    ResultOf(op, k)

The definition of a value that is result `k` of operation `op` (see [`def`](@ref)).
`d.op` and `d.k` are what a client reads; the constructor and the field order are not
part of the API.
"""
struct ResultOf
    op::Op
    k::Int
end
"""
    ArgumentOf(region, k)

The definition of a value that is argument `k` of `region` (see [`def`](@ref)): of the
function for [`ROOT`](@ref), of a block of a `cfg`, of a loop's body (the first argument
of an `scf.for` body is its induction variable, which the loop produces itself).
`d.region` and `d.k` are what a client reads; the constructor and the field order are not
part of the API.
"""
struct ArgumentOf
    region::Region
    k::Int
end

"""
    def(ir, v) -> Union{ResultOf, ArgumentOf}

The definition of `v`: a [`ResultOf`](@ref) or an [`ArgumentOf`](@ref).
"""
function def(ir::IR, v::Value)
    isalive(ir, v) || throw(ArgumentError("$v does not exist or was erased"))
    d = ir.val_def[v.id]
    k = Int(ir.val_index[v.id])
    return d > 0 ? ResultOf(Op(d), k) : ArgumentOf(Region(-d), k)
end

"""
    defining_op(ir, x) -> Union{Op, Nothing}

The operation whose result operand `x` is; `nothing` for a region's argument and for an
operand that is not a `Value`.
"""
function defining_op(ir::IR, x::Value)
    isalive(ir, x) || throw(ArgumentError("$x does not exist or was erased"))
    d = @inbounds ir.val_def[x.id]
    return d > 0 ? Op(d) : nothing
end
defining_op(::IR, @nospecialize(x)) = nothing

"""
    def_region(ir, v) -> Region

The region in which `v` is defined: the one its defining operation sits in, or the region
whose argument it is. "Is `v` defined outside loop `lp`" is
`!any(r -> encloses(ir, r, def_region(ir, v)), regions(ir, lp))`. Containment is what it
answers, not visibility (docs/design.md §3.5): `v` is visible only after its definition in
that region and the regions nested in it ([`encloses`](@ref)), a result not inside the
regions of its own operation, and between the blocks of a `cfg` by dominance;
[`verify`](@ref) checks that.
"""
function def_region(ir::IR, v::Value)
    isalive(ir, v) || throw(ArgumentError("$v does not exist or was erased"))
    d = ir.val_def[v.id]
    return d > 0 ? ir.op_parent[d] : Region(-d)
end

"""
    type(ir, v)

The type of `v`. The core stores it and does not interpret it.
"""
type(ir::IR, v::Value) = (isalive(ir, v) || throw(ArgumentError("$v was erased"));
                          ir.val_type[v.id])

"""
    flags(ir, op) -> UInt32

The flags of `op`: those it was created with (none by default). The core does not interpret
them; the Julia layer keeps the statement's `IR_FLAG`s there.
"""
flags(ir::IR, op::Op) = (checkop(ir, op); ir.op_flags[op.id])

"""The source location of `op`."""
location(ir::IR, op::Op) = (checkop(ir, op); ir.op_loc[op.id])

# The object a literal operand word stands for.
function literal(ir::IR, o::Operand)
    isliteral(o) || throw(ArgumentError("operand is not a literal"))
    return ir.literals[payload(o)]
end

# The binding a binding-reference operand word names.
function globalref(ir::IR, o::Operand)
    isbinding(o) || throw(ArgumentError("operand is not a binding reference"))
    return ir.bindings[payload(o)]
end

# The operation a token operand word refers to.
function token(o::Operand)
    istoken(o) || throw(ArgumentError("operand is not a token"))
    return Op(payload(o))
end

# An operand word in its public spelling.
# (a word's pool index is valid by construction: interning appends, nothing removes)
@inline function unpack(ir::IR, o::Operand)
    t = tag(o)
    t == TAG_VALUE && return Value(payload(o))
    t == TAG_LITERAL && return Literal(@inbounds ir.literals[payload(o)])
    t == TAG_BINDING && return @inbounds ir.bindings[payload(o)]
    t == TAG_ABSENT && return Absent()
    t == TAG_TOKEN && return Token(Op(payload(o)))
    corrupt_word()
end
@noinline corrupt_word() = error("corrupt operand word")

"""
    encloses(ir, a, b) -> Bool

Whether region `a` is `b` or encloses it.
"""
function encloses(ir::IR, a::Region, b::Region)
    while b != NO_REGION
        a == b && return true
        b = parent_region(ir, b)
    end
    return false
end

"""
    walk(f, ir[, r])

Call `f(op)` for every operation nested in region `r` (by default the function's root
region), in preorder: an operation before the contents of its regions. `f` may erase the
operation it is given, and then what was nested in it is not visited. Like
[`ops`](@ref), the walk holds on to the operation after the current one: erasing or
moving that one or an enclosing operation is not allowed, and an operation inserted
right after the current one may be skipped. To edit more freely, collect the operations
first and ask [`isalive`](@ref) before each.
"""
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
            isalive(ir, Op(op)) || continue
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
    effects(ir, op) -> (; removable, speculatable, repeatable, memory)

What running `op` itself does, for the passes and for a consumer's own: the `summary` its
kind registered (see [`register_kind!`](@ref)), with what evaluating its operands adds. It
speaks of the operation alone, not of what its regions hold (for that, see
[`removable`](@ref), [`speculatable`](@ref), [`interferes`](@ref)), and for a terminator
of what it does besides transferring control (a `return` is removable here, though
`removable` never says so of a terminator).

An operand that is evaluated where `op` runs (its own or on one of its edges, see
`evaluation`) adds to that: a binding (a `GlobalRef`), which may change between two runs,
warn or be undefined, makes `op` read memory (`:none` becomes `:read`, and `:ordered`
becomes `:write`, since the dialect's tokens do not order the read); code its layer runs
in place (Julia's expressions) makes it write and not repeatable. Either way `op` is not
speculatable, and under a summary given as a constant not removable. A binding its layer
proves to be data (Julia's: a constant whose read is defined, silent and the same object
in every world the IR is valid for) adds nothing, as a literal would not. A summary given
as a function answers for the whole evaluation of `op`, its operands included, so it may
claim removability where it has the proof (Julia's statements: what inference found where
it saw them).
"""
function effects(ir::IR, op::Op)
    checkop(ir, op)
    s = kindinfo(ir.op_kind[op.id]).summary
    t = (s isa NamedTuple ? s : checked_summary(ir, op, s(ir, op)))::Summary
    e = nothing
    for o in all_words(ir, op)
        x = evaluation(ir, o)
        x === nothing && continue
        e = x
        x === :code && break
    end
    e === nothing && return t
    removable = t.removable && !(s isa NamedTuple)
    e === :code && return (; removable, speculatable = false, repeatable = false, memory = :write)
    m = t.memory === :none ? :read : t.memory === :ordered ? :write : t.memory
    return (; removable, speculatable = false, repeatable = t.repeatable, memory = m)
end

# `effects(ir, op).removable`, for DCE and `removable`, which ask nothing else: a summary
# given as a function may answer it alone for less (`summary_removable`).
function removable_effect(ir::IR, op::Op)
    s = kindinfo(ir.op_kind[op.id]).summary
    if s isa NamedTuple
        s.removable || return false
        for o in all_words(ir, op)
            evaluation(ir, o) === nothing || return false
        end
        return true
    end
    return summary_removable(s, ir, op)::Bool
end

# The `removable` field of what summary function `s` answers for `op`: a layer adds a
# method for a summary that can answer it without computing the other fields.
summary_removable(@nospecialize(s), ir::IR, op::Op) =
    checked_summary(ir, op, s(ir, op)).removable

# What evaluating operand `o` where it is used does besides giving a value: `:read` for a
# binding its layer does not prove to be data, or for a literal its layer reads a global
# for; `:code` for a literal its layer runs as code; `nothing` for a value, a token or
# data.
function evaluation(ir::IR, o::Operand)
    isbinding(o) && return binding_read(ir.ext, ir, payload(o))::Union{Nothing, Symbol}
    isliteral(o) || return nothing
    return in_place(ir.ext, literal(ir, o))::Union{Nothing, Symbol}
end

"""
    binding_read(ext, ir, id::Int32) -> Union{Nothing, Symbol}

Told by `effects` and DCE, of the layer whose data `ir.ext` is: what reading binding `id`
of `ir`'s pool does where an operation using it runs. `:read`: it reads a global, which may
be undefined, warn or change between two runs (the default: the core knows nothing of
bindings); `nothing`: it is data, as a literal is (the layer proves the read defined,
silent and the same object at every execution the IR is valid for).
"""
binding_read(@nospecialize(ext), ir::IR, id::Int32) = :read

"""
    in_place(ext, x) -> Union{Nothing, Symbol}

Told by `effects` and DCE, of the layer whose data `ir.ext` is: what it does with literal
operand `x` where an operation using it runs. `nothing`: `x` is data; `:read`: it reads
a global (which may be undefined); `:code`: it runs `x` (Julia's expressions). The core
evaluates no literal.
"""
in_place(@nospecialize(ext), @nospecialize(x)) = nothing

function checked_summary(ir::IR, op::Op, @nospecialize(t))
    t = t::Summary
    t.memory in MEMORY_CLASSES ||
        throw(ArgumentError(lazy"$(ir.op_kind[op.id]): memory class $(t.memory) is not one of $MEMORY_CLASSES"))
    return t
end

"""
    removable(ir, op) -> Bool

Whether `op` may be erased when nothing uses its results: permission to discard an unused
evaluation, operands included, where it stands, under the dialect's semantics
([`effects`](@ref)). For most kinds that means it has no effect, does not throw and
terminates. For a Julia statement it means what Julia's own optimizer would erase:
inference found it effect-free and nothrow (and, from Julia 1.12, terminating) and it
does not end in `Union{}`. Inference on Julia 1.11 records no termination and its
optimizer erases without it, so there an unused statement that might not terminate is
removable too. A Julia call whose callee and operand types prove it total (`===`, the
integer intrinsics that cannot throw, shifts, `sext_int`/`zext_int`/`trunc_int` between
fixed-width integers, see [`speculatable`](@ref)) on operands that are values or data is
removable without flags, so a call a pass creates needs none. Removability licenses deletion only: it says nothing about hoisting,
speculating or repeating the operation. An operation that owns
regions is removable only if everything nested in it is, terminators included (their
effects speak of what they do besides the transfer, such as evaluating a binding they pass
on), and nothing inside leaves it other than to complete it or an operation inside it (no
`return`, no `unreachable`, no exit to an enclosing operation). A terminator is not
removable.
"""
function removable(ir::IR, op::Op)
    checkop(ir, op)
    isterminator(ir.op_kind[op.id]) && return false
    removable_effect(ir, op) || return false
    ir.op_regions[op.id] == 0 && return true
    ok = true
    for r in regions(ir, op)
        walk(ir, r) do inner
            ok || return
            ok = removable_effect(ir, inner) &&
                 (!isterminator(ir.op_kind[inner.id]) || stays_inside(ir, inner, op))
        end
        ok || return false
    end
    return true
end

"""
    speculatable(ir, op) -> Bool

Whether `op` may also run where it did not run before (hoisted out of a branch or a loop),
and then gives the same result as where it did ([`effects`](@ref)). An operation that owns
regions is not speculatable. Julia's statements are speculatable only where the kind and
the operand types prove it, never from inference's flags, which hold where it saw the
statement: a call of `===`; of an integer intrinsic that cannot throw (`add_int`,
`sub_int`, `mul_int`, `and_int`, `or_int`, `xor_int`, `neg_int`, `not_int` and the
comparisons) on operands of one primitive type; of a shift (`shl_int`, `lshr_int`,
`ashr_int`) of a fixed-width integer by a fixed-width integer count no wider; of
`sext_int`/`zext_int` (`trunc_int`) to a constant fixed-width integer type wider
(narrower) than its fixed-width integer operand; a read of a bits field of an immutable
object; a value statement of a literal or a constant. And only where every operand is a value or data (a binding the
Julia layer proves constant and silent over the IR's worlds, see [`effects`](@ref)). It
says nothing about memory order (whether moving `op`
across another conflicts, see [`interferes`](@ref)), nor about whether its operands are
visible where it would run, which a pass checks itself ([`def_region`](@ref)).
"""
function speculatable(ir::IR, op::Op)
    checkop(ir, op)
    ir.op_regions[op.id] == 0 || return false
    return effects(ir, op).speculatable
end

"""
    interferes(ir, a, b) -> Bool

Whether operations `a` and `b` may conflict through memory if their order were changed:
one may write what the other reads or writes, and their order is not carried by their
operands ([`effects`](@ref)). An operation that owns regions conflicts as everything inside
it does. `false` says nothing about control (whether either may throw or leave its
region), about the visibility of operands, or about speculation, which are asked
separately.
"""
function interferes(ir::IR, a::Op, b::Op)
    checkop(ir, a)
    checkop(ir, b)
    ma, mb = memory_classes(ir, a), memory_classes(ir, b)
    return any(x -> any(y -> conflict(x, y), mb), ma)
end

# The memory classes of `op` and everything inside it, without `:none`, each with its
# dialect (what `:ordered` is relative to).
function memory_classes(ir::IR, op::Op)
    out = Set{Tuple{Symbol, Symbol}}()
    add(x) = (m = effects(ir, x).memory;
              m === :none || push!(out, (m, kindinfo(ir.op_kind[x.id]).dialect)))
    add(op)
    ir.op_regions[op.id] == 0 && return out
    foreach(r -> walk(add, ir, r), regions(ir, op))
    return out
end

# Whether operations of memory classes `x` and `y` (neither `:none`), with their
# dialects, may conflict: two `:ordered` ones do not if one dialect orders both. The one
# test of a conflict, for `interferes` and LICM.
conflict((x, dx)::Tuple{Symbol, Symbol}, (y, dy)::Tuple{Symbol, Symbol}) =
    !(x === :read && y === :read) && !(x === :ordered && y === :ordered && dx === dy)

# Whether terminator `t`, inside `op`, transfers only to targets inside `op` or to its
# completion. One without edges (`unreachable`) does not complete anything.
function stays_inside(ir::IR, t::Op, op::Op)
    isexplicit(ir, t) || return true            # to its own region's owner
    ir.op_nedges[t.id] == 0 && return false
    for e in edges(ir, t)
        tg = target(ir, e)
        isexit(tg) && return false
        o = owner(ir, tg)
        o === nothing && return false
        o == op || any(r -> encloses(ir, r, ir.op_parent[o.id]), regions(ir, op)) ||
            return false
    end
    return true
end
