# Read-only views share storage with the IR. An edit to the source operation or region
# invalidates the corresponding views. Use `collect` to keep a copy. An expired view may
# read old or current pool contents or throw a `BoundsError`. Even an `@inbounds` caller
# can suppress only the view check. The underlying pool access remains bounds checked.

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

Return the kind of `op`. Compare it with a `k"dialect.name"` constant to dispatch on it.
`replace!` can change the kind in place. An erased operation raises an `ArgumentError`.
"""
kind(ir::IR, op::Op) = (checkop(ir, op); @inbounds ir.op_kind[op.id])

# `words` excludes edge arguments. `all_words` includes them after the other operands.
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

A read-only view that decodes operands on demand as `Value`, [`Literal`](@ref),
`GlobalRef`, [`Absent`](@ref) or [`Token`](@ref). Pass these directly to builders and
editing primitives. The view expires when its operation changes.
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

Return a read-only view of the operands of `op`. Each is a `Value`, [`Literal`](@ref),
`GlobalRef` (a binding read), [`Absent`](@ref) or [`Token`](@ref). Pass them directly
to [`insert!`](@ref), a builder or other edits. Read edge arguments separately with
[`arguments`](@ref).
"""
function operands(ir::IR, op::Op)
    checkop(ir, op)
    return OperandView(ir, ir.op_opnd[op.id], ir.op_nown[op.id])
end

"""
    operand(ir, use) -> Union{Value, Literal, GlobalRef, Absent, Token}

Return the operand at `use` in the same form as [`operands`](@ref).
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

Read a single operand by its registered role (see [`register_kind!`](@ref)), for example
`operand(ir, iff, :cond)` or `operand(ir, fo, :upper)`. Throws for unknown or variadic
roles. For a variadic role, use [`operands(ir, op, name)`](@ref operands).
"""
function operand(ir::IR, op::Op, name::Symbol)
    checkop(ir, op)
    i, role = role_index(ir, op, name)
    role.variadic &&
        throw(ArgumentError("`$name` of $(ir.op_kind[op.id]) is variadic: ask `operands`"))
    return operands(ir, op)[i]
end

"""
    Use(ir, op, name::Symbol)
    Use(ir, op, name::Symbol, i)

Find the [`Use`](@ref) for a named operand. For a single operand, use the role alone, as
in `Use(ir, fo, :upper)`. For a variadic role, supply a one-based index. For example,
`Use(ir, call, :args, 2)` selects the second call argument. Pass the result to
[`setoperand!`](@ref) to change that operand.

The same role checks apply as for [`operand`](@ref) and [`operands`](@ref). An index
outside the role raises a `BoundsError`. The position expires when the operand list
changes.
"""
function Use(ir::IR, op::Op, name::Symbol)
    checkop(ir, op)
    i, role = role_index(ir, op, name)
    role.variadic && throw(ArgumentError("`$name` of $(ir.op_kind[op.id]) is variadic: " *
                                         "give the index of an operand in it"))
    return Use(op, i)
end
function Use(ir::IR, op::Op, name::Symbol, j::Integer)
    checkop(ir, op)
    i, role = role_index(ir, op, name)
    role.variadic || throw(ArgumentError("`$name` of $(ir.op_kind[op.id]) is one operand: " *
                                         "give no index"))
    1 <= j <= ir.op_nown[op.id] - (i - 1) || throw(BoundsError(operands(ir, op, name), j))
    return Use(op, i + j - 1)
end

"""
    operands(ir, op, name::Symbol) -> AbstractVector

Return the suffix of [`operands(ir, op)`](@ref operands) for the variadic role `name`.
This view may be empty. For example, `operands(ir, lp, :init)` gives the initial
values of a loop. Throws for unknown or single-operand roles. For a single operand,
use [`operand(ir, op, name)`](@ref operand).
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

Return the named attributes declared by the kind of `op`, or an empty named tuple if there
are none. Examples include the `inclusive` flag of an `scf.for` and the target of a
`julia.invoke`. Attributes never count as operand uses. Update them with
[`setattributes!`](@ref).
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

Look up a region by name, for example `region(ir, iff, :then)` or
`region(ir, wh, :after)`. Throws if the name is unknown or the region is absent.
Check `length(regions(ir, op))` before requesting an optional region such as a
`try` handler.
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

Iterate over region `r` in order, including its terminator. You may erase or move the
current operation. The iterator saves the next operation, so leave that one in place.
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

Return the first operation of `r`, or `nothing` while the region is empty. A finished
region contains at least its terminator. Use [`next_op`](@ref) to continue in order
without allocating, or iterate with [`ops`](@ref).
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

A definition returned by [`def`](@ref) for an operation result. Read `d.op` for the
operation and `d.k` for the result number. The constructor and field order are private.
"""
struct ResultOf
    op::Op
    k::Int
end
"""
    ArgumentOf(region, k)

A definition returned by [`def`](@ref) for a region argument. Read `d.region` and its
argument number `d.k`. The constructor and field order are private. Examples include a
function argument in [`ROOT`](@ref), a block argument in a `cfg` and the induction variable
produced as the first argument of an `scf.for` body.
"""
struct ArgumentOf
    region::Region
    k::Int
end

"""
    def(ir, v) -> Union{ResultOf, ArgumentOf}

Return the definition of `v` as a [`ResultOf`](@ref) or [`ArgumentOf`](@ref).
"""
function def(ir::IR, v::Value)
    isalive(ir, v) || throw(ArgumentError("$v does not exist or was erased"))
    d = ir.val_def[v.id]
    k = Int(ir.val_index[v.id])
    return d > 0 ? ResultOf(Op(d), k) : ArgumentOf(Region(-d), k)
end

"""
    defining_op(ir, x) -> Union{Op, Nothing}

Return the operation that defines `x`, or `nothing` for a region argument or an operand
other than a `Value`.
"""
function defining_op(ir::IR, x::Value)
    isalive(ir, x) || throw(ArgumentError("$x does not exist or was erased"))
    d = @inbounds ir.val_def[x.id]
    return d > 0 ? Op(d) : nothing
end
defining_op(::IR, @nospecialize(x)) = nothing

"""
    def_region(ir, v) -> Region

Return the region that binds `v` as an argument or contains its defining operation. To
test whether `v` is defined outside a loop `lp`, use

    !any(r -> encloses(ir, r, def_region(ir, v)), regions(ir, lp))

Containment alone does not establish visibility. A use must follow the definition in the
same region or a nested region (see [`encloses`](@ref)). An operation's results are
invisible inside its regions. Between blocks of a `cfg`, dominance determines visibility.
[`verify`](@ref) checks these rules.
"""
function def_region(ir::IR, v::Value)
    isalive(ir, v) || throw(ArgumentError("$v does not exist or was erased"))
    d = ir.val_def[v.id]
    return d > 0 ? ir.op_parent[d] : Region(-d)
end

"""
    type(ir, v)

Return the stored type of `v`. Import stores the widened type from Julia inference. Use
[`lattice`](@ref) to recover the lattice element, such as a `Const`. After conversion, the
type is whatever the consumer assigned with [`settype!`](@ref). The core treats it as
opaque. An erased value raises an `ArgumentError`.
"""
type(ir::IR, v::Value) = (isalive(ir, v) || throw(ArgumentError("$v was erased"));
                          ir.val_type[v.id])

"""
    flags(ir, op) -> UInt32

Return the flags supplied when `op` was created or replaced, or zero by default. The Julia
layer stores statement `IR_FLAG` bits here. The core treats them as opaque.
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

# Decode a packed operand. Interning only appends, so literal and binding indices stay
# valid.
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

Visit operations in region `r` (default `ROOT`) in preorder. Call `f(op)` before visiting
any nested regions.

You may erase the current operation. The walk then skips its contents. As with
[`ops`](@ref), traversal saves the next sibling. Leave that sibling and enclosing
operations in place. The walk may skip an operation inserted immediately after the current
one. For more general edits, collect the operations first and check [`isalive`](@ref)
before each edit.
"""
function walk(f, ir::IR, r::Region)
    # An explicit stack handles deeply nested IR. Each frame saves the next sibling, the
    # regions of the current operation and the next region to visit.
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

Return the effect summary for `op` itself, including operand evaluation. See
[`register_kind!`](@ref) for the four fields. For an owner, [`removable`](@ref),
[`speculatable`](@ref) and [`interferes`](@ref) also account for the regions. For a
terminator, the summary excludes the transfer itself. For instance, a `return` can have a
removable summary even though `removable` always rejects terminators.

An operand can require evaluation at the operation or on one of its edges (see
[`evaluated`](@ref)).

- A binding read may warn, fail or return a different value. It turns `:none` into `:read`
  and `:ordered` into `:write`, since the dialect's tokens do not order the read. A
  binding that the layer proves to be data adds no effects.
- Code evaluated in place, such as a Julia expression, makes the operation nonrepeatable
  and sets `memory` to `:write`.

Both kinds of evaluation prevent speculation. They also prevent removal when the kind has
a constant summary. A summary function accounts for operand evaluation itself and can
still prove removal safe, for example using Julia's inference flags at the original
location.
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

# DCE and `removable` need only one field. Summary functions can specialize
# `summary_removable` to skip computing the rest.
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

summary_removable(@nospecialize(s), ir::IR, op::Op) =
    checked_summary(ir, op, s(ir, op)).removable

# Classify extra work at the use site as `:read` for a binding, `:code` for in-place
# evaluation or `nothing` for a value, token or plain data.
function evaluation(ir::IR, o::Operand)
    isbinding(o) && return binding_read(ir.ext, ir, payload(o))::Union{Nothing, Symbol}
    isliteral(o) || return nothing
    return in_place(ir.ext, literal(ir, o))::Union{Nothing, Symbol}
end

"""
    binding_read(ext, ir, id::Int32) -> Union{Nothing, Symbol}
    binding_read(ext, ir, g::GlobalRef) -> Union{Nothing, Symbol}

Classify a binding for `effects` and DCE. The first form takes a binding pool index.
[`evaluated`](@ref) uses the second form if the pool has no entry for `g`.

The default `:read` allows for undefined globals, warnings and changing values. Return
`nothing` only if the layer proves the read is defined, silent and returns the same object
on every valid execution.
"""
binding_read(@nospecialize(ext), ir::IR, id::Int32) = :read
binding_read(@nospecialize(ext), ir::IR, g::GlobalRef) = :read

"""
    evaluated(ir, x) -> Bool

Return whether using `x` performs work beyond passing a value. [`effects`](@ref) includes
this work in the operation's summary. A `Value`, `Absent()` or `Token` never requires
evaluation.

A `GlobalRef` reads a binding unless the layer proves it is data. Julia requires a
constant over the valid worlds whose read is defined and silent. [`known_constant`](@ref)
can return a value even if reading it warns. A [`Literal`](@ref) can require evaluation,
for example a Julia expression or a binding partition that requires a global read.

The operand need not occur in `ir`. A pass can check both the original binding and a
proposed `Literal(c)` before substituting the constant.
"""
evaluated(ir::IR, ::Union{Value, Absent, Token}) = false
evaluated(ir::IR, l::Literal) = in_place(ir.ext, l.value) !== nothing
function evaluated(ir::IR, g::GlobalRef)
    id = get(ir.binding_ids, g, Int32(0))
    r = id == 0 ? binding_read(ir.ext, ir, g) : binding_read(ir.ext, ir, id)
    return r !== nothing
end

"""
    in_place(ext, x) -> Union{Nothing, Symbol}

Tell `effects` and DCE how the layer interprets a literal `x`. Return `nothing` for plain
data, `:read` for a global read or `:code` for code executed at the use site. The core
treats all literals as data.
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

Return whether an unused operation can be discarded where it stands, including any operand
evaluation (see [`effects`](@ref)). This grants no permission to move, speculate or repeat
it.

A terminator alone cannot be removed. An owner requires every nested operation to have
removable effects, including terminators. Every transfer must stay inside the owner or
complete it. A `return`, an `unreachable` or a transfer to an enclosing operation prevents
removal.

Julia normally requires inference to prove that the statement is effect-free, cannot throw
and terminates. Julia 1.11 omits the termination check, as its optimizer does. The result
type must also differ from `Union{}`. A call proven total from its callee and operand
types can be removed without flags if all operands are values or data. See
[`speculatable`](@ref) for the supported intrinsics.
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

Return whether `op` can also run on a path where it did not originally execute and still
give the same result. Operations with regions cannot be speculated.

For Julia statements, inference flags can depend on the original control flow. Speculation
requires a proof from the operation and operand types alone. Every operand must be a value
or data, including any binding the layer proves constant and silent over the IR's worlds
(see [`effects`](@ref)). The following cases qualify.

- Calls to `===`, or to `Core.ifelse` with a `Bool` condition.
- Nonthrowing integer intrinsics on operands of one primitive type (`add_int`, `sub_int`,
  `mul_int`, `and_int`, `or_int`, `xor_int`, `neg_int`, `not_int` and integer
  comparisons).
- Shifts of a fixed-width integer by a fixed-width count no wider than the value
  (`shl_int`, `lshr_int`, `ashr_int`).
- Conversions between fixed-width integers with a constant destination type. `sext_int`
  and `zext_int` widen, `trunc_int` narrows and `bitcast` preserves width.
- Reads of bits fields of immutable objects and value statements of literals or constants.

Check memory conflicts separately with [`interferes`](@ref) and ensure each operand is
visible at the destination (see [`def_region`](@ref)).
"""
function speculatable(ir::IR, op::Op)
    checkop(ir, op)
    ir.op_regions[op.id] == 0 || return false
    return effects(ir, op).speculatable
end

"""
    interferes(ir, a, b) -> Bool

Return whether changing the order of `a` and `b` risks a memory conflict. A conflict
requires a possible write and an access whose ordering the operands do not establish. For
owners, include the [`effects`](@ref) of nested operations. Check control flow, operand
visibility and speculation separately.
"""
function interferes(ir::IR, a::Op, b::Op)
    checkop(ir, a)
    checkop(ir, b)
    ma, mb = memory_classes(ir, a), memory_classes(ir, b)
    return any(x -> any(y -> conflict(x, y), mb), ma)
end

# Collect the nonempty memory classes in the subtree. Each class includes the dialect
# because `:ordered` is relative to that dialect.
function memory_classes(ir::IR, op::Op)
    out = Set{Tuple{Symbol, Symbol}}()
    add(x) = (m = effects(ir, x).memory;
              m === :none || push!(out, (m, kindinfo(ir.op_kind[x.id]).dialect)))
    add(op)
    ir.op_regions[op.id] == 0 && return out
    foreach(r -> walk(add, ir, r), regions(ir, op))
    return out
end

# Reads can cross other reads. Two `:ordered` operations in one dialect express their
# ordering through operands. Both `interferes` and LICM use this test.
conflict((x, dx)::Tuple{Symbol, Symbol}, (y, dy)::Tuple{Symbol, Symbol}) =
    !(x === :read && y === :read) && !(x === :ordered && y === :ordered && dx === dy)

# Does every transfer of `t` stay inside `op` or complete it? A terminator without edges
# (`unreachable`) completes nothing.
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
