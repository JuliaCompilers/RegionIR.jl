# Queries of the Julia layer: lattice elements, constants, callees, source locations.

# The Julia layer's data of `ir`, which must still have Julia's semantics (not converted
# by a consumer, see `setlayer!`).
function julia_semantics(ir::IR)
    info = julia_info(ir)
    info.rules === nothing ||
        throw(ArgumentError("this IR was converted to a consumer's types and has left Julia's semantics"))
    return info
end

"""
    lattice(ir, v::Value)

The inference lattice element of `v` (a `Const`, `PartialStruct`, ... or a type). The
core stores the widened type; this is what inference knew.
"""
function lattice(ir::IR, v::Value)
    l = julia_info(ir).lattice[v]
    return l === nothing ? type(ir, v) : l
end

# The constant a binding holds in every world of `worlds`, following imports, or
# `nothing`. Every leaf partition the range touches must be a constant with the same
# value: a binding that is merely typed as a singleton may be unassigned.
@static if VERSION >= v"1.12-"
    # the leaf partition of binding `b` in world `w`: its lattice element, and the worlds
    # over which the walk to it holds
    function leaf_load(b::Core.Binding, w::UInt)
        p = CC.lookup_binding_partition(w, b)
        @static if isdefined(CC, :walk_to_leaf_partition)
            valid, leaf = CC.walk_binding_partition(b, p, w, false)
            return valid, CC.partition_rt(leaf.partition)
        else
            valid, (lb, lp) = CC.walk_binding_partition(b, p, w)
            return valid, CC.abstract_eval_partition_load(nothing, lb, lp).rt
        end
    end

    function binding_constant(g::GlobalRef, worlds)
        b = convert(Core.Binding, g)
        w = worlds.min_world
        found = nothing
        while true
            valid, rt = leaf_load(b, w)
            rt isa Core.Const || return nothing
            if found === nothing
                found = Some(rt.val)
            elseif something(found) !== rt.val
                return nothing
            end
            valid.max_world >= worlds.max_world && return found
            w = valid.max_world + 1
        end
    end
else
    # 1.11 has no world-partitioned bindings
    function binding_constant(g::GlobalRef, worlds)
        rt = CC.abstract_eval_globalref_type(g)
        return rt isa Core.Const ? Some(rt.val) : nothing
    end
end

# Julia 1.14 puts the resolved `Core.BindingPartition` of a global in optimized IR, where
# it is a literal; it holds over the worlds inference resolved it for.
@static if isdefined(CC, :partition_rt)
    partition_element(@nospecialize(x)) =
        x isa Core.BindingPartition ? CC.partition_rt(x) : nothing
else
    partition_element(@nospecialize(x)) = nothing
end

function const_of(@nospecialize(l))
    l isa Core.Const && return Some(l.val)
    T = CC.widenconst(l)
    T === Nothing && return Some(nothing)       # (which `singleton_type` cannot say)
    v = CC.singleton_type(T)
    return v === nothing ? nothing : Some(v)
end

"""
    known_constant(ir, x) -> Union{Some, Nothing}

The value operand `x` (a `Value`, `Literal`, `GlobalRef`, `Absent` or `Token`) is known to
have, as `Some(value)`, or `nothing` if it is not known: a literal's object (a quoted one
unquoted; an expression is not a value), a binding that holds the same constant in every
world of the IR's `valid_worlds` (or, without them, in the current world), or a value
inference typed as a constant or a singleton. `Some(nothing)` is the constant `nothing`.
"""
function known_constant(ir::IR, l::Literal)
    x = l.value
    x isa QuoteNode && return Some(x.value)
    x isa Expr && return nothing                # an unevaluated field, not a value
    p = partition_element(x)
    p === nothing || return p isa Core.Const ? Some(p.val) : nothing
    return Some(x)
end
function known_constant(ir::IR, g::GlobalRef)
    id = get(ir.binding_ids, g, Int32(0))
    id == 0 || return binding_known(ir, id)
    worlds = julia_info(ir).valid_worlds
    return binding_constant(g, worlds === nothing ? current_worlds() : worlds)
end
known_constant(ir::IR, v::Value) = const_of(lattice(ir, v))
known_constant(::IR, ::Union{Absent, Token}) = nothing
known_constant(ir::IR, o::Operand) =
    isbinding(o) ? binding_known(ir, payload(o)) : known_constant(ir, unpack(ir, o))

current_worlds() = (w = Base.get_world_counter(); (; min_world = w, max_world = w))

struct Unseen end
const UNSEEN = Unseen()

# The constant binding `id` of the pool holds. Over the IR's worlds the answer is kept
# for as long as no new world exists (a range open at the top reaches worlds a later
# definition creates) and the worlds are the same; without worlds of its own the IR
# answers in the current world, asked anew.
function binding_known(ir::IR, id::Int32)
    info = julia_info(ir)
    worlds = info.valid_worlds
    worlds === nothing && return binding_constant(ir.bindings[id], current_worlds())
    memo = info.constants
    at = (worlds, Base.get_world_counter())     # (read before resolving)
    if info.constants_at != at
        empty!(memo)
        info.constants_at = at
    end
    if id > length(memo)
        n = length(memo)
        resize!(memo, length(ir.bindings))
        fill!(view(memo, n+1:length(memo)), UNSEEN)
    end
    c = memo[id]
    c === UNSEEN || return c::Union{Nothing, Some}
    return memo[id] = binding_constant(ir.bindings[id], worlds)
end

"""
    operand_type(ir, x) -> Type

The type of what operand `x` evaluates to: a value's [`type`](@ref), otherwise the type of
its [`known_constant`](@ref) (`Core.Typeof`, so a type object `T` gives `Type{T}`). `Any`
when it is not known: an absent operand, a token, a binding that is not a constant over
the IR's worlds, an unevaluated expression.
"""
operand_type(ir::IR, v::Value) = type(ir, v)
function operand_type(ir::IR, @nospecialize(x))
    c = known_constant(ir, x)
    return c === nothing ? Any : Core.Typeof(something(c))
end

# Whether operand `o` stands for the same value wherever the operation runs: not a
# binding, which another operation may assign, and not something Julia evaluates where
# it is used (an `Expr`; on 1.12+ a binding partition read in place).
function evaluated_once(ir::IR, o::Operand)
    isbinding(o) && return false
    isliteral(o) || return true
    x = literal(ir, o)
    return !(x isa Expr) && !(isdefined(Core, :BindingPartition) && x isa Core.BindingPartition)
end

"""
    callee(ir, op) -> Union{Some, Nothing}

The function a `julia.call` or `julia.invoke` calls, if it is known (see
[`known_constant`](@ref)).
"""
function callee(ir::IR, op::Op)
    k = kind(ir, op)
    k == K_JL_CALL || k == K_JL_INVOKE || k == K_JL_INVOKE_MODIFY || return nothing
    ops = words(ir, op)
    isempty(ops) && return nothing
    return known_constant(ir, ops[1])
end

"""
    SourceLocation(method, file::Symbol, line::Int32)

One frame of where an operation comes from: line `line` of `file`, in `method`, which is
what Julia's debug information names: usually a `MethodInstance` (or a `Method`), a
`Symbol` where it names no method (`Symbol("macro expansion")`, a top-level thunk), or
`nothing`.
"""
struct SourceLocation
    method::Any
    file::Symbol
    line::Int32
end
Base.show(io::IO, loc::SourceLocation) = print(io, loc.method, " at ", loc.file, ":", loc.line)

"""
    source_location(ir, op) -> Vector{SourceLocation}

Where `op` comes from: one frame per level of inlining, outermost first, so the first is
in the function `ir` was imported from and the last is the code that holds the statement.
Empty if `op` has no location (operations a lift creates get their anchor's, see
[`insert!`](@ref)).
"""
function source_location(ir::IR, op::Op)
    info = julia_info(ir)
    loc = location(ir, op)
    @static if VERSION >= v"1.12-"
        loc == NO_LOC && return SourceLocation[]
        # `buildLineInfoNode` reads a statement's location from a stream; give it one
        # that holds just this location
        di = info.debuginfo
        tmp = CC.DebugInfoStream(Int32[loc...])
        tmp.def = di.def
        tmp.linetable = di.linetable
        tmp.edges = di.edges
        tmp.firstline = di.firstline
        stack = Base.IRShow.buildLineInfoNode(tmp, nothing, 1)
        return SourceLocation[SourceLocation(n.method, n.file, n.line) for n in stack]
    else
        loc[1] == 0 && return SourceLocation[]
        out = SourceLocation[]
        lt = info.debuginfo
        i = Int(loc[1])
        while i != 0            # from the innermost frame out
            n = lt[i]
            push!(out, SourceLocation(n.method, n.file, n.line))
            i = Int(n.inlined_at)
        end
        return reverse!(out)
    end
end

# The operand as the statements of the default `statement` hold it: a literal's object
# (quoted as it was found), everything else as `operands` gives it.
julia_operand(@nospecialize(x)) = x isa Literal ? x.value : x

"""
    statement(f, ir, op)
    statement(ir, op)

The Julia IR statement `op`, an operation of the `julia` dialect, stands for: what an
emitter written for `IRCode` statements takes. Each operand `x`, as [`operands`](@ref) gives
it (a `Value`, a `Literal`, a `GlobalRef` for a binding reference, `Absent()`, or a
`Token`), is replaced by `f(x)`, in order. Without `f`, a literal is replaced by the
object it holds (quoted as it was found) and every other operand stays as it is, so the
statement holds `Value`s where `IRCode` has `SSAValue`s and `Argument`s; an `f` that maps
a function argument (`def(ir, v) == ArgumentOf(ROOT, n)`) to `Core.Argument(n)` and
other values to the emitter's names for them gives a statement of the original shape.

The statement is built anew: an `Expr` for a call, `invoke` (its target, an attribute,
first, as Julia has it), `new`, `foreigncall` and every other `Expr` head, including the
heads whose operands are data (`static_parameter`, `boundscheck`, `meta`, ...), which `f`
gets as literals too; a `PiNode` for `julia.pi` (with its type attribute); an
`UpsilonNode` for `julia.upsilon`; a `PhiCNode` of `f` of the upsilons' `Token`s for
`julia.phic`; and for `julia.value`, a statement that is just a value (a global read, a
literal, a copy), `f(x)` itself. Literal objects and attributes are not copied. The
statement's type, flags and location are the operation's: [`type`](@ref) of its result,
[`lattice`](@ref), [`flags`](@ref), [`source_location`](@ref).

Terminators (`return`, the branches, `julia.enter`) and operations that own regions
(`if`, `loop`, `cfg`, ...) have no statement form: they are control flow, which an
emitter reads from the regions, [`edges`](@ref) and [`transfers`](@ref). For them, and for
kinds of other dialects, `statement` throws an `ArgumentError` without calling `f`.
"""
function statement(f, ir::IR, op::Op)
    k = kind(ir, op)
    if isterminator(k) || ownsregions(k)
        throw(ArgumentError("$k is control flow, which has no Julia statement form"))
    end
    head = k == K_JL_INVOKE ? :invoke : k == K_JL_INVOKE_MODIFY ? :invoke_modify :
           get(HEAD_OF, k, nothing)
    head === nothing && !(k in (K_JL_VALUE, K_JL_PI, K_JL_UPSILON, K_JL_PHIC)) &&
        throw(ArgumentError("$k does not stand for a Julia statement"))
    args = Any[f(o) for o in operands(ir, op)]
    if k == K_JL_VALUE
        return only(args)
    elseif k == K_JL_PI
        return Core.PiNode(only(args), attributes(ir, op).type)
    elseif k == K_JL_UPSILON
        return isempty(args) ? Core.UpsilonNode() : Core.UpsilonNode(only(args))
    elseif k == K_JL_PHIC
        return Core.PhiCNode(args)
    elseif k == K_JL_INVOKE || k == K_JL_INVOKE_MODIFY
        return Expr(head, attributes(ir, op).target, args...)
    end
    return Expr(head, args...)
end
statement(ir::IR, op::Op) = statement(julia_operand, ir, op)

"""
    imported_statement(ir, x::Union{Op, Value}) -> Union{Int, Nothing}

The index of the statement of the `IRCode` that `ir` was imported from (by
[`IR(::IRCode)`](@ref IR), [`structurize`](@ref) or [`code_structured`](@ref)) that
operation or value `x` came from, or `nothing` if it did not come from one. A key for
results of an analysis of that `IRCode`.

What came from statement `%i`: the value `%i` defined (a phi's is the argument of its
block, which a lift keeps as a region argument or the result of an operation, unless it
replaces it by its one input; the answer goes with the value), the
operation that became, the `br`, `condbr`, `return` or `unreachable` of a `GotoNode`,
`GotoIfNot` or `ReturnNode`, and the `enter` of an `EnterNode` with its token. On Julia
1.11, both operations of an assignment of an expression to a global (the expression and
the assignment) came from its statement, whose value is the assignment's. Function
arguments, the `cfg` operation and the jumps import adds where a block falls through, and
everything created after import (by a lift or an edit, including an operation that
replaced one) came from no statement.

This is a record of the import, not kept up to date: since ids are never reused, the
answer for `x` stays what it was for as long as `x` exists, and an operation that moved
or a value whose uses were replaced still answers the statement it came from, though it
may no longer compute what that statement did.

Import compacts a copy of `IRCode` that holds new nodes not yet inserted, whose statement
numbers the caller does not have: then the answer is always `nothing`. To use the
indices, compact first (`Compiler.compact!`) and analyze the IR that is imported.
"""
function imported_statement(ir::IR, x::Union{Op, Value})
    o = julia_info(ir).origins
    o === nothing && return nothing
    i = x isa Op ? (o::Origins).op[x] : (o::Origins).value[x]
    return i == 0 ? nothing : Int(i)
end
