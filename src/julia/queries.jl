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

# What reading a binding gives over a range of worlds: the constant it holds in every one
# of them (`nothing`: none), and whether the read is data there (`data`: defined, silent
# and that same object in every world).
struct BindingFacts
    value::Union{Nothing, Some}
    data::Bool
end
const NOT_CONSTANT = BindingFacts(nothing, false)

@static if VERSION >= v"1.12-"
    # a partition flag by which reading the binding warns (or may: Julia decides whether
    # a deprecation warns from the flags of the partitions it walks through)
    const DEPRECATION_FLAGS = |(zero(UInt), (UInt(getfield(Base, n)) for n in
        (:PARTITION_FLAG_DEPRECATED, :PARTITION_FLAG_DEPWARN,
         :PARTITION_FLAG_IMPLICITLY_DEPRECATED) if isdefined(Base, n))...)

    # Whether Julia invalidates the code that reads a global through an import when the
    # read starts to warn because the importing name is deprecated: 1.14 compares the
    # resolved access, its warning included (`binding_access_key`); 1.12 and 1.13 compare
    # the leaves, so the reader's code instance stays valid.
    const IMPORT_WALK_INVALIDATES = isdefined(CC, :binding_access_key)

    # Every world of `worlds` from the first, each partition and the import walk from it
    # to its leaf (as `Compiler.walk_binding_partition`, over the worlds where every
    # partition on the walk holds): a leaf must be a defined constant that is not backdated
    # (Julia warns when a backdated one is read, and inference takes it for a guard), and
    # every leaf the same object. A singleton type is not enough: the binding may be
    # unassigned. The read is silent when no partition on any walk is deprecated. Worlds
    # after `now` (the world counter, read before the walk) have not been seen: they are
    # trusted as inference trusted them (`data_binding`), but for a read through an import
    # where Julia would not invalidate the IR's code instance when the importing name is
    # deprecated in one of them.
    function binding_facts(g::GlobalRef, worlds, now::UInt = Base.get_world_counter())
        b = convert(Core.Binding, g)
        w = worlds.min_world
        found = nothing
        silent = true
        while true
            p = CC.lookup_binding_partition(w, b)
            top = p.max_world
            silent &= p.kind & DEPRECATION_FLAGS == 0
            imported = false
            while CC.is_some_binding_imported(Base.binding_kind(p))
                imported = true
                p = CC.lookup_binding_partition(w, Base.partition_restriction(p)::Core.Binding)
                top = min(top, p.max_world)
                silent &= p.kind & DEPRECATION_FLAGS == 0
            end
            k = Base.binding_kind(p)
            Base.is_defined_const_binding(k) && k != Base.PARTITION_KIND_BACKDATED_CONST ||
                return NOT_CONSTANT
            x = Base.partition_restriction(p)
            if found === nothing
                found = Some(x)
            elseif something(found) !== x
                return NOT_CONSTANT
            end
            if top >= worlds.max_world
                open_import = imported && worlds.max_world > now && !IMPORT_WALK_INVALIDATES
                return BindingFacts(found, silent && !open_import)
            end
            w = top + 1
        end
    end

    # Whether `p` is a partition of a defined constant, not backdated, without deprecation:
    # reading it gives its object, silently.
    function silent_constant(p::Core.BindingPartition)
        k = Base.binding_kind(p)
        return Base.is_defined_const_binding(k) && k != Base.PARTITION_KIND_BACKDATED_CONST &&
               p.kind & DEPRECATION_FLAGS == 0
    end
else
    # Julia 1.11 has no world-partitioned bindings. Its inference takes a defined constant
    # in the current world for its value, and the code it compiles keeps that value
    # (redefining a constant is not supported there, and invalidates nothing): the same
    # assumption, plus that the binding is not deprecated.
    function binding_facts(g::GlobalRef, worlds, now::UInt = Base.get_world_counter())
        rt = CC.abstract_eval_globalref_type(g)
        rt isa Core.Const || return NOT_CONSTANT
        return BindingFacts(Some(rt.val), !Base.isdeprecated(g.mod, g.name))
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
    id == 0 || return binding_facts(ir, id).value
    worlds = julia_info(ir).valid_worlds
    return binding_facts(g, worlds === nothing ? current_worlds() : worlds).value
end
known_constant(ir::IR, v::Value) = const_of(lattice(ir, v))
known_constant(::IR, ::Union{Absent, Token}) = nothing
known_constant(ir::IR, o::Operand) =
    isbinding(o) ? binding_facts(ir, payload(o)).value : known_constant(ir, unpack(ir, o))

current_worlds() = (w = Base.get_world_counter(); (; min_world = w, max_world = w))

struct Unseen end
const UNSEEN = Unseen()

# What reading binding `id` of the pool gives over the IR's worlds. The answer is kept for
# as long as no new world exists (a range open at the top reaches worlds a later
# definition creates) and the worlds are the same; without worlds of its own the IR
# answers in the current world, asked anew.
function binding_facts(ir::IR, id::Int32)
    info = julia_info(ir)
    worlds = info.valid_worlds
    worlds === nothing && return binding_facts(ir.bindings[id], current_worlds())
    memo = info.constants
    now = Base.get_world_counter()              # (read before resolving)
    at = (worlds, now)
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
    c === UNSEEN || return c::BindingFacts
    return memo[id] = binding_facts(ir.bindings[id], worlds, now)
end

# Whether reading binding `id` of the pool where an operation runs is data: defined, silent
# and the same value at every execution the IR is valid for, so that `effects` counts it as
# a literal (docs/design.md §3.7). Over the IR's `valid_worlds`: worlds not yet seen (a
# range open at the top) are trusted as inference trusted them (Julia invalidates the code
# instance the IR comes from when the binding changes, and the IR's types and resolved
# callees rest on it already), but for a read through an import on Julia 1.12 and 1.13
# (`binding_facts`). An IR without worlds proves nothing on Julia 1.12 and later (the
# current world need not be the one it runs in); Julia 1.11 records none, and there a
# constant is data as its own constant folding takes it (`binding_facts`). Never once the IR
# is seen to hold a `latestworld`, after which it reads in worlds its range does not
# describe.
function data_binding(ir::IR, id::Int32)
    info = ir.ext::JuliaInfo
    @static if VERSION >= v"1.12-"
        info.valid_worlds === nothing && return false
    end
    advances_world(ir, info) && return false
    return binding_facts(ir, id).data
end

# Whether `ir` has been seen to hold a `julia.latestworld`: once seen, no `GlobalRef` of it
# is data (a frozen binding partition names its read and is judged alone). Ids are never
# reused, so only the operations made since the last call are looked at; one that becomes
# a `latestworld` in place is seen by `drop_facts!`.
function advances_world(ir::IR, info::JuliaInfo)
    info.advances_world && return true
    n = length(ir.op_kind)
    for i in info.world_scanned+1:n
        ir.op_kind[i] == K_JL_LATESTWORLD && return info.advances_world = true
    end
    info.world_scanned = n
    return false
end

binding_read(::JuliaInfo, ir::IR, id::Int32) = data_binding(ir, id) ? nothing : :read

# Whether Julia's IR verifier (`verify_ir`, its `check_op`) takes binding `g` as an
# operand in a value position (a call's callee or argument, a phi's input, a returned
# value, ...) of IR valid over `worlds`. Its rule differs by version:
@static if isdefined(CC, :value_position_globalref_from_lowering)
    # 1.14 on: a world-1 constant, or a constant of a top module (`Core`, `Base`)
    value_binding(g::GlobalRef, worlds) = CC.world1_const(g) ||
        CC.value_position_globalref_from_lowering(g) && CC.is_const_globalref_now(g)
elseif VERSION >= v"1.12-"
    # 1.12, 1.13: `Core`, `Base`, or a constant defined in every world of the IR
    function value_binding(g::GlobalRef, worlds)
        (g.mod === Core || g.mod === Base) && return true
        if worlds === nothing
            w = Base.get_world_counter()
            worlds = CC.WorldRange(w, w)
        end
        found, alldef = CC.scan_leaf_partitions(nothing, g,
                                                CC.WorldWithRange(CC.min_world(worlds), worlds)) do _, _, bpart
            CC.is_defined_const_binding(CC.binding_kind(bpart))
        end
        return alldef && CC.max_world(found) >= CC.max_world(worlds) &&
               CC.min_world(found) <= CC.min_world(worlds)
    end
else
    # 1.11: a constant now
    value_binding(g::GlobalRef, worlds) = isdefined(g.mod, g.name) && isconst(g.mod, g.name)
end

# The operands of `op` (as indices into `all_words`) that Julia's IR verifier checks as
# values once exported: all of them, but where the statement is the binding itself (a
# `julia.value`, a global read of its own), the binding an assignment writes, the
# function's own entry into a `cfg` at its start (phis on the entry edge are not
# checked), or Julia skips the statement: `gc_preserve_end`; an `isdefined` of a binding
# (on 1.11 one with no field); from 1.12 a `throw_undef_if_not` of one, and on 1.11 an
# assignment from one; up to 1.13 a call whose callee is a binding named `cglobal`; on
# 1.12 and 1.13 a `leave`, and the operand of what exports as a terminator (`ReturnNode`,
# `GotoIfNot`, `EnterNode`: a return, a branch, the check of a branch's condition, a
# try's scope).
function value_operands(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    n = Int(ir.op_nopnd[op.id])
    nown = Int(ir.op_nown[op.id])
    ws = all_words(ir, op)
    (k == K_JL_VALUE || k == K_JL_GC_PRESERVE_END) && return 1:0
    k == K_CFG && enters_function(ir, op) && return nown+1:n
    @static if VERSION >= v"1.12-"
        k == K_JL_ISDEFINED && nown >= 1 && isbinding(ws[1]) && return 1:0
        k == K_JL_THROW_UNDEF_IF_NOT && nown >= 1 && isbinding(ws[1]) && return 1:0
    else
        k == K_JL_ISDEFINED && nown == 1 && isbinding(ws[1]) && return 1:0
        k == K_JL_ASSIGN && nown >= 2 && isbinding(ws[2]) && return 1:0
    end
    k == K_JL_ASSIGN && return 2:n          # (the binding written is not a use)
    @static if !isdefined(CC, :value_position_globalref_from_lowering)
        if k == K_JL_CALL && nown >= 1
            f = ws[1]
            isbinding(f) && ir.bindings[payload(f)].name === :cglobal && return 1:0
        end
    end
    @static if VERSION >= v"1.12-" && !isdefined(CC, :value_position_globalref_from_lowering)
        k == K_JL_LEAVE && return 1:0
        if k == K_RETURN || k == K_IF || k == K_CONDBR || k == K_TRY || k == K_JL_ENTER ||
           k == K_JL_CHECK_BOOL
            return nown+1:n                     # (the arguments of its edges are phis')
        elseif k == K_SCF_CONDITION
            return 2:n
        end
    end
    return 1:n
end

# Whether `cfg` is the first thing the function does, so that export makes its entry the
# function's own (`layout_owner!`): nothing comes before it but cells of the function's
# region, which are not exported there, and `block`s it starts, which export lays out
# where they are.
function enters_function(ir::IR, cfg::Op)
    op = cfg
    while true
        r = ir.op_parent[op.id]
        p = prev_op(ir, op)
        while p !== nothing
            r == ROOT && ir.op_kind[p.id] == K_CELL || return false
            p = prev_op(ir, p)
        end
        r == ROOT && return true
        op = owner(ir, r)
        ir.op_kind[op.id] == K_BLOCK || return false
    end
end

operand_name(ir::IR, op::Op, i::Int) =
    i <= ir.op_nown[op.id] ? "operand `$(role_of(kindinfo(ir.op_kind[op.id]), i).name)`" :
                             "an argument of an edge"

# A binding in a value position that Julia's IR verifier would refuse once exported
# (`value_binding`), as problems of `verify`: an editor names a known object with a
# literal, or reads the binding with an operation of its own where the read should run.
# (The operands of a head that holds only data are literals.) Code that export leaves
# out, which nothing reaches, is checked as well. An expression among the operands, which
# the Julia layer evaluates in place (`in_place`), is not checked: a consumer builds such
# IR on purpose (cuTile's tests), and Julia's own IR holds few (a `static_parameter`
# before 1.14, the library name of a `foreigncall`).
function binding_problems!(out::Vector{Pair{Op, String}}, info::JuliaInfo, ir::IR, op::Op,
                           ok::Dict{Int32, Bool})
    ws = all_words(ir, op)
    k = ir.op_kind[op.id]
    h = get(HEAD_OF, k, nothing)
    c = h === nothing ? nothing : get(CODECS, h, nothing)
    c === nothing || c.class == OPERANDS || return        # (literals that are data)
    for i in value_operands(ir, op)
        o = @inbounds ws[i]
        isbinding(o) || continue
        id = payload(o)
        k != K_JL_LEAVE &&      # (a `leave` names enters, which no binding is)
            get!(() -> value_binding(ir.bindings[id], info.valid_worlds), ok, id) && continue
        g = ir.bindings[id]
        push!(out, op => "$(operand_name(ir, op, i)) is the binding $g, which Julia $(VERSION.major).$(VERSION.minor) " *
                         "does not take as a value there: use `Literal(x)` for the object `x` it " *
                         "names, or read it with a `julia.value` of the binding where the read " *
                         "should run and use its result")
    end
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

is_partition(@nospecialize(x)) = @static VERSION >= v"1.12-" ? x isa Core.BindingPartition : false

# What Julia does with a literal operand where the operation using it runs (see the
# core's `in_place`): an expression is evaluated there (`:code`); a binding partition
# (Julia 1.14 resolves a global read to one) reads its global (`:read`), unless it is a
# constant read silently (`silent_constant`), which is data.
function in_place(::JuliaInfo, @nospecialize(x))
    x isa Expr && return :code
    @static if VERSION >= v"1.12-"
        x isa Core.BindingPartition && return silent_constant(x) ? nothing : :read
    end
    return nothing
end

"""
    callee(ir, op) -> Union{Some, Nothing}

The function a `julia.call`, `julia.invoke` or `julia.invoke_modify` calls, if it is
known (see [`known_constant`](@ref)); `nothing` for any other operation. The operand that
names it is the call's `:callee` role (`operand(ir, op, :callee)`, usually a `GlobalRef`
in imported code), its arguments the variadic `:args` (`operands(ir, op, :args)`).
"""
function callee(ir::IR, op::Op)
    k = kind(ir, op)
    k == K_JL_CALL || k == K_JL_INVOKE || k == K_JL_INVOKE_MODIFY || return nothing
    return known_constant(ir, @inbounds words(ir, op)[1])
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
        di = info.debuginfo
        (loc == NO_LOC || di === nothing) && return SourceLocation[]
        # `buildLineInfoNode` reads a statement's location from a stream; give it one
        # that holds just this location
        tmp = CC.DebugInfoStream(Int32[loc...])
        tmp.def = di.def
        tmp.linetable = di.linetable
        tmp.edges = di.edges
        tmp.firstline = di.firstline
        stack = Base.IRShow.buildLineInfoNode(tmp, nothing, 1)
        return SourceLocation[SourceLocation(n.method, n.file, n.line) for n in stack]
    else
        lt = info.debuginfo
        (loc[1] == 0 || lt === nothing) && return SourceLocation[]
        out = SourceLocation[]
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
# (quoted as it was found), a token refused (the caller names the operation it names:
# `IRCode` has an `SSAValue` there), everything else as `operands` gives it.
function julia_operand(@nospecialize(x))
    x isa Literal && return x.value
    x isa Token && throw(ArgumentError("no default Julia operand for a token naming $(x.op): " *
                                       "pass `statement` an `f` that names that operation"))
    return x
end

"""
    statement(f, ir, op)
    statement(ir, op)

The Julia IR statement `op`, an operation of the `julia` dialect, stands for: what an
emitter written for `IRCode` statements takes. Each operand `x`, as [`operands`](@ref) gives
it (a `Value`, a `Literal`, a `GlobalRef` for a binding reference, `Absent()`, or a
`Token`), is replaced by `f(x)`, in order. Without `f`, a literal is replaced by the
object it holds (quoted as it was found), a `Token` is refused with an `ArgumentError`,
and every other operand stays as it is, so the statement holds `Value`s where `IRCode`
has `SSAValue`s and `Argument`s; an `f` that maps a function argument (`def(ir, v) ==
ArgumentOf(ROOT, n)`) to `Core.Argument(n)` and other values to the emitter's names for
them gives a statement of the original shape. A token names an operation (the `try` or
`enter` a `pop_exception` restores the exception stack of, the upsilons of a `phic`),
for which `IRCode` has an `SSAValue` that only the caller can name: an `f` that names it
gives `Expr(:pop_exception, f(token))` and `PhiCNode(Any[f(token)...])`; an emitter that
reads the operation itself takes `operand(ir, op, :handler).op`.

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
