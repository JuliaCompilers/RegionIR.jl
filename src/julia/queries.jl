# Only use Julia's semantics until a consumer installs its own rules with `setlayer!`.
function julia_semantics(ir::IR)
    info = julia_info(ir)
    info.rules === nothing ||
        throw(ArgumentError("this IR was converted to a consumer's types and has left Julia's semantics"))
    return info
end

"""
    lattice(ir, v::Value)

Return the stored inference result for `v`, such as a `Const`, `PartialStruct`
or type. Fall back to the value's widened type when no finer information remains.
"""
function lattice(ir::IR, v::Value)
    l = julia_info(ir).lattice[v]
    return l === nothing ? type(ir, v) : l
end

# Some(::Type{T}) reconstructs the value from T. Julia can reuse that
# specialization for an equal but nonidentical type and trap on the second
# call. Store the original object directly.
wrap_constant(@nospecialize(x)) = Some{Any}(x)

# `value` holds the constant shared by all worlds, or `nothing` if unknown.
# `data` also requires that reading it is defined and silent in every world.
struct BindingFacts
    value::Union{Nothing, Some{Any}}
    data::Bool
end
const NOT_CONSTANT = BindingFacts(nothing, false)

@static if VERSION >= v"1.12-"
    # Julia consults flags along the import path to decide whether to warn.
    const DEPRECATION_FLAGS = |(zero(UInt), (UInt(getfield(Base, n)) for n in
        (:PARTITION_FLAG_DEPRECATED, :PARTITION_FLAG_DEPWARN,
         :PARTITION_FLAG_IMPLICITLY_DEPRECATED) if isdefined(Base, n))...)

    # Deprecating an imported name can make a read warn without changing its
    # value. Julia 1.14 includes warnings in `binding_access_key` and invalidates
    # the reader. Julia 1.12 and 1.13 only compare the final bindings.
    const IMPORT_WALK_INVALIDATES = isdefined(CC, :binding_access_key)

    # Follow imports to the final partition as in `Compiler.walk_binding_partition`.
    # Each path covers the intersection of its partitions' world ranges. Repeat
    # at the next world until all of `worlds` is covered.
    #
    # Every path must end at the same defined constant. A singleton binding
    # type can still be unassigned. Exclude backdated constants because Julia
    # warns on reads and inference treats them as guards. Deprecation anywhere
    # on a path can also make the read observable. For future worlds, rely on
    # Julia's invalidation rules only where they account for those warnings.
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
                found = wrap_constant(x)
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

    # A defined constant is safe to read silently unless backdated or deprecated.
    function silent_constant(p::Core.BindingPartition)
        k = Base.binding_kind(p)
        return Base.is_defined_const_binding(k) && k != Base.PARTITION_KIND_BACKDATED_CONST &&
               p.kind & DEPRECATION_FLAGS == 0
    end
else
    # Julia 1.11 has no binding partitions. Follow inference and use a defined
    # constant's current value. Redefinition is unsupported and does not invalidate
    # compiled code. A deprecated binding can still warn when read.
    function binding_facts(g::GlobalRef, worlds, now::UInt = Base.get_world_counter())
        rt = CC.abstract_eval_globalref_type(g)
        rt isa Core.Const || return NOT_CONSTANT
        return BindingFacts(wrap_constant(rt.val), !Base.isdeprecated(g.mod, g.name))
    end
end

# Julia 1.14 records a resolved global as a literal `Core.BindingPartition`
# in optimized IR. It applies across the worlds covered by inference.
@static if isdefined(CC, :partition_rt)
    partition_element(@nospecialize(x)) =
        x isa Core.BindingPartition ? CC.partition_rt(x) : nothing
else
    partition_element(@nospecialize(x)) = nothing
end

function const_of(@nospecialize(l))
    l isa Core.Const && return wrap_constant(l.val)
    T = CC.widenconst(l)
    T === Nothing && return wrap_constant(nothing)  # `singleton_type` uses `nothing` for failure.
    v = CC.singleton_type(T)
    return v === nothing ? nothing : wrap_constant(v)
end

"""
    known_constant(ir, x) -> Union{Some, Nothing}

Return a `Some` containing the constant value of `x`, or `nothing` if unknown.
Use `something` to unwrap the result. The constant `nothing` is wrapped too.

- A `Literal` gives its object with one level of quoting removed. An unquoted
  `Expr` has no known value. A resolved binding partition must be constant.
- A `GlobalRef` must name the same constant throughout the IR's `valid_worlds`.
  Without a recorded range, the query uses the current world.
- A `Value` must have a constant or singleton inference result.
- `Absent` and `Token` always give `nothing`.

Queries on a `Value` or `GlobalRef` require IR imported from Julia. Knowing
the value of a binding alone does not establish that the read is silent.
"""
function known_constant(ir::IR, l::Literal)
    x = l.value
    x isa QuoteNode && return wrap_constant(x.value)
    x isa Expr && return nothing
    p = partition_element(x)
    p === nothing || return p isa Core.Const ? wrap_constant(p.val) : nothing
    return wrap_constant(x)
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

# Cache facts by world range and world counter. An open-ended range can
# include definitions made after the last query. If the IR has no recorded
# range, query the current world each time.
function binding_facts(ir::IR, id::Int32)
    info = julia_info(ir)
    worlds = info.valid_worlds
    worlds === nothing && return binding_facts(ir.bindings[id], current_worlds())
    memo = info.constants
    now = Base.get_world_counter()              # Capture before resolving the binding.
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

# `effects` treats a binding read like a literal only if every execution
# silently yields the same value. For open-ended ranges, rely on the same
# code-instance invalidation as inference, subject to the import restrictions
# in `binding_facts`. From Julia 1.12 onward, the current world alone cannot
# justify this assumption when `valid_worlds` is missing. Julia 1.11 uses
# its usual constant-folding rules.
#
# `latestworld` lets the function read bindings outside its recorded range.
function data_binding(ir::IR, id::Int32)
    info = ir.ext::JuliaInfo
    @static if VERSION >= v"1.12-"
        info.valid_worlds === nothing && return false
    end
    advances_world(ir, info) && return false
    return binding_facts(ir, id).data
end

# Once we see `julia.latestworld`, treat every `GlobalRef` as a read.
# A resolved partition still identifies its own binding. Operation IDs are
# never reused, so scan only new operations. `drop_facts!` catches in-place
# replacements with `latestworld`.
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
function binding_read(info::JuliaInfo, ir::IR, g::GlobalRef)
    @static if VERSION >= v"1.12-"
        info.valid_worlds === nothing && return :read
    end
    advances_world(ir, info) && return :read
    worlds = info.valid_worlds
    return binding_facts(g, worlds === nothing ? current_worlds() : worlds).data ? nothing : :read
end

# Match `verify_ir`'s version-specific rules for a binding used as a value,
# for example as a callee, argument, phi input or return value.
@static if isdefined(CC, :value_position_globalref_from_lowering)
    # Julia 1.14 accepts world-1 constants and constants of top modules.
    value_binding(g::GlobalRef, worlds) = CC.world1_const(g) ||
        CC.value_position_globalref_from_lowering(g) && CC.is_const_globalref_now(g)
elseif VERSION >= v"1.12-"
    # Julia 1.12 and 1.13 accept bindings in `Core` or `Base` and constants
    # defined throughout the IR's world range.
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
    # Julia 1.11 checks the current world.
    value_binding(g::GlobalRef, worlds) = isdefined(g.mod, g.name) && isconst(g.mod, g.name)
end

# Return indices into `all_words` that Julia checks as values after export.
# Exclude standalone global reads, assignment destinations, `gc_preserve_end`
# and phi inputs from function entry.
#
# Julia also skips certain binding operations. These include `isdefined`
# (only the one-argument form on 1.11), assignment from a binding on 1.11,
# `throw_undef_if_not` from 1.12 and calls to `cglobal` through 1.13.
# On 1.12 and 1.13 Julia skips `leave` and the direct operands of
# `ReturnNode`, `GotoIfNot` and `EnterNode`. Edge arguments still feed phis.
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
    k == K_JL_ASSIGN && return 2:n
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
            return nown+1:n
        elseif k == K_SCF_CONDITION
            return 2:n
        end
    end
    return 1:n
end

# Export uses the entry of `cfg` as function entry if no statement precedes
# it. Root cells emit no statements there, and `layout_owner!` emits the
# bodies of enclosing `block` operations in place.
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

# Only suggest `Literal(x)` if it denotes the same object and reading `g` is
# silent. Julia interprets quotes and expressions specially in operand position.
function literal_repair(ir::IR, g::GlobalRef)
    c = known_constant(ir, g)
    (c === nothing || evaluated(ir, g)) && return false
    l = known_constant(ir, Literal(something(c)))
    return l !== nothing && something(l) === something(c)
end

# Check binding operands even in unreachable code that export omits.
# `refused[id]` is true when Julia rejects binding `id` as a value.
# Check only direct operands. Some consumers use nested expressions, as
# does Julia for `static_parameter` before 1.14 and `foreigncall` library
# names. `in_place` accounts for evaluating those expressions.
function binding_problems!(out::Vector{Pair{Op, String}}, ir::IR, op::Op,
                           refused::Vector{Bool})
    ws = all_words(ir, op)
    k = ir.op_kind[op.id]
    for i in value_operands(ir, op)
        o = @inbounds ws[i]
        isbinding(o) || continue
        id = payload(o)
        k != K_JL_LEAVE && !refused[id] && continue   # `leave` requires an enter.
        g = ir.bindings[id]
        fix = literal_repair(ir, g) ? "use `Literal(x)` for the object `x` it names, or read it" :
              "read it"
        push!(out, op => "$(operand_name(ir, op, i)) is the binding $g, which Julia $(VERSION.major).$(VERSION.minor) " *
                         "does not take as a value there: $fix with a `julia.value` of the binding " *
                         "where the read should run and use its result")
    end
end

"""
    operand_type(ir, x) -> Type

Return the type of the value produced by operand `x`. For a `Value`, use its
stored [`type`](@ref), even in hand-built IR. Otherwise use `Core.Typeof` on
the [`known_constant`](@ref), so a type object `T` gives `Type{T}`.

Return `Any` when the value is unknown, including for absent operands, tokens,
nonconstant bindings and unevaluated expressions. A `GlobalRef` requires IR
imported from Julia.
"""
operand_type(ir::IR, v::Value) = type(ir, v)
function operand_type(ir::IR, @nospecialize(x))
    c = known_constant(ir, x)
    return c === nothing ? Any : Core.Typeof(something(c))
end

# Quoted literals carry the quoted value. An expression or a binding partition
# can evaluate to a value of a different type from the syntax that describes it.
init_type(::JuliaInfo, ir::IR, l::Literal) = operand_type(ir, l)

is_partition(@nospecialize(x)) = @static VERSION >= v"1.12-" ? x isa Core.BindingPartition : false

# An expression runs at the use site (`:code`). A resolved partition reads
# its global (`:read`) unless the read silently returns a constant.
function in_place(::JuliaInfo, @nospecialize(x))
    x isa Expr && return :code
    @static if VERSION >= v"1.12-"
        x isa Core.BindingPartition && return silent_constant(x) ? nothing : :read
    end
    return nothing
end

"""
    callee(ir, op) -> Union{Some, Nothing}

Return [`known_constant`](@ref) for the callee of `julia.call`, `julia.invoke`
or `julia.invoke_modify`. Return `nothing` for other operations.

Read the raw callee with `operand(ir, op, :callee)`, often a `GlobalRef` in
imported IR. Use `operands(ir, op, :args)` for the arguments.
"""
function callee(ir::IR, op::Op)
    k = kind(ir, op)
    k == K_JL_CALL || k == K_JL_INVOKE || k == K_JL_INVOKE_MODIFY || return nothing
    return known_constant(ir, @inbounds words(ir, op)[1])
end

"""
    SourceLocation(method, file::Symbol, line::Int32)

One frame of Julia's debug information. The frame identifies a source `file`
and `line`. The `method` is usually a `MethodInstance` or `Method`. It can
also be a `Symbol` such as `Symbol("macro expansion")`, a top-level thunk's
name, or `nothing`.
"""
struct SourceLocation
    method::Any
    file::Symbol
    line::Int32
end
Base.show(io::IO, loc::SourceLocation) = print(io, loc.method, " at ", loc.file, ":", loc.line)

"""
    source_location(ir, op) -> Vector{SourceLocation}

Return one frame per level of inlining, starting with the imported function
and ending at the statement that produced `op`. Return an empty vector if
`op` has no location. Operations inserted during lifting inherit their
anchor's location (see [`insert!`](@ref)).
"""
function source_location(ir::IR, op::Op)
    info = julia_info(ir)
    loc = location(ir, op)
    @static if VERSION >= v"1.12-"
        di = info.debuginfo
        (loc == NO_LOC || di === nothing) && return SourceLocation[]
        # Give `buildLineInfoNode` a stream containing just this location.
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

# Preserve quotes when unwrapping literals. Only the emitter can assign
# an SSA name to the operation a token refers to.
function julia_operand(@nospecialize(x))
    x isa Literal && return x.value
    x isa Token && throw(ArgumentError("no default Julia operand for a token naming $(x.op): " *
                                       "pass `statement` an `f` that names that operation"))
    return x
end

"""
    statement(f, ir, op)
    statement(ir, op)

Reconstruct the Julia statement represented by `op` for an emitter that
works with `IRCode` statements. The optional function `f` maps each operand
in order, in the form returned by [`operands`](@ref). By default, `statement`
unwraps each `Literal` with its original quoting, rejects a `Token` with an
`ArgumentError` and leaves `Value`, `GlobalRef` and `Absent()` unchanged.

The default statement contains `Value` objects where Julia uses `SSAValue`
or `Argument`. To restore Julia's naming, map `v` to `Core.Argument(n)` when
`def(ir, v) == ArgumentOf(ROOT, n)` and map other values to the emitter's
SSA names. A `Token` refers to an operation whose SSA name only the emitter
knows. Map it with `f` to build `Expr(:pop_exception, f(token))` or
`PhiCNode(Any[f(token)...])`. To inspect the `try` or `enter` directly,
use `operand(ir, op, :handler).op` on the `pop_exception`.

- Expression heads produce a fresh `Expr`. An `invoke` or `invoke_modify`
  places its target attribute first. Data fields of `static_parameter`,
  `boundscheck`, `meta` and similar heads reach `f` as literals.
- `julia.pi` produces a `PiNode` with its type attribute. `julia.upsilon`
  and `julia.phic` produce an `UpsilonNode` and a `PhiCNode` respectively.
- `julia.value` returns `f(x)` directly for a global read, literal or copy.

The statement shares literal objects and attributes with `op`. Read result
information with [`type`](@ref) and [`lattice`](@ref), and operation metadata
with [`flags`](@ref) and [`source_location`](@ref).

Use [`hasstatement`](@ref) to check support. Unsupported kinds throw an
`ArgumentError` before `f` runs. Read control flow, including terminators and
region owners, from regions, [`edges`](@ref) and [`transfers`](@ref).
Handle `julia.check_bool` and operations of other dialects separately.
"""
function statement(f, ir::IR, op::Op)
    k = kind(ir, op)
    if !hasstatement(k)
        throw(ArgumentError(isterminator(k) || ownsregions(k) ?
                            "$k is control flow, which has no Julia statement form" :
                            "$k does not stand for a Julia statement"))
    end
    head = k == K_JL_INVOKE ? :invoke : k == K_JL_INVOKE_MODIFY ? :invoke_modify :
           get(HEAD_OF, k, nothing)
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
    hasstatement(k::Kind) -> Bool

Return whether [`statement`](@ref) can reconstruct a Julia statement of
kind `k`. This covers the Julia dialect except `julia.enter` and
`julia.check_bool`. An `Expr`-based emitter can handle its own kinds first,
then use this predicate to dispatch to its statement emitter. Operations
with token operands require a mapping function that names the referenced
operations.
"""
hasstatement(k::Kind) =
    !(isterminator(k) || ownsregions(k)) &&
    (haskey(HEAD_OF, k) || k in (K_JL_INVOKE, K_JL_INVOKE_MODIFY, K_JL_VALUE, K_JL_PI,
                                  K_JL_UPSILON, K_JL_PHIC))
