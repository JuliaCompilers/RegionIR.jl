# Queries of the Julia layer: lattice elements, constants, callees, source locations.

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
    v = CC.singleton_type(T)
    return v === nothing ? nothing : Some(v)
end

"""
    known_constant(ir, x) -> Union{Some, Nothing}

The value an operand (or `Value`) is known to have: a literal (unquoted), a binding that
holds the same constant in every world of the IR's `valid_worlds`, or a value inference
typed as a constant or a singleton. `nothing` if it is not known.
"""
function known_constant(ir::IR, o::Operand)
    if isliteral(o)
        x = literal(ir, o)
        x isa QuoteNode && return Some(x.value)
        x isa Expr && return nothing            # an unevaluated field, not a value
        l = partition_element(x)
        l === nothing || return l isa Core.Const ? Some(l.val) : nothing
        return Some(x)
    elseif isbinding(o)
        worlds = julia_info(ir).valid_worlds
        if worlds === nothing
            w = Base.get_world_counter()
            worlds = (; min_world = w, max_world = w)
        end
        return binding_constant(globalref(ir, o), worlds)
    elseif isvalue(o)
        return known_constant(ir, value(o))
    end
    return nothing
end
known_constant(ir::IR, v::Value) = const_of(lattice(ir, v))

"""
    callee(ir, op) -> Union{Some, Nothing}

The function a `julia.call` or `julia.invoke` calls, if it is known (see
[`known_constant`](@ref)).
"""
function callee(ir::IR, op::Op)
    k = kind(ir, op)
    k == K_JL_CALL || k == K_JL_INVOKE || k == K_JL_INVOKE_MODIFY || return nothing
    ops = operands(ir, op)
    isempty(ops) && return nothing
    return known_constant(ir, ops[1])
end

"""
    source_location(ir, op) -> Vector{LineNumberNode}

Where `op` comes from, innermost first: one entry per inlined frame.
"""
function source_location(ir::IR, op::Op)
    info = julia_info(ir)
    loc = location(ir, op)
    @static if VERSION >= v"1.12-"
        loc == NO_LOC && return LineNumberNode[]
        # `buildLineInfoNode` reads a statement's location from a stream; give it one
        # that holds just this location
        di = info.debuginfo
        tmp = CC.DebugInfoStream(Int32[loc...])
        tmp.def = di.def
        tmp.linetable = di.linetable
        tmp.edges = di.edges
        tmp.firstline = di.firstline
        stack = Base.IRShow.buildLineInfoNode(tmp, nothing, 1)
        return [LineNumberNode(Int(n.line), n.file) for n in stack]
    else
        loc[1] == 0 && return LineNumberNode[]
        out = LineNumberNode[]
        lt = info.debuginfo
        i = Int(loc[1])
        while i != 0
            n = lt[i]
            push!(out, LineNumberNode(Int(n.line), n.file))
            i = Int(n.inlined_at)
        end
        return out
    end
end
