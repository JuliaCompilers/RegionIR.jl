# Construction. A builder inserts operations at a position and moves past each one, so
# consecutive calls produce operations in order. Operations that own regions create them
# empty, with their arguments, before anything is put in them; a builder positioned in
# such a region fills it.

"""
    Builder(ir, pos=at_end(ROOT); loc=NO_LOC)

Insert operations into `ir` at `pos`, in order. `loc` is the default source location.
"""
mutable struct Builder
    ir::IR
    pos::Position
    loc::Loc
end
Builder(ir::IR, pos::Position = at_end(ROOT); loc::Loc = NO_LOC) = Builder(ir, pos, loc)
Builder(ir::IR, r::Region; kwargs...) = Builder(ir, at_end(r); kwargs...)

function advance!(b::Builder, op::Op)
    if b.pos.tag == POS_AFTER || b.pos.tag == POS_START
        b.pos = after(op)
    end
    return op
end

"""
    add!(b, kind, operands...; types=(), attributes=(;), edges=(), regions=0,
         region_args=(), loc=b.loc, flags=nothing) -> Op

Insert an operation. `types` gives its result types. `edges` pairs each target with its
arguments, for explicit terminators. `regions` is the number of regions it owns and
`region_args` the argument types of each.
"""
function add!(b::Builder, k::Kind, operands...;
              types = (), attributes::NamedTuple = (;), edges = (), regions::Integer = 0,
              region_args = (), loc::Loc = b.loc, flags = nothing)
    ir = b.ir
    resolve(ir, b.pos)          # throws before anything is created if `pos` is stale
    length(region_args) in (0, regions) ||
        throw(ArgumentError("$k: `region_args` must list the arguments of every region"))
    rargs = Vector{Any}[collect(Any, Ts) for Ts in region_args]
    op = new_op!(ir, k, collect(Any, operands), collect(Any, edges), collect(Any, types);
                 attributes, regions, loc, flags)
    # `regions` is the keyword here, hence the qualified call
    if !isempty(rargs)
        for (r, Ts) in zip(RegionIR.regions(ir, op), rargs)
            for T in Ts
                add_region_arg!(ir, r, T)
            end
        end
    end
    link!(ir, op, b.pos)
    return advance!(b, op)
end

"""
    value!(b, kind, operands...; type=Any, kwargs...) -> Value

Insert an operation with one result and return the result.
"""
value!(b::Builder, k::Kind, operands...; type = Any, kwargs...) =
    only(results(b.ir, add!(b, k, operands...; types = (type,), kwargs...)))

"""The only result of `op`."""
result(ir::IR, op::Op) = only(results(ir, op))

"""
    region_builders(b, op) -> Vector{Builder}

A builder at the end of each region of `op`, with `b`'s default location.
"""
region_builders(b::Builder, op::Op) =
    [Builder(b.ir, at_end(r); loc = b.loc) for r in regions(b.ir, op)]

# Whether each region of `op` ends in a terminator; the helpers that take a do-block
# check this so that a forgotten terminator shows up where the region was built.
function check_sealed(ir::IR, op::Op)
    for r in regions(ir, op)
        terminator(ir, r) === nothing &&
            throw(ArgumentError("region $r of $(ir.op_kind[op.id]) $op has no terminator"))
    end
    return op
end
