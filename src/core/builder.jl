# Create an operation and its region arguments first. A builder in each empty region then
# fills in its body.

"""
    Builder(ir, pos=at_end(ROOT))
    Builder(ir, r::Region)

Insert operations into `ir` at `pos`, or at the end of region `r`. Successive insertions
appear in call order. Operations have no source location by default. A lift can copy a
location with the `loc` keyword.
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

Insert an operation with result types `types`. For an explicit terminator, `edges` pairs
each target with its arguments. Set `regions` to the number of regions the operation owns
and `region_args` to the argument types for each region. Pass Julia statement flags as a
`UInt32` or an `Int`.

The builder checks the kind's schema and that operand values exist. It can build edges
before their targets are complete, so [`verify`](@ref) checks targets and argument counts
later. Editing primitives such as [`insert!`](@ref) and [`redirect!`](@ref) check these
when writing an edge.

Before you change a signature, replace an operation or erase one, make sure each edge to
the affected target lies inside the operation that owns it and supplies one argument per
slot. The editing primitives rely on both properties to find and update these edges.
"""
function add!(b::Builder, k::Kind, @nospecialize(operands...);
              types = (), attributes::NamedTuple = (;), edges = (), regions::Int = 0,
              region_args = (), loc::Loc = b.loc, flags = nothing)
    op = create!(b.ir, b.pos, k, anyvec(operands), anyvec(types), edgevec(k, edges),
                 attributes, regions, regionargvec(region_args), loc, flagword(flags),
                 false)
    return advance!(b, op)
end

# The importer and lifts already have vectors of operands. Avoid splatting and collecting
# them again.
function emit!(b::Builder, k::Kind, operands::Vector{Any} = NO_ANYS,
               types::Vector{Any} = NO_ANYS;
               edges::Vector{EdgeSpec} = NO_EDGES, attributes::NamedTuple = (;),
               regions::Int = 0, region_args::Vector{Vector{Any}} = NO_REGION_ARGS,
               loc::Loc = b.loc, flags::Union{Nothing, UInt32} = nothing)
    op = create!(b.ir, b.pos, k, operands, types, edges, attributes, regions, region_args,
                 loc, flags, false)
    return advance!(b, op)
end

"""
    value!(b, kind, operands...; type=Any, kwargs...) -> Value

Insert an operation with one result and return the result.
"""
value!(b::Builder, k::Kind, @nospecialize(operands...); type = Any, kwargs...) =
    only(results(b.ir, add!(b, k, operands...; types = (type,), kwargs...)))

"""
    result(ir, op) -> Value

Return the only result of `op`. If it has zero or multiple results, throw an
`ArgumentError` naming the operation and its kind. Use [`results`](@ref) for any number of
results.
"""
function result(ir::IR, op::Op)
    rs = results(ir, op)
    length(rs) == 1 ||
        throw(ArgumentError("$op ($(kind(ir, op))) has $(length(rs)) results, not one"))
    return @inbounds rs[1]
end

"""
    region_builders(b, op) -> Vector{Builder}

Return one builder per region of `op`, positioned at its end and using the default
location of `b`.
"""
region_builders(b::Builder, op::Op) =
    [Builder(b.ir, at_end(r); loc = b.loc) for r in regions(b.ir, op)]

"""
    build!(fill, b, kind, operands...; kwargs...) -> Op

Insert an operation with [`add!`](@ref) and call `fill(op)` to populate its regions using
[`region_builders`](@ref). The do-block helpers [`if!`](@ref) and [`loop!`](@ref) use this
interface.

Every region must end in a terminator when `fill` returns. If `fill` throws or a
terminator is missing, the error propagates and the partially built IR remains. Call
[`verify`](@ref) after construction to check the full IR.
"""
function build!(fill, b::Builder, k::Kind, @nospecialize(operands...); kwargs...)
    check_placement(b.ir, k, b.pos)
    op = add!(b, k, operands...; kwargs...)
    fill(op)
    return check_sealed(b.ir, op)
end

# Report a missing terminator at the call site that built the region.
function check_sealed(ir::IR, op::Op)
    for r in regions(ir, op)
        terminator(ir, r) === nothing &&
            throw(ArgumentError("region $r of $(ir.op_kind[op.id]) $op has no terminator"))
    end
    return op
end
