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
arguments, for explicit terminators. `regions` is the number of regions it owns (an `Int`)
and `region_args` the argument types of each. `flags` are Julia's statement flags, a
`UInt32` or an `Int`.

A builder constructs rather than edits: it checks the kind's schema and that the values
it is given exist, and leaves where the edges go, and how many arguments they carry, to
[`verify`](@ref) (a lift builds them before their targets are complete); the editing
primitives ([`insert!`](@ref), [`redirect!`](@ref), ...) check those when they write
an edge. Those primitives find the edges to a target inside the operation it belongs
to: before a signature edit, a replacement or an erase touches a target, the edges a
builder made to it must be inside that operation and carry as many arguments as it
has slots.
"""
function add!(b::Builder, k::Kind, @nospecialize(operands...);
              types = (), attributes::NamedTuple = (;), edges = (), regions::Int = 0,
              region_args = (), loc::Loc = b.loc, flags = nothing)
    # the builder may hold regions that are not complete yet, so it does not check
    # visibility; `verify` does once the IR is built
    op = create!(b.ir, b.pos, k, anyvec(operands), anyvec(types), edgevec(k, edges),
                 attributes, regions, regionargvec(region_args), loc, flagword(flags),
                 false)
    return advance!(b, op)
end

# `add!` with its arguments collected already (see `anyvec`), for the importer and the
# lifts, which create many operations of many shapes: nothing is splatted or collected
# again.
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

The only result of `op`.
"""
result(ir::IR, op::Op) = only(results(ir, op))

"""
    region_builders(b, op) -> Vector{Builder}

A builder at the end of each region of `op`, with `b`'s default location.
"""
region_builders(b::Builder, op::Op) =
    [Builder(b.ir, at_end(r); loc = b.loc) for r in regions(b.ir, op)]

"""
    build!(fill, b, kind, operands...; kwargs...) -> Op

Insert an operation that owns regions, as [`add!`](@ref) does, and call `fill(op)` to
fill its regions (through [`region_builders`](@ref)); the do-block helpers
([`if!`](@ref), [`loop!`](@ref), ...) are built on it. When `fill` returns, each region
must end in a terminator. If `fill` throws, or a region does not, the error propagates and
what was built stays where it is. Building is not editing: neither the builder nor
`build!` verifies, so verify what you built (see [`verify`](@ref)).
"""
function build!(fill, b::Builder, k::Kind, @nospecialize(operands...); kwargs...)
    check_placement(b.ir, k, b.pos)
    op = add!(b, k, operands...; kwargs...)
    fill(op)
    return check_sealed(b.ir, op)
end

# Whether each region of `op` ends in a terminator; the helpers that take a do-block
# check this so that a forgotten terminator shows up where the region was built.
function check_sealed(ir::IR, op::Op)
    for r in regions(ir, op)
        terminator(ir, r) === nothing &&
            throw(ArgumentError("region $r of $(ir.op_kind[op.id]) $op has no terminator"))
    end
    return op
end
