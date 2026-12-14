# Test fixtures build control flow directly, without importing Julia IR.

module TestSupport

using RegionIR
using RegionIR: IR, Op, Region, Value, Target, Builder, Literal, build!, region_builders,
                value!, add!, entry, completion, regions, arguments, results, erase!,
                encloses, first_op, next_op, entry_region, completed_op, iscompletion,
                isentry, edges, target, ownsregions, isterminator, type, K_BLOCK, K_CFG,
                K_BR, K_CONDBR, K_TRY, K_CELL, K_CELL_SET, K_CELL_GET, K_SCF_FOR,
                K_SCF_WHILE, Cell, EdgeSpec, anyvec, checkop, isloop,
                isexplicit, reentry_regions, entry_successors, check_loop,
                reverse_postorder, immediate_dominators, predecessors, dominates

include("testdialect.jl")

export K_TEST_ADD, K_TEST_MUL, K_TEST_LT, K_TEST_EQ, K_TEST_OPAQUE, K_TEST_EFFECT,
       K_TEST_PAIR, K_TEST_SCALE, K_TEST_REF,
       block!, cfg!, br!, condbr!, try!, cell!, cell_set!, cell_get!,
       remove_carry!, remove_payload!, natural_loop

# The multiplexer needs a comparison even when the fixture has no layer.
RegionIR.discriminator_test!(::Nothing, b::Builder, d::Value, k::Int) =
    value!(b, K_TEST_EQ, d, Literal(k); type = Bool)

"""
    block!(f, b; types=()) -> Op

Insert a labelled block and call `f(body, op)` to fill it. A final `yield` or a
nested `break` to the block supplies its results.
"""
block!(f, b::Builder; types = ()) =
    build!(op -> f(only(region_builders(b, op)), op), b, K_BLOCK; types, regions = 1)

"""
    cfg!(f, b, block_args, init...; types=()) -> Op

Each entry in `block_args` gives the argument types of one block. The first
block receives `init`. Call `f(builders, op)` with one builder per block.
"""
function cfg!(f, b::Builder, block_args, @nospecialize(init...); types = ())
    isempty(block_args) && throw(ArgumentError("a cfg needs at least one block"))
    return build!(op -> f(region_builders(b, op), op), b, K_CFG, init...; types,
                  regions = length(block_args), region_args = block_args)
end

"""Insert `br` to the entry of block `r`."""
br!(b::Builder, r::Region, @nospecialize(args...)) =
    add!(b, K_BR; edges = EdgeSpec[(entry(r), anyvec(args))])
"""Insert `condbr cond`, to `then_r` with `then_args` or to `else_r` with `else_args`."""
condbr!(b::Builder, cond, (then_r, then_args)::Pair, (else_r, else_args)::Pair) =
    add!(b, K_CONDBR, cond; edges = ((entry(then_r), then_args), (entry(else_r), else_args)))

"""
    try!(f, b, scope...; types=(), handler=true) -> Op

Insert a `try` with an optional scope. Call `f(body, handler, op)` with the
region builders and the operation to target with `break`. With `handler=false`,
the second argument is `nothing`.
"""
function try!(f, b::Builder, scope...; types = (), handler::Bool = true)
    length(scope) <= 1 || throw(ArgumentError("a try takes at most one scope operand"))
    return build!(b, K_TRY, scope...; types, regions = handler ? 2 : 1) do op
        bs = region_builders(b, op)
        f(bs[1], handler ? bs[2] : nothing, op)
    end
end

"""Allocate a cell and return its `Cell{T}` handle."""
cell!(b::Builder, @nospecialize(T)) = value!(b, K_CELL; type = Cell{T})
"""Store a value in `c` or clear the cell if the value is omitted."""
cell_set!(b::Builder, c, value...) = add!(b, K_CELL_SET, c, value...)
"""Read `c` using its declared content type."""
cell_get!(b::Builder, c::Value) = value!(b, K_CELL_GET, c; type = RegionIR.cell_type_content(type(b.ir, c)))

"""
    remove_carry!(ir, fo, k)

Remove carry `k` and its incoming operands. The induction variable occupies the
first slot, so result `k` corresponds to body argument `k + 1`.
"""
function remove_carry!(ir::IR, fo::Op, k::Integer)
    check_loop(ir, fo, K_SCF_FOR)
    body = RegionIR.region(ir, fo, :body)
    1 <= k < length(arguments(ir, body)) || throw(BoundsError(results(ir, fo), k))
    erase!(ir, Op[]; inputs = (arguments(ir, body)[k + 1], results(ir, fo)[k]))
end

"""
    remove_payload!(ir, wh, k)

Remove payload slot `k` from the condition, the `after` arguments and the loop results.
"""
function remove_payload!(ir::IR, wh::Op, k::Integer)
    check_loop(ir, wh, K_SCF_WHILE)
    after_r = RegionIR.region(ir, wh, :after)
    1 <= k <= length(results(ir, wh)) || throw(BoundsError(results(ir, wh), k))
    erase!(ir, Op[]; inputs = (arguments(ir, after_r)[k], results(ir, wh)[k]))
end

"""
    natural_loop(ir, loop::Op) -> Set{Op}

Return the operations that can repeat in `loop`. A loop region may also contain
code that runs only on exit.

For each reachable backedge, include its header and all operations on paths from
the header to the latch. A `core.loop` repeats through `continue`. An `scf` loop
can repeat through an owner-directed edge. Include nested owners on these paths.
Return an empty set if no latch is reachable.
"""
function natural_loop(ir::IR, loop::Op)
    checkop(ir, loop)
    isloop(ir, loop) || throw(ArgumentError("$loop ($(ir.op_kind[loop.id])) is not a loop"))
    own = regions(ir, loop)
    heads = reentry_regions(ir, loop)
    inside(op::Op) = (r = ir.op_parent[op.id]; any(o -> encloses(ir, o, r), own))
    # Completion resumes after the owner. Function exit has no successor.
    start_of(t::Target) = isentry(t) ? first_op(ir, entry_region(t)) :
                          iscompletion(t) ? next_op(ir, completed_op(t)) : nothing

    # Traverse reachable operations and collect candidate backedges. These can be
    # explicit continues or edges that the owner assigns to a terminator.
    preds = Dict{Op, Vector{Op}}()
    seen = Set{Op}()
    work = Op[]
    entries = Tuple{Op, Region}[]
    function reach(from::Union{Op, Nothing}, to::Union{Op, Nothing})
        (to === nothing || !inside(to)) && return
        from === nothing || push!(get!(Vector{Op}, preds, to), from)
        to in seen || (push!(seen, to); push!(work, to))
    end
    starts = Op[]
    for t in entry_successors(ir, loop)
        isentry(t) || continue
        o = start_of(t)
        o === nothing || push!(starts, o)
        reach(nothing, o)
    end
    while !isempty(work)
        op = pop!(work)
        k = ir.op_kind[op.id]
        if isterminator(k)
            for e in edges(ir, op)
                t = target(ir, e)
                if isentry(t) && entry_region(t) in own &&
                   (entry_region(t) in heads || !isexplicit(ir, op))
                    push!(entries, (op, entry_region(t)))
                end
                reach(op, start_of(t))
            end
        elseif ownsregions(k)
            for t in entry_successors(ir, op)
                reach(op, start_of(t))
            end
        else
            reach(op, next_op(ir, op))
        end
    end

    # A backedge targets a header that dominates its source. Since control enters
    # each region at its first operation, compute dominance on the smaller graph
    # of regions. Node m + 1 represents entry from outside the loop.
    m = length(own)
    number = Dict(r => k for (k, r) in enumerate(own))
    function region_of(op::Op)
        r = ir.op_parent[op.id]
        while !haskey(number, r)
            r = ir.op_parent[ir.reg_owner[r.id].id]
        end
        return number[r]
    end
    rsuccs = [Int[] for _ in 1:m+1]
    foreach(o -> push!(rsuccs[m+1], region_of(o)), starts)
    foreach(((op, r),) -> push!(rsuccs[region_of(op)], number[r]), entries)
    order, rank = reverse_postorder(rsuccs, m + 1)
    idom = immediate_dominators(predecessors(rsuccs), order, rank)
    latches = Dict{Op, Vector{Op}}()       # per header
    for (op, r) in entries
        h = first_op(ir, r)
        h !== nothing && dominates(idom, number[r], region_of(op)) &&
            push!(get!(Vector{Op}, latches, h), op)
    end

    # Walk back from each latch, stopping at its header.
    result = Set{Op}()
    for (h, ls) in latches
        inloop = Set{Op}([h; ls])
        stack = filter(!=(h), ls)
        while !isempty(stack)
            for p in get(preds, pop!(stack), Op[])
                p in inloop || (push!(inloop, p); push!(stack, p))
            end
        end
        union!(result, inloop)
    end
    return result
end

end # module

using .TestSupport
