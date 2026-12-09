# What only the tests use to build and inspect IR: the `test` dialect, builders for the
# kinds a lift or import makes itself, the coupled removal of an `scf` loop's slots by
# position, and the natural loop of a structured loop. The lifts' multiplexer gets its
# discriminator test for IR without a layer (the fixtures') from here.

module TestSupport

using RegionIR
using RegionIR: IR, Op, Region, Value, Target, Builder, Literal, build!, region_builders,
                value!, add!, entry, completion, regions, arguments, results, erase!,
                encloses, first_op, next_op, entry_region, completed_op, iscompletion,
                isentry, edges, target, ownsregions, isterminator, type, K_BLOCK, K_CFG,
                K_BR, K_CONDBR, K_TRY, K_CELL, K_CELL_SET, K_CELL_GET, K_SCF_FOR,
                K_SCF_WHILE, Cell, cell_content, EdgeSpec, anyvec, checkop, isloop,
                isexplicit, reentry_regions, entry_successors, check_loop,
                reverse_postorder, immediate_dominators, predecessors, dominates

include("testdialect.jl")

export K_TEST_ADD, K_TEST_MUL, K_TEST_LT, K_TEST_EQ, K_TEST_OPAQUE, K_TEST_EFFECT,
       K_TEST_PAIR, K_TEST_SCALE, K_TEST_REF,
       block!, cfg!, br!, condbr!, try!, cell!, cell_set!, cell_get!,
       remove_carry!, remove_payload!, natural_loop

# The fixtures' IR has no layer: its discriminator is a `test.eq`.
RegionIR.discriminator_test!(::Nothing, b::Builder, d::Value, k::Int) =
    value!(b, K_TEST_EQ, d, Literal(k); type = Bool)

"""
    block!(f, b; types=()) -> Op

Insert a labelled block; `f(body, op)` fills it. A `yield` from the body or a `break` to the
block from anywhere inside completes it with `types`.
"""
block!(f, b::Builder; types = ()) =
    build!(op -> f(only(region_builders(b, op)), op), b, K_BLOCK; types, regions = 1)

"""
    cfg!(f, b, block_args, init...; types=()) -> Op

Insert a `cfg` island with one block per entry of `block_args`, which lists each block's
argument types; the first block is entered with `init`. `f(builders, op)` fills the
blocks, given a vector with one builder per block.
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

Insert a `try` with result types `types` and, if given, one scope operand;
`f(body, handler, op)` fills the protected body and the handler through the builders it
is given (`handler` is `nothing` without one; `op` is the try, for a `break` to it).
"""
function try!(f, b::Builder, scope...; types = (), handler::Bool = true)
    length(scope) <= 1 || throw(ArgumentError("a try takes at most one scope operand"))
    return build!(b, K_TRY, scope...; types, regions = handler ? 2 : 1) do op
        bs = region_builders(b, op)
        f(bs[1], handler ? bs[2] : nothing, op)
    end
end

"""Insert `cell` for values of type `T`; returns its handle, of type `Cell{T}`."""
cell!(b::Builder, @nospecialize(T)) = value!(b, K_CELL; type = Cell{T})
"""Insert `cell_set c, value...`: store `value`, or with none make the cell unassigned."""
cell_set!(b::Builder, c, value...) = add!(b, K_CELL_SET, c, value...)
"""Insert `cell_get c`; returns the value read, of the cell's content type."""
cell_get!(b::Builder, c::Value) = value!(b, K_CELL_GET, c; type = cell_content(type(b.ir, c)))

"""
    remove_carry!(ir, fo, k)

Remove carry `k` of `scf.for` `fo` (its body argument `k + 1`, the induction variable
being the first, and its result `k`), with the operands that feed it, as
`erase!(ir, Op[]; inputs)` does.
"""
function remove_carry!(ir::IR, fo::Op, k::Integer)
    check_loop(ir, fo, K_SCF_FOR)
    body = RegionIR.region(ir, fo, :body)
    1 <= k < length(arguments(ir, body)) || throw(BoundsError(results(ir, fo), k))
    erase!(ir, Op[]; inputs = (arguments(ir, body)[k + 1], results(ir, fo)[k]))
end

"""
    remove_payload!(ir, wh, k)

Remove slot `k` of what the `scf.condition` of `scf.while` `wh` passes on: the after
region's argument `k`, the loop's result `k` and the condition's operand for it.
"""
function remove_payload!(ir::IR, wh::Op, k::Integer)
    check_loop(ir, wh, K_SCF_WHILE)
    after_r = RegionIR.region(ir, wh, :after)
    1 <= k <= length(results(ir, wh)) || throw(BoundsError(results(ir, wh), k))
    erase!(ir, Op[]; inputs = (arguments(ir, after_r)[k], results(ir, wh)[k]))
end

"""
    natural_loop(ir, loop::Op) -> Set{Op}

The operations of `loop`'s natural loop, those that run repeatedly. A latch is a transfer
back to the entry of one of its regions whose first operation, the latch's header,
dominates it. For a `loop`, a latch is a `continue`; for a loop whose regions hand
control back to themselves through their owner, such as `scf.for` and `scf.while`, it is
a `yield` or `scf.condition`. The natural loop holds, for each latch that control
reaches from the loop's entry, its header and the operations inside the loop's regions
from which the latch is reachable without leaving them or passing through the header,
the latch included. An operation that owns regions is in it if a path through its
regions is. Control follows the operations of a region in order, each region owner's
entry successors, and terminator edges, where completing an operation resumes after it.
An operation that neither names regions for `continue` nor hands control from its
regions back around to one of them is not a loop; a loop none of whose latches control
reaches has an empty natural loop.
"""
function natural_loop(ir::IR, loop::Op)
    checkop(ir, loop)
    isloop(ir, loop) || throw(ArgumentError("$loop ($(ir.op_kind[loop.id])) is not a loop"))
    own = regions(ir, loop)
    heads = reentry_regions(ir, loop)
    inside(op::Op) = (r = ir.op_parent[op.id]; any(o -> encloses(ir, o, r), own))
    # where control goes on to; `nothing` when it leaves the function
    start_of(t::Target) = isentry(t) ? first_op(ir, entry_region(t)) :
                          iscompletion(t) ? next_op(ir, completed_op(t)) : nothing

    # forward from the entry, recording the edges between operations inside the loop and
    # the transfers that may go back into one of its regions: a `continue` to one it names
    # for re-entry, or a terminator that hands control back to its owner (`yield`), which
    # sends it to the entry of one of its regions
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

    # the latches: those transfers into the entry of a region whose first operation, the
    # latch's header, dominates them (from the loop's entry): they close a cycle. Control
    # enters the loop's regions only at their entries, so that is dominance in the graph
    # of the regions, with the transfers found as its edges and node `m + 1` the entry.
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

    # for each header, backward from its latches to it, along those edges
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
