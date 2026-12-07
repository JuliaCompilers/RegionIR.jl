# The `core` dialect: structured control flow, the unstructured `cfg` escape hatch, and
# the exits. Exit kinds are sealed here: no other dialect can add a way to leave a region.

push!(BUILTIN_DIALECTS, :core)

## region owners

# `if %c`: dispatches into one of its two arms; an arm that yields completes the `if`.
const IF_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(r) for r in regions(ir, op)],
    region_successors = (ir, op, r) -> [completion(op)])

# `loop %init...`: enters its body with the initial values as the body's arguments;
# `continue` runs the body again, `break` completes the loop. The body cannot yield.
const LOOP_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    reentry = (ir, op) -> [only(regions(ir, op))],
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o),
    shrink_entry = (ir, op, t, k) -> deleteat!(collect(operands(ir, op)), k))

# `block`: a label. Entering runs its body once; a `yield` from the body or a `break`
# from anywhere inside completes it.
const BLOCK_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
    region_successors = (ir, op, r) -> [completion(op)])

# `cfg %init...`: an unstructured island. Its regions are basic blocks; the first is
# entered with the island's operands as its arguments, the others are reached by
# branches between them. A block that yields completes the island.
const CFG_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(first(regions(ir, op)))],
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    region_successors = (ir, op, r) -> [completion(op)],
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o),
    shrink_entry = (ir, op, t, k) -> deleteat!(collect(operands(ir, op)), k))

const K_IF = register_kind!(:core, :if; operands = [:cond], results = -1, regions = 2,
                            owner = IF_OWNER)
const K_LOOP = register_kind!(:core, :loop; operands = [Symbol("init...")], results = -1,
                              regions = 1, owner = LOOP_OWNER)
const K_BLOCK = register_kind!(:core, :block; results = -1, regions = 1,
                               owner = BLOCK_OWNER)
const K_CFG = register_kind!(:core, :cfg; operands = [Symbol("init...")], results = -1,
                             regions = -1, owner = CFG_OWNER)

const K_YIELD = register_kind!(:core, :yield; operands = [Symbol("values...")],
                               terminator = OWNER_DIRECTED, forwarded = 1)
const K_BR = register_kind!(:core, :br; terminator = EXPLICIT, edges = [EDGE_BLOCK])
const K_CONDBR = register_kind!(:core, :condbr; operands = [:cond], terminator = EXPLICIT,
                                edges = [EDGE_BLOCK, EDGE_BLOCK])
const K_CONTINUE = register_kind!(:core, :continue; terminator = EXPLICIT,
                                  edges = [EDGE_REENTRY])
const K_BREAK = register_kind!(:core, :break; terminator = EXPLICIT,
                               edges = [EDGE_COMPLETION])
const K_RETURN = register_kind!(:core, :return; operands = [:value], terminator = EXPLICIT,
                                edges = [EDGE_EXIT])
const K_UNREACHABLE = register_kind!(:core, :unreachable; terminator = EXPLICIT)


## builder helpers

"""
    if!(f, b, cond; types=()) -> Op

Insert `if cond` with result types `types`; `f(then, else, op)` fills the arms through
the two builders it is given (`op` is the `if`, for a `break` to it).
"""
if!(f, b::Builder, cond; types = ()) =
    build!(op -> f(region_builders(b, op)..., op), b, K_IF, cond; types, regions = 2)

"""
    loop!(f, b, init...; types=(), carry_types=types of init) -> Op

Insert a loop whose body starts with one argument per initial value; `f(body, args, op)`
fills the body (`op` is the loop, for `continue` and `break`). `types` are the result types, which `break`s supply.
"""
function loop!(f, b::Builder, @nospecialize(init...); types = (), carry_types = nothing)
    carry_types = carry_types === nothing ?
                  Any[operand_type(b.ir, x) for x in anyvec(init)] : anyvec(carry_types)
    return build!(b, K_LOOP, init...; types, regions = 1, region_args = (carry_types,)) do op
        body = only(regions(b.ir, op))
        f(only(region_builders(b, op)), collect(arguments(b.ir, body)), op)
    end
end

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

operand_type(ir::IR, v::Value) = type(ir, v)
operand_type(ir::IR, l::Literal) = Core.Typeof(l.value)
operand_type(ir::IR, @nospecialize(x)) = Any

"""Insert `yield values...`."""
yield!(b::Builder, @nospecialize(values...)) = add!(b, K_YIELD, values...)
"""Insert `br` to the entry of block `r`."""
br!(b::Builder, r::Region, @nospecialize(args...)) =
    add!(b, K_BR; edges = EdgeSpec[(entry(r), anyvec(args))])
"""Insert `condbr cond`, to `then_r` with `then_args` or to `else_r` with `else_args`."""
condbr!(b::Builder, cond, (then_r, then_args)::Pair, (else_r, else_args)::Pair) =
    add!(b, K_CONDBR, cond; edges = ((entry(then_r), then_args), (entry(else_r), else_args)))
"""Insert `continue` to loop `loop` (or to the entry of region `loop`), with `args`."""
continue!(b::Builder, loop::Op, @nospecialize(args...)) =
    continue!(b, only(reentry_regions(b.ir, loop)), args...)
continue!(b::Builder, r::Region, @nospecialize(args...)) =
    add!(b, K_CONTINUE; edges = EdgeSpec[(entry(r), anyvec(args))])
"""Insert `break` to the completion of `op`, with `values`."""
break!(b::Builder, op::Op, @nospecialize(values...)) =
    add!(b, K_BREAK; edges = EdgeSpec[(completion(op), anyvec(values))])
"""Insert `return value`."""
return!(b::Builder, value) = add!(b, K_RETURN, value; edges = ((function_exit, ()),))
"""Insert `unreachable`."""
unreachable!(b::Builder) = add!(b, K_UNREACHABLE)
