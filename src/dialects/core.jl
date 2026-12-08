# The `core` dialect: structured control flow, the unstructured `cfg` escape hatch, and
# the exits. Exit kinds are sealed here: no other dialect can add a way to leave a region.

push!(BUILTIN_DIALECTS, :core)

## region owners

# `if %c`: dispatches into one of its two arms; an arm that yields completes the `if`.
const IF_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(region(ir, op, :then)), entry(region(ir, op, :else))),
    region_successors = (ir, op, r) -> (completion(op),))

# `loop %init...`: enters its body with the initial values as the body's arguments;
# `continue` runs the body again, `break` completes the loop. The body cannot yield.
const LOOP_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    reentry = (ir, op) -> (only(regions(ir, op)),),
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o))

# `block`: a label. Entering runs its body once; a `yield` from the body or a `break`
# from anywhere inside completes it.
const BLOCK_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
    region_successors = (ir, op, r) -> (completion(op),))

# `cfg %init...`: an unstructured island. Its regions are basic blocks; the first is
# entered with the island's operands as its arguments, the others are reached by
# branches between them. A block that yields completes the island.
const CFG_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(first(regions(ir, op))),),
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    region_successors = (ir, op, r) -> (completion(op),),
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o))

# `try %scope...`: runs its protected body, and if an operation in it throws, its handler
# (the second region, absent for a try that only sets a scope). Exception transfer is
# implicit: no edge goes from a throwing operation to the handler, so the handler counts
# as reachable when the try is entered. Either region completes the try by `yield`, and
# a `break` to the try from anywhere inside it does too. Every transfer that leaves the
# body, to the try's completion or further out, first runs the try's leave action (its
# handler and scope are removed); the handler runs with them removed already. `scope`
# is an operand the layer interprets (Julia: the dynamic scope a `ScopedValue` reads);
# none means the try leaves the scope as it is.
const TRY_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (rs = regions(ir, op); ntuple(i -> entry(rs[i]), length(rs))),
    region_successors = (ir, op, r) -> (completion(op),))

function check_try(ir::IR, op::Op)
    problems = String[]
    rs = regions(ir, op)
    1 <= length(rs) <= 2 || push!(problems, "a try has a body and at most one handler, not $(length(rs)) regions")
    for r in rs
        isempty(arguments(ir, r)) || push!(problems, "region $r of a try has arguments")
    end
    os = operands(ir, op)
    length(os) <= 1 || push!(problems, "a try has at most one scope operand, not $(length(os))")
    any(o -> o isa Absent, os) && push!(problems, "the scope operand is absent")
    return problems
end

"""
    Cell{T}

The type of a cell's handle (see `core.cell`): storage for one value of type `T`, or
none. Only `cell_set` and `cell_get` take a handle.
"""
struct Cell{T} end

"""The type `T` of what the cell whose handle has type `C` holds."""
cell_content(@nospecialize(C)) = C isa DataType && C <: Cell && !isempty(C.parameters) ?
                                 C.parameters[1] : Any

# Cells carry values into a handler, which no transfer can do (PLAN §3.9): `%c = cell`
# declares one, unassigned, each time it runs; `cell_set %c, %v` stores `%v` and
# `cell_set %c` makes it unassigned again; `cell_get %c` reads what it holds, an
# undefined value (as an absent input) if it is unassigned. Their order matters and
# nothing about them may be assumed: their default flags claim nothing.
# (a kind check reads its operands' types, not the operations defining them: that the
# cell operand is a `cell`'s result is the verifier's to check, with its uses)
is_cell(ir::IR, @nospecialize(o)) = o isa Value && (C = type(ir, o); C isa DataType && C <: Cell)

function check_cell(ir::IR, op::Op)
    C = type(ir, only(results(ir, op)))
    C isa DataType && C <: Cell && !isempty(C.parameters) && C.parameters[1] isa Type ||
        return ["the handle's type $C is not a `Cell{T}`"]
    return String[]
end

# A read gives a value of the cell's content type (or narrower); what a write stores is
# not checked against it (Julia stores values in a phic's storage that it never reads,
# of types the phic's does not admit).
function check_cell_access(ir::IR, op::Op)
    os = operands(ir, op)
    isempty(os) && return ["no cell operand"]
    problems = String[]
    is_cell(ir, os[1]) || return ["the first operand is not of a `Cell` type"]
    if ir.op_kind[op.id] == K_CELL_GET
        T = cell_content(type(ir, os[1]))
        R = type(ir, only(results(ir, op)))
        R isa Type && T isa Type && R <: T ||
            push!(problems, "a cell_get of a `Cell{$T}` gives a `$R`")
    end
    if ir.op_kind[op.id] == K_CELL_SET
        length(os) <= 2 || push!(problems, "a cell_set stores at most one value")
        length(os) == 2 && os[2] isa Absent &&
            push!(problems, "a cell_set stores an absent value; leave it out to unassign")
    end
    return problems
end

# The summary of an operation whose own action is a transfer of control (an owner
# entering its regions, a terminator), removable or not: its regions answer for the rest.
# A terminator whose action is only the transfer claims removability, which `removable`
# never gives a terminator alone but asks of those inside an owner it would erase.
const STRUCTURAL = (; removable = false, speculatable = false, repeatable = false,
                    memory = :none)
const STRUCTURAL_REMOVABLE = (; STRUCTURAL..., removable = true)

const K_TRY = register_kind!(:core, :try; operands = [Symbol("scope...")], results = -1,
                             regions = -1, owner = TRY_OWNER, check = check_try,
                             summary = STRUCTURAL_REMOVABLE)
const K_CELL = register_kind!(:core, :cell; results = 1, check = check_cell)
const K_CELL_SET = register_kind!(:core, :cell_set; operands = [:cell, Symbol("value...")],
                                  check = check_cell_access)
const K_CELL_GET = register_kind!(:core, :cell_get; operands = [:cell], results = 1,
                                  check = check_cell_access)

# (an `if` never throws: that its condition is a truth value is the layer's rule, and the
# Julia importer checks a condition that might not be a `Bool` before the branch)
const K_IF = register_kind!(:core, :if; operands = [:cond], results = -1,
                            regions = [:then, :else],
                            owner = IF_OWNER, summary = STRUCTURAL_REMOVABLE)
const K_LOOP = register_kind!(:core, :loop; operands = [Symbol("init...")], results = -1,
                              regions = 1, owner = LOOP_OWNER, summary = STRUCTURAL)
const K_BLOCK = register_kind!(:core, :block; results = -1, regions = 1,
                               owner = BLOCK_OWNER, summary = STRUCTURAL_REMOVABLE)
const K_CFG = register_kind!(:core, :cfg; operands = [Symbol("init...")], results = -1,
                             regions = -1, owner = CFG_OWNER, summary = STRUCTURAL)

const K_YIELD = register_kind!(:core, :yield; operands = [Symbol("values...")],
                               terminator = OWNER_DIRECTED, forwarded = 1,
                               summary = STRUCTURAL_REMOVABLE)
const K_BR = register_kind!(:core, :br; terminator = EXPLICIT, edges = [EDGE_BLOCK],
                           summary = STRUCTURAL_REMOVABLE)
const K_CONDBR = register_kind!(:core, :condbr; operands = [:cond], terminator = EXPLICIT,
                                edges = [EDGE_BLOCK, EDGE_BLOCK],
                                summary = STRUCTURAL_REMOVABLE)
const K_CONTINUE = register_kind!(:core, :continue; terminator = EXPLICIT,
                                  edges = [EDGE_REENTRY], summary = STRUCTURAL_REMOVABLE)
const K_BREAK = register_kind!(:core, :break; terminator = EXPLICIT,
                               edges = [EDGE_COMPLETION], summary = STRUCTURAL_REMOVABLE)
const K_RETURN = register_kind!(:core, :return; operands = [:value], terminator = EXPLICIT,
                                edges = [EDGE_EXIT], summary = STRUCTURAL_REMOVABLE)
const K_UNREACHABLE = register_kind!(:core, :unreachable; terminator = EXPLICIT,
                                     summary = STRUCTURAL)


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
                  Any[init_type(b.ir, x) for x in anyvec(init)] : anyvec(carry_types)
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

init_type(ir::IR, v::Value) = type(ir, v)
init_type(ir::IR, l::Literal) = Core.Typeof(l.value)
init_type(ir::IR, @nospecialize(x)) = Any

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
    left_trys(ir, edge) -> Vector{Op}

The `try`s whose protected body the transfer `edge` leaves, innermost first: lowering
runs their leave actions, in this order, before control reaches the target. A transfer
out of a handler leaves nothing of that try.
"""
function left_trys(ir::IR, e::Edge)
    t = target(ir, e)
    X = isentry(t) ? owner(ir, entry_region(t)) : iscompletion(t) ? completed_op(t) : nothing
    out = Op[]
    r = ir.op_parent[e.op.id]
    while true
        o = owner(ir, r)
        o === nothing && return out
        ir.op_kind[o.id] == K_TRY && r == first(regions(ir, o)) && push!(out, o)
        o == X && return out
        r = ir.op_parent[o.id]
    end
end
