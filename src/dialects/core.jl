# The `core` dialect defines structured control flow, unstructured `cfg` operations and
# all ways to leave a region.

push!(BUILTIN_DIALECTS, :core)

## Region owners

# An `if` enters one of its two arms. A yield from either arm completes the operation.
const IF_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(region(ir, op, :then)), entry(region(ir, op, :else))),
    region_successors = (ir, op, r) -> (completion(op),))

# A loop binds the initial values to its body arguments. A `continue` re-enters the body
# and a `break` completes the loop.
const LOOP_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    reentry = (ir, op) -> (only(regions(ir, op)),),
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o))

# A labelled block runs once. A yield from the body or a break to the block completes it.
const BLOCK_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
    region_successors = (ir, op, r) -> (completion(op),))

# Each region of a `cfg` is a basic block. The first takes the operands of the `cfg` as
# arguments. Branches reach the other blocks. A yield completes the `cfg`.
const CFG_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(first(regions(ir, op))),),
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    region_successors = (ir, op, r) -> (completion(op),),
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o))

# A `try` runs its protected body. If the body throws, the handler runs with the scope and
# handler already removed. A scope-only `try` has no handler. Exception transfer is
# implicit, so the handler counts as reachable as soon as the `try` begins.
#
# Either region can yield to complete the `try`. A break to the `try` can also complete
# it. Every transfer out of the protected body first removes the handler and restores the
# previous scope. The layer interprets the optional scope operand (Julia uses it for
# `ScopedValue`). Omitting the operand preserves the current scope.
const TRY_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (rs = regions(ir, op); ntuple(i -> entry(rs[i]), length(rs))),
    region_successors = (ir, op, r) -> (completion(op),))

function check_try(ir::IR, op::Op)
    problems = String[]
    for r in regions(ir, op)
        isempty(arguments(ir, r)) || push!(problems, "region $r of a try has arguments")
    end
    os = operands(ir, op)
    length(os) <= 1 || push!(problems, "a try has at most one scope operand, not $(length(os))")
    any(o -> o isa Absent, os) && push!(problems, "the scope operand is absent")
    return problems
end

"""
    Cell{T}

The type of a `core.cell` handle. The cell stores one value of type `T` or is unassigned.
Only `cell_set` and `cell_get` accept a handle. Use this type for the result of a new
`core.cell`. Emitters can recover `T` with [`cell_content`](@ref).
"""
struct Cell{T} end

# The `T` of a handle type `Cell{T}`, or `nothing` for any other type.
cell_type_content(@nospecialize(C)) =
    C isa DataType && C <: Cell && !isempty(C.parameters) && C.parameters[1] isa Type ?
    C.parameters[1] : nothing

"""
    cell_content(ir, c::Value) -> Type

Return the declared content type of the cell with handle `c`. Emitters use this type for
storage. The handle is the result of `core.cell` and the `:cell` operand of its `cell_set`
and `cell_get` operations. Any other input value raises an `ArgumentError`.

A read may have a narrower type. A write may even supply a value outside the declared
type. Julia can store a value in a `phic` slot after the last operation that could throw,
so the handler never reads it. An emitter whose storage cannot hold such a value can skip
the store when the runtime value is outside the declared type. A `cell_set` without a
value unassigns the cell.
"""
function cell_content(ir::IR, c::Value)
    d = def(ir, c)
    T = d isa ResultOf && ir.op_kind[d.op.id] == K_CELL ? cell_type_content(type(ir, c)) : nothing
    T === nothing && throw(ArgumentError("$c is not a cell's handle (the result of a `core.cell`)"))
    return T
end

# Cells carry values into handlers across implicit exception transfers. Each execution of
# `cell` creates an unassigned cell. A read of an unassigned cell gives an undefined
# value, like an absent input. Default effects preserve access order.
#
# The kind check validates the operand type. The verifier checks the definition and
# restricts uses to cell accesses.
is_cell(ir::IR, @nospecialize(o)) = o isa Value && (C = type(ir, o); C isa DataType && C <: Cell)

function check_cell(ir::IR, op::Op)
    C = type(ir, only(results(ir, op)))
    cell_type_content(C) === nothing && return ["the handle's type $C is not a `Cell{T}`"]
    return String[]
end

# Check the read type against the declared content type. Stores may write values a handler
# never reads (see `cell_content`).
function check_cell_access(ir::IR, op::Op)
    os = operands(ir, op)
    isempty(os) && return ["no cell operand"]
    problems = String[]
    is_cell(ir, os[1]) || return ["the first operand is not of a `Cell` type"]
    if ir.op_kind[op.id] == K_CELL_GET
        # The declaration reports a malformed handle type.
        T = cell_type_content(type(ir, os[1]))
        R = type(ir, only(results(ir, op)))
        T === nothing || R isa Type && R <: T ||
            push!(problems, "a cell_get of a `Cell{$T}` gives a `$R`")
    end
    if ir.op_kind[op.id] == K_CELL_SET
        length(os) <= 2 || push!(problems, "a cell_set stores at most one value")
        length(os) == 2 && os[2] isa Absent &&
            push!(problems, "a cell_set stores an absent value; leave it out to unassign")
    end
    return problems
end

# Owners describe the effects of entering their regions. The regions account for their own
# effects. A plain transfer has a removable summary so a removable owner can take its
# terminators with it. An owner or transfer is repeatable if its control decisions and the
# values it passes depend only on its operands, so that `cse!` can merge two owners whose
# contents are repeatable. A `try` is not, as it installs a dynamic scope and handler.
const STRUCTURAL = (; removable = false, speculatable = false, repeatable = false,
                    memory = :none)
const STRUCTURAL_REMOVABLE = (; STRUCTURAL..., removable = true)
const STRUCTURAL_PURE = (; STRUCTURAL_REMOVABLE..., repeatable = true)

const K_TRY = register_kind!(:core, :try; operands = [Symbol("scope...")], results = -1,
                             regions = [:body, :handler], min_regions = 1,
                             owner = TRY_OWNER, check = check_try,
                             summary = STRUCTURAL_REMOVABLE)
const K_CELL = register_kind!(:core, :cell; results = 1, check = check_cell)
const K_CELL_SET = register_kind!(:core, :cell_set; operands = [:cell, Symbol("value...")],
                                  check = check_cell_access)
const K_CELL_GET = register_kind!(:core, :cell_get; operands = [:cell], results = 1,
                                  check = check_cell_access)

# An `if` assumes a valid condition. The Julia importer inserts a check for conditions
# that might throw.
const K_IF = register_kind!(:core, :if; operands = [:cond], results = -1,
                            regions = [:then, :else],
                            owner = IF_OWNER, summary = STRUCTURAL_PURE)
const K_LOOP = register_kind!(:core, :loop; operands = [Symbol("init...")], results = -1,
                              regions = [:body], owner = LOOP_OWNER, summary = STRUCTURAL)
const K_BLOCK = register_kind!(:core, :block; results = -1, regions = [:body],
                               owner = BLOCK_OWNER, summary = STRUCTURAL_PURE)
const K_CFG = register_kind!(:core, :cfg; operands = [Symbol("init...")], results = -1,
                             regions = -1, owner = CFG_OWNER, summary = STRUCTURAL)

const K_YIELD = register_kind!(:core, :yield; operands = [Symbol("values...")],
                               terminator = OWNER_DIRECTED, forwarded = 1,
                               summary = STRUCTURAL_PURE)
const K_BR = register_kind!(:core, :br; terminator = EXPLICIT, edges = [EDGE_BLOCK],
                           summary = STRUCTURAL_PURE)
const K_CONDBR = register_kind!(:core, :condbr; operands = [:cond], terminator = EXPLICIT,
                                edges = [EDGE_BLOCK, EDGE_BLOCK],
                                summary = STRUCTURAL_PURE)
const K_CONTINUE = register_kind!(:core, :continue; terminator = EXPLICIT,
                                  edges = [EDGE_REENTRY], summary = STRUCTURAL_PURE)
const K_BREAK = register_kind!(:core, :break; terminator = EXPLICIT,
                               edges = [EDGE_COMPLETION], summary = STRUCTURAL_PURE)
const K_RETURN = register_kind!(:core, :return; operands = [:value], terminator = EXPLICIT,
                                edges = [EDGE_EXIT], summary = STRUCTURAL_PURE)
const K_UNREACHABLE = register_kind!(:core, :unreachable; terminator = EXPLICIT,
                                     summary = STRUCTURAL)


## Builder helpers

"""
    if!(f, b, cond; types=()) -> Op

Insert an `if` with condition `cond` and result types `types`. Call `f(then, else, op)`
with builders for the two arms and the `if` operation, which can serve as a `break`
target.
"""
if!(f, b::Builder, cond; types = ()) =
    build!(op -> f(region_builders(b, op)..., op), b, K_IF, cond; types, regions = 2)

"""
    loop!(f, b, init...; types=(), carry_types=types of init) -> Op

Insert a loop with one body argument per initial value. Call `f(body, args, op)` with the
body builder, its arguments and the loop operation. A `continue` supplies new carries and
a `break` supplies results of the declared `types`.

The initial values determine the default argument types. Set `carry_types` explicitly when
later iterations need wider types.
"""
function loop!(f, b::Builder, @nospecialize(init...); types = (), carry_types = nothing)
    carry_types = carry_types === nothing ?
                  Any[init_type(b.ir.ext, b.ir, x) for x in anyvec(init)] : anyvec(carry_types)
    return build!(b, K_LOOP, init...; types, regions = 1, region_args = (carry_types,)) do op
        body = region(b.ir, op, :body)
        f(only(region_builders(b, op)), collect(arguments(b.ir, body)), op)
    end
end

init_type(@nospecialize(ext), ir::IR, v::Value) = type(ir, v)
init_type(@nospecialize(ext), ir::IR, l::Literal) = Core.Typeof(l.value)
init_type(@nospecialize(ext), ir::IR, @nospecialize(x)) = Any

"""
    yield!(b, values...) -> Op

Insert `yield values...`.
"""
yield!(b::Builder, @nospecialize(values...)) = add!(b, K_YIELD, values...)
"""
    continue!(b, loop, args...) -> Op

Insert a `continue` that passes `args` to the next iteration. Supply either the loop
operation or the region to re-enter.
"""
continue!(b::Builder, loop::Op, @nospecialize(args...)) =
    continue!(b, only(reentry_regions(b.ir, loop)), args...)
continue!(b::Builder, r::Region, @nospecialize(args...)) =
    add!(b, K_CONTINUE; edges = EdgeSpec[(entry(r), anyvec(args))])
"""
    break!(b, op, values...) -> Op

Insert a `break` that completes `op` with the given values.
"""
break!(b::Builder, op::Op, @nospecialize(values...)) =
    add!(b, K_BREAK; edges = EdgeSpec[(completion(op), anyvec(values))])
"""
    return!(b, value) -> Op

Insert `return value`.
"""
return!(b::Builder, value) = add!(b, K_RETURN, value; edges = ((function_exit, ()),))
"""
    unreachable!(b) -> Op

Insert `unreachable`.
"""
unreachable!(b::Builder) = add!(b, K_UNREACHABLE)

"""
    left_trys(ir, edge) -> Vector{Op}

Return the `try` operations whose protected bodies `edge` leaves, innermost first.
Lowering runs their leave actions in that order before reaching the target. An edge out of
a handler skips the corresponding `try`.
"""
function left_trys(ir::IR, e::Edge)
    t = target(ir, e)
    X = owner(ir, t)
    out = Op[]
    r = ir.op_parent[e.op.id]
    while true
        o = owner(ir, r)
        o === nothing && return out
        ir.op_kind[o.id] == K_TRY && r == region(ir, o, :body) && push!(out, o)
        o == X && return out
        r = ir.op_parent[o.id]
    end
end
