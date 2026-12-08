# The `scf` dialect: counted and condition loops, registered through the same
# region-owner interface a dialect of another package would use (PLAN §3.5).
#
# Neither loop can be left early: nothing inside may `break` to it or out of it,
# `continue` it or an enclosing loop, or `return`. Its body runs to the end and yields,
# and the loop decides whether it runs again.

push!(BUILTIN_DIALECTS, :scf)

# Explicit terminators anywhere inside `op` that transfer to its completion.
function breaks_to(ir::IR, op::Op)
    found = Op[]
    for r in regions(ir, op)
        walk(ir, r) do inner
            isterminator(ir.op_kind[inner.id]) && isexplicit(ir, inner) || return
            any(e -> target(ir, e) == completion(op), edges(ir, inner)) && push!(found, inner)
        end
    end
    return found
end

# Explicit terminators anywhere inside `op` that leave it: whose edges go to the function
# exit, or to a target of `op` itself or of an operation outside it (the transfers
# between the operations nested in it are theirs).
function leaves(ir::IR, op::Op)
    function inside(t::Target)
        isexit(t) && return false
        # a target that does not exist is the structural verifier's to report
        if iscompletion(t)
            o = completed_op(t)
            isalive(ir, o) || return true
        else
            isalive(ir, entry_region(t)) || return true
            o = owner(ir, entry_region(t))
        end
        o === nothing && return false
        return o != op && any(r -> encloses(ir, r, ir.op_parent[o.id]), regions(ir, op))
    end
    found = Op[]
    for r in regions(ir, op)
        walk(ir, r) do inner
            isterminator(ir.op_kind[inner.id]) && isexplicit(ir, inner) || return
            all(e -> inside(target(ir, e)), edges(ir, inner)) || push!(found, inner)
        end
    end
    return found
end

function region_ends(ir::IR, r::Region, k::Kind, what)
    t = terminator(ir, r)
    t === nothing || ir.op_kind[t.id] == k ? String[] :
        ["$what ends in $(ir.op_kind[t.id]), not $k"]
end

# `scf.for %lower, %upper, %step, %init... {inclusive}`: runs its body for each value of
# the induction variable from `lower` by `step` up to `upper`, which is visited if
# `inclusive`; the body's first argument is the induction variable, produced by the loop,
# the others are the carries, entered with `init` and then with what the body yields.
# Entering may skip the body; the loop completes with the last carries. The contract
# (PLAN §5 task 5, after IRStructurizer's counted-loop plan): `step` is positive;
# iteration does not wrap (an inclusive range ends on `upper`, an exclusive one's last
# increment is representable). The verifier checks what is static; the producer
# establishes the rest. What the bounds and the induction variable are is the layer's
# rule (the Julia layer's: one fixed-width integer type, whose signedness orders them):
# this dialect does not read types.

const SCF_FOR_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(only(regions(ir, op))), completion(op)],
    entry_operands = (ir, op, t) -> 4:length(operands(ir, op)),
    produced = (ir, op, t) -> isentry(t) ? [1] : Int[],
    region_successors = (ir, op, r) -> [entry(r), completion(op)])

function check_scf_for(ir::IR, op::Op)
    problems = String[]
    body = only(regions(ir, op))
    args = arguments(ir, body)
    isempty(args) && return ["its body has no induction variable"]
    append!(problems, region_ends(ir, body, K_YIELD, "its body"))
    for (name, o) in zip((:lower, :upper, :step), operands(ir, op))
        isabsent(o) && push!(problems, "`$name` is absent")
    end
    st = operands(ir, op)[3]
    if isliteral(st)
        s = literal(ir, st)
        s isa Integer && s <= 0 && push!(problems, "the step $s is not positive")
    end
    # constant bounds the range cannot have: an inclusive end off the step grid, an
    # exclusive range whose last increment wraps
    lits = operands(ir, op)[1:3]
    if all(isliteral, lits)
        lo, up, s = (literal(ir, o) for o in lits)
        if lo isa Base.BitInteger && typeof(up) == typeof(s) == typeof(lo) && s > 0
            lo, up, s, top = big(lo), big(up), big(s), big(typemax(typeof(lo)))
            if attributes(ir, op).inclusive
                lo <= up && (up - lo) % s != 0 &&
                    push!(problems, "the upper bound $up is not on the step grid from $lo")
            else
                lo < up && lo + div(up - 1 - lo, s) * s + s > top &&
                    push!(problems, "the last increment of $lo:$s:<$up wraps")
            end
        end
    end
    for t in leaves(ir, op)
        push!(problems, "$(ir.op_kind[t.id]) $t inside leaves it")
    end
    return problems
end

# (a counted loop terminates, by its contract)
const K_SCF_FOR = register_kind!(:scf, :for;
    operands = [:lower, :upper, :step, Symbol("init...")], results = -1, regions = 1,
    attributes = [:inclusive => Bool], owner = SCF_FOR_OWNER, check = check_scf_for,
    removable = true)

# `scf.while %init...`: the `before` region, entered with `init`, ends in
# `scf.condition %c, %payload...`, which runs the `after` region with the payload if `c`
# holds and otherwise completes the loop with it; `after` yields the next arguments of
# `before`. The two regions' signatures may differ (MLIR's `scf.while`).
const SCF_WHILE_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(regions(ir, op)[1])],
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    region_successors = (ir, op, r) -> r == regions(ir, op)[1] ?
        [entry(regions(ir, op)[2]), completion(op)] : [entry(regions(ir, op)[1])],
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o))

function check_scf_while(ir::IR, op::Op)
    before, after = regions(ir, op)
    problems = region_ends(ir, before, K_SCF_CONDITION, "its before region")
    append!(problems, region_ends(ir, after, K_YIELD, "its after region"))
    for t in leaves(ir, op)
        push!(problems, "$(ir.op_kind[t.id]) $t inside leaves it")
    end
    return problems
end

function check_scf_condition(ir::IR, op::Op)
    r = ir.op_parent[op.id]
    o = owner(ir, r)
    o !== nothing && ir.op_kind[o.id] == K_SCF_WHILE && first(regions(ir, o)) == r ||
        return ["only the before region of an scf.while ends in scf.condition"]
    return String[]
end

const K_SCF_CONDITION = register_kind!(:scf, :condition;
    operands = [:cond, Symbol("payload...")], terminator = OWNER_DIRECTED, forwarded = 2,
    check = check_scf_condition)
const K_SCF_WHILE = register_kind!(:scf, :while; operands = [Symbol("init...")],
    results = -1, regions = 2, owner = SCF_WHILE_OWNER, check = check_scf_while)


## editing the carries
#
# A loop's signatures are coupled: an `scf.for` carry is an operand of the loop, an
# argument of its body, an operand of the body's yield and a result, and an `scf.while`
# payload slot an operand of `scf.condition`, an argument of the after region and a
# result. These make each as one edit (PLAN §3.6). The arguments of a while's before
# region, which its operands and the after region's yield feed, are edited with
# `add_input!` and `remove_input!`.

# An operand for a new slot.
function slot_operand(ir::IR, @nospecialize(x))
    o = encode!(ir, x)
    istoken(o) && edit_error("a slot cannot be fed a token")
    check_alive(ir, (o,))
    return o
end

function set_own_operands!(ir::IR, op::Op, own::Vector{Operand})
    words = collect(all_operands(ir, op))
    set_words!(ir, op, [own; words[ir.op_nown[op.id]+1:end]], edge_lens(ir, op))
end

function push_result!(ir::IR, op::Op, @nospecialize(T))
    old = collect(results(ir, op))
    ir.op_res[op.id] = Int32(length(ir.results))
    append!(ir.results, old)
    v = new_value!(ir, T, op.id, length(old) + 1)
    push!(ir.results, v)
    ir.op_nres[op.id] += Int32(1)
    return v
end

function check_loop(ir::IR, op::Op, k::Kind)
    checkop(ir, op)
    ir.op_kind[op.id] == k || edit_error("$op is a $(ir.op_kind[op.id]), not a $k")
end

"""
    add_carry!(ir, fo, T; init, next = nothing) -> (argument, result)

Add a carry of type `T` to `scf.for` `fo`: it is entered with `init`, is the body's last
argument, is continued with `next` (by default the argument itself: the body passes it
on unchanged, until an edit of the yield's operand says otherwise) and is the loop's
last result.
"""
function add_carry!(ir::IR, fo::Op, @nospecialize(T); init, next = nothing)
    check_loop(ir, fo, K_SCF_FOR)
    body = only(regions(ir, fo))
    y = terminator(ir, body)
    y === nothing && edit_error("the body of $fo has no terminator")
    o = slot_operand(ir, init)
    n = next === nothing ? nothing : slot_operand(ir, next)
    arg = add_region_arg!(ir, body, T)
    res = push_result!(ir, fo, T)
    set_own_operands!(ir, fo, [collect(operands(ir, fo)); o])
    set_own_operands!(ir, y, [collect(operands(ir, y)); something(n, Operand(arg))])
    edited!(ir)
    return arg, res
end

"""
    remove_carry!(ir, fo, k)

Remove carry `k` of `scf.for` `fo` (its body argument `k + 1`, the induction variable
being the first, and its result `k`), with the operands that feed it. Refused while the
result is used or the argument is used other than by being passed on to itself; a carry
that feeds itself through other operations goes with them (see [`erase!`](@ref)).
"""
function remove_carry!(ir::IR, fo::Op, k::Integer)
    check_loop(ir, fo, K_SCF_FOR)
    body = only(regions(ir, fo))
    1 <= k < length(arguments(ir, body)) || throw(BoundsError(results(ir, fo), k))
    erase!(ir, Op[]; slots = Slot[Slot(entry(body), k + 1), Slot(completion(fo), k)])
end

"""
    add_payload!(ir, wh, T; value) -> (argument, result)

Add a slot of type `T` to what the `scf.condition` of `scf.while` `wh` passes on: it
passes `value`, which binds a new last argument of the after region and a new last
result of the loop.
"""
function add_payload!(ir::IR, wh::Op, @nospecialize(T); value)
    check_loop(ir, wh, K_SCF_WHILE)
    before_r, after_r = regions(ir, wh)
    c = terminator(ir, before_r)
    c === nothing && edit_error("the before region of $wh has no terminator")
    o = slot_operand(ir, value)
    arg = add_region_arg!(ir, after_r, T)
    res = push_result!(ir, wh, T)
    set_own_operands!(ir, c, [collect(operands(ir, c)); o])
    edited!(ir)
    return arg, res
end

"""
    remove_payload!(ir, wh, k)

Remove slot `k` of what the `scf.condition` of `scf.while` `wh` passes on: the after
region's argument `k`, the loop's result `k` and the condition's operand for it. Refused
while the argument or the result is used.
"""
function remove_payload!(ir::IR, wh::Op, k::Integer)
    check_loop(ir, wh, K_SCF_WHILE)
    before_r, after_r = regions(ir, wh)
    1 <= k <= length(results(ir, wh)) || throw(BoundsError(results(ir, wh), k))
    erase!(ir, Op[]; slots = Slot[Slot(entry(after_r), k), Slot(completion(wh), k)])
end
