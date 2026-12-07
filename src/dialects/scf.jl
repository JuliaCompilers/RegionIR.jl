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
# (PLAN §5 task 5, after IRStructurizer's counted-loop plan): `lower`, `upper`, `step`
# and the induction variable have one fixed-width integer type, whose signedness orders
# them; `step` is positive; iteration does not wrap (an inclusive range ends on
# `upper`, an exclusive one's last increment is representable). The verifier checks
# what is static; the producer establishes the rest.
# The types a counted loop counts in, which order its range.
counted_type(@nospecialize(T)) = T isa DataType && T <: Base.BitInteger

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
    T = type(ir, first(args))
    counted_type(T) ||
        push!(problems, "the induction variable's type $T is not a fixed-width integer")
    for (name, o) in zip((:lower, :upper, :step), operands(ir, op))
        isabsent(o) && (push!(problems, "`$name` is absent"); continue)
        S = operand_type(ir, unpack(ir, o))
        S isa Type && T isa Type && S !== Any && T !== Any && S != T &&
            push!(problems, "`$name` has type $S, the induction variable $T")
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

const K_SCF_FOR = register_kind!(:scf, :for;
    operands = [:lower, :upper, :step, Symbol("init...")], results = -1, regions = 1,
    attributes = [:inclusive => Bool], owner = SCF_FOR_OWNER, check = check_scf_for)

# `scf.while %init...`: the `before` region, entered with `init`, ends in
# `scf.condition %c, %payload...`, which runs the `after` region with the payload if `c`
# holds and otherwise completes the loop with it; `after` yields the next arguments of
# `before`. The two regions' signatures may differ (MLIR's `scf.while`).
const SCF_WHILE_OWNER = RegionOwner(
    entry_successors = (ir, op) -> [entry(regions(ir, op)[1])],
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    region_successors = (ir, op, r) -> r == regions(ir, op)[1] ?
        [entry(regions(ir, op)[2]), completion(op)] : [entry(regions(ir, op)[1])],
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o),
    shrink_entry = (ir, op, t, k) -> deleteat!(collect(operands(ir, op)), k))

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
# result. The generic signature edits refuse such slots; these make each as one edit
# (PLAN §3.6). The arguments of a while's before region, which its operands and the
# after region's yield feed, are edited with `add_input!` and `remove_input!`.

# An operand for a new slot, passed by `user`: checked to exist and be visible there.
function slot_operand(ir::IR, @nospecialize(x), user::Op)
    o = encode!(ir, x)
    istoken(o) && edit_error("a slot cannot be fed a token")
    check_alive(ir, (o,))
    isvalue(o) && check_visible(ir, value(o), user, false)
    return o
end

# The edits below return what undoes them.
function set_own_operands!(ir::IR, op::Op, own::Vector{Operand})
    words = collect(all_operands(ir, op))
    lens = edge_lens(ir, op)
    set_words!(ir, op, [own; words[ir.op_nown[op.id]+1:end]], lens)
    return () -> set_words!(ir, op, words, lens)
end

function push_arg!(ir::IR, r::Region, @nospecialize(T))
    v = add_region_arg!(ir, r, T)
    return v, () -> (pop!(ir.reg_args[r.id]); ir.val_def[v.id] = 0)
end

function push_result!(ir::IR, op::Op, @nospecialize(T))
    old = collect(results(ir, op))
    base = ir.op_res[op.id]
    ir.op_res[op.id] = Int32(length(ir.results))
    append!(ir.results, old)
    v = new_value!(ir, T, op.id, length(old) + 1)
    push!(ir.results, v)
    ir.op_nres[op.id] += Int32(1)
    return v, () -> (ir.op_res[op.id] = base; ir.op_nres[op.id] -= Int32(1); ir.val_def[v.id] = 0)
end

function delete_arg!(ir::IR, r::Region, k::Int)
    old = copy(ir.reg_args[r.id])
    v = old[k]
    deleteat!(ir.reg_args[r.id], k)
    foreach(((i, a),) -> ir.val_index[a.id] = i, enumerate(ir.reg_args[r.id]))
    ir.val_def[v.id] = 0
    return () -> begin
        ir.reg_args[r.id] = old
        foreach(((i, a),) -> ir.val_index[a.id] = i, enumerate(old))
        ir.val_def[v.id] = -r.id
    end
end

function delete_result!(ir::IR, op::Op, k::Int)
    old = collect(results(ir, op))
    base = ir.op_res[op.id]
    v = old[k]
    rest = deleteat!(copy(old), k)
    ir.op_res[op.id] = Int32(length(ir.results))
    append!(ir.results, rest)
    ir.op_nres[op.id] = Int32(length(rest))
    foreach(((i, a),) -> ir.val_index[a.id] = i, enumerate(rest))
    ir.val_def[v.id] = 0
    return () -> begin
        ir.op_res[op.id] = base
        ir.op_nres[op.id] = Int32(length(old))
        foreach(((i, a),) -> ir.val_index[a.id] = i, enumerate(old))
        ir.val_def[v.id] = op.id
    end
end

# Run the edits `steps` (each returning its undo) on `op`, then verify it; undo all if a
# step throws or the result does not verify.
function coupled_edit!(steps, ir::IR, op::Op, what)
    undos = Any[]
    try
        steps(undo -> push!(undos, undo))
        CHECK_EDITS[] && checked(v -> verify_op!(v, op), () -> nothing, ir, what)
    catch
        foreach(u -> u(), Iterators.reverse(undos))
        rethrow()
    end
end

# One event per target, announced together, so that a listener sees both changed.
signature_changed!(ir::IR, ts::Target...) =
    notify!(ir, EditEvent[EditEvent(:signature, NO_OP, t) for t in ts])

function check_loop(ir::IR, op::Op, k::Kind)
    checkop(ir, op)
    check_idle(ir)
    ir.op_kind[op.id] == k || edit_error("$op is a $(ir.op_kind[op.id]), not a $k")
end

"""
    add_carry!(ir, fo, T; init, next = nothing) -> (argument, result)

Add a carry of type `T` to `scf.for` `fo`: it is entered with `init`, is the body's last
argument, is continued with `next` (by default the argument itself: the body passes it
on unchanged, until an edit of the yield's operand says otherwise) and is the loop's
last result. Nothing changes if an operand does not exist or is not visible where it is
passed, or the loop does not verify after.
"""
function add_carry!(ir::IR, fo::Op, @nospecialize(T); init, next = nothing)
    check_loop(ir, fo, K_SCF_FOR)
    body = only(regions(ir, fo))
    y = terminator(ir, body)
    o = slot_operand(ir, init, fo)
    n = next === nothing ? nothing : slot_operand(ir, next, y)
    arg = res = nothing
    coupled_edit!(ir, fo, "adding a carry to $fo") do done
        arg, u = push_arg!(ir, body, T); done(u)
        res, u = push_result!(ir, fo, T); done(u)
        done(set_own_operands!(ir, fo, [collect(operands(ir, fo)); o]))
        done(set_own_operands!(ir, y, [collect(operands(ir, y)); something(n, Operand(arg))]))
    end
    signature_changed!(ir, entry(body), completion(fo))
    return arg, res
end

"""
    remove_carry!(ir, fo, k)

Remove carry `k` of `scf.for` `fo` (its body argument `k + 1`, the induction variable
being the first, and its result `k`), with the operands that feed it. Refused, changing
nothing, while the result is used or the argument is used other than by being passed on
to itself.
"""
function remove_carry!(ir::IR, fo::Op, k::Integer)
    check_loop(ir, fo, K_SCF_FOR)
    body = only(regions(ir, fo))
    y = terminator(ir, body)
    1 <= k < length(arguments(ir, body)) || throw(BoundsError(results(ir, fo), k))
    k = Int(k)
    arg = arguments(ir, body)[k+1]
    res = results(ir, fo)[k]
    nuses(ir, res) == 0 || edit_error("$res is still used")
    all(u -> u == Use(y, k), uses(ir, arg)) || edit_error("$arg is still used")
    coupled_edit!(ir, fo, "removing carry $k of $fo") do done
        done(set_own_operands!(ir, fo, deleteat!(collect(operands(ir, fo)), 3 + k)))
        done(set_own_operands!(ir, y, deleteat!(collect(operands(ir, y)), k)))
        done(delete_arg!(ir, body, k + 1))
        done(delete_result!(ir, fo, k))
    end
    signature_changed!(ir, entry(body), completion(fo))
    return nothing
end

"""
    add_payload!(ir, wh, T; value) -> (argument, result)

Add a slot of type `T` to what the `scf.condition` of `scf.while` `wh` passes on: it
passes `value` (an operand visible at the condition), which binds a new last argument of
the after region and a new last result of the loop.
"""
function add_payload!(ir::IR, wh::Op, @nospecialize(T); value)
    check_loop(ir, wh, K_SCF_WHILE)
    before_r, after_r = regions(ir, wh)
    c = terminator(ir, before_r)
    o = slot_operand(ir, value, c)
    arg = res = nothing
    coupled_edit!(ir, wh, "adding a payload slot to $wh") do done
        arg, u = push_arg!(ir, after_r, T); done(u)
        res, u = push_result!(ir, wh, T); done(u)
        done(set_own_operands!(ir, c, [collect(operands(ir, c)); o]))
    end
    signature_changed!(ir, entry(after_r), completion(wh))
    return arg, res
end

"""
    remove_payload!(ir, wh, k)

Remove slot `k` of what the `scf.condition` of `scf.while` `wh` passes on: the after
region's argument `k`, the loop's result `k` and the condition's operand for it. Refused,
changing nothing, while the argument or the result is used.
"""
function remove_payload!(ir::IR, wh::Op, k::Integer)
    check_loop(ir, wh, K_SCF_WHILE)
    before_r, after_r = regions(ir, wh)
    c = terminator(ir, before_r)
    1 <= k <= length(results(ir, wh)) || throw(BoundsError(results(ir, wh), k))
    k = Int(k)
    arg = arguments(ir, after_r)[k]
    res = results(ir, wh)[k]
    nuses(ir, res) == 0 || edit_error("$res is still used")
    nuses(ir, arg) == 0 || edit_error("$arg is still used")
    coupled_edit!(ir, wh, "removing payload slot $k of $wh") do done
        done(set_own_operands!(ir, c, deleteat!(collect(operands(ir, c)), 1 + k)))
        done(delete_arg!(ir, after_r, k))
        done(delete_result!(ir, wh, k))
    end
    signature_changed!(ir, entry(after_r), completion(wh))
    return nothing
end
