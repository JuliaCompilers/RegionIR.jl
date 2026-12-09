# The `scf` dialect: counted and condition loops, registered through the same
# region-owner interface a dialect of another package would use (docs/design.md §3.5).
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
# (after IRStructurizer's counted-loop plan, docs/design.md §3.8): `step` is positive;
# iteration does not wrap (an inclusive range ends on `upper`, an exclusive one's last
# increment is representable). The verifier checks what is static; the producer
# establishes the rest. What the bounds and the induction variable are is the layer's
# rule (the Julia layer's: one fixed-width integer type, whose signedness orders them):
# this dialect does not read types.

const SCF_FOR_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(only(regions(ir, op))), completion(op)),
    entry_operands = (ir, op, t) -> 4:length(operands(ir, op)),
    produced = (ir, op, t) -> isentry(t) ? (1,) : (),
    region_successors = (ir, op, r) -> (entry(r), completion(op)))

function check_scf_for(ir::IR, op::Op)
    problems = String[]
    body = region(ir, op, :body)
    args = arguments(ir, body)
    isempty(args) && return ["its body has no induction variable"]
    append!(problems, region_ends(ir, body, K_YIELD, "its body"))
    for name in (:lower, :upper, :step)
        operand(ir, op, name) isa Absent && push!(problems, "`$name` is absent")
    end
    st = operand(ir, op, :step)
    if st isa Literal
        s = st.value
        # (the message prints the literal's object, of a type not known here: printing an
        # `Integer` instead would be compiled against the methods loaded now)
        s isa Integer && s <= 0 && push!(problems, "the step $(st.value) is not positive")
    end
    # constant bounds the range cannot have: an inclusive end off the step grid, an
    # exclusive range whose last increment wraps
    lits = (operand(ir, op, :lower), operand(ir, op, :upper), st)
    if all(o -> o isa Literal, lits)
        lo, up, s = (o.value for o in lits)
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
    operands = [:lower, :upper, :step, Symbol("init...")], results = -1, regions = [:body],
    attributes = [:inclusive => Bool], owner = SCF_FOR_OWNER, check = check_scf_for,
    summary = STRUCTURAL_REMOVABLE)

# `scf.while %init...`: the `before` region, entered with `init`, ends in
# `scf.condition %c, %payload...`, which runs the `after` region with the payload if `c`
# holds and otherwise completes the loop with it; `after` yields the next arguments of
# `before`. The two regions' signatures may differ (MLIR's `scf.while`).
const SCF_WHILE_OWNER = RegionOwner(
    entry_successors = (ir, op) -> (entry(region(ir, op, :before)),),
    entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
    region_successors = (ir, op, r) -> r == region(ir, op, :before) ?
        (entry(region(ir, op, :after)), completion(op)) : (entry(region(ir, op, :before)),),
    grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o))

function check_scf_while(ir::IR, op::Op)
    before, after = region(ir, op, :before), region(ir, op, :after)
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
    o !== nothing && ir.op_kind[o.id] == K_SCF_WHILE && region(ir, o, :before) == r ||
        return ["only the before region of an scf.while ends in scf.condition"]
    return String[]
end

const K_SCF_CONDITION = register_kind!(:scf, :condition;
    operands = [:cond, Symbol("payload...")], terminator = OWNER_DIRECTED, forwarded = 2,
    check = check_scf_condition, summary = STRUCTURAL_REMOVABLE)
const K_SCF_WHILE = register_kind!(:scf, :while; operands = [Symbol("init...")],
    results = -1, regions = [:before, :after], owner = SCF_WHILE_OWNER, check = check_scf_while,
    summary = STRUCTURAL)


## editing the carries
#
# A loop's signatures are coupled: an `scf.for` carry is an operand of the loop, an argument
# of its body, an operand of the body's yield and a result, and an `scf.while` payload slot
# an operand of `scf.condition`, an argument of the after region and a result. These make
# each as one edit (docs/design.md §3.6). The arguments of a while's before region, which
# its operands and the after region's yield feed, are edited with `add_input!` and `erase!`
# (its `slots`).

# An operand for a new slot.
function slot_operand(ir::IR, @nospecialize(x))
    o = encode!(ir, x)
    istoken(o) && edit_error("a slot cannot be fed a token")
    check_alive(ir, (o,))
    return o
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
    body = region(ir, fo, :body)
    y = terminator(ir, body)
    y === nothing && edit_error("the body of $fo has no terminator")
    o = slot_operand(ir, init)
    n = next === nothing ? nothing : slot_operand(ir, next)
    arg = add_slot!(ir, entry(body), T)
    res = add_slot!(ir, completion(fo), T)
    push_operand!(ir, fo, o)
    push_operand!(ir, y, something(n, Operand(arg)))
    edited!(ir)
    return arg, res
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
    arg = add_slot!(ir, entry(after_r), T)
    res = add_slot!(ir, completion(wh), T)
    push_operand!(ir, c, o)
    edited!(ir)
    return arg, res
end


## threading state through a loop

"""
    add_loop_state!(f, ir, loop, T, inits) -> Vector{Value}

Thread `length(inits)` values of type `T` through `loop` (an `scf.for`, a `core.loop` or
an `scf.while`), entered with `inits`: the state of a pass that walks the loop's regions,
such as the tokens that order memory operations or the counter of a random number
generator. Returns the loop's new results, the states after it.

The edit adds a slot per state where the loop's signatures need one and calls
`f(regions, args)` once, with the loop's regions and, for each region, the values that
bind the states there (`args[i]`, in the order of `inits`). `f` walks the regions and may
edit the IR, but must leave the loop, its regions and the added slots as they are, and
the transfers into the loop well formed. It returns a function `state(term)` that gives
the state (one operand per state, visible at `term`) where each terminator `term` that
continues the loop or completes it is reached; `state` must only read the IR. The edit
then makes each such transfer pass that row:

- `scf.for`: a carry per state (`add_carry!`). The body's yield passes its row to the
  next iteration and to the results; a loop that skips its body completes with `inits`.
- `core.loop`: an argument of the body and a result per state (`add_input!`). Each
  `continue` to the loop passes its row to the next iteration, each `break` to it its row
  to the results.
- `scf.while`: an argument of the before region (`add_input!`) and a payload slot
  (`add_payload!`) per state; `args` holds the before region's and the after region's.
  The after region's yield passes its row to the before region, the `scf.condition` one
  row to the after region and to the results.

A `return` or an exit to an operation around the loop carries none of these states.

Refused before anything changes: another owner, a region without a terminator, a
malformed transfer into the loop, an initial value that is a token or does not exist.
Until `f` has answered, the new slots are fed placeholders (an `scf.for` body passes its
carries on, a `continue` or `break` passes the initial values). The rows are written once
all are known: if `f` or `state` throws, a transfer into the loop is malformed after `f`,
or `state` gives a row of another length or with a token or a value that does not exist,
none is written, and the slots, their placeholders and what `f` changed stay. With no
states, `f` is called and the transfers are not collected again. The edit runs in one
`batch!`, so `DEBUG` verifies the IR once, when the outermost `batch!` ends without an
error.
"""
function add_loop_state!(f, ir::IR, loop::Op, @nospecialize(T), inits)
    checkop(ir, loop)
    k = ir.op_kind[loop.id]
    k == K_SCF_FOR || k == K_LOOP || k == K_SCF_WHILE ||
        edit_error("$k $loop is not an scf.for, a core.loop or an scf.while")
    inits = collect(Any, inits)
    foreach(x -> slot_operand(ir, x), inits)
    rs = collect(regions(ir, loop))
    for r in rs
        terminator(ir, r) === nothing && edit_error("region $r of $loop has no terminator")
    end
    loop_transfers(ir, loop, rs)
    return batch!(ir) do
        args = [Value[] for _ in rs]
        res = Value[]
        for init in inits
            if k == K_SCF_FOR
                a, r = add_carry!(ir, loop, T; init)
                push!(args[1], a)
            elseif k == K_LOOP
                push!(args[1], add_input!(ir, entry(rs[1]), T; value = _ -> init))
                r = add_input!(ir, completion(loop), T; value = _ -> init)
            else
                a = add_input!(ir, entry(rs[1]), T; value = _ -> init)
                b, r = add_payload!(ir, loop, T; value = a)
                push!(args[1], a)
                push!(args[2], b)
            end
            push!(res, r)
        end
        state = f(copy(rs), map(copy, args))
        isempty(res) || pass_state!(ir, loop, rs, args, res, state)
        res
    end
end

# The transfers into `loop`'s regions and to its completion, in one walk; a malformed one
# throws.
function loop_transfers(ir::IR, loop::Op, rs)
    ts = Target[entry.(rs); completion(loop)]
    trs = Transfer[]
    collect_incoming!(trs, ir, loop, t -> t in ts, true)
    return trs
end

# Make each transfer from inside `loop` into one of its regions or to its completion
# pass, in the slots `args` and `res`, the row `state` gives for its terminator. An
# operand that feeds two targets (an `scf.for` yield, an `scf.condition` payload) is
# written once.
function pass_state!(ir::IR, loop::Op, rs, args, res, state)
    n = length(res)
    slots = Dict{Target, Vector{Value}}(zip([entry.(rs); completion(loop)], [args; [res]]))
    rows = Dict{Op, Vector{Operand}}()
    todo = Dict{Use, Operand}()
    for tr in loop_transfers(ir, loop, rs)
        src = source_op(tr)
        src == loop && continue
        row = get!(rows, src) do
            xs = collect(Any, state(src))
            length(xs) == n ||
                edit_error("the state at $(ir.op_kind[src.id]) $src has $(length(xs)) values, not $n")
            Operand[slot_operand(ir, x) for x in xs]
        end
        for (i, v) in enumerate(slots[tr.target])
            todo[tr.inputs[def(ir, v).k]::Use] = row[i]
        end
    end
    write_operands!(ir, Tuple{Use, Operand}[(u, o) for (u, o) in todo])
end
