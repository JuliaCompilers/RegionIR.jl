# The `scf` dialect defines counted and conditional loops through the same region-owner
# interface available to other packages.
#
# Both loops require their bodies to yield. They forbid early exits, including `return`, a
# `break` to the loop or an outer operation, and a `continue` to the loop or an enclosing
# loop.

push!(BUILTIN_DIALECTS, :scf)

# Find explicit terminators inside `op` that complete it.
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

# Find explicit terminators that leave `op`. Count transfers to the function exit, to `op`
# itself or to an outer operation. Ignore transfers between nested operations.
function leaves(ir::IR, op::Op)
    function inside(t::Target)
        isexit(t) && return false
        # The structural verifier reports missing targets.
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

# In `scf.for %lower, %upper, %step, %init... {inclusive}`, the loop supplies the first
# body argument, the induction variable. The remaining arguments are carries. They start
# at `init` and take their next values from the body yield. The final carries become
# results, even if the body never runs.
#
# The step must be positive and iteration must never wrap. A nonempty inclusive range must
# reach `upper` exactly. For an exclusive range the last increment must be representable.
# The verifier checks static bounds. The producer guarantees the rest. The layer
# determines the types and ordering. Julia uses one fixed-width integer type and its
# signedness.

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
        # Print the original object. Narrowing to `Integer` here would specialize on the
        # current printing methods.
        s isa Integer && s <= 0 && push!(problems, "the step $(st.value) is not positive")
    end
    # Check step alignment for inclusive bounds and overflow for exclusive bounds.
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

# The range contract guarantees termination.
const K_SCF_FOR = register_kind!(:scf, :for;
    operands = [:lower, :upper, :step, Symbol("init...")], results = -1, regions = [:body],
    attributes = [:inclusive => Bool], owner = SCF_FOR_OWNER, check = check_scf_for,
    summary = STRUCTURAL_REMOVABLE)

# An `scf.while` begins in `before` with the initial arguments. Its `scf.condition`
# forwards a payload either to `after` on true or to the results on false. The yield in
# `after` supplies the next arguments of `before`. As in MLIR, the two signatures can
# differ.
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


## Editing carries
#
# An `scf.for` carry spans an initial operand, a body argument, a yield operand and a
# result. An `scf.while` payload spans a condition operand, an argument of `after` and a
# result. Update each group in one edit. Use `add_input!` and `erase!` for the arguments
# of `before` in a while loop.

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

Append a carry of type `T` to the `scf.for` operation `fo`. Return the new body argument
and loop result. The carry starts at `init`. The body yields `next` on each iteration, or
the new argument itself if you omit `next`. You can edit the yield later.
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

Append a payload slot of type `T` to the `scf.condition` of the `scf.while` operation
`wh`. The condition passes `value` to the new last argument of `after` or to the new last
result of the loop. Return both the argument and the result.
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


## Threading state through a loop

"""
    add_loop_state!(f, ir, loop, T, inits) -> Vector{Value}

Thread one value of type `T` through `loop` for each initial value in `inits`. Return the
new loop results in the same order. A pass can use this to track memory ordering tokens or
a random number generator's state.

The edit adds the required slots and calls `f(regions, args)` once. For each region
`regions[i]`, `args[i]` lists its new arguments in the order of `inits`. The callback may
edit the IR but must preserve the loop, its regions and the new slots, and leave all
transfers into the loop well formed.

Return a function `state(term)` from `f`. It may only read the IR. For each terminator
that continues or completes the loop, supply one operand per state, visible at that
terminator.

- `scf.for` adds a carry per state with [`add_carry!`](@ref). The body yields the state to
  the next iteration or to the results. A loop that skips its body returns the initial
  values.
- `core.loop` adds a body argument and a result per state with [`add_input!`](@ref). Each
  `continue` to the loop passes the state to the next iteration. Each `break` to the loop
  passes it to the results.
- `scf.while` adds an argument to `before` with [`add_input!`](@ref) and a payload slot
  with [`add_payload!`](@ref). The yield in `after` passes the state to `before`. The
  `scf.condition` passes it to `after` or to the results.

A `return` or an exit to an enclosing operation carries none of this state. With empty
`inits`, the edit calls `f` and skips the second traversal of transfers.

The edit rejects other loop kinds, missing terminators, malformed incoming transfers and
invalid initial operands (including tokens) before changing the IR. It then installs
placeholders. An `scf.for` yields its new arguments unchanged. A `continue` or `break`
passes the initial values.

All final operands are written together. If either callback throws, a transfer becomes
malformed or `state` returns the wrong number of operands, a token or a nonexistent value,
no final operands are written. The slots, placeholders and callback edits remain in place.
The edit runs in one `batch!`, so `DEBUG` verifies only after the outermost batch
succeeds.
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

# Find transfers into all loop regions and the completion in one walk. Reject malformed
# transfers.
function loop_transfers(ir::IR, loop::Op, rs)
    ts = push!(Target[entry(r) for r in rs], completion(loop))
    trs = Transfer[]
    collect_incoming!(trs, ir, loop, t -> t in ts, true)
    return trs
end

# Stage a row of state values for each terminator. An `scf.for` yield or `scf.condition`
# feeds two targets from the same operands, so write each position only once.
function pass_state!(ir::IR, loop::Op, rs, args, res, state)
    n = length(res)
    slots = Dict{Target, Vector{Value}}(completion(loop) => res)
    for (r, a) in zip(rs, args)
        slots[entry(r)] = a
    end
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
