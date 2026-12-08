# Dead-code elimination over any IR whose kinds describe their effects (`effects`) and
# whose owners describe their transfers (the region-owner interface): nothing here names
# a kind but to decide which owners' signatures it may shorten.
#
# Liveness, after cuTile's `dce_pass!`:
# - an operation that is not removable is live, and so is every `return`, `unreachable`
#   and explicit terminator with no edge to a target of the IR (roots);
# - a terminator that does more than transfer (`effects`: it evaluates a binding it
#   passes on, say) is live, and so is every slot a transfer passes an evaluated operand
#   to: the evaluation may throw (an undefined global), which erasing either would hide;
# - a live operation makes the owner of its region live, and its operands live (an
#   owner, only those it does not forward into a slot; a terminator, only those it does
#   not pass on: a `return`'s value, a `condbr`'s or `scf.condition`'s condition);
# - a live owner makes live the terminators of its own regions and every explicit
#   terminator inside it that transfers to it or into its regions, and with them the
#   operations around them;
# - a live value is live where it is defined: the operation, or the slot that binds it,
#   whose every incoming operand is then live (including what an owner forwards when it
#   is entered, and the loop's back edge);
# - an operation a token names is live if the token's operation is;
# - the slots of a live owner whose signatures this pass does not shorten are live.
#
# What is not live goes in one `erase!`: the dead operations, and the dead slots of live
# owners with the operands that feed them, so that a dead cycle through a loop's carry
# goes too. A slot is removed only if every slot that its operands also feed is removed
# (an `scf.for` carry is a body argument and a result fed by the same operands), only on
# the owners whose signatures follow their operands one for one, and never one its owner
# produces itself; a dead slot kept for that is live after all, and liveness is computed
# again until nothing changes.

# The owners whose slots dead-code elimination removes: their transfers forward
# variadic operands, in order, one per slot.
const DCE_OWNERS = (K_LOOP, K_BLOCK, K_IF, K_CFG, K_SCF_FOR, K_SCF_WHILE)

mutable struct Liveness
    ir::IR
    op::BitVector
    val::BitVector
    work::Vector{Int32}             # > 0: an operation; < 0: a value
    into::Dict{Target, Vector{Transfer}}
    exits::Dict{Op, Vector{Op}}     # per owner, the explicit terminators transferring to it
end

"""
    dce!(ir) -> (; ops, slots)

Remove what nothing needs: operations that are [`removable`](@ref) and whose results
nothing live uses, with what is nested in them, and the arguments and results of the
loops, blocks, `if`s and `cfg`s that stay whose values nothing live uses, with the
operands that feed them (see the top of `src/passes/dce.jl`). It is one [`erase!`](@ref),
so dead cycles go too. Returns how many outermost operations and how many slots went.
"""
function dce!(ir::IR)
    n = nops(ir)
    L = Liveness(ir, falses(n), falses(nvalues(ir)), Int32[], Dict{Target, Vector{Transfer}}(),
                 Dict{Op, Vector{Op}}())
    for tr in transfers(ir)
        push!(get!(Vector{Transfer}, L.into, tr.target), tr)
        src = tr.source
        if src isa Edge && isexplicit(ir, src.op)
            o = target_owner(ir, tr.target)
            o === nothing || push!(get!(Vector{Op}, L.exits, o), src.op)
        end
        isexit(tr.target) && continue
        for (k, u) in enumerate(tr.inputs)
            u !== nothing && evaluation(ir, word(ir, u)) !== nothing &&
                mark_val!(L, signature(ir, tr.target)[k])
        end
    end
    walk(ir) do op
        k = ir.op_kind[op.id]
        if isterminator(k)
            (isexplicit(ir, op) &&
             (ir.op_nedges[op.id] == 0 ||
              any(e -> target_owner(ir, target(ir, e)) === nothing, edges(ir, op))) ||
             !effects(ir, op).removable) && mark_op!(L, op)
        elseif !effects(ir, op).removable
            mark_op!(L, op)
        end
    end
    propagate!(L)
    # the dead slots of live owners that can go together; a slot that cannot is kept,
    # live, until nothing changes
    while true
        slots = dead_slots(L)
        groups = removable_slots(L, slots)
        kept = setdiff(slots, groups)
        isempty(kept) && return erase_dead!(L, groups)
        foreach(s -> mark_val!(L, binding(ir, s)), kept)
        propagate!(L)
    end
end

mark_op!(L::Liveness, op::Op) =
    L.op[op.id] || (L.op[op.id] = true; push!(L.work, op.id); nothing)
mark_val!(L::Liveness, v::Value) =
    L.val[v.id] || (L.val[v.id] = true; push!(L.work, -v.id); nothing)

function mark_operand!(L::Liveness, o::Operand)
    if isvalue(o)
        mark_val!(L, value(o))
    elseif istoken(o)
        mark_op!(L, token(o))
    end
end

function propagate!(L::Liveness)
    ir = L.ir
    while !isempty(L.work)
        x = pop!(L.work)
        x > 0 ? visit_op!(L, Op(x)) : visit_val!(L, Value(-x))
    end
end

function visit_op!(L::Liveness, op::Op)
    ir = L.ir
    o = owner(ir, ir.op_parent[op.id])
    o === nothing || mark_op!(L, o)
    k = ir.op_kind[op.id]
    ki = kindinfo(k)
    own = words(ir, op)
    if isterminator(k)
        # what it does not pass on
        n = ki.terminator == OWNER_DIRECTED ? ki.forwarded - 1 : length(own)
        foreach(i -> mark_operand!(L, own[i]), 1:n)
    end
    if ki.owner !== nothing             # (an explicit terminator may own regions too)
        forwarded = Set{Int}()
        for t in entry_successors(ir, op)
            union!(forwarded, entry_operands(ir, op, t))
        end
        for (i, o) in enumerate(own)
            i in forwarded || mark_operand!(L, o)
        end
        for r in regions(ir, op)
            t = terminator(ir, r)
            t === nothing || isexplicit(ir, t) || mark_op!(L, t)
        end
        foreach(t -> mark_op!(L, t), get(L.exits, op, Op[]))
        # an owner whose slots stay needs what feeds them
        if !(k in DCE_OWNERS)
            foreach(v -> mark_val!(L, v), results(ir, op))
            foreach(r -> foreach(v -> mark_val!(L, v), arguments(ir, r)), regions(ir, op))
        end
    elseif !isterminator(k)
        foreach(o -> mark_operand!(L, o), own)
    end
end

function visit_val!(L::Liveness, v::Value)
    ir = L.ir
    d = def(ir, v)
    if d isa ResultOf
        mark_op!(L, d.op)
        ownsregions(ir.op_kind[d.op.id]) || return
        t = completion(d.op)
    else
        o = owner(ir, d.region)
        o === nothing && return                 # a function argument
        mark_op!(L, o)
        t = entry(d.region)
    end
    for tr in get(L.into, t, Transfer[])
        u = tr.inputs[d.k]
        u === nothing || mark_operand!(L, word(ir, u))
    end
end

# The slots of live owners whose values nothing live uses, and that their owner does not
# produce itself.
function dead_slots(L::Liveness)
    ir = L.ir
    out = Slot[]
    walk(ir) do op
        L.op[op.id] && ir.op_kind[op.id] in DCE_OWNERS || return
        for t in Iterators.flatten(((completion(op),), (entry(r) for r in regions(ir, op))))
            for (k, v) in enumerate(isentry(t) ? arguments(ir, Region(t.id)) : results(ir, op))
                L.val[v.id] && continue
                any(tr -> tr.inputs[k] === nothing, get(L.into, t, Transfer[])) && continue
                push!(out, Slot(t, k))
            end
        end
    end
    return out
end

# Of `slots`, those that can go: each of their operands feeds only slots that go too, and
# may be removed from its operation.
function removable_slots(L::Liveness, slots::Vector{Slot})
    ir = L.ir
    feeds = Dict{Tuple{Op, Int}, Vector{Slot}}()       # an operand word -> the slots it feeds
    for (t, trs) in L.into, tr in trs, (k, u) in enumerate(tr.inputs)
        u === nothing && continue
        push!(get!(Vector{Slot}, feeds, (u.op, u.index)), Slot(t, k))
    end
    going = Set(slots)
    changed = true
    while changed
        changed = false
        for s in collect(going)
            ok = all(get(L.into, s.target, Transfer[])) do tr
                u = tr.inputs[s.k]
                (u.index > ir.op_nown[u.op.id] ||
                 role_of(kindinfo(ir.op_kind[u.op.id]), u.index).variadic) &&
                    all(in(going), feeds[(u.op, u.index)])
            end
            ok || (delete!(going, s); changed = true)
        end
    end
    return filter(in(going), slots)
end

function erase_dead!(L::Liveness, slots::Vector{Slot})
    ir = L.ir
    dead = Op[]
    function collect!(r)
        for op in ops(ir, r)
            if !L.op[op.id]
                isterminator(ir.op_kind[op.id]) || push!(dead, op)
            else
                foreach(collect!, regions(ir, op))
            end
        end
    end
    collect!(ROOT)
    (isempty(dead) && isempty(slots)) || erase_slots!(ir, dead, slots)
    return (; ops = length(dead), slots = length(slots))
end
