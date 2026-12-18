# Propagate liveness backwards through uses and transfers, following cuTile's
# `dce_pass!`. A live operation needs its enclosing owners, its direct operands
# and any operations named by its tokens. A live owner also needs the terminators
# that transfer control to it or into its regions.
#
# Track forwarded operands through their destination slots. A live slot needs
# every incoming operand, including initial values and loop backedges. Even if
# the slot is unused, evaluating an incoming operand can throw (for example,
# reading an undefined global). Mark such slots live before propagation.

# These owners forward one variadic operand per slot, in order. Other dialects
# control their own signatures.
const DCE_OWNERS = (K_LOOP, K_BLOCK, K_IF, K_CFG, K_SCF_FOR, K_SCF_WHILE)

mutable struct Liveness
    ir::IR
    op::BitVector
    val::BitVector
    work::Vector{Int32}             # positive operation IDs and negated value IDs
    into::Dict{Target, Vector{Transfer}}
    exits::Dict{Op, Vector{Op}}     # explicit terminators targeting each owner
end

"""
    dce!(ir) -> (; ops, slots)

Remove dead operations and their nested regions. For surviving `core.loop`, `scf.for`,
`scf.while`, `core.block`, `core.if` and `cfg` operations, also remove dead argument and
result slots together with their incoming operands. Owners in other dialects keep
all their slots. Their dialects can prune slots with [`erase!`](@ref)`(ir, ops; inputs)`.

The pass keeps operations whose [`effects`](@ref) prevent removal, including effects
of terminators beyond control transfer. It also keeps function exits such as `return`
and `unreachable`, slots that receive evaluated operands, and all operations and values
these depend on. An operation must be [`removable`](@ref) and have no live uses to
qualify for removal.

A single [`erase!`](@ref) removes even dead cycles, such as a loop carry used only
to feed itself. The result counts the outermost operations removed (`ops`) and the
slots pruned from surviving owners (`slots`).
"""
function dce!(ir::IR)
    n = nops(ir)
    L = Liveness(ir, falses(n), falses(nvalues(ir)), Int32[], Dict{Target, Vector{Transfer}}(),
                 Dict{Op, Vector{Op}}())
    for tr in transfers(ir)
        push!(get!(Vector{Transfer}, L.into, tr.target), tr)
        src = tr.source
        if src isa Edge && isexplicit(ir, src.op)
            o = owner(ir, tr.target)
            o === nothing || push!(get!(Vector{Op}, L.exits, o), src.op)
        end
        isexit(tr.target) && continue
        for (v, u) in bindings(ir, tr)
            u !== nothing && evaluation(ir, word(ir, u)) !== nothing && mark_val!(L, v)
        end
    end
    walk(ir) do op
        if isterminator(kind(ir, op))
            (isexplicit(ir, op) &&
             (ir.op_nedges[op.id] == 0 ||
              any(e -> owner(ir, target(ir, e)) === nothing, edges(ir, op))) ||
             !removable_effect(ir, op)) && mark_op!(L, op)
        elseif !removable_effect(ir, op)
            mark_op!(L, op)
        end
    end
    propagate!(L)
    # Retaining a slot can make more operations and slots live. Repeat until
    # every remaining dead slot can be removed in the same edit.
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
        # A condition, return value or value yielded to an applied region's owner is
        # needed even if every forwarded slot dies.
        n = ki.terminator == OWNER_DIRECTED ? first_forwarded(ir, op, ki) - 1 : length(own)
        foreach(i -> mark_operand!(L, own[i]), 1:n)
    end
    if ki.owner !== nothing             # explicit terminators can also own regions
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
        # Retaining the signature keeps the operands that supply its slots.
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
        o === nothing && return                 # function argument
        mark_op!(L, o)
        t = entry(d.region)
    end
    for tr in get(L.into, t, Transfer[])
        u = tr.inputs[d.k]
        u === nothing || mark_operand!(L, word(ir, u))
    end
end

# Collect unused slots of live owners. Keep values the owner produces directly,
# such as a counted loop's induction variable.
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

# Remove a slot only if we can drop all its incoming operands. An operand may
# feed several slots. For instance, an `scf.for` initializer supplies both a body
# argument and a result, so the two slots must be removed together.
function removable_slots(L::Liveness, slots::Vector{Slot})
    ir = L.ir
    feeds = Dict{Tuple{Op, Int}, Vector{Slot}}()       # slots fed by each operand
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
