# The `scf` dialect: counted and condition loops, registered through the same
# region-owner interface a dialect of another package would use (PLAN §3.5).
#
# Neither loop can be left early: nothing inside may `break` to it or `continue` it.
# Its body runs to the end and yields, and the loop decides whether it runs again.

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
    for (name, o) in zip((:lower, :upper, :step), operands(ir, op))
        isabsent(o) && (push!(problems, "`$name` is absent"); continue)
        S = operand_type(ir, unpack(ir, o))
        S isa Type && T isa Type && S !== Any && S != T &&
            push!(problems, "`$name` has type $S, the induction variable $T")
    end
    st = operands(ir, op)[3]
    if isliteral(st)
        s = literal(ir, st)
        s isa Integer && s <= 0 && push!(problems, "the step $s is not positive")
    end
    isempty(breaks_to(ir, op)) || push!(problems, "a terminator inside breaks out of it")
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
        [entry(regions(ir, op)[2]), completion(op)] : [entry(regions(ir, op)[1])])

function check_scf_while(ir::IR, op::Op)
    before, after = regions(ir, op)
    problems = region_ends(ir, before, K_SCF_CONDITION, "its before region")
    append!(problems, region_ends(ir, after, K_YIELD, "its after region"))
    isempty(breaks_to(ir, op)) || push!(problems, "a terminator inside breaks out of it")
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
