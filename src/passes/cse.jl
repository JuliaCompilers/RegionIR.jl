# Nested regions inherit the expressions visible at their owner. Track additions
# on a stack so leaving a region costs time proportional to the keys it added.

# Compare keys by `===`. Using `isequal` would conflate attributes such as 1 and 1.0.
struct Same
    x::Any
end
Base.:(==)(a::Same, b::Same) = a.x === b.x
Base.hash(a::Same, h::UInt) = hash(objectid(a.x), h)

"""
    cse!(ir) -> Int

Reuse the results of earlier, equivalent operations. Return the number of operations
replaced, counting an owner once with its contents. The kind, operands, attributes,
flags and result types must all match by `===`.

An operation is visible to later operations in its region and their nested regions.
For example, a result computed in one arm of an `if` is unavailable in the other arm
and after the `if`. The pass never removes a terminator or an operation named by a
token.

[`effects`](@ref) must mark each candidate as removable, repeatable and free of memory
accesses. This applies to custom dialects and to imported Julia IR.

A region owner is a candidate if, in addition, every operation in its regions has such
effects, every transfer stays inside it or completes it, and nothing in it is named by a
token. Its regions must be [`isequivalent`](@ref) to those of the earlier owner, and the
layer must accept each earlier result in place of the later one (see `aliasable`). The
pass first eliminates within the regions. Among the built-in owners, `core.if`,
`core.block` and `scf.for` qualify. `core.loop`, `core.cfg` and `scf.while` are not
removable because they may not terminate, and `core.try` is not repeatable. A dialect
marks an owner repeatable only if its control decisions, the values it passes into its
regions and its results depend on nothing but its operands and its regions.

A `julia.call` or `julia.invoke` has unknown effects in an IR without `JuliaInfo`, even
if it carries inference flags. With `JuliaInfo`, it needs flags that make it removable,
consistent and effect-free. Only for a `julia.call` can the Julia layer instead prove this
from the callee and operand types (see the Effects section of the passes documentation).
A call that fails these checks also keeps any owner around it from being merged.

Julia operations qualify only when their operands are SSA values or data. A callee
often appears as a global binding such as `Base.add_int`. The Julia layer treats a
binding as data only if it can prove the binding is constant and reads have no
observable effects throughout the IR's world range. Otherwise [`effects`](@ref)
reports a memory read.
"""
function cse!(ir::IR)
    return batch!(ir) do
        cse_region!(ir, ROOT, CSEScope())
    end
end

# Owners are found by structural hash and confirmed with `isequivalent`. Each scope
# pushes onto a bucket and pops what it pushed, in reverse order.
struct CSEScope
    table::Dict{Same, Op}
    added::Vector{Same}
    owners::Dict{UInt, Vector{Op}}
    owners_added::Vector{UInt}
end
CSEScope() = CSEScope(Dict{Same, Op}(), Same[], Dict{UInt, Vector{Op}}(), UInt[])

function cse_region!(ir::IR, r::Region, s::CSEScope)
    mark, owners_mark = length(s.added), length(s.owners_added)
    n = 0
    for op in ops(ir, r)
        if ir.op_regions[op.id] != 0
            for sub in regions(ir, op)
                n += cse_region!(ir, sub, s)
            end
            n += cse_owner!(ir, r, op, s)
            continue
        end
        key = cse_key(ir, op)
        key === nothing && continue
        same = get(s.table, key, nothing)
        if same === nothing
            s.table[key] = op
            r == ROOT || push!(s.added, key)
        elseif !has_token_uses(ir, op)
            replace!(ir, op => results(ir, same))
            n += 1
        end
    end
    while length(s.added) > mark
        delete!(s.table, pop!(s.added))
    end
    while length(s.owners_added) > owners_mark
        pop!(s.owners[pop!(s.owners_added)])
    end
    return n
end

# Return a key only for operations eligible for elimination.
function cse_key(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    isterminator(k) && return nothing
    pure(effects(ir, op)) || return nothing
    return Same((k, Tuple(words(ir, op)), ir.op_attrs[op.id], ir.op_flags[op.id],
                 Tuple(type(ir, v) for v in results(ir, op))))
end

pure(s) = s.removable && s.repeatable && s.memory === :none

function cse_owner!(ir::IR, r::Region, op::Op, s::CSEScope)
    cse_owner_eligible(ir, op) || return 0
    h = same_ir_hash(ir, op)
    bucket = get!(Vector{Op}, s.owners, h)
    for same in bucket
        isequivalent(ir, same, op) || continue
        all(zip(results(ir, op), results(ir, same))) do (old, new)
            aliasable(ir.ext, ir, old, Operand(new))
        end || continue
        replace!(ir, op => results(ir, same))
        return 1
    end
    push!(bucket, op)
    r == ROOT || push!(s.owners_added, h)
    return 0
end

function cse_owner_eligible(ir::IR, op::Op)
    isterminator(ir.op_kind[op.id]) && return false
    ok(x) = pure(effects(ir, x)) && !has_token_uses(ir, x) &&
            (!isterminator(ir.op_kind[x.id]) || stays_inside(ir, x, op))
    good = ok(op)
    for r in regions(ir, op)
        good || break
        walk(x -> good && (good = ok(x)), ir, r)
    end
    return good
end
