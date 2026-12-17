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
removed. The kind, operands, attributes, flags and result types must all match by
`===`.

An operation is visible to later operations in its region and their nested regions.
For example, a result computed in one arm of an `if` is unavailable in the other arm
and after the `if`. The pass never removes a region owner, a terminator or an operation
named by a token.

[`effects`](@ref) must mark each candidate as removable, repeatable and free of memory
accesses. This applies to custom dialects and to imported Julia IR.

Julia operations qualify only when their operands are SSA values or data. A callee
often appears as a global binding such as `Base.add_int`. The Julia layer treats a
binding as data only if it can prove the binding is constant and reads have no
observable effects throughout the IR's world range. Otherwise [`effects`](@ref)
reports a memory read.
"""
function cse!(ir::IR)
    return batch!(ir) do
        cse_region!(ir, ROOT, Dict{Same, Op}(), Same[])
    end
end

function cse_region!(ir::IR, r::Region, table::Dict{Same, Op}, added::Vector{Same})
    mark = length(added)
    n = 0
    for op in ops(ir, r)
        if ir.op_regions[op.id] != 0
            for sub in regions(ir, op)
                n += cse_region!(ir, sub, table, added)
            end
            continue
        end
        key = cse_key(ir, op)
        key === nothing && continue
        same = get(table, key, nothing)
        if same === nothing
            table[key] = op
            r == ROOT || push!(added, key)
        elseif !has_token_uses(ir, op)
            replace!(ir, op => results(ir, same))
            n += 1
        end
    end
    while length(added) > mark
        delete!(table, pop!(added))
    end
    return n
end

# Return a key only for operations eligible for elimination.
function cse_key(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    isterminator(k) && return nothing
    s = effects(ir, op)
    s.removable && s.repeatable && s.memory === :none || return nothing
    return Same((k, Tuple(words(ir, op)), ir.op_attrs[op.id], ir.op_flags[op.id],
                 Tuple(type(ir, v) for v in results(ir, op))))
end
