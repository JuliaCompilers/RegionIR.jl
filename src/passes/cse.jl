# Common-subexpression elimination over any IR whose kinds describe their effects
# (`register_kind!`'s summary), after LLVM's EarlyCSE and MLIR's CSE: one walk in
# program order keeps a table of the operations seen so far, keyed by what they compute,
# and an operation that computes the same as one in the table is replaced by it. Lexical
# visibility (PLAN §3.5) makes an operation visible to the rest of its region and to the
# regions nested in it, so each region extends a copy of its owner's table: what one arm
# of an `if` computes is not visible to the other, nor after the `if`.
#
# An operation qualifies when its kind says it is removable and repeatable and touches no
# memory, so the earlier one gives the same result and the later one can go, and when
# it owns no regions, is not a terminator and no token names it. It computes the same as
# another operation of its kind with the same operands, attributes and result types.
# Everything compares by identity (`===`: literals are interned so); a binding may change
# between the two, and an expression Julia evaluates in place of an argument is
# evaluated where it is used, so an operation with either operand is left alone.

# A key compared by `===`, as the operands are: `isequal` would merge attributes or types
# that differ (`1` and `1.0`).
struct Same
    x::Any
end
Base.:(==)(a::Same, b::Same) = a.x === b.x
Base.hash(a::Same, h::UInt) = hash(objectid(a.x), h)

"""
    cse!(ir) -> Int

Replace each operation that computes the same as an operation visible before it, and
touches no memory, by that operation (see the top of `src/passes/cse.jl`). Returns how
many operations went.
"""
function cse!(ir::IR)
    n = Ref(0)
    batch!(() -> cse_region!(ir, ROOT, Dict{Same, Op}(), n), ir)
    return n[]
end

function cse_region!(ir::IR, r::Region, outer::Dict{Same, Op}, n::Ref{Int})
    table = copy(outer)
    for op in collect(ops(ir, r))
        if ir.op_regions[op.id] != 0
            foreach(sub -> cse_region!(ir, sub, table, n), regions(ir, op))
            continue
        end
        key = cse_key(ir, op)
        key === nothing && continue
        same = get(table, key, nothing)
        if same === nothing
            table[key] = op
        elseif isempty(token_uses(ir, op))
            replace_uses!(ir, (v => w for (v, w) in zip(results(ir, op), results(ir, same)))...)
            erase!(ir, op)
            n[] += 1
        end
    end
end

# What `op` computes, if it qualifies; else `nothing`.
function cse_key(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    isterminator(k) && return nothing
    s = effect_summary(ir, op)
    s.removable && s.repeatable && s.memory === :none || return nothing
    os = operands(ir, op)
    all(o -> evaluated_once(ir, o), os) || return nothing
    return Same((k, Tuple(os), ir.op_attrs[op.id], Tuple(type(ir, v) for v in results(ir, op))))
end
