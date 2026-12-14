# Thread a doubly linked list of operand words through the uses of each value, including
# edge arguments. Build the index on demand in a single scan, then update it on each edit.
# A separate table maps an operation to tokens that name it, so erasure can check for
# outstanding references.

function grow!(idx::UseIndex, ir::IR)
    n = length(ir.operands)
    if length(idx.next) < n
        m = max(n, 2 * length(idx.next))
        for v in (idx.next, idx.prev, idx.owner)
            old = length(v)
            resize!(v, m)
            fill!(view(v, old+1:m), 0)
        end
    end
    nv = nvalues(ir)
    if length(idx.head) < nv
        m = max(nv, 2 * length(idx.head))
        for v in (idx.head, idx.count)
            old = length(v)
            resize!(v, m)
            fill!(view(v, old+1:m), 0)
        end
    end
    return idx
end

function link_word!(idx::UseIndex, ir::IR, p::Int32, op::Int32)
    idx.owner[p] = op
    o = ir.operands[p]
    if isvalue(o)
        v = payload(o)
        h = idx.head[v]
        idx.next[p] = h
        idx.prev[p] = 0
        h == 0 || (idx.prev[h] = p)
        idx.head[v] = p
        idx.count[v] += Int32(1)
    elseif istoken(o)
        push!(get!(Vector{Int32}, idx.tokens, payload(o)), p)
    end
end

function unlink_word!(idx::UseIndex, ir::IR, p::Int32)
    idx.owner[p] == 0 && return
    idx.owner[p] = 0
    o = ir.operands[p]
    if isvalue(o)
        v = payload(o)
        n, pr = idx.next[p], idx.prev[p]
        pr == 0 ? (idx.head[v] = n) : (idx.next[pr] = n)
        n == 0 || (idx.prev[n] = pr)
        idx.next[p] = idx.prev[p] = 0
        idx.count[v] -= Int32(1)
    elseif istoken(o)
        ws = idx.tokens[payload(o)]
        deleteat!(ws, findfirst(==(p), ws))
        isempty(ws) && delete!(idx.tokens, payload(o))
    end
end

# Add or remove every operand word of `op`.
function index_op!(ir::IR, op::Op)
    idx = ir.useindex
    idx === nothing && return
    grow!(idx, ir)
    base = ir.op_opnd[op.id]
    for k in 1:ir.op_nopnd[op.id]
        link_word!(idx, ir, Int32(base + k), op.id)
    end
end
function unindex_op!(ir::IR, op::Op)
    idx = ir.useindex
    idx === nothing && return
    base = ir.op_opnd[op.id]
    for k in 1:ir.op_nopnd[op.id]
        unlink_word!(idx, ir, Int32(base + k))
    end
end

"""Build the use index of `ir` if it does not have one yet, and return it."""
function useindex!(ir::IR)
    idx = ir.useindex
    idx === nothing || return idx
    idx = UseIndex()
    ir.useindex = idx
    grow!(idx, ir)
    # every live operation, linked or not
    for id in Int32(1):Int32(nops(ir))
        ir.op_kind[id] == NO_KIND && continue
        base = ir.op_opnd[id]
        for k in 1:ir.op_nopnd[id]
            link_word!(idx, ir, Int32(base + k), id)
        end
    end
    return idx
end

function use_of(ir::IR, idx::UseIndex, p::Int32)
    op = idx.owner[p]
    return Use(Op(op), p - ir.op_opnd[op])
end

"""
    uses(ir, v) -> Vector{Use}

Return every occurrence of `v` as an operand, including edge arguments.
For example, `f(x, x)` uses `x` twice.

The first call to `uses`, [`users`](@ref), [`nuses`](@ref) or [`token_uses`](@ref) builds
the use index in one scan. Every edit keeps it current. Each `Use` names a position that
expires when the operand list changes. Keep the operation or value and query it again
after an edit.

Tokens refer to operations and appear only in [`token_uses`](@ref).
"""
function uses(ir::IR, v::Value)
    idx = useindex!(ir)
    grow!(idx, ir)
    out = Use[]
    p = idx.head[v.id]
    while p != 0
        push!(out, use_of(ir, idx, p))
        p = idx.next[p]
    end
    return out
end

"""
    users(ir, v) -> Vector{Op}

Return the distinct operations that use `v` (see [`uses`](@ref)). A terminator counts once
even if several of its edges carry `v`.
"""
function users(ir::IR, v::Value)
    idx = useindex!(ir)
    grow!(idx, ir)
    out = Op[]
    p = idx.head[v.id]
    while p != 0
        push!(out, Op(idx.owner[p]))
        p = idx.next[p]
    end
    # Deduplicate small lists in place. Switch to a set for larger lists.
    return length(out) <= 16 ? unique_small!(out) : unique!(out)
end

function unique_small!(xs::Vector)
    n = 0
    for i in eachindex(xs)
        x = xs[i]
        any(j -> xs[j] == x, 1:n) && continue
        xs[n += 1] = x
    end
    return resize!(xs, n)
end

"""
    nuses(ir, v) -> Int

Count all occurrences of `v` as an operand (see [`uses`](@ref)).
"""
function nuses(ir::IR, v::Value)
    idx = useindex!(ir)
    grow!(idx, ir)
    return Int(idx.count[v.id])
end

"""
    token_uses(ir, op) -> Vector{Use}

Return all operands that name `op` by token, such as a `pop_exception` naming its `try` or
an ordering token in a consumer dialect. These references can prevent erasure or
replacement even when no one uses the results of `op` (see [`uses`](@ref)).
"""
function token_uses(ir::IR, op::Op)
    idx = useindex!(ir)
    return Use[use_of(ir, idx, p) for p in get(idx.tokens, op.id, ())]
end

has_token_uses(ir::IR, op::Op) = haskey(useindex!(ir).tokens, op.id)

"""
    check_useindex(ir) -> Vector{String}

Return discrepancies between the maintained index and a fresh scan. Used in tests.
"""
function check_useindex(ir::IR)
    ir.useindex === nothing && return String[]
    fresh = Dict{Value, Set{Use}}()
    toks = Dict{Op, Set{Use}}()
    for id in Int32(1):Int32(nops(ir))
        ir.op_kind[id] == NO_KIND && continue
        op = Op(id)
        for (k, o) in enumerate(all_words(ir, op))
            if isvalue(o)
                push!(get!(Set{Use}, fresh, value(o)), Use(op, k))
            elseif istoken(o)
                push!(get!(Set{Use}, toks, token(o)), Use(op, k))
            end
        end
    end
    problems = String[]
    for id in 1:nvalues(ir)
        v = Value(Int32(id))
        isalive(ir, v) || continue
        want = get(fresh, v, Set{Use}())
        got = Set(uses(ir, v))
        got == want || push!(problems, "$v: index has $(sort!(collect(got); by = u -> (u.op.id, u.index))), scan has $(sort!(collect(want); by = u -> (u.op.id, u.index)))")
        nuses(ir, v) == length(want) || push!(problems, "$v: count $(nuses(ir, v)) for $(length(want)) uses")
    end
    for id in union(keys(ir.useindex.tokens), (op.id for op in keys(toks)))
        op = Op(id)
        Set(token_uses(ir, op)) == get(toks, op, Set{Use}()) ||
            push!(problems, "tokens naming $op differ")
    end
    return problems
end
