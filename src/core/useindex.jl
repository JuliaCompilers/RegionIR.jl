# The use index: for every value, the operand words that use it, as a doubly linked list
# threaded through the words. It is built by one scan on the first query and then kept
# current by every editing primitive, so a read-only client that never asks pays nothing.
# Edge arguments are uses like any other operand. Tokens are indexed separately, by the
# operation they name, so that erasing an operation can tell whether something still
# refers to it.

mutable struct UseIndex
    # per operand word (pool index)
    next::Vector{Int32}
    prev::Vector{Int32}
    owner::Vector{Int32}            # the operation whose word this is, 0 if not indexed
    # per value
    head::Vector{Int32}
    count::Vector{Int32}
    # per operation named by a token: the words holding such tokens
    tokens::Dict{Int32, Vector{Int32}}
end

UseIndex() = UseIndex(Int32[], Int32[], Int32[], Int32[], Int32[], Dict{Int32, Vector{Int32}}())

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
    walk(ir) do op
        base = ir.op_opnd[op.id]
        for k in 1:ir.op_nopnd[op.id]
            link_word!(idx, ir, Int32(base + k), op.id)
        end
    end
    return idx
end

"""Whether `ir` currently maintains a use index."""
has_useindex(ir::IR) = ir.useindex !== nothing

"""Stop maintaining the use index of `ir`; the next query builds it again."""
drop_useindex!(ir::IR) = (ir.useindex = nothing; ir)

function use_of(ir::IR, idx::UseIndex, p::Int32)
    op = idx.owner[p]
    return Use(Op(op), p - ir.op_opnd[op])
end

"""
    uses(ir, v) -> Vector{Use}

Every occurrence of `v` as an operand, edge arguments included: `f(x, x)` uses `x` twice.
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

The distinct operations that use `v`.
"""
function users(ir::IR, v::Value)
    out = Op[]
    for u in uses(ir, v)
        u.op in out || push!(out, u.op)
    end
    return out
end

"""The number of uses of `v`."""
function nuses(ir::IR, v::Value)
    idx = useindex!(ir)
    grow!(idx, ir)
    return Int(idx.count[v.id])
end

"""The operand words that hold a token naming `op`."""
function token_uses(ir::IR, op::Op)
    idx = useindex!(ir)
    return [use_of(ir, idx, p) for p in get(idx.tokens, op.id, Int32[])]
end

"""
    check_useindex(ir) -> Vector{String}

Compare the maintained use index with a fresh scan; returns the differences. For tests.
"""
function check_useindex(ir::IR)
    has_useindex(ir) || return String[]
    fresh = Dict{Value, Set{Use}}()
    toks = Dict{Op, Set{Use}}()
    walk(ir) do op
        for (k, o) in enumerate(all_operands(ir, op))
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
