# Recover if/else statements in the `:exits` profile for C-like emitters.
#
# The exits lift uses guards. Each guard is a resultless `if` with no `break`
# targeting it. One arm contains only a `yield`. The other (the open arm)
# ends in a different terminator. Moving the code after the guard into the
# empty arm can turn a forward jump to a merge into an ordinary `yield`.
#
#     %r = block {                               %r = if %c {
#       if %c { A; break #blk(%v) } { yield }        A; yield %v
#       B                                 =>     } {
#       yield %w                                     B; yield %w
#     }                                          }
#
# A `break` can become a `yield` if it reaches its target through only open
# arms of guards. Match each guard's results to the target's and end the
# enclosing region with a `yield` of those results. Completing the guard now
# completes the target. Convert a `break` at the end of the open arm directly.
# Retarget deeper ones to the guard and repeat inside that arm.
#
# Visit guards from last to first. This moves each suffix once and turns a
# sequence of guards into an else-if chain. Definitions in a suffix move with
# all their uses, and earlier definitions still dominate the moved code.
#
# A token can pin a `break` to its target, a `yield` to its owner or a `block`
# in place. Preserve those relationships throughout the rewrite.

const IFELSE_OWNERS = (K_IF, K_BLOCK, K_LOOP)
const IFELSE_TERMINATORS = (K_YIELD, K_BREAK, K_CONTINUE, K_RETURN, K_UNREACHABLE)

"""
    form_ifelse!(ir) -> Int

Replace guards in `:exits` IR with `if`/`else` where this removes a `break`.
For example, a guard `if %c { ...; break #b(%v) } else { yield }` followed by
the rest of block `#b` becomes `if %c { ...; yield %v } else { rest }`.
The `if` takes over the block's results when the block can be removed.
The pass handles nested guards and turns successive guards into else-if chains.

Use this pass for targets such as C, where a `break` to a block or `if`
requires a forward `goto`. For Wasm and MLIR, the extra nesting offers no
benefit. Some jumps remain, including exits across loops and merges where
eliminating the jump would require duplicating code.

The pass preserves `:exits` and has no effect on `:single_exit` IR. It skips
the entire function if any operation has a custom `check`, if any region
owner is outside `if`, `block` and `loop`, or if any terminator is outside
`yield`, `break`, `continue`, `return` and `unreachable`.

Return the number of `break` operations replaced by `yield`. Zero means `ir`
is unchanged.
"""
function form_ifelse!(ir::IR)
    blocks = Op[]
    breaks = Dict{Op, Vector{Op}}()     # the `break`s to each operation
    foreign = false
    walk(ir) do op
        k = ir.op_kind[op.id]
        if k == K_BLOCK
            push!(blocks, op)
        elseif k == K_BREAK
            t = ir.edge_target[edge_row(ir, Edge(op, 1))]
            iscompletion(t) && push!(get!(Vector{Op}, breaks, completed_op(t)), op)
        elseif kindinfo(k).check !== nothing || ownsregions(k) && !(k in IFELSE_OWNERS) ||
               isterminator(k) && !(k in IFELSE_TERMINATORS)
            foreign = true
        end
    end
    (foreign || isempty(breaks)) && return 0
    F = IfElse(ir, breaks, token_targets(ir), Dict{Op, Region}(), 0)
    batch!(ir) do
        # Removing an inner block can expose a convertible outer break.
        for blk in Iterators.reverse(blocks)
            bs = get(breaks, blk, nothing)
            bs === nothing || isempty(bs) || form_block!(F, blk, bs)
        end
    end
    return F.converted
end

mutable struct IfElse
    ir::IR
    breaks::Dict{Op, Vector{Op}}
    named::Set{Op}                  # operations referenced by tokens
    open::Dict{Op, Region}          # cached open arm, or NO_REGION for non-guards
    converted::Int
end

# A token referencing the lone `yield` prevents us from removing it.
function open_arm(F::IfElse, op::Op)
    ir = F.ir
    ir.op_kind[op.id] == K_IF || return NO_REGION
    return get!(F.open, op) do
        ir.op_nres[op.id] == 0 && !any(b -> isalive(ir, b) && breaks_to(ir, b, op),
                                       get(F.breaks, op, Op[])) || return NO_REGION
        a, b = regions(ir, op)
        lone(r) = (f = ir.reg_first[r.id]; f != 0 && f == ir.reg_last[r.id] &&
                   ir.op_kind[f] == K_YIELD && ir.op_nopnd[f] == 0 && !(Op(f) in F.named))
        ends_open(r) = (l = ir.reg_last[r.id]; l != 0 && isterminator(ir.op_kind[l]) &&
                        ir.op_kind[l] != K_YIELD)
        lone(b) && ends_open(a) && return a
        lone(a) && ends_open(b) && return b
        return NO_REGION
    end
end

breaks_to(ir::IR, b::Op, op::Op) = ir.edge_target[edge_row(ir, Edge(b, 1))] == completion(op)

the_other(ir::IR, op::Op, r::Region) = (rs = regions(ir, op); rs[1] == r ? rs[2] : rs[1])

# Remove the block if every remaining break can target the outermost `if`.
# Then process nested guards in the open arms.
function form_block!(F::IfElse, blk::Op, bs::Vector{Op})
    ir = F.ir
    work = Tuple{Region, Op, Vector{Op}}[]
    r = region(ir, blk, :body)
    outer, residual, pinned = form_region!(F, r, blk, bs, work)
    if outer != NO_OP && !pinned && !(blk in F.named) && !any(in(F.named), residual)
        for b in residual
            retarget!(F, b, outer)
        end
        dissolve!(F, blk, outer)
    end
    while !isempty(work)
        r, x, bs = pop!(work)
        form_region!(F, r, x, bs, work)
    end
end

# Rewrite guards containing convertible breaks to `x` in its region `r`.
# Return the outermost rewritten `if` (or NO_OP), the remaining breaks to
# `x` inside rewritten guards and whether any remain outside.
function form_region!(F::IfElse, r::Region, x::Op, bs::Vector{Op},
                      work::Vector{Tuple{Region, Op, Vector{Op}}})
    ir = F.ir
    # Moving the suffix changes which operation its `yield` completes.
    # A token referencing that `yield` requires the original owner.
    t = last_op(ir, r)
    t !== nothing && ir.op_kind[t.id] == K_YIELD && t in F.named && return NO_OP, Op[], true
    # Group breaks by their enclosing operation in `r` and record eligibility.
    under = Dict{Op, Vector{Pair{Op, Bool}}}()
    guards = Set{Op}()
    for b in bs
        ok = !(b in F.named)
        top = b
        q = ir.op_parent[b.id]
        while q != r
            o = owner(ir, q)
            ok = ok && open_arm(F, o) == q
            top = o
            q = ir.op_parent[o.id]
        end
        push!(get!(Vector{Pair{Op, Bool}}, under, top), b => ok)
        ok && top != b && push!(guards, top)
    end
    isempty(guards) && return NO_OP, Op[], true

    residual = Op[]
    outer = NO_OP
    seen = Op[]         # suffix since the last guard rewritten
    cur = last_op(ir, r)
    while cur !== nothing
        prev = prev_op(ir, cur)
        if cur in guards
            inner = rewrite_guard!(F, r, x, cur)
            mine = Op[]
            for (b, ok) in get(under, cur, Pair{Op, Bool}[])
                if !ok
                    push!(residual, b)
                elseif ir.op_parent[b.id] == inner
                    to_yield!(F, b)
                else
                    retarget!(F, b, cur)
                    push!(mine, b)
                end
            end
            isempty(mine) || push!(work, (inner, cur, mine))
            # A break ending the moved suffix now ends the other arm of `cur`.
            for op in seen, (b, _) in get(under, op, Pair{Op, Bool}[])
                b == op && !(b in F.named) ? to_yield!(F, b) : push!(residual, b)
            end
            empty!(seen)
            outer = cur
        else
            push!(seen, cur)
        end
        cur = prev
    end
    pinned = any(op -> haskey(under, op), seen)
    return outer, residual, pinned
end

# Return the open arm so the caller can process nested guards.
function rewrite_guard!(F::IfElse, r::Region, x::Op, g::Op)
    ir = F.ir
    open = open_arm(F, g)
    other = the_other(ir, g, open)
    foreach(v -> add_slot!(ir, completion(g), type(ir, v)), results(ir, x))
    delete!(F.open, g)  # A rewritten resultless `if` can itself be a guard.
    discard!(ir, Op(ir.reg_first[other.id]))
    move_ops!(ir, next_op(ir, g), nothing, Builder(ir, at_end(other)))
    emit!(Builder(ir, at_end(r)), K_YIELD, Any[v for v in results(ir, g)];
          loc = ir.op_loc[g.id])
    return open
end

function retarget!(F::IfElse, b::Op, to::Op)
    retarget!(F.ir, Edge(b, 1), completion(to))
    push!(get!(Vector{Op}, F.breaks, to), b)
end

# The break already ends a region of its target, so a yield has the same effect.
function to_yield!(F::IfElse, b::Op)
    ir = F.ir
    args = Any[edge_words(ir, Edge(b, 1))...]
    r = ir.op_parent[b.id]
    loc, flags = ir.op_loc[b.id], ir.op_flags[b.id]
    discard!(ir, b)
    emit!(Builder(ir, at_end(r)), K_YIELD, args; loc, flags)
    F.converted += 1
end

# Inline the block and give `outer` the block's result IDs. The final `yield`
# only forwards those results.
function dissolve!(F::IfElse, blk::Op, outer::Op)
    ir = F.ir
    r = region(ir, blk, :body)
    n = length(results(ir, blk))
    swap_bindings!(ir, completion(blk), 1:n, completion(outer), 1:n)
    discard!(ir, terminator(ir, r))
    move_ops!(ir, first_op(ir, r), nothing, Builder(ir, before(blk)))
    discard!(ir, blk)
end
