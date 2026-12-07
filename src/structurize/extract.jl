# Loop-continuation extraction (PLAN §3.5, §3.8 step 3), for IR in the `:exits` profile.
#
# The exits lift places a block by the dominator tree, so code that follows a loop in the
# source sits inside the loop's region when the loop header dominates it: the tail after
# a merge `block` that the loop's exits break to, or an `if` arm that leaves the loop.
# Such code runs once, not repeatedly; the natural loop (`natural_loop`) excludes it.
# This pass moves it after the loop, for consumers that want conventional loops:
#
#     loop %i {                              %r = loop %i {
#       (%a): ...                              (%a): ...
#       %r = block {                             if %c { break #loop(%x) } else { yield }
#         if %c { break #block(%x) } ...         if %d { break #loop(%y) } else { yield }
#         if %d { break #block(%y) } ...         continue %a2
#         continue %a2                         }
#       }                            =>      %s = f(%r)
#       %s = f(%r)                           return %s
#       return %s
#     }
#     unreachable
#
# A *piece* is the operations of one region inside the loop, from the first that
# control reaches but that is not in the natural loop to the region's end, where the
# operation before it, or else the region's owner, is in the natural loop: one subtree of
# the dominator tree, entered only where its first operation is. A lone terminator (a
# `return %x`, a `break` to an enclosing label, or a `yield` that enters a piece) is an
# exit or an edge with no code of its own, not a piece. A piece is a *continuation* if
# control reaches a transfer in it out of the loop: a `return`, or an exit to an
# operation enclosing the loop. The other pieces stay where they are and do not count:
# those that only enter another piece (an exit arm computing the value it carries to a
# merge) and those that never leave (code that throws a `BoundsError`, ending in
# `unreachable`).
#
# A loop with exactly one continuation has it extracted: the continuation follows the
# loop instead of the `unreachable` there, the loop's results are the values defined
# inside the loop that it reads (its uses read the results instead), and its entry
# becomes a `break` to the loop carrying them. If the operation before it is a `block`,
# the `break`s and the `yield` that complete the block break to the loop instead, each
# carrying its own values for the block's results (which the loop adopts, keeping their
# ids), and the block is dissolved into its region. Otherwise the region ends in that
# `break`. A `break` to the loop later counts as entering its continuation, so running
# the pass again changes nothing.
#
# Loops are visited outermost first, so a piece that leaves several nested loops is
# moved once, after the outermost of them that it does not continue.
#
# Not done yet: a loop with several continuations (they would need a label per
# continuation around the loop, or cloning of shared code) is left as it is.

"""
    extract_continuations!(ir) -> Vector{Pair{Op, Symbol}}

Move the unique continuation out of each `loop` of `ir` (see the top of
`src/structurize/extract.jl`): code inside the loop's region that runs after the loop
rather than as part of it, and that leaves it (by `return` or an exit to an enclosing
operation). Code that never leaves (that ends in `unreachable`), code that only computes
what an exit carries to the continuation, and exits with no code of their own (a
`return %x`, a `break` to an enclosing label) stay where they are.
Returns each loop, outermost first, with what happened to it:

- `:extracted`: its continuation now follows it, entered by `break`s from the loop that
  carry the values the continuation reads from inside the loop; the loop may still
  have other exits, such as a `return %x`;
- `:none`: it has no continuation (whether or not it completes);
- `:several`: it has more than one, and is left as it is;
- `:unsupported`: it has one, which cannot be moved: the loop completes already (or is
  not followed by an `unreachable` that nothing names by token), the continuation
  transfers to an operation inside the loop, or a `break` to the loop would have to
  leave an operation that cannot be left that way.

For IR in the `:exits` profile, which it keeps. Like the lifts, it moves operations
between regions and relies on the core's rules for where they may be: an operation
whose kind's own `check` (see [`register_kind!`](@ref)) depends on its parent may not
be in a continuation or directly in the label before it. The use index is dropped and
listeners hear `:restructured` if anything moved.
"""
function extract_continuations!(ir::IR)
    check_idle(ir)
    loops = Op[]
    walk(op -> ir.op_kind[op.id] == K_LOOP && push!(loops, op), ir)
    out = Pair{Op, Symbol}[]
    changed = false
    named = nothing
    try
        for lp in loops
            outcome, piece, live = continuation(ir, lp)
            if outcome === :extracted
                named === nothing && (named = token_named(ir))
                nx = next_op(ir, lp)
                nx === nothing || !(nx in named) || (outcome = :unsupported)
            end
            if outcome === :extracted
                if !changed
                    drop_useindex!(ir)
                    empty!(ir.domcache)
                    ir.sealing += 1         # hold back the events of half-done edits
                    changed = true
                end
                extract!(ir, lp, piece, live, named)
            end
            push!(out, lp => outcome)
        end
    finally
        if changed
            ir.sealing -= 1
            empty!(ir.pending)
        end
    end
    changed && notify!(ir, :restructured, NO_OP)
    return out
end

# What to do with loop `lp`: the outcome, and for `:extracted` the first operation of
# its continuation and the values it reads from inside the loop.
function continuation(ir::IR, lp::Op)
    reached, natural = loop_reach(ir, lp)
    isempty(natural) && return :none, NO_OP, Value[]    # it never repeats
    body = only(regions(ir, lp))
    found = NO_OP
    several = false
    walk(ir, body) do op
        (op in reached && !(op in natural)) || return
        p = prev_op(ir, op)
        p === nothing || p in natural || return
        o = owner(ir, ir.op_parent[op.id])
        o == lp || o in natural || return
        # a lone terminator is an exit or an edge into a piece, not code of its own
        isterminator(ir.op_kind[op.id]) && return
        leaves_loop(ir, lp, piece_ops(ir, op), reached) || return
        found == NO_OP ? (found = op) : (several = true)
    end
    found == NO_OP && return :none, NO_OP, Value[]
    several && return :several, NO_OP, Value[]
    extractable(ir, lp, found) || return :unsupported, NO_OP, Value[]
    live = live_in(ir, lp, found)
    all(v -> carriable(ir.ext, ir, v), live) || return :unsupported, NO_OP, Value[]
    return :extracted, found, live
end

# The operations of the piece that starts at `p0`, with everything nested in them.
function piece_ops(ir::IR, p0::Op)
    inside = Set{Op}()
    cur = p0
    while cur !== nothing
        push!(inside, cur)
        for r in regions(ir, cur)
            walk(o -> push!(inside, o), ir, r)
        end
        cur = next_op(ir, cur)
    end
    return inside
end

# The operation whose entry or completion `t` is (`nothing` for the function's exit).
target_op(ir::IR, t::Target) = isentry(t) ? owner(ir, entry_region(t)) :
                               iscompletion(t) ? completed_op(t) : nothing

# Whether one of the operations `inside` (a piece of `lp`'s region) that control
# `reached` transfers out of the loop: to the function's exit, or to an operation
# enclosing the loop. Its other transfers stay in the piece, enter another piece, or
# complete the loop, which enters the continuation extracted already.
function leaves_loop(ir::IR, lp::Op, inside::Set{Op}, reached::Set{Op})
    body = only(regions(ir, lp))
    for op in inside
        op in reached && isterminator(ir.op_kind[op.id]) && isexplicit(ir, op) || continue
        for e in edges(ir, op)
            o = target_op(ir, target(ir, e))
            o == lp && continue
            (o === nothing || !encloses(ir, body, ir.op_parent[o.id])) && return true
        end
    end
    return false
end

"""
    carriable(ext, ir, v::Value) -> Bool

Asked, of the layer whose data `ir.ext` is, before a pass makes `v` reach some of its
uses through a control transfer (as an edge argument, the uses reading the result or
region argument it binds): whether those uses may read it that way. The core allows
every value.
"""
carriable(@nospecialize(ext), ir::IR, v::Value) = true

# The owners of regions that any exit may end, and that a `break` may leave.
const BREAKABLE = (K_IF, K_BLOCK, K_LOOP)

function extractable(ir::IR, lp::Op, p0::Op)
    # the loop must not complete, so that its completion can enter the piece
    isempty(results(ir, lp)) || return false
    nx = next_op(ir, lp)
    nx !== nothing && ir.op_kind[nx.id] == K_UNREACHABLE || return false
    # whatever the piece ends in will end the loop's region
    o = owner(ir, ir.op_parent[lp.id])
    o === nothing || ir.op_kind[o.id] in BREAKABLE || return false
    body = only(regions(ir, lp))
    completes = false
    walk(ir, body) do op
        isterminator(ir.op_kind[op.id]) && isexplicit(ir, op) || return
        any(e -> target(ir, e) == completion(lp), edges(ir, op)) && (completes = true)
    end
    completes && return false
    # what the piece transfers to, even where control does not reach, must be in the
    # piece or enclose the loop, so that it is still in scope after the loop
    inside = piece_ops(ir, p0)
    for op in inside
        isterminator(ir.op_kind[op.id]) || continue
        if isexplicit(ir, op)
            for e in edges(ir, op)
                o = target_op(ir, target(ir, e))
                o === nothing || o in inside ||
                    o != lp && !encloses(ir, body, ir.op_parent[o.id]) || return false
            end
        else
            o = owner(ir, ir.op_parent[op.id])
            o === nothing || o in inside || return false
        end
    end
    r = ir.op_parent[p0.id]
    while true
        o = owner(ir, r)
        o == lp && break
        ir.op_kind[o.id] in BREAKABLE || return false
        r = ir.op_parent[o.id]
    end
    return true
end

# Move the piece that starts at `p0` after `lp`, as the top of this file describes.
function extract!(ir::IR, lp::Op, p0::Op, live::Vector{Value}, named::Set{Op})
    r = ir.op_parent[p0.id]
    piece = Op[]
    cur = p0
    while cur !== nothing
        push!(piece, cur)
        cur = next_op(ir, cur)
    end
    inside = piece_ops(ir, p0)
    q = prev_op(ir, p0)
    # A label is dissolved if its body ends in a `yield` or an exit, the transfers this
    # rewrites; it is kept if something names it, or its `yield`, by token.
    dissolve = q !== nothing && ir.op_kind[q.id] == K_BLOCK && !(q in named)
    if dissolve
        t = terminator(ir, only(regions(ir, q)))
        (t !== nothing && (ir.op_kind[t.id] == K_YIELD || isexplicit(ir, t)) &&
         !(t in named)) || (dissolve = false)
    end

    loc = ir.op_loc[p0.id]
    if dissolve
        # each transfer that completes `q` breaks to the loop, with its values for `q`'s
        # results and the other values the piece reads
        qres = Dict(v => k for (k, v) in enumerate(results(ir, q)))
        args_for(vals) = Operand[haskey(qres, v) ? vals[qres[v]] : Operand(v) for v in live]
        qbody = only(regions(ir, q))
        transfers = Op[]
        walk(ir, qbody) do op
            k = ir.op_kind[op.id]
            if k == K_BREAK && target(ir, only(edges(ir, op))) == completion(q)
                push!(transfers, op)
            elseif k == K_YIELD && ir.op_parent[op.id] == qbody
                push!(transfers, op)
            end
        end
        for t in transfers
            if ir.op_kind[t.id] == K_BREAK
                e = only(edges(ir, t))
                ir.edge_target[edge_row(ir, e)] = completion(lp)
                set_words!(ir, t, args_for(collect(arguments(ir, e))), [length(live)])
            else
                vals = collect(operands(ir, t))
                tr = ir.op_parent[t.id]
                tloc, tflags = ir.op_loc[t.id], ir.op_flags[t.id]
                unlink!(ir, t)
                kill!(ir, t)
                add!(Builder(ir, at_end(tr)), K_BREAK;
                     edges = ((completion(lp), args_for(vals)),), loc = tloc, flags = tflags)
            end
        end
        # the loop adopts the results of `q` that the piece reads; the others are unused
        for v in results(ir, q)
            v in live || (ir.val_def[v.id] = 0)
        end
        ir.op_nres[q.id] = 0
    end

    # the loop's results, and the piece reading them
    subst = Dict{Value, Operand}()
    base = Int32(length(ir.results))
    for (k, v) in enumerate(live)
        if dissolve && ir.val_def[v.id] == q.id
            push!(ir.results, v)
            ir.val_def[v.id] = lp.id
            ir.val_index[v.id] = k
        else
            w = new_value!(ir, ir.val_type[v.id], lp.id, k)
            push!(ir.results, w)
            subst[v] = Operand(w)
        end
    end
    ir.op_res[lp.id] = base
    ir.op_nres[lp.id] = length(live)
    if !isempty(subst)
        for op in inside
            b = ir.op_opnd[op.id]
            for i in 1:ir.op_nopnd[op.id]
                o = ir.operands[b + i]
                isvalue(o) && haskey(subst, value(o)) && (ir.operands[b + i] = subst[value(o)])
            end
        end
    end

    # the piece follows the loop, in place of the `unreachable` there
    u = next_op(ir, lp)
    unlink!(ir, u)
    kill!(ir, u)
    outer = ir.op_parent[lp.id]
    for op in piece
        unlink!(ir, op)
        link!(ir, op, at_end(outer))
    end

    # and the region it left ends in the loop's exit
    if dissolve
        for op in collect(ops(ir, only(regions(ir, q))))
            unlink!(ir, op)
            link!(ir, op, before(q))
        end
        unlink!(ir, q)
        kill!(ir, q)
    else
        add!(Builder(ir, at_end(r)), K_BREAK; edges = ((completion(lp), Operand[Operand(v) for v in live]),),
             loc)
    end
    return nothing
end

# The values the piece that starts at `p0` reads from inside `lp`, in the order it first
# reads them.
function live_in(ir::IR, lp::Op, p0::Op)
    body = only(regions(ir, lp))
    inside = piece_ops(ir, p0)
    function defined_inside(v::Value)
        d = ir.val_def[v.id]
        d > 0 && Op(d) in inside && return false
        d < 0 && (o = owner(ir, Region(-d)); o !== nothing && o in inside) && return false
        return encloses(ir, body, def_region(ir, v))
    end
    live = Value[]
    seen = Set{Value}()
    cur = p0
    while cur !== nothing
        for op in preorder(ir, cur), o in all_operands(ir, op)
            isvalue(o) || continue
            v = value(o)
            v in seen && continue
            push!(seen, v)
            defined_inside(v) && push!(live, v)
        end
        cur = next_op(ir, cur)
    end
    return live
end

# The operations that a token operand names.
function token_named(ir::IR)
    named = Set{Op}()
    for id in 1:nops(ir)
        ir.op_kind[id] == NO_KIND && continue
        base = ir.op_opnd[id]
        for i in 1:ir.op_nopnd[id]
            o = ir.operands[base + i]
            istoken(o) && push!(named, token(o))
        end
    end
    return named
end

# `op` and the operations nested in it, in preorder.
function preorder(ir::IR, op::Op)
    out = Op[op]
    for r in regions(ir, op)
        walk(o -> push!(out, o), ir, r)
    end
    return out
end
