# If/else recovery (PLAN §3.8 step 3), for IR in the `:exits` profile, for consumers that
# print C-like structured code.
#
# The exits lift writes a conditional branch in guard form: one edge in an `if` whose
# other arm is an empty `yield`, the other edge after the `if`. Where the nested edge
# goes to a merge, it ends in a `break` to the merge's `block`, which C can only spell as
# a forward `goto`. This pass moves the code after such a guard into its empty arm:
#
#     %r = block {                               %r = if %c {
#       if %c { A; break #blk(%v) } { yield }        A; yield %v
#       B                                 =>     } {
#       yield %w                                     B; yield %w
#     }                                          }
#
# A *guard* is an `if` without results whose one arm is a lone `yield` and whose other
# arm (its *open* arm) ends in another terminator, with nothing breaking to the `if`: its
# open arm never completes it. A `break` to X is *convertible* if every operation between
# it and X's region is a guard and it lies in that guard's open arm.
#
# For each region R of an owner X (a `block`, or an `if` this pass made) and each guard I
# in R that holds a convertible `break` to X, the rest of R (its terminator included)
# moves to the end of I's lone-`yield` arm in place of the `yield`, I gets results of
# X's result types, and R ends in `yield X(I's results)`. Completing I now completes X,
# so the `break`s to X in the open arm complete I instead: the one that ends the arm
# becomes a `yield`, and the others, deeper in nested guards, break to I and are
# converted the same way in the open arm with I as the owner. Guards are visited from
# the last in R to the first, so that each piece of code moves once, and the code after
# a guard sits in its arm: a chain of guards becomes an else-if chain.
#
# A `block` whose region ends in `I; yield (I's results)` afterwards, with no `break` to
# it left (any that remain inside I and break to it from a loop break to I instead),
# is dissolved: what is in its region takes its place, and the outermost such `if` takes
# over its results, keeping their ids. Blocks are visited innermost first, so dissolving
# an inner merge can make a `break` across it convertible for the outer one.
#
# Every definition stays where it was relative to its uses: the code after I can see
# what precedes I, as it could, and what it defines moves with it. The `if` results and
# the `yield`s carry the values the `break`s carried, to the same place.
#
# A rewritten `if` without results is a guard again if its open arm ended in a `break`
# to x and the rest ended in another exit; dissolving an inner block can expose it to an
# outer one, so whether an `if` is a guard is looked at again after it is rewritten.
#
# What stays: a `break` that leaves a loop, or that crosses another `block` that is not
# dissolved (two paths reach the code after it, so removing the `break` would need a
# copy of that code), and one in a guard the lift does not make (whose other arm has
# code). An operation that a token names keeps what it does: a named `break` keeps its
# target (so the block it breaks to stays), a named `yield` its owner (so nothing after a
# guard moves if the region ends in it), and a named `block` stays. A function holding an operation whose placement rules the
# pass does not know is left as it is: a kind with a `check` (which may depend on what
# surrounds the operation), a region owner other than `if`, `block` and `loop`, or a
# terminator other than the core's exits and `yield`.

const IFELSE_OWNERS = (K_IF, K_BLOCK, K_LOOP)
const IFELSE_TERMINATORS = (K_YIELD, K_BREAK, K_CONTINUE, K_RETURN, K_UNREACHABLE)

"""
    form_ifelse!(ir) -> Int

Turn the exits lift's guard form into `if`/`else` where that removes a `break`: a guard
`if %c { ...; break #b(%v) } else { yield }` followed by the rest of the `block` `#b`
becomes `if %c { ...; yield %v } else { rest }`, and the `if` takes over the block's
results (see the top of `src/structurize/ifelse.jl`). Nested guards, chains of guards
(which become else-if chains) and `break`s from guards nested in the arm are included.

For consumers that print structured code in a language that leaves a nested statement
early only by `goto` (apart from a loop's `break` and `continue`), such as C emitters: a
`break` to a `block` or an `if` is a forward `goto` there. Others (Wasm, MLIR) should not
run it: it nests code more deeply and gains them nothing. On a sweep of 2,062 Base
functions (Julia 1.13) after [`extract_continuations!`](@ref), it removed 9,508 of the
10,615 such `break`s, and the deepest nesting went from 30 to 36 regions.

What remains needs a `goto` for a reason: a `break` out of a loop to a label outside it,
or across another merge, which removing would need code to be duplicated for (and one
in a guard whose other arm has code, which the lift does not make). Run it after
[`extract_continuations!`](@ref), which decides which code follows a loop.

Returns the number of `break`s replaced by `yield`s; 0 means `ir` is unchanged. For IR in
the `:exits` profile, which it keeps; IR in `:single_exit` form has no `break` it could
replace. A function holding an operation whose placement rules it does not know (a kind
with a `check`, a region owner other than `if`, `block` and `loop`, a terminator other
than `yield`, `break`, `continue`, `return` and `unreachable`) is left as it is. The use
index is dropped if anything changed.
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
    F = IfElse(ir, breaks, token_named(ir), Dict{Op, Region}(), 0, false)
    batch!(ir) do
        # innermost first: a block comes after everything it encloses in preorder
        for blk in Iterators.reverse(blocks)
            bs = get(breaks, blk, nothing)
            bs === nothing || isempty(bs) || form_block!(F, blk, bs)
        end
    end
    return F.converted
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

mutable struct IfElse
    ir::IR
    breaks::Dict{Op, Vector{Op}}
    named::Set{Op}                  # operations a token names
    open::Dict{Op, Region}          # the open arm of each `if` seen, `NO_REGION` if no guard
                                    # (an `if` this pass rewrites is looked at again)
    converted::Int
    changed::Bool
end

function begin_change!(F::IfElse)
    F.changed && return
    ir = F.ir
    drop_useindex!(ir)
    F.changed = true
end

# The open arm of `op` if it is a guard, else `NO_REGION`.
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

# Convert the `break`s `bs` to `blk` and dissolve it where that leaves nothing to break
# to it; then the open arms of the `if`s made, innermost last.
function form_block!(F::IfElse, blk::Op, bs::Vector{Op})
    ir = F.ir
    work = Tuple{Region, Op, Vector{Op}}[]
    r = only(regions(ir, blk))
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

# Rewrite the guards in region `r` of `x` that hold convertible `break`s among `bs` (to
# `x`, all inside `r`). Returns the outermost `if` made (or `NO_OP`), the `break`s to `x`
# left inside the `if`s made, and whether any is left outside them.
function form_region!(F::IfElse, r::Region, x::Op, bs::Vector{Op},
                      work::Vector{Tuple{Region, Op, Vector{Op}}})
    ir = F.ir
    # the rest of `r` moves into an arm, where its `yield` completes another operation
    # (an open arm, the region of a rewritten guard, ends in another terminator or in a
    # `yield` this pass made)
    t = last_op(ir, r)
    t !== nothing && ir.op_kind[t.id] == K_YIELD && t in F.named && return NO_OP, Op[], true
    # each break under the operation of `r` that holds it, and whether it is convertible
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
    seen = Op[]         # the operations after the next guard up to the last one rewritten
    cur = last_op(ir, r)
    while cur !== nothing
        prev = prev_op(ir, cur)
        if cur in guards
            begin_change!(F)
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
            # what moved into the lone-`yield` arm: a `break` to `x` that ends it now ends
            # an arm of `cur`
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

# Rewrite guard `g` in region `r` of `x`; returns its open arm.
function rewrite_guard!(F::IfElse, r::Region, x::Op, g::Op)
    ir = F.ir
    open = open_arm(F, g)
    other = the_other(ir, g, open)
    base = Int32(length(ir.results))
    for (k, v) in enumerate(results(ir, x))
        push!(ir.results, new_value!(ir, ir.val_type[v.id], g.id, k))
    end
    ir.op_res[g.id] = base
    ir.op_nres[g.id] = length(ir.results) - base
    delete!(F.open, g)
    y = Op(ir.reg_first[other.id])
    unlink!(ir, y)
    kill!(ir, y)
    cur = next_op(ir, g)
    while cur !== nothing
        nx = next_op(ir, cur)
        unlink!(ir, cur)
        link!(ir, cur, at_end(other))
        cur = nx
    end
    emit!(Builder(ir, at_end(r)), K_YIELD, Any[v for v in results(ir, g)];
          loc = ir.op_loc[g.id])
    return open
end

function retarget!(F::IfElse, b::Op, to::Op)
    ir = F.ir
    ir.edge_target[edge_row(ir, Edge(b, 1))] = completion(to)
    push!(get!(Vector{Op}, F.breaks, to), b)
end

# Replace `break` `b`, which ends a region of the operation it completes, by a `yield`.
function to_yield!(F::IfElse, b::Op)
    ir = F.ir
    args = Any[o for o in arguments(ir, Edge(b, 1))]
    r = ir.op_parent[b.id]
    loc, flags = ir.op_loc[b.id], ir.op_flags[b.id]
    unlink!(ir, b)
    kill!(ir, b)
    emit!(Builder(ir, at_end(r)), K_YIELD, args; loc, flags)
    F.converted += 1
end

# Replace `blk`, whose region ends in `outer` and a `yield` of its results, by the
# operations in its region, `outer` taking over its results.
function dissolve!(F::IfElse, blk::Op, outer::Op)
    ir = F.ir
    r = only(regions(ir, blk))
    y = terminator(ir, r)
    adopt_results!(ir, outer, collect(results(ir, blk)))
    ir.op_nres[blk.id] = 0
    unlink!(ir, y)
    kill!(ir, y)
    cur = ir.reg_first[r.id]
    while cur != 0
        op = Op(cur)
        cur = ir.op_next[cur]
        unlink!(ir, op)
        link!(ir, op, before(blk))
    end
    unlink!(ir, blk)
    kill!(ir, blk)
end
