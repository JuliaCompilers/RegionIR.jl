# Exception handling for the lifts (PLAN §3.9), the structural part: what is known of a
# `cfg`'s handlers, what the single-exit lift needs to turn each into a `try`, and the
# repair of scope after the exit-preserving lift (try carries, at the end).
# Ported from IRStructurizer's `exceptions.jl`; the handler region is bounded by
# dominance and handler stacks rather than by exception state, so that analysis and the
# passes that moved `pop_exception`s to keep it consistent are gone.
#
# The layer hands the lift the terminators that install a handler (`enters`: the first
# edge enters the protected region, the second, if any, is the handler, the operands
# are the scope) and the operations that remove handlers (`leaves`, Julia's `leave`,
# each with the handlers it removes, in the order of the blocks). Before a lift, those
# operations are taken out of the blocks: each must end its block, and the block is
# then recorded as removing those handlers on its way out (`take_handlers!`). A forward dataflow gives the handlers active at each block's entry
# (`handler_stacks`), innermost last; two paths reaching a block with different ones,
# or a removal that does not remove the innermost handlers, is a `LiftError`.
#
# A try, by the block B whose terminator installs its handler E:
#
#     B ── E ──body──▶ R   the blocks entered with E active (its protected body)
#            └─catch─▶ H   its handler region, from the handler block C
#
# H holds the blocks C dominates that run with the handlers active at B, at their
# entry and at their end (a block that leaves an outer protected body is not in it),
# in the loop the try is in if there is one (the innermost around B, or for a try in
# another's handler, the loop that one is in); C itself, and the blocks that name E by
# token (Julia's `pop_exception`) with every block on a path from C to them, are in it in any
# case, and so is any try inside H, whole. A block that a predecessor outside H
# reaches is not in it, nor what only such a block leads to. Once the try has its
# continuation K (below), H is what C reaches without passing K, which stays the same
# as other normalizations edit the blocks around it.
#
# For the single-exit lift every try gets a continuation K of its own: all the edges
# that leave R ∪ H go to K, a block made for it (a multiplexer if they reach several
# targets) that holds B's handlers. Values defined in R ∪ H and read past K become K's
# arguments (the reduce form, as for loops), and K's arguments become the try's
# results. A loop that contains B contains R, H and K, so that an exit of the loop
# leaves from K, outside the try, and code that throws in R stays in it. A block that
# removes several handlers becomes a chain of empty blocks that remove one each, so
# that an exit of several protected bodies leaves them one at a time, each from its
# try's continuation. A block of H that returns, in a loop it does not continue, has the
# return split off, so that the return follows the loop.

"""
    adopt_handler!(ext, ir, from::Op, to::Op)

Told, by a lift, that `try` `to` takes the place of the handler-installing terminator
`from`: the layer moves what it keeps about `from` to `to`.
"""
adopt_handler!(@nospecialize(ext), ir::IR, from::Op, to::Op) = nothing

"""What the lifts know about a `cfg`'s handlers once `take_handlers!` ran."""
mutable struct Handlers
    pops::Dict{Region, Vector{Op}}      # the handlers each block removes at its end,
                                        # innermost first
    tokens::Dict{Op, Vector{Tuple{Op, Int}}}    # the operand words naming each
                                                # handler-installing terminator by token
                                                # (a key for each of them)
    cont::Dict{Op, Region}              # the continuation made for each try
                                        # (`NO_REGION`: it has none)
end

eh_error(ir::IR, msg, op::Op) = throw(LiftError(ir, :exceptions, msg, op))

# The handlers each block removes, from the operations that remove them.
function removals(ir::IR, leaves::Vector{Pair{Op, Vector{Op}}})
    pops = Dict{Region, Vector{Op}}()
    for (op, hs) in leaves
        append!(get!(Vector{Op}, pops, ir.op_parent[op.id]), hs)
    end
    return pops
end

"""
    handler_stacks(ir, cfg, enters, pops) -> Dict{Region, Vector{Op}}

The handlers active at the entry of each block of `cfg` that its entry reaches,
outermost first, where `enters` install them and `pops` says which each block removes
at its end (put in innermost-first order). Throws a `LiftError` for unbalanced handlers.
"""
function handler_stacks(ir::IR, cfg::Op, enters, pops::Dict{Region, Vector{Op}})
    g = CFGBlocks(ir, cfg)
    stacks, reached = block_handler_stacks(ir, cfg, g.blocks, g.succs, enters, pops)
    # (in the order the blocks are reached, which decides the order of iteration)
    out = Dict{Region, Vector{Op}}()
    for b in reached
        out[g.blocks[b]] = stacks[b]
    end
    return out
end

# The same for the blocks of `cfg` by number (`nothing` for a block not reached), and the
# blocks in the order they are reached.
function block_handler_stacks(ir::IR, cfg::Op, blocks::Vector{Region}, succs, enters,
                              pops::Dict{Region, Vector{Op}})
    stacks = Union{Nothing, Vector{Op}}[nothing for _ in blocks]
    stacks[1] = Op[]
    reached = [1]
    work = [1]
    while !isempty(work)
        b = pop!(work)
        r = blocks[b]
        s = copy(stacks[b])
        hs = get(pops, r, nothing)
        if hs !== nothing
            k = length(hs)
            k <= length(s) && issetequal(hs, s[end-k+1:end]) ||
                eh_error(ir, "unbalanced handlers: block $r removes handlers that are not " *
                             "the innermost ones active", something(terminator(ir, r), cfg))
            hs .= reverse(s[end-k+1:end])
            resize!(s, length(s) - k)
        end
        t = terminator(ir, r)
        t === nothing && continue
        enter = t in enters
        for (j, d) in enumerate(succs[b])
            s2 = enter && j == 1 ? push!(copy(s), t) : s
            cur = stacks[d]
            if cur === nothing
                stacks[d] = s2
                push!(work, d)
                push!(reached, d)
            elseif cur != s2
                eh_error(ir, "unbalanced handlers: block $(blocks[d]) is entered with " *
                             "different active handlers", t)
            end
        end
    end
    return stacks, reached
end

"""
    check_handlers(ir, cfg, enters, leaves) -> Bool

Check, without changing anything, that the lifts can take the handlers of `cfg` that
`enters` install and `leaves` remove (see the top of this file), and whether it has any:
each operation that removes handlers ends its block (only a `br` follows: a
terminator that does more, such as testing a condition, would run with the handlers
removed only after it) and its value is unused, the handlers are balanced, nothing uses the
value of a handler-installing terminator (the layer's references to it are tokens,
which become references to its `try`), and a handler block is reached only by its
handler edge. Throws a `LiftError` otherwise.
"""
function check_handlers(ir::IR, cfg::Op, enters::Set{Op}, leaves::Vector{Pair{Op, Vector{Op}}})
    isempty(enters) && !isempty(leaves) && eh_error(ir, "handlers removed but never installed", cfg)
    isempty(enters) && return false
    for (op, _) in leaves
        nx = next_op(ir, op)
        nx !== nothing && ir.op_kind[nx.id] == K_BR ||
            eh_error(ir, "an operation that removes handlers is not followed by a branch " *
                         "that ends its block", op)
        all(v -> !used_in(ir, cfg, v), results(ir, op)) ||
            eh_error(ir, "the result of an operation that removes handlers is used", op)
    end
    stacks = handler_stacks(ir, cfg, enters, removals(ir, leaves))
    # a handler block is entered only by its handler edge, of the edges from the blocks
    # the entry reaches
    g = CFGBlocks(ir, cfg)
    for t in enters
        haskey(stacks, ir.op_parent[t.id]) || continue
        es = edges(ir, t)
        length(es) == 2 || continue
        h = entry_region(target(ir, es[2]))
        npreds = count(p -> haskey(stacks, g.blocks[p]), g.preds[g.index[h]])
        h != entry_region(target(ir, es[1])) && npreds == 1 && h != first(regions(ir, cfg)) ||
            eh_error(ir, "the handler block of $t is also reached by other control flow", t)
    end
    removing = Set{Op}(first.(leaves))
    for r in regions(ir, cfg), (op, i) in block_words(ir, r)
        o = word(ir, op, i)
        isvalue(o) || continue
        op in removing && continue
        d = ir.val_def[value(o).id]
        d > 0 && Op(d) in enters &&
            eh_error(ir, "the value of $(Op(d)), which installs a handler, is used", op)
    end
    return true
end

"""
    take_handlers!(ir, cfg, enters, leaves) -> Union{Handlers, Nothing}

Take `leaves`, the operations that remove handlers, out of the blocks of `cfg`, which
[`check_handlers`](@ref) accepted, recording that their blocks remove them, and the
references to each of `enters`, the handler-installing terminators. `nothing` if `cfg`
installs no handler.
"""
function take_handlers!(ir::IR, cfg::Op, enters::Set{Op}, leaves::Vector{Pair{Op, Vector{Op}}})
    isempty(enters) && return nothing
    pops = removals(ir, leaves)
    handler_stacks(ir, cfg, enters, pops)       # (puts `pops` innermost first)
    for (op, _) in leaves
        discard!(ir, op)
    end
    tokens = Dict{Op, Vector{Tuple{Op, Int}}}(t => Tuple{Op, Int}[] for t in enters)
    walk(ir) do op
        for i in 1:ir.op_nopnd[op.id]
            o = ir.operands[ir.op_opnd[op.id] + i]
            istoken(o) && token(o) in enters && push!(tokens[token(o)], (op, i))
        end
    end
    filter!(p -> !isempty(p.second), pops)
    return Handlers(pops, tokens, Dict{Op, Region}())
end

function used_in(ir::IR, cfg::Op, v::Value)
    for r in regions(ir, cfg), (op, i) in block_words(ir, r)
        o = word(ir, op, i)
        isvalue(o) && value(o) == v && return true
    end
    return false
end

# Make the tokens naming handler-installing terminator `from` name `to`.
function retoken!(ir::IR, H::Handlers, from::Op, to::Op)
    for (op, i) in get(H.tokens, from, Tuple{Op, Int}[])
        # (a user after a `cfg` that does not complete went with it)
        isalive(ir, op) && write_word!(ir, Use(op, i), Operand(TAG_TOKEN, to.id))
    end
end


## the trys of a block graph

struct TryInfo
    enter::Op               # the handler-installing terminator
    block::Int              # B, the block it ends
    body::Int               # its first edge's target
    handler::Int            # C, or 0 without a handler
    cont::Int               # K, or 0 while it has none
    R::Set{Int}
    H::Set{Int}
    around::Union{Nothing, Set{Int}}    # the plain loop the try is in (see `eh_graph`)
end

struct EHGraph
    handlers::Handlers
    stack::Vector{Union{Nothing, Vector{Op}}}   # active at each block's entry
    out::Vector{Union{Nothing, Vector{Op}}}     # and at its end
    tries::Dict{Int, TryInfo}                   # by block B
    plain::Dict{Int, Set{Int}}                  # the natural loops, before the trys
                                                # in them grew them
end

isprefix(a::Vector{Op}, b::Union{Nothing, Vector{Op}}) =
    b !== nothing && length(a) <= length(b) && view(b, 1:length(a)) == a

# The handlers of the blocks of `g`, its trys, and its loops grown by each try they
# contain (see the top of this file). `loops` are the natural loops, still plain.
function eh_graph(ir::IR, H::Handlers, blocks::Vector{Region}, index::BlockIndex,
                  succs, preds, children, idom, loops::Dict{Int, Set{Int}})
    n = length(blocks)
    stack, _ = block_handler_stacks(ir, owner(ir, first(blocks)), blocks, succs,
                                    keys(H.tokens), H.pops)
    out = Union{Nothing, Vector{Op}}[stack[b] === nothing ? nothing :
                                     stack[b][1:end-length(get(H.pops, blocks[b], Op[]))]
                                     for b in 1:n]
    plain = Dict(h => copy(body) for (h, body) in loops)
    innermost(b) = innermost_loop_body(plain, b)
    # the trys, the innermost first (an inner try's block is deeper in the dominator
    # tree), so that the handler of an outer one holds the inner ones whole
    # (by walking the tree: a block made by normalization comes after the blocks it
    # dominates in number)
    ddepth = zeros(Int, n)
    w = [1]
    while !isempty(w)
        x = pop!(w)
        for c in children[x]
            ddepth[c] = ddepth[x] + 1
            push!(w, c)
        end
    end
    blocks_of = Dict{Int, Op}()
    for b in 1:n
        stack[b] === nothing && continue
        t = terminator(ir, blocks[b])
        t !== nothing && haskey(H.tokens, t) && (blocks_of[b] = t)
    end
    cont_of = Dict{Int, Int}()          # K => B
    for (b, t) in blocks_of
        haskey(H.cont, t) && H.cont[t] != NO_REGION && haskey(index, H.cont[t]) &&
            (cont_of[index[H.cont[t]]] = b)
    end
    # The loop a try is in: the innermost one around its block, or, for a try in the
    # handler of another (whose handler block a loop need not contain), that one's.
    function around(b)
        l = innermost(b)
        l === nothing || return l
        best = 0
        for (u, tu) in blocks_of
            es = edges(ir, tu)
            length(es) == 2 || continue
            Cu = index[entry_region(target(ir, es[2]))]
            u != b && dominates(idom, Cu, b) && (best == 0 || ddepth[u] > ddepth[best]) && (best = u)
        end
        return best == 0 ? nothing : around(best)
    end
    tries = Dict{Int, TryInfo}()
    # (the trys with a continuation first: their handlers do not depend on the others)
    for b in sort!(collect(keys(blocks_of)); by = b -> (!haskey(H.cont, blocks_of[b]), -ddepth[b]))
        t = blocks_of[b]
        es = edges(ir, t)
        body = index[entry_region(target(ir, es[1]))]
        C = length(es) == 2 ? index[entry_region(target(ir, es[2]))] : 0
        K = haskey(H.cont, t) && H.cont[t] != NO_REGION ? get(index, H.cont[t], 0) : 0
        R = Set{Int}(x for x in 1:n if stack[x] !== nothing && t in stack[x])
        σ = out[b]
        Hs = Set{Int}()
        loop = around(b)
        if C != 0 && haskey(H.cont, t)
            # once every exit of the try goes to its continuation, the handler is what
            # the handler block reaches before it: that stays true as the blocks change
            w = [C]
            while !isempty(w)
                x = pop!(w)
                (x == K || x in Hs) && continue
                push!(Hs, x)
                append!(w, succs[x])
            end
        elseif C != 0
            # a block that names the handler by token (Julia's `pop_exception`) is in it
            # (with every block on a path from the handler block to it)
            forced = Set{Int}()
            w = Int[]
            for (op, _) in get(H.tokens, t, ())
                x = get(index, ir.op_parent[op.id], 0)
                x != 0 && push!(w, x)
            end
            while !isempty(w)
                x = pop!(w)
                (x in forced || stack[x] === nothing || !dominates(idom, C, x)) && continue
                push!(forced, x)
                x == C || append!(w, preds[x])
            end
            w = [C]
            while !isempty(w)
                x = pop!(w)
                # (which handlers are active where a block runs decides whether it can
                # be in H, whatever else wants it there)
                isprefix(σ, stack[x]) && isprefix(σ, out[x]) || continue
                ok = x == C || x in forced
                if !ok && x != K
                    # not the continuation of a try around this one, and in the loop
                    # around the try unless in a protected body inside the handler
                    k = get(cont_of, x, 0)
                    ok = (k == 0 || dominates(idom, C, k)) &&
                         (loop === nothing || x in loop || length(stack[x]) > length(σ))
                end
                ok || continue
                push!(Hs, x)
                # a try inside the handler is in it whole
                inner = get(tries, x, nothing)
                if inner !== nothing
                    union!(forced, inner.H)
                    inner.cont == 0 || push!(forced, inner.cont)
                end
                append!(w, children[x])
            end
            # entered only from inside: a block another way reaches is not in it, nor
            # what only it leads to
            changed = true
            while changed
                changed = false
                for x in collect(Hs)
                    x == C && continue
                    any(p -> stack[p] !== nothing && !(p in Hs), preds[x]) || continue
                    delete!(Hs, x)
                    changed = true
                end
                reach = Set{Int}()
                w = [C]
                while !isempty(w)
                    x = pop!(w)
                    (x in reach || !(x in Hs)) && continue
                    push!(reach, x)
                    append!(w, succs[x])
                end
                length(reach) < length(Hs) && (intersect!(Hs, reach); changed = true)
            end
        end
        tries[b] = TryInfo(t, b, body, C, K, R, Hs, loop)
    end
    # a loop around a try's block holds the whole try
    grew = true
    while grew
        grew = false
        for body in values(loops), (b, ti) in tries
            b in body || continue
            m = length(body)
            union!(body, ti.R, ti.H)
            ti.cont == 0 || push!(body, ti.cont)
            length(body) > m && (grew = true)
        end
    end
    return EHGraph(H, stack, out, tries, plain)
end

depth(e::EHGraph, b::Int) = length(something(e.stack[b], Op[]))
depth_out(e::EHGraph, b::Int) = length(something(e.out[b], Op[]))

# The trys whose body or handler holds block `x`.
holding_trys(e::EHGraph, x::Int) = (ti for ti in values(e.tries) if x in ti.R || x in ti.H)

# The blocks a conditional branch in block `x` may have in its arms: those inside every
# protected body `x` is in (and perhaps in more), and not past the continuation of a try
# that holds `x`.
struct ArmRegion
    stacks::Vector{Union{Nothing, Vector{Op}}}  # the handlers active at each block
    stack::Vector{Op}                           # and at `x`
    idom::Vector{Int}
    conts::Vector{Int}                          # the continuations of the trys holding `x`
end

# (`x` is reached)
arm_region(g, x::Int) =
    ArmRegion(g.eh.stack, g.eh.stack[x], g.idom,
              [ti.cont for ti in holding_trys(g.eh, x) if ti.cont != 0])

Base.in(y::Int, a::ArmRegion) =
    isprefix(a.stack, a.stacks[y]) && !any(k -> dominates(a.idom, k, y), a.conts)

# Whether the edge from a branch in block `x` (or its arms) into `s` leaves a protected
# body around `x`: a `break` to that try in the lift, not a continuation.
leaves_body(g, x::Int, s::Int) =
    g.eh !== nothing && depth(g.eh, s) < depth(g.eh, x)


## normalization for the single-exit lift

# Every block that removes handlers becomes a chain of empty blocks after it that remove
# one each. A handler block keeps none, so that it starts its handler region.
function split_removals!(ir::IR, cfg::Op, H::Handlers)
    handler_blocks = Set{Region}()
    for r in regions(ir, cfg)
        t = terminator(ir, r)
        t !== nothing && haskey(H.tokens, t) && length(edges(ir, t)) == 2 &&
            push!(handler_blocks, entry_region(target(ir, edges(ir, t)[2])))
    end
    for (r, hs) in collect(H.pops)
        t = terminator(ir, r)
        length(hs) == 1 && t === first_op(ir, r) && !(r in handler_blocks) && continue
        delete!(H.pops, r)
        loc = ir.op_loc[t.id]
        chain = Region[add_block!(ir, cfg) for _ in hs]
        move_ops!(ir, t, nothing, Builder(ir, at_end(chain[end])))
        for (prev, n, h) in zip([r; chain], chain, hs)
            add!(Builder(ir, at_end(prev); loc), K_BR; edges = ((entry(n), ()),))
            H.pops[n] = [h]
        end
    end
end

"""
    normalize_trys!(ir, cfg, H) -> Int

Give every try of `cfg` a continuation of its own (see the top of this file), the
innermost first; returns the number of multiplexers made.
"""
function normalize_trys!(ir::IR, cfg::Op, H::Handlers; once::Bool = false)
    nmux = 0
    done = false
    while !(once && done)
        g = BlockGraph(ir, cfg, H)
        pending = [ti for ti in values(g.eh.tries) if !haskey(H.cont, ti.enter)]
        isempty(pending) && return nmux
        # the innermost first: an inner try's block is deeper in the dominator tree
        ti = pending[argmax([domdepth(g, ti.block) for ti in pending])]
        # a block of the handler that returns, in a loop it does not continue (the
        # handler block, or one that names the handler): the return follows the try,
        # so that it leaves the loop through its exit
        around = ti.around
        if around !== nothing
            ret = findfirst(x -> !(x in around) && depth(g.eh, x) == depth_out(g.eh, ti.block) &&
                                 ir.op_kind[terminator(ir, g.blocks[x]).id] == K_RETURN,
                            sort!(collect(ti.H)))
            if ret !== nothing
                X = g.blocks[sort!(collect(ti.H))[ret]]
                t = terminator(ir, X)
                n = add_block!(ir, cfg)
                move_ops!(ir, t, nothing, Builder(ir, at_end(n)))
                add!(Builder(ir, at_end(X); loc = ir.op_loc[t.id]), K_BR; edges = ((entry(n), ()),))
                continue
            end
        end
        construct = union(ti.R, ti.H)
        exits = Edge[]
        for x in sort!(collect(construct)), (e, s) in zip(g.edges[x], g.succs[x])
            s in construct || push!(exits, e)
        end
        if isempty(exits)
            H.cont[ti.enter] = NO_REGION
            done = true
            continue
        end
        # each exit leaves with the handlers active at the try's block
        for e in exits
            g.eh.out[g.index[ir.op_parent[e.op.id]]] == g.eh.out[ti.block] ||
                eh_error(ir, "an exit of the try installed by $(ti.enter) leaves with other " *
                             "handlers active", e.op)
        end
        targets = unique([entry_region(target(ir, e)) for e in exits])
        if length(targets) == 1
            T = only(targets)
            K = add_block!(ir, cfg, Any[type(ir, v) for v in arguments(ir, T)])
            add!(Builder(ir, at_end(K); loc = ir.op_loc[exits[1].op.id]), K_BR;
                 edges = ((entry(T), collect(arguments(ir, K))),))
            for e in exits
                redirect!(ir, e, entry(K), Any[arguments(ir, e)...])
            end
        else
            m = single_entry_mux!(ir, cfg, exits)
            K = m.block
            nmux += 1
        end
        H.cont[ti.enter] = K
        reduce_try!(ir, cfg, H, ti.enter)
        done = true
    end
    return nmux
end

function domdepth(g, b::Int)
    d = 0
    while b != 1
        b = g.idom[b]
        d += 1
    end
    return d
end

# The smallest of `loops` that holds block `b`, or `nothing`.
function innermost_loop_body(loops::Dict{Int, Set{Int}}, b::Int)
    best = nothing
    for body in values(loops)
        b in body && (best === nothing || length(body) < length(best)) && (best = body)
    end
    return best
end

# The reduce form for a try's continuation K: each value defined in the try's body or
# handler and read in a block K dominates becomes an argument of K, fed by each edge
# into K (all of which leave the try) where its definition dominates the edge's source,
# and absent elsewhere; the reads read the argument.
function reduce_try!(ir::IR, cfg::Op, H::Handlers, enter::Op)
    g = BlockGraph(ir, cfg, H)
    ti = only(ti for ti in values(g.eh.tries) if ti.enter == enter)
    K = ti.cont
    construct = union(ti.R, ti.H)
    defs = defined_in(ir, g, construct)
    past = setdiff(dominated(g, K, 1:length(g.blocks)), construct)
    function reads()
        escaping = Value[]
        for y in sort!(collect(past)), (op, i) in block_words(ir, g.blocks[y])
            o = word(ir, op, i)
            isvalue(o) && haskey(defs, value(o)) && !(value(o) in escaping) &&
                push!(escaping, value(o))
        end
        return escaping
    end
    escaping = reads()
    # a value that may not cross a transfer (`carriable`) is evaluated again where it is
    # read instead, if the layer can (`rematerialize!`); what that reads is read there
    for v in filter(v -> !carriable(ir.ext, ir, v), escaping)
        rematerializable(ir.ext, ir, v) ||
            eh_error(ir, "$v may not cross a transfer out of the try, and the layer cannot " *
                         "evaluate it again", Op(ir.val_def[v.id] > 0 ? ir.val_def[v.id] : 0))
        for y in past, (op, i) in block_words(ir, g.blocks[y])
            o = word(ir, op, i)
            isvalue(o) && value(o) == v || continue
            w = rematerialize!(ir.ext, Builder(ir, before(op); loc = ir.op_loc[op.id]), v)
            write_word!(ir, Use(op, i), Operand(w))
        end
    end
    if any(v -> !carriable(ir.ext, ir, v), escaping)
        defs = defined_in(ir, g, construct)     # (it may have evaluated a binding first)
        escaping = reads()
    end
    isempty(escaping) && return
    into = [(src, e) for src in 1:length(g.blocks) for (e, s) in zip(g.edges[src], g.succs[src]) if s == K]
    newargs = [Any[arguments(ir, e)...] for (_, e) in into]
    kr = g.blocks[K]
    newarg = Dict{Value, Value}()
    for v in escaping
        newarg[v] = add_slot!(ir, entry(kr), type(ir, v))
        for ((src, _), args) in zip(into, newargs)
            push!(args, dominates(g, defs[v], src) ? v : Absent())
        end
    end
    for ((_, e), args) in zip(into, newargs)
        redirect!(ir, e, entry(kr), args)
    end
    for y in past, (op, i) in block_words(ir, g.blocks[y])
        o = word(ir, op, i)
        isvalue(o) && haskey(newarg, value(o)) &&
            write_word!(ir, Use(op, i), Operand(newarg[value(o)]))
    end
end


## try carries, for the exit-preserving lift

"""
    carry_try_values!(ir) -> Int

After the exit-preserving lift placed the code that follows a protected body after its
`try`: make every read of a value it cannot see (one defined in a protected body, read
after the `try`) read it through the results of the operations between the definition
and the read, the `try` or labels (`block`s), innermost first (see the top of
src/structurize/exits.jl). Each transfer into such an operation's completion passes the
value itself, or what it was carried out of an inner one as: a *single-source* carry,
which is asserted. A value that may not cross a transfer (`carriable`) is evaluated
again where it is read instead (`rematerialize!`), or is a `LiftError`. Returns the
number of operands added to transfers.
"""
function carry_try_values!(ir::IR)
    late = Tuple{Op, Int, Value}[]          # the reads that do not see their value
    walk(ir) do op
        for (i, o) in enumerate(all_words(ir, op))
            isvalue(o) && !sees(ir, value(o), op) && push!(late, (op, i, value(o)))
        end
    end
    isempty(late) && return 0
    # (in the order found: what a rematerialized token reads is read before it)
    k = 1
    while k <= length(late)
        op, i, v = late[k]
        if !carriable(ir.ext, ir, v)
            rematerializable(ir.ext, ir, v) ||
                eh_error(ir, "$v may not cross a transfer out of its try, and the layer " *
                             "cannot evaluate it again", op)
            w = rematerialize!(ir.ext, Builder(ir, before(op); loc = ir.op_loc[op.id]), v)
            setoperand!(ir, Use(op, i), w)
            d = Op(ir.val_def[w.id])
            for (j, o) in enumerate(all_words(ir, d))
                isvalue(o) && !sees(ir, value(o), d) && push!(late, (d, j, value(o)))
            end
        end
        k += 1
    end
    carried = Dict{Tuple{Op, Value}, Value}()
    n = 0
    for (op, i, v) in late
        carriable(ir.ext, ir, v) || continue
        r, m = carry!(ir, carried, v, carrier(ir, v, op))
        n += m
        setoperand!(ir, Use(op, i), r)
    end
    return n
end

# Whether `v` is visible at `user`, which a lift places after its definition: inside the
# region that defines it, or in another block of the same `cfg` (an island the input
# had, whose blocks are ordered by dominance).
function sees(ir::IR, v::Value, user::Op)
    D = def_region(ir, v)
    island = ir.reg_owner[D.id]
    R = ir.op_parent[user.id]
    while R != NO_REGION
        R == D && return true
        o = ir.reg_owner[R.id]
        o == NO_OP && return false
        o == island && ir.op_kind[o.id] == K_CFG && return true
        R = ir.op_parent[o.id]
    end
    return false
end

# The operation that holds the definition of `v` but not `user`, in the innermost region
# that holds both.
function carrier(ir::IR, v::Value, user::Op)
    D = def_region(ir, v)
    R = ir.op_parent[user.id]
    while !encloses(ir, R, D)
        R = parent_region(ir, R)
    end
    r = D
    while true
        o = ir.reg_owner[r.id]
        ir.op_parent[o.id] == R && return o
        r = ir.op_parent[o.id]
    end
end

# `v` as a result of `o`, which holds its definition: each transfer into `o`'s completion
# passes `v`, or `v` as a result of an operation inside `o` (carried first). Also returns
# the number of operands added.
function carry!(ir::IR, carried::Dict{Tuple{Op, Value}, Value}, v::Value, o::Op)
    r = get(carried, (o, v), nothing)
    r === nothing || return r, 0
    k = ir.op_kind[o.id]
    k == K_BLOCK || k == K_TRY ||
        error("internal error: $v is carried out of $k $o, which is not a `block` or `try`")
    t = completion(o)
    srcs = [tr.source for tr in incoming(ir, t)]
    n = 0
    for src in srcs
        src isa Edge ||
            error("internal error: $k $o completes itself, which carries no value out")
        sees(ir, v, src.op) && continue
        inner = carrier(ir, v, src.op)
        # the definition precedes every transfer that completes `o`
        inner == o &&
            error("internal error: a carry of $v out of $o is not single-source: $(src.op) " *
                  "completes it without passing its definition")
        n += carry!(ir, carried, v, inner)[2]
    end
    r = add_input!(ir, t, type(ir, v);
                   value = src -> sees(ir, v, src.op) ? v : carried[(carrier(ir, v, src.op), v)])
    carried[(o, v)] = r
    return r, n + length(srcs)
end
