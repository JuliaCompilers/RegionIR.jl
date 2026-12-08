# The exit-preserving lift (PLAN §3.8): a `cfg` operation becomes structured control flow
# whose exits stay exits, after Ramsey, "Beyond Relooper" (ICFP 2022).
#
# Blocks are placed by the dominator tree. A block's straight-line operations come
# first, then one `block` for each of its children in the dominator tree that has two or
# more forward predecessors (a merge), outermost the one latest in reverse postorder, and
# innermost the translation of its terminator. The merge child follows its `block`.
# Every other child has its one forward predecessor in the block, and is translated in
# place of the branch to it. A loop header becomes a `loop` around its own translation.
# Each edge then becomes `continue` (to a loop header), `break` (to a merge, or `yield`
# from the `block`'s own region), or the code of its target.
#
# A definition therefore precedes, in an enclosing region, everything it dominates, and
# transfers carry the phi inputs and nothing else. A merge's block arguments become the
# results of its `block`; a loop header's, the arguments of its `loop`'s body, entered
# with the inputs of its one forward edge or, if it is also a merge, with the results of
# a `block` that joins the forward edges (forwarding from a label into a loop). A block
# argument keeps its `Value` id in its new place, and with it what layers keep about it.
# Where a block with arguments has one forward predecessor and is no loop header, an
# argument is replaced by its input if the layer says that is the same value
# ([`aliasable`](@ref)); otherwise a `block` that yields the input defines it, at the
# point where the branch was.
#
# A conditional branch nests one of its edges in an `if` whose other arm is empty, and
# continues with the other edge after it: a nested edge never completes the `if`, so
# what follows runs exactly when the other edge is taken. The nested edge is the one
# that only transfers if there is one, so that a test that leaves stays a guard, and
# otherwise the one whose target dominates fewer blocks, so that `c || return x` does
# not nest the rest of the function.
#
# The translation recurses only where the output nests (a loop body, an arm, a `block`);
# what follows in the same region is translated by the loop in `run!`, so a long chain
# of blocks does not grow the stack.
#
# A lifted `loop` never completes, and is followed by `unreachable`.
#
# With exception handling (PLAN §3.9, src/structurize/exceptions.jl), a block that
# installs a handler becomes a `try` whose body is the tree of the block its first edge
# enters and whose handler is the tree of its handler block, and a block goes under its
# nearest dominator whose handlers it runs inside of: the nearest dominator whose stack
# of active handlers is a prefix of its own. Code after the protected body therefore
# follows the `try` instead of nesting in the body that dominates it: such a block is
# translated in place of no branch, but as a label of where it goes, like a merge. The
# innermost label of a block that installs a handler is the `try` itself, whose results
# are then that label's arguments. A transfer out of a protected body leaves it, so the
# operations that removed handlers are gone.
#
# A value defined in a protected body and read after its `try` is then out of scope: it
# leaves through the results of the operations between its definition and the read, the
# `try` or labels, each of whose incoming transfers passes the value itself, or what it
# was carried out of an inner one as (`carry_try_values!`). These *try carries* are
# counted apart (`LiftStats.try_carries`); without exception handling there are none.

"""
    LiftError(reason, message, op)

Control flow that a lift cannot structure, at `op` (a `cfg` operation, or an operation
in it), for `reason`: `:irreducible`, `:exceptions` (exception handling the lift cannot
structure), or `:unsupported` (a terminator the lift does not know).
"""
struct LiftError <: Exception
    reason::Symbol
    message::String
    op::Op
    loc::Loc
end
LiftError(ir::IR, reason::Symbol, msg, op::Op) =
    LiftError(reason, msg, op, isalive(ir, op) ? ir.op_loc[op.id] : NO_LOC)
Base.showerror(io::IO, e::LiftError) =
    print(io, "LiftError: ", e.message, " (at ", e.op,
          e.loc == NO_LOC ? "" : ", location $(e.loc)", ")")

"""
    aliasable(ext, ir, arg::Value, input::Operand) -> Bool

Asked by a lift, of the layer whose data `ir.ext` is, before block argument `arg`, whose
only input is `input`, is replaced by it in every use: whether `input` is the same value
wherever it is evaluated, and claims no less than `arg`. The core accepts literals, and
values whose type is within `arg`'s.
"""
function aliasable(@nospecialize(ext), ir::IR, arg::Value, input::Operand)
    isliteral(input) && return true
    isvalue(input) || return false
    T, S = ir.val_type[value(input).id], ir.val_type[arg.id]
    return !(T isa Type && S isa Type) || T <: S
end

"""
    LiftStats

What a lift built, and where each value its transfers carry comes from. Every edge
argument of the `cfg` (and each of its operands, for the entry block) is one *slot*:

- `branch_slots`: carried by a `continue`, `break` or `yield`;
- `init_slots`: an operand of a `loop` entered from its one forward edge;
- `aliased`: replaced its block argument;
- `retained`: yielded by a `block` that defines a block argument with one input.

`forwarded` counts the `loop` operands that are results of the `block` before the loop,
which no edge argument stands for; `absent` the absent values among the slots carried;
`try_carries` (exit-preserving lift only) the operands that carry a value defined in a
protected body out of it, to a read after its `try`. Nothing else is carried, so the
transfers and loop operands of the output hold exactly `branch_slots + init_slots +
retained + forwarded + try_carries` operands. `whiles` and `fors` count the loops
promotion (`promote_loops!`) made `scf.while` and `scf.for`.
"""
mutable struct LiftStats
    loops::Int
    blocks::Int             # for merges
    ifs::Int
    retaining::Int          # blocks that define block arguments with one input
    branch_slots::Int
    init_slots::Int
    aliased::Int
    retained::Int
    forwarded::Int
    absent::Int
    muxes::Int              # multiplexers made before the lift (irreducible input)
    whiles::Int             # loops promoted to `scf.while`
    fors::Int               # and to `scf.for`
    trys::Int               # handlers lifted to `try`s
    try_carries::Int
end
LiftStats() = LiftStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

const FRAME_LOOP = 0x01         # a loop headed by block `block`
const FRAME_BLOCK = 0x02        # a `block` followed by block `block`

struct Frame
    kind::UInt8
    block::Int
    op::Op
end

mutable struct Lift
    ir::IR
    a::CFGBlocks
    header::BitVector               # the target of an edge back in reverse postorder
    nforward::Vector{Int}           # forward edges in, the entry's from the `cfg` counted
    frames::Vector{Frame}
    subst::Dict{Value, Operand}     # aliased block arguments
    wrap::Op                        # the `block` that completes in place of the `cfg`
    place::Vector{Int}              # where each block goes: its immediate dominator,
                                    # or with handlers the one it runs them inside of
    label::BitVector                # translated as a label of `place`, not inline
    children::Vector{Vector{Int}}   # labels of each block, outermost first
    size::Vector{Int}               # blocks under each block, itself included
    handlers::Union{Nothing, Handlers}
    stats::LiftStats
end

"""
    lift_exits!(ir, cfg::Op, H=nothing) -> LiftStats

Replace `cfg` by structured control flow with exits (see the top of this file). Its
blocks must form a reducible graph whose terminators are `br`, `condbr`, `yield`, exits
and (with `H`, the handlers the layer took, `take_handlers!`) handler-installing
terminators; otherwise a [`LiftError`](@ref) is thrown and `ir` is unchanged. The use
index, if there is one, is kept. The result is not verified.
"""
function lift_exits!(ir::IR, cfg::Op, H::Union{Nothing, Handlers} = nothing)
    checkop(ir, cfg)
    ir.op_kind[cfg.id] == K_CFG || throw(ArgumentError("$cfg is not a cfg operation"))
    a = CFGBlocks(ir, cfg)
    check_liftable(ir, a, H)
    # exits that complete the `cfg` itself, from anywhere in it
    breaks = Edge[]
    for r in regions(ir, cfg)
        walk(ir, r) do op
            isterminator(ir.op_kind[op.id]) && isexplicit(ir, op) || return
            for e in edges(ir, op)
                target(ir, e) == completion(cfg) && push!(breaks, e)
            end
        end
    end

    n = length(a.blocks)
    L = Lift(ir, a, falses(n), zeros(Int, n), Frame[], Dict{Value, Operand}(), NO_OP,
             placement(ir, a, H), falses(n), [Int[] for _ in 1:n], ones(Int, n), H,
             LiftStats())
    L.nforward[1] = 1
    for u in a.order, v in a.succs[u]
        isretreating(a, u, v) ? (L.header[v] = true) : (L.nforward[v] += 1)
    end
    for b in @view a.order[2:end]
        L.label[b] = ismerge(L, b) || L.place[b] != a.idom[b]
        L.label[b] && push!(L.children[L.place[b]], b)
    end
    foreach(reverse!, L.children)
    for b in Iterators.reverse(@view a.order[2:end])    # dominators come first in the order
        L.size[L.place[b]] += L.size[b]
    end

    batch!(ir) do
        # a `cfg` that completes is replaced by a `block` its blocks break to, which takes
        # its results; one that does not by what ends its region, built after it once
        # what follows it, which is dead, is gone
        completes = !isempty(results(ir, cfg)) || !isempty(breaks) ||
                    any(x -> ir.op_kind[terminator(ir, a.blocks[x]).id] == K_YIELD, a.order)
        loc = ir.op_loc[cfg.id]
        if completes
            b = Builder(ir, before(cfg); loc)
            nres = length(results(ir, cfg))
            L.wrap = add!(b, K_BLOCK; regions = 1)
            move_bindings!(ir, completion(cfg), 1:nres, completion(L.wrap))
            b = Builder(ir, at_end(only(regions(ir, L.wrap))); loc)
        else
            foreach(op -> discard!(ir, op), collect_after(ir, cfg))
            b = Builder(ir, at_end(ir.op_parent[cfg.id]); loc)
        end
        init = Operand[o for o in words(ir, cfg)]
        if L.header[1]
            L.stats.init_slots += length(init)
            L.stats.absent += count(isabsent, init)
        end
        run!(L, Step(STEP_TREE, 1, 0, b, init, NO_EDGE_))

        foreach(e -> retarget!(ir, e, completion(L.wrap)), breaks)
        substitute!(L)
        # what is left of the blocks (their branches, the arguments not moved out, the
        # blocks no path reaches) goes with the `cfg`
        discard!(ir, cfg)
        H === nothing || (L.stats.try_carries = carry_try_values!(ir))
    end
    return L.stats
end

# Where each block of `a` goes (see the top of this file): under its immediate dominator,
# or with handlers `H` under its nearest dominator whose active handlers are a prefix of
# its own.
function placement(ir::IR, a::CFGBlocks, H::Union{Nothing, Handlers})
    place = copy(a.idom)
    H === nothing && return place
    stacks, _ = block_handler_stacks(ir, a.cfg, a.blocks, a.succs, keys(H.tokens), H.pops)
    for b in @view a.order[2:end]
        y = a.idom[b]
        while !isprefix(stacks[y], stacks[b])
            y = a.idom[y]
        end
        place[b] = y
    end
    return place
end

const NO_EDGE_ = Edge(NO_OP, 0)

function collect_after(ir::IR, op::Op)
    out = Op[]
    cur = next_op(ir, op)
    while cur !== nothing
        push!(out, cur)
        cur = next_op(ir, cur)
    end
    return out
end

function check_liftable(ir::IR, a::CFGBlocks, H::Union{Nothing, Handlers} = nothing)
    check_terminators(ir, a; handlers = H === nothing ? () : keys(H.tokens))
    for u in a.order, (v, e) in zip(a.succs[u], a.edges[u])
        isretreating(a, u, v) && !dominates(a, v, u) &&
            throw(LiftError(ir, :irreducible, "the control flow is irreducible: block " *
                            "$(a.blocks[v]) is entered from $(a.blocks[u]), which it " *
                            "does not dominate", e.op))
    end
end

# The blocks must end in branches between them, `yield` or exits, or be one of
# `handlers`, which install a handler.
function check_terminators(ir::IR, a::CFGBlocks; handlers = ())
    for x in a.order
        r = a.blocks[x]
        t = terminator(ir, r)
        t === nothing && throw(LiftError(ir, :unsupported, "block $r has no terminator", a.cfg))
        k = ir.op_kind[t.id]
        (k == K_BR || k == K_CONDBR || k == K_YIELD) && continue
        t in handlers && continue
        ki = kindinfo(k)
        ki.terminator == EXPLICIT && EDGE_BLOCK in ki.edges &&
            throw(LiftError(ir, :unsupported, "cannot structure the edges of $k", t))
    end
end


## the translation

const STEP_TREE = 0x01      # block `x` and what it dominates, entered with `init`
const STEP_WITHIN = 0x02    # the `block`s of `x`'s merge children from the `k`-th on
const STEP_BRANCH = 0x03    # edge `succs[x][k]` of block `x`

# What remains to be translated at `b`, in the same region as what was just translated.
struct Step
    kind::UInt8
    x::Int
    k::Int
    b::Builder
    init::Union{Nothing, Vector{Operand}}   # STEP_TREE: `nothing` if bound already
    edge::Edge                              # STEP_TREE: where `init` comes from
end

function run!(L::Lift, s::Union{Nothing, Step})
    while s !== nothing
        s = s.kind == STEP_TREE ? tree!(L, s.x, s.b, s.init, s.edge) :
            s.kind == STEP_WITHIN ? within!(L, s.x, s.k, s.b) :
                                    branch!(L, s.x, s.k, s.b)
    end
end

tree_step(x, b, init, edge) = Step(STEP_TREE, x, 0, b, init, edge)
branch_step(x, k, b) = Step(STEP_BRANCH, x, k, b, nothing, NO_EDGE_)

# The translation of block `x` and everything it dominates, at `b`. `init` enters it:
# the operands for its arguments, from `edge` (`NO_EDGE_` for the `cfg`'s entry), or
# `nothing` when the arguments are bound already.
function tree!(L::Lift, x::Int, b::Builder, init::Union{Nothing, Vector{Operand}}, edge::Edge)
    ir, a = L.ir, L.a
    args = collect(arguments(ir, a.blocks[x]))
    if L.header[x]
        loc = loc_of_block(ir, a.blocks[x], b.loc)
        lp = emit!(b, K_LOOP, Vector{Any}(init); regions = 1, loc)
        body = only(regions(ir, lp))
        move_bindings!(ir, entry(a.blocks[x]), eachindex(args), entry(body))
        L.stats.loops += 1
        push!(L.frames, Frame(FRAME_LOOP, x, lp))
        bb = Builder(ir, at_end(body); loc)
        move_ops!(ir, a.blocks[x], bb)
        run!(L, Step(STEP_WITHIN, x, 1, bb, nothing, NO_EDGE_))
        pop!(L.frames)
        emit!(b, K_UNREACHABLE; loc)
        return nothing
    end
    if init !== nothing
        loc = edge == NO_EDGE_ ? b.loc : ir.op_loc[edge.op.id]
        bind_inputs!(ir, L.subst, L.stats, a.blocks[x], args, init, loc, b)
    end
    move_ops!(ir, a.blocks[x], b)
    return Step(STEP_WITHIN, x, 1, b, nothing, NO_EDGE_)
end

# The arguments `args` of block `r`, which has one forward predecessor and no back edge,
# entered with `init`: replaced by their inputs (`subst`), or defined by a `block` at `b`
# that yields them. Both lifts' (`stats` is theirs).
function bind_inputs!(ir::IR, subst::Dict{Value, Operand}, stats::LiftStats, r::Region,
                      args::Vector{Value}, init::Vector{Operand}, loc::Loc, b::Builder)
    kept = Int[]
    for (k, (v, o)) in enumerate(zip(args, init))
        if !isabsent(o) && aliasable(ir.ext, ir, v, o)
            subst[v] = o
            stats.aliased += 1
        else
            push!(kept, k)
        end
    end
    isempty(kept) && return
    blk = emit!(b, K_BLOCK, NO_ANYS, NO_ANYS; regions = 1, loc)
    emit!(Builder(ir, at_end(only(regions(ir, blk)))), K_YIELD, Vector{Any}(init[kept]);
          loc)
    move_bindings!(ir, entry(r), kept, completion(blk))
    stats.retaining += 1
    stats.retained += length(kept)
    stats.absent += count(isabsent, init[kept])
end

loc_of_block(ir::IR, r::Region, default::Loc) =
    (f = ir.reg_first[r.id]; f == 0 ? default : ir.op_loc[f])



# Open the `block`s for the merge children of `x` from the `k`-th on, and translate its
# terminator inside them.
function within!(L::Lift, x::Int, k::Int, b::Builder)
    ir, a = L.ir, L.a
    ys = L.children[x]
    k > length(ys) && return terminator!(L, x, b)
    y = ys[k]
    args = collect(arguments(ir, a.blocks[y]))
    t = terminator(ir, a.blocks[x])
    # (a loop's header joins the forward edges in new values; another block's arguments
    # become the results)
    types = L.header[y] ? Any[type(ir, v) for v in args] : NO_ANYS
    if k == length(ys) && installs_handler(L, t)
        # the innermost label of a block that installs a handler is its `try`
        blk = try!(L, x, b, y, types)
    else
        blk = emit!(b, K_BLOCK, NO_ANYS, types; regions = 1, loc = ir.op_loc[t.id])
        L.header[y] || move_bindings!(ir, entry(a.blocks[y]), eachindex(args), completion(blk))
        L.stats.blocks += 1
        push!(L.frames, Frame(FRAME_BLOCK, y, blk))
        run!(L, Step(STEP_WITHIN, x, k + 1, Builder(ir, at_end(only(regions(ir, blk))); loc = b.loc),
                     nothing, NO_EDGE_))
        pop!(L.frames)
    end
    if L.header[y]
        # the block joins the forward edges, the loop adds the back edges
        res = collect(results(ir, blk))
        L.stats.forwarded += length(res)
        return tree_step(y, b, Operand[Operand(v) for v in res], NO_EDGE_)
    end
    return tree_step(y, b, nothing, NO_EDGE_)
end

function terminator!(L::Lift, x::Int, b::Builder)
    ir, a = L.ir, L.a
    t = terminator(ir, a.blocks[x])
    k = ir.op_kind[t.id]
    if k == K_BR
        return branch_step(x, 1, b)
    elseif k == K_CONDBR
        nest = nested_edge(L, x)
        loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
        iff = emit!(b, K_IF, Any[words(ir, t)[1]]; regions = 2, loc, flags)
        L.stats.ifs += 1
        then_r, else_r = regions(ir, iff)
        arm, empty_arm = nest == 1 ? (then_r, else_r) : (else_r, then_r)
        emit!(Builder(ir, at_end(empty_arm)), K_YIELD; loc)
        run!(L, branch_step(x, nest, Builder(ir, at_end(arm); loc)))
        return branch_step(x, 3 - nest, b)
    elseif k == K_YIELD
        # the `cfg` completes
        args = collect(words(ir, t))
        transfer!(L, b, completion(L.wrap), args, ir.op_loc[t.id], ir.op_flags[t.id];
                  owner = L.wrap)
    elseif installs_handler(L, t)
        # a `try` that nothing completes
        try!(L, x, b, 0, NO_ANYS)
        emit!(b, K_UNREACHABLE; loc = ir.op_loc[t.id])
    else
        # an exit: it stays as it is
        move_ops!(ir, t, nothing, b)
    end
    return nothing
end

# Which edge of a conditional branch from `x` to nest in the `if`: the one that only
# transfers control if exactly one does, else the one whose code is smaller.
function nested_edge(L::Lift, x::Int)
    y1, y2 = L.a.succs[x]
    t1, t2 = transfers_only(L, x, y1), transfers_only(L, x, y2)
    t1 != t2 && return t1 ? 1 : 2
    t1 && return 1
    return L.size[y2] < L.size[y1] ? 2 : 1
end

# Whether the edge from `x` to `y` only transfers control, rather than being translated
# in place by the code of `y`.
transfers_only(L::Lift, x::Int, y::Int) = isretreating(L.a, x, y) || L.label[y]

ismerge(L::Lift, y::Int) = L.nforward[y] >= 2

# The `k`-th edge of block `x`.
function branch!(L::Lift, x::Int, k::Int, b::Builder)
    ir, a = L.ir, L.a
    e, y = a.edges[x][k], a.succs[x][k]
    args = collect(edge_words(ir, e))
    t = e.op
    loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
    if isretreating(a, x, y)
        lp = frame_op(L, FRAME_LOOP, y)
        body = only(regions(ir, lp))
        emit!(b, K_CONTINUE; edges = EdgeSpec[(entry(body), Vector{Any}(args))], loc, flags)
        count_slots!(L, args)
    elseif L.label[y]
        blk = frame_op(L, FRAME_BLOCK, y)
        transfer!(L, b, completion(blk), args, loc, flags; owner = blk)
    else
        return inline_step(L, y, b, args, e)
    end
    return nothing
end

# The translation of `y` in place of edge `e` into it, at `b`.
function inline_step(L::Lift, y::Int, b::Builder, args::Vector{Operand}, e::Edge)
    if L.header[y]
        L.stats.init_slots += length(args)
        L.stats.absent += count(isabsent, args)
    end
    return tree_step(y, b, args, e)
end

installs_handler(L::Lift, t::Op) = L.handlers !== nothing && haskey(L.handlers.tokens, t)

# The `try` at `b` for the handler that block `x`'s terminator installs: its body is the
# translation of the block its first edge enters, its handler that of its handler
# block. It stands for label `y` (0: none, and nothing completes it): its results are
# `y`'s arguments, or for a loop header `y` new values of `types`.
function try!(L::Lift, x::Int, b::Builder, y::Int, types::Vector{Any})
    ir, a = L.ir, L.a
    t = terminator(ir, a.blocks[x])
    loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
    es = edges(ir, t)
    op = emit!(b, K_TRY, Any[words(ir, t)...], types;
               regions = length(es), loc, flags)
    L.stats.trys += 1
    adopt_handler!(ir.ext, ir, t, op)
    retoken!(ir, L.handlers, t, op)
    if y != 0
        L.header[y] || move_bindings!(ir, entry(a.blocks[y]),
                                      eachindex(arguments(ir, a.blocks[y])), completion(op))
        push!(L.frames, Frame(FRAME_BLOCK, y, op))
    end
    # (both successors are translated in place: the handler block has this edge alone,
    # and the protected body's first block is entered by no other forward edge, since the
    # handler is installed only here)
    for (k, r) in enumerate(regions(ir, op))
        e = a.edges[x][k]
        run!(L, inline_step(L, a.succs[x][k], Builder(ir, at_end(r); loc),
                            collect(edge_words(ir, e)), e))
    end
    y != 0 && pop!(L.frames)
    return op
end

# A `yield` where `b` is in the region of `owner`, otherwise a `break`.
function transfer!(L::Lift, b::Builder, t::Target, args, loc, flags; owner::Op)
    ir = L.ir
    r, _, _ = resolve(ir, b.pos)
    if ir.reg_owner[r.id] == owner
        emit!(b, K_YIELD, Vector{Any}(args); loc, flags)
    else
        emit!(b, K_BREAK; edges = EdgeSpec[(t, Vector{Any}(args))], loc, flags)
    end
    count_slots!(L, args)
end

function count_slots!(L::Lift, args)
    L.stats.branch_slots += length(args)
    L.stats.absent += count(isabsent, args)
end

function frame_op(L::Lift, kind::UInt8, block::Int)
    for f in Iterators.reverse(L.frames)
        f.kind == kind && f.block == block && return f.op
    end
    error("no enclosing $(kind == FRAME_LOOP ? "loop" : "block") for block $block")
end

# Replace every use of an aliased block argument by its input.
substitute!(L::Lift) = substitute_values!(L.ir, L.subst)
