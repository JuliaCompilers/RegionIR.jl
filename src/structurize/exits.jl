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

"""
    LiftError(reason, message, op)

Control flow that a lift cannot structure, at `op` (a `cfg` operation, or an operation
in it), for `reason`: `:irreducible`, `:exceptions` (exception handling, which is not
lifted yet), or `:unsupported` (a terminator the lift does not know).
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
wherever it is evaluated, and claims no less than `arg` (see [`refines`](@ref)). The
core accepts values and literals that refine `arg`.
"""
aliasable(@nospecialize(ext), ir::IR, arg::Value, input::Operand) =
    (isvalue(input) || isliteral(input)) && refines(ext, ir, input, Operand(arg))

"""
    LiftStats

What a lift built, and where each value its transfers carry comes from. Every edge
argument of the `cfg` (and each of its operands, for the entry block) is one *slot*:

- `branch_slots`: carried by a `continue`, `break` or `yield`;
- `init_slots`: an operand of a `loop` entered from its one forward edge;
- `aliased`: replaced its block argument;
- `retained`: yielded by a `block` that defines a block argument with one input.

`forwarded` counts the `loop` operands that are results of the `block` before the loop,
which no edge argument stands for; `absent` the absent values among the slots carried.
Nothing else is carried, so the transfers and loop operands of the output hold exactly
`branch_slots + init_slots + retained + forwarded` operands. `whiles` and `fors` count
the loops promotion (`promote_loops!`) made `scf.while` and `scf.for`.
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
end
LiftStats() = LiftStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

const FRAME_LOOP = 0x01         # a loop headed by block `block`
const FRAME_BLOCK = 0x02        # a `block` followed by block `block`

struct Frame
    kind::UInt8
    block::Int
    op::Op
end

mutable struct Lift
    ir::IR
    a::BlockGraph
    header::BitVector               # the target of an edge back in reverse postorder
    nforward::Vector{Int}           # forward edges in, the entry's from the `cfg` counted
    frames::Vector{Frame}
    subst::Dict{Value, Operand}     # aliased block arguments
    wrap::Op                        # the `block` that completes in place of the `cfg`
    children::Vector{Vector{Int}}   # merge children of each block, outermost first
    size::Vector{Int}               # blocks each block dominates, itself included
    stats::LiftStats
end

"""
    lift_exits!(ir, cfg::Op) -> LiftStats

Replace `cfg` by structured control flow with exits (see the top of this file). Its
blocks must form a reducible graph whose terminators are `br`, `condbr`, `yield` and
exits; otherwise a [`LiftError`](@ref) is thrown and `ir` is unchanged. The use index is
dropped; listeners hear nothing until the lift is done, then `:restructured`. The result
is not verified.
"""
function lift_exits!(ir::IR, cfg::Op)
    checkop(ir, cfg)
    check_idle(ir)
    ir.op_kind[cfg.id] == K_CFG || throw(ArgumentError("$cfg is not a cfg operation"))
    a = BlockGraph(ir, cfg)
    check_liftable(ir, a)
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

    drop_useindex!(ir)
    empty!(ir.domcache)
    n = length(a.blocks)
    L = Lift(ir, a, falses(n), zeros(Int, n), Frame[], Dict{Value, Operand}(), NO_OP,
             [Int[] for _ in 1:n], ones(Int, n), LiftStats())
    L.nforward[1] = 1
    for u in a.order, v in a.succs[u]
        isretreating(a, u, v) ? (L.header[v] = true) : (L.nforward[v] += 1)
    end
    for b in @view a.order[2:end]
        ismerge(L, b) && push!(L.children[a.idom[b]], b)
    end
    foreach(reverse!, L.children)
    for b in Iterators.reverse(@view a.order[2:end])    # dominators come first in the order
        L.size[a.idom[b]] += L.size[b]
    end

    # the builder holds back the events of what it adds, which describe IR that is not
    # well formed yet
    ir.sealing += 1
    try
        # a `cfg` that completes is replaced by a `block` its blocks break to
        completes = !isempty(results(ir, cfg)) || !isempty(breaks) ||
                    any(x -> ir.op_kind[terminator(ir, a.blocks[x]).id] == K_YIELD, a.order)
        b = Builder(ir, before(cfg); loc = ir.op_loc[cfg.id])
        if completes
            L.wrap = add!(b, K_BLOCK; types = Any[type(ir, v) for v in results(ir, cfg)],
                          regions = 1)
            adopt_results!(ir, L.wrap, collect(results(ir, cfg)))
            ir.op_nres[cfg.id] = 0
            b = Builder(ir, at_end(only(regions(ir, L.wrap))); loc = b.loc)
        end
        init = Operand[o for o in operands(ir, cfg)]
        if L.header[1]
            L.stats.init_slots += length(init)
            L.stats.absent += count(isabsent, init)
        end
        run!(L, Step(STEP_TREE, 1, 0, b, init, NO_EDGE_))

        for e in breaks
            ir.edge_target[edge_row(ir, e)] = completion(L.wrap)
        end
        substitute!(L)
        # what is left of the blocks: their branches, the arguments not adopted, and
        # the blocks no path reaches
        for r in regions(ir, cfg)
            filter!(v -> ir.val_def[v.id] == -r.id, ir.reg_args[r.id])
        end
        tail = completes ? Op[] : collect_after(ir, cfg)
        unlink!(ir, cfg)
        kill!(ir, cfg)
        for op in tail          # what follows a `cfg` that never completes is dead
            unlink!(ir, op)
            kill!(ir, op)
        end
    finally
        ir.sealing -= 1
        empty!(ir.pending)
    end
    notify!(ir, :restructured, NO_OP)
    return L.stats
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

function check_liftable(ir::IR, a::BlockGraph)
    check_terminators(ir, a)
    for u in a.order, (v, e) in zip(a.succs[u], a.edges[u])
        isretreating(a, u, v) && !dominates(a, v, u) &&
            throw(LiftError(ir, :irreducible, "the control flow is irreducible: block " *
                            "$(a.blocks[v]) is entered from $(a.blocks[u]), which it " *
                            "does not dominate", e.op))
    end
end

# The blocks must end in branches between them, `yield` or exits, or (with `handlers`)
# install a handler.
function check_terminators(ir::IR, a::BlockGraph; handlers::Bool = false)
    for x in a.order
        r = a.blocks[x]
        t = terminator(ir, r)
        t === nothing && throw(LiftError(ir, :unsupported, "block $r has no terminator", a.cfg))
        k = ir.op_kind[t.id]
        (k == K_BR || k == K_CONDBR || k == K_YIELD) && continue
        handlers && installs_handler(ir.ext, ir, t) && continue
        ki = kindinfo(k)
        ki.terminator == EXPLICIT && EDGE_BLOCK in ki.edges &&
            throw(LiftError(ir, :unsupported, "cannot structure the edges of $k", t))
    end
end

# Make `vals` the results of `op`, in place of those it was created with (which are
# dropped), keeping their ids.
function adopt_results!(ir::IR, op::Op, vals::Vector{Value})
    base = ir.op_res[op.id]
    for (k, v) in enumerate(vals)
        ir.val_def[ir.results[base + k].id] = 0
        ir.results[base + k] = v
        ir.val_def[v.id] = op.id
        ir.val_index[v.id] = k
    end
end

# The same for the arguments of region `r`.
function adopt_arguments!(ir::IR, r::Region, vals::Vector{Value})
    for (k, v) in enumerate(vals)
        ir.val_def[ir.reg_args[r.id][k].id] = 0
        ir.val_def[v.id] = -r.id
        ir.val_index[v.id] = k
    end
    ir.reg_args[r.id] = vals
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
        lp = emit!(b, K_LOOP, Vector{Any}(init); regions = 1,
                   region_args = [Any[type(ir, v) for v in args]], loc)
        body = only(regions(ir, lp))
        adopt_arguments!(ir, body, args)
        L.stats.loops += 1
        push!(L.frames, Frame(FRAME_LOOP, x, lp))
        bb = Builder(ir, at_end(body); loc)
        move_ops!(L, x, bb)
        run!(L, Step(STEP_WITHIN, x, 1, bb, nothing, NO_EDGE_))
        pop!(L.frames)
        emit!(b, K_UNREACHABLE; loc)
        return nothing
    end
    init === nothing || bind_one_input!(L, args, init, edge, b)
    move_ops!(L, x, b)
    return Step(STEP_WITHIN, x, 1, b, nothing, NO_EDGE_)
end

# The arguments of a block with one forward predecessor and no back edge, entered with
# `init`: replaced by their inputs, or defined by a `block` that yields them.
function bind_one_input!(L::Lift, args::Vector{Value}, init::Vector{Operand}, edge::Edge,
                         b::Builder)
    ir = L.ir
    kept = Int[]
    for (k, (v, o)) in enumerate(zip(args, init))
        if !isabsent(o) && aliasable(ir.ext, ir, v, o)
            L.subst[v] = o
            L.stats.aliased += 1
        else
            push!(kept, k)
        end
    end
    isempty(kept) && return
    loc = edge == NO_EDGE_ ? b.loc : ir.op_loc[edge.op.id]
    blk = emit!(b, K_BLOCK, NO_ANYS, Any[type(ir, args[k]) for k in kept]; regions = 1,
                loc)
    emit!(Builder(ir, at_end(only(regions(ir, blk)))), K_YIELD, Vector{Any}(init[kept]);
          loc)
    adopt_results!(ir, blk, args[kept])
    L.stats.retaining += 1
    L.stats.retained += length(kept)
    L.stats.absent += count(isabsent, init[kept])
end

loc_of_block(ir::IR, r::Region, default::Loc) =
    (f = ir.reg_first[r.id]; f == 0 ? default : ir.op_loc[f])

# Move the straight-line operations of block `x` to `b`.
move_ops!(L::Lift, x::Int, b::Builder) = move_body!(L.ir, L.a.blocks[x], b)

# Move the operations of region `r` before its terminator to `b`, keeping their ids.
function move_body!(ir::IR, r::Region, b::Builder)
    t = terminator(ir, r)
    stop = t === nothing ? Int32(0) : t.id
    cur = ir.reg_first[r.id]
    while cur != stop
        op = Op(cur)
        cur = ir.op_next[cur]
        unlink!(ir, op)
        link!(ir, op, b.pos)
        advance!(b, op)
    end
end

# Open the `block`s for the merge children of `x` from the `k`-th on, and translate its
# terminator inside them.
function within!(L::Lift, x::Int, k::Int, b::Builder)
    ir, a = L.ir, L.a
    ys = L.children[x]
    k > length(ys) && return terminator!(L, x, b)
    y = ys[k]
    args = collect(arguments(ir, a.blocks[y]))
    t = terminator(ir, a.blocks[x])
    blk = emit!(b, K_BLOCK, NO_ANYS, Any[type(ir, v) for v in args]; regions = 1,
                loc = ir.op_loc[t.id])
    L.stats.blocks += 1
    push!(L.frames, Frame(FRAME_BLOCK, y, blk))
    run!(L, Step(STEP_WITHIN, x, k + 1, Builder(ir, at_end(only(regions(ir, blk))); loc = b.loc),
                 nothing, NO_EDGE_))
    pop!(L.frames)
    if L.header[y]
        # the block joins the forward edges, the loop adds the back edges
        res = collect(results(ir, blk))
        L.stats.forwarded += length(res)
        return tree_step(y, b, Operand[Operand(v) for v in res], NO_EDGE_)
    end
    adopt_results!(ir, blk, args)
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
        iff = emit!(b, K_IF, Any[operands(ir, t)[1]]; regions = 2, loc, flags)
        L.stats.ifs += 1
        then_r, else_r = regions(ir, iff)
        arm, empty_arm = nest == 1 ? (then_r, else_r) : (else_r, then_r)
        emit!(Builder(ir, at_end(empty_arm)), K_YIELD; loc)
        run!(L, branch_step(x, nest, Builder(ir, at_end(arm); loc)))
        return branch_step(x, 3 - nest, b)
    elseif k == K_YIELD
        # the `cfg` completes
        args = collect(operands(ir, t))
        transfer!(L, b, completion(L.wrap), args, ir.op_loc[t.id], ir.op_flags[t.id];
                  owner = L.wrap)
    else
        # an exit: it stays as it is
        unlink!(ir, t)
        link!(ir, t, b.pos)
        advance!(b, t)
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
transfers_only(L::Lift, x::Int, y::Int) = isretreating(L.a, x, y) || ismerge(L, y)

ismerge(L::Lift, y::Int) = L.nforward[y] >= 2

# The `k`-th edge of block `x`.
function branch!(L::Lift, x::Int, k::Int, b::Builder)
    ir, a = L.ir, L.a
    e, y = a.edges[x][k], a.succs[x][k]
    args = collect(arguments(ir, e))
    t = e.op
    loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
    if isretreating(a, x, y)
        lp = frame_op(L, FRAME_LOOP, y)
        body = only(regions(ir, lp))
        emit!(b, K_CONTINUE; edges = EdgeSpec[(entry(body), Vector{Any}(args))], loc, flags)
        count_slots!(L, args)
    elseif ismerge(L, y)
        blk = frame_op(L, FRAME_BLOCK, y)
        transfer!(L, b, completion(blk), args, loc, flags; owner = blk)
    else
        if L.header[y]
            L.stats.init_slots += length(args)
            L.stats.absent += count(isabsent, args)
        end
        return tree_step(y, b, args, e)
    end
    return nothing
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
