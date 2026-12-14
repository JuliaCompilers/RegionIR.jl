# Preserve exits while structuring a CFG, following Ramsey, “Beyond Relooper”
# (ICFP 2022). Place blocks according to the dominator tree so each definition
# precedes all the code it dominates, in the same or an enclosing region.
#
# Emit a block's straight-line code, then nest a label (`block`) for each
# dominator-tree child with multiple forward predecessors. Put the last merge
# in reverse postorder outermost. Emit the terminator inside all the labels
# and each merge immediately after its label. Inline other children at their
# sole forward edge.
#
# A branch to a merge becomes a `break` to its label or a `yield` directly in
# the label's body. The merge arguments become label results. A loop header
# starts a `loop` whose body takes the header arguments. Forward edges supply
# the initial values, via label results if the header is a merge. Backedges
# become `continue`. A lifted loop never completes, so `unreachable` follows it.
#
# Moving a binding preserves its `Value` ID and associated layer data. For a
# non-header with one incoming edge, substitute the input wherever
# [`aliasable`](@ref) allows. A `block` at the branch site yields the rest.
#
# Lower a conditional branch as a guard. Put one edge inside an `if` and leave
# the other arm empty. The nested edge never completes the `if`, so code after
# it runs exactly when the other edge is taken. Prefer nesting a simple
# transfer or the smaller subtree to keep guards like `c || return x` shallow.
# Only nested output requires recursion. `run!` iterates within each region.
#
# With exception handling, a block that installs a handler starts a `try`.
# Its successors start the protected body and the optional handler. Place
# each block under the nearest dominator whose active handlers form a prefix
# of its own handler stack. This keeps code after a `try` outside the protected
# body even when the body dominates it. Give such blocks labels like merges.
# The `try` itself serves as the innermost label. Exiting its body removes
# the handler implicitly.
#
# A value defined in a protected body can now be out of scope at a later use.
# `carry_try_values!` forwards it through results of intervening labels and
# `try` operations. `LiftStats.try_carries` counts the extra operands. Without
# exception handling the transfers need only the original phi inputs.

"""
    LiftError(ir::IR, reason::Symbol, msg, op::Op)

A lift could not structure the control flow at `op`, either the `cfg` itself
or an operation inside it. The `reason` is `:irreducible` for a cycle with
multiple entries, `:exceptions` for unsupported exception handling, or
`:unsupported` for other unsupported constructs.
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

Return whether a lift can replace every use of `arg` with its sole input.
The input must have the same value wherever evaluated and preserve the
guarantees of `arg`. Layers can specialize this hook on `ext = ir.ext`.

The default accepts literals and SSA values. When both SSA types are Julia
types, the input type must be a subtype of the argument type.
"""
function aliasable(@nospecialize(ext), ir::IR, arg::Value, input::Operand)
    isliteral(input) && return true
    isvalue(input) || return false
    T, S = ir.val_type[value(input).id], ir.val_type[arg.id]
    return !(T isa Type && S isa Type) || T <: S
end

"""
    LiftStats

Count the operations a lift builds and the operands they carry. Before the
lift, `merge_same_args!` removes `merged` duplicate block arguments.

In the exit-preserving lift, each remaining edge argument and each `cfg`
operand supplied to the entry block accounts for one slot.

- `branch_slots` counts operands of `continue`, `break` and `yield`.
- `init_slots` counts `loop` operands supplied by a single forward edge.
- `aliased` counts inputs substituted for their block arguments.
- `retained` counts inputs yielded by a `block` to bind a single-input argument.

`forwarded` counts extra loop operands supplied by a preceding label.
`try_carries` counts extra operands that carry protected values to uses after
a `try`. The total operand count for transfers and loop initialization is
`branch_slots + init_slots + retained + forwarded + try_carries`. The `absent`
counter records absent inputs among the slots carried.

For the single-exit lift, `whiles` and `fors` count loops promoted by
`promote_loops!` to `scf.while` and `scf.for`, respectively.
"""
mutable struct LiftStats
    loops::Int
    blocks::Int             # labels for merges
    ifs::Int
    retaining::Int          # blocks that bind single-input arguments
    branch_slots::Int
    init_slots::Int
    aliased::Int
    retained::Int
    forwarded::Int
    absent::Int
    muxes::Int              # multiplexers introduced by normalization
    whiles::Int             # loops promoted to `scf.while`
    fors::Int               # loops promoted to `scf.for`
    trys::Int               # handlers lifted to `try` operations
    try_carries::Int
    merged::Int
end
LiftStats() = LiftStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

const FRAME_LOOP = 0x01         # loop headed by `block`
const FRAME_BLOCK = 0x02        # label immediately preceding `block`

struct Frame
    kind::UInt8
    block::Int
    op::Op
end

mutable struct Lift
    ir::IR
    a::CFGBlocks
    header::BitVector               # target of a backedge
    nforward::Vector{Int}           # incoming forward edges, including entry from `cfg`
    frames::Vector{Frame}
    subst::Dict{Value, Operand}     # aliased block arguments
    wrap::Op                        # wrapper that takes over `cfg` results
    place::Vector{Int}              # nearest dominator with compatible handlers
    label::BitVector                # blocks that need a label at `place`
    children::Vector{Vector{Int}}   # labels per block, outermost first
    size::Vector{Int}               # subtree size, including the block itself
    handlers::Union{Nothing, Handlers}
    stats::LiftStats
end

"""
    lift_exits!(ir, cfg::Op, H=nothing) -> LiftStats

Replace `cfg` with structured control flow that preserves exits. The graph
must be reducible. Blocks must end in `br`, `condbr`, `yield`, an exit or
a terminator that installs a handler recorded in `H` by `take_handlers!`.
A [`LiftError`](@ref) from these initial checks leaves `ir` unchanged.

The lift maintains the use index if present. It skips verification of the result.
"""
function lift_exits!(ir::IR, cfg::Op, H::Union{Nothing, Handlers} = nothing)
    checkop(ir, cfg)
    ir.op_kind[cfg.id] == K_CFG || throw(ArgumentError("$cfg is not a cfg operation"))
    a = CFGBlocks(ir, cfg)
    check_liftable(ir, a, H)
    # Nested exits can also complete the CFG.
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
    for b in Iterators.reverse(@view a.order[2:end])    # visit children before dominators
        L.size[L.place[b]] += L.size[b]
    end

    batch!(ir) do
        # A wrapper takes over the results and receives exits that complete
        # the CFG. Otherwise the lifted code ends this region and any code
        # after the CFG is dead.
        completes = !isempty(results(ir, cfg)) || !isempty(breaks) ||
                    any(x -> ir.op_kind[terminator(ir, a.blocks[x]).id] == K_YIELD, a.order)
        loc = ir.op_loc[cfg.id]
        if completes
            b = Builder(ir, before(cfg); loc)
            nres = length(results(ir, cfg))
            L.wrap = add!(b, K_BLOCK; regions = 1)
            move_bindings!(ir, completion(cfg), 1:nres, completion(L.wrap))
            b = Builder(ir, at_end(region(ir, L.wrap, :body)); loc)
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
        # Discard leftover branches, unused arguments and unreachable blocks.
        discard!(ir, cfg)
        H === nothing || (L.stats.try_carries = carry_try_values!(ir))
    end
    return L.stats
end

# Skip dominators whose protected bodies the block has already left.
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

# Only known branches and handler installations may have edges to blocks.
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


## Translation

const STEP_TREE = 0x01      # subtree rooted at `x`, entered with `init`
const STEP_WITHIN = 0x02    # remaining labels of `x`, starting at `k`
const STEP_BRANCH = 0x03    # edge `succs[x][k]`

# A pending translation step in the current region.
struct Step
    kind::UInt8
    x::Int
    k::Int
    b::Builder
    init::Union{Nothing, Vector{Operand}}   # nothing if already bound
    edge::Edge                              # source of the initial operands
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

# Translate the subtree rooted at `x`. Take initial operands from `edge`
# (NO_EDGE_ at CFG entry), or pass `nothing` if the arguments are bound.
function tree!(L::Lift, x::Int, b::Builder, init::Union{Nothing, Vector{Operand}}, edge::Edge)
    ir, a = L.ir, L.a
    args = collect(arguments(ir, a.blocks[x]))
    if L.header[x]
        loc = loc_of_block(ir, a.blocks[x], b.loc)
        lp = emit!(b, K_LOOP, Vector{Any}(init); regions = 1, loc)
        body = region(ir, lp, :body)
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

# Both lifts bind blocks with one incoming edge here. Record substitutions
# and define the remaining arguments with a `block` that yields their inputs.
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
    emit!(Builder(ir, at_end(region(ir, blk, :body))), K_YIELD, Vector{Any}(init[kept]);
          loc)
    move_bindings!(ir, entry(r), kept, completion(blk))
    stats.retaining += 1
    stats.retained += length(kept)
    stats.absent += count(isabsent, init[kept])
end

loc_of_block(ir::IR, r::Region, default::Loc) =
    (f = ir.reg_first[r.id]; f == 0 ? default : ir.op_loc[f])



# Nest the remaining labels of `x` around its terminator, starting at `k`.
function within!(L::Lift, x::Int, k::Int, b::Builder)
    ir, a = L.ir, L.a
    ys = L.children[x]
    k > length(ys) && return terminator!(L, x, b)
    y = ys[k]
    args = collect(arguments(ir, a.blocks[y]))
    t = terminator(ir, a.blocks[x])
    # A loop header needs fresh label results because its arguments become
    # loop arguments. Other labels take over the existing bindings.
    types = L.header[y] ? Any[type(ir, v) for v in args] : NO_ANYS
    if k == length(ys) && installs_handler(L, t)
        # The `try` itself serves as the innermost label.
        blk = try!(L, x, b, y, types)
    else
        blk = emit!(b, K_BLOCK, NO_ANYS, types; regions = 1, loc = ir.op_loc[t.id])
        L.header[y] || move_bindings!(ir, entry(a.blocks[y]), eachindex(args), completion(blk))
        L.stats.blocks += 1
        push!(L.frames, Frame(FRAME_BLOCK, y, blk))
        run!(L, Step(STEP_WITHIN, x, k + 1, Builder(ir, at_end(region(ir, blk, :body)); loc = b.loc),
                     nothing, NO_EDGE_))
        pop!(L.frames)
    end
    if L.header[y]
        # The label joins forward edges. The loop also handles backedges.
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
        # Forward CFG results to the wrapper.
        args = collect(words(ir, t))
        transfer!(L, b, completion(L.wrap), args, ir.op_loc[t.id], ir.op_flags[t.id];
                  owner = L.wrap)
    elseif installs_handler(L, t)
        # Without a continuation label, the `try` can never complete.
        try!(L, x, b, 0, NO_ANYS)
        emit!(b, K_UNREACHABLE; loc = ir.op_loc[t.id])
    else
        move_ops!(ir, t, nothing, b)
    end
    return nothing
end

# Prefer a transfer alone, then the smaller subtree. Break ties in edge order.
function nested_edge(L::Lift, x::Int)
    y1, y2 = L.a.succs[x]
    t1, t2 = transfers_only(L, x, y1), transfers_only(L, x, y2)
    t1 != t2 && return t1 ? 1 : 2
    t1 && return 1
    return L.size[y2] < L.size[y1] ? 2 : 1
end

# Backedges and jumps to a label need no inline code.
transfers_only(L::Lift, x::Int, y::Int) = isretreating(L.a, x, y) || L.label[y]

ismerge(L::Lift, y::Int) = L.nforward[y] >= 2

function branch!(L::Lift, x::Int, k::Int, b::Builder)
    ir, a = L.ir, L.a
    e, y = a.edges[x][k], a.succs[x][k]
    args = collect(edge_words(ir, e))
    t = e.op
    loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
    if isretreating(a, x, y)
        lp = frame_op(L, FRAME_LOOP, y)
        body = region(ir, lp, :body)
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

# Inline the subtree at `y` where edge `e` enters it.
function inline_step(L::Lift, y::Int, b::Builder, args::Vector{Operand}, e::Edge)
    if L.header[y]
        L.stats.init_slots += length(args)
        L.stats.absent += count(isabsent, args)
    end
    return tree_step(y, b, args, e)
end

installs_handler(L::Lift, t::Op) = L.handlers !== nothing && haskey(L.handlers.tokens, t)

# Translate the handler installation in `x`. The `try` serves as label `y`
# and takes over its arguments, or gets fresh results for a loop header.
# With `y == 0` there is no label and the `try` never completes.
function try!(L::Lift, x::Int, b::Builder, y::Int, types::Vector{Any})
    ir, a = L.ir, L.a
    t = terminator(ir, a.blocks[x])
    loc, flags = ir.op_loc[t.id], ir.op_flags[t.id]
    es = edges(ir, t)
    op = emit!(b, K_TRY, Any[words(ir, t)...], types;
               regions = length(es), loc, flags)
    L.stats.trys += 1
    retoken!(ir, L.handlers, t, op)
    if y != 0
        L.header[y] || move_bindings!(ir, entry(a.blocks[y]),
                                      eachindex(arguments(ir, a.blocks[y])), completion(op))
        push!(L.frames, Frame(FRAME_BLOCK, y, op))
    end
    # Only this terminator enters the handler. It also supplies the only
    # forward edge into the protected body, so both successors can be inlined.
    for (k, r) in enumerate(regions(ir, op))
        e = a.edges[x][k]
        run!(L, inline_step(L, a.succs[x][k], Builder(ir, at_end(r); loc),
                            collect(edge_words(ir, e)), e))
    end
    y != 0 && pop!(L.frames)
    return op
end

# Use `yield` directly inside `owner` and `break` from a nested region.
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

substitute!(L::Lift) = substitute_values!(L.ir, L.subst)
