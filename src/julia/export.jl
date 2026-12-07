# Export: an `IR` in `:cfg` form back to `IRCode`.
#
# Blocks are laid out in region order. A `br` to the next block falls through unless it
# was imported from an explicit `GotoNode`; a block that would be empty gets one. Julia
# requires the true edge of a `GotoIfNot` and the normal edge of an `EnterNode` to fall
# through, so where that successor is not the next block a block that only jumps to it is
# inserted. So it is for the first edge of a `condbr` or `enter` whose two edges reach the
# same block, so that the two edges come from different predecessors (a phi lists each
# once) and a `GotoIfNot` does not jump to the block it falls through to (Julia rejects
# that). The first block's phis take their entry input (edge 0) from the
# `cfg` operation's operands.

"""
    IRCode(ir::IR) -> IRCode

Export `ir`, which must be in `:cfg` form (as [`IR(::IRCode)`](@ref IR) produces), to
Julia IR.
"""
function CC.IRCode(ir::IR)
    info = julia_info(ir)
    cfg = cfg_of(ir)
    ex = Exporter(ir, info, cfg)
    layout!(ex)
    emit!(ex)
    return assemble(ex)
end

# The `cfg` operation of a function in `:cfg` form: `[cfg; unreachable]` at the root.
function cfg_of(ir::IR)
    os = collect(ops(ir, ROOT))
    length(os) == 2 && ir.op_kind[os[1].id] == K_CFG && ir.op_kind[os[2].id] == K_UNREACHABLE &&
        isempty(results(ir, os[1])) ||
        throw(ArgumentError("only IR in :cfg form can be exported to IRCode for now"))
    return os[1]
end

# One basic block of the output: a region, or a trampoline that jumps to `target`.
struct OutBlock
    region::Region              # NO_REGION for a trampoline
    target::Region              # trampoline: where it jumps
    edge::Edge                  # trampoline: the edge whose arguments it forwards
end

mutable struct Exporter
    ir::IR
    info::JuliaInfo
    cfg::Op
    blocks::Vector{OutBlock}
    number::Dict{Region, Int}           # block number of each region
    via::Dict{Edge, Int}                # edges routed through a trampoline
    # the statement stream
    stmt::Vector{Any}
    type::Vector{Any}
    flag::Vector{UInt32}
    info_::Vector{Any}
    loc::Vector{Loc}
    ranges::Vector{UnitRange{Int}}
    ssa::Dict{Value, Int}
    phis::Vector{Tuple{Int, Region}}    # (statement, block) of each phi to fill in
    used::BitVector                     # per value: whether anything uses it
end

Exporter(ir, info, cfg) = Exporter(ir, info, cfg, OutBlock[], Dict{Region, Int}(),
                                   Dict{Edge, Int}(), Any[], Any[], UInt32[], Any[], Loc[],
                                   UnitRange{Int}[], Dict{Value, Int}(), Tuple{Int, Region}[],
                                   used_values(ir))

# `IR_FLAG_UNUSED` where import found it and the statement's values are still unused (a
# terminator has none to use)
unused_flag(ex::Exporter, was::Bool, vs) =
    was && !any(v -> ex.used[v.id], vs) ? UNUSED_FLAG : UInt32(0)

const NO_EDGE = Edge(NO_OP, 0)

# Decide the block order: each region, followed by the trampolines its terminator needs.
function layout!(ex::Exporter)
    ir = ex.ir
    rs = collect(regions(ir, ex.cfg))
    for (k, r) in enumerate(rs)
        push!(ex.blocks, OutBlock(r, NO_REGION, NO_EDGE))
        ex.number[r] = length(ex.blocks)
        t = terminator(ir, r)
        next = k < length(rs) ? rs[k + 1] : NO_REGION
        kd = ir.op_kind[t.id]
        if kd == K_CONDBR || kd == K_JL_ENTER
            es = edges(ir, t)
            fall = entry_region(target(ir, es[1]))
            both = length(es) == 2 && entry_region(target(ir, es[2])) == fall
            if fall != next || both
                push!(ex.blocks, OutBlock(NO_REGION, fall, es[1]))
                ex.via[es[1]] = length(ex.blocks)
            end
        end
    end
end

block_number(ex::Exporter, r::Region) = ex.number[r]

# The block an edge comes from in the output: its terminator's, or its trampoline.
function edge_source_block(ex::Exporter, e::Edge)
    haskey(ex.via, e) && return ex.via[e]
    return ex.number[ex.ir.op_parent[e.op.id]]
end

function push_stmt!(ex::Exporter, @nospecialize(stmt), @nospecialize(T), flag, @nospecialize(inf), loc)
    push!(ex.stmt, stmt)
    push!(ex.type, T)
    push!(ex.flag, flag)
    push!(ex.info_, inf)
    push!(ex.loc, loc)
    return length(ex.stmt)
end

value_type(ex::Exporter, v::Value) = something(ex.info.lattice[v], ex.ir.val_type[v.id])

function export_operand(ex::Exporter, o::Operand)
    x = unpack(ex.ir, o)
    if x isa Value
        d = ex.ir.val_def[x.id]
        d == -ROOT.id && return Core.Argument(Int(ex.ir.val_index[x.id]))
        return Core.SSAValue(ex.ssa[x])
    elseif x isa Literal
        return x.value
    elseif x isa GlobalRef
        return x
    end
    error("cannot export $x as a Julia value")
end

function emit!(ex::Exporter)
    ir = ex.ir
    # number the values first: a phi input can come from a later block
    n = 0
    for ob in ex.blocks
        if ob.region == NO_REGION
            n += 1
            continue
        end
        for a in arguments(ir, ob.region)
            ex.ssa[a] = (n += 1)
        end
        for op in ops(ir, ob.region)
            k = ir.op_kind[op.id]
            if !isterminator(k)
                ex.ssa[only(results(ir, op))] = (n += 1)
            elseif k == K_JL_ENTER
                ex.ssa[only(results(ir, op))] = (n += 1)
            elseif emits_terminator(ex, ob, op)
                n += 1
            end
        end
    end
    for (bi, ob) in enumerate(ex.blocks)
        start = length(ex.stmt) + 1
        if ob.region == NO_REGION
            t = ob.edge.op
            push_stmt!(ex, Core.GotoNode(ex.number[ob.target]), Any, UInt32(0),
                       CC.NoCallInfo(), ir.op_loc[t.id])
        else
            emit_block!(ex, bi, ob.region)
        end
        push!(ex.ranges, start:length(ex.stmt))
    end
    @assert length(ex.stmt) == n
    fill_phis!(ex)
end

# Whether the terminator of `ob` becomes a statement, or the block falls through.
function emits_terminator(ex::Exporter, ob::OutBlock, t::Op)
    ir = ex.ir
    ir.op_kind[t.id] == K_BR || return true
    bi = ex.number[ob.region]
    tgt = entry_region(target(ir, only(edges(ir, t))))
    ex.info.goto[t] && return true
    bi < length(ex.blocks) && ex.blocks[bi + 1].region == tgt || return true
    # a block needs at least one statement
    return isempty(arguments(ir, ob.region)) && first_op(ir, ob.region) == t
end

function emit_block!(ex::Exporter, bi::Int, r::Region)
    ir, info = ex.ir, ex.info
    for a in arguments(ir, r)
        flag = info.arg_flags[a] & ~UNUSED_FLAG | unused_flag(ex, info.arg_unused[a], (a,))
        i = push_stmt!(ex, nothing, value_type(ex, a), flag, CC.NoCallInfo(), info.arg_loc[a])
        @assert i == ex.ssa[a]
        push!(ex.phis, (i, r))
    end
    for op in ops(ir, r)
        k = ir.op_kind[op.id]
        loc = ir.op_loc[op.id]
        flag = ir.op_flags[op.id] & ~UNUSED_FLAG | unused_flag(ex, info.unused[op], results(ir, op))
        inf = info.info[op]
        if !isterminator(k)
            v = only(results(ir, op))
            i = push_stmt!(ex, export_stmt(ex, op, k), value_type(ex, v), flag, inf, loc)
            @assert i == ex.ssa[v]
            continue
        end
        emits_terminator(ex, ex.blocks[bi], op) || continue
        T = ir.op_nres[op.id] == 0 ? info.stmt_type[op] : value_type(ex, only(results(ir, op)))
        stmt = if k == K_BR
            Core.GotoNode(ex.number[entry_region(target(ir, only(edges(ir, op))))])
        elseif k == K_CONDBR
            dest = ex.number[entry_region(target(ir, edges(ir, op)[2]))]
            Core.GotoIfNot(export_operand(ex, operands(ir, op)[1]), dest)
        elseif k == K_RETURN
            Core.ReturnNode(export_operand(ex, operands(ir, op)[1]))
        elseif k == K_UNREACHABLE
            Core.ReturnNode()
        elseif k == K_JL_ENTER
            es = edges(ir, op)
            # Julia reaches a handler through a block of its own, so a phi there cannot
            # take a value on that edge: values cross it through upsilons and phics
            length(es) == 2 && !all(isabsent, arguments(ir, es[2])) &&
                throw(ArgumentError("$op: the handler edge of an enter cannot carry values to Julia IR"))
            handler = length(es) == 2 ? ex.number[entry_region(target(ir, es[2]))] : 0
            sc = operands(ir, op)
            isempty(sc) ? Core.EnterNode(handler) :
                          Core.EnterNode(handler, export_operand(ex, sc[1]))
        elseif k == K_YIELD && isempty(operands(ir, op))
            Core.ReturnNode()           # completes the cfg, which is followed by unreachable
        else
            throw(ArgumentError("cannot export $k in :cfg form"))
        end
        i = push_stmt!(ex, stmt, T, flag, inf, loc)
        k == K_JL_ENTER && @assert i == ex.ssa[only(results(ir, op))]
    end
end

function export_stmt(ex::Exporter, op::Op, k::Kind)
    ir = ex.ir
    args = Any[export_operand(ex, o) for o in operands(ir, op) if !istoken(o)]
    if k == K_JL_VALUE
        return only(args)
    elseif k == K_JL_PI
        return Core.PiNode(only(args), attributes(ir, op).type)
    elseif k == K_JL_UPSILON
        return isempty(args) ? Core.UpsilonNode() : Core.UpsilonNode(only(args))
    elseif k == K_JL_PHIC
        vals = Any[Core.SSAValue(ex.ssa[only(results(ir, token(o)))]) for o in operands(ir, op)]
        return Core.PhiCNode(vals)
    elseif k == K_JL_INVOKE
        return Expr(:invoke, attributes(ir, op).target, args...)
    elseif k == K_JL_INVOKE_MODIFY
        return Expr(:invoke_modify, attributes(ir, op).target, args...)
    end
    head = get(HEAD_OF, k, nothing)
    head === nothing && throw(ArgumentError("cannot export $k to Julia IR"))
    return Expr(head, args...)
end

# Each block argument becomes a phi with one input per incoming edge. An absent input is
# left out, which means the same as listing the edge with an unassigned value.
function fill_phis!(ex::Exporter)
    ir = ex.ir
    incoming_edges = Dict{Region, Vector{Edge}}()
    for r in regions(ir, ex.cfg)
        t = terminator(ir, r)
        isexplicit(ir, t) || continue
        for e in edges(ir, t)
            tg = target(ir, e)
            isentry(tg) || continue
            push!(get!(Vector{Edge}, incoming_edges, Region(tg.id)), e)
        end
    end
    entry_block = first(regions(ir, ex.cfg))
    for (i, r) in ex.phis
        k = i - first(ex.ranges[ex.number[r]]) + 1
        preds = Int32[]
        vals = Any[]
        if r == entry_block
            o = operands(ir, ex.cfg)[k]
            if !isabsent(o)
                push!(preds, Int32(0))
                push!(vals, export_operand(ex, o))
            end
        end
        for e in get(incoming_edges, r, Edge[])
            o = arguments(ir, e)[k]
            isabsent(o) && continue
            push!(preds, Int32(edge_source_block(ex, e)))
            push!(vals, export_operand(ex, o))
        end
        ex.stmt[i] = Core.PhiNode(preds, vals)
    end
end

# The function's argument types: the root region's, with their lattice elements.
export_argtypes(ex::Exporter) = Any[value_type(ex, a) for a in arguments(ex.ir, ROOT)]

function assemble(ex::Exporter)
    ir, info = ex.ir, ex.info
    n = length(ex.stmt)
    nb = length(ex.blocks)
    bbs = [CC.BasicBlock(CC.StmtRange(first(r), last(r)), Int[], Int[]) for r in ex.ranges]
    edge!(a, b) = (push!(bbs[a].succs, b); push!(bbs[b].preds, a))
    push!(bbs[1].preds, 0)
    for (bi, r) in enumerate(ex.ranges)
        s = ex.stmt[last(r)]
        if s isa Core.GotoNode
            edge!(bi, s.label)
        elseif s isa Core.GotoIfNot
            bi < nb && edge!(bi, bi + 1)
            s.dest == bi + 1 || edge!(bi, s.dest)
        elseif s isa Core.ReturnNode
        elseif s isa Core.EnterNode
            bi < nb && edge!(bi, bi + 1)
            if s.catch_dest != 0
                edge!(bi, s.catch_dest)
                push!(bbs[s.catch_dest].preds, 0)
            end
        else
            bi < nb && edge!(bi, bi + 1)
        end
    end
    cfg = CC.CFG(bbs, Int[first(r) for r in ex.ranges[2:end]])
    info_ = Vector{CC.CallInfo}(undef, n)
    for i in 1:n
        info_[i] = ex.info_[i]
    end
    sptypes = CC.VarState[s for s in info.sptypes]
    @static if VERSION >= v"1.12-"
        line = Vector{Int32}(undef, 3n)
        for (i, l) in enumerate(ex.loc)
            line[3i-2], line[3i-1], line[3i] = l
        end
        stmts = CC.InstructionStream(ex.stmt, ex.type, info_, line, ex.flag)
        old = info.debuginfo
        di = CC.DebugInfoStream(line)
        di.def = old.def
        di.linetable = old.linetable
        di.edges = copy(old.edges)
        di.firstline = old.firstline
        return CC.IRCode(stmts, cfg, di, export_argtypes(ex), copy(info.meta), sptypes,
                         info.valid_worlds)
    else
        line = Int32[l[1] for l in ex.loc]
        stmts = CC.InstructionStream(ex.stmt, ex.type, info_, line, ex.flag)
        return CC.IRCode(stmts, cfg, copy(info.debuginfo), export_argtypes(ex),
                         copy(info.meta), sptypes)
    end
end
