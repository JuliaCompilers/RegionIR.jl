# Export structured or `:cfg` IR to Julia's `IRCode`.
#
# Layout splits the region tree into basic blocks. A region owner ends the
# current block and each of its regions starts a new one. The exception is
# `block`, whose body has a single entry and can start in the current block.
# A reachable completion starts a block after the regions. Skip any code that
# follows an operation that never completes, including CFG blocks reachable
# only from that code.
#
# Region arguments become phis at entry, and the owner's results become phis
# at completion. Record the actual source block of each transfer so it can
# supply one input per phi. If a `cfg` starts the function, its first block
# doubles as function entry. Its operands supply phi inputs on edge 0, as in
# [`IR(::IRCode)`](@ref IR).
#
# Keep the order of blocks within a `cfg`. A `br` to the next block falls
# through unless it came from a `GotoNode` or would leave the block empty.
# Julia requires fallthrough on the true edge of `GotoIfNot` and the normal
# edge of `EnterNode`. Insert a block containing just a jump when that target
# is out of order or both edges have the same destination. This gives each
# phi distinct predecessors and avoids a `GotoIfNot` that jumps to its own
# fallthrough block, which Julia rejects.

"""
    IRCode(ir::IR) -> IRCode

Export imported, edited or lifted IR to Julia's `IRCode`. Expand any
`scf.for` and `scf.while` loops with [`expand_loops!`](@ref) first.

A branch absorbs an immediately preceding `julia.check_bool` when the
condition is the check's only use and both share a source location.
Otherwise the check becomes a separate branch, even if DCE removed the
original branch. Both paths rejoin at a phi of `false` and `true`. This
evaluates the condition once and preserves the `TypeError` that Julia
throws for a non-Boolean condition.

Julia restricts which bindings (`GlobalRef`) can appear in value positions.

- Julia 1.14 and later accept constants of `Core` or `Core.Intrinsics`
  defined since world 1 and constants of top modules such as `Base`.
- Julia 1.12 and 1.13 accept bindings in `Core` and `Base` and constants
  throughout the IR's world range.
- Julia 1.11 accepts constants in the current world.

[`verify`](@ref) identifies offending operations and operands. Export leaves
them unchanged. Use `Literal(x)` for a known object, or read the binding
with `julia.value` at the intended point and use its result. Julia also
rejects most unevaluated expressions in value positions. `verify` does
not check those expressions.
"""
function CC.IRCode(ir::IR)
    info = julia_semantics(ir)
    ex = Exporter(ir, info)
    live_targets!(ex, ROOT, Set{Target}())
    entry = new_block!(ex, Value[])
    layout_region!(ex, ROOT, entry)
    emit!(ex)
    return assemble(ex)
end

# Block endings
const END_GOTO = 0x01       # jump to `dest` or fall through
const END_COND = 0x02       # `GotoIfNot` with fallthrough on true
const END_STMT = 0x03       # `return`, `unreachable` or `julia.enter`
const END_ENTER = 0x04      # a `try`'s `EnterNode` falls through to its body
const END_LEAVE = 0x05      # leave protected bodies before the transfer
const END_CHECK = 0x06      # a standalone `julia.check_bool` branches over END_SKIP
const END_SKIP = 0x07       # jump to the join on the true path of END_CHECK

mutable struct OutBlock
    phis::Vector{Value}         # values defined at its start
    ops::Vector{Op}             # operations, one statement each
    ends::UInt8
    dest::Target                # where END_GOTO and END_COND jump
    op::Op                      # source of the jump's location and flags
    explicit::Bool              # force a `GotoNode` even for fallthrough
    cond::Operand               # END_COND
    trampoline::Bool            # jump-only block that inherits just `op`'s location
    leave::Vector{Op}           # END_LEAVE
end

# A transfer supplies one operand per phi. Source block 0 denotes function entry.
struct ExportTransfer
    from::Int
    target::Target
    args::Vector{Operand}
end

mutable struct Exporter
    ir::IR
    info::JuliaInfo
    blocks::Vector{OutBlock}
    start::Dict{Target, Int}            # the block each target starts
    transfers::Vector{ExportTransfer}
    reached::Set{Target}                # targets reached during layout
    live::Set{Region}                   # reachable CFG blocks
    # Statement stream
    stmt::Vector{Any}
    type::Vector{Any}
    flag::Vector{UInt32}
    info_::Vector{Any}
    loc::Vector{Loc}
    ranges::Vector{UnitRange{Int}}
    ssa::Dict{Value, Int}
    opssa::Dict{Op, Int}                # `cell_set` index or a `try`'s `EnterNode` index
    sets::Dict{Value, Vector{Op}}       # writes to each cell
    checks::Dict{Op, Int}               # branch block for each standalone check
end

function Exporter(ir::IR, info::JuliaInfo)
    sets = Dict{Value, Vector{Op}}()
    reads = Dict{Operand, Op}()
    walk(ir) do op
        k = ir.op_kind[op.id]
        if k == K_CELL_SET
            push!(get!(Vector{Op}, sets, value(words(ir, op)[1])), op)
        elseif k == K_CELL_GET || k == K_JL_PHIC
            problem = record_read!(reads, ir, op)
            problem === nothing || throw(ArgumentError("$op: $problem"))
        end
    end
    return Exporter(ir, info, OutBlock[], Dict{Target, Int}(), ExportTransfer[], Set{Target}(),
                    Set{Region}(), Any[], Any[], UInt32[], Any[], Loc[], UnitRange{Int}[],
                    Dict{Value, Int}(), Dict{Op, Int}(), sets, Dict{Op, Int}())
end

const NO_TARGET = Target(0x00, 0)

function new_block!(ex::Exporter, phis)
    push!(ex.blocks, OutBlock(collect(Value, phis), Op[], 0x00, NO_TARGET, NO_OP, false,
                              ABSENT_OPERAND, false, Op[]))
    return length(ex.blocks)
end

function goto!(ex::Exporter, bi::Int, t::Target, op::Op; explicit::Bool = false)
    b = ex.blocks[bi]
    b.ends = END_GOTO
    b.dest = t
    b.op = op
    b.explicit = explicit
end

function transfer!(ex::Exporter, from::Int, t::Target, args)
    push!(ex.transfers, ExportTransfer(from, t, collect(Operand, args)))
    push!(ex.reached, t)
end


## Layout

# Collect reachable targets in `acc` and reachable CFG blocks in `ex.live`.
# Stop at operations whose completion no transfer reaches.
function live_targets!(ex::Exporter, r::Region, acc::Set{Target})
    ir = ex.ir
    for op in ops(ir, r)
        k = ir.op_kind[op.id]
        if isterminator(k)
            foreach(e -> push!(acc, target(ir, e)), edges(ir, op))
            return
        elseif ownsregions(k)
            inner = Set{Target}()
            if k == K_CFG
                first_r = first(regions(ir, op))
                push!(ex.live, first_r)
                work = [first_r]
                while !isempty(work)
                    out = Set{Target}()
                    live_targets!(ex, pop!(work), out)
                    union!(inner, out)
                    for t in out
                        isentry(t) && ir.reg_owner[t.id] == op || continue
                        b = entry_region(t)
                        b in ex.live || (push!(ex.live, b); push!(work, b))
                    end
                end
            else
                foreach(sub -> live_targets!(ex, sub, inner), regions(ir, op))
            end
            union!(acc, inner)
            completion(op) in inner || return
        end
    end
end

function layout_region!(ex::Exporter, r::Region, cur::Int)
    ir = ex.ir
    for op in ops(ir, r)
        k = ir.op_kind[op.id]
        if isterminator(k)
            layout_terminator!(ex, op, cur, NO_REGION)
            return
        elseif ownsregions(k)
            cur = layout_owner!(ex, op, cur)
            cur == 0 && return          # The remaining code is unreachable.
        elseif k != K_CELL || r != ROOT
            # Julia allocates cell storage for the whole call. Reset a nested
            # cell to unassigned each time execution reaches its declaration.
            cur = layout_op!(ex, op, cur)
        end
    end
    error("region $r has no terminator")
end

# Lay out the regions of `op` from block `cur`. Return the block where `op`
# completes, or 0 if its completion is unreachable.
function layout_owner!(ex::Exporter, op::Op, cur::Int)
    ir = ex.ir
    k = ir.op_kind[op.id]
    rs = regions(ir, op)
    if k == K_IF
        then_r, else_r = rs
        b = ex.blocks[cur]
        b.ends = END_COND
        b.cond = words(ir, op)[1]
        b.dest = entry(else_r)
        b.op = op
        fold_check!(ex, b)
        layout_entry!(ex, then_r)
        layout_entry!(ex, else_r)
    elseif k == K_LOOP
        body = only(rs)
        goto!(ex, cur, entry(body), op)
        transfer!(ex, cur, entry(body), words(ir, op))
        layout_entry!(ex, body)
    elseif k == K_BLOCK
        layout_region!(ex, only(rs), cur)
    elseif k == K_CFG
        live = Region[r for r in rs if r in ex.live]
        next(i) = i < length(live) ? live[i + 1] : NO_REGION
        first_r = first(live)
        b = ex.blocks[cur]
        if cur == 1 && isempty(b.phis) && isempty(b.ops) && isempty(ex.start)
            # Use the function's entry edge for the first block's phis.
            append!(b.phis, arguments(ir, first_r))
            ex.start[entry(first_r)] = cur
            transfer!(ex, 0, entry(first_r), words(ir, op))
            layout_cfg_block!(ex, first_r, next(1), cur)
        else
            goto!(ex, cur, entry(first_r), op)
            transfer!(ex, cur, entry(first_r), words(ir, op))
            layout_cfg_block!(ex, first_r, next(1), new_block!(ex, arguments(ir, first_r)))
        end
        for i in 2:length(live)
            layout_cfg_block!(ex, live[i], next(i), new_block!(ex, arguments(ir, live[i])))
        end
    elseif k == K_TRY
        # The normal edge of an `EnterNode` must fall through to the body.
        @assert cur == length(ex.blocks)
        b = ex.blocks[cur]
        b.ends = END_ENTER
        b.op = op
        foreach(r -> layout_entry!(ex, r), rs)
    elseif k == K_SCF_FOR || k == K_SCF_WHILE
        throw(ArgumentError("cannot export $k to Julia IR; expand it first with `expand_loops!`"))
    else
        throw(ArgumentError("cannot export $k to Julia IR"))
    end
    completion(op) in ex.reached || return 0
    c = new_block!(ex, results(ir, op))
    ex.start[completion(op)] = c
    return c
end

function layout_entry!(ex::Exporter, r::Region)
    bi = new_block!(ex, arguments(ex.ir, r))
    ex.start[entry(r)] = bi
    layout_region!(ex, r, bi)
end

# Start CFG block `r` at output block `bi`. The next live CFG block is `next`.
function layout_cfg_block!(ex::Exporter, r::Region, next::Region, bi::Int)
    ir = ex.ir
    ex.start[entry(r)] = bi
    cur = bi
    for op in ops(ir, r)
        k = ir.op_kind[op.id]
        if isterminator(k)
            layout_terminator!(ex, op, cur, next)
            return
        elseif ownsregions(k)
            cur = layout_owner!(ex, op, cur)
            cur == 0 && return
        elseif k != K_CELL || r != ROOT
            cur = layout_op!(ex, op, cur)
        end
    end
end

# Lay out a leaf operation and return the block where execution continues.
# A standalone condition check branches to a common join. Its phi records
# the outcome without evaluating the condition again (`export_stmt`).
function layout_op!(ex::Exporter, op::Op, cur::Int)
    ir = ex.ir
    if ir.op_kind[op.id] == K_JL_CHECK_BOOL && !folds(ir, op)
        b = ex.blocks[cur]
        b.ends = END_CHECK
        b.cond = words(ir, op)[1]
        b.op = op
        ex.blocks[new_block!(ex, Value[])].ends = END_SKIP
        ex.blocks[end].op = op
        ex.checks[op] = cur
        cur = new_block!(ex, Value[])
    end
    push!(ex.blocks[cur].ops, op)
    return cur
end

# The terminator `t` ends block `cur`. In a `cfg`, `next` is the block that follows.
function layout_terminator!(ex::Exporter, t::Op, cur::Int, next::Region)
    ir = ex.ir
    k = ir.op_kind[t.id]
    if k in (K_BR, K_CONTINUE, K_BREAK, K_YIELD, K_RETURN)
        # In Julia IR, `leave` ends a block. Emit the transfer in its successor.
        es = edges(ir, t)
        left = isempty(es) ? Op[] : left_trys(ir, first(es))
        if !isempty(left)
            @assert cur == length(ex.blocks)
            ex.blocks[cur].ends = END_LEAVE
            ex.blocks[cur].op = t
            append!(ex.blocks[cur].leave, left)
            cur = new_block!(ex, Value[])
        end
    end
    b = ex.blocks[cur]
    if k == K_BR || k == K_CONTINUE || k == K_BREAK
        e = only(edges(ir, t))
        tg = target(ir, e)
        goto!(ex, cur, tg, t; explicit = k == K_BR && ex.info.goto[t])
        transfer!(ex, cur, tg, edge_words(ir, e))
    elseif k == K_YIELD
        e = edges(ir, t)
        isempty(e) && throw(ArgumentError("$t yields to an operation that cannot complete"))
        tg = target(ir, first(e))
        goto!(ex, cur, tg, t)
        transfer!(ex, cur, tg, edge_words(ir, first(e)))
    elseif k == K_CONDBR || k == K_JL_ENTER
        es = edges(ir, t)
        fall = target(ir, es[1])
        both = length(es) == 2 && target(ir, es[2]) == fall
        if k == K_CONDBR
            b.ends = END_COND
            b.cond = words(ir, t)[1]
            b.dest = target(ir, es[2])
            b.op = t
            fold_check!(ex, b)
        else
            problem = handler_problem(ir, t)
            problem === nothing || throw(ArgumentError("$t: $problem"))
            b.ends = END_STMT
            b.op = t
        end
        if fall != entry(next) || both
            tb = new_block!(ex, Value[])
            goto!(ex, tb, fall, t; explicit = true)
            ex.blocks[tb].trampoline = true
            transfer!(ex, tb, fall, edge_words(ir, es[1]))
        else
            transfer!(ex, cur, fall, edge_words(ir, es[1]))
        end
        k == K_CONDBR && transfer!(ex, cur, b.dest, edge_words(ir, es[2]))
    elseif k == K_RETURN || k == K_UNREACHABLE
        b.ends = END_STMT
        b.op = t
    else
        throw(ArgumentError("cannot export $k to Julia IR"))
    end
end


## Emission

function emits_goto(ex::Exporter, bi::Int)
    b = ex.blocks[bi]
    b.explicit && return true
    ex.start[b.dest] == bi + 1 || return true
    return isempty(b.phis) && isempty(b.ops)        # Every block needs at least one statement.
end

# Strip `IR_FLAG_UNUSED` even if an edit set it again (see facts.jl).
function push_stmt!(ex::Exporter, @nospecialize(stmt), @nospecialize(T), flag, @nospecialize(inf), loc)
    push!(ex.stmt, stmt)
    push!(ex.type, T)
    push!(ex.flag, flag & ~UNUSED_FLAG)
    push!(ex.info_, inf)
    push!(ex.loc, loc)
    return length(ex.stmt)
end

value_type(ex::Exporter, v::Value) = something(ex.info.lattice[v], ex.ir.val_type[v.id])

export_operand(ex::Exporter, o::Operand) = export_value(ex, unpack(ex.ir, o))

function export_value(ex::Exporter, @nospecialize(x))
    if x isa Value
        is_upsilon(ex.ir, x) && throw(ArgumentError("cannot use the result of an upsilon as a value"))
        d = ex.ir.val_def[x.id]
        d == -ROOT.id && return Core.Argument(Int(ex.ir.val_index[x.id]))
        return Core.SSAValue(ex.ssa[x])
    elseif x isa Literal
        # Quote literal references so Julia treats them as data.
        v = x.value
        return v isa Union{GlobalRef, Core.SSAValue, Core.Argument} ? QuoteNode(v) : v
    elseif x isa GlobalRef
        return x
    end
    error("cannot export $x as a Julia value")
end

function emit!(ex::Exporter)
    ir = ex.ir
    # Number values first because phi inputs can come from later blocks.
    n = 0
    for (bi, b) in enumerate(ex.blocks)
        for v in b.phis
            ex.ssa[v] = (n += 1)
        end
        for op in b.ops
            n += 1
            ir.op_nres[op.id] == 0 ? (ex.opssa[op] = n) : (ex.ssa[only(results(ir, op))] = n)
        end
        if b.ends == END_STMT
            n += 1
            ir.op_kind[b.op.id] == K_JL_ENTER && (ex.ssa[only(results(ir, b.op))] = n)
        elseif b.ends == END_ENTER
            ex.opssa[b.op] = (n += 1)
        elseif b.ends in (END_LEAVE, END_COND, END_CHECK, END_SKIP) || emits_goto(ex, bi)
            n += 1
        end
    end
    for (bi, b) in enumerate(ex.blocks)
        start = length(ex.stmt) + 1
        emit_block!(ex, bi, b)
        push!(ex.ranges, start:length(ex.stmt))
    end
    @assert length(ex.stmt) == n
    fill_phis!(ex)
end

function emit_block!(ex::Exporter, bi::Int, b::OutBlock)
    ir, info = ex.ir, ex.info
    for v in b.phis
        i = push_stmt!(ex, nothing, value_type(ex, v), info.arg_flags[v], CC.NoCallInfo(),
                       info.arg_loc[v])
        @assert i == ex.ssa[v]
    end
    for op in b.ops
        res = results(ir, op)
        T = isempty(res) ? info.stmt_type[op] :
            ir.op_kind[op.id] == K_CELL ? Union{} : value_type(ex, only(res))
        i = push_stmt!(ex, export_stmt(ex, op, ir.op_kind[op.id]), T, ir.op_flags[op.id],
                       info.info[op], ir.op_loc[op.id])
        @assert i == (isempty(res) ? ex.opssa[op] : ex.ssa[only(res)])
    end
    op = b.op
    if b.ends == END_ENTER
        sc = words(ir, op)
        rs = regions(ir, op)
        handler = length(rs) == 2 ? ex.start[entry(rs[2])] : 0
        stmt = isempty(sc) ? Core.EnterNode(handler) :
                             Core.EnterNode(handler, export_operand(ex, sc[1]))
        # Inference assigns `Any` and no call info to an `EnterNode`.
        i = push_stmt!(ex, stmt, Any, ir.op_flags[op.id], CC.NoCallInfo(), ir.op_loc[op.id])
        @assert i == ex.opssa[op]
    elseif b.ends == END_LEAVE
        push_stmt!(ex, Expr(:leave, Any[Core.SSAValue(ex.opssa[t]) for t in b.leave]...),
                   Any, UInt32(0), CC.NoCallInfo(), ir.op_loc[op.id])
    elseif b.trampoline
        push_stmt!(ex, Core.GotoNode(ex.start[b.dest]), Any, UInt32(0), CC.NoCallInfo(),
                   ir.op_loc[op.id])
    elseif b.ends == END_GOTO
        emits_goto(ex, bi) || return
        push_term!(ex, op, Core.GotoNode(ex.start[b.dest]))
    elseif b.ends == END_COND
        push_term!(ex, op, Core.GotoIfNot(export_operand(ex, b.cond), ex.start[b.dest]))
    elseif b.ends == END_CHECK
        push_stmt!(ex, Core.GotoIfNot(export_operand(ex, b.cond), bi + 2), Any, UInt32(0),
                   CC.NoCallInfo(), ir.op_loc[op.id])
    elseif b.ends == END_SKIP
        push_stmt!(ex, Core.GotoNode(bi + 1), Any, UInt32(0), CC.NoCallInfo(), ir.op_loc[op.id])
    elseif b.ends == END_STMT
        k = ir.op_kind[op.id]
        stmt = if k == K_RETURN
            Core.ReturnNode(export_operand(ex, words(ir, op)[1]))
        elseif k == K_UNREACHABLE
            Core.ReturnNode()
        else # K_JL_ENTER
            es = edges(ir, op)
            handler = length(es) == 2 ? ex.start[target(ir, es[2])] : 0
            sc = words(ir, op)
            isempty(sc) ? Core.EnterNode(handler) :
                          Core.EnterNode(handler, export_operand(ex, sc[1]))
        end
        i = push_term!(ex, op, stmt)
        k == K_JL_ENTER && @assert i == ex.ssa[only(results(ir, op))]
    else
        error("block $bi has no end")
    end
end

# Copy the location and flags from the terminator or region owner that
# produced this jump.
function push_term!(ex::Exporter, op::Op, @nospecialize(stmt))
    ir, info = ex.ir, ex.info
    res = results(ir, op)
    if isterminator(ir.op_kind[op.id])
        T = isempty(res) ? info.stmt_type[op] : value_type(ex, only(res))
        flag = ir.op_flags[op.id]
        inf = info.info[op]
    else
        T, flag, inf = Any, ir.op_flags[op.id], CC.NoCallInfo()
    end
    return push_stmt!(ex, stmt, T, flag, inf, ir.op_loc[op.id])
end

# `GotoIfNot` performs the condition check itself.
function fold_check!(ex::Exporter, b::OutBlock)
    isempty(b.ops) && return
    check = last(b.ops)
    ex.ir.op_kind[check.id] == K_JL_CHECK_BOOL && folds(ex.ir, check) || return
    pop!(b.ops)
    b.cond = words(ex.ir, check)[1]
    return
end

# A following `block` emits its body in place, so look inside it for the
# branch that can absorb this check.
function folds(ir::IR, check::Op)
    br = next_op(ir, check)
    while br !== nothing && ir.op_kind[br.id] == K_BLOCK
        br = first_op(ir, only(regions(ir, br)))
    end
    br === nothing && return false
    k = ir.op_kind[br.id]
    k == K_IF || k == K_CONDBR || return false
    r = only(results(ir, check))
    c = words(ir, br)[1]
    return isvalue(c) && value(c) == r && nuses(ir, r) == 1 && ir.op_loc[check.id] == ir.op_loc[br.id]
end

function export_stmt(ex::Exporter, op::Op, k::Kind)
    ir = ex.ir
    if k == K_JL_CHECK_BOOL
        # The false path jumps straight to the join. The true path reaches
        # it through the next block.
        b = ex.checks[op]
        return Core.PhiNode(Int32[b, b + 1], Any[false, true])
    elseif k == K_JL_POP_EXCEPTION
        h = token(only(words(ir, op)))
        return Expr(:pop_exception, Core.SSAValue(ir.op_kind[h.id] == K_TRY ? ex.opssa[h] :
                                                  ex.ssa[only(results(ir, h))]))
    elseif k == K_CELL_SET
        os = words(ir, op)
        return length(os) == 1 ? Core.UpsilonNode() : Core.UpsilonNode(export_operand(ex, os[2]))
    elseif k == K_CELL
        return Core.UpsilonNode()
    elseif k == K_CELL_GET
        # Ignore writes from unreachable blocks.
        c = value(only(words(ir, op)))
        ss = sort!([ex.opssa[s] for s in get(ex.sets, c, Op[]) if haskey(ex.opssa, s)])
        haskey(ex.ssa, c) && push!(ss, ex.ssa[c])
        sort!(ss)
        return Core.PhiCNode(Any[Core.SSAValue(i) for i in ss])
    elseif k == K_JL_PHIC
        # Omit upsilons in unreachable blocks.
        vals = Any[Core.SSAValue(ex.ssa[v]) for o in words(ir, op)
                   for v in (only(results(ir, token(o))),) if haskey(ex.ssa, v)]
        return Core.PhiCNode(vals)
    end
    # Preserve literal fields exactly, including their original quoting.
    if has_literal_fields(k)
        problem = field_problem(ir, op)
        problem === nothing || throw(ArgumentError("$op: $problem"))
        return statement(ir, op)
    end
    return statement(x -> export_value(ex, x), ir, op)
end

# Supply one phi input per incoming transfer. Julia treats an omitted edge
# like an edge with an unassigned input.
function fill_phis!(ex::Exporter)
    ir = ex.ir
    preds = Dict{Target, Vector{ExportTransfer}}()
    for tr in ex.transfers
        push!(get!(Vector{ExportTransfer}, preds, tr.target), tr)
    end
    for (t, trs) in preds
        haskey(ex.start, t) || continue     # an exit
        b = ex.blocks[ex.start[t]]
        phis = isentry(t) ? arguments(ir, entry_region(t)) : results(ir, completed_op(t))
        for (k, v) in enumerate(phis)
            edges_ = Int32[]
            vals = Any[]
            for tr in trs
                o = tr.args[k]
                isabsent(o) && continue
                push!(edges_, Int32(tr.from))
                push!(vals, export_operand(ex, o))
            end
            ex.stmt[ex.ssa[v]] = Core.PhiNode(edges_, vals)
        end
    end
    # Initialize phis with no incoming transfers.
    for b in ex.blocks, v in b.phis
        ex.stmt[ex.ssa[v]] === nothing && (ex.stmt[ex.ssa[v]] = Core.PhiNode())
    end
end

# Read the argument types and lattice elements from the root region.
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
        info_[i] = ex.info_[i]::CC.CallInfo
    end
    sptypes = CC.VarState[s::CC.VarState for s in info.sptypes]
    @static if VERSION >= v"1.12-"
        line = Vector{Int32}(undef, 3n)
        for (i, l) in enumerate(ex.loc)
            line[3i-2], line[3i-1], line[3i] = l
        end
        stmts = CC.InstructionStream(ex.stmt, ex.type, info_, line, ex.flag)
        old = info.debuginfo::CC.DebugInfoStream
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
