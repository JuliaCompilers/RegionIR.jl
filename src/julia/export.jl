# Export: an `IR` back to `IRCode`, structured or in `:cfg` form.
#
# A layout pass walks the region tree and cuts it into basic blocks, in order: an
# operation that owns regions ends the block it is in, each of its regions starts one
# (except a `block`'s body, which only the `block` enters and which continues where it
# is), and its completion, if a transfer laid out in its regions reaches it, starts the
# block after them. A region's arguments, and the results of an operation that owns
# regions, become phis at the start of the block where their region starts or their
# operation completes; every transfer into them is recorded with the block it actually
# leaves from, and supplies one input per phi. What follows an operation that never
# completes is not exported, nor is a block of a `cfg` that only such code branches to.
#
# Within a `cfg` operation blocks keep their order. A `br` to the next block falls
# through unless it was imported from an explicit `GotoNode`; a block that would be
# empty gets one. Julia requires the true edge of a `GotoIfNot` and the normal edge of
# an `EnterNode` to fall through, so where that successor is not the next block a block
# that only jumps to it is inserted. So it is for the first edge of a `condbr` or `enter`
# whose two edges reach the same block, so that the two edges come from different
# predecessors (a phi lists each once) and a `GotoIfNot` does not jump to the block it
# falls through to (Julia rejects that). A `cfg` at the start of the function is entered
# by the function itself: its first block is the function's first, and its phis take
# their entry input (edge 0) from the `cfg` operation's operands. Exporting what
# [`IR(::IRCode)`](@ref IR) imported therefore reproduces it.

"""
    IRCode(ir::IR) -> IRCode

Export `ir`, imported from Julia IR and then possibly edited or lifted, to Julia IR.
A `julia.check_bool` right before the branch it checks (its only use, at the same
location) is exported as part of that branch, as it was imported; one left on its own, as
when DCE removes the branch, becomes a branch of its own on the same value, whose two
edges reach the code after it, so that it throws the `TypeError` a branch throws and
evaluates its operand once; its result is a phi of `false` and `true` there.

Julia's IR verifier takes a binding (a `GlobalRef`) where it checks an operand as a value
only by the rule of the running version (its `check_op`): from Julia 1.14, a constant
since world 1 of `Core` or `Core.Intrinsics`, or a constant of a top module such as
`Base`; on 1.12 and 1.13, one of `Core` or `Base`, or a constant over the IR's worlds; on
1.11, a constant. [`verify`](@ref) reports any other, naming the operation and the
operand, and export does not repair it. An editor names a known object with
`Literal(x)`, or reads the binding with a `julia.value` of it where the read should run
and uses its value. (Julia's verifier refuses most unevaluated expressions there too;
`verify` does not check expressions.)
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

# How a block ends.
const END_GOTO = 0x01       # jump to `dest`, falling through where it is the next block
const END_COND = 0x02       # `GotoIfNot cond, dest`; falls through to the next block
const END_STMT = 0x03       # the statement of terminator `op` (`return`, `unreachable`, `enter`)
const END_ENTER = 0x04      # the `EnterNode` of `try` `op`; falls through to its body
const END_LEAVE = 0x05      # `leave` of the trys `leave` (a transfer leaves their bodies);
                            # falls through to the next block, which makes the transfer
const END_CHECK = 0x06      # `GotoIfNot cond` to the block after the next: the branch of
                            # `julia.check_bool` `op`, which no branch of its own folds
const END_SKIP = 0x07       # a jump to the next block: the other edge of an END_CHECK

mutable struct OutBlock
    phis::Vector{Value}         # values defined at its start
    ops::Vector{Op}             # operations, one statement each
    ends::UInt8
    dest::Target                # where END_GOTO and END_COND jump
    op::Op                      # the operation whose location and flags the jump has
    explicit::Bool              # END_GOTO: a `GotoNode` even if it falls through
    cond::Operand               # END_COND
    trampoline::Bool            # only jumps for the block before it: `op`'s location,
                                # no flags, type or call info
    leave::Vector{Op}           # END_LEAVE
end

# A transfer into a target, from output block `from` (0: the function's entry), with one
# operand per phi.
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
    reached::Set{Target}                # targets of the transfers laid out
    live::Set{Region}                   # the blocks of `cfg`s that are laid out
    # the statement stream
    stmt::Vector{Any}
    type::Vector{Any}
    flag::Vector{UInt32}
    info_::Vector{Any}
    loc::Vector{Loc}
    ranges::Vector{UnitRange{Int}}
    ssa::Dict{Value, Int}
    opssa::Dict{Op, Int}                # the statement of an operation without results
                                        # (`cell_set`), or the `EnterNode` of a `try`
    sets::Dict{Value, Vector{Op}}       # the `cell_set`s of each cell
    checks::Dict{Op, Int}               # a check with a branch of its own: the branch's block
end

function Exporter(ir::IR, info::JuliaInfo)
    sets = Dict{Value, Vector{Op}}()
    gets = Dict{Value, Int}()
    walk(ir) do op
        k = ir.op_kind[op.id]
        if k == K_CELL_SET
            push!(get!(Vector{Op}, sets, value(words(ir, op)[1])), op)
        elseif k == K_CELL_GET
            c = value(words(ir, op)[1])
            (gets[c] = get(gets, c, 0) + 1) > 1 &&
                throw(ArgumentError("cell $c is read twice: Julia IR has one phic per cell"))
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


## layout

# Add to `acc` the targets of the transfers in region `r` that are made, and record in
# `ex.live` the blocks of each `cfg` that its entry reaches through them. What follows
# an operation that nothing completes makes no transfer.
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

# Lay out the operations of region `r` from block `cur` on.
function layout_region!(ex::Exporter, r::Region, cur::Int)
    ir = ex.ir
    for op in ops(ir, r)
        k = ir.op_kind[op.id]
        if isterminator(k)
            layout_terminator!(ex, op, cur, NO_REGION)
            return
        elseif ownsregions(k)
            cur = layout_owner!(ex, op, cur)
            cur == 0 && return          # it never completes: the rest is dead
        elseif k != K_CELL || r != ROOT
            # a cell is storage, which Julia keeps for the whole call: one declared
            # where it can run again is made unassigned there
            cur = layout_op!(ex, op, cur)
        end
    end
    error("region $r has no terminator")
end

# Lay out `op`, which owns regions, entered from block `cur`; returns the block that
# starts where it completes, or 0 if nothing completes it.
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
            # the function enters it, and nothing else enters the function's first block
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
        # Julia's normal edge of an `EnterNode` falls through: the body starts the next block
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

# Lay out block `r` of a `cfg` from output block `bi` on; `next` is the block laid out
# after it.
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

# Lay out `op`, which owns no regions, in block `cur`; returns the block that goes on
# after it. A check of a branch condition that the branch after it does not fold
# (`folds`) branches on its condition itself, both ways to a new block, where its result
# is a phi of what each way learned (`export_stmt`): the operand is evaluated once.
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
        # a transfer out of try bodies leaves them first: `leave` ends a block in Julia
        # IR, which falls through to the one making the transfer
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
            # Julia reaches a handler through a block of its own, so a phi there cannot
            # take a value on that edge: values cross it through upsilons and phics
            length(es) == 2 && !all(isabsent, edge_words(ir, es[2])) &&
                throw(ArgumentError("$t: the handler edge of an enter cannot carry values to Julia IR"))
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


## emission

# Whether block `bi`, which ends in a jump, needs a `GotoNode` for it.
function emits_goto(ex::Exporter, bi::Int)
    b = ex.blocks[bi]
    b.explicit && return true
    ex.start[b.dest] == bi + 1 || return true
    return isempty(b.phis) && isempty(b.ops)        # a block needs a statement
end

# (`IR_FLAG_UNUSED` is never exported: see facts.jl)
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
        d = ex.ir.val_def[x.id]
        d == -ROOT.id && return Core.Argument(Int(ex.ir.val_index[x.id]))
        return Core.SSAValue(ex.ssa[x])
    elseif x isa Literal
        # an object Julia's IR reads as a reference where it evaluates a value (a global,
        # an SSA value, an argument) is data as a literal: quoted, as import finds such
        # data (`Literal`)
        v = x.value
        return v isa Union{GlobalRef, Core.SSAValue, Core.Argument} ? QuoteNode(v) : v
    elseif x isa GlobalRef
        return x
    end
    error("cannot export $x as a Julia value")
end

function emit!(ex::Exporter)
    ir = ex.ir
    # number the values first: a phi input can come from a later block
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
        # (inference types an `EnterNode` `Any` and gives it no call info)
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

# The statement of a terminator, or of the jump an operation that owns regions makes,
# with that operation's location and flags.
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

# A branch whose condition is checked to be a `Bool` right before it, and used nowhere
# else, is the `GotoIfNot` the check was imported from: it checks its condition itself.
function fold_check!(ex::Exporter, b::OutBlock)
    isempty(b.ops) && return
    check = last(b.ops)
    ex.ir.op_kind[check.id] == K_JL_CHECK_BOOL && folds(ex.ir, check) || return
    pop!(b.ops)
    b.cond = words(ex.ir, check)[1]
    return
end

# Whether check `check` is folded into the branch laid out right after it (`fold_check!`),
# which may be the first of a `block` that follows it (laid out where it is).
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
        # (first in the block after the branch of its own that `layout_op!` gave it: `false`
        # from the branch's block, `true` from the one it falls through to)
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
        # the sets in code that is not exported never run
        c = value(only(words(ir, op)))
        ss = sort!([ex.opssa[s] for s in get(ex.sets, c, Op[]) if haskey(ex.opssa, s)])
        haskey(ex.ssa, c) && push!(ss, ex.ssa[c])
        sort!(ss)
        return Core.PhiCNode(Any[Core.SSAValue(i) for i in ss])
    elseif k == K_JL_PHIC
        # an upsilon in code that is not exported never runs
        vals = Any[Core.SSAValue(ex.ssa[v]) for o in words(ir, op)
                   for v in (only(results(ir, token(o))),) if haskey(ex.ssa, v)]
        return Core.PhiCNode(vals)
    end
    # (the arguments of a head that holds only data are kept as they were found)
    head = get(HEAD_OF, k, nothing)
    head === nothing || CODECS[head].class == OPERANDS || return statement(ir, op)
    return statement(x -> export_value(ex, x), ir, op)
end

# Each phi gets one input per transfer into its target. An absent input is left out,
# which means the same as listing the edge with an unassigned value.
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
    # phis nothing transfers into
    for b in ex.blocks, v in b.phis
        ex.stmt[ex.ssa[v]] === nothing && (ex.stmt[ex.ssa[v]] = Core.PhiNode())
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
        info_[i] = ex.info_[i]::CC.CallInfo
    end
    sptypes = CC.VarState[s::CC.VarState for s in info.sptypes]
    @static if VERSION >= v"1.12-"
        line = Vector{Int32}(undef, 3n)
        for (i, l) in enumerate(ex.loc)
            line[3i-2], line[3i-1], line[3i] = l
        end
        stmts = CC.InstructionStream(ex.stmt, ex.type, info_, line, ex.flag)
        old = info.debuginfo::CC.DebugInfoStream     # (an IR imported from Julia has one)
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
