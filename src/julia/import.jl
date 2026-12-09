# Import: `IRCode` to an `IR` whose root region holds one `cfg` operation, with one block
# per reachable basic block, phis as block arguments and phi inputs as edge arguments.
#
# The first block's phis take their entry inputs (edge 0) from the `cfg` operation's
# operands. Normalized on the way in: blocks unreachable from the entry are dropped (with
# the upsilons in them, from the phics that named them); the statements Julia allows
# among a block's phis are placed after them; pending new nodes are compacted first; a
# Julia 1.11 assignment of an expression to a global becomes the expression (with the
# statement's call info) and an assignment of its result.
# Everything else is kept so that exporting untouched code reproduces it: types (the
# widened type on the value, the lattice element in `lattice`), flags, call info, source
# locations, `meta`, static parameter types and `valid_worlds`.

# What `IRCode` keeps its source locations in.
const DebugInfo = @static VERSION >= v"1.12-" ? CC.DebugInfoStream : Vector{Core.LineInfoNode}

"""
    JuliaInfo

What the Julia layer keeps next to an imported `IR` ([`julia_info`](@ref) gives it): the
function's signature and metadata, and side tables for what the core does not model. A
consumer reads three fields; the others are the layer's own.

- `argtypes::Vector{Any}`: the type of each argument of the function as inference gave
  it, a lattice element (`Core.Const`, `PartialStruct`, ...) or a type, the function
  itself first. The arguments of [`ROOT`](@ref) store the widened types (`type`), and
  [`lattice`](@ref) gave the same element per argument value at import.
- `sptypes::Vector{Any}`: what inference knew of each static parameter of the method, as
  `IRCode.sptypes` holds them (`VarState`s).
- `valid_worlds`: the worlds the IR is valid in (a `WorldRange`), over which
  [`known_constant`](@ref) and [`callee`](@ref) answer, and which export keeps; `nothing`
  on Julia 1.11, whose IR records none (those queries then ask the current world).

They describe the function as imported: edits do not change them (export takes the
argument types from the arguments of [`ROOT`](@ref)).
"""
mutable struct JuliaInfo
    argtypes::Vector{Any}           # as inference gave them, lattice elements included
    sptypes::Vector{Any}            # `VarState`s
    meta::Vector{Expr}
    debuginfo::Union{Nothing, DebugInfo}    # 1.12+: the `DebugInfoStream` (its `codelocs`
                                    # unused); 1.11: the linetable; `nothing` in a layer
                                    # made for IR built by hand
    valid_worlds::Union{Nothing, CC.WorldRange}     # (1.11: always `nothing`)
    lattice::ValueMap{Any}          # the lattice element where it is not the stored type
    info::OpMap{Any}                # `CallInfo` of each statement
    stmt_type::OpMap{Any}           # statement type of a terminator, if not `Any`
    goto::OpMap{Bool}               # a `br` that was an explicit `GotoNode`
    arg_flags::ValueMap{UInt32}     # flags of the phi a value stands for (a block
                                    # argument, or a result of a `block` or `if`)
    arg_loc::ValueMap{Loc}          # location of that phi
    rules::Any                      # `nothing` (Julia's semantics), or the verifier rules of
                                    # the consumer that converted the IR (see `setlayer!`)
    constants::Vector{Any}          # per binding of the IR's pool: its `BindingFacts`
                                    # over `valid_worlds` (`UNSEEN` until asked)...
    constants_at::Union{Nothing, Tuple{CC.WorldRange, UInt}}  # ... while `valid_worlds` and the world counter are
                                    # what they were then (`nothing`: not filled)
    advances_world::Bool            # the IR has held a `latestworld` (no binding is
                                    # data, see `advances_world`)...
    world_scanned::Int              # ... among its first operations, by id
end

JuliaInfo(argtypes, sptypes, meta, debuginfo, valid_worlds) =
    JuliaInfo(argtypes, sptypes, meta, debuginfo, valid_worlds,
              ValueMap{Any}(nothing), OpMap{Any}(CC.NoCallInfo()), OpMap{Any}(Any),
              OpMap{Bool}(false), ValueMap{UInt32}(UInt32(0)), ValueMap{Loc}(NO_LOC),
              nothing, Any[], nothing, false, 0)

"""
    julia_info(ir) -> JuliaInfo

The Julia layer's data of `ir`.
"""
function julia_info(ir::IR)
    ir.ext isa JuliaInfo || throw(ArgumentError("this IR was not imported from Julia IR"))
    return ir.ext::JuliaInfo
end

"""
    ImportError(message, stmt, loc)

Julia IR that cannot be imported, at statement `stmt` (its location `loc`).
"""
struct ImportError <: Exception
    message::String
    stmt::Int
    loc::Loc
end
Base.showerror(io::IO, e::ImportError) =
    print(io, "ImportError: ", e.message, " (statement %", e.stmt, ", location ", e.loc, ")")

@static if VERSION >= v"1.12-"
    stmt_loc(code::CC.IRCode, i::Int) = CC.getdebugidx(code.debuginfo, i)::Loc
else
    stmt_loc(code::CC.IRCode, i::Int) = (Int32(code.stmts.line[i]), Int32(0), Int32(0))
end

mutable struct Importer
    code::CC.IRCode
    ir::IR
    info::JuliaInfo
    ssa::Vector{Union{Nothing, Value}}
    phis::Vector{Vector{Int}}           # the phis of each block
    stmt::Int                           # the statement being imported, for errors
    self::Int                           # an `EnterNode` whose own token may be used
    info_op::Op                         # where the statement's call info goes, if not
                                        # on the operation the statement became
end

# What `import_operand` returns for the token of the `EnterNode` being imported.
struct SelfRef end
const SELF = SelfRef()

import_error(st::Importer, msg) =
    throw(ImportError(msg, st.stmt, st.stmt == 0 ? NO_LOC : stmt_loc(st.code, st.stmt)))

# An argument of an `OPERANDS` statement, a phi input, or a value statement.
function import_operand(st::Importer, @nospecialize(x))
    if x isa Core.SSAValue
        x.id == st.self && return SELF
        1 <= x.id <= length(st.ssa) || import_error(st, "uses %$(x.id), which does not exist")
        v = st.ssa[x.id]
        v === nothing && import_error(st, "uses %$(x.id), which is not defined in reachable " *
                                          "code before this use")
        return v
    elseif x isa Core.Argument
        args = arguments(st.ir, ROOT)
        1 <= x.n <= length(args) || import_error(st, "uses argument $(x.n), which does not exist")
        return args[x.n]
    elseif x isa GlobalRef
        return x
    end
    check_no_refs(st, x)
    return Literal(x)
end

# Data must not hide a use: an `SSAValue` or `Argument` inside an unquoted expression is
# code the codec does not declare. Quoted data is data.
function check_no_refs(st::Importer, @nospecialize(x))
    if x isa Union{Core.SSAValue, Core.Argument}
        import_error(st, "holds $x where no operand is declared")
    elseif x isa Expr
        for a in x.args
            check_no_refs(st, a)
        end
    elseif x isa Union{Core.SlotNumber, Core.NewvarNode}
        import_error(st, "holds $x, which is not valid in IRCode")
    end
end

"""
    IR(code::IRCode) -> IR

Import Julia IR. The result is in `:cfg` form: a root region holding one `cfg` operation
and an `unreachable`, with one block of the `cfg` per reachable basic block.
"""
function IR(input::CC.IRCode)
    # (assigned once: the closures below capture it)
    code = isempty(input.new_nodes.stmts) ? input : CC.compact!(CC.copy(input))::CC.IRCode
    stmts = code.stmts
    nstmts = length(stmts)
    blocks = code.cfg.blocks
    nb = length(blocks)

    # reachable blocks, in reverse postorder
    live = falses(nb)
    rpo = Int[]
    stack = [(1, 1)]
    live[1] = true
    while !isempty(stack)
        b, i = stack[end]
        ss = blocks[b].succs
        if i <= length(ss)
            stack[end] = (b, i + 1)
            s = ss[i]
            if !(1 <= s <= nb)
                t = last(blocks[b].stmts)
                throw(ImportError("block $b has a successor $s, which does not exist", t,
                                  stmt_loc(code, t)))
            elseif !live[s]
                live[s] = true
                push!(stack, (s, 1))
            end
        else
            push!(rpo, b)
            pop!(stack)
        end
    end
    reverse!(rpo)

    # the phis of each block: those among its leading statements, where Julia also allows
    # values and deleted statements (`is_valid_phiblock_stmt`)
    phis = [Int[] for _ in 1:nb]
    for b in 1:nb
        for i in blocks[b].stmts
            x = stmts.stmt[i]
            x isa Core.PhiNode ? push!(phis[b], i) : phiblock_stmt(x) ? continue : break
        end
    end

    layout = Int[b for b in 1:nb if live[b]]
    region_of = Dict(b => k for (k, b) in enumerate(layout))
    region_args = [Any[CC.widenconst(stmts.type[i]) for i in phis[b]] for b in layout]

    valid_worlds = @static VERSION >= v"1.12-" ? code.valid_worlds : nothing
    debuginfo = @static VERSION >= v"1.12-" ? code.debuginfo : code.linetable
    info = JuliaInfo(copy(code.argtypes), copy(code.sptypes), copy(code.meta), debuginfo,
                     valid_worlds)
    ir = IR(Any[CC.widenconst(T) for T in code.argtypes]; ext = info)
    for (k, T) in enumerate(code.argtypes)
        T === CC.widenconst(T) || (info.lattice[arguments(ir, ROOT)[k]] = T)
    end
    st = Importer(code, ir, info, fill!(Vector{Union{Nothing, Value}}(undef, nstmts), nothing),
                  phis, 0, 0, NO_OP)

    b = Builder(ir)
    st.stmt = 0
    cfg = add!(b, K_CFG, edge_args(st, 1, 0)...; regions = length(layout), region_args)
    unreachable!(b)
    rs = regions(ir, cfg)
    for (k, blk) in enumerate(layout), (j, i) in enumerate(phis[blk])
        v = arguments(ir, rs[k])[j]
        st.ssa[i] = v
        T = stmts.type[i]
        T === CC.widenconst(T) || (info.lattice[v] = T)
        info.arg_flags[v] = stmts.flag[i] & ~UNUSED_FLAG
        info.arg_loc[v] = stmt_loc(code, i)
    end

    # upsilons that survive, for the phics that name them
    live_stmt(i) = live[CC.block_for_inst(code.cfg, i)]
    phics = Tuple{Op, Vector{Int}}[]

    for blk in rpo
        import_block!(st, blk, rs[region_of[blk]], rs, region_of, phis[blk], live_stmt, phics)
    end
    for (op, ids) in phics, (k, id) in enumerate(ids)
        write_word!(ir, Use(op, k), Operand(TAG_TOKEN, def(ir, st.ssa[id]).op.id))
    end
    return ir
end

# A statement Julia allows among a block's phis (`Compiler.is_valid_phiblock_stmt`).
phiblock_stmt(@nospecialize(x)) =
    x isa Core.PhiNode || !(x isa Union{Core.UpsilonNode, Core.PhiCNode, Core.SSAValue,
                                         Core.GotoNode, Core.GotoIfNot, Core.ReturnNode,
                                         Core.EnterNode, Expr}) ||
    (x isa Expr && x.head === :static_parameter)

# The arguments of the edge from original block `pred` (0: the function entry) into
# original block `blk`: each phi's input for that predecessor, absent if it has none.

function edge_args(st::Importer, blk::Int, pred::Int)
    stmts = st.code.stmts
    args = Any[]
    for i in st.phis[blk]
        phi = stmts.stmt[i]::Core.PhiNode
        k = findfirst(==(pred), phi.edges)
        if k === nothing || !isassigned(phi.values, k)
            push!(args, Absent())
        else
            push!(args, import_operand(st, phi.values[k]))
        end
    end
    return args
end

function import_block!(st::Importer, blk::Int, r::Region, rs, region_of, phis, live_stmt, phics)
    code, ir, info = st.code, st.ir, st.info
    stmts = code.stmts
    range = code.cfg.blocks[blk].stmts
    b = Builder(ir, r)
    nb = length(code.cfg.blocks)
    term = nothing
    for i in range
        i in phis && continue
        st.stmt = i
        stmt = stmts.stmt[i]
        loc = stmt_loc(code, i)
        b.loc = loc
        if stmt isa Union{Core.GotoNode, Core.GotoIfNot, Core.ReturnNode, Core.EnterNode}
            i == last(range) || import_error(st, "$(typeof(stmt)) in the middle of a block")
            term = i
            break
        end
        T = stmts.type[i]
        W = CC.widenconst(T)
        flags = stmts.flag[i] & ~UNUSED_FLAG
        op = if stmt isa Core.PhiNode
            import_error(st, "PhiNode after the start of its block")
        elseif stmt isa Core.PiNode
            emit!(b, K_JL_PI, Any[import_operand(st, stmt.val)], Any[W]; flags,
                  attributes = (; type = stmt.typ))
        elseif stmt isa Core.UpsilonNode
            args = isdefined(stmt, :val) ? (import_operand(st, stmt.val),) : ()
            add!(b, K_JL_UPSILON, args...; types = (W,), flags)
        elseif stmt isa Core.PhiCNode
            ids = Int[]
            for x in stmt.values
                x isa Core.SSAValue && stmts.stmt[x.id] isa Core.UpsilonNode ||
                    import_error(st, "PhiCNode names $x, which is not an UpsilonNode")
                live_stmt(x.id) && push!(ids, x.id)
            end
            op = add!(b, K_JL_PHIC, (Token(NO_OP) for _ in ids)...; types = (W,), flags)
            push!(phics, (op, ids))
            op
        elseif stmt isa Expr
            import_expr!(st, b, stmt, W, flags)
        else
            emit!(b, K_JL_VALUE, Any[import_operand(st, stmt)], Any[W]; flags)
        end
        res = only(results(ir, op))
        st.ssa[i] = res
        T === W || (info.lattice[res] = T)
        inf = stmts.info[i]
        inf isa CC.NoCallInfo || (info.info[st.info_op == NO_OP ? op : st.info_op] = inf)
        st.info_op = NO_OP
    end

    # the terminator; the next block is reachable whenever control can fall into it
    function target_args(t::Int)
        haskey(region_of, t) ||
            import_error(st, "branches to block $t, which is not a reachable block of the CFG")
        return rs[region_of[t]], edge_args(st, t, blk)
    end
    if term === nothing
        # a block that ends without a terminator goes to its one successor, or nowhere
        # (after a call that does not return)
        st.stmt = last(range)
        succs = code.cfg.blocks[blk].succs
        if isempty(succs)
            unreachable!(b)
        elseif length(succs) == 1
            r2, args = target_args(only(succs))
            emit!(b, K_BR; edges = EdgeSpec[(entry(r2), args)])
        else
            import_error(st, "a block without a terminator has $(length(succs)) successors")
        end
        return
    end
    st.stmt = term
    stmt = stmts.stmt[term]
    b.loc = stmt_loc(code, term)
    flags = stmts.flag[term] & ~UNUSED_FLAG
    op = if stmt isa Core.GotoNode
        r2, args = target_args(stmt.label)
        op = emit!(b, K_BR; edges = EdgeSpec[(entry(r2), args)], flags)
        info.goto[op] = true
        op
    elseif stmt isa Core.GotoIfNot
        rt, at = target_args(blk + 1)
        rf, af = target_args(stmt.dest)
        cond = import_operand(st, stmt.cond)
        if !is_bool_condition(ir, cond)
            cond = only(results(ir, emit!(b, K_JL_CHECK_BOOL, Any[cond], Any[Bool])))
        end
        emit!(b, K_CONDBR, Any[cond]; edges = EdgeSpec[(entry(rt), at), (entry(rf), af)], flags)
    elseif stmt isa Core.ReturnNode
        if isdefined(stmt, :val)
            emit!(b, K_RETURN, Any[import_operand(st, stmt.val)];
                  edges = EdgeSpec[(function_exit, Any[])], flags)
        else
            add!(b, K_UNREACHABLE; flags)
        end
    else # EnterNode
        scope = isdefined(stmt, :scope) ? (import_operand(st, stmt.scope),) : ()
        # a phi on either edge may take the enter's own token, which only exists once the
        # enter does: such arguments are filled in afterwards
        dests = stmt.catch_dest == 0 ? (blk + 1,) : (blk + 1, stmt.catch_dest)
        es = Any[]
        selfrefs = Tuple{Int, Int}[]
        for (k, d) in enumerate(dests)
            st.self = term
            r2, args = target_args(d)
            st.self = 0
            for (j, a) in enumerate(args)
                a === SELF && (push!(selfrefs, (k, j)); args[j] = Absent())
            end
            push!(es, (entry(r2), args))
        end
        op = add!(b, K_JL_ENTER, scope...; edges = es, flags,
                  types = (CC.widenconst(stmts.type[term]),))
        res = only(results(ir, op))
        st.ssa[term] = res
        for (k, j) in selfrefs
            write_word!(ir, Use(op, edge_slots(ir, Edge(op, k))[j]), Operand(res))
        end
        op
    end
    T = stmts.type[term]
    if ir.op_nres[op.id] == 0
        T === Any || (info.stmt_type[op] = T)
    elseif T !== CC.widenconst(T)
        info.lattice[only(results(ir, op))] = T
    end
    inf = stmts.info[term]
    inf isa CC.NoCallInfo || (info.info[op] = inf)
    return
end

codec_kind(head::Symbol) = CODECS[head].kind

function import_expr!(st::Importer, b::Builder, e::Expr, @nospecialize(W), flags)
    head = e.head
    if head === :invoke || head === :invoke_modify
        isempty(e.args) && import_error(st, "`$head` without a target")
        k = head === :invoke ? K_JL_INVOKE : K_JL_INVOKE_MODIFY
        ops = Any[import_operand(st, a) for a in e.args[2:end]]
        return emit!(b, k, ops, Any[W]; flags, attributes = (; target = e.args[1]))
    end
    if head === :(=) && length(e.args) == 2 && e.args[2] isa Expr
        # Julia 1.11 can assign the result of an expression to a global directly: import
        # the expression as an operation of its own, then assign its result
        rhs = import_expr!(st, b, e.args[2], Any, flags)
        st.info_op = rhs
        return emit!(b, codec_kind(:(=)), Any[import_operand(st, e.args[1]),
                     only(results(st.ir, rhs))], Any[W]; flags)
    end
    if head === :pop_exception
        # it names the `enter` that installed the handler, by token
        length(e.args) == 1 || import_error(st, "`pop_exception` takes one enter")
        v = import_operand(st, e.args[1])
        (v isa Value && (d = st.ir.val_def[v.id]; d > 0 && st.ir.op_kind[d] == K_JL_ENTER)) ||
            import_error(st, "`pop_exception` names $(e.args[1]), which is not an enter")
        return add!(b, K_JL_POP_EXCEPTION, Token(Op(st.ir.val_def[v.id])); types = (W,), flags)
    end
    codec = get(CODECS, head, nothing)
    codec === nothing && import_error(st, "no codec for `Expr` head `$head`")
    if codec.class == OPERANDS
        ops = Any[import_operand(st, a) for a in e.args]
    else
        ops = Any[(check_no_refs(st, a); Literal(a)) for a in e.args]
    end
    return emit!(b, codec.kind, ops, Any[W]; flags)
end
