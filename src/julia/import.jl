# Import each reachable basic block as a region of one `cfg` operation.
# Phis become block arguments and their inputs become edge arguments. The
# `cfg` operands supply inputs from the function entry (edge 0).
#
# Compact pending nodes before import. Drop unreachable blocks and remove
# their upsilons from any phics. Move statements interleaved with phis after
# the phis. On Julia 1.11, split a global assignment with an expression on
# the right into the expression, with its call info, and a store of its result.
#
# Keep widened types on values and preserve more precise facts in `lattice`.
# Save flags, call info, source locations, `meta`, static parameter types and
# `valid_worlds` for export.

const DebugInfo = @static VERSION >= v"1.12-" ? CC.DebugInfoStream : Vector{Core.LineInfoNode}

"""
    JuliaInfo

Metadata for an imported `IR`. Use [`julia_info`](@ref) to access these fields.

- `argtypes::Vector{Any}` holds the inferred argument types or lattice elements
  (`Core.Const`, `PartialStruct`, and others), starting with the function itself.
  At import, [`ROOT`](@ref) arguments store the widened types and
  [`lattice`](@ref) returns the original elements.
- `sptypes::Vector{Any}` holds the inferred static parameters as `VarState`
  objects, as in `IRCode.sptypes`.
- `valid_worlds` is the `WorldRange` over which [`known_constant`](@ref) and
  [`callee`](@ref) resolve bindings. Export preserves this range. Julia 1.11
  records no range, so the field is `nothing` and these queries use the
  current world.

The other fields are internal. Edits leave these three fields unchanged.
Export reads the current argument types from [`ROOT`](@ref).
"""
mutable struct JuliaInfo
    argtypes::Vector{Any}           # original lattice elements
    sptypes::Vector{Any}            # `VarState`s
    meta::Vector{Expr}
    debuginfo::Union{Nothing, DebugInfo}    # stream on 1.12+, line table on 1.11
    valid_worlds::Union{Nothing, CC.WorldRange}     # `nothing` on Julia 1.11
    lattice::ValueMap{Any}          # lattice elements more precise than the stored types
    info::OpMap{Any}                # `CallInfo` of each statement
    stmt_type::OpMap{Any}           # statement type of a terminator, if not `Any`
    goto::OpMap{Bool}               # a `br` that was an explicit `GotoNode`
    arg_flags::ValueMap{UInt32}     # phi flags on block arguments and structured results
    arg_loc::ValueMap{Loc}          # source locations of those phis
    rules::Any                      # consumer rules after `setlayer!`, otherwise `nothing`
    constants::Vector{Any}          # `BindingFacts` per binding, initially `UNSEEN`
    constants_at::Union{Nothing, Tuple{CC.WorldRange, UInt}}  # cache key for `constants`
    advances_world::Bool            # true once the IR has held a `latestworld`
    world_scanned::Int              # highest operation ID checked for `latestworld`
end

JuliaInfo(argtypes, sptypes, meta, debuginfo, valid_worlds) =
    JuliaInfo(argtypes, sptypes, meta, debuginfo, valid_worlds,
              ValueMap{Any}(nothing), OpMap{Any}(CC.NoCallInfo()), OpMap{Any}(Any),
              OpMap{Bool}(false), ValueMap{UInt32}(UInt32(0)), ValueMap{Loc}(NO_LOC),
              nothing, Any[], nothing, false, 0)

"""
    julia_info(ir) -> JuliaInfo

Return the [`JuliaInfo`](@ref) attached to `ir`. Throw an `ArgumentError` if
the IR has no Julia layer.
"""
function julia_info(ir::IR)
    ir.ext isa JuliaInfo || throw(ArgumentError("this IR was not imported from Julia IR"))
    return ir.ext::JuliaInfo
end

"""
    IR(JuliaInfo, argtypes; world=Base.get_world_counter()) -> IR

Create an empty IR with Julia semantics, as for a kernel assembled from Julia
functions. `argtypes` is a vector or tuple of types or lattice elements such as
`Core.Const`. Its first entry describes the function itself, which
[`code_structured`](@ref) takes separately. The root arguments store the widened
types and [`lattice`](@ref) returns the given elements.

Binding queries resolve globals in `world`. Julia 1.11 records no world range, so queries use the
current world there.
"""
function IR(::Type{JuliaInfo}, argtypes::Union{Tuple, AbstractVector};
            world::UInt = Base.get_world_counter())
    @static if VERSION >= v"1.12-"
        valid_worlds = CC.WorldRange(world, world)
        debuginfo = CC.DebugInfoStream(Int32[])
    else
        valid_worlds = nothing
        debuginfo = Core.LineInfoNode[]
    end
    info = JuliaInfo(Any[argtypes...], Any[], Expr[], debuginfo, valid_worlds)
    ir = IR(Any[CC.widenconst(T) for T in argtypes]; ext = info)
    for (v, T) in zip(arguments(ir, ROOT), argtypes)
        T === CC.widenconst(T) || (info.lattice[v] = T)
    end
    return ir
end

"""
    ImportError(message, stmt, loc)

Report a failure to import Julia IR at statement `stmt` and source location `loc`.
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
    info_op::Op                         # operation that receives a split statement's call info
end

# Placeholder for an `EnterNode` that refers to its own token.
struct SelfRef end
const SELF = SelfRef()

import_error(st::Importer, msg) =
    throw(ImportError(msg, st.stmt, st.stmt == 0 ? NO_LOC : stmt_loc(st.code, st.stmt)))

# Import an expression operand, phi input or standalone value.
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

function check_no_refs(st::Importer, @nospecialize(x))
    problem = reference_problem(x)
    problem === nothing || import_error(st, problem)
end

"""
    IR(code::IRCode) -> IR

Import Julia IR in `:cfg` form. The root region contains one `cfg` operation
followed by `unreachable`. Each reachable basic block becomes a region of
the `cfg`.
"""
function IR(input::CC.IRCode)
    # Assign once because the closures below capture `code`.
    code = isempty(input.new_nodes.stmts) ? input : CC.compact!(CC.copy(input))::CC.IRCode
    stmts = code.stmts
    nstmts = length(stmts)
    blocks = code.cfg.blocks
    nb = length(blocks)

    # Visit reachable blocks in reverse postorder.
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

    # Julia permits values and deleted statements among a block's leading phis.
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

    # Resolve phic tokens once all reachable upsilons have been imported.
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

# Match `Compiler.is_valid_phiblock_stmt`.
phiblock_stmt(@nospecialize(x)) =
    x isa Core.PhiNode || !(x isa Union{Core.UpsilonNode, Core.PhiCNode, Core.SSAValue,
                                         Core.GotoNode, Core.GotoIfNot, Core.ReturnNode,
                                         Core.EnterNode, Expr}) ||
    (x isa Expr && x.head === :static_parameter)

# Collect the phi inputs for the edge from `pred` to `blk` in the original
# CFG. Predecessor 0 denotes function entry. Use `Absent()` for missing inputs.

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
            i == last(range) || import_error(st, "$(latest_string(typeof(stmt))) in the middle of a block")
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
                    import_error(st, "PhiCNode names $(latest_string(x)), which is not an UpsilonNode")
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

    # Fallthrough also requires a reachable destination.
    function target_args(t::Int)
        haskey(region_of, t) ||
            import_error(st, "branches to block $t, which is not a reachable block of the CFG")
        return rs[region_of[t]], edge_args(st, t, blk)
    end
    if term === nothing
        # Make fallthrough explicit. A call that never returns has no successor.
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
        # A phi on the normal edge can take the enter's own result. Fill in self
        # references once it exists, preserving both edges for verification.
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
        # Split the Julia 1.11 assignment so the right-hand side gets the call info.
        rhs = import_expr!(st, b, e.args[2], Any, flags)
        st.info_op = rhs
        return emit!(b, codec_kind(:(=)), Any[import_operand(st, e.args[1]),
                     only(results(st.ir, rhs))], Any[W]; flags)
    end
    if head === :pop_exception
        # Refer to the `enter` that installed the handler by token.
        length(e.args) == 1 || import_error(st, "`pop_exception` takes one enter")
        v = import_operand(st, e.args[1])
        (v isa Value && (d = st.ir.val_def[v.id]; d > 0 && st.ir.op_kind[d] == K_JL_ENTER)) ||
            import_error(st, "`pop_exception` names $(latest_string(e.args[1])), which is not an enter")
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
