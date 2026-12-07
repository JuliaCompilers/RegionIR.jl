# The structural verifier: everything that follows from kind descriptions and the
# visibility rule, independent of any dialect's type system.
#
# Visibility is lexical. A value can be used at an operation if its defining region is
# that operation's region or encloses it, and the definition comes first. An operation's
# own results are not visible inside its regions. Inside a `cfg` operation, a value
# defined in one block is visible in the blocks that block dominates. A terminator's
# results exist once it transfers control, along each of its edges (as the token of
# Julia's `enter` does in both its successors), so its edges may carry them; its own
# operands may not use them.

"""One problem the verifier found, at an operation (or `NO_OP` for the `IR` as a whole)."""
struct VerifierIssue
    op::Op
    message::String
end

struct VerifierError <: Exception
    issues::Vector{VerifierIssue}
    ir::IR
end

function Base.showerror(io::IO, err::VerifierError)
    n = length(err.issues)
    print(io, "VerifierError: ", n, n == 1 ? " problem" : " problems")
    for issue in err.issues[1:min(end, 20)]
        print(io, "\n  ")
        if issue.op != NO_OP && issue.op.id <= nops(err.ir)
            k = err.ir.op_kind[issue.op.id]
            print(io, issue.op, " (", k, ")")
            loc = err.ir.op_loc[issue.op.id]
            loc != NO_LOC && print(io, " at ", loc)
            print(io, ": ")
        end
        print(io, issue.message)
    end
    n > 20 && print(io, "\n  ...")
end

mutable struct Verifier
    ir::IR
    issues::Vector{VerifierIssue}
    dominators::Dict{Op, Dict{Region, Region}}    # per cfg: immediate dominators
end

"""
    verify(ir; profile=nothing, islands=:forbid, throw=true) -> Vector{VerifierIssue}

Check that `ir` is well formed: region structure and order, kind schemas, operand roles,
the definition each value records, visibility of every use, edge targets, the arity of
every transfer and the checks of each kind. With a `profile` (`:cfg`, `:exits` or
`:single_exit`, see [`structurize`](@ref)), also that `ir` has that form; with
`islands=:allow`, `:exits` and `:single_exit` IR may keep unstructured `cfg` islands.
Throws a `VerifierError` listing the problems, or returns them when `throw=false`.
"""
function verify(ir::IR; profile::Union{Nothing, Symbol} = nothing, islands::Symbol = :forbid,
                throw::Bool = true)
    check_profile_args(profile, islands)
    v = Verifier(ir, VerifierIssue[], Dict{Op, Dict{Region, Region}}())
    verify_region!(v, ROOT)
    verify_payloads!(v)
    if isempty(v.issues)
        for (op, msg) in layer_problems(ir.ext, ir)
            issue!(v, op, msg)
        end
    end
    # (the profile's predicates assume well-formed IR)
    profile === nothing || !isempty(v.issues) || verify_profile!(v, profile, islands)
    throw && !isempty(v.issues) && Base.throw(VerifierError(v.issues, ir))
    return v.issues
end

issue!(v::Verifier, op::Op, msg) = (push!(v.issues, VerifierIssue(op, msg)); nothing)

"""
    layer_problems(ext, ir) -> Vector{Pair{Op, String}}

Asked by [`verify`](@ref), of the layer whose data `ir.ext` is, once the IR is well formed:
what is wrong with it by the layer's own rules that a kind check cannot see, because it
depends on other operations than the one checked (see [`register_kind!`](@ref)). Edits do
not ask; `verify` does. The core has no rules of its own here.
"""
layer_problems(@nospecialize(ext), ir::IR) = Pair{Op, String}[]

# A literal is checked for handles when it is first used; only one that reaches a
# mutable object can have come to hold one since.
function verify_payloads!(v::Verifier)
    for id in v.ir.literal_mutable
        x = v.ir.literals[id]
        embeds_ir(x) && issue!(v, NO_OP, "the literal pool holds an IR handle: $(summary(x))")
    end
end

"""Verify region `r` and everything nested in it."""
function verify_region!(v::Verifier, r::Region)
    verify_arguments!(v, r)
    verify_regions!(v, (r,))
end

"""Verify `op` and everything nested in it."""
function verify_op!(v::Verifier, op::Op)
    nested = Region[]
    verify_one!(v, op, nested)
    verify_regions!(v, nested)
end

# The regions `rs` and everything nested in them, in preorder, with a stack of its own so
# that how deeply the IR nests is not limited by Julia's. A frame per region being
# verified: the operation verified last and the next one (once started), so that it
# resumes after the regions of an operation nested in it.
function verify_regions!(v::Verifier, rs)
    ir = v.ir
    stack = Tuple{Region, Int32, Int32, Bool}[(r, Int32(0), Int32(0), false)
                                             for r in Iterators.reverse(rs)]
    nested = Region[]
    while !isempty(stack)
        r, prev, cur, started = pop!(stack)
        if !started
            cur = ir.reg_first[r.id]
            if cur == 0
                issue!(v, something(owner(ir, r), NO_OP),
                       "region $r is empty; it needs a terminator")
                continue
            end
        end
        while cur != 0
            op = Op(cur)
            if ir.op_kind[cur] == NO_KIND
                issue!(v, op, "erased operation is still linked into $r")
            elseif ir.op_parent[cur] != r || ir.op_prev[cur] != prev
                issue!(v, op, "linked into $r but its parent or predecessor disagree")
            else
                last = ir.op_next[cur] == 0
                if isterminator(ir.op_kind[cur]) && !last
                    issue!(v, op, "terminator in the middle of region $r")
                elseif !isterminator(ir.op_kind[cur]) && last
                    issue!(v, op, "region $r does not end in a terminator")
                end
                verify_one!(v, op, nested)
            end
            prev = cur
            cur = ir.op_next[cur]
            isempty(nested) || break
        end
        if !isempty(nested)
            push!(stack, (r, prev, cur, true))
            for sub in Iterators.reverse(nested)
                push!(stack, (sub, Int32(0), Int32(0), false))
            end
            empty!(nested)
        else
            ir.reg_last[r.id] == prev ||
                issue!(v, NO_OP, "region $r: last operation is out of date")
        end
    end
end

function verify_arguments!(v::Verifier, r::Region)
    ir = v.ir
    for (k, a) in enumerate(ir.reg_args[r.id])
        1 <= a.id <= nvalues(ir) && ir.val_def[a.id] == -r.id && ir.val_index[a.id] == k ||
            issue!(v, something(owner(ir, r), NO_OP),
                   "argument $k ($a) of region $r does not record its definition")
    end
end

# `op` itself; its regions are added to `pending` in order, or left alone if that is
# `nothing`.
function verify_one!(v::Verifier, op::Op, pending::Union{Nothing, Vector{Region}})
    ir = v.ir
    k = ir.op_kind[op.id]
    ki = kindinfo(k)
    nissues = length(v.issues)
    try
        check_schema(ki, ir.op_nown[op.id], ir.op_nedges[op.id], ir.op_nres[op.id],
                     length(regions(ir, op)), ir.op_attrs[op.id])
    catch err
        err isa ArgumentError || rethrow()
        issue!(v, op, err.msg)
    end
    for (k, res) in enumerate(results(ir, op))
        1 <= res.id <= nvalues(ir) && ir.val_def[res.id] == op.id &&
            ir.val_index[res.id] == k ||
            issue!(v, op, "result $k ($res) does not record its definition")
    end

    words = all_operands(ir, op)
    nown = ir.op_nown[op.id]
    for (i, o) in enumerate(words)
        if i <= nown
            r = role_of(ki, i)
            if r.token != istoken(o)
                issue!(v, op, "operand $i (`$(r.name)`) " *
                              (r.token ? "must be a token" : "cannot be a token"))
            end
        elseif istoken(o)
            issue!(v, op, "edge argument $(i - nown) is a token")
        end
        if isvalue(o)
            verify_use!(v, op, i, value(o))
        elseif istoken(o)
            isalive(ir, token(o)) || issue!(v, op, "operand $i refers to erased $(token(o))")
        end
    end

    if ki.owner !== nothing
        rs = regions(ir, op)
        for r in rs
            ir.reg_owner[r.id] == op || issue!(v, op, "region $r does not record its owner")
            verify_arguments!(v, r)
        end
        pending === nothing || append!(pending, rs)
        verify_owner!(v, op)
    end
    if ki.terminator == EXPLICIT
        verify_explicit!(v, op, ki)
    elseif ki.terminator == OWNER_DIRECTED
        verify_owner_directed!(v, op)
    end
    # (a kind's check may assume what is checked above)
    length(v.issues) == nissues && verify_kind_check!(v, op)
end

# What the kind of `op` checks beyond its description (`register_kind!`'s `check`).
function verify_kind_check!(v::Verifier, op::Op)
    ki = kindinfo(v.ir.op_kind[op.id])
    ki.check === nothing && return
    for msg in ki.check(v.ir, op)
        issue!(v, op, msg)
    end
end

# The kind checks of the operations around `op`, whose contracts can say which
# terminators may sit anywhere inside them (an `scf` loop cannot be left early): what an
# edit of a terminator must keep true besides the terminator's own region.
function verify_enclosing_checks!(v::Verifier, op::Op)
    ir = v.ir
    r = ir.op_parent[op.id]
    while true
        o = owner(ir, r)
        o === nothing && return
        verify_kind_check!(v, o)
        r = ir.op_parent[o.id]
    end
end

function verify_use!(v::Verifier, user::Op, i::Integer, val::Value)
    ir = v.ir
    if !isalive(ir, val)
        issue!(v, user, "operand $i uses $val, which does not exist or was erased")
    elseif i > ir.op_nown[user.id] && ir.val_def[val.id] == user.id
        # an edge argument carrying the terminator's own result
    elseif !visible(v, val, user)
        issue!(v, user, "operand $i uses $val, which is not visible here")
    else
        # a cell's handle stands for storage, not for a value: it is the cell of a
        # cell_set or cell_get, which take nothing else there
        cell = (d = ir.val_def[val.id]; d > 0 && ir.op_kind[d] == K_CELL)
        access = i == 1 && ir.op_kind[user.id] in (K_CELL_SET, K_CELL_GET)
        cell && !access &&
            issue!(v, user, "operand $i uses the handle $val of a cell other than as the " *
                            "cell of a cell_set or cell_get")
        !cell && access && issue!(v, user, "its cell $val is not a cell's handle")
    end
end

# Whether `val` can be used at operation `user` (see the header of this file).
function visible(v::Verifier, val::Value, user::Op)
    ir = v.ir
    d = ir.val_def[val.id]
    D = d > 0 ? ir.op_parent[d] : Region(-d)
    D == NO_REGION && return false
    anchor = user
    R = ir.op_parent[user.id]
    while R != NO_REGION
        if R == D
            d < 0 && return true
            return order(ir, Op(d)) < order(ir, anchor)
        end
        o = ir.reg_owner[R.id]
        o == NO_OP && return false
        if ir.op_kind[o.id] == K_CFG && ir.reg_owner[D.id] == o
            return dominates(v, o, D, R)
        end
        anchor = o
        R = ir.op_parent[o.id]
    end
    return false
end

# Dominance between the blocks of a `cfg` operation. A block unreachable from the entry
# is dominated by every block, so nothing is reported inside dead code.
function dominates(v::Verifier, cfg::Op, a::Region, b::Region)
    idom = get!(() -> cfg_dominators(v.ir, cfg), v.dominators, cfg)
    haskey(idom, b) || return true
    while true
        a == b && return true
        p = idom[b]
        p == b && return false
        b = p
    end
end

"""The blocks each block of `cfg` can branch to, in edge order."""
function cfg_successors(ir::IR, cfg::Op)
    succs = Dict{Region, Vector{Region}}()
    for r in regions(ir, cfg)
        out = Region[]
        t = terminator(ir, r)
        if t !== nothing && isexplicit(ir, t)
            for e in edges(ir, t)
                tg = target(ir, e)
                if isentry(tg) && valid_region(ir, tg.id) && ir.reg_owner[tg.id] == cfg
                    push!(out, Region(tg.id))
                end
            end
        end
        succs[r] = out
    end
    return succs
end

# Immediate dominators of the reachable blocks (Cooper, Harvey and Kennedy); the entry
# block is its own.
function cfg_dominators(ir::IR, cfg::Op)
    blocks = regions(ir, cfg)
    isempty(blocks) && return Dict{Region, Region}()
    succs = cfg_successors(ir, cfg)
    entry_block = first(blocks)
    order = Region[]
    seen = Set{Region}()
    stack = [(entry_block, 1)]
    push!(seen, entry_block)
    while !isempty(stack)
        b, i = stack[end]
        ss = succs[b]
        if i <= length(ss)
            stack[end] = (b, i + 1)
            s = ss[i]
            if !(s in seen)
                push!(seen, s)
                push!(stack, (s, 1))
            end
        else
            push!(order, b)
            pop!(stack)
        end
    end
    reverse!(order)
    rpo = Dict(b => i for (i, b) in enumerate(order))
    preds = Dict(b => Region[] for b in order)
    for b in order, s in succs[b]
        push!(preds[s], b)
    end
    idom = Dict{Region, Region}(entry_block => entry_block)
    changed = true
    while changed
        changed = false
        for b in order
            b == entry_block && continue
            new = NO_REGION
            for p in preds[b]
                haskey(idom, p) || continue
                new = new == NO_REGION ? p : intersect_dom(idom, rpo, p, new)
            end
            if new != NO_REGION && get(idom, b, NO_REGION) != new
                idom[b] = new
                changed = true
            end
        end
    end
    return idom
end

function intersect_dom(idom, rpo, a, b)
    while a != b
        while rpo[a] > rpo[b]; a = idom[a]; end
        while rpo[b] > rpo[a]; b = idom[b]; end
    end
    return a
end

# A target an owner may transfer to: the entry of one of its regions, or its completion.
owner_may_target(ir::IR, op::Op, t::Target) =
    (isentry(t) && valid_region(ir, t.id) && ir.reg_owner[t.id] == op) || t == completion(op)

valid_region(ir::IR, id::Integer) = 1 <= id <= nregions(ir)

function verify_owner!(v::Verifier, op::Op)
    ir = v.ir
    if ir.op_kind[op.id] == K_CFG && isempty(regions(ir, op))
        issue!(v, op, "a cfg needs at least one block")
        return
    end
    nown = ir.op_nown[op.id]
    for t in entry_successors(ir, op)
        if !owner_may_target(ir, op, t)
            issue!(v, op, "entry successor $t is not one of its regions or its completion")
            continue
        end
        check_produced!(v, op, t) || continue
        idx = entry_operands(ir, op, t)
        bad = filter(i -> !(1 <= i <= nown) || istoken(operands(ir, op)[i]), idx)
        if !isempty(bad)
            issue!(v, op, "forwards operands $bad to $t, which are not its own value operands")
            continue
        end
        entry_inputs(ir, op, t) === nothing &&
            issue!(v, op, "forwards $(length(idx)) values on entry to $t, " *
                          "which takes $(length(signature(ir, t)) - length(produced(ir, op, t)))")
    end
end

# The slots an owner produces must be distinct slots of the target.
function check_produced!(v::Verifier, op::Op, t::Target)
    n = length(signature(v.ir, t))
    prod = produced(v.ir, op, t)
    allunique(prod) && all(k -> 1 <= k <= n, prod) && return true
    issue!(v, op, "produces slots $prod of $t, which has $n")
    return false
end

function verify_explicit!(v::Verifier, term::Op, ki::KindInfo)
    ir = v.ir
    r0 = ir.op_parent[term.id]
    for e in edges(ir, term)
        t = target(ir, e)
        class = ki.edges[e.k]
        if class == EDGE_BLOCK
            cfg = ir.reg_owner[r0.id]
            ok = isentry(t) && cfg != NO_OP && ir.op_kind[cfg.id] == K_CFG &&
                 valid_region(ir, t.id) && ir.reg_owner[t.id] == cfg
            ok || (issue!(v, term, "edge $(e.k) must target a block of the enclosing cfg, not $t"); continue)
        elseif class == EDGE_REENTRY
            ok = isentry(t) && valid_region(ir, t.id) &&
                 (o = owner(ir, Region(t.id)); o !== nothing && isalive(ir, o) &&
                  Region(t.id) in reentry_regions(ir, o) && encloses(ir, Region(t.id), r0))
            ok || (issue!(v, term, "edge $(e.k) must re-enter an enclosing loop, not $t"); continue)
        elseif class == EDGE_COMPLETION
            ok = iscompletion(t) && isalive(ir, Op(t.id)) &&
                 any(r -> encloses(ir, r, r0), regions(ir, Op(t.id)))
            ok || (issue!(v, term, "edge $(e.k) must complete an enclosing operation, not $t"); continue)
        elseif class == EDGE_EXIT
            t == function_exit ||
                (issue!(v, term, "edge $(e.k) must target the function exit, not $t"); continue)
        end
        check_arity!(v, e, t)
    end
end

function verify_owner_directed!(v::Verifier, term::Op)
    ir = v.ir
    r = ir.op_parent[term.id]
    o = owner(ir, r)
    if o === nothing || !ownsregions(ir.op_kind[o.id])
        issue!(v, term, "$(ir.op_kind[term.id]) outside an operation that owns regions")
        return
    end
    succs = region_successors(ir, o, r)
    if isempty(succs)
        issue!(v, term, "region $r of $(ir.op_kind[o.id]) $o cannot $(kindname(ir.op_kind[term.id]))")
        return
    end
    for e in edges(ir, term)
        t = target(ir, e)
        if !owner_may_target(ir, o, t)
            issue!(v, term, "$(ir.op_kind[o.id]) $o directs region $r to $t, " *
                            "which is not one of its regions or its completion")
            continue
        end
        check_produced!(v, o, t) || continue
        check_arity!(v, e, t)
    end
end

function check_arity!(v::Verifier, e::Edge, t::Target)
    ir = v.ir
    transfer_inputs(ir, e) === nothing || return
    o = isexplicit(ir, e.op) ? nothing : owner(ir, ir.op_parent[e.op.id])
    want = length(signature(ir, t)) - (o === nothing ? 0 : length(produced(ir, o, t)))
    issue!(v, e.op, "edge $(e.k) carries $(length(edge_slots(ir, e))) values to $t, which takes $want")
end
