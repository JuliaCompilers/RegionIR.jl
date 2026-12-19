# Check the structure, kind schemas and visibility of all uses.
#
# A definition must precede its use in the same region or an enclosing region. An
# operation's results are invisible inside its own regions. Between blocks of a `cfg`,
# visibility follows dominance. A terminator can pass its results on its edges, but cannot
# read them in its own operands. For example, both successors of Julia's `enter` can
# receive its token.

# One problem the verifier found, at an operation (or `NO_OP` for the `IR` as a whole).
struct VerifierIssue
    op::Op
    message::String
end

"""
    VerifierError

The error [`verify`](@ref) throws for malformed IR. Read `err.issues` for the same ordered
list returned by `verify(ir; throw = false)`. Each issue has two public properties,
`message` and `op`. A problem with the whole IR uses `Op(0)`, for example when a literal
holds a handle or the function body violates a profile. The record type is private.

With [`DEBUG`](@ref) enabled, the first edit that leaves invalid IR raises this error.
"""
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
    dominators::Dict{Op, Dict{Region, Region}}    # immediate dominators per cfg
end

"""
    verify(ir; profile=nothing, throw=true) -> Vector

Check region structure and operation order, kind schemas, operand roles, definitions,
visibility, edge targets and transfer arities. Run each kind's checks and the layer's
rules. Pass `:cfg`, `:exits` or `:single_exit` as `profile` to check the corresponding
form (see [`structurize`](@ref)).

Return an empty vector on success. On failure throw a [`VerifierError`](@ref), or set
`throw=false` to return the issue records. Each record has a `message` and an `op`. Issues
concerning the whole IR use `Op(0)`.
"""
function verify(ir::IR; profile::Union{Nothing, Symbol} = nothing, throw::Bool = true)
    check_profile_args(profile)
    v = Verifier(ir, VerifierIssue[], Dict{Op, Dict{Region, Region}}())
    verify_region!(v, ROOT)
    verify_payloads!(v)
    if isempty(v.issues)
        for p in layer_problems(ir.ext, ir)
            issue!(v, p.first::Op, message(p.second))
        end
    end
    # Profile checks assume well-formed IR.
    profile === nothing || !isempty(v.issues) || verify_profile!(v, profile)
    throw && !isempty(v.issues) && Base.throw(VerifierError(v.issues, ir))
    return v.issues
end

issue!(v::Verifier, op::Op, msg::String) = (push!(v.issues, VerifierIssue(op, msg)); nothing)

# Avoid converting from an unknown type. Adding a conversion method in another package
# could invalidate the verifier.
message(@nospecialize(msg)) = msg isa String ? msg : sprint(print, msg)

"""
    layer_problems(rules, ir) -> Vector{Pair{Op, String}}

Return the problems found by layer `rules` as pairs of the offending operation and a
message. Define a method for the rules you pass to [`setlayer!`](@ref) when converting the
IR to a new type system. The default returns no problems.

[`verify`](@ref) calls this once the IR passes structural checks. Use it for relationships
between operations and type rules that individual kind checks cannot enforce (see
[`register_kind!`](@ref)). Edits do not consult it directly.
"""
layer_problems(@nospecialize(ext), ir::IR) = Pair{Op, String}[]

# Only literals that reach mutable objects can acquire handles after interning.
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

# Verify regions in preorder using an explicit stack to accommodate deep nesting. Each
# frame records the region, the previous and next operations, and whether traversal has
# begun. Resume the parent after visiting all children.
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

# Verify `op` and, if requested, append its regions to `pending` in order.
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
        issue!(v, op, message(err.msg))
    end
    for (k, res) in enumerate(results(ir, op))
        1 <= res.id <= nvalues(ir) && ir.val_def[res.id] == op.id &&
            ir.val_index[res.id] == k ||
            issue!(v, op, "result $k ($res) does not record its definition")
    end

    words = all_words(ir, op)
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
    # Kind checks may assume the structural checks above passed.
    length(v.issues) == nissues && verify_kind_check!(v, op)
end

# Run the kind's custom check after validating its schema.
function verify_kind_check!(v::Verifier, op::Op)
    ki = kindinfo(v.ir.op_kind[op.id])
    ki.check === nothing && return
    for msg in ki.check(v.ir, op)
        issue!(v, op, message(msg))
    end
end

function verify_use!(v::Verifier, user::Op, i::Integer, val::Value)
    ir = v.ir
    if !isalive(ir, val)
        issue!(v, user, "operand $i uses $val, which does not exist or was erased")
    elseif i > ir.op_nown[user.id] && ir.val_def[val.id] == user.id
        # An edge can carry its terminator's own result.
    elseif !visible(v, val, user)
        issue!(v, user, "operand $i uses $val, which is not visible here")
    else
        # A cell handle denotes storage. Only the cell operand of `cell_set` or `cell_get`
        # accepts it, and both require it.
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

# Dominance between the blocks of a `cfg` operation (see `block_dominates`).
dominates(v::Verifier, cfg::Op, a::Region, b::Region) =
    block_dominates(get!(() -> cfg_dominators(v.ir, cfg), v.dominators, cfg), a, b)

# An owner can target its own completion or the entry of one of its regions.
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
        bad = Any[i for i in idx if !(i isa Int && 1 <= i <= nown) || istoken(words(ir, op)[i])]
        if !isempty(bad)
            issue!(v, op, "forwards operands $bad to $t, which are not its own value operands")
            continue
        end
        entry_inputs(ir, op, t) === nothing || continue
        msg = "forwards $(length(idx)) values on entry to $t, " *
              "which takes $(length(signature(ir, t)) - length(produced(ir, op, t)))"
        if t == completion(op) && applies_all(ir, op)
            msg *= "; as it applies all its regions, its `produced` and `entry_operands` " *
                   "must supply each of its results once"
        end
        issue!(v, op, msg)
    end
    verify_applied!(v, op)
end

# An applied region is entered by its owner alone and returns to it. If every region is
# applied, only the owner can complete itself.
function verify_applied!(v::Verifier, op::Op)
    ir = v.ir
    rs = applied_regions(ir, op)
    length(rs)::Int == 0 && return
    succs = entry_successors(ir, op)
    for i in 1:length(rs)::Int
        r = rs[i]
        if !(r isa Region && valid_region(ir, r.id) && ir.reg_owner[r.id] == op)
            issue!(v, op, "applies $r, which is not one of its regions")
            continue
        end
        has_target(succs, entry(r)) ||
            issue!(v, op, "applies region $r but does not list its entry among its entry successors")
        length(region_successors(ir, op, r))::Int == 0 ||
            issue!(v, op, "region $r is applied and cannot also have region successors")
        has_region(reentry_regions(ir, op), r) &&
            issue!(v, op, "region $r is applied and cannot also be re-entered")
        for q in regions(ir, op)
            has_target(region_successors(ir, op, q), entry(r)) &&
                issue!(v, op, "region $q yields to region $r, which is applied")
        end
    end
    applies_all(ir, op) && !has_target(succs, completion(op)) &&
        issue!(v, op, "applies all its regions but does not list its completion among its entry successors")
end

# Whether `op` applies all its regions, so that only `op` itself can complete it.
function applies_all(ir::IR, op::Op)
    rs = applied_regions(ir, op)
    own = regions(ir, op)
    (length(rs)::Int == 0 || isempty(own)) && return false
    return all(r -> has_region(rs, r), own)
end

# The slots an owner produces must be distinct slots of the target.
function check_produced!(v::Verifier, op::Op, t::Target)
    n = length(signature(v.ir, t))
    prod = produced(v.ir, op, t)
    valid_slots(prod, n) && return true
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
        left = applied_exit(ir, t, r0)
        if left !== nothing
            o = owner(ir, left)
            issue!(v, term, "edge $(e.k) leaves region $left, which $(ir.op_kind[o.id]) $o applies, for $t")
            continue
        end
        check_arity!(v, e, t)
    end
end

function has_target(ts, t::Target)
    for i in 1:length(ts)::Int
        ts[i] == t && return true
    end
    return false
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
    if length(succs)::Int == 0
        has_region(applied_regions(ir, o), r) ||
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
