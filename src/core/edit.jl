# Editing. All mutation goes through the primitives below. Each one either leaves the IR
# well formed or refuses with an `ArgumentError` and leaves it as it was. It keeps the use
# index current if there is one, lets the layer that owns the IR (`ir.ext`) update what
# it keeps (see `invalidate_facts!`), and then notifies the listeners.
#
# An edit is the editor's claim that the types and facts stored for the IR stay true:
# an operand replaced is the same value or one its type and facts allow, a type set is
# one the value has. Nothing checks that fully; with `CHECK_EDITS[]` set (the default),
# the primitives refuse what evidently breaks it (see `refines`), and check that every
# value they place is visible where it is used. The checks cost a walk up the region
# tree per use, and dominance inside a `cfg`; turn them off for speed once a pass is
# trusted, or for an edit that the claim check refuses wrongly.

"""Whether the editing primitives check visibility and types (default `true`)."""
const CHECK_EDITS = Ref(true)

"""
    EditEvent(kind, op, aux)

What a listener is told after an edit. `kind` is one of `:inserted`, `:erased`, `:moved`
(`op` is the operation), `:operand` (`aux` is the `Use`), `:replaced` (`aux` is the
replacement), `:redirected` (`aux` is the `Edge`), `:signature` (`aux` is the `Target`),
`:type` (`aux` is the `Value`; `op` is `NO_OP`) and `:attributes`. A layer may add its own
(the Julia layer's `:forgotten`, see `forget_facts!`).
"""
struct EditEvent
    kind::Symbol
    op::Op
    aux::Any
end

"""
    listen!(f, ir) -> f

Call `f(ir, event::EditEvent)` after every edit of `ir`. Remove it with `unlisten!`.
The edit is complete when `f` runs: an exception `f` throws propagates to the caller of
the edit, which is not undone. A listener added or removed while an event is announced
takes effect from the next event on.
"""
listen!(f, ir::IR) = (ir.listeners = push!(copy(ir.listeners), f); f)
unlisten!(ir::IR, f) = (ir.listeners = filter(g -> g !== f, ir.listeners); ir)

"""
    invalidate_facts!(ext, ir, event)

Called after each edit, before the listeners, for the layer whose data `ir.ext` is: it
updates what it keeps about values the edit gave a new claim (a type set by `settype!`,
say). The core keeps nothing of the kind.
"""
invalidate_facts!(@nospecialize(ext), ir::IR, ev::EditEvent) = nothing

"""
    refines(ext, ir, new::Operand, old::Operand) -> Bool

Asked, with `CHECK_EDITS` set, before operand `new` takes the place of `old`, of the
layer whose data `ir.ext` is: whether `new` is evidently the same value as `old` or a
refinement of it, so that the types and facts claimed for the IR stay true. `false`
refuses the edit. The core compares the types of values.
"""
function refines(@nospecialize(ext), ir::IR, new::Operand, old::Operand)
    isvalue(new) && isvalue(old) || return true
    T, S = ir.val_type[value(new).id], ir.val_type[value(old).id]
    return !(T isa Type && S isa Type) || T <: S
end

# Announce edits that are complete: the owning layer updates its facts for all of them
# before the first listener runs. While the builder fills operations it has not sealed,
# the events wait (see `sealing`).
function notify!(ir::IR, evs::Vector{EditEvent})
    if ir.sealing > 0
        append!(ir.pending, evs)
        return nothing
    end
    for ev in evs
        invalidate_facts!(ir.ext, ir, ev)
    end
    # (`listen!` and `unlisten!` replace the list rather than change it, so each event
    # goes to the listeners there were when it was announced)
    for ev in evs, f in ir.listeners
        f(ir, ev)
    end
    return nothing
end
notify!(ir::IR, kind::Symbol, op::Op, @nospecialize(aux = nothing)) =
    notify!(ir, [EditEvent(kind, op, aux)])

edit_error(msg) = throw(ArgumentError(msg))

# While `build!` fills an operation, the IR is incomplete and only the builder edits it.
check_idle(ir::IR) = ir.sealing == 0 ||
    edit_error("an operation is being built here; edit the IR once it is sealed")


## checks

# `on_edge`: `val` is passed on one of `user`'s edges, which may carry `user`'s results.
function check_visible(ir::IR, val::Value, user::Op, on_edge::Bool)
    isalive(ir, val) || edit_error("$val does not exist or was erased")
    CHECK_EDITS[] || return
    on_edge && ir.val_def[val.id] == user.id && return
    v = Verifier(ir, VerifierIssue[], ir.domcache)
    visible(v, val, user) ||
        edit_error("$val is not visible at $user ($(ir.op_kind[user.id]))")
end

function check_type(ir::IR, @nospecialize(new), @nospecialize(old), what)
    CHECK_EDITS[] || return
    new isa Type && old isa Type || return
    new <: old || edit_error("$what: $new is wider than $old")
end

# Values and tokens must name something that exists, whether or not edits are checked:
# the use index has no entry for anything else. `dies` tells which of them the edit
# itself removes.
function check_alive(ir::IR, words, dies = _ -> false)
    for o in words
        if isvalue(o)
            v = value(o)
            isalive(ir, v) && !dies(v) ||
                edit_error("$v does not exist or is erased by this edit")
        elseif istoken(o)
            t = token(o)
            isalive(ir, t) && !dies(t) ||
                edit_error("a token names $t, which does not exist or is erased by this edit")
        end
    end
end

# A target must exist: the entry of a region, the completion of an operation, or the
# function exit.
function check_target(ir::IR, t::Target)
    if isentry(t)
        isalive(ir, Region(t.id)) ||
            edit_error("$t: region ^$(t.id) does not exist or was erased")
    elseif iscompletion(t)
        isalive(ir, Op(t.id)) || edit_error("$t: $(Op(t.id)) does not exist or was erased")
    else
        t == function_exit || edit_error("$t is not a target")
    end
end

# After a tentative change, run `check(v)` with a verifier; if it reports problems, or an
# owner's callback throws, `undo()` the change and refuse.
function checked(check, undo, ir::IR, what)
    v = Verifier(ir, VerifierIssue[], ir.domcache)
    try
        check(v)
    catch
        undo()
        rethrow()
    end
    isempty(v.issues) && return
    undo()
    edit_error("$what: " * join((i.message for i in v.issues), "; "))
end

# The checks that follow a change to the signature of `t` or to what its owner forwards:
# the owner, with everything nested in it, which holds every transfer to `t`.
function verify_around!(v::Verifier, t::Target)
    o = isentry(t) ? owner(v.ir, Region(t.id)) : Op(t.id)
    o === nothing ? verify_region!(v, Region(t.id)) : verify_op!(v, o)
end

function check_operands_visible(ir::IR, op::Op)
    CHECK_EDITS[] || return
    for (i, o) in enumerate(all_operands(ir, op))
        isvalue(o) && check_visible(ir, value(o), op, i > ir.op_nown[op.id])
    end
end

# A position for an operation that is not a terminator: before the region's terminator.
# (The builder places operations in regions that have no terminator yet.)
function check_placement(ir::IR, k::Kind, pos::Position)
    r, _, next = resolve(ir, pos)
    if isterminator(k)
        (next == 0 && terminator(ir, r) === nothing) ||
            edit_error("$k: region $r already ends in a terminator; replace it instead")
    else
        next == 0 && terminator(ir, r) !== nothing &&
            edit_error("$k: nothing can follow the terminator of region $r")
    end
end


## operand words

# Replace `op`'s operand words: `words` holds its own operands followed by each edge's
# arguments, `lens` the number of arguments of each explicit edge. The words are written
# in place when they fit, and otherwise to a fresh range at the end of the pool; the old
# range is left unused.
function set_words!(ir::IR, op::Op, words::Vector{Operand}, lens::Vector{Int})
    length(lens) == ir.op_nedges[op.id] || error("edge count cannot change")
    unindex_op!(ir, op)
    n = length(words)
    if n > ir.op_nopnd[op.id]
        ir.op_opnd[op.id] = Int32(length(ir.operands))
        append!(ir.operands, words)
    else
        base = ir.op_opnd[op.id]
        for (k, w) in enumerate(words)
            ir.operands[base + k] = w
        end
    end
    ir.op_nopnd[op.id] = Int32(n)
    off = n - sum(lens; init = 0)
    ir.op_nown[op.id] = Int32(off)
    row = ir.op_edges[op.id]
    for (k, len) in enumerate(lens)
        ir.edge_off[row + k] = Int32(off)
        ir.edge_len[row + k] = Int32(len)
        off += len
    end
    index_op!(ir, op)
    return op
end

edge_lens(ir::IR, op::Op) =
    Int[ir.edge_len[ir.op_edges[op.id] + k] for k in 1:ir.op_nedges[op.id]]


## creating and placing operations

# The default location of an operation placed at `pos`: the anchor's.
function anchor_loc(ir::IR, pos::Position)
    if pos.tag == POS_BEFORE || pos.tag == POS_AFTER
        return ir.op_loc[pos.id]
    end
    o = owner(ir, Region(pos.id))
    return o === nothing ? NO_LOC : ir.op_loc[o.id]
end

# The builder's and `insert!`'s, with its arguments collected (see `anyvec`). `check=false`
# is the builder's: it fills regions that are not complete yet.
Base.@nospecializeinfer function create!(
        ir::IR, pos::Position, k::Kind, operands::Vector{Any}, types::Vector{Any},
        edges::Vector{EdgeSpec}, @nospecialize(attributes::NamedTuple), regions::Int,
        region_args::Vector{Vector{Any}}, loc::Union{Nothing, Loc},
        flags::Union{Nothing, UInt32}, check::Bool)
    resolve(ir, pos)                # throws before anything is created if `pos` is stale
    length(region_args) in (0, regions) ||
        edit_error("$k: `region_args` must list the arguments of every region")
    if check
        check_idle(ir)
        regions == 0 ||
            edit_error("$k: an operation with regions is built with a `Builder`, which fills them")
        check_placement(ir, k, pos)
    elseif ir.building != NO_OP
        r, _, _ = resolve(ir, pos)
        any(own -> encloses(ir, own, r), RegionIR.regions(ir, ir.building)) ||
            edit_error("$k: while $(ir.building) is built, builders add only inside it")
    end
    loc = loc === nothing ? anchor_loc(ir, pos) : loc
    op = new_op!(ir, k, operands, edges, types, attributes, regions, loc, flags)
    # (the builder may name operations it has yet to create with tokens, such as the
    # upsilons of a Julia `phic`, and fill them in later; values it must have)
    try
        check_alive(ir, check ? all_operands(ir, op) : Iterators.filter(isvalue, all_operands(ir, op)))
    catch
        kill!(ir, op)
        rethrow()
    end
    for (r, Ts) in zip(RegionIR.regions(ir, op), region_args), T in Ts
        add_region_arg!(ir, r, T)
    end
    link!(ir, op, pos)
    isterminator(k) && empty!(ir.domcache)      # new edges, new dominators
    if check
        try
            check_operands_visible(ir, op)
        catch
            unlink!(ir, op)
            kill!(ir, op)
            isterminator(k) && empty!(ir.domcache)
            rethrow()
        end
    end
    index_op!(ir, op)
    notify!(ir, :inserted, op)
    return op
end

"""
    insert!(ir, pos, kind, operands...; types=(), attributes=(;), edges=(), loc, flags) -> Op

Create an operation at `pos` (see [`before`](@ref), [`after`](@ref), [`at_start`](@ref),
[`at_end_of_body`](@ref)); it cannot follow the region's terminator. The location
defaults to that of the anchor: the operation next to `pos`, or the owner of the region.
An operation that owns regions is built with a [`Builder`](@ref) instead, which fills
them before anything else sees them.
"""
Base.insert!(ir::IR, pos::Position, k::Kind, @nospecialize(operands...); types = (),
             attributes = (;), edges = (), regions::Integer = 0,
             loc::Union{Nothing, Loc} = nothing, flags = nothing) =
    create!(ir, pos, k, anyvec(operands), anyvec(types), edgevec(k, edges),
            attrtuple(k, attributes), Int(regions), NO_REGION_ARGS, loc, flagword(flags),
            true)

# Mark `op` and everything nested in it as erased, without unlinking `op` itself.
function kill!(ir::IR, op::Op)
    for r in regions(ir, op)
        for inner in collect(ops(ir, r))
            unindex_op!(ir, inner)
            kill!(ir, inner)
        end
        for a in ir.reg_args[r.id]
            ir.val_def[a.id] = 0
        end
    end
    for v in results(ir, op)
        ir.val_def[v.id] = 0
    end
    ir.op_kind[op.id] = NO_KIND
    return op
end

# Remove `op`, which nothing outside it uses, with everything in it, announcing nothing.
function discard!(ir::IR, op::Op)
    unindex_op!(ir, op)
    unlink!(ir, op)
    kill!(ir, op)
    empty!(ir.domcache)
    return nothing
end

# Every use, from outside `op`, of a value defined inside its regions, or (with
# `own=true`) of its own results; and every token naming `op` or an operation inside it.
function live_outside(ir::IR, op::Op; own::Bool = true)
    inside = Set{Op}()
    push!(inside, op)
    for r in regions(ir, op)
        walk(o -> push!(inside, o), ir, r)
    end
    found = Use[]
    check(v) = for u in uses(ir, v)
        u.op in inside || push!(found, u)
    end
    for o in inside
        (own || o != op) && foreach(check, results(ir, o))
        for t in token_uses(ir, o)
            t.op in inside || push!(found, t)
        end
    end
    for o in inside, r in regions(ir, o), a in arguments(ir, r)
        check(a)
    end
    return found
end

"""
    erase!(ir, op)

Remove `op` and everything nested in it. Refused while a result of `op` (or a value
inside it) is still used elsewhere, or a token names it. A terminator is replaced, not
erased: see [`replace_terminator!`](@ref).
"""
function erase!(ir::IR, op::Op)
    checkop(ir, op)
    check_idle(ir)
    isterminator(ir.op_kind[op.id]) &&
        edit_error("a region needs its terminator: replace $op instead of erasing it")
    live = live_outside(ir, op)
    isempty(live) || edit_error("$op ($(ir.op_kind[op.id])) still has uses: $live")
    unindex_op!(ir, op)
    unlink!(ir, op)
    kill!(ir, op)
    notify!(ir, :erased, op)
    return nothing
end

"""
    move!(ir, op, pos)

Move `op` to `pos`, keeping its id and its results'. Its operands must be visible at the
new position and its results must stay visible to their users.
"""
function move!(ir::IR, op::Op, pos::Position)
    checkop(ir, op)
    check_idle(ir)
    isterminator(ir.op_kind[op.id]) && edit_error("terminators cannot be moved")
    (pos.tag == POS_BEFORE || pos.tag == POS_AFTER) && pos.id == op.id && return op
    r, _, _ = resolve(ir, pos)
    any(own -> encloses(ir, own, r), regions(ir, op)) &&
        edit_error("cannot move $op into its own region")
    check_placement(ir, ir.op_kind[op.id], pos)
    old_prev = ir.op_prev[op.id]
    old_region = ir.op_parent[op.id]
    unlink!(ir, op)
    link!(ir, op, pos)
    if CHECK_EDITS[]
        # everything that can see a difference: the operation and what is nested in it
        # (their operands, and exits to enclosing operations), and the users of its
        # results
        function check(v)
            verify_op!(v, op)
            for res in results(ir, op), u in uses(ir, res)
                visible(v, res, u.op) || issue!(v, u.op, "uses $res, which would not be visible")
            end
            # what it holds may be what its new surroundings' contracts forbid
            verify_enclosing_checks!(v, op)
        end
        function undo()
            unlink!(ir, op)
            link!(ir, op, old_prev == 0 ? at_start(old_region) : after(Op(old_prev)))
        end
        checked(check, undo, ir, "moving $op")
    end
    notify!(ir, :moved, op)
    return op
end


## operands

"""
    setoperand!(ir, use, x)

Make the operand at `use` be `x` (a `Value`, `Literal`, `GlobalRef`, `Absent` or, in a
token role, a `Token`).
"""
function setoperand!(ir::IR, u::Use, @nospecialize(x))
    write_operands!(ir, [(u, operand_for(ir, u, x))])
    return u.op
end

# Check that `x` can be the operand at `u`, and encode it.
function operand_for(ir::IR, u::Use, @nospecialize(x))
    op = u.op
    checkop(ir, op)
    check_idle(ir)
    1 <= u.index <= ir.op_nopnd[op.id] ||
        edit_error("$op has $(ir.op_nopnd[op.id]) operands, not $(u.index)")
    o = encode!(ir, x)
    if u.index <= ir.op_nown[op.id]
        check_role(kindinfo(ir.op_kind[op.id]), u.index, o)
    else
        istoken(o) && edit_error("an edge argument cannot be a token")
    end
    check_alive(ir, (o,))
    old = ir.operands[ir.op_opnd[op.id] + u.index]
    isvalue(o) && check_visible(ir, value(o), op, u.index > ir.op_nown[op.id])
    CHECK_EDITS[] && !refines(ir.ext, ir, o, old) &&
        edit_error("$(unpack(ir, o)) in place of $(unpack(ir, old)) at $op: not evidently " *
                   "the same value or a refinement of it")
    return o
end

# Write operands that `operand_for` accepted, all of them, then announce them. With
# checks on, what an operand can change is checked again, and everything undone if it no
# longer fits: the kind check of each operation whose operands changed, and an owner
# itself, whose region-owner interface may read its operands. Nothing else may read them
# (see `register_kind!`), unless what the interface answers for an owner changed: then
# the transfers into its regions, which can sit anywhere inside them, are verified as
# well, with everything else nested in it.
function write_operands!(ir::IR, todo::Vector{Tuple{Use, Operand}})
    old = Operand[ir.operands[ir.op_opnd[u.op.id] + u.index] for (u, _) in todo]
    edited = CHECK_EDITS[] ?
        unique!(Op[u.op for (u, _) in todo
                   if ownsregions(ir.op_kind[u.op.id]) ||
                      kindinfo(ir.op_kind[u.op.id]).check !== nothing]) :
        Op[]
    before = Any[ownsregions(ir.op_kind[op.id]) ? owner_answers(ir, op) : nothing
                 for op in edited]
    for (u, o) in todo
        write_word!(ir, u, o)
    end
    if !isempty(edited)
        undo() = for ((u, _), o) in zip(todo, old)
            write_word!(ir, u, o)
        end
        function check(v)
            for (op, answers) in zip(edited, before)
                if !ownsregions(ir.op_kind[op.id])
                    verify_kind_check!(v, op)
                elseif answers !== nothing && owner_answers(ir, op) == answers
                    verify_one!(v, op, nothing)
                else
                    verify_op!(v, op)
                end
            end
        end
        checked(check, undo, ir, "setting operands of $(join(edited, ", "))")
    end
    notify!(ir, EditEvent[EditEvent(:operand, u.op, u) for (u, _) in todo])
end

# Everything the region-owner interface answers for `op`, to compare before and after an
# edit; `nothing` if it throws, and then the edit verifies all of `op`.
function owner_answers(ir::IR, op::Op)
    try
        ts = entry_successors(ir, op)
        rsuccs = [region_successors(ir, op, r) for r in regions(ir, op)]
        targets = unique!(vcat(ts, rsuccs...))
        return (ts, [entry_operands(ir, op, t) for t in ts], rsuccs,
                [produced(ir, op, t) for t in targets], reentry_regions(ir, op))
    catch
        return nothing
    end
end

function write_word!(ir::IR, u::Use, o::Operand)
    p = Int32(ir.op_opnd[u.op.id] + u.index)
    idx = ir.useindex
    if idx !== nothing
        grow!(idx, ir)
        unlink_word!(idx, ir, p)
    end
    ir.operands[p] = o
    idx === nothing || link_word!(idx, ir, p, u.op.id)
end

"""
    replace_uses!(ir, v => x, ...) -> Int

Make every use of each `v` use `x` instead; returns the number of uses replaced. The
pairs apply at once (`a => b, b => a` swaps), and every use is checked before any is
changed. Costs time proportional to the number of uses.
"""
function replace_uses!(ir::IR, pairs::Pair...)
    vs = Value[]
    for (v, _) in pairs
        v isa Value || edit_error("replace_uses! takes value => replacement pairs")
        v in vs && edit_error("$v is replaced twice")
        isalive(ir, v) || edit_error("$v does not exist or was erased")
        push!(vs, v)
    end
    todo = Tuple{Use, Operand}[(u, operand_for(ir, u, x)) for (v, x) in pairs for u in uses(ir, v)]
    write_operands!(ir, todo)
    return length(todo)
end


## replacing operations

"""
    replace!(ir, op, kind, operands...; types=<op's>, attributes=(;), edges=(),
             regions=nothing, loc=<op's>, flags=nothing) -> Op

Replace `op` by a new operation. If the new one has as many results as `op`, they keep
`op`'s result ids (with the new `types`, which may not be wider), so uses follow;
otherwise `op`'s results must be unused. `regions=:keep` moves `op`'s regions to the
replacement (a `break` to `op` then completes the replacement), which must accept them
as they are; otherwise they are erased with `op`. A replacement with new regions is
built with a [`Builder`](@ref) next to `op` instead.
"""
function replace!(ir::IR, op::Op, k::Kind, @nospecialize(operands...); types = nothing,
                  attributes = (;), edges = (), regions = nothing,
                  loc::Union{Nothing, Loc} = nothing, flags = nothing)
    regions === nothing || regions === :keep ||
        edit_error("$k: a replacement with new regions is built with a `Builder`")
    return replace_op!(ir, op, k, anyvec(operands),
                       types === nothing ? nothing : anyvec(types), edgevec(k, edges),
                       attrtuple(k, attributes), regions === :keep, loc, flagword(flags))
end

Base.@nospecializeinfer function replace_op!(
        ir::IR, op::Op, k::Kind, operands::Vector{Any}, types::Union{Nothing, Vector{Any}},
        edges::Vector{EdgeSpec}, @nospecialize(attributes::NamedTuple), keep_regions::Bool,
        loc::Union{Nothing, Loc}, flags::Union{Nothing, UInt32})
    checkop(ir, op)
    check_idle(ir)
    oldk = ir.op_kind[op.id]
    isterminator(k) == isterminator(oldk) ||
        edit_error("replace a terminator by a terminator, and only that")
    old_results = collect(results(ir, op))
    types = types === nothing ? Any[ir.val_type[v.id] for v in old_results] : types
    keep_results = length(types) == length(old_results)
    if keep_results
        for (v, T) in zip(old_results, types)
            check_type(ir, T, ir.val_type[v.id], "result $v of $op")
        end
    else
        for v in old_results
            nuses(ir, v) == 0 || edit_error("$op's result $v is still used")
        end
    end
    live = keep_regions ? token_uses(ir, op) : live_outside(ir, op; own = false)
    isempty(live) || edit_error("$op, or values inside it, are still used: $live")
    loc = loc === nothing ? ir.op_loc[op.id] : loc
    nreg = keep_regions ? length(RegionIR.regions(ir, op)) : 0
    new = new_op!(ir, k, operands, edges, types, attributes, nreg, loc, flags)
    try
        # the replacement may not use what this edit erases: `op` itself, its results
        # unless they carry over, and what is inside it unless its regions do
        inside = Set{Op}()
        keep_regions || foreach(r -> walk(o -> push!(inside, o), ir, r), RegionIR.regions(ir, op))
        dies(t::Op) = t == op || t in inside
        function dies(v::Value)
            d = ir.val_def[v.id]
            d == op.id && return !keep_results
            d > 0 && return Op(d) in inside
            o = ir.reg_owner[-d]
            return o == op ? !keep_regions : o in inside
        end
        check_alive(ir, all_operands(ir, new), dies)
    catch
        kill!(ir, new)
        rethrow()
    end

    # put `new` in `op`'s place: its regions, its results, its position, and the exits
    # that completed it; `swap!` again undoes this
    old_types = Any[ir.val_type[v.id] for v in old_results]
    retargeted = Int[]
    function swap!(from, to)
        if keep_regions
            ir.op_regions[from.id], ir.op_regions[to.id] = ir.op_regions[to.id], ir.op_regions[from.id]
            foreach(r -> ir.reg_owner[r.id] = from, RegionIR.regions(ir, from))
            foreach(r -> ir.reg_owner[r.id] = to, RegionIR.regions(ir, to))
        end
        if keep_results
            for (i, v) in enumerate(old_results)
                ir.val_def[v.id] = to.id
                ir.val_type[v.id] = to == new ? types[i] : old_types[i]
            end
            ir.op_nres[from.id], ir.op_nres[to.id] = 0, length(old_results)
            ir.op_res[from.id], ir.op_res[to.id] = ir.op_res[to.id], ir.op_res[from.id]
        end
        link!(ir, to, before(from))
        unlink!(ir, from)
        if keep_regions && isempty(retargeted)
            for r in RegionIR.regions(ir, to)
                walk(ir, r) do o
                    isexplicit_terminator(ir, o) || return
                    row = ir.op_edges[o.id]
                    for e in 1:ir.op_nedges[o.id]
                        ir.edge_target[row + e] == completion(from) && push!(retargeted, row + e)
                    end
                end
            end
        end
        foreach(row -> ir.edge_target[row] = completion(to), retargeted)
        isterminator(k) && empty!(ir.domcache)
    end
    if keep_results
        foreach(v -> ir.val_def[v.id] = 0, results(ir, new))    # `new`'s own, unused
    end
    swap!(op, new)
    if CHECK_EDITS[]
        # a terminator's new edges change the dominators of its cfg, if it is in one: then
        # every use in the cfg is checked again
        cfg = owner(ir, ir.op_parent[new.id])
        incfg = isterminator(k) && cfg !== nothing && ir.op_kind[cfg.id] == K_CFG
        function check(v)
            verify_op!(v, incfg ? cfg : new)
            isterminator(k) && verify_enclosing_checks!(v, new)
        end
        checked(check, () -> (swap!(new, op); kill!(ir, new)), ir, "replacing $op")
    end
    unindex_op!(ir, op)
    kill!(ir, op)
    index_op!(ir, new)
    notify!(ir, :replaced, op, new)
    return new
end

isexplicit_terminator(ir::IR, op::Op) =
    kindinfo(ir.op_kind[op.id]).terminator == EXPLICIT

"""
    replace_terminator!(ir, r, kind, operands...; edges=(), kwargs...) -> Op

Replace the terminator of region `r`; see [`replace!`](@ref).
"""
function replace_terminator!(ir::IR, r::Region, k::Kind, @nospecialize(operands...);
                             kwargs...)
    isalive(ir, r) || edit_error("region $r does not exist or was erased")
    t = terminator(ir, r)
    t === nothing && edit_error("region $r has no terminator")
    return replace!(ir, t, k, operands...; kwargs...)
end


## control

"""
    redirect!(ir, edge, target, args)

Send explicit `edge` to `target` with arguments `args`.
"""
function redirect!(ir::IR, e::Edge, t::Target, args)
    op = e.op
    checkop(ir, op)
    check_idle(ir)
    isexplicit(ir, op) || edit_error("only an explicit terminator's edges can be redirected")
    1 <= e.k <= ir.op_nedges[op.id] ||
        edit_error("$op has $(ir.op_nedges[op.id]) edges, not $(e.k)")
    check_target(ir, t)
    want = length(signature(ir, t))
    length(args) == want || edit_error("$t takes $want arguments, got $(length(args))")
    newargs = Operand[encode!(ir, x) for x in args]
    any(istoken, newargs) && edit_error("an edge argument cannot be a token")
    check_alive(ir, newargs)
    old_target = ir.edge_target[edge_row(ir, e)]
    # the same transfer fed again: as for an operand, the claims must stay true; a new
    # target is the editor's claim alone (a wider input than a block argument's type is
    # allowed where the dialect allows it)
    if CHECK_EDITS[] && t == old_target
        for (o, old) in zip(newargs, [all_operands(ir, op)[i] for i in edge_slots(ir, e)])
            refines(ir.ext, ir, o, old) ||
                edit_error("redirecting $e: $(unpack(ir, o)) in place of $(unpack(ir, old)) " *
                           "is not evidently the same value or a refinement of it")
        end
    end
    old_words = collect(all_operands(ir, op))
    old_lens = edge_lens(ir, op)
    words = copy(old_words)
    lens = copy(old_lens)
    s = edge_slots(ir, e)
    splice!(words, s, newargs)
    lens[e.k] = length(newargs)
    set_words!(ir, op, words, lens)
    ir.edge_target[edge_row(ir, e)] = t
    empty!(ir.domcache)
    if CHECK_EDITS[]
        # a branch between the blocks of a cfg changes their dominance, so every use
        # inside the island is checked again, not just the edge's arguments
        o = owner(ir, ir.op_parent[op.id])
        incfg = o !== nothing && ir.op_kind[o.id] == K_CFG
        function undo()
            set_words!(ir, op, old_words, old_lens)
            ir.edge_target[edge_row(ir, e)] = old_target
            empty!(ir.domcache)
        end
        checked(v -> (verify_op!(v, incfg ? o : op); verify_enclosing_checks!(v, op)), undo,
                ir, "redirecting $e")
    end
    notify!(ir, :redirected, op, e)
    return e
end

# The coupled edits `add_input!` and `remove_input!` cannot make generically. `hook` is
# the owner's edit they need: `:grow_entry` or `:shrink_entry`.
function check_signature_editable(ir::IR, incs::Vector{Incoming}, t::Target, hook::Symbol)
    for inc in incs
        src = inc.source
        if src isa Op
            getfield(owner_interface(ir, src), hook) === nothing &&
                edit_error("$(ir.op_kind[src.id]) $src enters $t itself and has no edit for its signature")
        elseif !isexplicit(ir, src.op)
            length(yield_successors(ir, src.op)) == 1 ||
                edit_error("$(ir.op_kind[src.op.id]) $(src.op) forwards the same values to several targets; change them together with the owner's edit")
        end
    end
end

# A signature edit is staged as the new operand words of every operation it touches, then
# checked against the kinds' schemas, then committed, then (with checks on) verified
# around its target, and undone if that fails.
mutable struct Staged
    words::Vector{Operand}
    lens::Vector{Int}           # arguments per explicit edge
    nown::Int
end
staged!(st::Dict{Op, Staged}, ir::IR, op::Op) = get!(st, op) do
    Staged(collect(all_operands(ir, op)), edge_lens(ir, op), ir.op_nown[op.id])
end

function check_staged(ir::IR, st::Dict{Op, Staged}, t::Target, dres::Int)
    for (op, s) in st
        ki = kindinfo(ir.op_kind[op.id])
        nres = ir.op_nres[op.id] + (iscompletion(t) && t.id == op.id ? dres : 0)
        check_schema(ki, s.nown, length(s.lens), nres, length(regions(ir, op)),
                     ir.op_attrs[op.id])
        for i in 1:s.nown
            check_role(ki, i, s.words[i])
        end
    end
    if iscompletion(t) && !haskey(st, Op(t.id))
        op = Op(t.id)
        check_schema(kindinfo(ir.op_kind[op.id]), ir.op_nown[op.id], ir.op_nedges[op.id],
                     ir.op_nres[op.id] + dres, length(regions(ir, op)), ir.op_attrs[op.id])
    end
end

# Commit the staged words; returns what undoes it.
function commit_staged!(ir::IR, st::Dict{Op, Staged})
    old = [(op, collect(all_operands(ir, op)), edge_lens(ir, op)) for op in keys(st)]
    for (op, s) in st
        set_words!(ir, op, s.words, s.lens)
    end
    return () -> for (op, words, lens) in old
        set_words!(ir, op, words, lens)
    end
end

# A hook's answer: the owner's own operands after its edit.
function set_own!(ir::IR, s::Staged, own)
    own = collect(Operand, own)
    check_alive(ir, own)
    s.words = [own; s.words[s.nown+1:end]]
    s.nown = length(own)
end

"""
    add_input!(ir, target, T; value = source -> x) -> Value

Add a slot of type `T` at the end of `target`'s signature (an argument of a region, a
result of an operation) and feed it on every incoming transfer: `value` is called with
each source (an `Edge`, or the owning `Op` for a transfer it makes itself) and returns the
operand to pass. Everything is computed and checked before anything changes, so a
throwing `value`, a value that is not visible where it is passed, or a kind that does not
take one more operand or result leaves the IR as it was. Where slots are coupled (an
operation that forwards the same values to several targets), the dialect's own edit must
be used.
"""
function add_input!(ir::IR, t::Target, @nospecialize(T); value)
    check_idle(ir)
    check_target(ir, t)
    isexit(t) && edit_error("the function exit has no slots")
    incs = incoming(ir, t)
    check_signature_editable(ir, incs, t, :grow_entry)
    st = Dict{Op, Staged}()
    for inc in incs
        src = inc.source
        o = encode!(ir, value(src))
        istoken(o) && edit_error("a slot cannot be fed a token")
        check_alive(ir, (o,))
        # where the operand will sit: an operand of the owner or of an owner-directed
        # terminator, or an argument on an explicit terminator's edge (`value` is the
        # callback here, hence the qualified decoding)
        user = src isa Op ? src : src.op
        on_edge = !(src isa Op) && isexplicit(ir, src.op)
        isvalue(o) && check_visible(ir, RegionIR.value(o), user, on_edge)
        s = staged!(st, ir, user)
        if src isa Op
            set_own!(ir, s, owner_interface(ir, src).grow_entry(ir, src, t, o))
        elseif on_edge
            insert!(s.words, s.nown + sum(s.lens[1:src.k]) + 1, o)
            s.lens[src.k] += 1
        else
            insert!(s.words, s.nown + 1, o)
            s.nown += 1
        end
    end
    check_staged(ir, st, t, 1)
    # commit
    if isentry(t)
        v = add_region_arg!(ir, Region(t.id), T)
        unbind = () -> pop!(ir.reg_args[t.id])
    else
        op = Op(t.id)
        old = collect(results(ir, op))
        old_res = ir.op_res[op.id]
        ir.op_res[op.id] = Int32(length(ir.results))
        append!(ir.results, old)
        v = new_value!(ir, T, op.id, length(old) + 1)
        push!(ir.results, v)
        ir.op_nres[op.id] += Int32(1)
        unbind = () -> (ir.op_res[op.id] = old_res; ir.op_nres[op.id] -= Int32(1))
    end
    unstage = commit_staged!(ir, st)
    if CHECK_EDITS[]
        checked(v -> verify_around!(v, t), () -> (unstage(); unbind(); ir.val_def[v.id] = 0),
                ir, "adding a slot to $t")
    end
    notify!(ir, :signature, NO_OP, t)
    return v
end

"""
    remove_input!(ir, slot)

Remove `slot` from its target's signature, and the operand that feeds it from every
incoming transfer. Refused, changing nothing, while the value the slot binds is used.
"""
function remove_input!(ir::IR, s::Slot)
    check_idle(ir)
    t = s.target
    check_target(ir, t)
    isexit(t) && edit_error("the function exit has no slots")
    n = length(signature(ir, t))
    1 <= s.k <= n || edit_error("$t has $n slots, not $(s.k)")
    v = binding(ir, s)
    nuses(ir, v) == 0 || edit_error("$v is still used")
    incs = incoming(ir, t)
    check_signature_editable(ir, incs, t, :shrink_entry)
    st = Dict{Op, Staged}()
    dropped = Dict{Op, Vector{Int}}()       # per terminator, the words feeding the slot
    for inc in incs
        src = inc.source
        inc.inputs[s.k] === nothing &&
            edit_error("$(inc.source) produces slot $(s.k) of $t itself")
        if src isa Op
            # the k-th forwarded operand: slots the owner produces take none
            k = s.k - count(<(s.k), produced(ir, src, t))
            set_own!(ir, staged!(st, ir, src), owner_interface(ir, src).shrink_entry(ir, src, t, k))
        else
            push!(get!(Vector{Int}, dropped, src.op), inc.inputs[s.k].index)
        end
    end
    for (op, ks) in dropped
        x = staged!(st, ir, op)
        # positions in the current words, so the latest goes first
        row = ir.op_edges[op.id]
        for k in sort!(ks; rev = true)
            deleteat!(x.words, k)
            if k <= x.nown
                x.nown -= 1
            else
                for e in 1:length(x.lens)
                    off = ir.edge_off[row + e]
                    off < k <= off + ir.edge_len[row + e] && (x.lens[e] -= 1)
                end
            end
        end
    end
    # nothing the edit keeps may use the value it removes (a hook could name it)
    for x in values(st)
        check_alive(ir, x.words, y -> y == v)
    end
    check_staged(ir, st, t, -1)
    # commit
    unstage = commit_staged!(ir, st)
    vdef = ir.val_def[v.id]
    if isentry(t)
        args = ir.reg_args[t.id]
        old_vals = copy(args)
        deleteat!(args, s.k)
        rebind = () -> append!(empty!(args), old_vals)
    else
        op = Op(t.id)
        old_vals = collect(results(ir, op))
        old_res = ir.op_res[op.id]
        rest = [r for r in old_vals if r != v]
        ir.op_res[op.id] = Int32(length(ir.results))
        append!(ir.results, rest)
        ir.op_nres[op.id] = Int32(length(rest))
        rebind = () -> (ir.op_res[op.id] = old_res; ir.op_nres[op.id] = Int32(length(old_vals)))
    end
    renumber(vals) = for (i, a) in enumerate(vals)
        ir.val_index[a.id] = Int32(i)
    end
    renumber(isentry(t) ? ir.reg_args[t.id] : results(ir, Op(t.id)))
    ir.val_def[v.id] = 0
    if CHECK_EDITS[]
        undo() = (unstage(); rebind(); renumber(old_vals); ir.val_def[v.id] = vdef)
        checked(x -> verify_around!(x, t), undo, ir, "removing slot $(s.k) of $t")
    end
    notify!(ir, :signature, NO_OP, t)
    return nothing
end


## types and attributes

"""
Set the type of `v`. With `CHECK_EDITS` set, a type may only narrow; a layer narrows what
else it knows of `v` to fit (Julia's lattice element, for one).
"""
function settype!(ir::IR, v::Value, @nospecialize(T))
    check_idle(ir)
    isalive(ir, v) || edit_error("$v does not exist or was erased")
    check_type(ir, T, ir.val_type[v.id], "type of $v")
    old = ir.val_type[v.id]
    ir.val_type[v.id] = T
    if CHECK_EDITS[]
        # the kind checks that can read the type: of the operation that defines `v` (or
        # owns the region whose argument it is) and of those that use it
        d = def(ir, v)
        o = d isa ResultOf ? d.op : owner(ir, d.region)
        ops_ = o === nothing ? Op[] : [o]
        append!(ops_, users(ir, v))
        checked(w -> foreach(op -> verify_kind_check!(w, op), unique(ops_)),
                () -> (ir.val_type[v.id] = old), ir, "the type of $v")
    end
    notify!(ir, :type, NO_OP, v)
    return v
end

"""
Set some of `op`'s attributes, keeping the others. With `CHECK_EDITS` set, `op` is
verified again, regions included, since an owner's transfers may depend on them.
"""
function setattributes!(ir::IR, op::Op; kwargs...)
    checkop(ir, op)
    check_idle(ir)
    old = ir.op_attrs[op.id]
    attrs = merge(old, NamedTuple(kwargs))
    check_attributes(kindinfo(ir.op_kind[op.id]), attrs)
    ir.op_attrs[op.id] = attrs
    if CHECK_EDITS[]
        checked(v -> verify_op!(v, op), () -> (ir.op_attrs[op.id] = old), ir,
                "attributes of $op")
    end
    notify!(ir, :attributes, op)
    return op
end


# For the bulk rewrites of whole passes (the lifts, loop expansion), which hold back
# events and drop the use index: make every operand that names a key of `subst` name
# what it maps to instead, following chains (`a => b`, `b => c`). One sweep of the
# operand words of every live operation.
function substitute_values!(ir::IR, subst::Dict{Value, Operand})
    isempty(subst) && return
    ir.useindex === nothing || error("substitute_values! needs the use index dropped")
    function resolve_operand(o::Operand)
        while isvalue(o)
            n = get(subst, value(o), nothing)
            n === nothing && return o
            o = n
        end
        return o
    end
    for id in 1:nops(ir)
        ir.op_kind[id] == NO_KIND && continue
        base = ir.op_opnd[id]
        for i in 1:ir.op_nopnd[id]
            o = ir.operands[base + i]
            isvalue(o) && haskey(subst, value(o)) && (ir.operands[base + i] = resolve_operand(o))
        end
    end
end
