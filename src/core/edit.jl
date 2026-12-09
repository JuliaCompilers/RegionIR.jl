# Editing (docs/design.md §3.6). The primitives below keep the storage consistent: order
# links, definitions, edge rows, and the use index when there is one. They check eagerly
# only what protects that storage or follows from their own arguments: that the handles they
# are given are live, the kind's schema, that an explicit edge carries as many arguments as
# its target has slots, that an operation is erased only when nothing outside it uses what
# it defines or names it, that a move keeps the regions a tree and a region its one last
# terminator. A primitive that fails one of these throws an `ArgumentError` and leaves the
# IR logically as it was (an interned literal or a consumed id may remain).
#
# Nothing else is checked when editing: not visibility, dominance, kind checks or types.
# `verify` checks those: between passes, or after every primitive with the IR's debug
# switch (see `DEBUG`) outside a `batch!`. Types and what a layer derived about values
# are the editor's responsibility (§3.7); a primitive only tells the layer which of its
# facts an edit made stale (`drop_facts!`).

edit_error(msg) = throw(ArgumentError(msg))


## the debug switch and the scope

"""
    batch!(f, ir) -> f()

Run `f`, whose edits of `ir` may leave it invalid for a while (a rewrite in several
steps), and verify `ir` once when `f` returns, if its debug switch (see [`DEBUG`](@ref)) is
on, rather than after every primitive. That wait is all a batch changes: each primitive
inside still makes its own checks and takes effect at once. Batches nest; the outermost
one verifies. If `f` throws, nothing is verified and `ir` stays as `f` left it.
"""
function batch!(f, ir::IR)
    ir.depth += 1
    r = try
        f()
    finally
        ir.depth -= 1
    end
    edited!(ir)
    return r
end

# After a primitive: verify, if the debug switch says so.
edited!(ir::IR) = (ir.debug && ir.depth == 0 && verify(ir); nothing)

"""
    drop_facts!(ext, ir, op::Op, fits::Bool)
    drop_facts!(ext, ir, v::Value, fits::Bool)

Told by an edit, of the layer whose data `ir.ext` is, what it derived that the edit made
stale: about `op`, which `replace!` redefined (`fits = false`: all of it) or whose own
operands changed (`setoperand!`, `replace_uses!`; `fits = true`: what rests on them);
about `v`, which `replace!` redefined (`fits = false`) or `settype!` gave a type (`fits =
true`: what does not fit the type). The core keeps nothing of the kind.
"""
drop_facts!(@nospecialize(ext), ir::IR, @nospecialize(x), fits::Bool) = nothing


## checks

# Values and tokens must name something that exists: the use index has no entry for
# anything else. `dies` tells which of them the edit itself removes.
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

# The number of slots of target `t`, which exists.
nslots(ir::IR, t::Target) =
    isentry(t) ? length(ir.reg_args[t.id]) : iscompletion(t) ? Int(ir.op_nres[t.id]) : 0

# An explicit edge of a `k` in region `r` to `t`, with `n` arguments. Its target belongs to
# an operation that encloses it (or is the function exit): so every edge to a target is
# found inside the target's operation, and goes when that operation is erased. Which
# enclosing operations an edge may target (an enclosing loop, a block of the same `cfg`)
# is `verify`'s to check.
function check_row(ir::IR, k::Kind, r::Region, t::Target, n::Integer)
    check_target(ir, t)
    encloses_edge(ir, t, r) || edit_error("$k: $t does not enclose the edge to it")
    want = nslots(ir, t)
    n == want || edit_error("$k: $t takes $want arguments, not $n")
end

# Whether an edge in region `r` may go to `t`: `t` is the function exit, or belongs to an
# operation that has `r` in one of its regions.
function encloses_edge(ir::IR, t::Target, r::Region)
    o = owner(ir, t)
    o === nothing && return !isentry(t)        # the exit, not the function's arguments
    while r != ROOT
        own = ir.reg_owner[r.id]
        own == o && return true
        r = ir.op_parent[own.id]
        r == NO_REGION && return false
    end
    return false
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

# Room for `m` entries in place of the range of `n` entries after index `base` of
# `pool`: the range itself if it is long enough or last in the pool (which then grows),
# otherwise a fresh range at the end, leaving the old one unused. Returns the base of
# the range.
function reserve!(pool::Vector, base::Int32, n::Int32, m::Integer)
    m <= n && return base
    if base + n == length(pool)
        resize!(pool, base + m)
        return base
    end
    new = Int32(length(pool))
    resize!(pool, new + m)
    return new
end

# Replace `op`'s operand words: `words` holds its own operands followed by each edge's
# arguments, `lens` the number of arguments of each explicit edge, and `targets`, when
# the edges themselves change, where each goes.
function set_words!(ir::IR, op::Op, words::Vector{Operand}, lens::Vector{Int},
                    targets::Union{Nothing, Vector{Target}} = nothing)
    targets === nothing && length(lens) != ir.op_nedges[op.id] && error("edge count cannot change")
    unindex_op!(ir, op)
    n = length(words)
    base = ir.op_opnd[op.id] = reserve!(ir.operands, ir.op_opnd[op.id], ir.op_nopnd[op.id], n)
    copyto!(ir.operands, base + 1, words, 1, n)
    ir.op_nopnd[op.id] = Int32(n)
    off = n - sum(lens; init = 0)
    ir.op_nown[op.id] = Int32(off)
    if targets !== nothing
        row, m = ir.op_edges[op.id], ir.op_nedges[op.id]
        for col in (ir.edge_off, ir.edge_len)       # (as long as `edge_target`)
            reserve!(col, row, m, length(targets))
        end
        row = ir.op_edges[op.id] = reserve!(ir.edge_target, row, m, length(targets))
        ir.op_nedges[op.id] = Int32(length(targets))
        copyto!(ir.edge_target, row + 1, targets, 1, length(targets))
    end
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

# Write operand `u` (keeping the use index, not what layers derived from the operation:
# for a lift that makes an operand name the same value through another definition).
function write_word!(ir::IR, u::Use, o::Operand)
    isalive(ir, u.op) && 1 <= u.index <= ir.op_nopnd[u.op.id] || error("$u does not exist")
    p = Int32(ir.op_opnd[u.op.id] + u.index)
    idx = ir.useindex
    if idx !== nothing
        grow!(idx, ir)
        unlink_word!(idx, ir, p)
    end
    ir.operands[p] = o
    idx === nothing || link_word!(idx, ir, p, u.op.id)
end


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
# is the builder's, which constructs rather than edits: it fills regions that are not
# complete yet, may name by token operations it has yet to create (the upsilons of a
# Julia `phic`) and fill them in later, and leaves the rest to `verify`.
Base.@nospecializeinfer function create!(
        ir::IR, pos::Position, k::Kind, operands::Vector{Any}, types::Vector{Any},
        edges::Vector{EdgeSpec}, @nospecialize(attributes::NamedTuple), regions::Int,
        region_args::Vector{Vector{Any}}, loc::Union{Nothing, Loc},
        flags::Union{Nothing, UInt32}, check::Bool)
    resolve(ir, pos)                # throws before anything is created if `pos` is stale
    length(region_args) in (0, regions) ||
        edit_error("$k: `region_args` must list the arguments of every region")
    if check
        regions == 0 ||
            edit_error("$k: an operation with regions is built with a `Builder`, which fills them")
        r, _, _ = resolve(ir, pos)
        check_placement(ir, k, pos)
        for (t, args) in edges
            check_row(ir, k, r, t, length(args))
        end
    end
    loc = loc === nothing ? anchor_loc(ir, pos) : loc
    op = new_op!(ir, k, operands, edges, types, attributes, regions, loc, flags)
    try
        check_alive(ir, check ? all_words(ir, op) : Iterators.filter(isvalue, all_words(ir, op)))
    catch
        kill!(ir, op)
        rethrow()
    end
    for (r, Ts) in zip(RegionIR.regions(ir, op), region_args), T in Ts
        add_region_arg!(ir, r, T)
    end
    link!(ir, op, pos)
    index_op!(ir, op)
    check && edited!(ir)            # `insert!`'s; building is not editing
    return op
end

"""
    insert!(ir, pos, kind, operands...; types=(), attributes=(;), edges=(), loc, flags) -> Op

Create an operation at `pos` (see [`before`](@ref), [`after`](@ref), [`at_start`](@ref),
[`at_end`](@ref)); it cannot follow the region's terminator. The location
defaults to that of the anchor: the operation next to `pos`, or the owner of the region.
`flags` are Julia's statement flags, a `UInt32` or an `Int`. An operation that owns
regions is built with a [`Builder`](@ref) instead.
"""
Base.insert!(ir::IR, pos::Position, k::Kind, @nospecialize(operands...); types = (),
             attributes = (;), edges = (), regions::Int = 0,
             loc::Union{Nothing, Loc} = nothing, flags = nothing) =
    create!(ir, pos, k, anyvec(operands), anyvec(types), edgevec(k, edges),
            attrtuple(k, attributes), regions, NO_REGION_ARGS, loc, flagword(flags),
            true)

# Mark `op` and everything nested in it as erased, without unlinking `op` itself; the
# operand words of what is nested leave the use index.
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

# Remove `op` with everything in it, unchecked: nothing outside it may use it, or the
# pass that calls this repairs those uses (a substitution) before its `batch!` ends.
function discard!(ir::IR, op::Op)
    unindex_op!(ir, op)
    ir.op_parent[op.id] == NO_REGION || unlink!(ir, op)
    kill!(ir, op)
    return nothing
end

# What goes with `op` when it is erased: it and the operations nested in it, added to
# `dead`, and the values they define, added to `gone` (`op`'s own results only with
# `own`).
function doomed!(dead::Set{Op}, gone::Set{Value}, ir::IR, op::Op; own::Bool = true)
    push!(dead, op)
    own && union!(gone, results(ir, op))
    for r in regions(ir, op)
        union!(gone, arguments(ir, r))
        walk(ir, r) do o
            push!(dead, o)
            union!(gone, results(ir, o))
            foreach(r2 -> union!(gone, arguments(ir, r2)), regions(ir, o))
        end
    end
end

# Refuse unless every use of a value in `gone` is by an operation in `dead` or one of the
# operand words `rows` names (the positions per operation that the edit removes), and
# every token naming an operation in `dead` is in one too.
function check_boundary(ir::IR, dead::Set{Op}, gone::Set{Value},
                        rows::Dict{Op, Vector{Int}} = Dict{Op, Vector{Int}}())
    for v in gone, u in uses(ir, v)
        u.op in dead || u.index in get(rows, u.op, ()) ||
            edit_error("$v is still used by $(u.op) ($(ir.op_kind[u.op.id]))")
    end
    for op in dead, u in token_uses(ir, op)
        u.op in dead || edit_error("$op is still named by a token of $(u.op)")
    end
end

"""
    erase!(ir, op)

Remove `op` and everything nested in it. Refused while a result of `op` (or a value
inside it) is still used elsewhere, or a token names it, whether or not the use index
was built before (the first `erase!` builds it). A terminator is replaced, not erased:
`replace!(ir, terminator(ir, r), kind, operands...; edges)`.
"""
function erase!(ir::IR, op::Op)
    checkop(ir, op)
    k = ir.op_kind[op.id]
    isterminator(k) && edit_error("a region needs its terminator: replace $op instead of erasing it")
    ir.op_regions[op.id] == 0 || return erase!(ir, Op[op])
    # an operation without regions: its results and its name
    idx = useindex!(ir)
    grow!(idx, ir)
    for v in results(ir, op)
        idx.count[v.id] == 0 || edit_error("$op ($k): its result $v is still used")
    end
    haskey(idx.tokens, op.id) && edit_error("$op ($k) is still named by a token")
    discard!(ir, op)
    edited!(ir)
    return nothing
end

"""
    erase!(ir, ops; inputs = Value[])

Erase the operations `ops` with everything nested in them, and remove the values
`inputs` binds from the [`signature`](@ref)s of their targets (region arguments, results
of an operation) together with the operand that feeds each on every transfer into it, as
one edit: what no single edit removes, a dead cycle (a loop's argument feeding an
operation whose only use is the back edge to that argument), or inputs coupled through
one operand (an `scf.for` carry is an argument of its body and a result, fed by the same
operands). Refused unless nothing outside `ops`, other than an operand removed with an
input, uses a value they define or `inputs` holds, or names one of them by token; and
unless every transfer into the inputs' targets is well formed and each operand removed
may go by its kind's schema (an input the owner produces itself, a counted loop's
induction variable, never goes; nor does an argument of the function). An input bound by
one of `ops` or something nested in one goes with it; another input is named once.

Removing the operands that feed a slot is the contract for an owner that forwards some
of its own: after the edit its slots are fed by what it forwards then. `verify` checks
the arities; that an owner whose forwarding depends on positions still forwards each
survivor to its slot is the owner's to keep.
"""
function erase!(ir::IR, ops::AbstractVector{Op}; inputs = Value[])
    slots = Slot[]
    for v in inputs
        v isa Value && isalive(ir, v) || edit_error("inputs are live `Value`s, not $(repr(v))")
        d = def(ir, v)
        push!(slots, d isa ResultOf ? Slot(completion(d.op), d.k) : Slot(entry(d.region), d.k))
    end
    return erase_slots!(ir, ops, slots)
end

# The same, with the inputs as the slots that bind them.
function erase_slots!(ir::IR, ops::AbstractVector{Op}, slots)
    dead = Set{Op}()
    gone = Set{Value}()
    for op in ops
        checkop(ir, op)
        isterminator(ir.op_kind[op.id]) &&
            edit_error("a region needs its terminator: replace $op instead of erasing it")
        doomed!(dead, gone, ir, op)
    end
    plan = plan_removal(ir, slots, dead)
    for (t, ks) in plan.targets, k in ks
        push!(gone, binding(ir, Slot(t, k)))
    end
    check_boundary(ir, dead, gone, plan.rows)
    apply_removal!(ir, plan)
    for op in ops
        isalive(ir, op) && discard!(ir, op)     # (one nested in another went with it)
    end
    edited!(ir)
    return nothing
end


## signatures
#
# The transfers into a target, found strictly: a transfer whose arguments do not fit
# its target, or an owner that forwards what it does not have, refuses the edit before
# anything changes (`transfers` and `incoming` leave such transfers out).

function strict_incoming(ir::IR, t::Target)
    incs = Transfer[]
    collect_incoming!(incs, ir, t, true)
    return incs
end

# What a removal of slots does, planned against the IR before it: the slots of each
# target, and the positions of the operand words each surviving source loses.
struct Removal
    targets::Vector{Pair{Target, Vector{Int}}}
    rows::Dict{Op, Vector{Int}}
end

# The transfers into the targets are found by one walk of each target's operation.
function plan_removal(ir::IR, slots, dead::Set{Op})
    bytarget = Dict{Target, Vector{Int}}()
    order = Target[]
    t, n, ks = function_exit, 0, nothing     # the target of the slot before, its slots
    for s in slots
        s isa Slot || edit_error("slots must be `Slot`s, not $(repr(s))")
        if s.target != t || n == 0
            t = s.target
            check_target(ir, t)
            isexit(t) && edit_error("the function exit has no slots")
            n = nslots(ir, t)
            o = isentry(t) ? owner(ir, Region(t.id)) : Op(t.id)
            o === nothing && edit_error("the function's arguments are not edited")
            # (a slot of an operation that goes goes with it)
            if o in dead
                ks = nothing
            elseif haskey(bytarget, t)
                ks = bytarget[t]
            else
                ks = bytarget[t] = Int[]
                push!(order, t)
            end
        end
        1 <= s.k <= n || edit_error("$t has $n slots, not $(s.k)")
        ks === nothing || push!(ks, s.k)
    end
    targets = Pair{Target, Vector{Int}}[]
    owners = Dict{Op, Set{Target}}()        # the targets of each operation, which one walk
    for t in order                          # of it finds the transfers into
        sel = sort!(bytarget[t])
        for i in 2:length(sel)
            sel[i] == sel[i-1] && edit_error("slot $(sel[i]) of $t is named twice")
        end
        push!(targets, t => sel)
        if iscompletion(t)
            ki = kindinfo(ir.op_kind[t.id])
            ki.nresults < 0 ||
                edit_error("$(ki.kind) $(Op(t.id)) has $(ki.nresults) results, always")
        end
        push!(get!(Set{Target}, owners, owner(ir, t)), t)
    end
    rows = Dict{Op, Vector{Int}}()
    incoming = Transfer[]
    for (o, ts) in owners
        collect_incoming!(incoming, ir, o, in(ts), true)
    end
    for inc in incoming
        src = inc.source
        sop = src isa Op ? src : src.op
        sop in dead && continue
        t = inc.target
        row = get!(Vector{Int}, rows, sop)
        ks = bytarget[t]
        sizehint!(row, length(row) + length(ks))
        for k in ks
            u = inc.inputs[k]
            u === nothing && edit_error("$(ir.op_kind[sop.id]) $sop produces slot $k of $t itself")
            push!(row, u.index)
        end
    end
    for (op, ps) in rows
        unique!(sort!(ps))
        ki = kindinfo(ir.op_kind[op.id])
        nown = ir.op_nown[op.id]
        for p in ps
            p <= nown && !role_of(ki, p).variadic &&
                edit_error("$(ki.kind) $op: operand $p (`$(role_of(ki, p).name)`) cannot be removed")
        end
        check_schema(ki, nown - count(<=(nown), ps), ir.op_nedges[op.id], ir.op_nres[op.id],
                     length(regions(ir, op)), ir.op_attrs[op.id])
    end
    return Removal(targets, rows)
end

# Remove the operand words at positions `ps` of `op`, its own operands or edge arguments.
function drop_words!(ir::IR, op::Op, ps)
    words = collect(all_words(ir, op))
    gone = falses(length(words))
    gone[ps] .= true
    lens = edge_lens(ir, op)
    row = ir.op_edges[op.id]
    for e in eachindex(lens)
        off = ir.edge_off[row + e]
        lens[e] -= count(view(gone, off+1:off+lens[e]))
    end
    set_words!(ir, op, words[.!gone], lens)
end

function apply_removal!(ir::IR, plan::Removal)
    for (op, ps) in plan.rows
        drop_words!(ir, op, ps)
    end
    for (t, ks) in plan.targets
        vals = isentry(t) ? ir.reg_args[t.id] : collect(results(ir, Op(t.id)))
        gone = falses(length(vals))
        gone[ks] .= true
        foreach(v -> ir.val_def[v.id] = 0, vals[gone])
        keep = vals[.!gone]
        if isentry(t)
            ir.reg_args[t.id] = keep
        else
            base = ir.op_res[t.id]
            for (k, v) in enumerate(keep)
                ir.results[base + k] = v
            end
            ir.op_nres[t.id] = Int32(length(keep))
        end
        renumber!(ir, keep)
    end
end

renumber!(ir::IR, vals) = for (i, v) in enumerate(vals)
    ir.val_index[v.id] = Int32(i)
end

# The new operand words of the operations an `add_input!` changes, staged.
mutable struct Staged
    words::Vector{Operand}
    lens::Vector{Int}           # arguments per explicit edge
    nown::Int
end
staged!(st::Dict{Op, Staged}, ir::IR, op::Op) = get!(st, op) do
    Staged(collect(all_words(ir, op)), edge_lens(ir, op), ir.op_nown[op.id])
end

"""
    add_input!(ir, target, T; value = source -> x) -> Value

Add a slot of type `T` at the end of `target`'s signature (an argument of a region, a
result of an operation) and feed it on every incoming transfer: `value` is called with
each source (an `Edge`, or the owning `Op` for a transfer it makes itself) and returns the
operand to pass, which an explicit edge appends to its arguments, a terminator that
forwards its own operands (`yield`) to them, and an owner places by its interface's
`grow_entry`. Everything is computed and checked first (`value` must only read the IR), so
a throwing `value`, a malformed transfer into `target`, an owner without `grow_entry` or a
kind that does not take one more operand or result leaves the IR as it was. A terminator
that forwards to several targets passes the new operand to each of them: the others are
then short of a slot until they get one too.
"""
function add_input!(ir::IR, t::Target, @nospecialize(T); value)
    check_target(ir, t)
    isexit(t) && edit_error("the function exit has no slots")
    o = isentry(t) ? owner(ir, Region(t.id)) : Op(t.id)
    o === nothing && edit_error("the function's arguments are not edited")
    if iscompletion(t)
        ki = kindinfo(ir.op_kind[t.id])
        ki.nresults < 0 || edit_error("$(ki.kind) $(Op(t.id)) has $(ki.nresults) results, always")
    end
    st = Dict{Op, Staged}()
    for inc in strict_incoming(ir, t)
        src = inc.source
        x = encode!(ir, value(src))::Operand
        istoken(x) && edit_error("a slot cannot be fed a token")
        check_alive(ir, (x,))
        if src isa Op
            grow = owner_interface(ir, src).grow_entry
            grow === nothing &&
                edit_error("$(ir.op_kind[src.id]) $src enters $t itself and has no edit for its signature")
            # (what the dialect's callback answers has no type known here: a comprehension
            # over it would be an `Array` of unknown dimension)
            own = Operand[]
            for y in grow(ir, src, t, unpack(ir, x))
                push!(own, encode!(ir, y)::Operand)
            end
            check_alive(ir, own)
            s = staged!(st, ir, src)
            s.words = [own; s.words[s.nown+1:end]]
            s.nown = length(own)
        elseif isexplicit(ir, src.op)
            s = staged!(st, ir, src.op)
            insert!(s.words, s.nown + sum(s.lens[1:src.k]) + 1, x)
            s.lens[src.k] += 1
        else
            s = staged!(st, ir, src.op)
            insert!(s.words, s.nown + 1, x)
            s.nown += 1
        end
    end
    for (op, s) in st
        ki = kindinfo(ir.op_kind[op.id])
        check_schema(ki, s.nown, length(s.lens), ir.op_nres[op.id], length(regions(ir, op)),
                     ir.op_attrs[op.id])
        for i in 1:s.nown
            check_role(ki, i, s.words[i])
        end
    end
    # commit
    v = add_slot!(ir, t, T)
    for (op, s) in st
        set_words!(ir, op, s.words, s.lens)
    end
    edited!(ir)
    return v
end


## moving

"""
    move!(ir, op, pos)

Move `op` to `pos`, keeping its id and its results'. It cannot go into its own regions,
nor after a terminator, nor away from what the edges inside it go to; a terminator is
not moved.
"""
function move!(ir::IR, op::Op, pos::Position)
    checkop(ir, op)
    isterminator(ir.op_kind[op.id]) && edit_error("terminators cannot be moved")
    (pos.tag == POS_BEFORE || pos.tag == POS_AFTER) && pos.id == op.id && return op
    r, _, _ = resolve(ir, pos)
    any(own -> encloses(ir, own, r), regions(ir, op)) &&
        edit_error("cannot move $op into its own region")
    check_placement(ir, ir.op_kind[op.id], pos)
    check_edges_follow(ir, op, r)
    unlink!(ir, op)
    link!(ir, op, pos)
    edited!(ir)
    return op
end

# Refuse unless every explicit edge nested in `op` to a target outside it is still
# enclosed by that target's operation once `op` is in region `dest`.
function check_edges_follow(ir::IR, op::Op, dest::Region)
    for own in regions(ir, op)
        walk(ir, own) do t
            isexplicit_terminator(ir, t) || return
            for e in edges(ir, t)
                tg = target(ir, e)
                o = owner(ir, tg)
                o === nothing || o == op || any(x -> encloses(ir, x, ir.op_parent[o.id]), regions(ir, op)) ||
                    encloses_edge(ir, tg, dest) ||
                    edit_error("moving $op takes $(ir.op_kind[t.id]) $t away from $tg")
            end
        end
    end
end

"""
    move_body!(ir, r, pos)

Move the operations of region `r`, all but its terminator, to `pos`, in order, keeping
their ids and locations: the arm an `if` is known to take, say, moved before the `if`.
`pos` cannot be in `r` or inside one of its operations, nor after a terminator, and an
explicit edge nested in a moved operation must still be enclosed by the operation it
targets; everything is checked before anything moves. What the moved operations use is
the caller's to keep visible: `r`'s arguments, which stay with `r`, among others.
"""
function move_body!(ir::IR, r::Region, pos::Position)
    isalive(ir, r) || edit_error("region $r does not exist or was erased")
    t = terminator(ir, r)
    t === nothing && edit_error("region $r has no terminator")
    dest, _, next = resolve(ir, pos)
    encloses(ir, r, dest) && edit_error("cannot move the body of region $r into itself")
    next == 0 && terminator(ir, dest) !== nothing &&
        edit_error("nothing can follow the terminator of region $dest")
    first = ir.reg_first[r.id]
    first == t.id && return nothing
    cur = first
    while cur != t.id
        check_edges_follow(ir, Op(cur), dest)
        cur = ir.op_next[cur]
    end
    move_run!(ir, first, t.id, pos)
    edited!(ir)
    return nothing
end

# Link the operations of a region from `first` up to `last` (0: the end) at `pos`, in
# order; returns the last one moved.
function move_run!(ir::IR, first::Int32, last::Int32, pos::Position)
    cur = first
    op = NO_OP
    while cur != last
        op = Op(cur)
        cur = ir.op_next[cur]
        unlink!(ir, op)
        link!(ir, op, pos)
        (pos.tag == POS_AFTER || pos.tag == POS_START) && (pos = after(op))
    end
    return op
end


## operands

"""
    setoperand!(ir, use, x)

Make the operand at `use` be `x` (a `Value`, `Literal`, `GlobalRef`, `Absent` or, in a
token role, a `Token`).

This is a substitution that computes the same: the operation keeps what is known of it,
its flags (Julia's effect flags, which [`effects`](@ref) and [`removable`](@ref) read)
and the lattice elements of its results, which rest on the operands it had. The editor
must know that they still hold. Only what the layer derived from the operand itself is
dropped (a call's call info). To change what an operation computes, replace it, which
keeps its id and drops what was known ([`replace!`](@ref)):

    # x ÷ 2 becomes x ÷ y: inference found x ÷ 2 cannot throw, which x ÷ y can
    setoperand!(ir, Use(d, 3), y)          # wrong: still removable, `dce!` may delete it
    replace!(ir, d, k"julia.call", GlobalRef(Base, :checked_sdiv_int), x, y)   # right

A pass that changes what a value computes also repairs the facts of the operations that
use it, before a query, a pass or the export reads them (docs/design.md §3.7).
"""
function setoperand!(ir::IR, u::Use, @nospecialize(x))
    write_operands!(ir, [(u, operand_for(ir, u, x))])
    edited!(ir)
    return u.op
end

# Check that `x` can be the operand at `u`, and encode it.
function operand_for(ir::IR, u::Use, @nospecialize(x))
    op = u.op
    checkop(ir, op)
    1 <= u.index <= ir.op_nopnd[op.id] ||
        edit_error("$op has $(ir.op_nopnd[op.id]) operands, not $(u.index)")
    o = encode!(ir, x)
    if u.index <= ir.op_nown[op.id]
        check_role(kindinfo(ir.op_kind[op.id]), u.index, o)
    else
        istoken(o) && edit_error("an edge argument cannot be a token")
    end
    check_alive(ir, (o,))
    return o
end

function write_operands!(ir::IR, todo::Vector{Tuple{Use, Operand}})
    for (u, o) in todo
        old = ir.operands[ir.op_opnd[u.op.id] + u.index]
        write_word!(ir, u, o)
        o != old && u.index <= ir.op_nown[u.op.id] && drop_facts!(ir.ext, ir, u.op, true)
    end
end

"""
    replace_uses!(ir, v => x, ...) -> Int

Make every use of each `v` use `x` instead; returns the number of uses replaced. The
pairs apply at once (`a => b, b => a` swaps), and every use is checked before any is
changed. Costs time proportional to the number of pairs and uses.

As for [`setoperand!`](@ref), each `x` must compute what its `v` does wherever `v` is
used (a value proved equal, a constant `v` is known to have): the users keep their flags
and the lattice elements of their results. Forwarding the results of an operation and
erasing it is `replace!(ir, op => values)`; changing what a user computes is
[`replace!`](@ref) of the user.
"""
function replace_uses!(ir::IR, pairs::Pair...)
    vs = Value[]
    for (v, _) in pairs
        v isa Value || edit_error("replace_uses! takes value => replacement pairs")
        isalive(ir, v) || edit_error("$v does not exist or was erased")
        push!(vs, v)
    end
    allunique(vs) || edit_error("a value is replaced twice")
    todo = Tuple{Use, Operand}[(u, operand_for(ir, u, x)) for (v, x) in pairs for u in uses(ir, v)]
    write_operands!(ir, todo)
    edited!(ir)
    return length(todo)
end


## replacing operations

"""
    replace!(ir, op, kind, operands...; types=<op's>, attributes=(;), edges=(),
             loc=<op's>, flags=nothing) -> op

Make `op` an operation of `kind` with `operands` (and, for a terminator, `edges`), in
place: it keeps its id, its position, its location unless `loc` is given, and its
regions, as many as the new kind must have (changing which regions an operation owns is
other surgery). If it has as many results as before, they keep their ids, with the new
`types`, and their uses follow; otherwise the old results must be unused (but by `op`'s
own old operands) and new ones are made, and the explicit edges inside `op` that complete
it must pass as many values as it now has results. Nothing else of what `op` was stays:
its attributes and flags are the new ones (`flags = nothing`: none; else a `UInt32` or
an `Int`), and what the layer derived about it and its results goes. A terminator is
replaced by a terminator. Refused while a token names `op`, and when the new operands use
a result that goes or name `op` by token. Side tables and worklists keyed by `op` stay valid; a `Use` or `Edge`
of it expires. As after every primitive, a failing `verify` of the debug switch leaves
the edit made.
"""
function replace!(ir::IR, op::Op, k::Kind, @nospecialize(operands...); types = nothing,
                  attributes = (;), edges = (), loc::Union{Nothing, Loc} = nothing,
                  flags = nothing)
    replace_op!(ir, op, k, anyvec(operands), types === nothing ? nothing : anyvec(types),
                edgevec(k, edges), attrtuple(k, attributes), loc, flagword(flags))
    edited!(ir)
    return op
end

Base.@nospecializeinfer function replace_op!(
        ir::IR, op::Op, k::Kind, operands::Vector{Any}, types::Union{Nothing, Vector{Any}},
        edges::Vector{EdgeSpec}, @nospecialize(attributes::NamedTuple),
        loc::Union{Nothing, Loc}, flags::Union{Nothing, UInt32})
    checkop(ir, op)
    oldk = ir.op_kind[op.id]
    isterminator(k) == isterminator(oldk) ||
        edit_error("replace a terminator by a terminator, and only that")
    nres = Int(ir.op_nres[op.id])
    types = types === nothing ? Any[ir.val_type[v.id] for v in results(ir, op)] : types
    keep = length(types) == nres
    loc = loc === nothing ? ir.op_loc[op.id] : loc
    words, nown, rows, flg = encode_op(ir, k, operands, edges, length(types), attributes,
                                       length(regions(ir, op)), loc, flags)
    # nothing names `op` by token, nor uses the results that go (but `op` itself, whose
    # operands these words replace)
    check_boundary(ir, Set((op,)), keep ? Set{Value}() : Set{Value}(results(ir, op)))
    # (nor may it name itself by token, or use the results that go)
    check_alive(ir, words, x -> x isa Op ? x == op : !keep && ir.val_def[x.id] == op.id)
    r = ir.op_parent[op.id]
    for (t, _, len) in rows
        check_row(ir, k, r, t, len)
    end
    # an exit that completes `op` from one of its regions passes as many values as the
    # replacement has results
    if !keep
        for reg in regions(ir, op)
            walk(ir, reg) do o
                isexplicit_terminator(ir, o) || return
                for j in 1:ir.op_nedges[o.id]
                    e = Edge(o, j)
                    ir.edge_target[edge_row(ir, e)] == completion(op) &&
                        length(edge_slots(ir, e)) != length(types) &&
                        edit_error("$o completes $op with $(length(edge_slots(ir, e))) values, not $(length(types))")
                end
            end
        end
    end

    lens = Int[len for (_, _, len) in rows]
    set_words!(ir, op, words, lens, Target[t for (t, _, _) in rows])
    ir.op_kind[op.id] = k
    ir.op_attrs[op.id] = attributes
    ir.op_flags[op.id] = flg
    ir.op_loc[op.id] = loc
    if keep
        for (i, v) in enumerate(results(ir, op))
            ir.val_type[v.id] = types[i]
        end
    else
        foreach(v -> ir.val_def[v.id] = 0, results(ir, op))
        base = ir.op_res[op.id] = reserve!(ir.results, ir.op_res[op.id], Int32(nres), length(types))
        for (i, T) in enumerate(types)
            ir.results[base + i] = new_value!(ir, T, op.id, i)
        end
        ir.op_nres[op.id] = Int32(length(types))
    end
    drop_facts!(ir.ext, ir, op, false)
    keep && foreach(v -> drop_facts!(ir.ext, ir, v, false), results(ir, op))
    return op
end

"""
    replace!(ir, op => values)

Make every use of each result of `op` use the operand in the same place of `values` (a
tuple or vector, one per result) and erase `op` with everything nested in it, as one
edit. Refused, leaving the IR as it was, if `op` is a terminator, if a value in `values`
is erased with `op` (a result of `op`, or anything defined inside it), if something
outside `op` uses a value defined inside it, if a token outside `op` names it or an
operation inside it (one inside naming one inside goes with both), or if a use cannot
take its replacement (a token where a value goes).
"""
function replace!(ir::IR, p::Pair{Op})
    op, xs = p
    checkop(ir, op)
    k = ir.op_kind[op.id]
    isterminator(k) &&
        edit_error("a region needs its terminator: replace $op ($k) instead of erasing it")
    xs isa Union{Tuple, AbstractVector} ||
        edit_error("replace!(ir, op => values) takes a tuple or vector of values, one per result")
    res = results(ir, op)
    length(xs) == length(res) || edit_error("$op ($k) has $(length(res)) results, not $(length(xs))")
    dead = Set{Op}()
    gone = Set{Value}()             # what is defined inside `op`
    doomed!(dead, gone, ir, op; own = false)
    check_boundary(ir, dead, gone)
    todo = Tuple{Use, Operand}[]
    for (v, x) in zip(res, xs)
        o = encode!(ir, x)
        istoken(o) && edit_error("a result cannot be replaced by a token")
        check_alive(ir, (o,), y -> y isa Op ? y in dead : y in gone || ir.val_def[y.id] == op.id)
        for u in uses(ir, v)
            u.op in dead || push!(todo, (u, operand_for(ir, u, x)))
        end
    end
    write_operands!(ir, todo)
    discard!(ir, op)
    edited!(ir)
    return nothing
end

isexplicit_terminator(ir::IR, op::Op) =
    kindinfo(ir.op_kind[op.id]).terminator == EXPLICIT

## control

"""
    redirect!(ir, edge, target, args)

Send explicit `edge` to `target` with arguments `args`, as many as `target` has slots:
the edit of a branch in `:cfg` form (a `br` or `condbr` to another block), or of the
target of a `break` or `continue`. The terminator keeps its id and kind; the `Use`s of
its operands expire. It checks that the edge exists, that the edge is inside the
operation `target` belongs to (the function exit aside), and the number of arguments;
whether the edge's kind may go there, whether the arguments are visible at the
terminator and whether the IR stays in its profile are for [`verify`](@ref). An owner-directed
terminator (`yield`) has no edges of its own to redirect.
"""
function redirect!(ir::IR, e::Edge, t::Target, args)
    op = e.op
    checkop(ir, op)
    isexplicit(ir, op) || edit_error("only an explicit terminator's edges can be redirected")
    1 <= e.k <= ir.op_nedges[op.id] ||
        edit_error("$op has $(ir.op_nedges[op.id]) edges, not $(e.k)")
    check_row(ir, ir.op_kind[op.id], ir.op_parent[op.id], t, length(args))
    newargs = Operand[encode!(ir, x)::Operand for x in args]
    any(istoken, newargs) && edit_error("an edge argument cannot be a token")
    check_alive(ir, newargs)
    old = all_words(ir, op)
    slots = edge_slots(ir, e)
    words = sizehint!(Operand[], length(old) - length(slots) + length(newargs))
    append!(words, view(old, 1:first(slots)-1))
    append!(words, newargs)
    append!(words, view(old, last(slots)+1:length(old)))
    lens = edge_lens(ir, op)
    lens[e.k] = length(newargs)
    set_words!(ir, op, words, lens)
    ir.edge_target[edge_row(ir, e)] = t
    edited!(ir)
    return e
end


## types and attributes

"""
    settype!(ir, v, T)

Set the type of `v` to `T`, any type. What the layer derived about `v` that does not fit
`T` is dropped (Julia's lattice element, for one).
"""
function settype!(ir::IR, v::Value, @nospecialize(T))
    isalive(ir, v) || edit_error("$v does not exist or was erased")
    ir.val_type[v.id] = T
    drop_facts!(ir.ext, ir, v, true)
    edited!(ir)
    return v
end

"""
    setlayer!(ir, ext) -> ir

Make `ext` the layer of `ir`. A consumer that converts the IR to its own type system says
so this way, once, before it converts (in the same [`batch!`](@ref)), with `ext` the rules
its `verify` checks (`layer_problems`). On IR imported from Julia, the Julia layer's data
stays and is marked as converted: its facts are still maintained and its queries still
answer, `verify` checks the consumer's rules in place of Julia's type rules, and what
needs Julia's semantics (`IRCode(ir)`, `expand_loops!`) refuses the IR. Otherwise `ext`
replaces the layer's data.
"""
function setlayer!(ir::IR, @nospecialize(ext))
    ir.ext = install_layer(ir.ext, ext)
    edited!(ir)
    return ir
end

# The layer's data once `new` is installed over `old`; a layer that stays marks itself.
install_layer(@nospecialize(old), @nospecialize(new)) = new

"""
    setattributes!(ir, op; attributes...)

Set some of `op`'s attributes, keeping the others.
"""
function setattributes!(ir::IR, op::Op; kwargs...)
    checkop(ir, op)
    attrs = merge(ir.op_attrs[op.id], NamedTuple(kwargs))
    check_attributes(kindinfo(ir.op_kind[op.id]), attrs)
    ir.op_attrs[op.id] = attrs
    edited!(ir)
    return op
end


## surgery: the private writers of the lifts
#
# A lift builds structured operations next to the `cfg` it replaces and moves into them
# what it keeps of the `cfg`: operations, the values its blocks and results bind, the
# exits that complete it. These writers keep the storage and the use index consistent
# and check only what protects them. Unlike the primitives, the ones that grow or empty
# a signature (`add_slot!`, `move_bindings!`) leave the rows into it as they were, for
# the pass to rewrite before its `batch!` ends: the multiplexer moves block arguments
# to itself before the edges go to it, normalization adds arguments to a latch whose
# edges it then rewrites once each, the single-exit lift builds the arms of an `if`
# before it gives the `if` the results they yield.

# Exchange the values that slots `ka` of target `a` and slots `kb` of target `b` bind:
# the value of slot `ka[i]` becomes that of slot `kb[i]` and the other way round. No
# operand changes and both signatures keep their length, so the transfers into either
# still fit. For a pass that creates an operation with slots of its own and gives some
# of them existing values (with their ids, and what layers keep about them); the values
# they had go with what those are taken from.
function swap_bindings!(ir::IR, a::Target, ka, b::Target, kb)
    a != b && length(ka) == length(kb) && allunique(ka) && allunique(kb) ||
        error("the slots exchanged must be distinct, of two targets, and as many on both sides")
    va = Value[binding(ir, Slot(a, k)) for k in ka]
    vb = Value[binding(ir, Slot(b, k)) for k in kb]
    for i in eachindex(va)
        bind!(ir, b, kb[i], va[i])
        bind!(ir, a, ka[i], vb[i])
    end
end

function bind!(ir::IR, t::Target, k::Int, v::Value)
    if isentry(t)
        ir.reg_args[t.id][k] = v
        ir.val_def[v.id] = -t.id
    else
        ir.results[ir.op_res[t.id] + k] = v
        ir.val_def[v.id] = t.id
    end
    ir.val_index[v.id] = Int32(k)
end

# Append a slot of type `T` to the signature of target `t` (an entry or a completion),
# binding a new value, which is returned. Nothing feeds it yet: the caller makes the
# transfers into `t` carry it.
function add_slot!(ir::IR, t::Target, @nospecialize(T))
    isentry(t) && return add_region_arg!(ir, Region(t.id), T)
    v = new_value!(ir, T, t.id, ir.op_nres[t.id] + 1)
    append_slots!(ir, t, (v,))
    return v
end

# Bind `vals` to new slots at the end of `t`'s signature.
function append_slots!(ir::IR, t::Target, vals)
    if isentry(t)
        args = ir.reg_args[t.id]
        for v in vals
            push!(args, v)
            bind!(ir, t, length(args), v)
        end
    else
        op = Op(t.id)
        n = ir.op_nres[op.id]
        base = ir.op_res[op.id]
        ir.op_res[op.id] = reserve!(ir.results, base, n, n + length(vals))
        ir.op_res[op.id] == base || copyto!(ir.results, ir.op_res[op.id] + 1, ir.results, base + 1, n)
        for v in vals
            n += Int32(1)
            ir.op_nres[op.id] = n
            bind!(ir, t, Int(n), v)
        end
    end
end

# Move the values that slots `ks` of target `from` bind to new slots at the end of the
# signature of `to`, in that order, keeping their ids; `from` keeps its other slots. For
# a lift that creates an operation without those slots and gives it the values of a
# block's arguments or of an operation's results. The transfers into `from` still carry
# them: the caller sends those elsewhere, or discards `from`.
function move_bindings!(ir::IR, from::Target, ks, to::Target)
    for t in (from, to)
        check_target(ir, t)
        isexit(t) && error("the function exit has no slots")
    end
    from != to && allunique(ks) || error("cannot move slots $ks of $from to $to")
    vals = Value[binding(ir, Slot(from, k)) for k in ks]
    keep = Value[binding(ir, Slot(from, k)) for k in 1:nslots(ir, from) if !(k in ks)]
    if isentry(from)
        ir.reg_args[from.id] = keep
    else
        copyto!(ir.results, ir.op_res[from.id] + 1, keep, 1, length(keep))
        ir.op_nres[from.id] = Int32(length(keep))
    end
    renumber!(ir, keep)
    append_slots!(ir, to, vals)
end

# Append operand `o` to the own operands of `op` (before the arguments of its edges).
function push_operand!(ir::IR, op::Op, o::Operand)
    words = collect(all_words(ir, op))
    insert!(words, ir.op_nown[op.id] + 1, o)
    set_words!(ir, op, words, edge_lens(ir, op))
end

# Remove `slots` from their targets' signatures with the operands that feed them on every
# transfer, as `erase!(ir, Op[]; inputs)` does, without asking whether something else
# still uses the values they bind: the caller knows nothing does.
remove_slots!(ir::IR, slots) = apply_removal!(ir, plan_removal(ir, slots, NO_OPS))
const NO_OPS = Set{Op}()

# A new block at the end of the blocks of `cfg`, with arguments of these types.
function add_block!(ir::IR, cfg::Op, types = ())
    r = new_region!(ir, cfg)
    push!(ir.region_lists[ir.op_regions[cfg.id]], r)
    foreach(T -> add_region_arg!(ir, r, T), types)
    return r
end

# Send explicit edge `e`, with its arguments, to `t`, which takes as many. (A lift may
# retarget an edge before it is where its target encloses it.)
function retarget!(ir::IR, e::Edge, t::Target)
    check_target(ir, t)
    length(edge_slots(ir, e)) == nslots(ir, t) ||
        error("$(e.op) carries $(length(edge_slots(ir, e))) values to $t")
    ir.edge_target[edge_row(ir, e)] = t
end

# Move the operations of a region from `first` up to `stop` (`nothing`: to the end,
# its terminator included) to `b`, in order, keeping their ids. `b` must not be next to
# or inside one of them; a terminator moves only to the end of a region that has none.
# Unlike `move_body!`, for a lift that may move edges away from their targets for a
# while.
function move_ops!(ir::IR, first::Union{Op, Nothing}, stop::Union{Op, Nothing}, b::Builder)
    last = stop === nothing ? Int32(0) : stop.id
    (first === nothing || first.id == last) && return
    src = ir.op_parent[first.id]
    stop === nothing || ir.op_parent[stop.id] == src && order(ir, first) < order(ir, stop) ||
        error("$stop does not follow $first in its region")
    inrun(id) = in_run(ir, first.id, last, id)
    # (a terminator is last in its region: in the run only if it runs to the end)
    k = ir.op_kind[stop === nothing ? ir.reg_last[src.id] : first.id]
    # `b` is not inside or next to the run: of the operations around it, only those in
    # the run's region can be in the run
    dest, _, _ = resolve(ir, b.pos)
    (b.pos.tag == POS_BEFORE || b.pos.tag == POS_AFTER) && dest == src && inrun(b.pos.id) &&
        error("cannot move operations next to themselves")
    q = dest
    while q != ROOT && q != NO_REGION
        o = ir.reg_owner[q.id]
        q = ir.op_parent[o.id]
        q == src && inrun(o.id) && error("cannot move $o into itself")
    end
    check_placement(ir, k, b.pos)
    advance!(b, move_run!(ir, first.id, last, b.pos))
end

# Whether operation `id` is one of those from `first` up to `last` (0: the end).
function in_run(ir::IR, first::Int32, last::Int32, id::Int32)
    while first != last
        first == id && return true
        first = ir.op_next[first]
    end
    return false
end

# Move the operations of region `r` before its terminator to `b`.
move_ops!(ir::IR, r::Region, b::Builder) = move_ops!(ir, first_op(ir, r), terminator(ir, r), b)

# For the bulk rewrites of whole passes (the lifts, loop expansion, promotion): make every
# operand that names a key of `subst` name what it maps to instead, following chains
# (`a => b`, `b => c`). One sweep of the operand words of every live operation, or of
# those nested in region `r`; the use index, if there is one, follows. What layers
# derived about the operations stays: the operands they read are the same values.
function substitute_values!(ir::IR, subst::Dict{Value, Operand}, r::Union{Nothing, Region} = nothing)
    isempty(subst) && return
    idx = ir.useindex
    idx === nothing || grow!(idx, ir)
    function resolve_operand(o::Operand)
        while isvalue(o)
            n = get(subst, value(o), nothing)
            n === nothing && return o
            o = n
        end
        return o
    end
    function substitute_op!(id::Int32)
        base = ir.op_opnd[id]
        for i in 1:ir.op_nopnd[id]
            p = Int32(base + i)
            o = ir.operands[p]
            isvalue(o) && haskey(subst, value(o)) || continue
            indexed = idx !== nothing && idx.owner[p] != 0
            indexed && unlink_word!(idx, ir, p)
            ir.operands[p] = resolve_operand(o)
            indexed && link_word!(idx, ir, p, id)
        end
    end
    if r === nothing
        for id in Int32(1):Int32(nops(ir))
            ir.op_kind[id] == NO_KIND || substitute_op!(id)
        end
    else
        walk(op -> substitute_op!(op.id), ir, r)
    end
end
