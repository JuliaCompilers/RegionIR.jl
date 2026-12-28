# Editing primitives maintain order links, definitions, edge rows and any existing use
# index. They check live handles, kind schemas, explicit edge arity and enclosure,
# external references on erasure, and the region tree and terminator placement on moves. A
# failed precondition raises `ArgumentError` without changing the program, though the IR
# may retain an interned literal or consume an ID.
#
# Leave visibility, dominance, kind checks and layer rules to `verify`. Run it between
# passes or use `DEBUG` to check every edit outside a `batch!`. The editor must keep types
# and inferred facts valid. Primitives notify the layer of changes that invalidate local
# facts through `drop_facts!`.

edit_error(msg) = throw(ArgumentError(msg))


## Debug verification

"""
    batch!(f, ir) -> f()

Run `f()` and return its result. With [`DEBUG`](@ref) enabled, verify `ir` once after the
outermost batch returns. This allows a sequence of edits to leave the IR temporarily
invalid.

Each primitive still checks its own preconditions and takes effect immediately. If `f`
throws, the edits remain and the batch skips verification.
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

edited!(ir::IR) = (ir.debug && ir.depth == 0 && verify(ir); nothing)

"""
    drop_facts!(ext, ir, op::Op, fits::Bool)
    drop_facts!(ext, ir, v::Value, fits::Bool)

Notify the layer that an edit may have invalidated facts about an operation or value.

For an operation, `fits = true` means a substitution changed an operand (`setoperand!` or
`replace_uses!`). Drop facts that depend on the old operands. For a value it means
`settype!` changed the type. Drop facts incompatible with the new type.

With `fits = false`, discard all facts about the operation or value redefined by
`replace!` or `redefined!`. The core stores no such facts.
"""
drop_facts!(@nospecialize(ext), ir::IR, @nospecialize(x), fits::Bool) = nothing


## Checks

# The index can only track references to live values and operations. `dies` identifies
# handles that the current edit will erase.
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

# Accept live region entries, live operation completions and the function exit.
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

# Number of slots in an existing target.
nslots(ir::IR, t::Target) =
    isentry(t) ? length(ir.reg_args[t.id]) : iscompletion(t) ? Int(ir.op_nres[t.id]) : 0

# Every explicit edge except a function exit must lie inside the operation that owns its
# target, and no explicit edge leaves an applied region. This lets signature edits and
# erasure find every incoming edge by walking that owner. The verifier checks the more specific rules for each kind of edge.
function check_row(ir::IR, k::Kind, r::Region, t::Target, n::Integer)
    check_target(ir, t)
    encloses_edge(ir, t, r) || edit_error("$k: $t does not enclose the edge to it")
    left = applied_exit(ir, t, r)
    left === nothing || edit_error("$k: the edge to $t would leave region $left, which its owner applies")
    want = nslots(ir, t)
    n == want || edit_error("$k: $t takes $want arguments, not $n")
end

# An edge in `r` may exit the function or target an enclosing operation.
function encloses_edge(ir::IR, t::Target, r::Region)
    o = owner(ir, t)
    o === nothing && return !isentry(t)        # only the function exit is valid here
    while r != ROOT
        own = ir.reg_owner[r.id]
        own == o && return true
        r = ir.op_parent[own.id]
        r == NO_REGION && return false
    end
    return false
end

# A terminator must come last. Builders can insert into regions without a terminator.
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


## Operand words

# Reserve `m` entries to replace the `n` entries following `base`. Reuse the range if it
# fits or can grow at the end of the pool. Otherwise append a new range and leave the old
# one unused. Return the base of the chosen range.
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

# Replace the operands of `op`. Its own operands come first, then the arguments of each
# explicit edge. `lens` counts those arguments per edge. Supply `targets` when the edges
# themselves change.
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
        for col in (ir.edge_off, ir.edge_len)       # same length as `edge_target`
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

# Update the use index but leave layer facts intact. Lifts use this when a new definition
# names the same value.
function write_word!(ir::IR, u::Use, o::Operand)
    isalive(ir, u.op) && 1 <= u.index <= ir.op_nopnd[u.op.id] || error("$(latest_string(u)) does not exist")
    p = Int32(ir.op_opnd[u.op.id] + u.index)
    idx = ir.useindex
    if idx !== nothing
        grow!(idx, ir)
        unlink_word!(idx, ir, p)
    end
    ir.operands[p] = o
    idx === nothing || link_word!(idx, ir, p, u.op.id)
end


## Creating and placing operations

function anchor_loc(ir::IR, pos::Position)
    if pos.tag == POS_BEFORE || pos.tag == POS_AFTER
        return ir.op_loc[pos.id]
    end
    o = owner(ir, Region(pos.id))
    return o === nothing ? NO_LOC : ir.op_loc[o.id]
end

# Common implementation for builders and `insert!` after argument collection. Builders
# pass `check=false` because regions and targets may be incomplete. A `phic` can even use
# placeholder tokens for upsilons that the importer will create later.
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
    check && edited!(ir)            # Only `insert!` checks the resulting IR.
    return op
end

"""
    insert!(ir, pos, kind, operands...; types=(), attributes=(;), edges=(), loc, flags) -> Op

Create an operation at `pos` (see [`before`](@ref), [`after`](@ref), [`at_start`](@ref)
and [`at_end`](@ref)). Nothing may follow a terminator. To create an operation that owns
regions, use a [`Builder`](@ref).

The default source location comes from the adjacent operation for `before` and `after`, or
from the region owner for `at_start` and `at_end`. Pass Julia statement flags as a
`UInt32` or an `Int`.
"""
Base.insert!(ir::IR, pos::Position, k::Kind, @nospecialize(operands...); types = (),
             attributes = (;), edges = (), regions::Int = 0,
             loc::Union{Nothing, Loc} = nothing, flags = nothing) =
    create!(ir, pos, k, anyvec(operands), anyvec(types), edgevec(k, edges),
            attrtuple(k, attributes), regions, NO_REGION_ARGS, loc, flagword(flags),
            true)

# Mark the subtree erased and remove nested operands from the use index. The caller
# handles unlinking and unindexing `op` itself.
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

# Discard a subtree without checking external uses. The caller must repair any remaining
# uses before its `batch!` ends.
function discard!(ir::IR, op::Op)
    unindex_op!(ir, op)
    ir.op_parent[op.id] == NO_REGION || unlink!(ir, op)
    kill!(ir, op)
    return nothing
end

# Collect the subtree in `dead` and its values in `gone`. Include the results of `op`
# itself only when `own` is true.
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

# All uses of erased values must disappear with their operations (`dead`) or operand
# positions (`rows`). Tokens naming erased operations must belong to `dead`.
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

Erase `op` and everything nested in it. The edit fails if an outside operation still uses
a value defined in the subtree or names an operation there by token. The first call builds
the use index if necessary.

A region needs its terminator. To change it, use
`replace!(ir, terminator(ir, r), kind, operands...; edges)`.
"""
function erase!(ir::IR, op::Op)
    checkop(ir, op)
    k = ir.op_kind[op.id]
    isterminator(k) && edit_error("a region needs its terminator: replace $op instead of erasing it")
    ir.op_regions[op.id] == 0 || return erase!(ir, Op[op])
    # For a leaf operation, check only its results and incoming token references.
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

Erase the operations in `ops` and their contents. In the same edit, remove the region
arguments or operation results in `inputs` from their target [`signature`](@ref)s and
remove the operands that supply them on every incoming transfer.

Use this to remove a dead cycle, such as a loop argument whose only use computes its own
next value. Remove coupled slots together. For example, an `scf.for` carry binds both a
body argument and a result from the same operands.

All uses of deleted values must disappear with the operations or operands being removed,
and no surviving operation may name a deleted operation by token. Each transfer to an
affected target must be well formed. Each source's schema must allow the operand removal.
Function arguments and slots produced by their owner, such as a counted loop's induction
variable, cannot be removed this way.

Slots inside an erased operation disappear automatically. List each other input at most
once. If an owner forwards operands by position, its dialect must ensure the remaining
operands still reach the intended slots. `verify` checks arities.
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

# Internal form with inputs already resolved to slots.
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
        isalive(ir, op) && discard!(ir, op)     # An erased parent takes its children with it.
    end
    edited!(ir)
    return nothing
end


## Signatures
#
# Signature edits reject malformed incoming transfers before changing the IR. The queries
# `transfers` and `incoming` skip those transfers.

function strict_incoming(ir::IR, t::Target)
    incs = Transfer[]
    collect_incoming!(incs, ir, t, true)
    return incs
end

# Plan against the original IR. Record the slots each target loses and the operand
# positions each surviving source loses.
struct Removal
    targets::Vector{Pair{Target, Vector{Int}}}
    rows::Dict{Op, Vector{Int}}
end

# Walk each owner once to collect transfers into its affected targets.
function plan_removal(ir::IR, slots, dead::Set{Op})
    bytarget = Dict{Target, Vector{Int}}()
    order = Target[]
    t, n, ks = function_exit, 0, nothing     # cache the previous target and slots
    for s in slots
        s isa Slot || edit_error("slots must be `Slot`s, not $(repr(s))")
        if s.target != t || n == 0
            t = s.target
            check_target(ir, t)
            isexit(t) && edit_error("the function exit has no slots")
            n = nslots(ir, t)
            o = isentry(t) ? owner(ir, Region(t.id)) : Op(t.id)
            o === nothing && edit_error("the function's arguments are not edited")
            # Slots disappear with their owner.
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
    owners = Dict{Op, Set{Target}}()        # group targets by owner
    for t in order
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

# Remove the operand positions in `ps`, including any edge arguments.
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

# Stage changes to each source of an incoming transfer before committing `add_input!`.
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

Append a slot of type `T` to the signature of `target`. Return the new region argument or
operation result.

For each incoming transfer, `value(source)` supplies the operand for the new slot. The
source is an `Edge` or the owning `Op` for a direct transfer. Explicit edges append the
operand to their arguments. A `yield` appends it to its forwarded operands. An owner uses
its `grow_entry` callback to place the operand.

A `yield` forwards the new operand to every successor. If there are several, the others
will be short one slot until you update their signatures too.

The callback `value` may only read the IR. The edit checks all changes before applying
any. A throwing callback, a malformed transfer, a missing `grow_entry` or a kind that
cannot accept another operand or result leaves the IR unchanged.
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
            # Build a vector explicitly. A comprehension over the callback result would
            # infer an array of unknown dimension.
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
    # Apply the staged changes.
    v = add_slot!(ir, t, T)
    for (op, s) in st
        set_words!(ir, op, s.words, s.lens)
    end
    edited!(ir)
    return v
end


## Moving

"""
    move!(ir, op, pos)

Move `op` to `pos`, preserving its ID and result IDs. A move cannot put an operation
inside itself, after a terminator or outside the owners targeted by its nested edges, nor
make such an edge leave an applied region (see [`RegionOwner`](@ref)).
Terminators cannot move.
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

# Check that the new location keeps each nested edge inside the operation that owns its
# target, and inside every applied region around the edge.
function check_edges_follow(ir::IR, op::Op, dest::Region)
    for own in regions(ir, op)
        walk(ir, own) do t
            isexplicit_terminator(ir, t) || return
            for e in edges(ir, t)
                tg = target(ir, e)
                o = owner(ir, tg)
                # Edges to operations that move along stay valid.
                o !== nothing && (o == op || any(x -> encloses(ir, x, ir.op_parent[o.id]), regions(ir, op))) &&
                    continue
                o === nothing || encloses_edge(ir, tg, dest) ||
                    edit_error("moving $op takes $(ir.op_kind[t.id]) $t away from $tg")
                applied_exit(ir, tg, dest) === nothing ||
                    edit_error("moving $op makes $(ir.op_kind[t.id]) $t leave a region that its owner applies")
            end
        end
    end
end

"""
    move_body!(ir, r, pos)

Move every operation of `r` except its terminator to `pos`, preserving order, IDs and
locations. For example, move the body of a known `if` arm just before the `if`.

The destination must lie outside `r` and its descendants and cannot follow a terminator.
Each nested explicit edge must remain inside the operation that owns its target, without
leaving an applied region. These checks run before anything moves.

The caller must keep operands visible at the new location. In particular, the arguments of
`r` stay behind.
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

# Move the operations from `first` up to but excluding `last` to `pos` in order. Use 0 for
# the end of the region. Return the last operation moved.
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


## Operands

"""
    setoperand!(ir, use, x)

Set the operand at `use` to `x`, a `Value`, `Literal`, `GlobalRef`, `Absent` or, for a
token role, a `Token`.

Use this for equivalent substitutions. The operation retains its flags and the lattice
elements of its results. You must ensure these facts still hold. In particular,
[`effects`](@ref) and [`removable`](@ref) rely on Julia's effect flags. Changing a call
operand drops the call info.

Use [`replace!`](@ref) when the operation's computation changes. It keeps the operation ID
and discards the old facts. For example, changing a divisor can introduce a divide-by-zero
exception.

    # Inference proved x ÷ 2 cannot throw. That proof need not hold for x ÷ y.
    setoperand!(ir, Use(d, 3), y)          # Unsafe. `dce!` may still delete the division.
    replace!(ir, d, k"julia.call", GlobalRef(Base, :checked_sdiv_int), x, y)

If a value changes meaning, repair any affected facts about its users before a query, pass
or export reads them. See [`redefined!`](@ref) for values that keep their IDs.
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

Replace every use of each `v` with `x` and return the number of occurrences replaced. All
pairs apply simultaneously, so `a => b, b => a` swaps the two values. The edit checks all
uses before changing any. With the index built, work is proportional to the number of
pairs and uses.

As with [`setoperand!`](@ref), each replacement must compute the same value at every use.
Users retain their flags and result lattice elements. Use `replace!(ir, op => values)` to
forward results and erase the defining operation. Use [`replace!`](@ref) to change a
user's computation and [`redefined!`](@ref) to report a change in the definition of `v`
itself.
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


## Replacing operations

"""
    replace!(ir, op, kind, operands...; types=<op's>, attributes=(;), edges=(),
             loc=<op's>, flags=nothing) -> op

Replace `op` in place with an operation of `kind`. It keeps its ID, position, regions and,
unless you supply `loc`, its source location. Side tables and worklists keyed by `op`
remain valid. Its `Use` and `Edge` handles expire.

The new kind must accept the existing number of regions. Replace a terminator only with
another terminator, and supply `edges` for explicit transfers.

- With the same result count, each result keeps its ID and uses. Supply `types` to change
  the result types.
- With a different count, the edit creates new results. Only the old operands of `op`
  itself may use the old results. Explicit edges that complete `op` must already supply
  the new number of arguments.

The edit fails if a token names `op`, or if a new operand names `op` by token or uses a
result being removed. Replacement discards facts about the old operation and its results.
Attributes and flags come from the replacement. By default both are empty. Supply Julia
statement flags as a `UInt32` or an `Int`.

As with other edits, a failed `verify` under the debug switch leaves the change in place.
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
    # Old operands disappear, so only outside references can prevent replacement here.
    check_boundary(ir, Set((op,)), keep ? Set{Value}() : Set{Value}(results(ir, op)))
    # The new operands cannot refer to deleted results or name the operation by token.
    check_alive(ir, words, x -> x isa Op ? x == op : !keep && ir.val_def[x.id] == op.id)
    r = ir.op_parent[op.id]
    for (t, _, len) in rows
        check_row(ir, k, r, t, len)
    end
    # Explicit exits must already match the new result count.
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

Replace each result of `op` with the corresponding operand in `values`, then erase `op`
and everything nested in it. Supply one operand per result in a tuple or vector.

The edit checks all preconditions before changing the IR. The operation must be a
nonterminator. Each replacement must survive the edit and fit every use. No outside
operation may use a value defined inside `op` or name `op` or any nested operation by
token. References entirely within the erased subtree disappear with it.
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

## Control

"""
    redirect!(ir, edge, target, args)

Redirect an explicit edge to `target` with arguments `args`. Use this for a `br` or
`condbr` between `cfg` blocks, or to change the destination of a `break` or `continue`. An
owner-directed terminator such as `yield` has no explicit edges to redirect.

The edit checks that the edge exists, lies inside the operation that owns the target
(except for the function exit), and supplies one argument per slot. [`verify`](@ref)
checks whether the edge kind allows the destination, the arguments are visible and the
result satisfies the requested profile.

The terminator keeps its ID and kind. Its operand positions (`Use` handles) expire.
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


## Types and attributes

"""
    settype!(ir, v, T)

Set the stored type of `v` to `T`. The layer drops incompatible facts, such as a Julia
lattice element outside the new type, and keeps compatible ones. If the definition also
changed what `v` computes, call [`redefined!`](@ref) too.
"""
function settype!(ir::IR, v::Value, @nospecialize(T))
    isalive(ir, v) || edit_error("$v does not exist or was erased")
    ir.val_type[v.id] = T
    drop_facts!(ir.ext, ir, v, true)
    edited!(ir)
    return v
end

"""
    redefined!(ir, v) -> v

Discard facts that depend on the old definition of `v` while keeping its ID, type and
uses. For example, changing a loop's bounds or step can redefine its induction variable.
Changing incoming transfers can redefine a block argument.

Julia drops the lattice element of `v` and any flags from its original phi. Queries then
use the stored type. Change that type separately with [`settype!`](@ref).

The users of `v` retain their facts. Keep those facts true, for example by reconstructing
the original induction value for the loop body. Use [`replace!`](@ref) for any operation
whose result or effects change. Replacing an operation already clears facts about it and
its results.
"""
function redefined!(ir::IR, v::Value)
    isalive(ir, v) || edit_error("$v does not exist or was erased")
    drop_facts!(ir.ext, ir, v, false)
    edited!(ir)
    return v
end

"""
    setlayer!(ir, ext) -> ir

Install `ext` as the layer of `ir`. When converting to a new type system, call this once
before conversion in the same [`batch!`](@ref). Supply the consumer's verification rules
through `layer_problems`.

An imported IR retains its Julia data and marks it as converted. Queries and fact
maintenance still work, but `verify` now applies the consumer's type rules. Operations
that require Julia semantics, including `IRCode(ir)` and `expand_loops!`, reject converted
IR. For other IRs, `ext` replaces the layer data.
"""
function setlayer!(ir::IR, @nospecialize(ext))
    ir.ext = install_layer(ir.ext, ext)
    edited!(ir)
    return ir
end

# Layers that retain their data can specialize this to record the conversion.
install_layer(@nospecialize(old), @nospecialize(new)) = new

"""
    setattributes!(ir, op; attributes...)

Update the named attributes of `op`, preserving the others.
"""
function setattributes!(ir::IR, op::Op; kwargs...)
    checkop(ir, op)
    attrs = merge(ir.op_attrs[op.id], NamedTuple(kwargs))
    check_attributes(kindinfo(ir.op_kind[op.id]), attrs)
    ir.op_attrs[op.id] = attrs
    edited!(ir)
    return op
end


## Internal edits for lifting
#
# A lift builds structured operations beside the `cfg`, then moves over the operations,
# values and exits it keeps. These helpers maintain storage and the use index. Signature
# edits can temporarily leave incoming transfers unchanged. The caller repairs them before
# the batch ends.
#
# This lets the multiplexer reuse block arguments, normalization update each latch edge
# once, and the single-exit lift build both arms of an `if` before assigning the results
# they yield.

# Swap the values bound by corresponding slots of `a` and `b`. Both signatures keep their
# length, so incoming transfers still fit. A lift uses this to preserve existing IDs and
# layer facts when assigning values to new slots.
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

# Append a slot of type `T` to an entry or completion and return its new value. The caller
# supplies incoming operands later.
function add_slot!(ir::IR, t::Target, @nospecialize(T))
    isentry(t) && return add_region_arg!(ir, Region(t.id), T)
    v = new_value!(ir, T, t.id, ir.op_nres[t.id] + 1)
    append_slots!(ir, t, (v,))
    return v
end

# Bind `vals` to new slots at the end of the signature of `t`.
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

# Move the values bound by slots `ks` of `from` to new slots at the end of `to`, in order,
# preserving their IDs. Keep all other slots of `from`. The caller must redirect or
# discard the old transfers.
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

# Append `o` to the operands of `op` before its edge arguments.
function push_operand!(ir::IR, op::Op, o::Operand)
    words = collect(all_words(ir, op))
    insert!(words, ir.op_nown[op.id] + 1, o)
    set_words!(ir, op, words, edge_lens(ir, op))
end

# Remove slots and their incoming operands as in `erase!(ir, ops; inputs)`. The caller has
# already established that no other uses remain.
remove_slots!(ir::IR, slots) = apply_removal!(ir, plan_removal(ir, slots, NO_OPS))
const NO_OPS = Set{Op}()

# A new block at the end of the blocks of `cfg`, with arguments of these types.
function add_block!(ir::IR, cfg::Op, types = ())
    r = new_region!(ir, cfg)
    push!(ir.region_lists[ir.op_regions[cfg.id]], r)
    foreach(T -> add_region_arg!(ir, r, T), types)
    return r
end

# Redirect `e` to a target of matching arity. A lift may do this before moving the edge
# inside the new owner.
function retarget!(ir::IR, e::Edge, t::Target)
    check_target(ir, t)
    length(edge_slots(ir, e)) == nslots(ir, t) ||
        error("$(e.op) carries $(length(edge_slots(ir, e))) values to $t")
    ir.edge_target[edge_row(ir, e)] = t
end

# Move operations in order from `first` up to but excluding `stop` to builder `b`. Use
# `nothing` to include the final terminator. A terminator can move only to the end of an
# unterminated region. A lift may temporarily separate an edge from its target.
function move_ops!(ir::IR, first::Union{Op, Nothing}, stop::Union{Op, Nothing}, b::Builder)
    last = stop === nothing ? Int32(0) : stop.id
    (first === nothing || first.id == last) && return
    src = ir.op_parent[first.id]
    stop === nothing || ir.op_parent[stop.id] == src && order(ir, first) < order(ir, stop) ||
        error("$stop does not follow $first in its region")
    inrun(id) = in_run(ir, first.id, last, id)
    # Only a run that reaches the end of the region can include its terminator.
    k = ir.op_kind[stop === nothing ? ir.reg_last[src.id] : first.id]
    # Check that the builder is neither inside the run nor anchored to one of its
    # operations. Only anchors in the source region can be part of the run.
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

# Test membership in the half-open run from `first` to `last` (0 means the end).
function in_run(ir::IR, first::Int32, last::Int32, id::Int32)
    while first != last
        first == id && return true
        first = ir.op_next[first]
    end
    return false
end

# Move the operations of region `r` before its terminator to `b`.
move_ops!(ir::IR, r::Region, b::Builder) = move_ops!(ir, first_op(ir, r), terminator(ir, r), b)

# Substitute values in one sweep over all live operations or the subtree rooted at `r`.
# Follow chains such as `a => b, b => c` and maintain an existing use index. Lifting, loop
# expansion and promotion preserve the values read by users, so their layer facts remain
# valid.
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
