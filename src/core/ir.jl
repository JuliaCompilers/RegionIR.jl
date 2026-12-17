# Store operations, values and regions in columns indexed by their IDs. Operations in a
# region form a doubly linked list. The IR also owns shared pools for operands, results,
# region lists, literals and bindings.

"""The core treats the three components of a source location as opaque."""
const Loc = NTuple{3, Int32}
const NO_LOC = (Int32(0), Int32(0), Int32(0))

# Index operand positions by the values they use (see useindex.jl).
mutable struct UseIndex
    # per operand word (pool index)
    next::Vector{Int32}
    prev::Vector{Int32}
    owner::Vector{Int32}            # the operation whose word this is, 0 if not indexed
    # per value
    head::Vector{Int32}
    count::Vector{Int32}
    # per operation named by a token
    tokens::Dict{Int32, Vector{Int32}}
end

UseIndex() = UseIndex(Int32[], Int32[], Int32[], Int32[], Int32[], Dict{Int32, Vector{Int32}}())

"""
    DEBUG

A `Base.ScopedValue{Bool}` that controls verification after edits. Each new `IR` reads
this setting once at construction. The default is `false`. When enabled, each editing
primitive calls [`verify`](@ref) and throws a `VerifierError` if the resulting IR is
invalid. The edit remains in place for diagnosis. A [`batch!`](@ref) defers verification
until the outermost batch returns.

To enable checking for an IR created in a particular scope, use

    Base.ScopedValues.with(RegionIR.DEBUG => true) do
        ir = structurize(code)
        ...
    end
"""
const DEBUG = Base.ScopedValues.ScopedValue(false)

mutable struct IR
    # operations
    op_kind::Vector{Kind}
    op_parent::Vector{Region}
    op_prev::Vector{Int32}
    op_next::Vector{Int32}
    op_order::Vector{Int32}         # position in the parent region, see `order`
    op_opnd::Vector{Int32}          # operand words start after this pool index
    op_nopnd::Vector{Int32}         # operand count including edge arguments
    op_nown::Vector{Int32}          # number of own operands
    op_edges::Vector{Int32}         # explicit edges start after this edge row
    op_nedges::Vector{Int32}
    op_res::Vector{Int32}           # results start after this result-pool index
    op_nres::Vector{Int32}
    op_regions::Vector{Int32}       # index into `region_lists`, 0 if none
    op_attrs::Vector{Any}
    op_flags::Vector{UInt32}
    op_loc::Vector{Loc}

    # explicit edges
    edge_target::Vector{Target}
    edge_off::Vector{Int32}         # arguments start after this index of the op's words
    edge_len::Vector{Int32}

    # values
    val_type::Vector{Any}
    val_def::Vector{Int32}          # positive operation ID or negated region ID
    val_index::Vector{Int32}

    # regions
    reg_owner::Vector{Op}
    reg_args::Vector{Vector{Value}}
    reg_first::Vector{Int32}
    reg_last::Vector{Int32}
    reg_dirty::Vector{Bool}         # order numbers of the region's operations are stale

    # pools
    operands::Vector{Operand}
    results::Vector{Value}
    region_lists::Vector{Vector{Region}}
    literals::Vector{Any}
    literal_ids::IdDict{Any, Int32}
    literal_mutable::BitSet         # literals that reach a mutable object that could hold
                                    # a handle, which `verify` checks again
    bindings::Vector{GlobalRef}
    binding_ids::Dict{GlobalRef, Int32}

    # data of the layer that built this IR (the Julia layer keeps its tables here)
    ext::Any

    # the use index, built on the first query (see useindex.jl)
    useindex::Union{Nothing, UseIndex}
    # Per-IR debug setting and nesting depth of `batch!`.
    debug::Bool
    depth::Int
end

"""
    IR(argtypes)

Create an empty IR with one root argument for each type in the vector or tuple
`argtypes`. Use a
[`Builder`](@ref) to fill the root region and add its terminator. The IR starts without a
layer. Install one with [`setlayer!`](@ref). The Julia layer stores its data in
[`JuliaInfo`](@ref).

Only one task may use an IR at a time, even for queries. For example, [`uses`](@ref) can
build the use index, and [`known_constant`](@ref) and [`callee`](@ref) cache binding
facts. Serialize access if several tasks share an IR.
"""
function IR(argtypes::Union{Tuple, AbstractVector} = Any[]; ext = nothing)
    ir = IR(Kind[], Region[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[],
            Int32[], Int32[], Int32[], Int32[], Int32[], Any[], UInt32[], Loc[],
            Target[], Int32[], Int32[],
            Any[], Int32[], Int32[],
            Op[], Vector{Value}[], Int32[], Int32[], Bool[],
            Operand[], Value[], Vector{Region}[], Any[], IdDict{Any, Int32}(), BitSet(),
            GlobalRef[], Dict{GlobalRef, Int32}(),
            ext, nothing, DEBUG[], 0)
    root = new_region!(ir, NO_OP)
    @assert root == ROOT
    for T in argtypes
        add_region_arg!(ir, root, T)
    end
    return ir
end

nops(ir::IR) = length(ir.op_kind)
nvalues(ir::IR) = length(ir.val_type)
nregions(ir::IR) = length(ir.reg_owner)

"""
    isalive(ir, x::Union{Op, Value, Region}) -> Bool

Return whether `x` exists in `ir` and is still live. The IR never reuses IDs, so you can
check a handle saved before an edit.
"""
isalive(ir::IR, op::Op) = 1 <= op.id <= nops(ir) && @inbounds(ir.op_kind[op.id]) != NO_KIND
# Erased operations have kind `NO_KIND`. Erased values have definition 0.
isalive(ir::IR, v::Value) = 1 <= v.id <= nvalues(ir) && @inbounds(ir.val_def[v.id]) != 0
isalive(ir::IR, r::Region) =
    1 <= r.id <= nregions(ir) && (r == ROOT || isalive(ir, @inbounds ir.reg_owner[r.id]))


## Pools

function intern_literal!(ir::IR, @nospecialize(x))
    id = get(ir.literal_ids, x, Int32(0))
    if id == 0
        embeds, changeable = scan_payload(x)
        embeds && throw(ArgumentError("a literal cannot hold an IR handle: $(summary(x))"))
        push!(ir.literals, x)
        id = Int32(length(ir.literals))
        ir.literal_ids[x] = id
        changeable && push!(ir.literal_mutable, id)
    end
    return Operand(TAG_LITERAL, id)
end

function intern_binding!(ir::IR, g::GlobalRef)
    id = get(ir.binding_ids, g, Int32(0))
    if id == 0
        push!(ir.bindings, g)
        id = Int32(length(ir.bindings))
        ir.binding_ids[g] = id
    end
    return Operand(TAG_BINDING, id)
end

"""Encode a public operand (see `OperandSpec`)."""
encode!(ir::IR, v::Value) = Operand(v)
encode!(ir::IR, l::Literal) = intern_literal!(ir, l.value)
encode!(ir::IR, g::GlobalRef) = intern_binding!(ir, g)
encode!(ir::IR, ::Absent) = ABSENT_OPERAND
encode!(ir::IR, t::Token) = Operand(TAG_TOKEN, t.op.id)
encode!(ir::IR, o::Operand) = o
encode!(ir::IR, @nospecialize(x)) =
    throw(ArgumentError("not an operand: $(repr(x)); wrap data in `Literal`"))


## Creation (used by the builder and the editing primitives)

function new_region!(ir::IR, owner::Op)
    push!(ir.reg_owner, owner)
    push!(ir.reg_args, Value[])
    push!(ir.reg_first, 0)
    push!(ir.reg_last, 0)
    push!(ir.reg_dirty, false)
    return Region(Int32(length(ir.reg_owner)))
end

function new_value!(ir::IR, @nospecialize(T), def::Int32, index::Integer)
    push!(ir.val_type, T)
    push!(ir.val_def, def)
    push!(ir.val_index, Int32(index))
    return Value(Int32(length(ir.val_type)))
end

function add_region_arg!(ir::IR, r::Region, @nospecialize(T))
    args = ir.reg_args[r.id]
    v = new_value!(ir, T, -r.id, length(args) + 1)
    push!(args, v)
    return v
end

# Normalize builder and editor arguments to vectors with fixed element types. Otherwise
# each combination of operand types and arity requires a new specialization of operation
# creation. The builtins `nfields` and `getfield` let us traverse tuples without
# specializing on them.

"""An explicit edge pairs a target with its arguments."""
const EdgeSpec = Tuple{Target, Vector{Any}}

# Share these empty vectors across operations. Never mutate them.
const NO_ANYS = Any[]
const NO_EDGES = EdgeSpec[]
const NO_REGION_ARGS = Vector{Any}[]

"""Collect `xs` into a `Vector{Any}`. The result may be shared or alias `xs`. Never mutate
it."""
Base.@nospecializeinfer function anyvec(@nospecialize(xs))
    xs isa Vector{Any} && return xs
    xs === () && return NO_ANYS
    v = Any[]
    if xs isa Tuple
        for i in 1:nfields(xs)
            push!(v, getfield(xs, i))
        end
    else
        for x in xs
            push!(v, x)
        end
    end
    return v
end

"""Convert each target and argument pair (tuple, `Pair` or two-element vector) to an
`EdgeSpec`."""
Base.@nospecializeinfer function edgevec(k::Kind, @nospecialize(edges))
    edges isa Vector{EdgeSpec} && return edges
    edges === () && return NO_EDGES
    out = EdgeSpec[]
    for e in anyvec(edges)
        if e isa Tuple && nfields(e) == 2
            t, args = getfield(e, 1), getfield(e, 2)
        elseif e isa Pair
            t, args = getfield(e, :first), getfield(e, :second)
        elseif e isa AbstractVector && length(e) == 2
            t, args = e
        else
            t = args = nothing
        end
        t isa Target ||
            throw(ArgumentError("$k: an edge must pair a Target with its arguments"))
        push!(out, (t, anyvec(args)))
    end
    return out
end

"""Flags as given (an integer), or `nothing` for none."""
function flagword(@nospecialize(flags))
    flags === nothing && return nothing
    flags isa UInt32 && return flags
    flags isa Int && return UInt32(flags)
    throw(ArgumentError(lazy"flags must be a UInt32 or an Int, not $flags::$(typeof(flags))"))
end

"""Attributes as given, which must be a `NamedTuple`."""
attrtuple(k::Kind, @nospecialize(attributes)) = attributes isa NamedTuple ? attributes :
    throw(ArgumentError("$k: attributes must be a NamedTuple"))

"""The argument types of each region, as vectors."""
Base.@nospecializeinfer regionargvec(@nospecialize(region_args)) =
    region_args === () ? NO_REGION_ARGS :
                         Vector{Any}[anyvec(Ts) for Ts in anyvec(region_args)]

at_loc(loc::Loc) = loc == NO_LOC ? "" : LazyString(" at ", loc)

# Check the schema and encode all operands, edge rows and flags before writing the
# operation. Failed edits can intern literals but leave the program unchanged.
Base.@nospecializeinfer function encode_op(
        ir::IR, k::Kind, operands::Vector{Any}, edges::Vector{EdgeSpec}, nres::Int,
        @nospecialize(attributes::NamedTuple), regions::Int, loc::Loc,
        flags::Union{Nothing, UInt32})
    ki = kindinfo(k)
    try
        check_schema(ki, length(operands), length(edges), nres, regions, attributes)
    catch err
        err isa ArgumentError && loc != NO_LOC || rethrow()
        throw(ArgumentError(lazy"$(err.msg) (at $loc)"))
    end
    flg = something(flags, UInt32(0))
    words = Operand[]
    for (i, x) in enumerate(operands)
        o = try
            encode!(ir, x)::Operand
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError(lazy"$k, operand $i$(at_loc(loc)): $(err.msg)"))
        end
        check_role(ki, i, o)
        push!(words, o)
    end
    nown = length(words)
    edge_rows = Tuple{Target, Int32, Int32}[]
    for (t, args) in edges
        push!(edge_rows, (t, Int32(length(words)), Int32(length(args))))
        for x in args
            o = try
                encode!(ir, x)::Operand
            catch err
                err isa ArgumentError || rethrow()
                throw(ArgumentError(lazy"$k, edge argument$(at_loc(loc)): $(err.msg)"))
            end
            istoken(o) && throw(ArgumentError("$k: an edge argument cannot be a token"))
            push!(words, o)
        end
    end
    return words, nown, edge_rows, flg
end

"""
    new_op!(ir, kind, operands, edges, types, attributes, regions, loc, flags) -> Op

Create an unlinked operation. Supply its own operands in `operands`, explicit targets and
arguments in `edges`, one type per result in `types`, a region count in `regions` and
Julia statement flags or `nothing` in `flags`. This checks the schema and leaves context
checks to the verifier.
"""
Base.@nospecializeinfer function new_op!(
        ir::IR, k::Kind, operands::Vector{Any}, edges::Vector{EdgeSpec}, types::Vector{Any},
        @nospecialize(attributes::NamedTuple), regions::Int, loc::Loc,
        flags::Union{Nothing, UInt32})
    words, nown, edge_rows, flg = encode_op(ir, k, operands, edges, length(types),
                                            attributes, regions, loc, flags)
    id = Int32(nops(ir) + 1)
    push!(ir.op_kind, k)
    push!(ir.op_parent, NO_REGION)
    push!(ir.op_prev, 0)
    push!(ir.op_next, 0)
    push!(ir.op_order, 0)
    push!(ir.op_opnd, Int32(length(ir.operands)))
    append!(ir.operands, words)
    push!(ir.op_nopnd, Int32(length(words)))
    push!(ir.op_nown, Int32(nown))
    push!(ir.op_edges, Int32(length(ir.edge_target)))
    for (t, off, len) in edge_rows
        push!(ir.edge_target, t)
        push!(ir.edge_off, off)
        push!(ir.edge_len, len)
    end
    push!(ir.op_nedges, Int32(length(edge_rows)))

    push!(ir.op_res, Int32(length(ir.results)))
    for (i, T) in enumerate(types)
        push!(ir.results, new_value!(ir, T, id, i))
    end
    push!(ir.op_nres, Int32(length(types)))

    if regions > 0
        rs = Region[new_region!(ir, Op(id)) for _ in 1:regions]
        push!(ir.region_lists, rs)
        push!(ir.op_regions, Int32(length(ir.region_lists)))
    else
        push!(ir.op_regions, 0)
    end
    push!(ir.op_attrs, attributes)
    push!(ir.op_flags, flg)
    push!(ir.op_loc, loc)
    return Op(id)
end

function check_schema(ki::KindInfo, nopnd, nedges, nres, nreg, attributes)
    k = ki.kind
    roles = ki.operands
    if !isempty(roles) && roles[end].variadic
        nopnd >= length(roles) - 1 ||
            throw(ArgumentError("$k: expected at least $(length(roles) - 1) operands, got $nopnd"))
    else
        nopnd == length(roles) ||
            throw(ArgumentError("$k: expected $(length(roles)) operands, got $nopnd"))
    end
    if ki.terminator == EXPLICIT
        ki.min_edges <= nedges <= length(ki.edges) ||
            throw(ArgumentError("$k: expected $(ki.min_edges == length(ki.edges) ? "" :
                                 "$(ki.min_edges) to ")$(length(ki.edges)) edges, got $nedges"))
    else
        nedges == 0 || throw(ArgumentError("$k: only explicit terminators have edges"))
    end
    ki.terminator == OWNER_DIRECTED && ki.forwarded > nopnd + 1 &&
        throw(ArgumentError("$k: forwards from operand $(ki.forwarded), but has $nopnd"))
    ki.nresults < 0 || nres == ki.nresults ||
        throw(ArgumentError("$k: expected $(ki.nresults) results, got $nres"))
    ki.nregions < 0 || ki.min_regions <= nreg <= ki.nregions ||
        throw(ArgumentError("$k: expected $(ki.min_regions == ki.nregions ? "" :
                             "$(ki.min_regions) to ")$(ki.nregions) regions, got $nreg"))
    check_attributes(ki, attributes)
end

# Format errors lazily. Otherwise every edit that creates an operation depends on the
# current printing methods and may need recompilation when a package adds one.
function check_attributes(ki::KindInfo, @nospecialize(attributes))
    k = ki.kind
    attributes isa NamedTuple ||
        throw(ArgumentError(lazy"$k: attributes must be a NamedTuple"))
    complete = nfields(attributes) == length(ki.attributes)
    for (n, _) in ki.attributes
        complete &= isdefined(attributes, n)
    end
    complete || throw(ArgumentError(
        lazy"$k: expected attributes $(map(first, ki.attributes)), got $(keys(attributes))"))
    for (n, T) in ki.attributes
        a = getfield(attributes, n)
        a isa T || throw(ArgumentError(lazy"$k: attribute `$n` must be a $T, got $a::$(typeof(a))"))
        embeds_ir(a) && throw(ArgumentError(lazy"$k: attribute `$n` embeds an IR handle; use an operand"))
    end
end

function role_of(ki::KindInfo, i::Integer)
    roles = ki.operands
    return i <= length(roles) ? roles[i] : roles[end]
end

function check_role(ki::KindInfo, i::Integer, o::Operand)
    r = role_of(ki, i)
    if r.token
        istoken(o) || throw(ArgumentError("$(ki.kind): operand `$(r.name)` must be a token"))
    else
        istoken(o) && throw(ArgumentError("$(ki.kind): operand `$(r.name)` cannot be a token"))
    end
end


## Operation order within a region

"""
    Position

An insertion point for an operation. See [`before`](@ref), [`after`](@ref),
[`at_start`](@ref) and [`at_end`](@ref).
"""
struct Position
    tag::UInt8
    id::Int32
end
const POS_BEFORE = 0x01
const POS_AFTER = 0x02
const POS_START = 0x03
const POS_END = 0x04

"""
    before(op) -> Position

Just before `op`.
"""
before(op::Op) = Position(POS_BEFORE, op.id)
"""
    after(op) -> Position

Just after `op`.
"""
after(op::Op) = Position(POS_AFTER, op.id)
"""
    at_start(r) -> Position

At the start of region `r`.
"""
at_start(r::Region) = Position(POS_START, r.id)
"""
    at_end(r) -> Position

At the very end of region `r`, where its terminator goes.
"""
at_end(r::Region) = Position(POS_END, r.id)

"""Return the region and the two operations on either side of `pos`, using 0 at either end."""
function resolve(ir::IR, pos::Position)
    if pos.tag == POS_BEFORE
        op = Op(pos.id)
        isalive(ir, op) && ir.op_parent[op.id] != NO_REGION ||
            throw(ArgumentError("$op is not in a region"))
        return ir.op_parent[op.id], ir.op_prev[op.id], op.id
    elseif pos.tag == POS_AFTER
        op = Op(pos.id)
        isalive(ir, op) && ir.op_parent[op.id] != NO_REGION ||
            throw(ArgumentError("$op is not in a region"))
        return ir.op_parent[op.id], op.id, ir.op_next[op.id]
    end
    r = Region(pos.id)
    isalive(ir, r) || throw(ArgumentError("$r does not exist"))
    pos.tag == POS_START && return r, Int32(0), ir.reg_first[r.id]
    return r, ir.reg_last[r.id], Int32(0)
end

function link!(ir::IR, op::Op, pos::Position)
    r, prev, next = resolve(ir, pos)
    ir.op_parent[op.id] = r
    ir.op_prev[op.id] = prev
    ir.op_next[op.id] = next
    prev == 0 ? (ir.reg_first[r.id] = op.id) : (ir.op_next[prev] = op.id)
    next == 0 ? (ir.reg_last[r.id] = op.id) : (ir.op_prev[next] = op.id)
    if next == 0 && !ir.reg_dirty[r.id]
        # appending keeps the numbering valid
        ir.op_order[op.id] = prev == 0 ? Int32(1) : ir.op_order[prev] + Int32(1)
    else
        ir.reg_dirty[r.id] = true
    end
    return op
end

function unlink!(ir::IR, op::Op)
    r = ir.op_parent[op.id]
    prev, next = ir.op_prev[op.id], ir.op_next[op.id]
    prev == 0 ? (ir.reg_first[r.id] = next) : (ir.op_next[prev] = next)
    next == 0 ? (ir.reg_last[r.id] = prev) : (ir.op_prev[next] = prev)
    ir.op_parent[op.id] = NO_REGION
    ir.op_prev[op.id] = 0
    ir.op_next[op.id] = 0
    # removing an operation keeps the remaining numbers increasing
    return op
end

"""
    order(ir, op) -> Int32

Return the order number of `op` within its region. An insertion out of order defers
renumbering that region until the next query. Compare numbers only within a region.
"""
function order(ir::IR, op::Op)
    r = ir.op_parent[op.id]
    if ir.reg_dirty[r.id]
        n = Int32(0)
        cur = ir.reg_first[r.id]
        while cur != 0
            n += Int32(1)
            ir.op_order[cur] = n
            cur = ir.op_next[cur]
        end
        ir.reg_dirty[r.id] = false
    end
    return ir.op_order[op.id]
end

# After a lift, repack the operand and result pools in ID order, keeping only live
# operations (including unlinked ones). IDs and side tables stay valid. Operand and result
# views expire. Rebuild the use index if present because it stores operand positions.
function compact!(ir::IR)
    nw = nr = 0
    for id in 1:nops(ir)
        ir.op_kind[id] == NO_KIND && continue
        nw += ir.op_nopnd[id]
        nr += ir.op_nres[id]
    end
    words = Vector{Operand}(undef, nw)
    res = Vector{Value}(undef, nr)
    pw = pr = Int32(0)
    for id in 1:nops(ir)
        if ir.op_kind[id] == NO_KIND
            ir.op_nopnd[id] = ir.op_nown[id] = ir.op_nres[id] = 0
        else
            copyto!(words, pw + 1, ir.operands, ir.op_opnd[id] + 1, ir.op_nopnd[id])
            copyto!(res, pr + 1, ir.results, ir.op_res[id] + 1, ir.op_nres[id])
        end
        ir.op_opnd[id], ir.op_res[id] = pw, pr
        pw += ir.op_nopnd[id]
        pr += ir.op_nres[id]
    end
    ir.operands, ir.results = words, res
    if ir.useindex !== nothing
        ir.useindex = nothing
        useindex!(ir)
    end
    return ir
end
