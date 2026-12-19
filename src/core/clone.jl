# Copy operations with their regions, within one IR or into another, as MLIR's
# `Operation::clone` and `Region::cloneInto` do.
#
# Check every reference before writing. A reference to a definition inside the
# copy goes to its counterpart, a substitution in `map` replaces an outside
# value, and other references stay as they are within one IR. Between IRs, an
# unmapped outside reference is an error, except `function_exit`.
#
# Create the regions of an operation with the operation itself, so every edge
# target inside the copy exists when its terminator is copied. A use can precede
# its definition in a `cfg` and a `phic` names upsilons that follow it. Copy
# those operands as placeholders and fill them in once all operations exist.

mutable struct Cloner
    src::IR
    dst::IR
    map::Dict{Value}                    # substitutions in, copied values out
    ops::OpMap{Op}
    regions::IdMap{Region, Region}
    inside::BitSet                      # IDs of copied source operations
    defs::BitSet                        # IDs of values the copy defines
    fixups::Vector{Tuple{Op, Int, Operand}}
end

"""
    clone!(b, src, op::Op; map=Dict{Value, Any}()) -> OpMap{Op}
    clone!(b, src, r::Region; map=Dict{Value, Any}()) -> OpMap{Op}

Copy operation `op` of `src`, including its regions, to the position of builder `b`,
or copy all operations of region `r` including its terminator. The second form fills an
unterminated region, so `b` must insert at its end. `src` can be `b.ir` or another IR.
Return a table from each copied operation, nested ones included, to its copy. Each copy
keeps its kind, attributes and flags.

Every value the copy defines gets a fresh counterpart, which `map`, a `Dict` keyed by
`Value`, records as `v => copy`. Before the call, `map` can substitute an operand (a `Value`, `Literal` or
`GlobalRef`) for a value defined outside the copy, such as an argument of `r`. Other
outside references stay as they are when copying within one IR. Copying into another IR
requires a substitution for each outside value, and refuses edges, `break`s and tokens
that leave the copy. A `return` returns from the destination function. A `yield` or
other owner-directed terminator copied with `r` follows its new owner.

The destination must not lie inside the copy. Copying between IRs requires layers that
accept it (see [`check_clone`](@ref)). The Julia layer requires its semantics in both
IRs and that `src`'s world range contains the destination's. It refuses to move code
that refers to its function's static parameters or follows its caller's bounds checking
into another IR, and copies inference facts to the new definitions. A substitution must
preserve what the copied code assumes about the value it replaces. In Julia IR, it is a
`Value` or a `Literal` that requires no evaluation, with a lattice element at least as
precise. Copies keep their source locations within one IR and take the builder's
location in another.

Each failed check throws an `ArgumentError` before anything is written. Verify the IR
once it is complete.
"""
function clone!(b::Builder, src::IR, op::Op; map::Dict{Value} = Dict{Value, Any}())
    checkop(src, op)
    src.op_parent[op.id] == NO_REGION && throw(ArgumentError("$op is not in a region"))
    cl = Cloner(b, src, map, (op,))
    clone_op!(cl, b, op)
    return finish!(cl)
end
function clone!(b::Builder, src::IR, r::Region; map::Dict{Value} = Dict{Value, Any}())
    isalive(src, r) || throw(ArgumentError("$r does not exist"))
    dr, _, next = resolve(b.ir, b.pos)
    t = last_op(b.ir, dr)
    next == 0 && (t === nothing || !isterminator(b.ir.op_kind[t.id])) ||
        throw(ArgumentError("cloning a region fills an unterminated region at its end"))
    body = collect(ops(src, r))
    cl = Cloner(b, src, map, body)
    for op in body
        clone_op!(cl, b, op)
    end
    return finish!(cl)
end

# Collect the copied operations and check every reference and the destination.
function Cloner(b::Builder, src::IR, map::Dict{Value}, roots)
    dst = b.ir
    cl = Cloner(src, dst, map, OpMap{Op}(NO_OP), IdMap{Region, Region}(NO_REGION), BitSet(),
                BitSet(), Tuple{Op, Int, Operand}[])
    stack = collect(Op, roots)
    while !isempty(stack)
        op = pop!(stack)
        push!(cl.inside, op.id)
        for v in results(src, op)
            push!(cl.defs, v.id)
        end
        for r in regions(src, op)
            foreach(a -> push!(cl.defs, a.id), arguments(src, r))
            append!(stack, ops(src, r))
        end
    end
    same = src === dst
    dr, _, _ = resolve(dst, b.pos)
    if same
        for id in cl.inside, r in regions(src, Op(id))
            encloses(src, r, dr) &&
                throw(ArgumentError("cannot clone $(Op(id)) into one of its own regions"))
        end
    end
    Value <: valtype(map) ||
        throw(ArgumentError("`map` must be able to hold the copied values, as a Dict{Value, Any} can"))
    for (v, x) in map
        v.id in cl.defs &&
            throw(ArgumentError("$v is defined by the copy and cannot be substituted"))
        x isa Union{Value, Literal, GlobalRef} ||
            throw(ArgumentError("cannot substitute $(repr(x)) for $v"))
        x isa Value && !isalive(dst, x) && throw(ArgumentError("substitute $x for $v does not exist"))
        x isa Literal && embeds_ir(x.value) &&
            throw(ArgumentError("substitute for $v: a literal cannot hold an IR handle"))
    end
    for id in cl.inside
        op = Op(id)
        for o in all_words(src, op)
            if isvalue(o)
                v = value(o)
                v.id in cl.defs || haskey(map, v) || same ||
                    throw(ArgumentError("$op uses $v, which is defined outside the copy; " *
                                        "substitute it in `map`"))
            elseif istoken(o)
                same || token(o).id in cl.inside ||
                    throw(ArgumentError("$op names $(token(o)), which is outside the copy"))
            end
        end
        same && continue
        row = src.op_edges[id]
        for k in 1:src.op_nedges[id]
            t = src.edge_target[row + k]
            internal = isexit(t) || isentry(t) && src.reg_owner[t.id].id in cl.inside ||
                       iscompletion(t) && t.id in cl.inside
            internal || throw(ArgumentError("$op leaves the copy through $t"))
        end
    end
    check_clone(dst.ext, src.ext, dst, src, (Op(id) for id in cl.inside), map)
    return cl
end

"""
    check_clone(dst_layer, src_layer, dst, src, ops, map)

Throw an `ArgumentError` if [`clone!`](@ref) must not copy the operations `ops` of IR
`src` into IR `dst` with the substitutions in `map`. `clone!` calls it for copies within
one IR and between IRs, with the layers that [`setlayer!`](@ref) installed (`nothing`
without one), once it has checked every reference and before it writes anything. `ops`
iterates every copied operation, nested ones included, in no particular order, and can
be iterated more than once. `map` is the caller's `map` before `clone!` records any
copied value, so it holds only substitutions, possibly some the copy does not use. Treat
all arguments as read-only and return `nothing` to accept the copy.

By default, copies within one IR are accepted and copies between IRs only if neither
has a layer. The copies keep the kinds, types, attributes and flags of the originals,
so a layer's rules usually only constrain the substitutions. A layer can also accept
every copy between its IRs and leave it to the caller to substitute values that keep
its rules:

```julia
RegionIR.check_clone(::MyTypes, ::MyTypes, dst, src, ops, map) = nothing
```

`setlayer!` on an IR imported from Julia keeps the Julia layer, whose method applies
instead and refuses copies between IRs if either was converted.
"""
function check_clone(@nospecialize(dst_layer), @nospecialize(src_layer), dst, src, ops, map)
    dst === src || dst_layer === nothing && src_layer === nothing ||
        throw(ArgumentError("cannot clone between IRs with layers " *
                            "$(typeof(src_layer)) and $(typeof(dst_layer))"))
    return nothing
end

"""
    copy_facts!(dst_ext, src_ext, cl::Cloner)

Copy the layer's facts about each copied operation (`cl.ops`) and each value the copy
defined (`cl.defs`, mapped by `cl.map`) to their copies. The core stores no such facts.
"""
copy_facts!(@nospecialize(dext), @nospecialize(sext), cl) = nothing

# Encode the copy of a source operand. Return whether it awaits a definition or an
# operation that is not copied yet.
function clone_word(cl::Cloner, o::Operand)
    if isvalue(o)
        v = value(o)
        x = get(cl.map, v, nothing)
        x === nothing || return encode!(cl.dst, x), false
        v.id in cl.defs && return ABSENT_OPERAND, true
        return o, false
    elseif istoken(o)
        id = payload(o)
        id in cl.inside || return o, false
        c = cl.ops[Op(id)]
        return c == NO_OP ? (Operand(TAG_TOKEN, 0), true) : (Operand(TAG_TOKEN, c.id), false)
    end
    cl.src === cl.dst && return o, false
    isliteral(o) && return intern_literal!(cl.dst, literal(cl.src, o)), false
    isbinding(o) && return intern_binding!(cl.dst, globalref(cl.src, o)), false
    return o, false
end

function clone_target(cl::Cloner, t::Target)
    if isentry(t) && cl.src.reg_owner[t.id].id in cl.inside
        return entry(cl.regions[Region(t.id)])
    elseif iscompletion(t) && t.id in cl.inside
        return completion(cl.ops[Op(t.id)])
    end
    return t
end

# Copy `op` at `b` and then the contents of its regions, without recursion.
function clone_op!(cl::Cloner, b::Builder, op::Op)
    work = Tuple{Builder, Op}[(b, op)]
    while !isempty(work)
        b, op = pop!(work)
        new = clone_one!(cl, b, op)
        for (r, d) in zip(regions(cl.src, op), regions(cl.dst, new))
            inner = Builder(cl.dst, at_end(d); loc = b.loc)
            # Operations in a region follow each other in order.
            for o in Iterators.reverse(collect(ops(cl.src, r)))
                push!(work, (inner, o))
            end
        end
    end
    return cl.ops[op]
end

function clone_one!(cl::Cloner, b::Builder, op::Op)
    src, dst = cl.src, cl.dst
    id = op.id
    ws = all_words(src, op)
    words = Any[]
    pending = Tuple{Int, Operand}[]
    for (i, o) in enumerate(ws)
        w, fwd = clone_word(cl, o)
        fwd && push!(pending, (i, o))
        push!(words, w)
    end
    nown = Int(src.op_nown[id])
    edges = EdgeSpec[]
    row = src.op_edges[id]
    for k in 1:src.op_nedges[id]
        off, len = src.edge_off[row + k], src.edge_len[row + k]
        push!(edges, (clone_target(cl, src.edge_target[row + k]), words[off+1:off+len]))
    end
    rs = regions(src, op)
    region_args = isempty(rs) ? NO_REGION_ARGS :
        Vector{Any}[Any[src.val_type[a.id] for a in arguments(src, r)] for r in rs]
    loc = src === dst ? src.op_loc[id] : b.loc
    new = emit!(b, src.op_kind[id], words[1:nown],
                Any[src.val_type[v.id] for v in results(src, op)];
                edges, attributes = src.op_attrs[id], regions = length(rs), region_args,
                loc, flags = src.op_flags[id])
    cl.ops[op] = new
    for (i, o) in pending
        push!(cl.fixups, (new, i, o))
    end
    for (v, w) in zip(results(src, op), results(dst, new))
        cl.map[v] = w
    end
    for (r, d) in zip(rs, regions(dst, new))
        cl.regions[r] = d
        for (a, c) in zip(arguments(src, r), arguments(dst, d))
            cl.map[a] = c
        end
    end
    return new
end

# Fill in forward references and copy the layer's facts.
function finish!(cl::Cloner)
    for (op, i, o) in cl.fixups
        w = isvalue(o) ? encode!(cl.dst, cl.map[value(o)]) :
                         Operand(TAG_TOKEN, cl.ops[Op(payload(o))].id)
        write_word!(cl.dst, Use(op, i), w)
    end
    copy_facts!(cl.dst.ext, cl.src.ext, cl)
    return cl.ops
end
