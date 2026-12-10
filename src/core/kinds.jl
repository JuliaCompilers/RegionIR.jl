# The kind registry. A kind is a namespaced integer (`core.if`, `test.add`); registering
# it supplies one description, `KindInfo`, from which traversal, substitution, the use
# index, the verifier and the generic printer are derived. Per-kind data lives in tables
# indexed by kind, so registering a dialect adds rows and invalidates no compiled code.
#
# A kind's number is a hash of its qualified name, the same in every session whatever the
# order in which dialects register, so `k"dialect.name"` is a compile-time constant for
# any dialect, also in a precompiled package. A kind means something (compares, has a
# description) only once its dialect is registered: two names whose numbers collide are
# refused when both register, but a number alone cannot tell which name it was spelled
# from. A dialect from another package registers from its `__init__` (what a package
# registers while it is precompiled is not kept).

struct Kind
    id::UInt32
end
const NO_KIND = Kind(0)

# FNV-1a (32 bits) of "dialect.name"; 0 is the erased operation's.
function kind_id(dialect::Symbol, name::Symbol)
    h = 0x811c9dc5
    for s in (dialect, :., name), c in codeunits(String(s))
        h = (h ⊻ c) * 0x01000193
    end
    return h == 0 ? 0x00000001 : h
end

"""
    OperandRole(name; variadic=false, token=false)

One entry of a kind's operand list. A variadic role takes any number of operands and must
come last. A token role holds `Token`s, not values.
"""
struct OperandRole
    name::Symbol
    variadic::Bool
    token::Bool
end
OperandRole(name::Symbol; variadic::Bool=false, token::Bool=false) =
    OperandRole(name, variadic, token)

# What an explicit edge of a terminator may target. Only `core` may register the classes
# that leave a region (`EDGE_REENTRY`, `EDGE_COMPLETION`, `EDGE_EXIT`): exits are sealed,
# so whether a region can be left early is answered by scanning for core kinds.
@enum EdgeClass::UInt8 begin
    EDGE_BLOCK          # the entry of a sibling block of the enclosing `cfg`
    EDGE_REENTRY        # the entry of an enclosing loop's body (`continue`)
    EDGE_COMPLETION     # the completion of an enclosing operation (`break`)
    EDGE_EXIT           # the function exit (`return`)
end

"""
    RegionOwner(; entry_successors, region_successors, entry_operands, produced, reentry,
                grow_entry)

The region-owner interface: the transfers into and between an operation's regions that no
terminator shows, which a dialect whose kinds own regions describes when it registers
them. Generic passes and the verifier derive everything from it ([`transfers`](@ref),
[`incoming`](@ref), [`edges`](@ref) of a `yield`); it is not what a pass calls. Each
function answers with a collection indexed from 1 that has a length (a tuple, a range, a
vector or a view), which is read and not kept: a tuple or a range allocates least. The
callbacks answer for every number of regions the kind allows (see `min_regions` in
[`register_kind!`](@ref)).

- `entry_successors(ir, op)`: the `Target`s control can go to when `op` is reached.
- `entry_operands(ir, op, target)`: the indices (`Int`s) of `op`'s operands forwarded
  when it transfers to `target`, in order, binding the slots of `target` that `op` does not
  produce itself.
- `region_successors(ir, op, r)`: the `Target`s control can go to when the owner-directed
  terminator (`yield`) of region `r` runs. Empty if `r` cannot yield. The terminator
  forwards the same operands to every successor.
- `produced(ir, op, target)`: the slots (`Int` indices into its signature) of `target` that `op`
  produces itself rather than receiving them by forwarding (a counted loop's induction
  variable).
- `reentry(ir, op)`: the `Region`s a `continue` may re-enter.
- `grow_entry(ir, op, target, operand)`: `op`'s own operands after adding `operand`,
  forwarded to `target` (after the others), for [`add_input!`](@ref); operands as
  [`operands`](@ref) gives them. An owner without it cannot
  have the signatures of its entry successors grown generically; its dialect supplies
  the edit instead. (Removing a slot removes the operand that feeds it.)
"""
struct RegionOwner
    entry_successors::Any
    entry_operands::Any
    region_successors::Any
    produced::Any
    reentry::Any
    grow_entry::Any
end
RegionOwner(; entry_successors,
            entry_operands = (ir, op, t) -> (),
            region_successors = (ir, op, r) -> (),
            produced = (ir, op, t) -> (),
            reentry = (ir, op) -> (),
            grow_entry = nothing) =
    RegionOwner(entry_successors, entry_operands, region_successors, produced, reentry,
                grow_entry)

@enum TerminatorClass::UInt8 begin
    NOT_TERMINATOR
    EXPLICIT        # stores its edges and their targets
    OWNER_DIRECTED  # hands its forwarded operands to its region's owner (`yield`)
end

struct KindInfo
    kind::Kind
    dialect::Symbol
    name::Symbol
    operands::Vector{OperandRole}
    nresults::Int                       # -1: any number, fixed at creation
    attributes::Vector{Pair{Symbol, Type}}
    nregions::Int                       # -1: any number, fixed at creation
    min_regions::Int                    # the regions after this many are optional
    region_names::Vector{Symbol}        # empty, or one name per region
    terminator::TerminatorClass
    edges::Vector{EdgeClass}            # EXPLICIT: the class of each edge
    min_edges::Int                      # EXPLICIT: trailing edges beyond this are optional
    forwarded::Int                      # OWNER_DIRECTED: first forwarded operand
    owner::Union{Nothing, RegionOwner}
    check::Any                          # nothing, or (ir, op) -> problems (`String`s)
    summary::Any                        # what running an operation does, or
                                        # (ir, op) -> that; see `register_kind!`
end

# The descriptions, by kind number: open addressing over a table that is never more than
# half full, so a lookup that hits its first slot costs one load and one comparison.
# Registration copies the table (doubling it when it would be more than half full) and
# publishes the copy, so lookups take no lock.
const NO_KINDINFO = KindInfo(NO_KIND, :none, :none, OperandRole[], 0, Pair{Symbol, Type}[],
                             0, 0, Symbol[], NOT_TERMINATOR, EdgeClass[], 0, 1, nothing, nothing,
                             nothing)
mutable struct KindTable
    @atomic slots::Vector{KindInfo}
end
const KINDS = KindTable(fill(NO_KINDINFO, 128))
const KINDS_LOCK = ReentrantLock()       # held by registration

slot(id::UInt32, probe::UInt32, n::Int) = ((id + probe) & UInt32(n - 1)) + 1

# Where `k` is in `slots`, or the empty slot where it would go.
@inline function find_slot(slots::Vector{KindInfo}, k::Kind)
    probe = UInt32(0)
    while true
        i = slot(k.id, probe, length(slots))
        info = @inbounds slots[i]
        (info.kind == k || info.kind == NO_KIND) && return i
        probe += UInt32(1)
    end
end

# The description of `k`, or `nothing` if no dialect registered it.
@inline function lookup(k::Kind)
    k == NO_KIND && return nothing
    slots = @atomic :acquire KINDS.slots
    info = @inbounds slots[find_slot(slots, k)]
    return info.kind == k ? info : nothing
end
function kindinfo(k::Kind)
    info = lookup(k)
    info === nothing && unknown_kind(k)
    return info
end
@noinline unknown_kind(k::Kind) =
    throw(ArgumentError("kind #$(k.id) is not registered (is its dialect loaded?)"))

# The dialects of this package, registered when it loads: `k"..."` checks their names as
# it expands.
const BUILTIN_DIALECTS = Set{Symbol}()

dialect(k::Kind) = kindinfo(k).dialect
kindname(k::Kind) = kindinfo(k).name

function Base.show(io::IO, k::Kind)
    k == NO_KIND && return print(io, "<erased>")
    info = lookup(k)
    info === nothing ? print(io, "<kind #", k.id, ">") : print(io, info.dialect, ".", info.name)
end

const MEMORY_CLASSES = (:none, :read, :write, :ordered)

# A summary, as `effects` reads it.
const Summary = @NamedTuple{removable::Bool, speculatable::Bool, repeatable::Bool,
                             memory::Symbol}

function check_summary(dialect, name, s::NamedTuple)
    (; removable, speculatable, repeatable, memory) = s
    keys(s) == (:removable, :speculatable, :repeatable, :memory) &&
        removable isa Bool && speculatable isa Bool && repeatable isa Bool &&
        memory in MEMORY_CLASSES ||
        error(lazy"$dialect.$name: a summary is `(; removable::Bool, speculatable::Bool, repeatable::Bool, memory)` with `memory` one of $MEMORY_CLASSES")
    return Summary((removable, speculatable, repeatable, memory))
end

"""
    register_kind!(dialect, name; operands=[], results=0, attributes=[], regions=0,
                   min_regions, terminator=NOT_TERMINATOR, edges=[], min_edges=length(edges),
                   forwarded=1, owner=nothing, check=nothing, summary) -> Kind

Register a kind. Registering the same kind again with an identical description returns
the existing kind. A package registers its dialect from `__init__`; its kinds are
`k"dialect.name"`, constants that it may store before the dialect registers, but that
mean something (compare, describe) only once it has: two kinds whose numbers collide
cannot both be registered, so a registered kind's number is its name.

Operands are `OperandRole`s or symbols; a name ending in `...` is variadic. `results` and
`regions` are counts, or `-1` for a count fixed when the operation is created; `regions`
may instead name each region (`[:then, :else]`), and then the regions after the first
`min_regions` (by default all of them are required) are optional: an operation has the
first `n` of them, `min_regions <= n <= length(regions)` (`core.try`'s handler). The
names of the operand roles and
regions are how a pass reads the parts of an operation ([`operand`](@ref),
[`operands`](@ref), [`region`](@ref)); within each list they must differ.
`attributes` lists the names and types of the kind's attributes. `check(ir, op)`, if
given, returns the problems with `op` that the description cannot express (which
terminator ends each region, operand relations), as strings; the verifier reports them.
Only [`verify`](@ref) runs it, once `op` itself has passed the structural checks (its
schema, the definitions and visibility of its operands, its edges); what its regions hold
may not have been checked yet, and other operations may have problems of their own.

`summary` says what running an operation of the kind does, for [`effects`](@ref) and
the queries and passes derived from it, and is the only way a kind describes that:
a `NamedTuple` `(; removable, speculatable, repeatable, memory)`, or a function
`(ir, op) -> NamedTuple` for a kind whose operations differ. A constant answers for the
operation's action on its operands; a function answers for its whole evaluation, operands
included (see [`effects`](@ref) for what reading a binding operand adds). `removable`: an
unused evaluation may be discarded where it stands, under the dialect's semantics (for
most kinds: it has no effect, does not throw and terminates; a Julia statement's is what
Julia's own optimizer would erase, see [`removable`](@ref)). It says nothing about
running the operation elsewhere or again.
`speculatable`: it may also run where it did not, and then gives the same result as
where it did. `repeatable`: run again with the same operands and the same memory, it
gives the same result and has no effect (it may throw). `memory`: `:none` (it neither
reads nor writes memory), `:read`, `:write` (it may write, or do anything else that must
not be reordered), or `:ordered` (it reads or writes, but its order against every other
`:ordered` operation of its dialect is carried by its operands: the dialect threads
tokens through all of its operations that may touch the same memory, so two that no
chain of operands orders touch disjoint memory; `:ordered` operations of two dialects
may conflict). For a kind that owns regions it answers for the operation itself,
not for what its regions hold. For a terminator it answers for what it does besides
transferring control: a plain transfer is removable (which [`removable`](@ref) never
says of a terminator alone, but asks of those inside an owner it would erase). The
operands a terminator passes on (an owner-directed one's from `forwarded` on, an
explicit one's edge arguments) are used for nothing else: a pass may drop one whose slot
nothing needs, unless evaluating it does something (see [`effects`](@ref)). An operand
its own action uses is one it does not forward. The default claims nothing: not removable,
not speculatable, not repeatable, `:write`.
"""
function register_kind!(dialect::Symbol, name::Symbol;
                        operands = OperandRole[], results::Int = 0,
                        attributes = Pair{Symbol, Type}[], regions = 0,
                        min_regions::Union{Nothing, Int} = nothing,
                        terminator::TerminatorClass = NOT_TERMINATOR,
                        edges = EdgeClass[], min_edges::Int = length(edges),
                        forwarded::Int = 1,
                        owner::Union{Nothing, RegionOwner} = nothing,
                        check = nothing, summary = nothing)
    roles = OperandRole[r isa OperandRole ? r : _role(r) for r in operands]
    allunique(r.name for r in roles) || error("$dialect.$name: two operand roles have the same name")
    region_names = regions isa Integer ? Symbol[] : Symbol[r for r in regions]
    allunique(region_names) || error("$dialect.$name: two regions have the same name")
    regions = regions isa Integer ? Int(regions) : length(region_names)
    if min_regions === nothing
        min_regions = max(regions, 0)
    else
        !isempty(region_names) && 0 <= min_regions <= regions ||
            error("$dialect.$name: `min_regions` is for named regions, between 0 and their number")
    end
    for (i, r) in enumerate(roles)
        r.variadic && i != length(roles) &&
            error("$dialect.$name: variadic operand role `$(r.name)` must come last")
    end
    edges = EdgeClass[e for e in edges]
    if terminator == EXPLICIT
        dialect === :core || all(==(EDGE_BLOCK), edges) ||
            error("$dialect.$name: only `core` may register a terminator that leaves its region")
        0 <= min_edges <= length(edges) || error("$dialect.$name: bad `min_edges`")
    else
        isempty(edges) || error("$dialect.$name: only explicit terminators have edges")
    end
    if terminator == OWNER_DIRECTED
        regions == 0 || error("$dialect.$name: a terminator cannot own regions")
        forwarded >= 1 || error("$dialect.$name: `forwarded` must be at least 1")
        # the forwarded suffix, including the variadic role that may extend it
        fwd = forwarded <= length(roles) ? roles[forwarded:end] :
              !isempty(roles) && roles[end].variadic ? roles[end:end] : OperandRole[]
        for r in fwd
            r.token && error("$dialect.$name: forwarded operand role `$(r.name)` cannot be a token")
        end
    end
    regions != 0 && owner === nothing &&
        error("$dialect.$name: a kind that owns regions must describe them with a `RegionOwner`")
    attrs = Pair{Symbol, Type}[Pair{Symbol, Type}(Symbol(a), T) for (a, T) in attributes]

    occursin('.', String(dialect)) && error("a dialect name cannot contain `.`: $dialect")
    k = Kind(kind_id(dialect, name))
    if summary === nothing
        summary = Summary((false, false, false, :write))
    elseif summary isa NamedTuple
        summary = check_summary(dialect, name, summary)
    end
    @lock KINDS_LOCK begin
        slots = @atomic :acquire KINDS.slots
        i = find_slot(slots, k)
        old = slots[i]
        if old.kind == k
            (old.dialect, old.name) == (dialect, name) ||
                error("kinds $dialect.$name and $(old.dialect).$(old.name) have the same number")
            same = old.operands == roles && old.nresults == results &&
                   old.attributes == attrs && old.nregions == regions &&
                   old.min_regions == min_regions &&
                   old.region_names == region_names &&
                   old.terminator == terminator && old.edges == edges &&
                   old.min_edges == min_edges && old.forwarded == forwarded &&
                   old.owner === owner && old.check === check &&
                   old.summary === summary
            same || error("kind $dialect.$name is already registered with a different description")
            return k
        end
        if 2 * (count(x -> x.kind != NO_KIND, slots) + 1) > length(slots)
            new = fill(NO_KINDINFO, 2length(slots))
            for x in slots
                x.kind == NO_KIND || (new[find_slot(new, x.kind)] = x)
            end
            i = find_slot(new, k)
        else
            new = copy(slots)
        end
        new[i] = KindInfo(k, dialect, name, roles, results, attrs, regions, min_regions,
                          region_names,
                          terminator,
                          edges, min_edges, forwarded, owner, check, summary)
        @atomic :release KINDS.slots = new
    end
    return k
end

function _role(s::Symbol)
    str = String(s)
    endswith(str, "...") ? OperandRole(Symbol(chop(str; tail=3)); variadic=true) :
                           OperandRole(s)
end

"""
    Kind(dialect, name) -> Kind
    Kind("dialect.name") -> Kind

Look up a registered kind.
"""
function Kind(dialect::Symbol, name::Symbol)
    k = Kind(kind_id(dialect, name))
    info = lookup(k)
    info !== nothing && info.dialect === dialect && info.name === name ||
        throw(KeyError("$dialect.$name"))
    return k
end
function Kind(qualified::AbstractString)
    d, n = split(qualified, '.'; limit=2)
    return Kind(Symbol(d), Symbol(n))
end

"""
    k"dialect.name"

The kind `dialect.name`, a constant. For this package's own dialects the name is checked
as the expression expands. A kind of another dialect may be stored before that dialect
registers, but compares and has a description only once it has (see
[`register_kind!`](@ref)).
"""
macro k_str(s)
    d, n = Symbol.(split(s, '.'; limit=2))
    d in BUILTIN_DIALECTS && return Kind(d, n)
    return Kind(kind_id(d, n))
end

"""
    isterminator(kind) -> Bool

Whether operations of `kind` end a region and transfer control ([`edges`](@ref)). Every
region ends in exactly one terminator, which [`terminator`](@ref) gives.
"""
isterminator(k::Kind) = kindinfo(k).terminator != NOT_TERMINATOR
"""
    ownsregions(kind) -> Bool

Whether operations of `kind` own regions, which they enter and leave through their
region-owner interface (see [`RegionOwner`](@ref)): an `if`, a loop, a `try`, a `cfg`.
"""
ownsregions(k::Kind) = kindinfo(k).owner !== nothing


## payload checks

# A literal or attribute must not hold an IR handle: the use index, substitution and the
# verifier would not see it. Values that refer to IR belong in operands. The check walks
# the whole object graph: tuples, arrays and the fields of any struct (so `Dict`s, `Set`s,
# `QuoteNode`s and user types too), with cycle detection, skipping what cannot hold a
# handle judged from its type (a `Vector{Int}`, a `String`). It does not descend into
# modules, types, methods and code instances, which cannot hold a handle of this IR. A
# quoted `SSAValue` or `GlobalRef` is Julia data and is accepted.

const IRHandle = Union{Value, Op, Region, Use, Edge, Target, Slot, Operand, Token, Literal}

const OPAQUE_PAYLOADS = Union{Module, Type, Core.TypeName, Method, Core.MethodInstance,
                              Core.CodeInstance, Core.MethodTable, Symbol, String,
                              (isdefined(Core, :BindingPartition) ?
                               (Core.Binding, Core.BindingPartition) : ())...}

# Whether a value of concrete type `T` could hold a handle, judged from the type alone.
# The memo is shared by every IR, hence the lock.
const HANDLE_FREE = IdDict{Any, Bool}()
const HANDLE_FREE_LOCK = ReentrantLock()
function may_hold_handle(@nospecialize(T))
    T <: IRHandle && return true
    T <: OPAQUE_PAYLOADS && return false
    T === Core.SimpleVector && return true
    isconcretetype(T) || return true
    return @lock HANDLE_FREE_LOCK get!(HANDLE_FREE, T) do
        HANDLE_FREE[T] = true           # provisional, for recursive types
        if T <: Union{Array, Core.GenericMemory}
            r = may_hold_handle_elt(eltype(T))
        else
            r = any(may_hold_handle_elt, fieldtypes(T))
        end
        r
    end
end
may_hold_handle_elt(@nospecialize(T)) = isconcretetype(T) ? may_hold_handle(T) :
                                         !(T <: OPAQUE_PAYLOADS)

"""
    embeds_ir(x) -> Bool

Whether the Julia object `x` holds an IR handle anywhere in its object graph.
"""
embeds_ir(@nospecialize(x)) = first(scan_payload(x))

# Whether `x` holds an IR handle, and (if not) whether it reaches a mutable object that
# could come to hold one.
function scan_payload(@nospecialize(x))
    x isa IRHandle && return true, false
    may_hold_handle(typeof(x)) || return false, false
    # depth first, with a stack of its own: a payload can nest arbitrarily deep
    w = PayloadWalk(Any[x], Base.IdSet{Any}(), IdDict{Any, Bool}())
    changeable = false
    while !isempty(w.stack)
        y = pop!(w.stack)
        if ismutable(y)
            y in w.seen && continue
            push!(w.seen, y)
            changeable = true
        end
        # the element loop is compiled for `Any`: inferred for an abstract `Array`, its
        # bounds checks are invalidated by a package that adds an integer operator
        # (CEnum's `|`, loaded with MLIR.jl), and with them `insert!` and every lift
        found = y isa Union{Array, Core.GenericMemory, Core.SimpleVector} ?
                visit_elements!(w, Base.inferencebarrier(y)) : visit_fields!(w, y)
        found && return true, changeable
    end
    return false, changeable
end

struct PayloadWalk
    stack::Vector{Any}
    seen::Base.IdSet{Any}
    may_hold::IdDict{Any, Bool}     # `may_hold_handle` per type, without its lock
end

# Whether `y` is a handle; if not, and it could hold one, it is searched later.
function visit!(w::PayloadWalk, @nospecialize(y))
    y isa IRHandle && return true
    T = typeof(y)
    may = get(w.may_hold, T, nothing)
    if may === nothing
        may = w.may_hold[T] = may_hold_handle(T)
    end
    may && push!(w.stack, y)
    return false
end

function visit_elements!(w::PayloadWalk, @nospecialize(a))
    for i in 1:(length(a)::Int)
        isassigned(a, i) && visit!(w, a[i]) && return true
    end
    return false
end

function visit_fields!(w::PayloadWalk, @nospecialize(y))
    for i in 1:nfields(y)
        isdefined(y, i) && visit!(w, getfield(y, i)) && return true
    end
    return false
end
