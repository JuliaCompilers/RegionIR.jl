# Register one `KindInfo` per qualified name, such as `core.if`. Traversal, editing,
# verification and printing share this description. Adding a dialect inserts table entries
# without invalidating compiled code.
#
# Hash the qualified name to give `k"dialect.name"` a stable value across sessions,
# registration orders and precompiled packages. Registration rejects collisions. A number
# alone cannot recover the original spelling, so use a kind only after its dialect
# registers in `__init__`.

struct Kind
    id::UInt32
end
const NO_KIND = Kind(0)

# Use 32-bit FNV-1a on "dialect.name". Reserve zero for erased operations.
function kind_id(dialect::Symbol, name::Symbol)
    h = 0x811c9dc5
    for s in (dialect, :., name), c in codeunits(String(s))
        h = (h ⊻ c) * 0x01000193
    end
    return h == 0 ? 0x00000001 : h
end

"""
    OperandRole(name; variadic=false, token=false)

Describe one operand role. A variadic role accepts any number of operands and must come
last. A token role accepts only `Token` operands.
"""
struct OperandRole
    name::Symbol
    variadic::Bool
    token::Bool
end
OperandRole(name::Symbol; variadic::Bool=false, token::Bool=false) =
    OperandRole(name, variadic, token)

# Only `core` can register edges that leave a region. A pass can therefore find all early
# exits by checking the core terminators.
@enum EdgeClass::UInt8 begin
    EDGE_BLOCK          # the entry of a sibling block of the enclosing `cfg`
    EDGE_REENTRY        # the entry of an enclosing loop's body (`continue`)
    EDGE_COMPLETION     # the completion of an enclosing operation (`break`)
    EDGE_EXIT           # the function exit (`return`)
end

"""
    RegionOwner(; entry_successors, region_successors, entry_operands, produced, reentry,
                applied, grow_entry)

Describe the transfers an operation makes when entering or leaving its regions. Supply
this interface when registering an owner. Passes and the verifier query
[`transfers`](@ref), [`incoming`](@ref) and the [`edges`](@ref) of a `yield` through it.

Each callback must handle every region count the kind permits (see `min_regions` in
[`register_kind!`](@ref)). Return a collection with a length and one-based indexing. The
caller reads it without retaining it. Tuples and ranges usually allocate least.

- `entry_successors(ir, op)` lists the possible targets when control reaches `op`. This is
  the only required callback.
- `entry_operands(ir, op, target)` lists the indices (`Int`) of the operands forwarded to
  `target`, in slot order, skipping slots that the owner produces.
- `region_successors(ir, op, r)` lists the targets of a `yield` in region `r`. Each
  receives the same operands. An empty collection forbids a yield, unless `op` applies
  `r`.
- `produced(ir, op, target)` lists the slot indices (`Int`) that `op` supplies directly,
  such as a counted loop's induction variable.
- `reentry(ir, op)` lists the regions a `continue` may re-enter.
- `applied(ir, op)` lists the regions that `op` applies as functions, such as a body run
  once per element or a reduction's combiner. See below.
- `grow_entry(ir, op, target, operand)` returns the new operands of `op` in the form
  [`operands`](@ref) uses. The owner must forward `operand` to `target` after the existing
  inputs.

The optional queries default to empty collections. Without `grow_entry`,
[`add_input!`](@ref) cannot grow the signature of a direct entry successor. The dialect
must provide that edit. Removing a slot removes the operand that feeds it.

**Applied regions**

The `yield` of an applied region returns its operands to the owner, which uses them
itself: the yield has no edges, and no transfer binds what it yields. How often and in
what order the owner runs the region, and how it builds its results from the yielded
values, is the dialect's business, as is the arity of the yield (check it in `check`).
The verifier requires:

- `entry_successors` lists the entry of each applied region, so that analyses see how
  control reaches it. If `op` applies all its regions, none of them completes `op`, so it
  also lists `completion(op)` and supplies all its results on that transfer: `produced`
  lists the results that `op` computes, and `entry_operands` the operands it forwards to
  the others.
- Only `op` enters an applied region: no region yields to it, and it is not in `reentry`.
  Its own `region_successors` is empty.
- No `break`, `continue` or `return` inside the region leaves it. [`move!`](@ref),
  [`move_body!`](@ref), [`redirect!`](@ref) and [`replace!`](@ref) refuse to create such
  an edge. Builders do not check it.
"""
struct RegionOwner
    entry_successors::Any
    entry_operands::Any
    region_successors::Any
    produced::Any
    reentry::Any
    applied::Any
    grow_entry::Any
end
RegionOwner(; entry_successors,
            entry_operands = (ir, op, t) -> (),
            region_successors = (ir, op, r) -> (),
            produced = (ir, op, t) -> (),
            reentry = (ir, op) -> (),
            applied = (ir, op) -> (),
            grow_entry = nothing) =
    RegionOwner(entry_successors, entry_operands, region_successors, produced, reentry,
                applied, grow_entry)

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
    nresults::Int                       # -1 allows any count at creation
    attributes::Vector{Pair{Symbol, Type}}
    nregions::Int                       # -1 allows any count at creation
    min_regions::Int                    # the regions after this many are optional
    region_names::Vector{Symbol}        # empty, or one name per region
    terminator::TerminatorClass
    edges::Vector{EdgeClass}            # class of each explicit edge
    min_edges::Int                      # required explicit edge count
    forwarded::Int                      # first operand forwarded to the owner
    owner::Union{Nothing, RegionOwner}
    check::Any                          # nothing, or (ir, op) -> problems (`String`s)
    summary::Any                        # effect summary or (ir, op) -> summary
end

# Open addressing with a maximum load factor of one half. Registration publishes a fresh
# copy, doubling the capacity when necessary. Readers need no lock.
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

# The `k"…"` macro checks built-in names at expansion time.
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
                   min_regions, owner=nothing, check=nothing, summary) -> Kind

Register a kind and return its handle. Repeating an identical registration returns the
existing kind. A conflicting description or a hash collision with another name is an
error.

Register package dialects in `__init__`. You may store `k"dialect.name"` as a constant
before registration. Wait until registration before comparing kinds or looking up their
descriptions.

**Schema**

- Give `operands` as `OperandRole` objects or symbols. A symbol ending in `...` denotes a
  variadic role. Use role names with [`operand`](@ref) and [`operands`](@ref).
- Set `results` and `regions` to fixed counts, or use `-1` to choose a count when creating
  each operation. To name regions for [`region`](@ref), supply a list such as
  `[:then, :else]`. Role names must be distinct, as must region names.
- With named regions, `min_regions` defaults to the full count. An operation owns the
  first `n` regions, where `min_regions <= n <= length(regions)`. For example, the handler
  of a `core.try` is optional. Supply a [`RegionOwner`](@ref) for kinds that own regions.
- List attribute names and types in `attributes`. The keywords `terminator`, `edges`,
  `min_edges` and `forwarded` are internal. Other packages cannot add new ways to leave a
  region.

**Verification**

Use `check(ir, op)` for constraints beyond the schema, such as the required terminator of
each region or relationships between operands. Return a collection of error strings. Only
[`verify`](@ref) calls this function, after checking the operation's schema, operand
definitions, visibility and edges. Nested regions may still be unchecked, and other
operations may be invalid.

**Effects**

Supply `summary` as a named tuple `(; removable, speculatable, repeatable, memory)` or a
function `(ir, op) -> NamedTuple`. A constant describes the operation on its operands. A
function accounts for the entire evaluation, including the operands (see
[`effects`](@ref)). The default sets all three booleans to `false` and `memory` to
`:write`.

- `removable` permits discarding an unused evaluation where it stands. Most dialects
  require it to terminate without effects or exceptions. Julia follows its optimizer's
  rules (see [`removable`](@ref)).
- `speculatable` permits running the operation where it did not run before, with the same
  result.
- `repeatable` means that repeating the operation with the same operands and memory gives
  the same result without effects. It may throw.
- `memory` is `:none` for no memory access, `:read` for reads and `:write` for possible
  writes or other actions that must stay ordered. Use `:ordered` only if operands carry
  all ordering constraints between such operations in this dialect. The dialect must
  thread tokens through accesses that can overlap. Unordered pairs must touch disjoint
  memory. Operations marked `:ordered` in different dialects may conflict.

An owner summarizes only its direct effects. A terminator's summary covers work
beyond the control transfer. A plain transfer can therefore have a removable summary even
though [`removable`](@ref) always rejects standalone terminators. An owner is
`repeatable` if its control decisions, the values it passes into its regions and its
results depend only on its operands and on what its regions compute. [`cse!`](@ref) relies
on this to merge equivalent owners.

Forwarded operands serve only to supply slots. These include explicit edge arguments and
an owner-directed terminator's operands from `forwarded` onward, except in an applied
region, where the owner uses the yielded operands itself. A pass may drop a
forwarded operand if its slot is dead and evaluating the operand has no effects. Keep
operands used by the operation itself separate from those it forwards.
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

Look up a registered kind by two symbols or by its qualified name. Throw a `KeyError` for
an unregistered name. A kind prints as its qualified name, so
`string(k"core.if") == "core.if"`. Use [`@k_str`](@ref) for a constant.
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

Construct a constant kind from a qualified name. The macro checks built-in names when it
expands. You can store a constant for another dialect before it registers, but wait until
registration to compare it or look up its description. See [`register_kind!`](@ref).
"""
macro k_str(s)
    d, n = Symbol.(split(s, '.'; limit=2))
    d in BUILTIN_DIALECTS && return Kind(d, n)
    return Kind(kind_id(d, n))
end

"""
    isterminator(kind) -> Bool

Return whether operations of `kind` end a region and transfer control (see
[`edges`](@ref)). Every complete region ends in exactly one [`terminator`](@ref).
"""
isterminator(k::Kind) = kindinfo(k).terminator != NOT_TERMINATOR
"""
    ownsregions(kind) -> Bool

Return whether `kind` owns regions, as an `if`, loop, `try` or `cfg` does. Its
[`RegionOwner`](@ref) describes control flow through those regions.
"""
ownsregions(k::Kind) = kindinfo(k).owner !== nothing


## Payload checks

# Handles belong in operands so indexing, substitution and verification can find them.
# Scan literal and attribute contents recursively, detecting cycles. Skip types known to
# be free of handles and opaque objects such as modules and code instances. A quoted Julia
# `SSAValue` or `GlobalRef` is data.

const IRHandle = Union{Value, Op, Region, Use, Edge, Target, Slot, Operand, Token, Literal}

const OPAQUE_PAYLOADS = Union{Module, Type, Core.TypeName, Method, Core.MethodInstance,
                              Core.CodeInstance, Core.MethodTable, Symbol, String,
                              (isdefined(Core, :BindingPartition) ?
                               (Core.Binding, Core.BindingPartition) : ())...}

# Cache whether a type can contain handles. The lock protects the cache shared across IRs.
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

# Report whether `x` contains a handle or can acquire one through a mutable object.
function scan_payload(@nospecialize(x))
    x isa IRHandle && return true, false
    may_hold_handle(typeof(x)) || return false, false
    # Use an explicit stack for arbitrarily deep payloads.
    w = PayloadWalk(Any[x], Base.IdSet{Any}(), IdDict{Any, Bool}())
    changeable = false
    while !isempty(w.stack)
        y = pop!(w.stack)
        if ismutable(y)
            y in w.seen && continue
            push!(w.seen, y)
            changeable = true
        end
        # Keep the element loop generic. Inferring an abstract `Array` here specializes
        # bounds checks on integer operators. Adding an operator (such as CEnum's `|`,
        # loaded by MLIR.jl) can then invalidate `insert!` and every lift.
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

# Stop at a handle. Otherwise queue the object only if its type can contain a handle.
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
