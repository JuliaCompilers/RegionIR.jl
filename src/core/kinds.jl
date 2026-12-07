# The kind registry. A kind is a namespaced integer (`core.if`, `test.add`); registering
# it supplies one description, `KindInfo`, from which traversal, substitution, the use
# index, the verifier and the generic printer are derived. Per-kind data lives in tables
# indexed by kind, so registering a dialect adds rows and invalidates no compiled code.
#
# Kind numbers are assigned in registration order and are only meaningful within a
# session. The dialects of this package register at load time in a fixed order, so their
# numbers are stable and may be baked into code; a dialect from another package must
# register from its `__init__` and look its kinds up by name.

struct Kind
    id::UInt16
end
const NO_KIND = Kind(0)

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
    RegionOwner(; entry_successors, region_successors, entry_operands, produced, reentry)

The region-owner interface: the transfers into and between an operation's regions that no
terminator shows. Generic passes and the verifier use only this.

- `entry_successors(ir, op) -> Vector{Target}`: where control can go when `op` is reached.
- `entry_operands(ir, op, target) -> Vector{Int}`: which of `op`'s operands are forwarded
  when it transfers to `target`, in order, binding the slots of `target` that `op` does
  not produce itself.
- `region_successors(ir, op, r) -> Vector{Target}`: where control can go when the
  owner-directed terminator (`yield`) of region `r` runs. Empty if `r` cannot yield. The
  terminator forwards the same operands to every successor.
- `produced(ir, op, target) -> Vector{Int}`: the slots of `target` that `op` produces
  itself rather than receiving them by forwarding (a counted loop's induction variable).
- `reentry(ir, op) -> Vector{Region}`: the regions a `continue` may re-enter.
- `grow_entry(ir, op, target, operand)`, `shrink_entry(ir, op, target, k)`: `op`'s own
  operands after adding one forwarded to `target` (after the others), or removing the
  one forwarded to its `k`-th forwarded slot, for [`add_input!`](@ref) and
  [`remove_input!`](@ref), which check and apply them. An owner without them cannot have
  the signatures of its entry successors changed generically; its dialect supplies the
  edit instead.

Like a kind's `check` (see [`register_kind!`](@ref)), the answers may depend on `op`'s own
operands, attributes and signature, the structure and signatures of its regions, and the
kinds and region positions of the operations around it, but not on the operands or
attributes of other operations: the editing primitives check again only what an edit
can change under that rule.
"""
struct RegionOwner
    entry_successors::Any
    entry_operands::Any
    region_successors::Any
    produced::Any
    reentry::Any
    grow_entry::Any
    shrink_entry::Any
end
RegionOwner(; entry_successors,
            entry_operands = (ir, op, t) -> Int[],
            region_successors = (ir, op, r) -> Target[],
            produced = (ir, op, t) -> Int[],
            reentry = (ir, op) -> Region[],
            grow_entry = nothing, shrink_entry = nothing) =
    RegionOwner(entry_successors, entry_operands, region_successors, produced, reentry,
                grow_entry, shrink_entry)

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
    terminator::TerminatorClass
    edges::Vector{EdgeClass}            # EXPLICIT: the class of each edge
    min_edges::Int                      # EXPLICIT: trailing edges beyond this are optional
    forwarded::Int                      # OWNER_DIRECTED: first forwarded operand
    effects::UInt32
    owner::Union{Nothing, RegionOwner}
    printer::Any                        # nothing, or (io, ir, op, indent) -> Nothing
    check::Any                          # nothing, or (ir, op) -> problems (`String`s)
end

const KINDS = KindInfo[]
const KIND_BY_NAME = Dict{Tuple{Symbol, Symbol}, Kind}()

# The dialects registered at load time by this package; their kind numbers are fixed.
const BUILTIN_DIALECTS = Set{Symbol}()

kindinfo(k::Kind) = @inbounds KINDS[k.id]
dialect(k::Kind) = kindinfo(k).dialect
kindname(k::Kind) = kindinfo(k).name

Base.show(io::IO, k::Kind) =
    k == NO_KIND ? print(io, "<erased>") : print(io, dialect(k), ".", kindname(k))

"""
    register_kind!(dialect, name; operands=[], results=0, attributes=[], regions=0,
                   terminator=NOT_TERMINATOR, edges=[], min_edges=length(edges),
                   forwarded=1, effects=0, owner=nothing, printer=nothing,
                   check=nothing) -> Kind

Register a kind. Registering the same kind again with an identical description returns
the existing kind, so a dialect can register from `__init__`.

Operands are `OperandRole`s or symbols; a name ending in `...` is variadic. `results` and
`regions` are counts, or `-1` for a count fixed when the operation is created.
`attributes` lists the names and types of the kind's attributes. `check(ir, op)`, if
given, returns the problems with `op` that the description cannot express (which
terminator ends each region, operand relations), as strings; the verifier reports them.
It may depend on `op`'s own operands, attributes and signature, the structure and
signatures of its regions, and the kinds and region positions of the operations around
it, but not on the operands or attributes of other operations: a checked edit runs again
only the checks that can see it under that rule.
"""
function register_kind!(dialect::Symbol, name::Symbol;
                        operands = OperandRole[], results::Int = 0,
                        attributes = Pair{Symbol, Type}[], regions::Int = 0,
                        terminator::TerminatorClass = NOT_TERMINATOR,
                        edges = EdgeClass[], min_edges::Int = length(edges),
                        forwarded::Int = 1, effects::Integer = 0,
                        owner::Union{Nothing, RegionOwner} = nothing,
                        printer = nothing, check = nothing)
    roles = OperandRole[r isa OperandRole ? r : _role(r) for r in operands]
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
    attrs = Pair{Symbol, Type}[Symbol(a) => T for (a, T) in attributes]

    key = (dialect, name)
    if haskey(KIND_BY_NAME, key)
        k = KIND_BY_NAME[key]
        old = kindinfo(k)
        same = old.operands == roles && old.nresults == results && old.attributes == attrs &&
               old.nregions == regions && old.terminator == terminator && old.edges == edges &&
               old.min_edges == min_edges && old.forwarded == forwarded &&
               old.effects == effects && old.owner === owner && old.printer === printer &&
               old.check === check
        same || error("kind $dialect.$name is already registered with a different description")
        return k
    end
    length(KINDS) < typemax(UInt16) || error("too many kinds")
    k = Kind(UInt16(length(KINDS) + 1))
    push!(KINDS, KindInfo(k, dialect, name, roles, results, attrs, regions, terminator,
                          edges, min_edges, forwarded, UInt32(effects), owner, printer,
                          check))
    KIND_BY_NAME[key] = k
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
    k = get(KIND_BY_NAME, (dialect, name), nothing)
    k === nothing && throw(KeyError("$dialect.$name"))
    return k
end
function Kind(qualified::AbstractString)
    d, n = split(qualified, '.'; limit=2)
    return Kind(Symbol(d), Symbol(n))
end

"""
    k"dialect.name"

The kind `dialect.name`. For this package's own dialects the kind is a constant;
otherwise it is looked up when the expression runs.
"""
macro k_str(s)
    d, n = Symbol.(split(s, '.'; limit=2))
    if d in BUILTIN_DIALECTS
        return Kind(d, n)
    end
    return :(Kind($(QuoteNode(d)), $(QuoteNode(n))))
end

isterminator(k::Kind) = kindinfo(k).terminator != NOT_TERMINATOR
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
        found = y isa Union{Array, Core.GenericMemory} ? visit_elements!(w, y) :
                y isa Core.SimpleVector ? visit_elements!(w, y) : visit_fields!(w, y)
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

function visit_elements!(w::PayloadWalk, a)
    for i in eachindex(a)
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
