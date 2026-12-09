# Operands are tagged 64-bit words in a pool shared by all operations. The tag sits in the
# top bits; the payload is a value id, an index into the literal or binding pool, or an
# operation id. The encoding is private: the public spelling is what `operands` gives.

struct Operand
    bits::UInt64
end

const TAG_SHIFT = 61
const PAYLOAD_MASK = (UInt64(1) << TAG_SHIFT) - 1

const TAG_VALUE = 0x1
const TAG_LITERAL = 0x2
const TAG_BINDING = 0x3
const TAG_ABSENT = 0x4
const TAG_TOKEN = 0x5

@inline Operand(tag::UInt8, payload::Integer) =
    Operand((UInt64(tag) << TAG_SHIFT) | (UInt64(payload) & PAYLOAD_MASK))
# (unchecked: a payload is an id or a pool index, which fits in 32 bits)
@inline tag(o::Operand) = (o.bits >> TAG_SHIFT) % UInt8
@inline payload(o::Operand) = (o.bits & PAYLOAD_MASK) % Int32

isvalue(o::Operand) = tag(o) == TAG_VALUE
isliteral(o::Operand) = tag(o) == TAG_LITERAL
isbinding(o::Operand) = tag(o) == TAG_BINDING
isabsent(o::Operand) = tag(o) == TAG_ABSENT
istoken(o::Operand) = tag(o) == TAG_TOKEN

"""
    value(o::Operand) -> Value

The value an operand uses. Throws if the operand is not a value.
"""
function value(o::Operand)
    isvalue(o) || throw(ArgumentError("operand is not a value"))
    return Value(payload(o))
end

Operand(v::Value) = Operand(TAG_VALUE, v.id)

const ABSENT_OPERAND = Operand(TAG_ABSENT, 0)


## the public spellings of an operand

"""
    Literal(x)

A literal operand: the Julia object `x`, interned by `===`. Any object can be a literal,
including a `GlobalRef` or an `SSAValue`, which as literals are data and never a binding
reference or a use. It may not hold an IR handle: one that does is refused when it is
first given to the IR, and if a mutable object it holds comes to hold one afterwards,
[`verify`](@ref) reports it. `l.value` is the object, quoted as it was found.
"""
struct Literal
    value::Any
end
Base.:(==)(a::Literal, b::Literal) = a.value === b.value
Base.hash(a::Literal, h::UInt) = hash(objectid(a.value), h)

"""
    Absent()

An input that this path supplies no definition for: an edge whose predecessor in the
source defined nothing for the slot (Julia's phi without that edge, which export
restores). It is not a value, and it is not "any value": where the slot's value is
observed on that path (an `@isdefined`, a read that throws `UndefVarError`), the
program says what happens. So a pass may replace a slot by its one defined input only
where that is proved: where the lift built the padding itself and knows that no path
that supplies none observes the slot, or where it shows that every use that observes the
slot is reached only from a defined input (a guarded projection: the loop that reads
the counter Julia's `iterate` left undefined for an empty range is entered only where
the range is not empty). That the defined inputs are one value or plain literal, visible
at every use and claiming no more than the slot (the Julia layer's `aliasable`) makes
the replacement valid there; it does not prove the guard. Removing a slot that nothing
reads ([`dce!`](@ref)) removes its inputs with it, so an emitter whose target needs a
value on every edge (MLIR's `scf.yield`) needs a filler only for a slot it keeps, and
then only where it can show the filler is never observed; otherwise it keeps the
undefined state its target can express, or refuses.
"""
struct Absent end

"""
    Token(op)

A reference to an operation that is not an SSA use: it is not subject to visibility and
is not in the use index, but traversal, cloning and erasure see it. Only operand roles
declared as tokens accept one. `t.op` is the operation it names.
"""
struct Token
    op::Op
end

# What `insert!` and the builder accept as an operand. `GlobalRef` is a binding reference;
# anything that is neither a handle nor one of these wrappers is rejected rather than
# silently taken as a literal, so that a stray `SSAValue` cannot turn into data.
const OperandSpec = Union{Value, Literal, GlobalRef, Absent, Token}

Base.show(io::IO, l::Literal) = (print(io, "Literal("); show(io, l.value); print(io, ")"))
Base.show(io::IO, ::Absent) = print(io, "Absent()")
Base.show(io::IO, t::Token) = print(io, "Token(", t.op, ")")
