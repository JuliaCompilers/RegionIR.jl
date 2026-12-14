# All operations share a pool of 64-bit operand words. The tag in the high bits
# distinguishes value IDs, literal and binding indices, operation IDs and absent inputs.
# `operands` decodes these words for callers.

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
# The payload fits in 32 bits because it is an ID or a pool index.
@inline tag(o::Operand) = (o.bits >> TAG_SHIFT) % UInt8
@inline payload(o::Operand) = (o.bits & PAYLOAD_MASK) % Int32

isvalue(o::Operand) = tag(o) == TAG_VALUE
isliteral(o::Operand) = tag(o) == TAG_LITERAL
isbinding(o::Operand) = tag(o) == TAG_BINDING
isabsent(o::Operand) = tag(o) == TAG_ABSENT
istoken(o::Operand) = tag(o) == TAG_TOKEN

"""
    value(o::Operand) -> Value

Return the value that `o` uses. Throw if `o` is not a value.
"""
function value(o::Operand)
    isvalue(o) || throw(ArgumentError("operand is not a value"))
    return Value(payload(o))
end

Operand(v::Value) = Operand(TAG_VALUE, v.id)

const ABSENT_OPERAND = Operand(TAG_ABSENT, 0)


## Public operand forms

"""
    Literal(x)

A literal operand holds the Julia object `x` in `l.value`, preserving any quoting. The IR
interns literals by `===`. A literal `GlobalRef` or `SSAValue` represents the object
itself, without reading a binding or using an SSA value.

The IR rejects a literal containing an IR handle. If a mutable object inside a literal
acquires a handle later, [`verify`](@ref) reports it.
"""
struct Literal
    value::Any
end
Base.:(==)(a::Literal, b::Literal) = a.value === b.value
Base.hash(a::Literal, h::UInt) = hash(objectid(a.value), h)

"""
    Absent()

An input that leaves a slot undefined on this path. For example, Julia can omit an
incoming edge from a phi. Export restores that omission.

In IR lifted from Julia, the program cannot observe the slot on that path. Julia tracks
definedness separately for `@isdefined` and checks that throw `UndefVarError`. A pass or
emitter can therefore supply any available value of the slot's type that requires no
evaluation (see “Absent inputs” in the manual on passes). In `:cfg` form, keep all inputs
on the handler edge of `julia.enter` absent.

For layers without this guarantee, prove that no path with an absent input reaches an
observing use before replacing a slot by its only defined input. [`dce!`](@ref) removes
the inputs of slots that nothing reads.
"""
struct Absent end

"""
    Token(op)

A reference to an operation, available as `t.op`. Only token roles accept a `Token`.
Tokens bypass SSA visibility checks and have a separate index (see [`token_uses`](@ref)).
Traversal and erasure account for these references.
"""
struct Token
    op::Op
end

# A bare `GlobalRef` reads a binding. Require an explicit `Literal` for other data so a
# stray `SSAValue` cannot silently become a literal.
const OperandSpec = Union{Value, Literal, GlobalRef, Absent, Token}

Base.show(io::IO, l::Literal) = (print(io, "Literal("); show(io, l.value); print(io, ")"))
Base.show(io::IO, ::Absent) = print(io, "Absent()")
Base.show(io::IO, t::Token) = print(io, "Token(", t.op, ")")
