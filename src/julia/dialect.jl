# The `julia` dialect: Julia's IR statements as operations.
#
# Every statement that is not a terminator becomes one operation with one result, the
# statement's SSA value, so that types, flags, call info and locations stay attached to
# what Julia attached them to. Control flow becomes `core` terminators except for
# `EnterNode`, whose handler edge needs a kind of its own.
#
# An `Expr` head has a codec: `OPERANDS` heads take each argument as an operand (an
# `SSAValue` or `Argument` becomes a use, a `GlobalRef` a binding reference, anything
# else a literal, quoted or not, exactly as found); `FIELDS` heads hold only data, so each
# argument is a literal. A head without a codec, or a value hidden where no operand is
# declared, is an import error. The inventory follows `Compiler/src/validation.jl`
# (`VALID_EXPR_HEADS`) and `userefs` (`is_relevant_expr`), minus the heads only seen in
# lowered top-level code.

push!(BUILTIN_DIALECTS, :julia)

const VARIADIC = Symbol("args...")

@enum CodecClass::UInt8 OPERANDS FIELDS

struct Codec
    kind::Kind
    class::CodecClass
end

const CODECS = Dict{Symbol, Codec}()
const HEAD_OF = Dict{Kind, Symbol}()

function register_head!(head::Symbol, class::CodecClass; name::Symbol = head)
    k = register_kind!(:julia, name; operands = [VARIADIC], results = 1)
    CODECS[head] = Codec(k, class)
    HEAD_OF[k] = head
    return k
end

for head in (:call, :new, :splatnew, :foreigncall, :isdefined, :copyast,
             :throw_undef_if_not, :cfunction, :pop_exception, :leave,
             :gc_preserve_begin, :gc_preserve_end, :new_opaque_closure)
    register_head!(head, OPERANDS)
end
# `global = value`, which Julia 1.11 has where later versions call `setglobal!`: the
# binding written and the value
register_head!(:(=), OPERANDS; name = :assign)
for head in (:static_parameter, :the_exception, :boundscheck, :meta, :inbounds, :inline,
             :noinline, :loopinfo, :code_coverage_effect, :aliasscope, :popaliasscope,
             :latestworld)
    register_head!(head, FIELDS)
end

const K_JL_CALL = Kind(:julia, :call)
const K_JL_LEAVE = Kind(:julia, :leave)
const K_JL_POP_EXCEPTION = Kind(:julia, :pop_exception)
const K_JL_THE_EXCEPTION = Kind(:julia, :the_exception)
const K_JL_GC_PRESERVE_BEGIN = Kind(:julia, :gc_preserve_begin)

# `invoke` keeps its target (a `MethodInstance` or `CodeInstance`) as an attribute; its
# operands are the callee and the arguments. `invoke_modify` is the same shape.
const K_JL_INVOKE = register_kind!(:julia, :invoke; operands = [VARIADIC], results = 1,
                                   attributes = [:target => Any])
const K_JL_INVOKE_MODIFY = register_kind!(:julia, :invoke_modify; operands = [VARIADIC],
                                          results = 1, attributes = [:target => Any])

# `PiNode`: the value, refined to the `type` attribute.
const K_JL_PI = register_kind!(:julia, :pi; operands = [:value], results = 1,
                               attributes = [:type => Any])

# A statement that is just a value: an `SSAValue`, `Argument`, `GlobalRef` (a read of
# the global) or literal in statement position, including the `nothing` of a deleted
# statement.
const K_JL_VALUE = register_kind!(:julia, :value; operands = [:value], results = 1)

# Exception handling, in unstructured form until structured lifting replaces it.
# `upsilon` writes the value (or nothing) that a `phic` in a handler reads; the `phic`
# names its upsilons by token, since they need not dominate it.
const K_JL_UPSILON = register_kind!(:julia, :upsilon; operands = [Symbol("value...")],
                                    results = 1)
const K_JL_PHIC = register_kind!(:julia, :phic;
                                 operands = [OperandRole(:upsilons; variadic = true,
                                                         token = true)],
                                 results = 1)
# `enter`: installs a handler and continues to its normal successor; the optional second
# edge is the handler, absent for an `enter` that only sets a scope. Its result is the
# token `leave` and `pop_exception` name.
const K_JL_ENTER = register_kind!(:julia, :enter; operands = [Symbol("scope...")],
                                  results = 1, terminator = EXPLICIT,
                                  edges = [EDGE_BLOCK, EDGE_BLOCK], min_edges = 1)
