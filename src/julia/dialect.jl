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

const REMOVABLE = UInt32(CC.IR_FLAGS_REMOVABLE)

# A statement may be erased when nothing uses it if inference found it has no effect,
# cannot throw and terminates (`IR_FLAGS_REMOVABLE`, and `terminates` for 1.11, whose
# flags never say so).
julia_removable(ir::IR, op::Op) =
    ir.op_flags[op.id] & REMOVABLE == REMOVABLE && terminates(ir, op)

function register_head!(head::Symbol, class::CodecClass; name::Symbol = head)
    k = register_kind!(:julia, name; operands = [VARIADIC], results = 1,
                       removable = julia_removable)
    CODECS[head] = Codec(k, class)
    HEAD_OF[k] = head
    return k
end

for head in (:call, :new, :splatnew, :foreigncall, :isdefined, :copyast,
             :throw_undef_if_not, :cfunction, :leave,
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
const K_JL_THE_EXCEPTION = Kind(:julia, :the_exception)
const K_JL_GC_PRESERVE_BEGIN = Kind(:julia, :gc_preserve_begin)

# `invoke` keeps its target (a `MethodInstance` or `CodeInstance`) as an attribute; its
# operands are the callee and the arguments. `invoke_modify` is the same shape.
const K_JL_INVOKE = register_kind!(:julia, :invoke; operands = [VARIADIC], results = 1,
                                   attributes = [:target => Any], removable = julia_removable)
const K_JL_INVOKE_MODIFY = register_kind!(:julia, :invoke_modify; operands = [VARIADIC],
                                          results = 1, attributes = [:target => Any],
                                          removable = julia_removable)

# `PiNode`: the value, refined to the `type` attribute.
const K_JL_PI = register_kind!(:julia, :pi; operands = [:value], results = 1,
                               attributes = [:type => Any], removable = julia_removable)

# A statement that is just a value: an `SSAValue`, `Argument`, `GlobalRef` (a read of
# the global) or literal in statement position, including the `nothing` of a deleted
# statement.
const K_JL_VALUE = register_kind!(:julia, :value; operands = [:value], results = 1,
                                  removable = julia_removable)

# Exception handling, in unstructured form until structured lifting replaces it.
# `upsilon` writes the value (or nothing) that a `phic` in a handler reads; the `phic`
# names its upsilons by token, since they need not dominate it.
const K_JL_UPSILON = register_kind!(:julia, :upsilon; operands = [Symbol("value...")],
                                    results = 1)
const K_JL_PHIC = register_kind!(:julia, :phic;
                                 operands = [OperandRole(:upsilons; variadic = true,
                                                         token = true)],
                                 results = 1)
# `pop_exception`: restores the exception stack to its depth when a handler was
# installed, naming by token the `enter` that installed it or, in structured form, the
# `try`. Julia saves that depth only for a handler, and the saved depth must be
# available where the pop runs: in `:cfg` form the enter's block dominates the pop's;
# in structured form the pop is inside the try's handler, where Julia's lowering puts
# it and the lifts keep it. (Julia would also find the depth after the try, but its
# lowering never pops there; a lift refuses a pop that the normal path reaches too.)
# That depends on where other operations are, so `verify` asks it of the layer
# (`layer_problems`), not of the kind.
function pop_problems(ir::IR, op::Op,
                      doms::Dict{Op, Dict{Region, Region}} = Dict{Op, Dict{Region, Region}}())
    os = operands(ir, op)
    length(os) == 1 && istoken(os[1]) || return ["it names no enter or try"]
    t = token(os[1])
    isalive(ir, t) || return String[]       # the structural verifier reports it
    k = ir.op_kind[t.id]
    if k == K_JL_ENTER
        ir.op_nedges[t.id] == 2 || return ["it names an enter without a handler"]
        E = ir.op_parent[t.id]
        cfg = owner(ir, E)
        P = block_of(ir, op, cfg)
        P === nothing && return ["it is not in the cfg of the enter it names"]
        P != E && block_dominates(get!(() -> cfg_dominators(ir, cfg), doms, cfg), E, P) &&
            return String[]
        return ["the enter it names does not dominate it"]
    elseif k == K_TRY
        rs = regions(ir, t)
        length(rs) == 2 || return ["it names a try without a handler"]
        encloses(ir, rs[2], ir.op_parent[op.id]) && return String[]
        return ["it is not in the handler of the try it names"]
    end
    return ["it names $k, not an enter or try"]
end

# The block of `cfg` that `op` is in, possibly nested; `nothing` if it is not in one.
function block_of(ir::IR, op::Op, cfg::Union{Op, Nothing})
    cfg === nothing && return nothing
    r = ir.op_parent[op.id]
    while true
        o = owner(ir, r)
        o === nothing && return nothing
        o == cfg && return r
        r = ir.op_parent[o.id]
    end
end

const K_JL_POP_EXCEPTION = register_kind!(:julia, :pop_exception;
    operands = [OperandRole(:handler; token = true)], results = 1)
HEAD_OF[K_JL_POP_EXCEPTION] = :pop_exception

# `enter`: installs a handler and continues to its normal successor; the optional second
# edge is the handler, absent for an `enter` that only sets a scope. Its result is the
# token `leave` and `pop_exception` name.
const K_JL_ENTER = register_kind!(:julia, :enter; operands = [Symbol("scope...")],
                                  results = 1, terminator = EXPLICIT,
                                  edges = [EDGE_BLOCK, EDGE_BLOCK], min_edges = 1)
