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

# A statement may be erased when nothing uses it where Julia's own optimizer would erase
# it: inference's flags say it has no effect, cannot throw and, from 1.12, terminates
# (`IR_FLAGS_REMOVABLE`; inference on 1.11 records no termination, and its optimizer
# erases without it), and it does not end in `Union{}` (it would never return).
function julia_removable(ir::IR, op::Op)
    ir.op_flags[op.id] & REMOVABLE == REMOVABLE || return false
    return !any(v -> type(ir, v) === Union{}, results(ir, op))
end

# What a Julia statement does: removable from inference's flags, which saw the whole
# statement where it was, operands included; nothing else claimed. (`effects` adds what
# reading a binding operand does.)
julia_summary(ir::IR, op::Op) =
    (; removable = julia_removable(ir, op), speculatable = false, repeatable = false,
     memory = :write)

const STABLE = UInt32(CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_EFFECT_FREE)
const julia_unknown = (; removable = false, speculatable = false, repeatable = false,
                       memory = :write)

# What a call does. A call that is total, deterministic and independent of memory
# (`call_proof`: the callee, the number of arguments and the operand types prove it) on operands
# none of which is evaluated in place is removable (unless it is typed `Union{}`, so never
# returns), speculatable, repeatable and touches no memory, whoever made it: such a proof
# holds wherever the call runs, which imported flags do not (they may rest on a test that
# dominated the call). A bits-field read of an immutable object is speculatable too.
# Otherwise inference's flags answer: removable as for any statement, and consistency
# and effect-freedom say the call gives the same result for the same operands, without
# effects; a removable one of those touches no memory. (`effects` adds what evaluating a
# binding, a binding partition or an expression among the operands does.)
function julia_call_summary(ir::IR, op::Op)
    ir.ext isa JuliaInfo || return julia_unknown       # no facts: claim nothing
    p = call_proof(ir, op)
    proved = p != NO_PROOF && !evaluates(ir, op)
    if proved && p == TOTAL_CALL
        removable = !any(v -> type(ir, v) === Union{}, results(ir, op))
        return (; removable, speculatable = true, repeatable = true, memory = :none)
    end
    removable = julia_removable(ir, op)
    speculatable = proved                               # (a bits-field read)
    repeatable = ir.op_flags[op.id] & STABLE == STABLE
    memory = speculatable || repeatable && removable ? :none : :write
    return (; removable, speculatable, repeatable, memory)
end

# The `removable` field of `julia_call_summary`, which DCE asks of every call: inference's
# flags first, which answer for most imported calls without the proof.
summary_removable(::typeof(julia_call_summary), ir::IR, op::Op) =
    ir.ext isa JuliaInfo &&
    (julia_removable(ir, op) ||
     call_proof(ir, op) == TOTAL_CALL && !evaluates(ir, op) &&
     !any(v -> type(ir, v) === Union{}, results(ir, op)))

# A `pi` only refines its value's type, which rests on where it is: no memory, but never
# speculatable.
pi_summary(ir::IR, op::Op) = (; julia_summary(ir, op)..., memory = :none)

# A value statement is its value: no memory. One of a literal or a binding is the same
# object wherever and however often it runs (`effects` adds what reading a binding that
# is not data does: Julia 1.11 reads every global in a statement of its own); a copy of
# a value stays where it is.
function value_summary(ir::IR, op::Op)
    s = (; julia_summary(ir, op)..., memory = :none)
    isvalue(@inbounds words(ir, op)[1]) && return s
    return (; s..., speculatable = true, repeatable = true)
end

function register_head!(head::Symbol, class::CodecClass; name::Symbol = head,
                        operands = [VARIADIC], summary = julia_summary)
    k = register_kind!(:julia, name; operands, results = 1, summary)
    CODECS[head] = Codec(k, class)
    HEAD_OF[k] = head
    return k
end

# A call's operands are the function it calls (`callee`) and its arguments (`args`).
const CALL_ROLES = [:callee, VARIADIC]
register_head!(:call, OPERANDS; operands = CALL_ROLES, summary = julia_call_summary)
for head in (:new, :splatnew, :foreigncall, :isdefined, :copyast,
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
const K_JL_LATESTWORLD = Kind(:julia, :latestworld)

const K_JL_CALL = Kind(:julia, :call)
const K_JL_LEAVE = Kind(:julia, :leave)
const K_JL_THE_EXCEPTION = Kind(:julia, :the_exception)
const K_JL_GC_PRESERVE_BEGIN = Kind(:julia, :gc_preserve_begin)
const K_JL_GC_PRESERVE_END = Kind(:julia, :gc_preserve_end)
const K_JL_ISDEFINED = Kind(:julia, :isdefined)
const K_JL_THROW_UNDEF_IF_NOT = Kind(:julia, :throw_undef_if_not)
const K_JL_ASSIGN = Kind(:julia, :assign)

# `invoke` keeps its target (a `MethodInstance` or `CodeInstance`) as an attribute; its
# operands are those of a call. `invoke_modify` is the same shape.
const K_JL_INVOKE = register_kind!(:julia, :invoke; operands = CALL_ROLES, results = 1,
                                   attributes = [:target => Any],
                                   summary = julia_call_summary)
const K_JL_INVOKE_MODIFY = register_kind!(:julia, :invoke_modify; operands = CALL_ROLES,
                                          results = 1, attributes = [:target => Any],
                                          summary = julia_summary)

# `PiNode`: the value, refined to the `type` attribute.
const K_JL_PI = register_kind!(:julia, :pi; operands = [:value], results = 1,
                               attributes = [:type => Any], summary = pi_summary)

# A statement that is just a value: an `SSAValue`, `Argument`, `GlobalRef` (a read of
# the global) or literal in statement position, including the `nothing` of a deleted
# statement.
const K_JL_VALUE = register_kind!(:julia, :value; operands = [:value], results = 1,
                                  summary = value_summary)

const CHECK_BOOL_SUMMARY = (; removable = false, speculatable = false, repeatable = true,
                            memory = :none)

# `check_bool %c`: `c`, which must be a `Bool`; otherwise it throws the `TypeError` a
# Julia branch on `c` throws. The importer puts it in front of a `GotoIfNot` whose
# condition is not known to be a `Bool`, so that `core.if` and `core.condbr` never throw;
# export folds it back into the branch (see export.jl). What evaluating its operand does
# (reading a global, running an expression) `effects` adds.
const K_JL_CHECK_BOOL = register_kind!(:julia, :check_bool; operands = [:value], results = 1,
                                       summary = CHECK_BOOL_SUMMARY)

# Whether a branch on `cond` (an operand in its public form) cannot throw: a `Bool`
# literal, quoted or not, or a value whose type is within `Bool` (`Union{}`: one that is
# never computed). A global is read when the branch runs, which may throw whatever its
# declared type.
function is_bool_condition(ir::IR, @nospecialize(cond))
    if cond isa Value
        T = type(ir, cond)
        return T isa Type && T <: Bool
    end
    cond isa Literal || return false
    x = cond.value
    return (x isa QuoteNode ? x.value : x) isa Bool
end

# The Julia layer's rule for what `core.if`, `core.condbr` and `scf.condition` assume of
# their condition, since none of them throws (a `check_bool` before them does).
function condition_problems(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    if k == K_JL_CHECK_BOOL
        T = type(ir, only(results(ir, op)))
        T === Bool && return String[]
        return ["a check of a branch condition gives a $T, not a Bool"]
    end
    c = operand(ir, op, :cond)
    is_bool_condition(ir, c) && return String[]
    what = c isa Value ? "a $(type(ir, c))" : repr(c)
    return ["a branch on $what, not a Bool, may throw (`julia.check_bool` checks it first)"]
end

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
    length(os) == 1 && os[1] isa Token || return ["it names no enter or try"]
    t = os[1].op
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
        length(regions(ir, t)) == 2 || return ["it names a try without a handler"]
        encloses(ir, region(ir, t, :handler), ir.op_parent[op.id]) && return String[]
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
