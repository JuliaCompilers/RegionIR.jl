# Each ordinary Julia statement becomes one `julia` operation with one SSA
# result. Types, flags, call info and locations stay attached to that operation.
# Phis become block arguments. Control flow uses `core` terminators except
# for `EnterNode`, whose handler edge needs a separate kind.
#
# Each `Expr` head has a codec. For `OPERANDS` heads, `SSAValue` and `Argument`
# become uses, `GlobalRef` becomes a binding reference and other arguments stay
# literal, including any quotes. For `FIELDS` heads, every argument is literal.
# Import rejects unknown heads and references hidden in data fields. The list
# follows Julia's `VALID_EXPR_HEADS` and `is_relevant_expr`, excluding heads
# that appear only in lowered top-level code.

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

# Follow Julia's optimizer for unused statements. Inference must rule out effects
# and exceptions and, since Julia 1.12, prove termination. A statement typed
# `Union{}` never returns, so keep it even if the flags allow removal.
function julia_removable(ir::IR, op::Op)
    ir.op_flags[op.id] & REMOVABLE == REMOVABLE || return false
    return !any(v -> type(ir, v) === Union{}, results(ir, op))
end

# Inference determines removability at the original statement, including its
# operands. `effects` also accounts for reading binding operands.
julia_summary(ir::IR, op::Op) =
    (; removable = julia_removable(ir, op), speculatable = false, repeatable = false,
     memory = :write)

const STABLE = UInt32(CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_EFFECT_FREE)
const julia_unknown = (; removable = false, speculatable = false, repeatable = false,
                       memory = :write)

# Imported flags may depend on a dominating test. To speculate a call, prove
# safety from the callee, arity and operand types (`call_proof`) and rule out
# operands that Julia evaluates in place. A total, deterministic call independent
# of memory is repeatable. It is also removable unless its result has type
# `Union{}`. Reading a bits field of an immutable object is safe to speculate too.
#
# Otherwise use inference's flags. A consistent, effect-free call is repeatable.
# If it is also removable, treat it as independent of memory. `effects` accounts
# for evaluating bindings, binding partitions and expressions separately.
function julia_call_summary(ir::IR, op::Op)
    ir.ext isa JuliaInfo || return julia_unknown
    p = call_proof(ir, op)
    proved = p != NO_PROOF && !evaluates(ir, op)
    if proved && p == TOTAL_CALL
        removable = !any(v -> type(ir, v) === Union{}, results(ir, op))
        return (; removable, speculatable = true, repeatable = true, memory = :none)
    end
    removable = julia_removable(ir, op)
    speculatable = proved                               # Only a field read remains.
    repeatable = ir.op_flags[op.id] & STABLE == STABLE
    memory = speculatable || repeatable && removable ? :none : :write
    return (; removable, speculatable, repeatable, memory)
end

# DCE asks about every call. Checking the flags first avoids running
# `call_proof` for most imported calls.
summary_removable(::typeof(julia_call_summary), ir::IR, op::Op) =
    ir.ext isa JuliaInfo &&
    (julia_removable(ir, op) ||
     call_proof(ir, op) == TOTAL_CALL && !evaluates(ir, op) &&
     !any(v -> type(ir, v) === Union{}, results(ir, op)))

# A `pi` refines a type using facts that may hold only at this location.
pi_summary(ir::IR, op::Op) = (; julia_summary(ir, op)..., memory = :none)

# A value statement copies a value, evaluates a literal or reads a binding.
# Keep copies in place. For literals and bindings, `effects` accounts for
# evaluation at the use site, including Julia 1.11's standalone global reads.
function value_summary(ir::IR, op::Op)
    s = (; julia_summary(ir, op)..., memory = :none)
    isvalue(@inbounds words(ir, op)[1]) && return s
    return (; s..., speculatable = true, repeatable = true)
end

# Julia interprets references in unquoted expressions as code. A `QuoteNode`
# protects its contents, including a literal `SSAValue` or `Argument`.
function reference_problem(@nospecialize(x))
    if x isa Union{Core.SSAValue, Core.Argument}
        return "holds $(latest_string(x)) where no operand is declared"
    elseif x isa Union{Core.SlotNumber, Core.NewvarNode}
        return "holds $(latest_string(x)), which is not valid in IRCode"
    end
    return nothing
end

# Expressions can share subtrees or contain cycles. Visit each once.
function reference_problem(x::Expr)
    work = Expr[x]
    seen = Base.IdSet{Expr}()
    while !isempty(work)
        e = pop!(work)
        e in seen && continue
        push!(seen, e)
        for a in e.args
            if a isa Expr
                push!(work, a)
            else
                problem = reference_problem(a)
                problem === nothing || return problem
            end
        end
    end
    return nothing
end

# Data-only heads are copied verbatim on export. Check edited fields against
# the same restrictions as imported ones.
function has_literal_fields(k::Kind)
    head = get(HEAD_OF, k, nothing)
    codec = head === nothing ? nothing : get(CODECS, head, nothing)
    return codec !== nothing && codec.class == FIELDS
end

function field_problem(ir::IR, op::Op)
    for o in words(ir, op)
        isliteral(o) || return "$(kind(ir, op)) takes only literal fields"
        problem = reference_problem(literal(ir, o))
        problem === nothing || return problem
    end
    return nothing
end

function register_head!(head::Symbol, class::CodecClass; name::Symbol = head,
                        operands = [VARIADIC], summary = julia_summary)
    k = register_kind!(:julia, name; operands, results = 1, summary)
    CODECS[head] = Codec(k, class)
    HEAD_OF[k] = head
    return k
end

const CALL_ROLES = [:callee, VARIADIC]
register_head!(:call, OPERANDS; operands = CALL_ROLES, summary = julia_call_summary)
register_head!(:new, OPERANDS; operands = [:type, VARIADIC])
for head in (:splatnew, :foreigncall, :foreignglobal, :isdefined, :copyast,
             :throw_undef_if_not, :cfunction, :leave,
             :gc_preserve_begin, :gc_preserve_end, :new_opaque_closure)
    register_head!(head, OPERANDS)
end
# Julia 1.11 uses `global = value` where later versions call `setglobal!`.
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

# `invoke` and `invoke_modify` have the same operands as a call and store the
# target `MethodInstance` or `CodeInstance` as an attribute.
const K_JL_INVOKE = register_kind!(:julia, :invoke; operands = CALL_ROLES, results = 1,
                                   attributes = [:target => Any],
                                   summary = julia_call_summary)
const K_JL_INVOKE_MODIFY = register_kind!(:julia, :invoke_modify; operands = CALL_ROLES,
                                          results = 1, attributes = [:target => Any],
                                          summary = julia_summary)

const K_JL_PI = register_kind!(:julia, :pi; operands = [:value], results = 1,
                               attributes = [:type => Any], summary = pi_summary)

# An `SSAValue`, `Argument`, `GlobalRef` or literal can stand alone as a
# statement. This includes `nothing` left by a deleted statement.
const K_JL_VALUE = register_kind!(:julia, :value; operands = [:value], results = 1,
                                  summary = value_summary)

const CHECK_BOOL_SUMMARY = (; removable = false, speculatable = false, repeatable = true,
                            memory = :none)

# Insert `check_bool` before a `GotoIfNot` unless the condition is known to be
# a `Bool`. It returns the condition or throws Julia's usual branch `TypeError`,
# so `core.if` and `core.condbr` cannot throw. Export can fold the check back
# into the branch. `effects` accounts for evaluating the operand.
const K_JL_CHECK_BOOL = register_kind!(:julia, :check_bool; operands = [:value], results = 1,
                                       summary = CHECK_BOOL_SUMMARY)

# A quoted or unquoted `Bool` or a value typed within `Bool` is safe to branch
# on. This includes `Union{}`, which never produces a value. Reading a global
# can throw regardless of its declared type.
function is_bool_condition(ir::IR, @nospecialize(cond))
    if cond isa Value
        T = type(ir, cond)
        return T isa Type && T <: Bool
    end
    cond isa Literal || return false
    x = cond.value
    return (x isa QuoteNode ? x.value : x) isa Bool
end

# `core.if`, `core.condbr` and `scf.condition` rely on a preceding `check_bool`
# when the original condition could throw.
function condition_problems(ir::IR, op::Op)
    k = ir.op_kind[op.id]
    if k == K_JL_CHECK_BOOL
        T = type(ir, only(results(ir, op)))
        T === Bool && return String[]
        return ["a check of a branch condition gives a $T, not a Bool"]
    end
    c = operand(ir, op, :cond)
    # `operand_problems!` reports absent conditions.
    (c isa Absent || is_bool_condition(ir, c)) && return String[]
    what = c isa Value ? "a $(type(ir, c))" : repr(c)
    return ["a branch on $what, not a Bool, may throw (`julia.check_bool` checks it first)"]
end

# In `:cfg` form an `upsilon` stores a value or marks it undefined. A handler's
# `phic` refers to its upsilons by token because they need not dominate it.
const K_JL_UPSILON = register_kind!(:julia, :upsilon; operands = [Symbol("value...")],
                                    results = 1)
const K_JL_PHIC = register_kind!(:julia, :phic;
                                 operands = [OperandRole(:upsilons; variadic = true,
                                                         token = true)],
                                 results = 1)
# `pop_exception` restores the exception stack to its depth when Julia installed
# the handler. Its token names the `enter` or structured `try` that saved the
# depth. In `:cfg` form the `enter` block must dominate the pop's block. After
# lifting, the pop must be inside the handler, as in Julia's lowering. A lift
# rejects a pop reachable on the normal path even if the saved depth would
# still be available after the `try`. These checks depend on placement, so
# `layer_problems` runs them during verification.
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

# Find the block of `cfg` containing `op`, even when nested. Return `nothing`
# if `op` lies outside `cfg`.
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

# The first edge of `enter` leads to its normal successor. A second edge leads
# to the handler unless the operation only sets a scope. `leave` references
# the result and `pop_exception` names the operation by token.
const K_JL_ENTER = register_kind!(:julia, :enter; operands = [Symbol("scope...")],
                                  results = 1, terminator = EXPLICIT,
                                  edges = [EDGE_BLOCK, EDGE_BLOCK], min_edges = 1)
