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
# in structured form the pop is inside the try's handler or after the try. That depends
# on where other operations are, so `verify` asks it of the layer (`layer_problems`),
# not of the kind.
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
        length(regions(ir, t)) == 2 || return ["it names a try without a handler"]
        pops_after(ir, t, op) && return String[]
        return ["it is neither in the handler of the try it names nor after it"]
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

# Whether `op` is inside the handler of `t`, or runs only after `t` ran: `t` comes
# first in the innermost region that holds both, and from `t` out to there, each region
# it is in is left only after `t` (nothing before it leaves the region, `continue` back
# into it aside) and completes its owner only through that region (the owner does not
# complete on entry, and its other regions do not complete it). That is dominance in
# the exported code.
function pops_after(ir::IR, t::Op, op::Op)
    h = regions(ir, t)[2]
    encloses(ir, h, ir.op_parent[op.id]) && return true
    x = t
    r = ir.op_parent[t.id]
    while !encloses(ir, r, ir.op_parent[op.id])
        before_leaves(ir, r, x) && return false
        o = owner(ir, r)
        o === nothing && return false
        completes_only_through(ir, o, r) || return false
        x = o
        r = ir.op_parent[o.id]
    end
    a = op
    while ir.op_parent[a.id] != r
        a = owner(ir, ir.op_parent[a.id])
    end
    return a != x && order(ir, x) < order(ir, a)
end

# Whether `o` completes only after its region `r` ran.
function completes_only_through(ir::IR, o::Op, r::Region)
    ir.op_kind[o.id] == K_CFG && return false
    completion(o) in entry_successors(ir, o) && return false
    for r2 in regions(ir, o)
        r2 == r && continue
        completes = false
        t2 = terminator(ir, r2)
        t2 !== nothing && !isexplicit(ir, t2) && completion(o) in region_successors(ir, o, r2) &&
            (completes = true)
        walk(ir, r2) do z
            isterminator(ir.op_kind[z.id]) && isexplicit(ir, z) &&
                any(e -> target(ir, e) == completion(o), edges(ir, z)) && (completes = true)
        end
        completes && return false
    end
    return true
end

# Whether an operation before `x` in region `r` can leave `r`.
function before_leaves(ir::IR, r::Region, x::Op)
    for y in ops(ir, r)
        y == x && return false
        leaves_region(ir, r, y) && return true
    end
    return false
end

# Whether `y`, in region `r`, or a terminator inside it transfers out of `r`, other than
# by a `continue` into `r`.
function leaves_region(ir::IR, r::Region, y::Op)
    out = false
    function check(z)
        isterminator(ir.op_kind[z.id]) && isexplicit(ir, z) || return
        for e in edges(ir, z)
            tg = target(ir, e)
            inside = isentry(tg) ? encloses(ir, r, entry_region(tg)) :
                     iscompletion(tg) ? encloses(ir, r, ir.op_parent[completed_op(tg).id]) :
                     false
            inside || (out = true)
        end
    end
    check(y)
    foreach(sub -> walk(check, ir, sub), regions(ir, y))
    return out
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
