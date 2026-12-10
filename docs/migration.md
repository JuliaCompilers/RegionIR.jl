# Migrating from IRStructurizer

This page is for the author of a compiler that reads or edits IRStructurizer's
`StructuredIRCode` and moves to RegionIR. It gives the name table for IRStructurizer 0.6
and 0.8, then before and after code from the four consumers that were ported (cuTile,
WasmCodegen, IRON and SynchJulia, each on a local branch), and ends with what the new
form costs.

## What changes

IRStructurizer hands a consumer a tree of Julia objects: a `Block` holds statements
(`Expr`, `PiNode`, ...) keyed by their SSA index and nested op structs (`IfOp`, `ForOp`,
`WhileOp`, `LoopOp`, `TryOp`), and ends in a terminator struct (`YieldOp`, `ContinueOp`,
`BreakOp`, `ConditionOp`, `LeaveOp`, `ReturnNode`). A value is an `SSAValue`, an
`Argument` or a `BlockArgument`, three namespaces, and a literal sits among them
untagged. An op with several results has one SSA value of a `Tuple` type, read back
with `getfield`.

RegionIR hands it an `IR` and three handles, `Op`, `Value` and `Region`, that mean
something only together with that `IR` and are read through functions:

- Every operation, terminators included, is an `Op` with a kind (`k"core.if"`,
  `k"scf.for"`, `k"julia.call"`; the catalog is [kinds.md](kinds.md)). Its operands and
  regions are read by the role names its kind declares (`operand(ir, op, :cond)`,
  `region(ir, op, :then)`), not by field or position.
- There is one kind of value. A function argument is an argument of the root region
  `ROOT`, a loop-carried value an argument of the loop's body region, a result of an `if`
  or a loop a result of that operation. An operation has one result per value it gives,
  so there is no tuple and no `getfield` to undo.
- An operand is one of five forms: a `Value`, a `Literal` (an object, tagged), a
  `GlobalRef` (a read of a global), `Absent()` or a `Token`. `Absent` replaces `Undef`,
  and it means something narrower: the path supplies no definition, so a consumer may
  not read it as "any value of the type" (see [emitters.md](emitters.md)).
- Under the default profile, `:exits`, a `break` or `continue` names the operation it
  leaves or re-enters and a `return` may appear anywhere. IRStructurizer's single-exit
  form is the profile `:single_exit`, which is what a consumer that needs MLIR's
  structured control flow asks for (`structurize(code; profile = :single_exit)`);
  the profiles, import, export and counted loops are in [julia.md](julia.md).
- Edits go through functions that keep the use index and the order current
  (`insert!`, `replace!`, `erase!`, `replace_uses!`, ...; [passes.md](passes.md)), and
  `verify` checks the result. A dialect of the consumer's own operations is registered
  with `register_kind!` ([dialects.md](dialects.md)).

Nothing is exported. The examples below use `import RegionIR as R` and
`using RegionIR: @k_str`; cuTile's and WasmCodegen's ports use the same `R` alias.

```julia
import RegionIR as R
using RegionIR: @k_str
import IRStructurizer as IS
```

## The names

Every name IRStructurizer 0.8.1 exports, and the unexported ones the four consumers
used. "Used by" names the bases that used it (cuTile, WasmCodegen, IRON, SynchJulia;
cuTile and SynchJulia also loaded every export with `using IRStructurizer`). Every name
is in 0.6.5 and 0.8.1 unless the version column says otherwise. In the RegionIR column,
`ir` is the `IR`, `op` an `Op`, `r` a `Region`, `v` a `Value`; names are qualified as
`R.`, except `insert!` and `parent`, which extend Base's functions.

| IRStructurizer | Version | Used by | RegionIR |
|---|---|---|---|
| `code_structured(f, tt; validate, exceptions)` | `exceptions` 0.8 | IRON | `R.code_structured(f, tt; profile, promote)`; the default profile is `:exits`, so ask for `:single_exit` for IRStructurizer's form; exception handling always becomes `core.try`, or a `R.LiftError` |
| `StructuredIRCode(ir; validate, promote, exceptions)` | `exceptions` 0.8 | WasmCodegen | `R.structurize(code; profile, promote)`, which verifies its result; `promote` defaults to true for `:single_exit` only |
| `IRCode(sci)` | | | `Core.Compiler.IRCode(ir)`, after `R.expand_loops!(ir)` if it holds `scf` loops ([julia.md](julia.md)) |
| `sci.entry` | | | `R.ROOT`, the function's region |
| `sci.argtypes`, `sci.sptypes`, `sci.valid_worlds` | | | `R.julia_info(ir).argtypes`, `.sptypes`, `.valid_worlds` |
| `Block`, `eachblock(sci)`, `blocks(op)` | | all but `eachblock`: IRON only | `R.Region`; `R.regions(ir, op)`, or one by the role its kind names (`R.region(ir, op, :then)`); every region: `R.ROOT` and the `R.regions` of each operation `R.walk` visits |
| `findblock(sci, inst)`, `parent(block)` | | | `parent(ir, op)`, the region `op` is in; `R.owner(ir, r)`, the operation that owns `r` |
| `arguments(block)`, `new_block_arg!(block, T)` | | IRON | `R.arguments(ir, r)`; `R.add_input!(ir, R.entry(r), T; value = src -> x)`, which also feeds every transfer into `r` |
| `terminator(block)`, `terminator!(block, t)` | | IRON | `R.terminator(ir, r)`; `R.replace!(ir, R.terminator(ir, r), kind, operands...; edges)` |
| `Instruction`, `instructions(block)` | | WasmCodegen, IRON | `R.Op`; `R.ops(ir, r)`, which ends with the terminator |
| `inst[:stmt]`, `inst[:type]`, `inst[:flag]` | | IRON | `R.kind(ir, op)`, and for an `Expr`-based emitter `R.statement(ir, op)`; `R.type(ir, R.result(ir, op))`; `R.flags(ir, op)` |
| `inst.ssa_idx`, `ssavalue(inst)`, `SSAValue(inst)` | `ssavalue` 0.8, `SSAValue(inst)` 0.6 | IRON | `R.result(ir, op)`, the operation's one result (`R.results(ir, op)` for any number) |
| `SSAMap`, `IRValue` | | SynchJulia | no equivalent: storage is private; an operand is `R.Value`, `R.Literal`, `GlobalRef`, `R.Absent` or `R.Token` |
| `SSAValue`, `Argument`, `BlockArgument` | | all | `R.Value`; `Core.Argument(i)` is `R.arguments(ir, R.ROOT)[i]`; `R.def(ir, v)` says which (`ResultOf` with `.op`, `.k`; `ArgumentOf` with `.region`, `.k`) |
| a raw literal operand | | | `R.Literal(x)`, with `.value`; a `GlobalRef` operand is a read of the global, a quoted one a `Literal` |
| `Undef(T)` | | cuTile, WasmCodegen, SynchJulia | `R.Absent()`: this path defines nothing for the slot, which is not "any value of `T`" ([emitters.md](emitters.md)) |
| `value_type(block, x)`, `value_type(inst)` | | IRON, SynchJulia | `R.type(ir, v)` for a value; `R.operand_type(ir, x)` for any operand |
| `ControlFlowOp`, `stmt isa IfOp` ... | | cuTile, WasmCodegen, SynchJulia | `R.ownsregions(R.kind(ir, op))`; `R.kind(ir, op) == k"core.if"` |
| `IfOp`: `.condition`, `.then_region`, `.else_region` | | all | `k"core.if"`: `R.operand(ir, op, :cond)`, `R.region(ir, op, :then)`, `R.region(ir, op, :else)` |
| `ForOp`: `.lower`, `.upper`, `.step`, `.iv_arg`, `.body`, `.init_values` | | cuTile, IRON, SynchJulia | `k"scf.for"`: roles `:lower`, `:upper`, `:step`, `:init` and region `:body`, whose first argument is the induction variable; `R.attributes(ir, op).inclusive` says whether `:upper` is visited (IRStructurizer's upper bound is exclusive); `R.exclusive_loops!` makes every one exclusive and signed |
| `WhileOp`: `.before`, `.after`, `.init_values` | | cuTile, SynchJulia | `k"scf.while"`: role `:init`, regions `:before` and `:after` |
| `LoopOp`: `.body`, `.init_values` | | cuTile, WasmCodegen, SynchJulia | `k"core.loop"`: role `:init`, region `:body` |
| `TryOp`: `.body`, `.handler`, `.upsilons`, `.scope` | 0.8 | WasmCodegen | `k"core.try"`: regions `:body` and, if `length(R.regions(ir, op)) == 2`, `:handler`; `R.operands(ir, op, :scope)`; values reach the handler through cells (`core.cell`, `cell_set`, `cell_get`, `R.cell_content`), not upsilon lists ([kinds.md](kinds.md)) |
| `YieldOp` | | cuTile, WasmCodegen, SynchJulia | `k"core.yield"` with `R.operands(ir, op, :values)`, to the owner of its region |
| `ContinueOp`, `BreakOp` | | cuTile, WasmCodegen, SynchJulia | `k"core.continue"`, `k"core.break"`: `e = only(R.edges(ir, op))`, `R.target(ir, e)` (the entry of a loop's body, the completion of an operation), `R.owner(ir, R.target(ir, e))`, `R.arguments(ir, e)` |
| `ConditionOp`: `.condition`, `.args` | | cuTile, SynchJulia | `k"scf.condition"`: `R.operand(ir, op, :cond)`, `R.operands(ir, op, :payload)` |
| `LeaveOp` | 0.8 | WasmCodegen | no kind of its own: any transfer out of a try's body (a `yield` or `break` completing the try, or an exit further out) leaves it; `R.left_trys(ir, e)` lists the trys an edge leaves |
| `ReturnNode(v)`, `ReturnNode()` | | cuTile, WasmCodegen, SynchJulia | `k"core.return"` with `R.operand(ir, op, :value)`; `k"core.unreachable"` |
| `operands(term)`, `operands(op)`, `operands(block, inst)` | | cuTile, WasmCodegen, IRON | `R.operands(ir, op)`, or by role: `R.operand(ir, op, :cond)`, `R.operands(ir, op, :values)`; the arguments a `break` or `continue` carries are its edge's, `R.arguments(ir, e)` |
| `getfield(%op, i)` of an op's tuple | | all | `R.results(ir, op)[i]`: an operation has as many results as it yields |
| `carries(op)`, `init_value(c)`, `body_arg(c)`, `after_arg(c)`, `term_value(c, t)` | | SynchJulia | `R.operands(ir, op, :init)`; `R.arguments(ir, body)` (of an `scf.for` without its first); `R.arguments(ir, R.region(ir, op, :after))`; what a transfer passes: `R.operand(ir, tr.inputs[k])` for `tr` in `R.incoming(ir, R.entry(body))`, where `tr.inputs[k]` is `nothing` for a slot the owner produces (an `scf.for` counter) |
| `init_value!(c, x)`, `term_value!(c, t, x)` | | | `R.setoperand!(ir, use, x)` with `use = tr.inputs[k]` |
| `push!(carries(op), init, T)`, `filter!`/`deleteat!` on carries | | cuTile | `R.add_carry!` (`scf.for`), `R.add_payload!` (`scf.while`), `R.add_input!`, or `R.add_loop_state!` for any loop; `R.erase!(ir, ops; inputs)`, or `R.dce!` |
| `reachable_terminators(block)` | | SynchJulia | `R.incoming(ir, R.entry(body))` and `R.incoming(ir, R.completion(op))`, or `R.transfers(ir)` grouped by `tr.target`: every transfer that can reach the target, the owner's own (entering, a counted loop skipping its body) included |
| `walk(f, root; order)` | | | `R.walk(f, ir[, r])`, preorder |
| `insert_before!`, `insert_after!` | | cuTile | `insert!(ir, R.before(op), kind, operands...; types)`, `R.after(op)`, `R.at_start(r)`, `R.at_end(r)` |
| `move_before!`, `move_after!` | | | `R.move!(ir, op, R.before(other))` |
| `delete!(block, inst)` | | | `R.erase!(ir, op)`, or `R.replace!(ir, op => values)` to forward its results first |
| `uses(block)`, `UseIndex`, `uses(block, v)`, `users` | | IRON | `R.uses(ir, v)`, `R.users(ir, v)`, `R.nuses(ir, v)`: an index built on the first query and kept current by every edit |
| `walk_uses!`, `IndexedUseRef`, `UseRef` | | cuTile | `R.uses(ir, v)` gives `R.Use`s; `R.operand(ir, use)`, `R.setoperand!(ir, use, x)` |
| `replace_uses!(block, old, new)` | | cuTile | `R.replace_uses!(ir, old => new, ...)` |
| `def(root, ssa)`, `defs(root)` | | | `R.def(ir, v)`, `R.defining_op(ir, v)` |
| `is_defined_outside(v, op)` | | | `!any(r -> R.encloses(ir, r, R.def_region(ir, v)), R.regions(ir, op))` |
| `resolve_call(block, inst)`, `iscall`, `callee`, `callargs` | | IRON | for a `julia.call`, `julia.invoke` or `julia.invoke_modify`: `R.callee(ir, op)` (`Some(f)`, or `nothing` when the function is not known, as for any other kind) and `R.operands(ir, op, :args)`; the operand naming the function is `R.operand(ir, op, :callee)` |
| `const_value(sci, x)` | | cuTile | `R.known_constant(ir, x)` |
| `source_location(sci, inst)`, `SourceLocation` | | cuTile, SynchJulia | `R.source_location(ir, op)`, a vector of `R.SourceLocation` (`method`, `file`, `line`), outermost first |
| `validate_scf`, `validate_no_phis`, `validate_terminators` | | WasmCodegen | `R.verify(ir; profile)` |
| `UnstructuredControlFlowError` | | | `R.LiftError` from `structurize`, `R.ImportError` from import; `verify` throws a `VerifierError` |

## Before and after, from the ports

Each pair below distills a piece of one port to something that runs on a small function
defined here: the same names and the same shape as the consumer's code, with the
consumer's target replaced by Julia code that the example then runs. Where both sides
can compute the same answer, the block checks that they do.

### IRON: an emitter for `scf.for`, `scf.if` and calls

IRON (`src/compiler/compiler.jl`, base `34b4b04` on IRStructurizer 0.6.5, port
`8fe185d`) lowers a kernel op by op into MLIR: `emit_block!` (base lines 352-364, port
376-397) dispatches on the statement, `emit_for!` (397-416, port 435-453) and `emit_if!`
(418-442, port 455-475) build a region per body, and `emit_call!` (267-350, port
277-374) maps a call to an `arith` operation. Here the target is a Julia expression
instead of MLIR: `scf_for` and `scf_if` below stand in for `scf.for_` and `scf.if_`, and
a value maps to a symbol instead of an MLIR value.

```julia
# The stand-ins for MLIR's builders: an `scf.for` whose upper bound is exclusive and an
# `scf.if`, each giving its results as a tuple bound to a fresh symbol.
function scf_for(lower, upper, step, inits, args, body, yields)
    iv, carries = args[1], args[2:end]
    res = gensym(:for)
    quote
        ($(carries...),) = ($(inits...),)
        $iv = $lower
        while $iv < $upper
            $(body...)
            ($(carries...),) = ($(yields...),)
            $iv += $step
        end
        $res = ($(carries...),)
    end, res
end

function scf_if(cond, then_body, then_yields, else_body, else_yields)
    res = gensym(:if)
    :($res = if $cond
        $(then_body...)
        ($(then_yields...),)
    else
        $(else_body...)
        ($(else_yields...),)
    end), res
end

function scale_sum(x::Int, n::Int)
    s = 0
    for i in 1:n
        if i > 2
            s += x * i
        end
    end
    return s
end
```

Before, on IRStructurizer. A `ForOp` keeps its bounds, initial values, body and
induction variable in fields; the induction variable is not among the body's arguments.
An `IfOp` or a `ForOp` has one SSA value, a tuple, so `values` maps it to the operation
and a `getfield` call selects a result. `uses` gives the use index that lets the emitter
skip dead arithmetic.

```julia
struct KernelContext
    values::Dict{Any, Any}
    used::IS.UseIndex
end
Base.copy(kc::KernelContext) = KernelContext(copy(kc.values), kc.used)

lookup!(kc::KernelContext, v) = haskey(kc.values, v) ? kc.values[v] : v

function emit_call!(kc::KernelContext, block, jblock, inst)
    resolved = IS.resolve_call(jblock, inst)
    resolved === nothing && return nothing
    fn, ops = resolved
    ssa = IS.SSAValue(inst[:ssa_idx])
    if fn === Core.getfield || fn === Base.getfield
        source = kc.values[ops[1]]
        kc.values[ssa] = :($source[$(ops[2])])
        return nothing
    end
    haskey(kc.used, ssa) || return nothing
    v = gensym(:v)
    push!(block, :($v = $fn($((lookup!(kc, o) for o in ops)...))))
    kc.values[ssa] = v
    return nothing
end

function emit_block!(kc::KernelContext, block, jblock)
    for inst in IS.instructions(jblock)
        stmt = inst[:stmt]
        if stmt isa IS.ForOp
            emit_for!(kc, block, stmt, inst)
        elseif stmt isa IS.IfOp
            emit_if!(kc, block, stmt, inst)
        elseif IS.iscall(inst)
            emit_call!(kc, block, jblock, inst)
        end
    end
end

function build_body!(kc::KernelContext, jbody; extra_args = [])
    args = Any[extra_args; IS.arguments(jbody)]
    syms = [gensym(:arg) for _ in args]
    inner = copy(kc)
    for (a, s) in zip(args, syms)
        inner.values[a] = s
    end
    block = Any[]
    emit_block!(inner, block, jbody)
    return block, syms, inner
end

emit_yield!(kc::KernelContext, jbody) =
    Any[lookup!(kc, v) for v in IS.operands(IS.terminator(jbody))]

function emit_for!(kc::KernelContext, block, forop, inst)
    lower, upper, step = (lookup!(kc, x) for x in (forop.lower, forop.upper, forop.step))
    inits = Any[lookup!(kc, v) for v in forop.init_values]
    body, args, inner = build_body!(kc, forop.body; extra_args = [forop.iv_arg])
    ex, res = scf_for(lower, upper, step, inits, args, body, emit_yield!(inner, forop.body))
    push!(block, ex)
    kc.values[IS.SSAValue(inst[:ssa_idx])] = res
end

function emit_if!(kc::KernelContext, block, ifop, inst)
    cond = lookup!(kc, only(IS.operands(ifop)))
    then_r, else_r = IS.blocks(ifop)
    then_body, _, then_kc = build_body!(kc, then_r)
    else_body, _, else_kc = build_body!(kc, else_r)
    ex, res = scf_if(cond, then_body, emit_yield!(then_kc, then_r),
                     else_body, emit_yield!(else_kc, else_r))
    push!(block, ex)
    kc.values[IS.SSAValue(inst[:ssa_idx])] = res
end

function compile_kernel(f, argtypes)
    sci, rettype = only(IS.code_structured(f, argtypes))
    entry = first(IS.eachblock(sci))
    kc = KernelContext(Dict{Any, Any}(), IS.uses(entry))
    params = [gensym(:p) for _ in argtypes.parameters]
    for (i, p) in enumerate(params)
        kc.values[Core.Argument(i + 1)] = p    # Argument(1) is the function itself
    end
    block = Any[]
    emit_block!(kc, block, entry)
    push!(block, :(return $(lookup!(kc, IS.terminator(entry).val))))
    return Core.eval(@__MODULE__, :(($(params...),) -> $(Expr(:block, block...))))
end
```

After, on RegionIR. `code_structured` asks for the single-exit profile, which is what
IRStructurizer made; `exclusive_loops!` makes every `scf.for` exclusive and signed, as
MLIR's is; `dce!` removes what nothing uses, including the results that a path leaves
`Absent` (the counter of an empty range), which `scf.yield` could not express. The
emitter then reads the parts of each operation by role: `:lower`, `:upper`, `:step`,
`:init` and `:body` of an `scf.for`, whose body's first argument is its induction
variable, `:cond`, `:then` and `:else` of an `if`, `:args` of a call, whose function
`callee` knows. Results are values of their own (`bind_results!`), so there is no
`getfield` case and no use index.

```julia
struct RKernelContext
    ir::R.IR
    values::Dict{R.Value, Any}
end
Base.copy(kc::RKernelContext) = RKernelContext(kc.ir, copy(kc.values))

# An operand as the emitter reads it: a value, or the constant a literal or a constant
# global stands for.
function julia_operand(ir::R.IR, o)
    o isa R.Value && return o
    o isa R.Absent && error("a value that is undefined on some path")
    c = R.known_constant(ir, o)
    c === nothing && error("cannot lower the operand $o")
    return something(c)
end

lookup!(kc::RKernelContext, v) = v isa R.Value ? kc.values[v] : v

function emit_call!(kc::RKernelContext, block, op::R.Op)
    ir = kc.ir
    c = R.callee(ir, op)
    c === nothing && error("a call whose function is not known when compiling")
    fn = something(c)
    ops = Any[julia_operand(ir, o) for o in R.operands(ir, op, :args)]
    v = gensym(:v)
    push!(block, :($v = $fn($((lookup!(kc, o) for o in ops)...))))
    kc.values[R.result(ir, op)] = v
    return nothing
end

function emit_block!(kc::RKernelContext, block, r::R.Region)
    ir = kc.ir
    for op in R.ops(ir, r)
        k = R.kind(ir, op)
        if k == k"scf.for"
            emit_for!(kc, block, op)
        elseif k == k"core.if"
            emit_if!(kc, block, op)
        elseif k == k"julia.call" || k == k"julia.invoke"
            emit_call!(kc, block, op)
        elseif R.ownsregions(k)
            error("no lowering for $k (a loop that is not a counted `for`)")
        elseif !R.isterminator(k)
            error("no lowering for $k")
        end
    end
end

function build_body!(kc::RKernelContext, r::R.Region)
    syms = [gensym(:arg) for _ in R.arguments(kc.ir, r)]
    inner = copy(kc)
    for (a, s) in zip(R.arguments(kc.ir, r), syms)
        inner.values[a] = s
    end
    block = Any[]
    emit_block!(inner, block, r)
    return block, syms, inner
end

function emit_yield!(kc::RKernelContext, r::R.Region)
    ir = kc.ir
    term = R.terminator(ir, r)
    R.kind(ir, term) == k"core.yield" || error("no lowering for $(R.kind(ir, term))")
    return Any[lookup!(kc, julia_operand(ir, o)) for o in R.operands(ir, term, :values)]
end

function bind_results!(kc::RKernelContext, op::R.Op, res)
    for (i, v) in enumerate(R.results(kc.ir, op))
        kc.values[v] = :($res[$i])
    end
end

function emit_for!(kc::RKernelContext, block, op::R.Op)
    ir = kc.ir
    R.attributes(ir, op).inclusive && error("an inclusive scf.for")
    bound(role) = lookup!(kc, julia_operand(ir, R.operand(ir, op, role)))
    inits = Any[lookup!(kc, julia_operand(ir, o)) for o in R.operands(ir, op, :init)]
    r = R.region(ir, op, :body)
    body, args, inner = build_body!(kc, r)
    ex, res = scf_for(bound(:lower), bound(:upper), bound(:step), inits, args, body,
                      emit_yield!(inner, r))
    push!(block, ex)
    bind_results!(kc, op, res)
end

function emit_if!(kc::RKernelContext, block, op::R.Op)
    ir = kc.ir
    cond = lookup!(kc, julia_operand(ir, R.operand(ir, op, :cond)))
    then_r, else_r = R.region(ir, op, :then), R.region(ir, op, :else)
    then_body, _, then_kc = build_body!(kc, then_r)
    else_body, _, else_kc = build_body!(kc, else_r)
    ex, res = scf_if(cond, then_body, emit_yield!(then_kc, then_r),
                     else_body, emit_yield!(else_kc, else_r))
    push!(block, ex)
    bind_results!(kc, op, res)
end

function compile_kernel_regionir(f, argtypes)
    ir, rettype = only(R.code_structured(f, argtypes; profile = :single_exit))
    R.exclusive_loops!(ir)
    R.dce!(ir)
    kc = RKernelContext(ir, Dict{R.Value, Any}())
    params = R.arguments(ir, R.ROOT)    # the first is the function itself
    syms = [gensym(:p) for _ in 2:length(params)]
    for (i, p) in enumerate(syms)
        kc.values[params[i + 1]] = p
    end
    block = Any[]
    emit_block!(kc, block, R.ROOT)
    ret = R.operand(ir, R.terminator(ir, R.ROOT), :value)
    push!(block, :(return $(lookup!(kc, julia_operand(ir, ret)))))
    return Core.eval(@__MODULE__, :(($(syms...),) -> $(Expr(:block, block...))))
end
```

Both emitters compile `scale_sum`, and both results compute what it does, on empty
ranges too:

```julia
before = compile_kernel(scale_sum, Tuple{Int, Int})
after = compile_kernel_regionir(scale_sum, Tuple{Int, Int})
for (x, n) in ((3, -1), (3, 0), (3, 2), (3, 10), (-7, 100))
    @assert before(x, n) == after(x, n) == scale_sum(x, n)
end
```

The names IRON's base uses (`code_structured`, `eachblock`, `instructions`, `iscall`,
`resolve_call`, `ForOp`, `IfOp`, `blocks`, `arguments`, `terminator`, `operands`, `uses`,
`value_type`) are the same in IRStructurizer 0.6.5 and 0.8.1 (`src/ir/blocks.jl`,
`carries.jl` and `inspect.jl`'s call helpers did not change between the two), which is
why the before block runs under 0.8 here.

### WasmCodegen: exits as branches to labels

WasmCodegen (`src/emit.jl`, base `96b6a64` on IRStructurizer 0.8.1, port `5334d97`)
gives every value a Wasm local and every structured operation a label: a loop is
`block $exit (loop $cont ... end) end`, an `if` is `if ... else ... end`, and leaving one
is a `br` to its label after the values are assigned to the target's locals
(`assign_all!`, base lines 394-420, port 404-430). The base reads IRStructurizer's
single-exit form without loop promotion (`structurize`, base 238-245) and finds where
a terminator goes from stacks of the enclosing loops and `if`s (`emit_terminator!`,
base 354-388; `emit_cfop!` for `IfOp` 506-550 and `LoopOp` 1060-1075). The port takes
the `:exits` form (port 246), where a `break` names the operation it completes and a
`return` stays where it is, and reads the destination off the terminator's edge
(`emit_terminator!`, port 370-398; `emit_if!`, `emit_block!`, `emit_loop!`, 578-650).
Here the target is Julia code with `@goto` and `@label` in place of `br` and Wasm's
labels. Both sides emit a call through its resolved function (`IS.resolve_call`,
`R.callee`) rather than through the callee operand of the statement: from Julia 1.14
that operand can be a frozen binding partition, which `R.statement` passes on as it
found it.

```julia
label() = gensym(:L)
goto(l) = Expr(:symbolicgoto, l)
mark(l) = Expr(:symboliclabel, l)

# New locals, which start out holding a value as Wasm's do: a result that one path leaves
# unassigned is then read harmlessly where it is copied on.
function new_locals!(code, n, base)
    ls = [gensym(base) for _ in 1:n]
    foreach(l -> push!(code, :($l = nothing)), ls)
    return ls
end

function first_square_above(v::Int, n::Int)
    for i in 1:n
        if i * i > v
            return i
        end
    end
    return -1
end
```

Before, on IRStructurizer. Values come in three namespaces (`SSAValue`, `Argument`,
`BlockArgument`) and an undefined input is `Undef`; an `IfOp`'s results are one tuple
value that `getfield` reads. A `ContinueOp` or `BreakOp` goes to the innermost loop, a
`YieldOp` to the innermost `if`, so the emitter keeps both on stacks.

```julia
mutable struct FnCtx
    vals::Dict{Any, Any}              # SSAValue, Argument, BlockArgument => local
    yields::Vector{Vector{Symbol}}    # the results of the enclosing `if`s
    loops::Vector{NamedTuple}         # the enclosing loops: exit, cont, carries, results
    code::Vector{Any}
end

function operand(fc::FnCtx, @nospecialize(x))
    x isa Union{Core.SSAValue, Core.Argument, IS.BlockArgument} && return fc.vals[x]
    x isa IS.Undef && error("a use of an undefined value")
    return x isa Union{Number, Nothing, GlobalRef} ? x : QuoteNode(x)
end

function assign_all!(fc::FnCtx, dsts, vals)
    pairs = [(d, v) for (d, v) in zip(dsts, vals) if !(v isa IS.Undef)]
    isempty(pairs) && return
    push!(fc.code, :(($(first.(pairs)...),) = ($((operand(fc, v) for (_, v) in pairs)...),)))
end

function emit_block!(fc::FnCtx, block)
    for inst in IS.instructions(block)
        stmt = inst[:stmt]
        ssa = Core.SSAValue(inst.ssa_idx)
        call = IS.resolve_call(block, inst)
        if stmt isa IS.ControlFlowOp
            fc.vals[ssa] = emit_cfop!(fc, stmt, inst[:type])
        elseif call !== nothing && call[1] === getfield && get(fc.vals, call[2][1], nothing) isa Vector
            fc.vals[ssa] = fc.vals[call[2][1]][call[2][2]]    # a result of an if or a loop
        else
            fc.vals[ssa] = gensym(:v)
            code = call === nothing ? operand(fc, stmt) :
                   Expr(:call, call[1], (operand(fc, x) for x in call[2])...)
            push!(fc.code, :($(fc.vals[ssa]) = $code))
        end
    end
    emit_terminator!(fc, IS.terminator(block))
end

function emit_terminator!(fc::FnCtx, @nospecialize(term))
    if term isa Core.ReturnNode
        push!(fc.code, isdefined(term, :val) ? :(return $(operand(fc, term.val))) :
                                               :(error("unreachable")))
    elseif term isa IS.YieldOp
        assign_all!(fc, fc.yields[end], term.values)
    elseif term isa IS.ContinueOp
        lt = fc.loops[end]
        assign_all!(fc, lt.carries, term.values)
        push!(fc.code, goto(lt.cont))
    elseif term isa IS.BreakOp
        lt = fc.loops[end]
        assign_all!(fc, lt.results, term.values)
        push!(fc.code, goto(lt.exit))
    elseif term !== nothing     # nothing: the block's last statement does not return
        error("the terminator $(typeof(term))")
    end
end

function emit_region!(fc::FnCtx, block)
    outer, fc.code = fc.code, Any[]
    emit_block!(fc, block)
    code, fc.code = fc.code, outer
    return Expr(:block, code...)
end

# the results of an op whose SSA value has the tuple type `typ`
result_types(@nospecialize(typ)) = typ isa DataType && typ <: Tuple ? fieldtypes(typ) : ()

function emit_cfop!(fc::FnCtx, op::IS.IfOp, @nospecialize(typ))
    results = new_locals!(fc.code, length(result_types(typ)), :res)
    push!(fc.yields, results)
    ex = Expr(:if, operand(fc, op.condition), emit_region!(fc, op.then_region),
              emit_region!(fc, op.else_region))
    pop!(fc.yields)
    push!(fc.code, ex)
    return results
end

function emit_cfop!(fc::FnCtx, op::IS.LoopOp, @nospecialize(typ))
    carries = [gensym(:carry) for _ in op.body.args]
    assign_all!(fc, carries, op.init_values)
    foreach((a, c) -> fc.vals[a] = c, op.body.args, carries)
    results = new_locals!(fc.code, length(result_types(typ)), :res)
    exit, cont = label(), label()
    push!(fc.loops, (; exit, cont, carries, results))
    push!(fc.code, mark(cont), emit_region!(fc, op.body), mark(exit))
    pop!(fc.loops)
    return results
end

function wasm_like(f, argtypes)
    code, _ = only(Base.code_ircode(f, argtypes))
    sci = IS.StructuredIRCode(code; validate = false, promote = false, exceptions = :structured)
    IS.validate_scf(sci.entry)
    params = [gensym(:p) for _ in argtypes.parameters]
    fc = FnCtx(Dict{Any, Any}(), [], [], Any[])
    foreach((i, p) -> fc.vals[Core.Argument(i + 1)] = p, eachindex(params), params)
    emit_block!(fc, sci.entry)
    return Core.eval(@__MODULE__, :(($(params...),) -> $(Expr(:block, fc.code...))))
end
```

After, on RegionIR. There is one namespace, `Value`, and a `ValueMap`-like dictionary
keyed by it; a literal is a `Literal` until `statement` unwraps it; `Absent` is an input
that this path does not define, which `assign_all!` leaves out as the base left out
`Undef`. A `break` or `continue` carries its destination: `target(ir, e)` of its one edge
is the completion of an operation or the entry of a loop's body, and `owner` gives the
operation, whose labels and locals the emitter kept when it opened it. A `yield` goes to
the owner of its own region. No stack is needed.

```julia
struct RFnCtx
    ir::R.IR
    vals::Dict{R.Value, Any}
    results::Dict{R.Op, Vector{Symbol}}    # an operation's results, locals
    carries::Dict{R.Op, Vector{Symbol}}    # a loop's body arguments, locals
    exits::Dict{R.Op, Symbol}              # the label after an operation
    conts::Dict{R.Op, Symbol}              # the label at the start of a loop's body
    code::Vector{Any}
end

function operand(fc::RFnCtx, @nospecialize(x))
    x isa R.Value && return fc.vals[x]
    x isa R.Literal && return operand(fc, x.value)
    x isa R.Absent && error("a use of an absent value")
    return x isa Union{Number, Nothing, GlobalRef} ? x : QuoteNode(x)
end

function assign_all!(fc::RFnCtx, dsts, vals)
    pairs = [(d, v) for (d, v) in zip(dsts, vals) if !(v isa R.Absent)]
    isempty(pairs) && return
    push!(fc.code, :(($(first.(pairs)...),) = ($((operand(fc, v) for (_, v) in pairs)...),)))
end

function emit_region!(fc::RFnCtx, r::R.Region)
    ir = fc.ir
    for op in R.ops(ir, r)
        k = R.kind(ir, op)
        if k == k"core.if"
            emit_if!(fc, op)
        elseif k == k"core.loop"
            emit_loop!(fc, op)
        elseif k == k"core.block"
            emit_block!(fc, op)
        elseif R.isterminator(k)
            emit_terminator!(fc, op, k)
        else
            v = R.result(ir, op)
            fc.vals[v] = gensym(:v)
            c = R.callee(ir, op)
            code = c === nothing ? operand(fc, R.statement(ir, op)) :
                   Expr(:call, something(c), (operand(fc, x) for x in R.operands(ir, op, :args))...)
            push!(fc.code, :($(fc.vals[v]) = $code))
        end
    end
end

function emit_terminator!(fc::RFnCtx, t::R.Op, k::R.Kind)
    ir = fc.ir
    if k == k"core.return"
        push!(fc.code, :(return $(operand(fc, R.operand(ir, t, :value)))))
    elseif k == k"core.unreachable"
        push!(fc.code, :(error("unreachable")))
    elseif k == k"core.yield"
        # to the owner's results; control falls through to the end of its label
        assign_all!(fc, fc.results[R.owner(ir, parent(ir, t))], R.operands(ir, t, :values))
    elseif k == k"core.break"
        e = only(R.edges(ir, t))
        o = R.owner(ir, R.target(ir, e))
        assign_all!(fc, fc.results[o], R.arguments(ir, e))
        push!(fc.code, goto(fc.exits[o]))
    elseif k == k"core.continue"
        e = only(R.edges(ir, t))
        o = R.owner(ir, R.target(ir, e))
        assign_all!(fc, fc.carries[o], R.arguments(ir, e))
        push!(fc.code, goto(fc.conts[o]))
    else
        error("the terminator $k")
    end
end

function nested!(fc::RFnCtx, r::R.Region)
    outer = copy(fc.code)
    empty!(fc.code)
    emit_region!(fc, r)
    code = copy(fc.code)
    append!(empty!(fc.code), outer)
    return Expr(:block, code...)
end

function open!(fc::RFnCtx, op::R.Op)
    rs = R.results(fc.ir, op)
    fc.results[op] = new_locals!(fc.code, length(rs), :res)
    foreach((v, s) -> fc.vals[v] = s, rs, fc.results[op])
    fc.exits[op] = label()
end

function emit_if!(fc::RFnCtx, op::R.Op)
    ir = fc.ir
    open!(fc, op)
    ex = Expr(:if, operand(fc, R.operand(ir, op, :cond)),
              nested!(fc, R.region(ir, op, :then)), nested!(fc, R.region(ir, op, :else)))
    push!(fc.code, ex, mark(fc.exits[op]))
end

function emit_block!(fc::RFnCtx, op::R.Op)
    open!(fc, op)
    push!(fc.code, nested!(fc, R.region(fc.ir, op, :body)), mark(fc.exits[op]))
end

function emit_loop!(fc::RFnCtx, op::R.Op)
    ir = fc.ir
    body = R.region(ir, op, :body)
    args = R.arguments(ir, body)
    fc.carries[op] = [gensym(:carry) for _ in args]
    foreach((a, c) -> fc.vals[a] = c, args, fc.carries[op])
    assign_all!(fc, fc.carries[op], R.operands(ir, op, :init))
    open!(fc, op)
    fc.conts[op] = label()
    push!(fc.code, mark(fc.conts[op]), nested!(fc, body), mark(fc.exits[op]))
end

function wasm_like_regionir(f, argtypes)
    code, _ = only(Base.code_ircode(f, argtypes))
    ir = R.structurize(code; profile = :exits)
    fc = RFnCtx(ir, Dict(), Dict(), Dict(), Dict(), Dict(), Any[])
    params = R.arguments(ir, R.ROOT)
    syms = [gensym(:p) for _ in 2:length(params)]
    foreach((i, p) -> fc.vals[params[i + 1]] = p, eachindex(syms), syms)
    emit_region!(fc, R.ROOT)
    return Core.eval(@__MODULE__, :(($(syms...),) -> $(Expr(:block, fc.code...))))
end
```

```julia
before = wasm_like(first_square_above, Tuple{Int, Int})
after = wasm_like_regionir(first_square_above, Tuple{Int, Int})
for (v, n) in ((10, 0), (10, 3), (10, 5), (-1, 2), (99, 100))
    @assert before(v, n) == after(v, n) == first_square_above(v, n)
end
```

The port's `operand` (port lines 274-293, base 268-289) has one case, `Value`, where
the base's had three (`SSAValue`, `Argument`, `BlockArgument`), and `Absent` where it had
`Undef`; a `GlobalRef` it still resolves in its own compilation's world, not through
`known_constant`.

### cuTile: a dataflow analysis over transfers

cuTile runs forward analyses (constants, divisibility, bounds) over the structured IR.
At its base (`src/compiler/analysis/dataflow.jl`, `origin/main` `5d2ec377b4`) the
framework walks blocks (`walk!`, lines 255-276) and has one `transfer_cf!` method per
op struct (lines 335-435) that knows which fields feed which block arguments: `IfOp`
joins its yields into one element for its tuple, `ForOp` and `LoopOp` join the initial
values with the values of the `ContinueOp`s that `reachable_terminators` finds, and
`WhileOp` connects `before`, its `ConditionOp` and `after`. The port (`tb/regionir`
`cc9164366b`, same file) groups `R.transfers(ir)` by target once (`analyze`, lines
186-209), and one rule covers every operation that owns regions (`transfer_cf!` and
`record_inputs!`, lines 299-317): a region argument or a result is the join of what the
transfers into its target carry. A slot the owner produces itself (the induction
variable of an `scf.for`) has no supplying use, `nothing` in `tr.inputs`.

Here the analysis is constant propagation with one argument known, as a cuTile kernel's
constant arguments are: the lattice is `nothing` (nothing known yet), `Some(x)` (the
constant `x`) and `TOP`.

```julia
const TOP = :top
tmerge(a, b) = a === nothing ? b : b === nothing ? a : a == b ? a : TOP
fold(f, args) =
    (f isa Core.IntrinsicFunction || f === (===)) && all(a -> a isa Some, args) ?
    Some(f(something.(args)...)) : TOP

mutable struct ConstResult
    vals::Dict{Any, Any}
    dirty::Bool
end
function record!(res::ConstResult, key, new)
    old = get(res.vals, key, nothing)
    merged = tmerge(old, new)
    merged == old && return
    res.vals[key] = merged
    res.dirty = true
end

function carried_or(n::Int, k::Int)
    m = k
    for i in 1:n
        m |= k
    end
    return m
end
```

Before, on IRStructurizer:

```julia
operand_value(res::ConstResult, x) =
    x isa Union{Core.SSAValue, Core.Argument, IS.BlockArgument} ? get(res.vals, x, nothing) :
    x isa QuoteNode ? Some(x.value) : x isa GlobalRef ? TOP : Some(x)

function walk!(res::ConstResult, block::IS.Block)
    for inst in IS.instructions(block)
        s, ssa = inst[:stmt], Core.SSAValue(inst.ssa_idx)
        if s isa IS.ControlFlowOp
            transfer_cf!(res, s, ssa)
        elseif (call = IS.resolve_call(block, inst)) !== nothing
            f, ops = call
            # `getfield` of an op's tuple reads the op's one element
            new = f === getfield ? operand_value(res, ops[1]) :
                  fold(f, [operand_value(res, o) for o in ops])
            record!(res, ssa, new)
        else
            record!(res, ssa, TOP)
        end
    end
end

function transfer_cf!(res::ConstResult, op::IS.IfOp, ssa)
    walk!(res, op.then_region)
    walk!(res, op.else_region)
    tt, et = op.then_region.terminator, op.else_region.terminator
    if !(tt isa IS.YieldOp && et isa IS.YieldOp)
        return record!(res, ssa, TOP)
    end
    for v in [tt.values; et.values]
        record!(res, ssa, operand_value(res, v))
    end
end

function transfer_cf!(res::ConstResult, op::IS.ForOp, ssa)
    record!(res, op.iv_arg, TOP)
    for (arg, v) in zip(op.body.args, op.init_values)
        record!(res, arg, operand_value(res, v))
    end
    walk!(res, op.body)
    for t in IS.reachable_terminators(op.body)
        t isa IS.ContinueOp || continue
        foreach((arg, v) -> record!(res, arg, operand_value(res, v)), op.body.args, t.values)
    end
    record!(res, ssa, TOP)
end

function transfer_cf!(res::ConstResult, op::IS.WhileOp, ssa)
    foreach((arg, v) -> record!(res, arg, operand_value(res, v)), op.before.args, op.init_values)
    walk!(res, op.before)
    c = op.before.terminator
    c isa IS.ConditionOp &&
        foreach((arg, v) -> record!(res, arg, operand_value(res, v)), op.after.args, c.args)
    walk!(res, op.after)
    y = op.after.terminator
    y isa IS.YieldOp &&
        foreach((arg, v) -> record!(res, arg, operand_value(res, v)), op.before.args, y.values)
    record!(res, ssa, TOP)
end

function transfer_cf!(res::ConstResult, op::IS.LoopOp, ssa)
    foreach((arg, v) -> record!(res, arg, operand_value(res, v)), op.body.args, op.init_values)
    walk!(res, op.body)
    for t in IS.reachable_terminators(op.body)
        t isa Union{IS.ContinueOp, IS.BreakOp} || continue
        foreach((arg, v) -> record!(res, arg, operand_value(res, v)), op.body.args, t.values)
    end
    record!(res, ssa, TOP)
end

function analyze_return(f, argtypes, seeds)
    sci, _ = only(IS.code_structured(f, argtypes))
    res = ConstResult(Dict{Any, Any}(i => x for (i, x) in seeds), true)
    while res.dirty
        res.dirty = false
        walk!(res, sci.entry)
    end
    return operand_value(res, IS.terminator(sci.entry).val)
end
```

After, on RegionIR:

```julia
struct RWalk
    ir::R.IR
    into::Dict{R.Target, Vector{R.Transfer}}    # the transfers into each target
end

function operand_value(res::ConstResult, ir::R.IR, x)
    x isa R.Value && return get(res.vals, x, nothing)
    x isa R.Absent && return nothing             # this path defines nothing for the slot
    c = R.known_constant(ir, x)
    return c === nothing ? TOP : c
end

function walk!(res::ConstResult, r::R.Region, w::RWalk)
    ir = w.ir
    for op in R.ops(ir, r)
        k = R.kind(ir, op)
        R.isterminator(k) && continue
        if R.ownsregions(k)
            transfer_cf!(res, op, w)
        elseif (f = R.callee(ir, op)) !== nothing
            args = [operand_value(res, ir, o) for o in R.operands(ir, op, :args)]
            record!(res, R.result(ir, op), fold(something(f), args))
        else
            foreach(v -> record!(res, v, TOP), R.results(ir, op))
        end
    end
end

# A region argument or a result is the join of what the transfers into its target carry;
# what the owner produces itself (a loop counter) is unknown.
input_value(res, ir, u) = u === nothing ? TOP : operand_value(res, ir, R.operand(ir, u))

function transfer_cf!(res::ConstResult, op::R.Op, w::RWalk)
    for r in R.regions(w.ir, op)
        record_inputs!(res, R.arguments(w.ir, r), R.entry(r), w)
        walk!(res, r, w)
    end
    record_inputs!(res, R.results(w.ir, op), R.completion(op), w)
end

function record_inputs!(res::ConstResult, vals, t::R.Target, w::RWalk)
    for tr in get(w.into, t, R.Transfer[])
        foreach((v, u) -> record!(res, v, input_value(res, w.ir, u)), vals, tr.inputs)
    end
end

function analyze_return_regionir(f, argtypes, seeds)
    ir, _ = only(R.code_structured(f, argtypes; profile = :single_exit))
    args = R.arguments(ir, R.ROOT)
    res = ConstResult(Dict{Any, Any}(args[i] => x for (i, x) in seeds), true)
    into = Dict{R.Target, Vector{R.Transfer}}()
    for tr in R.transfers(ir)
        push!(get!(Vector{R.Transfer}, into, tr.target), tr)
    end
    while res.dirty
        res.dirty = false
        walk!(res, R.ROOT, RWalk(ir, into))
    end
    return operand_value(res, ir, R.operand(ir, R.terminator(ir, R.ROOT), :value))
end
```

With `k` known to be 3 and `n` unknown, the port finds that `carried_or` returns 3; the
base's rule for a `ForOp` gives up on the loop's results, as the port's report found
(one rule that is also more precise):

```julia
seeds = (1 => TOP, 2 => TOP, 3 => Some(3))
@assert analyze_return(carried_or, Tuple{Int, Int}, seeds) === TOP
@assert analyze_return_regionir(carried_or, Tuple{Int, Int}, seeds) == Some(3)
@assert all(carried_or(n, 3) == 3 for n in -1:4)
```

### SynchJulia: loops as locals and parallel assignments

SynchJulia lowers structured Julia code to C, where a loop-carried value is a local that
is assigned before the loop and again at the end of each iteration, all of a
transfer's values at once. Its base (`src/compiler/imperative/from_julia.jl`,
`986005d8`) does this with IRStructurizer's carry views: `carries(op)` pairs each
initial value (`init_value`) with the body argument it binds (`body_arg`), the
`after_arg` of a `WhileOp`, and the operand a terminator passes for it (`term_value`)
(`lower_control_flow!` for `ForOp` and `WhileOp`, lines 1061-1126;
`emit_initial_carry_assigns!` and `emit_loop_carry_assigns!`, 1209-1216; the loop's
results, `emit_loop_result!`, 1170-1179). The port (SynchJulia `tb/regionir`
`fa21ec2e`, same file, `lower_op!` and `lower_terminator!`, lines 920-994, and
`transfer!`, 1061-1066) has no carry objects: the destinations are the arguments of the
region a transfer enters or the results of the operation it completes, read by role,
and the sources are the operands of the terminator that makes the transfer or the
`:init` operands of the loop. <!-- task 7d: refresh this pair from SynchJulia's merged port -->

Here C is Julia code: `local` declarations at the top of the function, `ifor` for C's
`for`, `iwhile` for a `while` whose condition is computed by statements of its own.
The distillation leaves out `LoopOp` and `core.loop`, `break` and `continue`, which the
example does not have.

```julia
ifor(iv, lower, upper, step, body) =
    :($iv = $lower; while $iv < $upper; $(body...); $iv += $step; end)
iwhile(cond, cond_stmts, body) =
    :(while true; $(cond_stmts...); $cond || break; $(body...); end)
transfer(dsts, vals) = isempty(dsts) ? nothing : :(($(dsts...),) = ($(vals...),))

function sum_then_halve(n::Int)
    s = 0
    for i in 1:n
        s += i
    end
    steps = 0
    while s > 1
        s >>= 1
        steps += 1
    end
    return steps
end
```

Before, on IRStructurizer:

```julia
struct LowerCtx
    names::Dict{Any, Symbol}    # SSAValue, Argument, BlockArgument => local
    decls::Set{Symbol}
end

function declare_local!(ctx::LowerCtx, x)
    name = get!(() -> gensym(:x), ctx.names, x)
    push!(ctx.decls, name)
    return name
end

lower_value(ctx::LowerCtx, x) =
    x isa Union{Core.SSAValue, Core.Argument, IS.BlockArgument} ? ctx.names[x] :
    x isa IS.Undef ? nothing : x isa QuoteNode ? x : x isa Union{Number, GlobalRef} ? x : QuoteNode(x)

emit_block_arg_transfers(ctx::LowerCtx, args, vals) =
    transfer([declare_local!(ctx, a) for a in args], [lower_value(ctx, v) for v in vals])
emit_initial_carry_assigns(ctx::LowerCtx, loop_carries) =
    emit_block_arg_transfers(ctx, [IS.body_arg(c) for c in loop_carries],
                             [IS.init_value(c) for c in loop_carries])
emit_loop_carry_assigns(ctx::LowerCtx, loop_carries, term, argfn) =
    emit_block_arg_transfers(ctx, [argfn(c) for c in loop_carries],
                             [IS.term_value(c, term) for c in loop_carries])

nresults(@nospecialize(ty)) = ty isa DataType && ty <: Tuple ? fieldcount(ty) : 0

function emit_loop_result!(ctx::LowerCtx, into, ssa, loop_carries, ty)
    args = [IS.body_arg(c) for c in Iterators.take(loop_carries, nresults(ty))]
    dsts = [declare_local!(ctx, (ssa, i)) for i in eachindex(args)]
    push!(into, transfer(dsts, [lower_value(ctx, a) for a in args]))
end

function lower_control_flow!(ctx::LowerCtx, op::IS.ForOp, ssa, ty, into)
    lower, upper, step = (lower_value(ctx, x) for x in (op.lower, op.upper, op.step))
    iv = declare_local!(ctx, op.iv_arg)
    loop_carries = IS.carries(op)
    push!(into, emit_initial_carry_assigns(ctx, loop_carries))
    body = lower_instructions!(ctx, op.body, Any[])
    body_term = IS.terminator(op.body)
    body_term isa IS.ContinueOp &&
        push!(body, emit_loop_carry_assigns(ctx, loop_carries, body_term, IS.body_arg))
    push!(into, ifor(iv, lower, upper, step, body))
    emit_loop_result!(ctx, into, ssa, loop_carries, ty)
end

function lower_control_flow!(ctx::LowerCtx, op::IS.WhileOp, ssa, ty, into)
    loop_carries = IS.carries(op)
    push!(into, emit_initial_carry_assigns(ctx, loop_carries))
    foreach(c -> declare_local!(ctx, IS.after_arg(c)), loop_carries)
    cond_stmts = lower_instructions!(ctx, op.before, Any[])
    cond_term = IS.terminator(op.before)::IS.ConditionOp
    cond = gensym(:while_cond)
    push!(ctx.decls, cond)
    push!(cond_stmts, :($cond = $(lower_value(ctx, cond_term.condition))))
    push!(cond_stmts, emit_loop_carry_assigns(ctx, loop_carries, cond_term, IS.after_arg))
    body = lower_instructions!(ctx, op.after, Any[])
    after_term = IS.terminator(op.after)
    after_term isa IS.YieldOp &&
        push!(body, emit_loop_carry_assigns(ctx, loop_carries, after_term, IS.body_arg))
    push!(into, iwhile(cond, cond_stmts, body))
    emit_loop_result!(ctx, into, ssa, loop_carries, ty)
end

function lower_control_flow!(ctx::LowerCtx, op::IS.IfOp, ssa, ty, into)
    dsts = [declare_local!(ctx, (ssa, i)) for i in 1:nresults(ty)]
    arm(b) = (stmts = lower_instructions!(ctx, b, Any[]);
              t = IS.terminator(b);
              t isa IS.YieldOp && push!(stmts, transfer(dsts, [lower_value(ctx, v) for v in t.values]));
              Expr(:block, stmts...))
    push!(into, Expr(:if, lower_value(ctx, op.condition), arm(op.then_region), arm(op.else_region)))
end

function lower_instructions!(ctx::LowerCtx, block, into)
    for inst in IS.instructions(block)
        s, ssa, ty = inst[:stmt], Core.SSAValue(inst.ssa_idx), inst[:type]
        call = IS.resolve_call(block, inst)
        if s isa IS.ControlFlowOp
            lower_control_flow!(ctx, s, ssa, ty, into)
        elseif call !== nothing && call[1] === getfield && haskey(ctx.names, Tuple(call[2]))
            ctx.names[ssa] = ctx.names[Tuple(call[2])]    # a result of an op
        elseif call !== nothing
            push!(into, :($(declare_local!(ctx, ssa)) = $(Expr(:call, call[1], (lower_value(ctx, a) for a in call[2])...))))
        else
            push!(into, :($(declare_local!(ctx, ssa)) = $(lower_value(ctx, s))))
        end
    end
    t = IS.terminator(block)
    t isa Core.ReturnNode && push!(into, :(return $(lower_value(ctx, t.val))))
    return into
end

function c_like(f, argtypes)
    sci, _ = only(IS.code_structured(f, argtypes))
    ctx = LowerCtx(Dict{Any, Symbol}(), Set{Symbol}())
    params = [gensym(:p) for _ in argtypes.parameters]
    foreach((i, p) -> ctx.names[Core.Argument(i + 1)] = p, eachindex(params), params)
    body = lower_instructions!(ctx, sci.entry, Any[])
    decls = [:(local $d) for d in ctx.decls]
    return Core.eval(@__MODULE__, :(($(params...),) -> $(Expr(:block, decls..., body...))))
end
```

After, on RegionIR:

```julia
struct RLowerCtx
    ir::R.IR
    names::Dict{R.Value, Any}
    decls::Set{Symbol}
end

function bind_locals!(ctx::RLowerCtx, vs)
    names = [gensym(:x) for _ in vs]
    foreach((v, n) -> ctx.names[v] = n, vs, names)
    union!(ctx.decls, names)
    return names
end
share_locals!(ctx::RLowerCtx, rs, vs) = foreach((r, v) -> ctx.names[r] = ctx.names[v], rs, vs)

function lower_operand(ctx::RLowerCtx, x)
    x isa R.Value && return ctx.names[x]
    x isa R.Literal && return x.value isa Union{Number, GlobalRef} ? x.value : QuoteNode(x.value)
    return x isa R.Absent ? nothing : x
end

# Assign `xs` to the locals `dsts` at once. An absent input, on a path that defines
# nothing for the slot and does not read it, assigns a placeholder.
transfer!(ctx::RLowerCtx, into, dsts, xs) =
    push!(into, transfer(dsts, [lower_operand(ctx, x) for x in xs]))

function lower_region!(ctx::RLowerCtx, r::R.Region, into)
    foreach(op -> lower_op!(ctx, op, into), R.ops(ctx.ir, r))
    return into
end

function lower_op!(ctx::RLowerCtx, op::R.Op, into)
    ir = ctx.ir
    k = R.kind(ir, op)
    if k == k"core.if"
        bind_locals!(ctx, R.results(ir, op))
        cond = lower_operand(ctx, R.operand(ir, op, :cond))
        then_stmts = lower_region!(ctx, R.region(ir, op, :then), Any[])
        else_stmts = lower_region!(ctx, R.region(ir, op, :else), Any[])
        push!(into, Expr(:if, cond, Expr(:block, then_stmts...), Expr(:block, else_stmts...)))
    elseif k == k"scf.for"
        body = R.region(ir, op, :body)
        iv, args... = R.arguments(ir, body)
        bounds = [lower_operand(ctx, R.operand(ir, op, role)) for role in (:lower, :upper, :step)]
        ivar = only(bind_locals!(ctx, (iv,)))
        carries = bind_locals!(ctx, args)
        share_locals!(ctx, R.results(ir, op), args)
        transfer!(ctx, into, carries, R.operands(ir, op, :init))
        push!(into, ifor(ivar, bounds..., lower_region!(ctx, body, Any[])))
    elseif k == k"scf.while"
        before, after = R.region(ir, op, :before), R.region(ir, op, :after)
        carries = bind_locals!(ctx, R.arguments(ir, before))
        bind_locals!(ctx, R.arguments(ir, after))
        share_locals!(ctx, R.results(ir, op), R.arguments(ir, after))
        transfer!(ctx, into, carries, R.operands(ir, op, :init))
        cond_stmts = lower_region!(ctx, before, Any[])
        cond = ctx.names[R.operand(ir, R.terminator(ir, before), :cond)]
        push!(into, iwhile(cond, cond_stmts, lower_region!(ctx, after, Any[])))
    elseif R.isterminator(k)
        lower_terminator!(ctx, op, k, into)
    else
        c = R.callee(ir, op)
        s = c === nothing ? R.statement(x -> lower_operand(ctx, x), ir, op) :
            Expr(:call, something(c), (lower_operand(ctx, x) for x in R.operands(ir, op, :args))...)
        push!(into, :($(only(bind_locals!(ctx, R.results(ir, op)))) = $s))
    end
end

function lower_terminator!(ctx::RLowerCtx, t::R.Op, k::R.Kind, into)
    ir = ctx.ir
    if k == k"core.return"
        push!(into, :(return $(lower_operand(ctx, R.operand(ir, t, :value)))))
    elseif k == k"core.yield"
        r = parent(ir, t)
        o = R.owner(ir, r)
        ok = R.kind(ir, o)
        # an `if`'s results, an `scf.for`'s carries, an `scf.while`'s arguments
        dsts = ok == k"core.if" ? R.results(ir, o) :
               ok == k"scf.for" ? Iterators.drop(R.arguments(ir, r), 1) :
               R.arguments(ir, R.region(ir, o, :before))
        transfer!(ctx, into, [ctx.names[v] for v in dsts], R.operands(ir, t, :values))
    elseif k == k"scf.condition"
        o = R.owner(ir, parent(ir, t))
        dsts = [ctx.names[v] for v in R.arguments(ir, R.region(ir, o, :after))]
        transfer!(ctx, into, dsts, R.operands(ir, t, :payload))
    else
        error("cannot lower $k")
    end
end

function c_like_regionir(f, argtypes)
    code, _ = only(Base.code_ircode(f, argtypes))
    ir = R.exclusive_loops!(R.structurize(code; profile = :single_exit))
    ctx = RLowerCtx(ir, Dict{R.Value, Any}(), Set{Symbol}())
    params = R.arguments(ir, R.ROOT)
    syms = [gensym(:p) for _ in 2:length(params)]
    foreach((i, p) -> ctx.names[params[i + 1]] = p, eachindex(syms), syms)
    body = lower_region!(ctx, R.ROOT, Any[])
    decls = [:(local $d) for d in ctx.decls]
    return Core.eval(@__MODULE__, :(($(syms...),) -> $(Expr(:block, decls..., body...))))
end
```

```julia
before = c_like(sum_then_halve, Tuple{Int})
after = c_like_regionir(sum_then_halve, Tuple{Int})
for n in (-1, 0, 1, 2, 10, 1000)
    @assert before(n) == after(n) == sum_then_halve(n)
end
```

The port also gives `scf.while` a condition local of its own (`while_conds`); here the
condition is the local of the value `scf.condition` tests. Where the base had
`reachable_terminators` find the `ContinueOp`s and `BreakOp`s of a loop, the port reads
the one terminator of each region, or, for a `core.loop`, the `edges` of each `break` and
`continue`, whose `target` names the loop.

## Where the new form is worse

The ports' reports list what they found harder or costlier than before. What a porter
should know:

- Dispatch is a chain of `k"..."` comparisons where the base dispatched on Julia types
  (`emit_cfop!(fc, op::IfOp)`), and every read takes the `IR` and, unless imported, an
  `R.` prefix.
- Each emitter that wants an operand as "a value, or the constant it is" writes a small
  helper for it (`julia_operand` in IRON, over `known_constant`; `operand` in WasmCodegen,
  with its own lookup of a constant global; `julia_operand` and `lower_operand` in
  SynchJulia; `get_constant` in cuTile; and the emitters above).
- An absent input is not a value. IRStructurizer let an emitter put any value of the
  type there; RegionIR says only that the path defines nothing. An MLIR emitter, whose
  `scf.yield` needs a value on every edge, runs `dce!` first, which removes the slots
  nothing reads with their absent inputs, and refuses what remains (IRON), or chooses a
  filler where it can show the filler is never observed. WasmCodegen and SynchJulia leave
  the destination unassigned or assign a placeholder.
- A value passed on an edge may be wider than the slot it binds, as a Julia phi's input
  may be: an emitter whose conversion to the slot's type can fail converts only where the
  value is defined and of that type (WasmCodegen's `narrowed_value!`). IRStructurizer had
  inserted a `PiNode` there.
- WasmCodegen's aliasing rules for `IfOp` results went with IRStructurizer; a label's
  result that is wider than the one value reaching it is now boxed into the label's
  local, about 50 box and unbox pairs in its JuliaSyntax module (which is still 10%
  smaller).
- An `IR` is used by one task at a time, queries included, since a query may build the
  use index or remember a binding's value. A cache that shares one IR between threads
  holds a lock while it is read (WasmCodegen).
- `exclusive_loops!` turns a 64-bit counted loop that none of its counted forms fits
  (`for k in s:n` and `1:2:n` with Int64 bounds, most UInt64 ranges) into a `core.loop`,
  which is exact but which an MLIR emitter cannot lower as an `scf.for`, and which ran 3.7
  times slower in a cuTile matmul ([The Julia layer](julia.md#counted-loops) lists the
  forms). IRON refuses those loops. <!-- task L: the owner's pending decision may change this item -->
