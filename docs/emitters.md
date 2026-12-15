# Reading the IR

An emitter walks operations in program order and translates each one to
the target language. An analysis often needs the same information, especially
which values reach a join. This guide covers both uses and ends with a
[working interpreter](#a-worked-example).

```julia
import RegionIR as R
using RegionIR: @k_str
```

## Getting the IR

Start with `structurize` if you already have Julia's `IRCode`. Given a
function and argument types, `code_structured` returns one IR and inferred
return type per matching method.

```julia
function sumto(n::Int)
    s = 0
    for i in 1:n
        s += i
    end
    return s
end

ir, rettype = only(R.code_structured(sumto, (Int,); profile = :single_exit))
@assert rettype == Int
```

Choose [a profile](julia.md#the-lifts) that fits the target. Wasm and C
with `goto` can use `:exits`. MLIR SCF, Tile IR and C without `goto`
generally need `:single_exit`.

## Handles

Pass the IR and a handle to each query. For example, `kind(ir, op)`
identifies an operation and `type(ir, v)` reads a value's type.

| Handle | Refers to |
|---|---|
| `Op` | One operation, including a terminator |
| `Value` | One SSA value, either an operation result or a region argument |
| `Region` | An ordered list of operations with arguments and exactly one final terminator |

Every region except `ROOT` belongs to an operation. In imported Julia IR,
the arguments of `ROOT` are the function itself followed by its arguments.

### What survives an edit?

- **Handles** keep their identity across moves and in-place replacements.
  An erased handle stays dead. Check `isalive(ir, op)` before revisiting
  a worklist entry.
- **Positions** such as `Use(op, i)` and `Edge(op, k)` identify slots.
  Look them up again after changing the operand or edge layout.
  A `Transfer` describes the paths and positions at the time of the query.
- **Views** returned by `operands`, `results`, `regions`, `arguments` and
  `signature` borrow storage. Use `collect` before an edit if you need the
  old contents.

Handles belong to one IR. A handle from a different IR can silently name an
unrelated object. To get an independent IR, lift the function again.
Use one task at a time per IR, even for queries, since they can fill caches.

### Side tables and names

`OpMap{T}(default)` and `ValueMap{T}(default)` are dense side tables.
Use `m[op] = x` to store a fact and `m[op]` to read it. Missing entries
return the default. Stable keys do not guarantee that a fact is still true
after an edit.

Handles of the same kind sort deterministically within an IR. Their order
says nothing about dominance or source order. To generate C variable names
or Wasm local indices, assign numbers in emission order with a `ValueMap{Int}`.

### Compare and hash structure

Handle numbers depend on how an IR was built and edited. `isequivalent` and
`structural_hash` look past them. Values, operations and regions defined
inside the compared operation or region correspond by position.

```julia
second, _ = only(R.code_structured(sumto, (Int,); profile = :single_exit))
@assert R.isequivalent(ir, second)
@assert R.structural_hash(ir) == R.structural_hash(second)
```

`isequivalent(ir, a, b)` compares two operations or two regions of one IR.
Both must use the same values from outside, so a true result means they
compute the same thing.

`isequivalent(ira, a, irb, b)` pairs the outside values instead. The first
one used in `a` stands for the first one used in `b`, and so on. The pairing
must be one to one and paired values must have the same type. The hash
follows this rule and adds the types of outside values. A cache can key
generated code on `structural_hash(ir)` and confirm a hit with
`isequivalent`.

Literals, attributes and types compare by `===`, so `Literal(1)` differs
from `Literal(1.0)` and a mutable object such as an array matches only
itself. The hash uses `objectid` for them and is as stable across sessions
as that. A `GlobalRef` matches the same binding. Flags,
source locations and inference facts describe an operation without being
part of its structure, and neither function reads them.

## Walking

`ops(ir, r)` visits one region in order, including its terminator. Collect
the iterator if you need its length. `walk(f, ir[, r])` visits each
operation before descending into its regions, starting at `ROOT` by default.
The callback receives an `Op`. Save any results you need in the callback.

| Direction | Queries |
|---|---|
| Into a child | `regions(ir, op)` or `region(ir, op, :then)` |
| Out to a parent | `parent(ir, op)` gives the containing region. `owner(ir, r)` gives its owner or `nothing` for `ROOT`. |
| Within a region | `first_op`, `next_op`, `prev_op`, `terminator` |
| Containment | `encloses(ir, a, b)` includes the case `a == b`. |

An emitter can dispatch on a specific [kind](kinds.md) such as `k"core.if"`
or distinguish statements, region owners and terminators.

```julia
counts = Dict{String, Int}()
R.walk(ir) do op
    k = R.kind(ir, op)
    class = R.isterminator(k) ? "terminator" : R.ownsregions(k) ? "owner" : "statement"
    counts[class] = get(counts, class, 0) + 1
end
@assert counts["owner"] >= 1                      # branches and the counted loop
```

`results(ir, op)` may be empty. Use `result(ir, op)` when you expect exactly
one result. Only terminators have `edges`.

Read operands and regions by the roles declared by the kind. Use `operand`
for a single operand and `operands` for a variadic role. An unknown role or
the wrong accessor raises an error.

```julia
fors = R.Op[]
R.walk(op -> R.kind(ir, op) == k"scf.for" && push!(fors, op), ir)
fo = only(fors)
lower, upper, step = (R.operand(ir, fo, role) for role in (:lower, :upper, :step))
@assert lower == R.Literal(1) && step == R.Literal(1)
@assert R.attributes(ir, fo).inclusive
body = R.region(ir, fo, :body)
iv, s = R.arguments(ir, body)                   # the counter, then the carry
@assert R.operands(ir, fo, :init) == [R.Literal(0)]
```

## Values

`def(ir, v)` returns a `ResultOf` with fields `op` and `k`, or an `ArgumentOf`
with fields `region` and `k`. The index `k` selects the result or argument.
`defining_op` returns `nothing` for a region argument. `def_region` works
for both kinds of definition.

```julia
d = R.def(ir, iv)
@assert d isa R.ArgumentOf && d.region == body && d.k == 1
@assert R.type(ir, s) == Int
```

In imported Julia IR, `type(ir, v)` gives the widened type. `lattice(ir, v)`
retains finer inference information such as `Core.Const` or `PartialStruct`.
`source_location(ir, op)` returns one frame per inlining level, outermost
first. Each frame has `method`, `file` and `line`. An empty list means no
location was recorded.

`uses(ir, v)` lists every occurrence, including edge arguments.
`f(x, x)` gives `x` two uses but one user. `nuses` counts occurrences and
`users` returns distinct operations. The first use query builds a reverse
index in one scan. Emitters that never ask for uses avoid that cost.

## Operands

| Form | Meaning | How to read it |
|---|---|---|
| `Value` | SSA use | Look up its definition or emitted value. |
| `Literal` | Julia object | Read `x.value` for the original object or `known_constant(ir, x)` for its meaning. |
| `GlobalRef` | Global binding | Evaluate at the use unless the read can be folded. |
| `Absent` | Missing definition on this path | Preserve the separate definedness check. |
| `Token` | Reference to an operation | Read `x.op`. |

### Literals and global bindings

Literal identity uses `===`. A symbol argument appears as
`Literal(QuoteNode(:x))`. Quoting also makes a `GlobalRef` or `SSAValue`
literal data. `known_constant(ir, x)` returns `Some(object)` after unquoting,
or `nothing` if the result is unknown. It also handles the frozen binding
partitions that optimized Julia IR can use from 1.14 onward.

A `GlobalRef` can yield a different object on each execution.
`known_constant` checks the [valid worlds](julia.md#bindings-and-worlds).
Even a constant read can have effects, such as a deprecation warning.

`operand_type(ir, x)` gives the type of the evaluated operand or `Any` when
unknown. `callee(ir, op)` returns `Some(f)` for a known function. It returns
`nothing` both for an unknown callee and for a non-call, so check the kind
when the distinction matters.

```julia
calls = R.Op[]
R.walk(op -> R.kind(ir, op) == k"julia.call" && push!(calls, op), ir)
for call in calls
    callee = R.operand(ir, call, :callee)
    @assert callee isa GlobalRef || callee isa R.Literal
    f = R.callee(ir, call)
    @assert f !== nothing && something(f) isa Core.Builtin
end
```

### Absent inputs

`Absent()` corresponds to a missing phi input. In imported Julia IR,
`@isdefined` and checks for `UndefVarError` use a separate value to track
definedness. Preserve those checks. A transfer can forward an undefined
value through several joins without observing it.

A Wasm emitter can skip the assignment. A target that requires every edge
to supply a value, such as MLIR SCF, needs a valid placeholder of the target
type. Use a zero, a valid object or a target null as appropriate. Never
evaluate an expression just to fill the slot. See [absent inputs in
passes](passes.md#absent-inputs) before rewriting these transfers.

### Tokens

A token names an operation independently of SSA visibility.
`julia.pop_exception` names its `try`, and `julia.phic` names its writes.
Only token roles accept these references. Use `token_uses(ir, op)` to
find them. Ordinary value uses exclude them.

### Reconstructing Julia statements

An existing Julia statement emitter can call `statement(f, ir, op)`.
For a call this builds an `Expr`, applying `f` to operands in order.
A `julia.pi` gives a `PiNode` and a `julia.value` gives `f(x)` itself.
Without `f`, literals unwrap and SSA operands stay as `Value` handles.
Use `callee` if you need the actual function behind a binding partition.

Handle control flow, tokens and `julia.check_bool` explicitly. For example,
read the handler of `julia.pop_exception` with `operand(ir, op, :handler).op`.
The default conversion cannot translate tokens. Use `hasstatement(k)`
before delegating other operations to the statement emitter and report any
unsupported kinds.

## Visibility

An operation can read its region's arguments and the results of earlier
operations in that region. A nested region also sees the values visible
just before its owner. The owner's own results become visible only after
it completes. In a CFG, dominance determines visibility between blocks.
`verify` checks these rules.

## Control

Each control transfer has a target. The target's **signature** lists the
values bound on arrival.

| Target | Typical source | Signature |
|---|---|---|
| `entry(r)` | A region owner, branch or `continue` | Region arguments |
| `completion(op)` | A `yield` or `break` | Operation results |
| `function_exit` | A `return` | Empty |

Use `edges(ir, term)` for explicit edges. Read each edge with `target(ir, e)`
and `arguments(ir, e)`. For a target `t`, `signature(ir, t)` gives the slots
and `owner(ir, t)` identifies the enclosing construct. Function entry and
exit have no owner. Use `isentry`, `iscompletion` and `isexit` to distinguish
targets, then `entry_region` or `completed_op` to recover the handle.

### Include implicit paths

A loop can skip its body and pass its initial values straight to its results.
No terminator records that path. `transfers(ir)` visits explicit and implicit
paths in one walk. `incoming(ir, t)` selects paths into a single target.
These are possible transfers. For example, one transfer into a handler
represents all throws from its protected body.

A `Transfer` has three fields.

- `source` is an `Edge` or the owning `Op`. `source_op` returns the operation
  in either case.
- `target` identifies the destination.
- `inputs` has one entry per destination slot. A `Use` identifies the
  supplying operand, which can be `Absent()`. An entry of `nothing` means
  the owner produces the value itself, as a counted loop does its counter.

```julia
into_body = R.incoming(ir, R.entry(body))
entering = only(tr for tr in into_body if tr.source == fo)    # the loop starting
@assert entering.inputs[1] === nothing                        # the loop supplies the counter
@assert R.operand(ir, entering.inputs[2]) == R.Literal(0)     # the carry starts at zero
again = only(tr for tr in into_body if tr.source isa R.Edge)  # the body's yield
@assert again.inputs[1] === nothing                           # produced on every entry
@assert R.source_op(again) == R.terminator(ir, body)
```

### Collect inputs for an analysis

For a single join, use `incoming` as above. For a whole function, group
transfers by target in one walk. This avoids scanning the same regions
for every join.

```julia
by_target = Dict{R.Target, Vector{R.Transfer}}()
for tr in R.transfers(ir)
    push!(get!(Vector{R.Transfer}, by_target, tr.target), tr)
end
@assert Set(by_target[R.entry(body)]) == Set(into_body)
@assert length(by_target[R.completion(fo)]) == 2  # zero trips or the final yield
```

For each destination slot, combine the facts from its incoming operands.
For example, the running sum starts at zero and takes its next value from
the backedge. The counter needs a separate rule because the loop produces
it. Rebuild the table after editing control flow.

### Lower a terminator

Use `transfer(ir, e)` to inspect one edge. `bindings(ir, tr)` pairs each
destination value with its supplying use or `nothing`. A counted loop's
`yield` has two possible destinations, the next iteration and the loop
results. Both receive the same operands.

```julia
y = R.terminator(ir, body)
next = only(e for e in R.edges(ir, y) if R.isentry(R.target(ir, e)))
pairs = [(v, u === nothing ? nothing : R.operand(ir, u))
         for (v, u) in R.bindings(ir, R.transfer(ir, next))]
@assert first.(pairs) == R.arguments(ir, body)
@assert pairs[1][2] === nothing                               # the loop supplies the counter
```

**Read all inputs before writing any destination.** A `continue` passing
`(%b, %a)` to a loop with arguments `(%a, %b)` swaps the values. Sequential
assignments would overwrite the first value before the second read.

Julia may infer a narrower type for a destination than for an incoming
value. For example, a branch may establish that a union holds an integer.
Apply the refinement on that path and preserve the original type at other
uses. Skip any conversion on a path with an absent input.

## Exceptions

Both structured profiles use [`core.try`](kinds.md#coretry) for a protected
body and its handler. A `core.try` that only sets a dynamic scope has no
handler.

1. **Store values for the handler.** A throw can occur partway through
   the body. Allocate each cell with type `cell_content(ir, c)`. Store at
   `cell_set`, mark it unassigned on a store without a value and read at
   `cell_get`. A store can fall outside the inferred cell type on a path
   where the handler never reads it. If the target cannot represent that
   store, skip it.
2. **Leave protected bodies in order.** Evaluate all transfer operands
   first. Then remove handlers and scopes for `left_trys(ir, edge)`,
   innermost first. Wasm's `try_table` handles this on a branch. A C
   emitter using `setjmp` must pop each handler explicitly.
3. **Run the handler.** Its own handler and scope are already gone.
   `julia.the_exception` reads the current exception. `julia.pop_exception`
   restores the exception stack and names the corresponding `try` by token.
   A `yield` or `break` can supply results, `return` leaves the function
   and a rethrow never returns.

## A worked example

This interpreter follows the same structure as an emitter. It executes
operations directly, so we can compare the result with Julia. It covers the
structured control flow of both profiles and the statements needed below.
It dispatches invokes dynamically, ignores dynamic scopes and relies on
Julia's own exception handling. A backend must implement or reject the
remaining cases.

### Store values and represent exits

The evaluator keeps values in a dictionary. A missing entry denotes an
undefined value. An `Exit` carries a target and its inputs. For `yield`,
the owner determines the destination.

```julia
struct Exit
    target::Union{R.Target, Nothing}
    values::Vector{Any}
end

mutable struct Cell
    value::Any
    assigned::Bool
end

struct Evaluator
    ir::R.IR
    env::Dict{R.Value, Any}
end

function value(ev::Evaluator, x)
    if x isa R.Value
        haskey(ev.env, x) || throw(UndefVarError(Symbol(string(x))))
        return ev.env[x]
    elseif x isa R.Literal
        c = R.known_constant(ev.ir, x)
        c === nothing && error("cannot evaluate $x")
        return something(c)
    elseif x isa GlobalRef
        return getglobal(x.mod, x.name)           # read each time the operation runs
    end
    error("cannot evaluate $x")
end

# Propagate undefined inputs without evaluating them.
operand_values(ev::Evaluator, operands) =
    Any[x isa R.Absent || x isa R.Value && !haskey(ev.env, x) ? R.Absent() : value(ev, x)
        for x in operands]

# Read all inputs before updating any slot.
function bind!(ev::Evaluator, slots, vals)
    for (v, x) in zip(slots, vals)
        x isa R.Absent ? delete!(ev.env, v) : (ev.env[v] = x)
    end
end
```

### Run a region

Dispatch each operation to its statement, owner or terminator implementation.
An exit can propagate through several owners before reaching its target.

```julia
function run!(ev::Evaluator, r::R.Region)
    for op in R.ops(ev.ir, r)
        k = R.kind(ev.ir, op)
        if R.isterminator(k)
            return terminate(ev, op, k)
        elseif R.ownsregions(k)
            exit = run_owner!(ev, op, k)
            exit === nothing || return exit
        else
            run_statement!(ev, op, k)
        end
    end
end

function terminate(ev::Evaluator, t::R.Op, k::R.Kind)
    ir = ev.ir
    if k == k"core.yield"
        return Exit(nothing, operand_values(ev, R.operands(ir, t, :values)))
    elseif k == k"scf.condition"                  # the condition, then the payload
        return Exit(nothing, Any[value(ev, R.operand(ir, t, :cond));
                                 operand_values(ev, R.operands(ir, t, :payload))])
    elseif k == k"core.return"
        return Exit(R.function_exit, Any[value(ev, R.operand(ir, t, :value))])
    elseif k == k"core.break" || k == k"core.continue"
        e = only(R.edges(ir, t))
        return Exit(R.target(ir, e), operand_values(ev, R.arguments(ir, e)))
    end
    error("control reached $k")                   # `core.unreachable`
end
```

### Interpret region owners

Each owner interprets its regions' yields. An exit that targets the owner's
completion supplies its results.

```julia
function run_owner!(ev::Evaluator, op::R.Op, k::R.Kind)
    ir = ev.ir
    completes(exit) = exit.target === nothing || exit.target == R.completion(op)
    finish(exit) = completes(exit) ? (bind!(ev, R.results(ir, op), exit.values); nothing) : exit
    if k == k"core.if"
        c = value(ev, R.operand(ir, op, :cond))
        return finish(run!(ev, R.region(ir, op, c ? :then : :else)))
    elseif k == k"core.block"
        return finish(run!(ev, R.region(ir, op, :body)))
    elseif k == k"core.loop"
        body = R.region(ir, op, :body)
        bind!(ev, R.arguments(ir, body), operand_values(ev, R.operands(ir, op, :init)))
        while true
            exit = run!(ev, body)
            exit.target == R.entry(body) || return finish(exit)    # control leaves this loop
            bind!(ev, R.arguments(ir, body), exit.values)
        end
    elseif k == k"scf.for"
        lo, hi, st = (value(ev, R.operand(ir, op, r)) for r in (:lower, :upper, :step))
        inclusive = R.attributes(ir, op).inclusive
        body = R.region(ir, op, :body)
        iv, carries = R.arguments(ir, body)[1], R.arguments(ir, body)[2:end]
        vals = operand_values(ev, R.operands(ir, op, :init))
        i = lo
        while inclusive ? i <= hi : i < hi
            ev.env[iv] = i                        # the loop produces its counter
            bind!(ev, carries, vals)
            vals = run!(ev, body).values
            inclusive && i == hi && break         # incrementing past hi can wrap
            i += st
        end
        bind!(ev, R.results(ir, op), vals)
        return nothing
    elseif k == k"scf.while"
        before, after = R.region(ir, op, :before), R.region(ir, op, :after)
        bind!(ev, R.arguments(ir, before), operand_values(ev, R.operands(ir, op, :init)))
        while true
            cond, payload... = run!(ev, before).values
            cond || return finish(Exit(nothing, payload))
            bind!(ev, R.arguments(ir, after), payload)
            bind!(ev, R.arguments(ir, before), run!(ev, after).values)
        end
    elseif k == k"core.try"
        exit = try
            run!(ev, R.region(ir, op, :body))
        catch
            length(R.regions(ir, op)) == 2 || rethrow()
            run!(ev, R.region(ir, op, :handler))  # Keep the exception in scope.
        end
        return finish(exit)
    end
    error("no evaluation for $k")
end
```

### Evaluate statements

The host `try` removes the handler on exit, though it also catches errors
in the interpreter itself. These examples do not inspect the stack between
`pop_exception` and the end of the handler, so the host `catch` can restore
it. Cells provide storage across throws. `julia.check_bool` implements the
type check Julia performs at a branch.

```julia
function run_statement!(ev::Evaluator, op::R.Op, k::R.Kind)
    ir = ev.ir
    res = R.results(ir, op)
    if k == k"core.cell"
        ev.env[only(res)] = Cell(nothing, false)
    elseif k == k"core.cell_set"
        cell = value(ev, R.operand(ir, op, :cell))
        v = R.operands(ir, op, :value)
        cell.assigned = !isempty(v)
        cell.value = isempty(v) ? nothing : value(ev, only(v))
    elseif k == k"core.cell_get"
        cell = value(ev, R.operand(ir, op, :cell))
        cell.assigned ? (ev.env[only(res)] = cell.value) : delete!(ev.env, only(res))
    elseif k == k"julia.check_bool"
        x = value(ev, R.operand(ir, op, :value))
        x isa Bool || throw(TypeError(:if, "", Bool, x))
        ev.env[only(res)] = x
    elseif k == k"julia.pop_exception"
        # leaving the `catch` block restores the exception stack
    elseif k == k"julia.the_exception"
        ev.env[only(res)] = current_exceptions()[end].exception
    else
        st = R.statement(x -> x isa R.Absent ? x : value(ev, x), ir, op)
        ev.env[only(res)] = run_julia(st)
    end
end

function run_julia(@nospecialize(st))
    st isa Expr || return st isa Core.PiNode ? st.val : st    # `julia.value`, `julia.pi`
    st.head === :call && return st.args[1](st.args[2:end]...)
    st.head === :invoke && return st.args[2](st.args[3:end]...)   # the target comes first
    st.head === :boundscheck && return true
    st.head === :throw_undef_if_not &&
        (st.args[2] || throw(UndefVarError(st.args[1])); return nothing)
    error("no evaluation for a `$(st.head)` statement")
end

function evaluate(ir::R.IR, args...)
    ev = Evaluator(ir, Dict{R.Value, Any}())
    bind!(ev, R.arguments(ir, R.ROOT), Any[nothing, args...])   # the function itself first
    return only(run!(ev, R.ROOT).values)
end
```

### Compare both profiles with Julia

The examples exercise zero, one and several iterations, nested returns,
loop promotion, early exits and exceptions.

```julia
classify(x::Int) = x > 0 ? 2x : -x

function steps(n::Int)
    i = 0
    while i < n
        i += 2
    end
    return i
end

function odd_sum(n::Int)
    i = 0; s = 0
    while true
        i += 1
        i > n && break
        iseven(i) && continue
        s += i
    end
    return s
end

function first_large(n::Int, m::Int)
    s = 0
    for i in 1:n, j in 1:m
        i * j > 50 && return -s
        s += i * j
    end
    return s
end

@noinline check(x::Int) = x < 0 ? throw(DomainError(x)) : x < 10 ? error("small") : x

function recover(x::Int)
    v = x
    try
        v = 3x
        check(x)
        v = 5x
    catch e
        e isa DomainError && return -v
        v += 1
    end
    return v
end

function count_failures(n::Int)
    s = 0
    for i in 1:n
        try
            i == 7 && break
            s += check(i * 3)
        catch
            s -= 1
        end
    end
    return s
end

truth(x) = x ? 1 : 2

for (f, inputs) in ((classify, [(3,), (-4,)]),
                    (sumto, [(0,), (1,), (10,)]),
                    (steps, [(0,), (1,), (9,)]),
                    (odd_sum, [(0,), (1,), (9,)]),
                    (first_large, [(3, 4), (10, 10), (0, 5)]),
                    (recover, [(-1,), (3,), (30,)]),
                    (count_failures, [(0,), (1,), (2,), (12,)])),
    profile in (:exits, :single_exit)
    lifted, _ = only(R.code_structured(f, map(typeof, first(inputs)); profile))
    for args in inputs
        @assert evaluate(lifted, args...) == f(args...)
    end
end

# Check that promotion exercised the scf.while interpreter.
steps_ir, _ = only(R.code_structured(steps, (Int,); profile = :single_exit))
whiles = R.Op[]
R.walk(op -> R.kind(steps_ir, op) == k"scf.while" && push!(whiles, op), steps_ir)
@assert length(whiles) == 1

for profile in (:exits, :single_exit)
    lifted, _ = only(R.code_structured(truth, (Any,); profile))
    @assert evaluate(lifted, true) == 1
    @assert try evaluate(lifted, 3); false catch err; err isa TypeError end
end
```

### Adapt the interpreter to a code generator

Emit each region once. Translate loops to target loops and exits to
branches to the label for `owner(ir, target)`. Allocate locals for region
arguments and results that cross transfers. Assign them in parallel.

Check reachability before emitting code after an arm or owner. An arm that
ends in a nonlocal exit does not fall through. An operation can complete
only if a transfer reaches its completion.
