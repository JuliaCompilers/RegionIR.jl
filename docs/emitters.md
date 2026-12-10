# Reading the IR

This page is for the author of an emitter (a code generator from RegionIR to another
language) or of an analysis: someone who reads the IR and does not change it. The kinds
are described in [The kinds](kinds.md); editing is in [Writing a pass](passes.md).

```julia
import RegionIR as R
using RegionIR: @k_str
```

## Getting the IR

`structurize` lifts Julia's `IRCode` and verifies the result; `code_structured` does the
same from a function and argument types, one `IR` and return type per method:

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

A target that can leave nested code by branching (Wasm, C) takes the default profile,
`:exits`; one whose regions are left only through their owner (MLIR's `scf`, Tile IR)
takes `:single_exit`. [The Julia layer](julia.md) describes both.

## Handles

An `IR` holds operations, values and regions, which a client names by three handles, each
a small integer meaningful only with its `IR`:

- `Op`: an operation. Terminators are operations too.
- `Value`: an SSA value, either result *k* of an operation or argument *k* of a region.
  The function's arguments are the arguments of the root region, `ROOT`; the first is the
  function itself.
- `Region`: an ordered list of operations, with arguments, ending in exactly one
  terminator. Every region but `ROOT` is owned by an operation.

Everything is read through functions of the `IR` and a handle: `kind(ir, op)`,
`operands(ir, op)`, `results(ir, op)`, `regions(ir, op)`, `arguments(ir, r)`,
`ops(ir, r)`, `type(ir, v)`. There is no field of `IR` to read, and an `IR` is not a
collection: it has no `length`, iteration or indexing; `ops(ir, r)` and `walk` traverse
it. A handle has no methods of its own beyond printing and ordering, and its number means
nothing outside its `IR` (a number made up or taken from another `IR` may name a live
handle). There is no `copy(ir)`: lift the function again for a second `IR`.

**Lifetime.** Handles stay valid for the life of the `IR`: ids are never reused, an
erased operation leaves a tombstone (`isalive(ir, op)` is then false), and an operation
keeps its id when it is moved or replaced in place. A table keyed by `Op` or `Value`
therefore stays valid through every edit (what it says about the operation may not);
`OpMap{T}(default)` and `ValueMap{T}(default)` are dense tables for that, indexed like
dictionaries (`m[op] = x`, `m[op]`) and answering `default` for what they hold nothing
for. What names a *position* does not last: a `Use(op, i)` (operand slot *i* of `op`) or
an `Edge(op, k)` (edge *k* of a terminator) expires when that operation's operands or edges
change. The vectors that `operands`, `results`, `regions`, `arguments` and `signature`
return are views into the IR's storage, valid until what they read is edited; after that
they may give stale answers or throw, so collect one that must outlive an edit. A
`Transfer` (below) describes the IR as it was when it was found, and the `Use`s it holds
expire like any other. A worklist keeps handles and looks positions up again.

Handles of one kind compare with `isless`, so a client can sort them. The order is
deterministic within one `IR` and means nothing else: not dominance, not source order.

**One task at a time.** An `IR` is used by one task at a time, queries included: a query
may fill a cache in it (the use index, the facts behind `known_constant` and `callee`). A
client that shares an `IR` between threads has them take turns, for example under a lock.

## Walking

`ops(ir, r)` iterates a region's operations in order, its terminator last (it has no
length: `collect` it). `walk(f, ir[, r])` calls `f` for every operation nested in `r` (by
default `ROOT`), an operation before the contents of its regions; it takes the function
first and returns nothing, so a caller that wants a list pushes to one. The structure is navigated with
`regions(ir, op)` and `region(ir, op, :name)` downwards, and `parent(ir, op)` (the region
an operation is in) and `owner(ir, r)` (the operation that owns a region, `nothing` for
`ROOT`) upwards; `first_op`, `next_op`, `prev_op` and `terminator` move within a region,
and `encloses(ir, a, b)` tells whether region `a` is `b` or contains it.

An operation's kind compares with a `k"dialect.name"` constant. `isterminator(kind)` and
`ownsregions(kind)` sort the three classes of operation an emitter dispatches on:

```julia
counts = Dict{String, Int}()
R.walk(ir) do op
    k = R.kind(ir, op)
    class = R.isterminator(k) ? "terminator" : R.ownsregions(k) ? "owner" : "statement"
    counts[class] = get(counts, class, 0) + 1
end
@assert counts["owner"] >= 1                      # the `if`s and the `scf.for`
```

`results(ir, op)` may be empty; `result(ir, op)` is for an operation with exactly one, and
throws otherwise. `edges(ir, op)` throws for an operation that is not a terminator.

Parts of an operation are read by the roles its kind declares, never by position:
`operand(ir, fo, :upper)`, `operands(ir, call, :args)`, `region(ir, iff, :then)`. A role of
one operand is read with `operand`, a variadic role with `operands`; asking the other way,
or for a name the kind does not have, throws.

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

`def(ir, v)` says where a value comes from: a `ResultOf` (read its `op` and `k`) or an
`ArgumentOf` (its `region` and `k`). `defining_op(ir, v)` is the operation, or `nothing` for
an argument, and `def_region(ir, v)` the region the value is defined in. `type(ir, v)` is
the value's type, which the core stores and does not interpret; under the Julia layer it is
the widened Julia type, and `lattice(ir, v)` is what inference knew (a `Core.Const`, a
`PartialStruct`, ...).

```julia
d = R.def(ir, iv)
@assert d isa R.ArgumentOf && d.region == body && d.k == 1
@assert R.type(ir, s) == Int
```

`uses(ir, v)` lists the occurrences of `v` as an operand (edge arguments included, both
for `f(x, x)`), `nuses(ir, v)` their number, and `users(ir, v)` the distinct operations.
The first of these queries builds a use index by one scan; an emitter that never asks pays
nothing. `source_location(ir, op)` gives where an operation comes from, one
`SourceLocation` per level of inlining (outermost first; read `method`, `file`, `line`),
and is empty for an operation without a location.

## Operands

An operand has one of five forms, the same wherever an operand is read or written:

| Form | What it is | How to read it |
|---|---|---|
| `Value` | a use of an SSA value | its definition, type and so on, as above |
| `Literal` | a Julia object, held as data | `known_constant(ir, x)`, or `x.value` |
| `GlobalRef` | a binding, read when the operation runs | `known_constant(ir, x)` if it is a constant |
| `Absent` | an input this path supplies no definition for | see below |
| `Token` | a reference to an operation, in a token role | `x.op` |

**Literals.** `Literal(x)` holds any object, compared by `===`. `x.value` is the object as
Julia's IR had it, quoted or not: a symbol argument is `Literal(QuoteNode(:x))`, printed
`:(:x)`, and a quoted `GlobalRef` or `SSAValue` is a literal too, never a binding or a use.
`known_constant(ir, x)` is the object an emitter wants: `Some(object)`, unquoted, or
`nothing` when the operand is not a known constant (an unevaluated expression is not). On
Julia 1.14 a global in optimized IR is a frozen `Core.BindingPartition` held as a literal;
`known_constant` resolves that too.

**Bindings.** A `GlobalRef` operand is a read of a global when the operation runs, which
may give another value each time. Imported calls usually name their function this way
(`Base.add_int`). `known_constant(ir, g)` answers when the binding holds the same constant
over the worlds the IR is valid in, and `callee(ir, call)` resolves a call's function the
same way: `Some(f)` or `nothing`.

**Absent inputs.** `Absent()` means that the path a transfer comes from defines nothing for
the slot it feeds: Julia's phi without an input for that edge. It is not a value, and not
"any value". Where the program observes the slot on that path (`@isdefined`, a read that
throws `UndefVarError`), the program says what happens; where it does not, the slot's value
is never used. An emitter skips the assignment where the program cannot observe the slot
on that path; where it may (a definedness test, a read that must throw), the emitter keeps
the undefined state explicitly (a flag beside the variable), or refuses. A variable of a
target that has one per slot, such as a Wasm local, may otherwise still hold a value from
an earlier iteration. One whose target needs a value on every edge (MLIR's `scf.yield`)
runs `dce!` first, which removes the slots nothing reads together with their inputs, and
for a slot that remains either picks a filler it can show is never observed, or refuses
([Writing a pass](passes.md#absent-inputs) on what a pass may assume).

**Tokens.** A `Token(op)` names an operation: `julia.pop_exception` names the `try` whose
handler it is in, `julia.phic` its upsilons. It is not an SSA use, is not subject to
visibility, and `uses` does not count it; only roles a kind declares as token roles hold
one. `token_uses(ir, op)` lists the operands that name `op`.

`operand_type(ir, x)` gives the type any form evaluates to: a value's type, the type of a
known constant, `Any` when it is not known. `callee(ir, op)` is `nothing` both for a call
whose function is not known and for an operation that is not a call (`julia.call`,
`julia.invoke`, `julia.invoke_modify`): check the kind first.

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

**Julia statements.** An emitter written for `IRCode` statements gets one back for each
operation of the `julia` dialect with `statement(f, ir, op)`: an `Expr` for a call (with
`f` applied to each operand, in order), a `PiNode` for `julia.pi`, `f(x)` itself for
`julia.value`. Without `f`, a literal is unwrapped to its object and a value stays a
`Value`. A token has no `IRCode` form a default could give, so the default refuses it: an
emitter dispatches on `julia.pop_exception` and reads `operand(ir, op, :handler).op`.
`julia.check_bool` has no statement form either, and `statement` throws for it: an
emitter emits its check itself (see the worked example). On Julia 1.14, a callee in the
statement may be a frozen binding partition, as Julia's own IR has it; an emitter that
needs the function asks `callee`. Control flow (terminators, operations that own regions) has no
statement form: it is read from the regions and the edges.

## Visibility

A value can be used at an operation if its defining region is the operation's region or
encloses it, and the definition comes first. Values defined outside a region are used
directly inside it: nothing is passed in unless a transfer supplies it. An operation's own
results are not visible inside its regions. Between the blocks of a `cfg`, visibility is
dominance. `verify` checks all of this, so an emitter can rely on it: when it reaches a use,
the value's definition was emitted before, in the same or an enclosing scope.

## Control

All control transfer has one description. A terminator has *edges*; an edge goes to a
*target* and carries arguments; a target has a *signature*, the values the transfer binds.

| Target | Constructed as | Reached by | Its signature |
|---|---|---|---|
| entry of a region | `entry(r)` | its owner (an `if` choosing an arm, a loop starting), a branch, a `continue` | the region's arguments |
| completion of an operation | `completion(op)` | a `yield` from one of its regions, a `break` | the operation's results |
| the function exit | `function_exit` | `return` | nothing |

`edges(ir, term)` lists a terminator's edges, `target(ir, e)` and `arguments(ir, e)` read
one, `signature(ir, t)` gives what a target binds, and `owner(ir, t)` the operation a target
belongs to (the `if` of an arm, the loop a `continue` re-enters, the operation a `break`
completes; `nothing` for the function's entry and exit). `isentry`, `iscompletion`,
`isexit`, `entry_region` and `completed_op` take a target apart.

Owners make transfers no terminator shows: entering an arm, starting a loop, a counted
loop skipping its body (a transfer from the loop to its own completion, passing the
initial carries). `transfers(ir)` lists every transfer of the IR in one walk, those of
owners and those of terminators, and `incoming(ir, t)` those into one target. They describe
where control can go, not where it went: a `try` has a transfer from itself into its
handler, standing for every operation of the body that may throw. A
`Transfer` has three properties to read: `source`, the `Edge` it leaves by or the owning
`Op` that makes it (`source_op` gives the operation either way); `target`; and `inputs`,
one entry per value of the target's signature: the `Use` whose operand is passed (read it
with `operand(ir, use)`; it may be `Absent`), or `nothing` where the owner produces the
value itself, as a counted loop does its counter.

```julia
into_body = R.incoming(ir, R.entry(body))
entering = only(tr for tr in into_body if tr.source == fo)    # the loop starting
@assert entering.inputs[1] === nothing                        # the counter: produced
@assert R.operand(ir, entering.inputs[2]) == R.Literal(0)     # the carry: the init
again = only(tr for tr in into_body if tr.source isa R.Edge)  # the body's yield
@assert again.inputs[1] === nothing                           # produced on every entry
@assert R.source_op(again) == R.terminator(ir, body)
```

**A transfer binds all its slots at once.** The arguments are read before any slot is
bound, as a phi node's inputs are. An emitter that lowers a transfer to assignments copies
in parallel: `continue ^1(%b, %a)` to a loop whose arguments are `%a, %b` swaps them, and
two sequential assignments would not.

**Undefined values travel.** A value bound from an absent input, or from another undefined
value, is undefined at run time on that path, and may be passed on through further
transfers before the program reaches the point where it does not read it. Only an
operation that reads the value observes it. An emitter does not trap on passing one on.

**Leave actions.** A transfer that leaves the protected body of a `try`, to the try's
completion or further out, runs the try's leave action first (its handler and scope are
removed), after its operands are evaluated. `left_trys(ir, edge)` gives the trys an edge
leaves, innermost first. A target whose branches leave handler scopes by themselves
(Wasm's `try_table`) needs nothing; one that keeps a handler stack (C with `setjmp`) pops
one per try. A transfer out of a handler leaves nothing of that try: the handler runs with
its try's handler and scope removed already.

## Exceptions

Under both structured profiles, exception handling is a `core.try` with a body and a
handler ([The kinds](kinds.md#coretry)). What an emitter needs:

- The handler is entered from any operation of the body that throws; there is no edge
  for that. A value that crosses into the handler goes through a cell: allocate the cell
  as `cell_content(ir, c)`, store at each `cell_set`, read at each `cell_get`, and treat a
  `cell_set` without a value as unassigning. A `cell_set` may store a value outside the
  cell's type, which the handler never reads; an emitter whose storage cannot hold it
  skips the store when the value's type does not fit.
- `julia.the_exception` is the exception being handled; `julia.pop_exception` restores the
  exception stack, and names its try by token.
- Leaving the handler is ordinary control flow: `yield` or `break` completes the try,
  `return` leaves the function, a rethrow is a call that never returns.
- A try's results are what its regions yield or `break` to it, as for an `if`.

## A worked example

An evaluator is the simplest emitter: where a code generator writes target code for each
construct, it runs it, so the result can be compared with Julia's. The one below reads
all the control flow a lift emits under `:exits` and `:single_exit` (`if`, `block`, the
three loops, `try`, cells, exits) and runs the Julia statements its examples need: calls,
invokes (as a dynamic call, ignoring the method instance Julia chose) and a few others. A
real emitter has a case for every kind of [the catalog](kinds.md) and refuses what it does
not support; this one does not install a `try`'s dynamic scope either. It keeps what
each value holds in a dictionary; a value not in it is undefined. A region runs until its
terminator, which says how control leaves it: `Exit(target, values)`, with no target for a
`yield`, whose meaning is the owner's.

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

# The value of one operand that an operation reads.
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

# What a transfer passes on. An absent input, and a value undefined on the path taken,
# are passed on as undefined.
operand_values(ev::Evaluator, operands) =
    Any[x isa R.Absent || x isa R.Value && !haskey(ev.env, x) ? R.Absent() : value(ev, x)
        for x in operands]

# Bind slots to values that were all read before: a transfer binds its slots at once.
function bind!(ev::Evaluator, slots, vals)
    for (v, x) in zip(slots, vals)
        x isa R.Absent ? delete!(ev.env, v) : (ev.env[v] = x)
    end
end
```

A region's operations fall in three classes. Terminators end it; an operation that owns
regions runs them and either completes, or passes on an exit that leaves it for something
further out; everything else is a statement.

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
    elseif k == k"scf.condition"
        return Exit(nothing, operand_values(ev, R.operands(ir, t)))
    elseif k == k"core.return"
        return Exit(R.function_exit, Any[value(ev, R.operand(ir, t, :value))])
    elseif k == k"core.break" || k == k"core.continue"
        e = only(R.edges(ir, t))
        return Exit(R.target(ir, e), operand_values(ev, R.arguments(ir, e)))
    end
    error("control reached $k")                   # `core.unreachable`
end
```

Each owner says what its regions' exits mean. An exit completes the owner when it is a
`yield` or names the owner's completion; then its values are the owner's results.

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
            exit.target == R.entry(body) || return finish(exit)    # not a `continue` to it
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
            inclusive && i == hi && break         # the contract: no increment past `hi`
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
            run!(ev, R.region(ir, op, :handler))  # inside the `catch`, which `the_exception` reads
        end
        return finish(exit)
    end
    error("no evaluation for $k")
end
```

A Julia `try` around the body gives the leave actions for free: any exit from the body
leaves the `try` block, and the handler runs after it was left. (It also catches the
evaluator's own errors; a real emitter has no such problem.)

The statements: cells are storage objects, `julia.check_bool` is the check that Julia's
branch makes, and the other Julia statements of the examples run in the form `statement`
gives. The examples do not look at the exception stack between a `pop_exception` and the
end of the handler, so the evaluator lets the host `catch` restore it.

```julia
function run_statement!(ev::Evaluator, op::R.Op, k::R.Kind)
    ir = ev.ir
    res = R.results(ir, op)
    if k == k"core.cell"
        ev.env[only(res)] = Cell(nothing, false)
    elseif k == k"core.cell_set"
        c, v... = R.operands(ir, op)
        cell = value(ev, c)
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

Functions with an `if`, a counted loop, a `while` that becomes an `scf.while` under
`:single_exit`, a `while` with `break` and `continue`, a `return` from a nested loop, and
`try` in several shapes, each on inputs for which the loops run zero, one and several
times:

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

# (that `steps` gives an `scf.while` is the promotion's doing, checked here)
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

A code generator follows the same structure, with three differences. It emits each region
once instead of running it, so a loop becomes the target's loop and an exit a branch to
the label of its target (`owner(ir, target)` names the construct). It declares a variable
per value it must assign across a transfer (region arguments and results), and assigns
them in parallel at each transfer. And it must know, at the end of an `if`'s arm or after a
`try`, whether control can get there at all: a region whose terminator is not a `yield`
does not fall through, and an operation that owns regions completes only if some transfer
targets its completion.
