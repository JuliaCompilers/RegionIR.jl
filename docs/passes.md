# Writing a pass

This page is for someone who changes the IR: an optimization, a lowering, a
canonicalization. It assumes [Reading the IR](emitters.md).

```julia
import RegionIR as R
using RegionIR: @k_str
```

## The editing model

There is one set of editing primitives, which the lifts, the package's own passes and
consumers all use. Each primitive takes effect at once and keeps the storage consistent:
order, definitions, edges, and the use index if one was built. It checks eagerly only
what protects that storage or follows from its own arguments:

- handles are alive, and positions in bounds;
- the kind's schema: operand roles and their count, the number of results and regions,
  attributes;
- an explicit edge carries as many arguments as its target has slots, and stays inside
  the operation whose target it names (the function exit aside);
- an operation is erased only when nothing outside it uses a value defined by it or inside
  it, or names it by token;
- a move does not put an operation inside itself, and a region keeps one terminator, last.

A primitive that fails one of these throws and leaves the IR as it was. Nothing else is
checked when editing: not visibility, not dominance, not types, not the kinds' own rules,
not the profile. `verify(ir; profile)` checks those: the structure, the visibility of
every use, the arity of every transfer, each kind's check, the layer's rules (under the
Julia layer, for instance, that a branch condition is a `Bool` and that a binding operand
is one Julia's verifier accepts) and the profile. A pass calls it when it is done. It
does not check that an edit preserved what the program computes, nor that the types,
flags and lattice elements the pass left are true: those are the pass's to get right.

For development, the `DEBUG` switch makes every IR created in its dynamic scope run
`verify` (without a profile) after each primitive and throw at the first edit that leaves
the IR invalid; the edit stays made, for diagnosis. `batch!(f, ir)` defers that check to
the end of `f`, for an edit in several steps that is invalid in between; if `f` throws,
nothing is verified and nothing is undone. The builders (`Builder`, `add!`, `build!`)
construct rather than edit: they leave where edges go and how many arguments they carry to
`verify`.

```julia
using Base.ScopedValues: with

function axpy(a::Int, x::Int, n::Int)
    s = 0
    for i in 1:n
        s += a * i + x * 1
    end
    return s
end

ir = with(R.DEBUG => true) do
    code, _ = only(Base.code_ircode(axpy, (Int, Int, Int)))
    R.structurize(code; profile = :single_exit)
end
```

## Two kinds of edit

What is known about an operation (Julia's effect flags, the inference lattice elements of
its results, its call info) rests on what it computes. Edits therefore come in two kinds.

**Substitutions that compute the same** keep it: `setoperand!(ir, use, x)` and
`replace_uses!(ir, v => x, ...)` change operands, and the users keep their flags and
lattice elements (only a call's call info goes when its operands change). They are for replacing a value by one proved equal: a constant it is
known to have, an equal value found by a pass. Changing an operand to something that
computes differently this way is wrong: `x ÷ 2` that inference found cannot throw stays
"cannot throw" after its divisor became a `y`, and `dce!` may delete it.

**Replacements** change what an operation computes, and keep nothing of what it was:
`replace!(ir, op, kind, operands...)` turns `op` into another operation in place. It keeps
its id, position, location and regions, and its result ids and types when the result count
matches (`types` sets others), so its users and every side table keyed by `op` stay valid;
its flags and attributes are the new ones (none unless given), and its call info and
lattice elements go. An operation that something names by token cannot be replaced. `replace!(ir, op =>
values)` makes every use of `op`'s results use `values` instead and erases `op`, in one edit.

```julia
muls = R.Op[]
R.walk(ir) do op
    R.callee(ir, op) == Some(Base.mul_int) && push!(muls, op)
end
xone = only(op for op in muls if R.operands(ir, op, :args)[2] == R.Literal(1))
x = R.operands(ir, xone, :args)[1]
R.replace!(ir, xone => (x,))            # `x * 1` is `x`
@assert !R.isalive(ir, xone)
```

A pass that changes what a value computes also repairs what other operations knew about
it: the types and flags of its users, before another pass or the export reads them. Types
are set with `settype!(ir, v, T)`, which accepts any type and drops a lattice element that
no longer fits. Nothing is inferred again.

The other edits: `insert!(ir, pos, kind, operands...; types)` makes an operation at a
`Position` (`before(op)`, `after(op)`, `at_start(r)`, `at_end(r)`) and returns it;
`erase!(ir, op)` removes an unused operation with everything nested in it; `move!(ir, op,
pos)` moves one, and `move_body!(ir, r, pos)` moves the operations of a region but its
terminator (an `if`'s known arm before the `if`, say); `redirect!(ir, edge, target, args)`
sends an explicit edge elsewhere; `setattributes!` sets attributes. Signatures change
through coupled edits that update every transfer into the target together:
`add_input!(ir, target, T; value = source -> x)` adds a slot to a region's arguments or an
operation's results, and asks `value` for the operand each incoming transfer passes, given
the transfer's source (an `Edge`, or the owner `Op` for a transfer it makes itself; the
function's own arguments cannot grow, and an owner whose interface has no `grow_entry`
refuses; a `yield` that forwards to several targets passes the new operand to each, so
the others are short of a slot until they get one: the coupled edits below do both); `erase!(ir, ops;
inputs)` removes operations and slots together, which removes a dead cycle through a
loop's carry. The `scf` loops, whose slots are coupled (an `scf.for` carry is an operand,
a body argument, a yield operand and a result), have `add_carry!` and `add_payload!`.

`add_loop_state!` threads a pass's own state through a loop, whatever the loop's kind
(`scf.for`, `scf.while`, `core.loop`): it adds the slots, calls back with the values that
bind the state in each region, and wires the row the callback gives for each terminator.
The callback may edit the IR but must leave the loop, its regions and the new slots as
they are; the function it returns, `state(term)`, only reads the IR and gives the state
where each terminator that continues or completes the loop is reached. If either throws,
the slots stay with placeholder values. cuTile uses it for the tokens that order memory
operations. Here it counts iterations:

```julia
fors = R.Op[]
R.walk(op -> R.kind(ir, op) == k"scf.for" && push!(fors, op), ir)
fo = only(fors)

count, = R.add_loop_state!(ir, fo, Int, [R.Literal(0)]) do regions, args
    body, = regions
    c = only(args[1])                         # the count where an iteration starts
    inc = R.insert!(ir, R.at_start(body), k"julia.call", R.Literal(Base.add_int), c, R.Literal(1);
                    types = (Int,))
    term -> (R.result(ir, inc),)              # the count where the body yields
end
@assert R.type(ir, count) == Int
R.verify(ir; profile = :single_exit)
```

## Iterating while editing

`ops` and `walk` allow erasing the operation being visited (`walk` then skips what was
nested in it). Nothing else is promised: both hold on to the next operation, so erasing or
moving that one or an enclosing one is not allowed, and an operation inserted right after
the current one may be skipped. A pass that edits more freely collects the operations
first and asks `isalive` before each, as the examples on this page do.

## Effects

What a pass may do with an operation is a question of its effects. `effects(ir, op)`
answers four of them for the operation itself:

- `removable`: an unused evaluation may be discarded where it stands.
- `speculatable`: it may also run where it did not run before (hoisted out of a branch or
  a loop that may not run), and then gives the same result.
- `repeatable`: run again with the same operands and memory, it gives the same result
  and has no effect (it may throw).
- `memory`: `:none`, `:read`, `:write`, or `:ordered` (its order against the other
  `:ordered` operations of its dialect is carried by its operands, as cuTile's tokens do).

`removable(ir, op)` and `speculatable(ir, op)` extend the answer to an operation that owns
regions (removable only if everything inside is, and nothing inside goes anywhere but to
its completion or into it: no `return`, no `unreachable`, no exit further out; never
speculatable), and `interferes(ir, a, b)` tells whether two operations may conflict in
memory if reordered. `dce!` deletes what is removable, `cse!` merges what is removable,
repeatable and touches no memory, and `licm!` hoists what is speculatable and repeatable.

On Julia IR, inference's flags answer for a statement as imported: it is removable where
Julia's own optimizer would erase it (effect-free, cannot throw, terminates on 1.12 and
later; Julia 1.11 records no termination and erases without it) and it is not typed
`Union{}`, and a call is repeatable where the flags say consistent and effect-free. The
flags never make a statement speculatable, because inference saw it where it was and may
have relied on a test that dominated it (a division after a test for zero). A statement is
speculatable only where its kind and operand types prove it:

- a `julia.call` (with the Julia layer's data, as imported IR has) of `===`;
- the integer intrinsics that cannot throw (`add_int`, `sub_int`, `mul_int`, `and_int`,
  `or_int`, `xor_int`, `neg_int`, `not_int`, and the comparisons `eq_int`, `ne_int`,
  `slt_int`, `sle_int`, `ult_int`, `ule_int`), on operands of one primitive type;
- the shifts `shl_int`, `lshr_int`, `ashr_int` of a fixed-width integer by a count no
  wider (a wider count gives another result in the runtime than compiled, up to Julia
  1.13);
- `sext_int` and `zext_int` to a wider, and `trunc_int` to a narrower, constant
  fixed-width integer type, of a fixed-width integer;
- a read of a bits field of an immutable object;
- a `julia.value` of a literal or of a binding that is data (below).

The calls of the first four entries, with the right number of arguments and no operand
evaluated in place, are *total*: removable (unless typed `Union{}`), speculatable,
repeatable and touching no memory, whoever made them and whatever their flags. **So a call
a pass creates needs no flags** when it is one of these. The last two entries are
speculatable (a value statement also repeatable), and whether they are removable still
comes from the flags. Any other call a
pass creates claims nothing until the pass gives it flags it can vouch for (`flags` of
`insert!` and `replace!`).

```julia
inc = only(op for op in R.ops(ir, R.region(ir, fo, :body))
           if R.callee(ir, op) == Some(Base.add_int) && R.flags(ir, op) == 0)
@assert R.effects(ir, inc) == (removable = true, speculatable = true, repeatable = true,
                               memory = :none)
```

**Evaluated operands.** An operand that runs where the operation runs adds to its effects.
A binding (`GlobalRef`, or on Julia 1.14 a frozen binding partition), which may change
between two runs, warn or be undefined, makes the operation read memory (`:none` becomes
`:read`, `:ordered` becomes `:write`) and not speculatable; an unevaluated expression held
as a literal is code run in place, which makes it write memory and not repeatable. Either
way an operation whose kind gives a constant summary is then not removable; a kind whose
summary is a function answers for its operands itself (the Julia layer's do). A binding is
*data*, and adds nothing, when the Julia layer proves its read defined, silent and the same
object in every world the IR is valid for ([The Julia layer](julia.md#bindings-and-worlds)).
That is how `Base.add_int` as a callee leaves a call speculatable. A mutable object held by
a constant is data as a reference; reading its contents keeps the effects of the operation
that reads them.

`effects` speaks of the operation alone. For a terminator it says what the terminator does
besides transferring control: a `return` of a value is removable there, though
`removable(ir, op)` is never true of a terminator, which a pass removes only with the
operation that owns it.

## Absent inputs

An `Absent` operand on a transfer says that the path defines nothing for the slot
([Reading the IR](emitters.md#operands)). A pass may not read it as "any value". It may
replace a slot by its one defined input only where it proves that no use that observes the
slot (a read that would throw `UndefVarError`, an `@isdefined`) can run after a path that
supplied no definition: the lift's own padding, or a guarded projection, such as the counter
Julia's `iterate` leaves undefined for an empty range, read only inside the loop that runs
when the range is not empty. That the defined inputs are one value, visible at every use, is
what makes the replacement valid once the guard is proved, together with the input
claiming no more than the slot (its type and what the layer knows of it), since the slot's
users keep what they knew; it does not prove the guard.
`dce!` removes a slot that nothing reads together with its inputs, absent or not.

## Naming a function or a global

A new operand that names a function or a global has two forms:

- `GlobalRef(Base, :add_int)`: a binding, read when the operation runs, as Julia's own IR
  names most functions. It is data where the Julia layer proves it constant (above).
- `Literal(Base.add_int)`: the object, embedded. This needs no binding and holds in every
  world. The rewriter's right-hand sides name functions this way, and the rewrite driver's
  edits wrap any object that is not an operand in a `Literal`; the IR's own edits refuse an
  unwrapped object.

Julia's IR verifier takes a binding where it checks an operand as a value (most operand
positions, a call's callee and a branch's arguments included; the exceptions depend on the
operation and the version) only by the rule of the running version: on 1.11, a constant; on 1.12 and 1.13, a
binding of `Core` or `Base`, or a constant over the IR's worlds; from 1.14, a constant since
world 1 of `Core` or `Core.Intrinsics`, or a constant of a top module such as `Base`
(the docstring of `Core.Compiler.IRCode(::RegionIR.IR)` has the details). `verify` reports
any other, naming the operation, the role and the repair: `Literal(x)` for a known object,
or a `julia.value` of the binding where its read should run, whose result is then the
operand. Export does not repair it.

## The passes

`dce!(ir)` removes what nothing needs: removable operations whose results nothing live
uses, with what is nested in them, and the slots of loops, blocks, `if`s and `cfg`s that
nothing live reads, with the operands that feed them. It is one `erase!`, so dead cycles
go too. It also removes the absent inputs of a slot nothing reads, which matters to an
emitter whose target needs a value on every edge.

`cse!(ir)` replaces an operation by an earlier one that computes the same (same kind,
operands, attributes and result types, compared by `===`) and is visible from it.

`licm!(ir)` moves loop-invariant operations to just before their loop, innermost loops
first: operations that are speculatable and repeatable, whose operands are defined before
the loop, and that read no memory that something in the loop may write.

They work on any dialect whose kinds describe their effects, cuTile's `tile` kinds
included, and each returns how much it did.

## The rewriter

`rewrite!(ir, rules; result_type, constant, context)` applies `RewriteRule`s to the
operations of `ir` until none fires, after MLIR's greedy driver: a worklist seeded in
program order, to which every rewrite adds what it changed, and rounds over the whole IR
until one changes nothing. It returns how many rules fired. On the way it erases operations
that are unused and removable when it meets them. A rule set that does not reach a fixed
point (two rules that undo each other) is an error: `rewrite!` throws when the rules have
fired more than 100,000 times plus 100 times per operation, in all. There is no option to
stop early.

A rule matches shape. Whether the replacement computes the same, and evaluates what the
matched operations evaluated, is the rule author's to prove: forwarding `x * 1` to `x` is
right for integers, and a rule that dropped an operand that reads a binding would drop the
read. `verify` checks the result's structure, not its meaning.

A rule is written with `@rewrite lhs => rhs` or `@rewrite(lhs => rhs, guard)`. The left-hand
side matches an operation and the operations that define its operands:

| Pattern | Matches |
|---|---|
| `f(p...)` | a `julia.call` or `julia.invoke` of the function `f` (by identity, as `callee` resolves it) whose arguments match `p...` |
| `k"d.n"(p...)` | an operation of that kind whose operands match `p...` |
| `~x` | any operand, bound to `x`; a name bound twice must bind the same operand |
| `~x::T` | a value whose type is within `T`, or a literal whose object (as held: quoted or not) is a `T` |
| `~x...` | the remaining operands, bound to `x` as a vector |
| `one_use(p)` | `p`, where the operand is a value with exactly one use |
| `$(v)` | a literal holding an object `isequal` to `v`, or a value that `constant(driver, value)` knows to be equal to `v` |

The right-hand side builds the replacement:

| Template | Makes |
|---|---|
| `f(t...)` | a call of the function `f` (named by a literal), with operands `t...` |
| `k"d.n"(t...)` | an operation of that kind |
| `~x`, `~x...` | the operands bound |
| `$(v)` | `v` if it is an operand (a `Value`, a `GlobalRef`, ...), else the literal `v` |

The left-hand side's root is a call or kind pattern, and `~x...` comes last. The
right-hand side's root is a call or kind template, or a single `~x`, which forwards the
matched result to `x`. The outermost operation of a template replaces the matched one in
place, keeping its result and its type; one nested inside it is inserted before it, with
the type that `result_type(driver, h, operands, root)` gives (`h` is the function or kind,
`root` the matched result). In a template, `$(v)` of an operand form (a `Value`, a
`GlobalRef`, ...) is that operand, and of any other object a literal. Only operations
without regions and with one result are matched and made, never a terminator; a
declarative rule declines where a token names the matched operation; and a rule
names a Julia call by its function, never by the kind `julia.call` or `julia.invoke`.
`one_use` counts the uses the operand has when the rule is tried.

`@rewriter lhs => f` matches the same way and rewrites with a function
`f(driver, op, match) -> Bool`, which returns `false` to decline. It edits only through the
driver: `insert!(driver, pos, h, args...; type)`, `replace!(driver, op, h, args...)`,
`replace!(driver, op => values)`, `replace_uses!(driver, ...)` and `erase!(driver, op)`, which
do what the primitives do and queue what changed. The match has two properties to read:
`match.bindings`, a dictionary from the names of the pattern to the operands they bound, and
`match.ops`, the operations matched, the root first. A guard is called as
`guard(match, driver)` and must return `true` for the rule to fire. The driver's `ir` and
`context` (the `context` keyword of `rewrite!`) are for the guard and the function to read.

```julia
# For integer multiplication by a literal: a binding read would be dropped by the rewrite.
power_of_two(c) = c isa R.Literal && c.value isa Int && c.value > 0 && ispow2(c.value)

function shift!(d, op, m)
    c, x = m.bindings[:c], m.bindings[:x]
    power_of_two(c) && x isa R.Value || return false
    R.replace!(d, op, Base.shl_int, x, trailing_zeros(c.value))
    return true
end

rules = R.RewriteRule[
    R.@rewrite(Base.add_int(~x, $(0)) => ~x)
    R.@rewriter(Base.mul_int(~c, ~x) => shift!)
    R.@rewriter(Base.mul_int(~x, ~c) => shift!)
]
```

## A pass, run to execution

This pass takes the example of the first section further: it specializes the function for
a known argument, strength-reduces multiplications by powers of two with the rules above,
folds the `if`s whose condition became a constant, and runs the package's passes. Then it
exports the result and runs it against the original on a range of inputs.

```julia
function scale(x::Int, n::Int, double::Bool)
    s = 0
    for i in 1:n
        t = 8i + (x + 1) * (x + 1)
        s += double ? 2t : t
    end
    return s
end

ir = with(R.DEBUG => true) do
    code, _ = only(Base.code_ircode(scale, (Int, Int, Bool)))
    R.structurize(code; profile = :single_exit)
end

# Every call site passes `double = true`: a substitution that computes the same there.
double = R.arguments(ir, R.ROOT)[4]
R.replace_uses!(ir, double => R.Literal(true))

result_type(d, h, args, root) = R.type(d.ir, root)
@assert R.rewrite!(ir, rules; result_type) >= 2      # `8i` and `2t`

# An `if` on a constant becomes the arm it takes, where nothing but the arms' final
# `yield`s completes the `if` (under `:exits`, a `break` nested in the arm may), and the
# yield passes values that evaluate to nothing new where they are used instead: no binding
# it reads, no absent input (`effects` of a terminator speaks of what it evaluates).
function fold_ifs!(ir)
    ifs = R.Op[]
    R.walk(op -> R.kind(ir, op) == k"core.if" && push!(ifs, op), ir)
    n = 0
    for op in ifs
        R.isalive(ir, op) || continue
        c = R.known_constant(ir, R.operand(ir, op, :cond))
        c === nothing && continue
        arm = R.region(ir, op, something(c) ? :then : :else)
        y = R.terminator(ir, arm)
        R.kind(ir, y) == k"core.yield" && R.effects(ir, y).removable || continue
        ends = [R.terminator(ir, r) for r in R.regions(ir, op)]
        all(tr -> R.source_op(tr) in ends, R.incoming(ir, R.completion(op))) || continue
        values = collect(R.operands(ir, y, :values))
        any(v -> v isa R.Absent, values) && continue
        R.batch!(ir) do
            R.move_body!(ir, arm, R.before(op))
            R.replace!(ir, op => values)
        end
        n += 1
    end
    return n
end
@assert fold_ifs!(ir) >= 1

R.dce!(ir)
@assert R.cse!(ir) >= 1                  # the second `x + 1`
@assert R.licm!(ir) >= 1                 # `x + 1` and the product, out of the loop
R.verify(ir; profile = :single_exit)

R.expand_loops!(ir)
out = Core.Compiler.IRCode(ir)
out.argtypes[1] = Tuple{}
g = Core.OpaqueClosure(out)
for x in -3:3, n in (-1, 0, 1, 7)
    @assert g(x, n, false) == scale(x, n, true)
end
```

The specialized function ignores its third argument, so it runs as `scale(x, n, true)`
whatever it is given.
