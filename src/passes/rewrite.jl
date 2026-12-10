# A greedy rewriter, after MLIR's GreedyPatternRewriteDriver: rules match an operation by
# its head and the operations that define its operands, and rewrite it in place, to one of
# its operands, or by a function of the caller's. The head of a `julia.call` or
# `julia.invoke` is its callee, of any other operation its kind; a rule names either. A LIFO
# worklist, seeded in program order, is processed until it is empty; what a rewrite changes
# is queued again by the driver's own edit functions (docs/design.md §3.6: the notifications
# are the driver's): the replaced operation and the users of its result, and for every value
# an operation stops using, the operation defining it and its other users (one may now be
# dead, or a `one_use` operand). A rule may read further than that (a guard, the caller's
# `constant`), so the worklist is seeded again from the whole IR until a round changes
# nothing, as MLIR's driver iterates; that last round is what shows the result is a
# fixpoint. (The rules' syntax is in the docstring of `@rewrite`.)

abstract type PatternNode end
# `func` is the head: a `Kind`, or the function a call calls
struct PCall <: PatternNode; func::Any; operands::Vector{PatternNode}; end
struct PBind <: PatternNode; name::Symbol; end
struct PTypedBind <: PatternNode; name::Symbol; type::Type; end
struct POneUse <: PatternNode; inner::PatternNode; end
struct PLiteral <: PatternNode; val::Any; end
struct PSplat <: PatternNode; name::Symbol; end

abstract type RewriteNode end
struct RCall <: RewriteNode; func::Any; operands::Vector{RewriteNode}; end
struct RBind <: RewriteNode; name::Symbol; end
struct RConst <: RewriteNode; val::Any; end
struct RSplat <: RewriteNode; name::Symbol; end
# a function `(driver, op, match) -> Bool` that rewrites `op` with the driver's edits, or
# declines (`false`, having edited nothing) so that the next rule is tried
struct RFunc <: RewriteNode; func::Any; end

"""
    RewriteRule(lhs, rhs, guard=nothing)

A rule of [`rewrite!`](@ref), made by [`@rewrite`](@ref) or [`@rewriter`](@ref).
`guard(match, driver) -> Bool`, if given, must hold for the rule to fire.
"""
struct RewriteRule
    lhs::PCall
    rhs::RewriteNode
    guard::Any
end
RewriteRule(lhs::PCall, rhs::RewriteNode) = RewriteRule(lhs, rhs, nothing)

"""
    @rewrite lhs => rhs
    @rewrite(lhs => rhs, guard)

A declarative [`RewriteRule`](@ref) for [`rewrite!`](@ref): when `lhs` matches an
operation (and `guard(match, driver)`, if given, holds), the operation is rewritten to
`rhs`. Only operations that own no regions, are not terminators and have one result are
matched and made, and the rule declines where a token names the matched operation. A rule matches shape: that `rhs` computes what `lhs` did, and evaluates
what it evaluated, is the rule author's to know.

The left-hand side is a pattern whose root is a call or kind pattern:

- `f(p...)`: a `julia.call` or `julia.invoke` of the function `f` (by identity, as
  [`callee`](@ref) resolves it) whose arguments match the patterns `p...`;
- `k"dialect.name"(p...)`: an operation of that kind whose operands match `p...`;
- `~x`: any operand, bound to the name `x`; a name bound twice must bind the same operand;
- `~x::T`: a value whose [`type`](@ref) is within `T`, or a literal whose object is of
  such a type (the object as held, so a quoted one is a `QuoteNode`); a binding never
  matches;
- `~x...`: the remaining operands, bound to `x` as a vector (last in its list);
- `one_use(p)`: `p`, where the matched operand is a value with exactly one use when the
  rule is tried;
- `\$(v)`: a literal holding an object `isequal` to `v`, or a value that the `constant`
  function given to `rewrite!` knows to be equal to `v`.

The right-hand side is a template whose root is a call or kind template, or a single
`~x`:

- `f(t...)`: a call of the function `f`, named by a literal, with the operands `t...`;
- `k"dialect.name"(t...)`: an operation of that kind;
- `~x`, `~x...`: the operands bound to `x`;
- `\$(v)`: `v` itself if it is an operand (a `Value`, `GlobalRef`, ...), else the
  literal `v`.

The outermost operation of the right-hand side replaces the matched operation in place,
keeping its result and its type; each nested one is inserted before it, with the type the
`result_type` function given to `rewrite!` answers. A right-hand side that is only `~x`
replaces the matched operation's result by `x`. A rule names a Julia call by its function,
never by the kind `julia.call` or `julia.invoke`. For example:

    rules = RewriteRule[
        @rewrite(Base.mul_int(~x, \$(1)) => ~x)
        @rewrite k"tile.addf"(one_use(k"tile.mulf"(~x, ~y)), ~z) => k"tile.fma"(~x, ~y, ~z)
    ]
    rewrite!(ir, rules; result_type)

For a rewrite that a template cannot express, see [`@rewriter`](@ref).
"""
macro rewrite(ex, guard = nothing)
    ex isa Expr && ex.head === :call && ex.args[1] === :(=>) ||
        error("@rewrite expects: lhs => rhs")
    esc(:($RewriteRule($(compile_lhs(ex.args[2])), $(compile_rhs(ex.args[3])), $guard)))
end

"""
    @rewriter lhs => f

A rule that matches like [`@rewrite`](@ref) and rewrites with `f(driver, op, match) ->
Bool`, which edits only through the driver ([`insert!`](@ref), [`replace!`](@ref),
[`replace_uses!`](@ref), [`erase!`](@ref) on the driver) or returns `false` to decline,
having edited nothing. `match.bindings` maps each name of the pattern to the operand it
bound (a vector of them for `~x...`), and `match.ops` lists the operations matched, the
root first and then those of the nested patterns in the order they are written.
`driver.ir` is the IR and `driver.context` the `context` given to [`rewrite!`](@ref).
"""
macro rewriter(ex)
    ex isa Expr && ex.head === :call && ex.args[1] === :(=>) ||
        error("@rewriter expects: lhs => f")
    esc(:($RewriteRule($(compile_lhs(ex.args[2])), $RFunc($(ex.args[3])))))
end

# `~x...` parses as `Expr(:..., :(~x))`
splat_name(ex) = ex isa Expr && ex.head === :... && length(ex.args) == 1 &&
                 (i = ex.args[1]; i isa Expr && i.head === :call && i.args[1] === :~ &&
                  length(i.args) == 2) ? ex.args[1].args[2] : nothing

function compile_lhs(ex)
    ex isa Expr && ex.head === :$ && return :($PLiteral($(ex.args[1])))
    s = splat_name(ex)
    s === nothing || return :($PSplat($(QuoteNode(s))))
    ex isa Expr && ex.head === :call || error("@rewrite left-hand side: expected a call, got $ex")
    f = ex.args[1]
    if f === :~
        x = ex.args[2]
        x isa Expr && x.head === :(::) &&
            return :($PTypedBind($(QuoteNode(x.args[1])), $(x.args[2])))
        return :($PBind($(QuoteNode(x))))
    end
    f === :one_use && return :($POneUse($(compile_lhs(ex.args[2]))))
    return :($PCall($f, $PatternNode[$(map(compile_lhs, ex.args[2:end])...)]))
end

function compile_rhs(ex)
    ex isa Expr && ex.head === :$ && return :($RConst($(ex.args[1])))
    s = splat_name(ex)
    s === nothing || return :($RSplat($(QuoteNode(s))))
    ex isa Expr && ex.head === :call ||
        error("@rewrite right-hand side: expected a call or `\$v`, got $ex")
    ex.args[1] === :~ && return :($RBind($(QuoteNode(ex.args[2]))))
    return :($RCall($(ex.args[1]), $RewriteNode[$(map(compile_rhs, ex.args[2:end])...)]))
end


## the driver

"""
    RewriteDriver

The state of one [`rewrite!`](@ref), which guards and rewrite functions are given: the IR
(`driver.ir`), the caller's `driver.context`, and the worklist. A rewrite function edits
through the driver, with its methods of [`insert!`](@ref), [`replace!`](@ref),
[`replace_uses!`](@ref) and [`erase!`](@ref), which queue what they change, and edits the
IR in no other way: the driver keeps what it learned of each operation (its head) until
one of these says it changed. A function that declines edits nothing. `driver.ir` and
`driver.context` are what a rule reads; the rest of the driver is private.
"""
mutable struct RewriteDriver
    ir::IR
    rules::IdDict{Any, Vector{RewriteRule}}     # by the head of their root
    heads::OpMap{Any}                           # an operation's head (see `head`)
    work::Vector{Op}
    queued::BitVector
    constant::Any                               # (driver, v::Value) -> Union{Some, Nothing}
    result_type::Any                            # (driver, head, operands, root) -> type
    context::Any
    edits::Int                                  # edits made through the driver so far
end

"""
    MatchResult

What a rule's left-hand side bound, as given to its guard and rewrite function:
`match.bindings` (by name: an operand as [`operands`](@ref) gives it, a `Vector` of them for
`~x...`), and `match.ops`, the operations it matched: the root first, then the nested
ones of the pattern in the order they are written. A rule reads them and does not modify
them; the constructor and the container types are not part of the API.
"""
struct MatchResult
    bindings::Dict{Symbol, Any}
    ops::Vector{Op}
end

iscall(ir::IR, op::Op) = (k = ir.op_kind[op.id]; k == K_JL_CALL || k == K_JL_INVOKE)

# Whether the driver matches and makes operations like `op`: no regions, one result.
matchable(ir::IR, op::Op) = ir.op_regions[op.id] == 0 && ir.op_nres[op.id] == 1 &&
                            !isterminator(ir.op_kind[op.id])

# The head of `op`: the callee of a call, else its kind; `UNKNOWN` (which no rule names)
# for a call of an unknown function or an operation the driver does not match.
function head(d::RewriteDriver, op::Op)
    isalive(d.ir, op) && matchable(d.ir, op) || return UNKNOWN
    iscall(d.ir, op) || return d.ir.op_kind[op.id]
    f = d.heads[op]
    if f === UNRESOLVED
        # without Julia's facts (a bare IR) only a literal callee is known
        c = d.ir.ext isa JuliaInfo || operand(d.ir, op, :callee) isa Literal ?
            callee(d.ir, op) : nothing
        f = d.heads[op] = c === nothing ? UNKNOWN : something(c)
    end
    return f
end
struct Unresolved end
const UNRESOLVED = Unresolved()             # not looked up yet
struct Unknown end
const UNKNOWN = Unknown()

# The arguments of `op` as a rule sees them: a call's operands after the callee, any
# other operation's operands.
rule_arguments(d::RewriteDriver, op::Op) =
    Any[(iscall(d.ir, op) ? operands(d.ir, op, :args) : operands(d.ir, op))...]

# A new operation of head `h` (a kind, or the function a call calls) with `args`.
new_operands(@nospecialize(h), args) =
    h isa Kind ? Any[map(as_operand, args)...] : Any[Literal(h), map(as_operand, args)...]
function new_kind(@nospecialize(h))
    h in (K_JL_CALL, K_JL_INVOKE) &&
        throw(ArgumentError("a rule makes a Julia call by naming its callee, not its kind"))
    return h isa Kind ? h : K_JL_CALL
end

# Queue `op` to be matched again. Its head is resolved again too: what changed may be
# its callee operand.
function requeue!(d::RewriteDriver, op::Op)
    isalive(d.ir, op) && matchable(d.ir, op) || return
    d.heads[op] = UNRESOLVED
    op.id > length(d.queued) && append!(d.queued, falses(nops(d.ir) - length(d.queued)))
    d.queued[op.id] && return
    d.queued[op.id] = true
    push!(d.work, op)
    return
end

# Queue the operations that use `v`.
requeue_users!(d::RewriteDriver, v::Value) = foreach(op -> requeue!(d, op), users(d.ir, v))

# The values `op` uses, to queue with `dropped!` once it no longer does.
used_values(d::RewriteDriver, op::Op) =
    Value[o for o in operands(d.ir, op) if o isa Value]

# Queue what may match now that the values in `vs` lost a use: their definitions (which
# may be dead) and their other users (a `one_use` operand may now be one).
function dropped!(d::RewriteDriver, vs)
    for v in vs
        isalive(d.ir, v) || continue
        x = matched_def(d, v)
        x === nothing || requeue!(d, x)
        requeue_users!(d, v)
    end
    return
end

# Whether `op` can go: nothing uses its results or names it by token.
unused(d::RewriteDriver, op::Op) =
    all(v -> nuses(d.ir, v) == 0, results(d.ir, op)) && isempty(token_uses(d.ir, op))

"""
    insert!(driver, pos, h, args...; type) -> Value

An operation of kind `h`, or a call of the function `h`, with `args` (as [`operands`](@ref) gives
operands; any other object is a literal), whose result has type `type`, made at `pos` and
queued.
"""
function Base.insert!(d::RewriteDriver, pos::Position, @nospecialize(h), @nospecialize(args...);
                      type)
    op = insert!(d.ir, pos, new_kind(h), new_operands(h, args)...; types = (type,))
    d.edits += 1
    requeue!(d, op)
    d.heads[op] = h
    return only(results(d.ir, op))
end

"""
    replace!(driver, op, h, args...) -> op

`op` made an operation of kind `h`, or a call of the function `h`, with `args`, in place
(see [`replace!`](@ref)), keeping its result (and its type); it, the users of its result
and what it used are queued.
"""
function replace!(d::RewriteDriver, op::Op, @nospecialize(h), @nospecialize(args...))
    v = only(results(d.ir, op))
    old = used_values(d, op)
    replace!(d.ir, op, new_kind(h), new_operands(h, args)...; types = (type(d.ir, v),))
    d.edits += 1
    requeue!(d, op)
    d.heads[op] = h
    requeue_users!(d, v)
    dropped!(d, old)
    return op
end

"""
    replace!(driver, op => values)

`replace!(ir, op => values)` for an operation without regions, which queues, once it is
done, the users of `op`'s results (which now use `values`) and what `op` used.
"""
function replace!(d::RewriteDriver, p::Pair{Op})
    op, xs = p
    checkop(d.ir, op)
    d.ir.op_regions[op.id] == 0 ||
        throw(ArgumentError("the driver forwards the results of operations without regions"))
    affected = Op[u for v in results(d.ir, op) for u in users(d.ir, v)]
    old = used_values(d, op)
    replace!(d.ir, op => map(as_operand, xs))
    d.edits += 1
    foreach(u -> requeue!(d, u), affected)
    dropped!(d, old)
    return
end

"""
`replace_uses!` that queues the users of the values replaced (which now use the
replacements) and the operations defining the values replaced.
"""
function replace_uses!(d::RewriteDriver, pairs::Pair...)
    pairs = filter(((v, x),) -> v !== x, pairs)
    isempty(pairs) && return 0
    for (v, _) in pairs
        requeue_users!(d, v)
    end
    n = replace_uses!(d.ir, (v => as_operand(x) for (v, x) in pairs)...)
    d.edits += 1
    dropped!(d, (v for (v, _) in pairs))
    return n
end

"""
    erase!(driver, op)

`erase!` that queues what the operation used, which may now be unused.
"""
function erase!(d::RewriteDriver, op::Op)
    old = used_values(d, op)
    erase!(d.ir, op)
    d.edits += 1
    dropped!(d, old)
    return
end

as_operand(@nospecialize(x)) =
    x isa Union{Value, Literal, GlobalRef, Absent, Token} ? x : Literal(x)


## matching

function merge_bindings!(dest::Dict{Symbol, Any}, src::Dict{Symbol, Any})
    for (k, v) in src
        if haskey(dest, k)
            isequal(dest[k], v) || return false
        else
            dest[k] = v
        end
    end
    return true
end

# The operation that defines `x`, if `x` is the result of one the driver matches.
function matched_def(d::RewriteDriver, @nospecialize(x))
    op = defining_op(d.ir, x)
    return op !== nothing && matchable(d.ir, op) ? op : nothing
end

function pattern_match(d::RewriteDriver, @nospecialize(x), pat::PCall)
    op = matched_def(d, x)
    op === nothing && return nothing
    return match_call(d, op, pat)
end

function match_call(d::RewriteDriver, op::Op, pat::PCall)
    head(d, op) === pat.func || return nothing
    args = rule_arguments(d, op)
    splat = !isempty(pat.operands) && last(pat.operands) isa PSplat
    n = splat ? length(pat.operands) - 1 : length(pat.operands)
    (splat ? length(args) >= n : length(args) == n) || return nothing
    bindings = Dict{Symbol, Any}()
    splat && (bindings[(last(pat.operands)::PSplat).name] = args[n+1:end])
    m = MatchResult(bindings, Op[op])
    for i in 1:n
        sub = pattern_match(d, args[i], pat.operands[i])
        sub === nothing && return nothing
        merge_bindings!(m.bindings, sub.bindings) || return nothing
        append!(m.ops, sub.ops)
    end
    return m
end

pattern_match(d::RewriteDriver, @nospecialize(x), pat::PBind) =
    MatchResult(Dict{Symbol, Any}(pat.name => x), Op[])

function pattern_match(d::RewriteDriver, @nospecialize(x), pat::PTypedBind)
    T = x isa Value ? type(d.ir, x) : x isa Literal ? typeof(x.value) : nothing
    T isa Type && T <: pat.type || return nothing
    return MatchResult(Dict{Symbol, Any}(pat.name => x), Op[])
end

function pattern_match(d::RewriteDriver, @nospecialize(x), pat::POneUse)
    x isa Value && nuses(d.ir, x) == 1 || return nothing
    return pattern_match(d, x, pat.inner)
end

# `isequal`, for a literal and for a value the caller knows: signed zeros differ, and so
# does `missing` from anything else.
function pattern_match(d::RewriteDriver, @nospecialize(x), pat::PLiteral)
    hit = x isa Literal ? isequal(x.value, pat.val) :
          x isa Value && d.constant !== nothing &&
              (c = d.constant(d, x); c !== nothing && isequal(something(c), pat.val))
    return hit ? MatchResult(Dict{Symbol, Any}(), Op[]) : nothing
end


## rewriting

rhs_operand(d, pos, node::RBind, m, root) = m.bindings[node.name]
rhs_operand(d, pos, node::RConst, m, root) = as_operand(node.val)
function rhs_operand(d::RewriteDriver, pos, node::RCall, m, root)
    args = rhs_arguments(d, pos, node, m, root)
    return insert!(d, pos, node.func, args...;
                   type = d.result_type(d, node.func, args, root))
end
function rhs_arguments(d::RewriteDriver, pos, node::RCall, m, root)
    args = Any[]
    for sub in node.operands
        sub isa RSplat ? append!(args, m.bindings[sub.name]) :
                         push!(args, rhs_operand(d, pos, sub, m, root))
    end
    return args
end

function apply!(d::RewriteDriver, op::Op, rule::RewriteRule, m::MatchResult)
    rhs = rule.rhs
    rhs isa RFunc && return rhs.func(d, op, m)::Bool
    # an operation named by a token (one that orders it) cannot be replaced
    isempty(token_uses(d.ir, op)) || return false
    if rhs isa RBind
        replace!(d, op => (m.bindings[rhs.name],))
    elseif rhs isa RCall
        root = only(results(d.ir, op))
        replace!(d, op, rhs.func, rhs_arguments(d, before(op), rhs, m, root)...)
    else
        error("a rule's right-hand side is a call, a binding or a function, not $rhs")
    end
    return true
end

"""
    rewrite!(ir, rules; result_type, constant=nothing, context=nothing) -> Int

Apply `rules` ([`RewriteRule`](@ref)s) to the operations of `ir` until none fires;
returns how many fired. An operation whose result is unused, that
no token names and that is [`removable`](@ref) is erased when the driver meets it. `constant(driver, v)` says what constant a value is
known to be (`\$(v)` patterns), `result_type(driver, h, args, root)` the type of an
operation of head `h` a right-hand side makes inside the outermost one (`root` is the
matched operation's result); `context` is for the rules' guards and functions
(`driver.context`).

A rule set that does not reach a fixed point (two rules that undo each other) is an
error: when the rules have fired more than 100,000 times plus 100 times per operation of
`ir`, in all, `rewrite!` throws, and the rewrites made until then stay, that one included, the
IR as valid as the rules left it. Erasing unused operations, and a rewrite function that
declines, do not count.
"""
function rewrite!(ir::IR, rules::AbstractVector{RewriteRule}; result_type,
                  constant = nothing, context = nothing)
    byfunc = IdDict{Any, Vector{RewriteRule}}()
    for r in rules
        r.lhs.func in (K_JL_CALL, K_JL_INVOKE) &&
            throw(ArgumentError("a rule names a Julia call by its callee, not by its kind"))
        push!(get!(Vector{RewriteRule}, byfunc, r.lhs.func), r)
    end
    d = RewriteDriver(ir, byfunc, OpMap{Any}(UNRESOLVED), Op[], falses(nops(ir)), constant,
                      result_type, context, 0)
    n = 0
    limit = MAX_REWRITES + 100 * nops(ir)
    while true
        seed = Op[]
        walk(op -> matchable(ir, op) && push!(seed, op), ir)
        foreach(op -> requeue!(d, op), Iterators.reverse(seed))
        edits = d.edits
        n = drain!(d, n, limit)
        d.edits == edits && break
    end
    return n
end

# How many rewrites one `rewrite!` makes, besides 100 per operation, before it takes its
# rules not to reach a fixed point: far more than a rule set that does reach one makes.
const MAX_REWRITES = 100_000

# Process the worklist until it is empty, `n` rules having fired before; more than
# `limit` in all is an error.
function drain!(d::RewriteDriver, n::Int, limit::Int)
    ir = d.ir
    while !isempty(d.work)
        op = pop!(d.work)
        op.id <= length(d.queued) && (d.queued[op.id] = false)
        isalive(ir, op) || continue
        if unused(d, op) && removable(ir, op)
            erase!(d, op)
            continue
        end
        for rule in get(d.rules, head(d, op), RewriteRule[])
            m = match_call(d, op, rule.lhs)
            m === nothing && continue
            rule.guard === nothing || rule.guard(m, d)::Bool || continue
            apply!(d, op, rule, m) || continue
            n += 1
            n > limit && error("rewrite! made more than $limit rewrites, its bound: its " *
                               "rules may not reach a fixed point")
            break
        end
    end
    return n
end
