# Follow MLIR's greedy rewrite driver. Seed a LIFO worklist so the first pass
# visits operations in program order. Edits requeue affected definitions and
# users. Guards and constant queries can inspect more distant operations, so
# scan the full IR again after any edits. A round without edits establishes
# that no rule can fire.

abstract type PatternNode end
# The pattern head is a function for Julia calls and a Kind for other operations.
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
# A custom rewriter returns false without editing to let the next rule try.
struct RFunc <: RewriteNode; func::Any; end

"""
    RewriteRule(lhs, rhs, guard=nothing)

Construct a rule for [`rewrite!`](@ref). Use [`@rewrite`](@ref) or [`@rewriter`](@ref)
to build a rule from a pattern. If supplied, `guard(match, driver)` must return
`true` for the rule to fire.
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

Build a declarative [`RewriteRule`](@ref) for [`rewrite!`](@ref). Replace an operation
that matches `lhs` with `rhs` if the optional `guard(match, driver)` returns `true`.
Rules match and create single-result operations without nested regions. They skip
terminators and decline to replace a root named by a token. The rule author must
ensure that the replacement preserves the result and all observable effects,
including those of evaluating operands.

The left-hand side starts with a call or kind pattern. Use the same forms for
nested patterns to match the operations that define the operands.

- `f(p...)` matches a `julia.call` or `julia.invoke` whose [`callee`](@ref) is
  identical to `f` and whose arguments match `p...`.
- `k"dialect.name"(p...)` matches an operation of that kind with operands matching
  `p...`. Always name Julia calls by function.
- `~x` binds any operand to `x`. Repeated occurrences must bind the same operand.
- `~x::T` matches a value whose [`type`](@ref) is a subtype of `T`, or a literal
  whose stored object is an instance of `T`. A quoted object is a `QuoteNode`.
  Global bindings never match this pattern.
- `~x...` binds the remaining operands to `x` as a vector. It must come last.
- `one_use(p)` matches `p` only if the operand is a value with exactly one use
  when the driver tries the rule.
- `\$(v)` matches a literal or a known constant equal to `v` under `isequal`.
  For values, the driver queries the `constant` callback supplied to `rewrite!`.

The right-hand side is a call or kind template, or a single `~x`.

- `f(t...)` creates a call with literal callee `f` and arguments `t...`.
- `k"dialect.name"(t...)` creates an operation of that kind.
- `~x` uses the operand bound to `x`. Use `~x...` to splice a vector of operands.
- `\$(v)` inserts `v` directly if it is an operand (such as a `Value` or `GlobalRef`)
  and wraps any other object in a literal.

The outermost operation replaces the matched root in place, keeping its result
and type. The driver inserts nested operations before the root and determines
their types with the `result_type` callback. A single `~x` replaces the root's
result with `x` and removes the root.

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

Match `lhs` as in [`@rewrite`](@ref) and call `f(driver, op, match)`. Return `true`
after a successful rewrite or `false` without editing to try the next rule. Make all
edits through the driver's [`insert!`](@ref), [`replace!`](@ref),
[`replace_uses!`](@ref) and [`erase!`](@ref) methods.

`match.bindings` maps pattern names to operands or, for `~x...`, vectors of operands.
`match.ops` lists the root first, followed by nested operations in pattern order.
`driver.ir` gives access to the IR and `driver.context` holds the `context` supplied
to [`rewrite!`](@ref).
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


## Rewrite driver

"""
    RewriteDriver

State shared by the guards and rewrite functions in one call to [`rewrite!`](@ref).
Rules may read `driver.ir` and `driver.context`. The other fields are private.

Use the driver's [`insert!`](@ref), [`replace!`](@ref), [`replace_uses!`](@ref)
and [`erase!`](@ref) methods for all edits. They update the worklist and invalidate
cached operation heads. A rewrite function that declines a match must leave the IR
unchanged.
"""
mutable struct RewriteDriver
    ir::IR
    rules::IdDict{Any, Vector{RewriteRule}}     # indexed by root pattern head
    heads::OpMap{Any}                           # cached operation heads
    work::Vector{Op}
    queued::BitVector
    constant::Any                               # (driver, v::Value) -> Union{Some, Nothing}
    result_type::Any                            # (driver, head, operands, root) -> type
    context::Any
    edits::Int                                  # edits made through the driver so far
end

"""
    MatchResult

Read-only result of matching a rule, passed to its guard and rewrite function.

- `match.bindings` maps each pattern name to an operand as returned by
  [`operands`](@ref), or a vector of operands for `~x...`.
- `match.ops` lists matched operations in pattern order, starting with the root.

The constructor and concrete container types are private.
"""
struct MatchResult
    bindings::Dict{Symbol, Any}
    ops::Vector{Op}
end

iscall(ir::IR, op::Op) = (k = ir.op_kind[op.id]; k == K_JL_CALL || k == K_JL_INVOKE)

# The same restrictions apply to matched and newly created operations.
matchable(ir::IR, op::Op) = ir.op_regions[op.id] == 0 && ir.op_nres[op.id] == 1 &&
                            !isterminator(ir.op_kind[op.id])

# Index rules by callee for Julia calls and by kind otherwise. No rule can
# match UNKNOWN, which also covers calls with unresolved callees.
function head(d::RewriteDriver, op::Op)
    isalive(d.ir, op) && matchable(d.ir, op) || return UNKNOWN
    iscall(d.ir, op) || return d.ir.op_kind[op.id]
    f = d.heads[op]
    if f === UNRESOLVED
        # Without Julia's inference facts, only literal callees are known.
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

# Call patterns match the callee separately from the arguments.
rule_arguments(d::RewriteDriver, op::Op) =
    Any[(iscall(d.ir, op) ? operands(d.ir, op, :args) : operands(d.ir, op))...]

# A Julia call stores the callee as its first operand.
new_operands(@nospecialize(h), args) =
    h isa Kind ? Any[map(as_operand, args)...] : Any[Literal(h), map(as_operand, args)...]
function new_kind(@nospecialize(h))
    h in (K_JL_CALL, K_JL_INVOKE) &&
        throw(ArgumentError("a rule makes a Julia call by naming its callee, not its kind"))
    return h isa Kind ? h : K_JL_CALL
end

# Invalidate the cached head even for queued operations. An edit may have
# changed the callee.
function requeue!(d::RewriteDriver, op::Op)
    isalive(d.ir, op) && matchable(d.ir, op) || return
    d.heads[op] = UNRESOLVED
    op.id > length(d.queued) && append!(d.queued, falses(nops(d.ir) - length(d.queued)))
    d.queued[op.id] && return
    d.queued[op.id] = true
    push!(d.work, op)
    return
end

requeue_users!(d::RewriteDriver, v::Value) = foreach(op -> requeue!(d, op), users(d.ir, v))

# Save the old operands before an edit so dropped! can revisit them.
used_values(d::RewriteDriver, op::Op) =
    Value[o for o in operands(d.ir, op) if o isa Value]

# Losing a use can make a definition dead or let a remaining user match
# a one_use pattern.
function dropped!(d::RewriteDriver, vs)
    for v in vs
        isalive(d.ir, v) || continue
        x = matched_def(d, v)
        x === nothing || requeue!(d, x)
        requeue_users!(d, v)
    end
    return
end

unused(d::RewriteDriver, op::Op) =
    all(v -> nuses(d.ir, v) == 0, results(d.ir, op)) && !has_token_uses(d.ir, op)

"""
    insert!(driver, pos, h, args...; type) -> Value

Insert and queue an operation of kind `h` or a call to function `h` at `pos`.
Return its single result of type `type`. Pass operands as [`operands`](@ref) returns
them. The driver treats other objects as literals.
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

Replace `op` in place with an operation of kind `h` or a call to function `h`,
keeping its result and type (see [`replace!`](@ref)). Queue `op`, its result's
users, and the definitions and users of its former operands.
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

Replace the results of `op` with `values` and erase `op`, as in
`replace!(ir, op => values)`. The operation must have no regions. Queue the
affected users and revisit the definitions and users of its former operands.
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
Replace uses as in `replace_uses!(ir, pairs...)`. Queue affected users and the
operations that defined the replaced values.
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

Erase `op` and revisit its operands. Their definitions may now be dead.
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


## Matching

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

# Follow a value to its definition only if the driver can match it.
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

# Use the same comparison for literals and known constants. It distinguishes
# signed zeros and matches missing only with itself.
function pattern_match(d::RewriteDriver, @nospecialize(x), pat::PLiteral)
    hit = x isa Literal ? isequal(x.value, pat.val) :
          x isa Value && d.constant !== nothing &&
              (c = d.constant(d, x); c !== nothing && isequal(something(c), pat.val))
    return hit ? MatchResult(Dict{Symbol, Any}(), Op[]) : nothing
end


## Rewriting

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
    # A token refers to the operation itself, so forwarding its result is insufficient.
    !has_token_uses(d.ir, op) || return false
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

Apply each [`RewriteRule`](@ref) in `rules` until no rule fires. Return the
number of successful rewrites. The driver also erases [`removable`](@ref) operations
it visits if their results are unused and no token names them.

- `result_type(driver, h, args, root)` supplies the result type of a nested operation
  with head `h` and operands `args` on the right-hand side. `root` is the matched
  operation's result. The outermost replacement keeps that result's type. The
  callback is required even if no rule creates nested operations.
- `constant(driver, v)` returns `Some(c)` if value `v` is known to equal the constant
  `c`, or `nothing` otherwise. Without this callback, `\$(x)` matches literals only.
- `context` is available to guards and rewrite functions as `driver.context`.

Rules that undo one another can prevent convergence. The driver throws after more
than 100,000 successful rewrites plus 100 per operation in the initial IR. All edits
remain in place, including the rewrite that exceeded the limit. The rules are
responsible for leaving the IR valid. Erasing unused operations and declining
matches do not count toward the limit.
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

# Allow a fixed budget for small inputs and scale it with the initial IR size.
const MAX_REWRITES = 100_000

# Count successful rewrites across all worklist rounds.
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
        for rule in get(d.rules, head(d, op), ())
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
