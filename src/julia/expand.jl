# Expand `scf` loops into `core` control flow for Julia IR and other targets
# that cannot express these loops directly.
#
#     scf.while %init {
#       before(%a): ...
#       scf.condition %c, %p
#     } {
#       after(%b): ...
#       yield %n
#     }
#   =>
#     loop %init { (%a):
#       ...
#       if %c { yield } else { break %p }
#       <after, %b = %p>
#       continue %n
#     }
#
# An inclusive counted loop visits `upper`. Guard entry with `lower <= upper`
# and test for the last iteration before incrementing. This avoids computing
# an unrepresentable value past the endpoint.
#
#     if upper < lower { yield %init } else {
#       loop %lower, %init { (%iv, %c):
#         ...body...
#         if %iv === %upper { break %n } else { yield }
#         continue %iv + %step, %n
#       }
#       yield <its results>
#     }
#
# An exclusive loop tests `iv < upper` before the body. Its contract ensures
# the increment after the last iteration fits. Both forms use the signedness
# of the induction variable for comparisons.
#
# Targets with a native counted loop can use `exclusive_loops!` instead.

# The bounds and step share the induction variable's fixed-width integer type.
counted_type(@nospecialize(T)) = T isa DataType && T <: Base.BitInteger

function for_problems(ir::IR, op::Op)
    problems = String[]
    args = arguments(ir, region(ir, op, :body))
    isempty(args) && return problems           # The kind check reports missing arguments.
    T = type(ir, first(args))
    counted_type(T) ||
        push!(problems, "the induction variable's type $T is not a fixed-width integer")
    for name in (:lower, :upper, :step)
        o = operand(ir, op, name)
        o isa Absent && continue
        S = operand_type(ir, o)
        S isa Type && T isa Type && S !== Any && T !== Any && S != T &&
            push!(problems, "`$name` has type $S, the induction variable $T")
    end
    return problems
end

"""
    expand_loops!(ir) -> ir

Replace every `scf.for` and `scf.while` with equivalent `core` control flow.
Run this pass before exporting such loops to Julia [`IRCode`](@ref). Loop
results and operations moved into the new loop keep their IDs.

- An `scf.while` becomes a `core.loop` that runs the before region and
  breaks with the payload when the condition is false. When possible, the
  payload values replace the corresponding arguments of the after region.
  Other arguments keep their identities as block results.
- An `scf.for` becomes a `core.loop` that carries the induction variable.
  Exclusive loops test `iv < upper` before the body. Inclusive loops enter
  only if `lower <= upper` and test `iv === upper` after the body, avoiding
  an increment past `upper`. Comparisons use the induction variable's
  signedness.

The pass requires Julia semantics (see [`setlayer!`](@ref)) and fixed-width
integer counters. It rejects a token that names a loop or one of its region
terminators because expansion removes those operations. These checks run
before any edits.
"""
function expand_loops!(ir::IR)
    loops = Op[]
    walk(ir) do op
        k = ir.op_kind[op.id]
        (k == K_SCF_FOR || k == K_SCF_WHILE) && push!(loops, op)
    end
    return expand!(ir, loops)
end

function token_targets(ir::IR)
    named = Set{Op}()
    walk(ir) do op
        for o in all_words(ir, op)
            istoken(o) && push!(named, token(o))
        end
    end
    return named
end

# `loops` must be in preorder.
function expand!(ir::IR, loops::Vector{Op})
    julia_semantics(ir)
    isempty(loops) && return ir
    # Check every loop before editing any of them.
    named = token_targets(ir)
    for op in loops
        # Expansion removes the loop and its terminators and moves the rest.
        gone = [op; [terminator(ir, r) for r in regions(ir, op)]]
        any(in(named), gone) &&
            throw(ArgumentError("cannot expand $op: a token names it or a terminator in it"))
        ir.op_kind[op.id] == K_SCF_FOR || continue
        T = type(ir, first(arguments(ir, region(ir, op, :body))))
        counted_type(T) ||
            throw(ArgumentError("cannot expand $op: its induction variable's type $T is not a fixed-width integer"))
    end
    subst = Dict{Value, Operand}()
    batch!(ir) do
        # Expand inner loops while their operands still have their original meaning.
        for op in Iterators.reverse(loops)
            ir.op_kind[op.id] == K_SCF_FOR ? expand_for!(ir, op) : expand_while!(ir, op, subst)
        end
        substitute_values!(ir, subst)
    end
    return ir
end

# `julia_call_summary` can prove these calls total without flags. Avoid
# compiling a separate method for each mix of literal and value operands.
jl_call!(b::Builder, @nospecialize(f), @nospecialize(args...); type) =
    value!(b, K_JL_CALL, Literal(f), args...; type)

function expand_while!(ir::IR, wh::Op, subst::Dict{Value, Operand})
    test_r, after = regions(ir, wh)
    loc = ir.op_loc[wh.id]
    b = Builder(ir, before(wh); loc)
    args = collect(arguments(ir, test_r))
    nres = length(results(ir, wh))
    lp = add!(b, K_LOOP, words(ir, wh)...; types = Any[type(ir, v) for v in results(ir, wh)],
              regions = 1, region_args = (Any[type(ir, v) for v in args],))
    swap_bindings!(ir, completion(wh), 1:nres, completion(lp), 1:nres)
    body = region(ir, lp, :body)
    swap_bindings!(ir, entry(test_r), eachindex(args), entry(body), eachindex(args))
    bb = Builder(ir, at_end(body); loc)
    move_ops!(ir, test_r, bb)
    cond = terminator(ir, test_r)
    cloc = ir.op_loc[cond.id]
    payload = collect(words(ir, cond))[2:end]
    iff = add!(bb, K_IF, words(ir, cond)[1]; regions = 2, loc = cloc)
    then_r, else_r = regions(ir, iff)
    add!(Builder(ir, at_end(then_r)), K_YIELD; loc = cloc)
    add!(Builder(ir, at_end(else_r)), K_BREAK; edges = ((completion(lp), payload),), loc = cloc)
    # Keep a block result for each argument the payload cannot safely replace.
    bargs = collect(arguments(ir, after))
    kept = Int[]
    for (k, (v, o)) in enumerate(zip(bargs, payload))
        !isabsent(o) && aliasable(ir.ext, ir, v, o) ? (subst[v] = o) : push!(kept, k)
    end
    if !isempty(kept)
        blk = add!(bb, K_BLOCK; types = Any[type(ir, bargs[k]) for k in kept], regions = 1,
                   loc = cloc)
        add!(Builder(ir, at_end(region(ir, blk, :body))), K_YIELD, payload[kept]...; loc = cloc)
        swap_bindings!(ir, entry(after), kept, completion(blk), eachindex(kept))
    end
    move_ops!(ir, after, bb)
    y = terminator(ir, after)
    add!(bb, K_CONTINUE; edges = ((entry(body), collect(words(ir, y))),),
         loc = ir.op_loc[y.id])
    discard!(ir, wh)
end

# Evaluate bindings and expressions once, in operand order, just before
# the loop. Expansion or widening can otherwise duplicate or delay reads.
function materialize_operands!(ir::IR, fo::Op)
    T = type(ir, first(arguments(ir, region(ir, fo, :body))))
    b = Builder(ir, before(fo); loc = ir.op_loc[fo.id])
    for (i, o) in enumerate(collect(operands(ir, fo)))
        evaluated(ir, o) || continue
        x = value!(b, K_JL_VALUE, o; type = i <= 3 ? T : operand_type(ir, o))
        setoperand!(ir, Use(fo, i), x)
    end
end

function expand_for!(ir::IR, fo::Op)
    materialize_operands!(ir, fo)
    lower, upper, step = words(ir, fo)[1:3]
    init = collect(words(ir, fo))[4:end]
    body = region(ir, fo, :body)
    args = collect(arguments(ir, body))
    iv = first(args)
    T = type(ir, iv)
    less = T <: Unsigned ? Core.Intrinsics.ult_int : Core.Intrinsics.slt_int
    restypes = Any[type(ir, v) for v in results(ir, fo)]
    loc = ir.op_loc[fo.id]
    b = Builder(ir, before(fo); loc)
    y = terminator(ir, body)
    next = collect(words(ir, y))
    yloc = ir.op_loc[y.id]

    # Build the shared loop body with the exit test before or after it.
    function counted_loop!(b, types, test_first::Bool)
        lp = add!(b, K_LOOP, lower, init...; types, regions = 1,
                  region_args = (Any[type(ir, v) for v in args],))
        lbody = region(ir, lp, :body)
        swap_bindings!(ir, entry(body), eachindex(args), entry(lbody), eachindex(args))
        bb = Builder(ir, at_end(lbody); loc)
        # Use the loop's source location for tests and the yield's for the increment.
        function exit_if!(c, on_true, vals)
            test = add!(bb, K_IF, c; regions = 2, loc)
            leave, stay = on_true ? regions(ir, test) : reverse(regions(ir, test))
            add!(Builder(ir, at_end(stay)), K_YIELD; loc)
            add!(Builder(ir, at_end(leave)), K_BREAK; edges = ((completion(lp), vals),), loc)
        end
        if test_first
            exit_if!(jl_call!(bb, less, iv, upper; type = Bool), false, args[2:end])
        end
        move_ops!(ir, body, bb)
        bb.loc = loc
        test_first || exit_if!(jl_call!(bb, Core.:(===), iv, upper; type = Bool), true, next)
        bb.loc = yloc
        iv2 = jl_call!(bb, Core.Intrinsics.add_int, iv, step; type = T)
        add!(bb, K_CONTINUE; edges = ((entry(lbody), Any[iv2; next]),), loc = yloc)
        return lp
    end

    if attributes(ir, fo).inclusive
        empty_range = jl_call!(b, less, upper, lower; type = Bool)
        iff = add!(b, K_IF, empty_range; types = restypes, regions = 2)
        then_r, else_r = regions(ir, iff)
        add!(Builder(ir, at_end(then_r)), K_YIELD, init...)
        eb = Builder(ir, at_end(else_r); loc)
        lp = counted_loop!(eb, restypes, false)
        add!(eb, K_YIELD, results(ir, lp)...)
        swap_bindings!(ir, completion(fo), eachindex(restypes), completion(iff), eachindex(restypes))
    else
        # The entry and final tests can see values outside the range known
        # inside the original body.
        redefined!(ir, iv)
        lp = counted_loop!(b, restypes, true)
        swap_bindings!(ir, completion(fo), eachindex(restypes), completion(lp), eachindex(restypes))
    end
    discard!(ir, fo)
end


## Lowering to exclusive counted loops

# For counters up to 32 bits, two extra bits suffice for a signed type to
# hold every value and the final increment, at most `typemax(T) + typemax(T)`.
const WIDER_COUNTER = Dict{DataType, DataType}(Int8 => Int16, UInt8 => Int16,
    Int16 => Int32, UInt16 => Int32, Int32 => Int64, UInt32 => Int64)

"""
    exclusive_loops!(ir) -> ir

Convert counted loops for targets with signed comparisons and exclusive
upper bounds. Tile IR's `for` wraps on overflow, while MLIR's `scf.for`
requires the first value past the end to fit. After conversion every
`scf.for` uses a signed counter and an exclusive bound, and the final
increment fits. The pass leaves `scf.while` unchanged and introduces no
`core.loop` operations.

The pass tries these transformations in order. The second, third
and fifth apply to inclusive loops with signed counters or unsigned
counters of at least 64 bits.

1. Keep an exclusive loop with a signed counter.
2. Given a constant upper bound `u` and constant positive step `s`, use
   `u + 1` as the exclusive bound if `u + s` fits.
3. For unit steps from a constant `c > typemin(T)`, start at `c - 1`,
   stop before the original upper bound and use `k + 1` in the body.
4. For counters up to 32 bits, sign- or zero-extend the bounds and step
   to a signed type at least two bits wider. Add one to an inclusive
   upper bound and truncate the counter to its original type in the body.
5. For an inclusive loop with a constant step `s > 2` that is a power of
   two, count the iterations. The loop visits `k` in `[0, n)`, where `n` is
   `(upper - lower) >>> log2(s) + 1`, or 0 for an empty range, and the body
   uses `lower + k * s`. Later compilers can still see that `i - lower` is a
   multiple of `s`.
6. For remaining inclusive loops, put the original loop inside a counted
   loop with one or two iterations. When `upper + step` fits, the inner
   loop visits `[lower, upper + 1)` in one pass. Otherwise it visits
   `[lower, upper)` first and then `upper` alone if the range is nonempty.
   `Core.ifelse` selects the bounds and offset using the outer counter.
   Both iterations share the body and pass along the loop-carried values.

For unsigned counters of at least 64 bits, `bitcast` and `xor_int` flip
the high bit to preserve order in signed coordinates, except in the fifth
form, whose counter starts at 0. An exclusive loop needs only one loop in
these coordinates. If the step exceeds the signed maximum, at most two
elements fit. Each pass then uses `[0, 1)` or `[0, 0)`.

For example, `for i in 1:n` stays a single counted loop, as does
`for i in 1:16:n`. With runtime 64-bit bounds, `for i in m:n` becomes two
nested loops.

Before widening, counting or peeling a loop, evaluate operands such as
binding reads once in their original order. The new calls are total and
need no effect flags (see [`effects`](@ref)). A rewritten loop computes the
original induction value at the start of its body and widens carry types as
needed to cover its result types. Carries and results keep their IDs. After
peeling, the outer loop owns the original results.

Running the pass twice has the same effect as running it once. It requires
Julia semantics (see [`setlayer!`](@ref)) and fixed-width integer counters.
"""
function exclusive_loops!(ir::IR)
    julia_semantics(ir)
    fors = Op[]
    walk(op -> ir.op_kind[op.id] == K_SCF_FOR && push!(fors, op), ir)
    # Choose all rewrites up front. Rewriting an outer loop can invalidate
    # facts about an inner loop's bounds. Use a common element type so every
    # combination of rewrites shares one specialization.
    forms = Tuple{Symbol, Any}[for_form(ir, op) for op in fors]
    batch!(ir) do
        made = Op[]
        for (op, (form, c)) in zip(fors, forms)
            form === :keep && continue
            form === :shift ? shift_for!(ir, op, c) :
            form === :bound ? bound_for!(ir, op, c) :
            form === :widen ? widen_for!(ir, op) :
            form === :count ? count_for!(ir, op, c) : nothing
            # Unsigned counters still need conversion to signed coordinates.
            unsigned = (form === :shift || form === :bound) && !(c isa Signed)
            outer = form === :peel || unsigned ? peel_for!(ir, op) : nothing
            push!(made, op)
            outer === nothing || push!(made, outer)
        end
        foreach(op -> complete_with_carries!(ir, op), made)
    end
    return ir
end

# An inclusive loop returns the last yield, or its initial operands if empty.
# Those values may fall outside the types or facts known on entry to the body.
# An exclusive loop returns its carries, so widen each carry to include the
# result type. Retain its facts only if both the initial operand and the yield
# justify them. Plan all changes before dropping any facts.
function complete_with_carries!(ir::IR, fo::Op)
    body = region(ir, fo, :body)
    inits, ys = words(ir, fo)[4:end], words(ir, terminator(ir, body))
    plan = map(enumerate(zip(arguments(ir, body)[2:end], results(ir, fo)))) do (k, (a, r))
        C, R = type(ir, a), type(ir, r)
        widen = C isa Type && R isa Type && !(R <: C)
        stale = widen || !aliasable(ir.ext, ir, a, inits[k]) || !aliasable(ir.ext, ir, a, ys[k])
        (a, widen ? Union{C, R} : nothing, stale)
    end
    for (a, T, stale) in plan
        stale && redefined!(ir, a)
        T === nothing || settype!(ir, a, T)
    end
end

# A constant bound must have type `T` and require no evaluation at the use site.
for_const(ir::IR, @nospecialize(o), ::Type{T}) where {T} =
    evaluated(ir, o) ? nothing : typed_const(ir, o, T)

# Choose a rewrite and record the constant bound or step it depends on, if any.
function for_form(ir::IR, op::Op)
    T = type(ir, first(arguments(ir, region(ir, op, :body))))
    counted_type(T) ||
        throw(ArgumentError("cannot lower $op: its induction variable's type $T is not a fixed-width integer"))
    inclusive = attributes(ir, op).inclusive
    T <: Signed && !inclusive && return (:keep, nothing)
    # Always widen narrow unsigned counters.
    if inclusive && (T <: Signed || !haskey(WIDER_COUNTER, T))
        s = for_const(ir, operand(ir, op, :step), T)
        u = for_const(ir, operand(ir, op, :upper), T)
        s !== nothing && u !== nothing && s > zero(T) && !Base.add_with_overflow(u, s)[2] &&
            return (:bound, u)
        c = for_const(ir, operand(ir, op, :lower), T)
        s == one(T) && c !== nothing && c > typemin(T) && return (:shift, c)
        !haskey(WIDER_COUNTER, T) && s !== nothing && s > 2 && ispow2(s) && return (:count, s)
    end
    haskey(WIDER_COUNTER, T) && return (:widen, nothing)
    return (:peel, nothing)
end

# The induction variable now counts a different range. Drop its old facts
# and replace its uses with `f(iv, args...)` or `f(args..., iv)` when
# `iv_first` is false.
function rebind_iv!(ir::IR, fo::Op, @nospecialize(f), args...; type, iv_first::Bool = true)
    body = region(ir, fo, :body)
    iv = first(arguments(ir, body))
    redefined!(ir, iv)
    b = Builder(ir, at_start(body); loc = ir.op_loc[fo.id])
    ops = iv_first ? (iv, args...) : (args..., iv)
    x = jl_call!(b, f, ops...; type)
    substitute!(ir, Dict{Value, Any}(iv => x), body)
    # Substitution also rewrote the new call. Restore its input.
    setoperand!(ir, Use(ir, defining_op(ir, x), :args, iv_first ? 1 : 1 + length(args)), iv)
    return x
end

function bound_for!(ir::IR, fo::Op, u)
    setoperand!(ir, Use(ir, fo, :upper), Literal(u + one(u)))
    setattributes!(ir, fo; inclusive = false)
end

# For a unit step, shift both endpoints down by one and undo the shift in
# the body.
function shift_for!(ir::IR, fo::Op, c)
    setoperand!(ir, Use(ir, fo, :lower), Literal(c - one(c)))
    setattributes!(ir, fo; inclusive = false)
    rebind_iv!(ir, fo, Core.Intrinsics.add_int, Literal(one(c)); type = typeof(c))
end

function widen_for!(ir::IR, fo::Op)
    materialize_operands!(ir, fo)
    body = region(ir, fo, :body)
    iv = first(arguments(ir, body))
    T = type(ir, iv)
    W = WIDER_COUNTER[T::DataType]
    ext = T <: Signed ? Core.Intrinsics.sext_int : Core.Intrinsics.zext_int
    b = Builder(ir, before(fo); loc = ir.op_loc[fo.id])
    function widen(o)
        c = for_const(ir, o, T)
        return c === nothing ? jl_call!(b, ext, Literal(W), o; type = W) : Literal(W(c))
    end
    lower, upper, step = widen(operand(ir, fo, :lower)), widen(operand(ir, fo, :upper)),
                         widen(operand(ir, fo, :step))
    if attributes(ir, fo).inclusive
        upper = upper isa Literal ? Literal(upper.value + one(W)) :
                jl_call!(b, Core.Intrinsics.add_int, upper, Literal(one(W)); type = W)
    end
    for (role, o) in ((:lower, lower), (:upper, upper), (:step, step))
        setoperand!(ir, Use(ir, fo, role), o)
    end
    setattributes!(ir, fo; inclusive = false)
    settype!(ir, iv, W)
    rebind_iv!(ir, fo, Core.Intrinsics.trunc_int, Literal(T); type = T, iv_first = false)
end

# Count the iterations of an inclusive range whose step `s` is a power of two
# above 2, so that a shift can divide by it. The distance
# `upper - lower` fits the unsigned type of the counter's width `w`. At most
# `2^(w-2)` iterations follow, which fit the signed type. For a step of 2 there
# can be `2^(w-1)`, which do not. `k * s` can wrap, but `lower + k * s` is
# right modulo `2^w`, and each element fits.
function count_for!(ir::IR, fo::Op, s)
    materialize_operands!(ir, fo)
    I = Core.Intrinsics
    T = typeof(s)
    S = signed(T)
    lower, upper = operand(ir, fo, :lower), operand(ir, fo, :upper)
    b = Builder(ir, before(fo); loc = ir.op_loc[fo.id])
    distance = jl_call!(b, I.sub_int, upper, lower; type = T)
    n = jl_call!(b, I.lshr_int, distance, Literal(T(trailing_zeros(s))); type = T)
    n = jl_call!(b, I.add_int, n, Literal(one(T)); type = T)
    nonempty = jl_call!(b, T <: Signed ? I.sle_int : I.ule_int, lower, upper; type = Bool)
    n = jl_call!(b, Core.ifelse, nonempty, n, Literal(zero(T)); type = T)
    T <: Signed || (n = jl_call!(b, I.bitcast, Literal(S), n; type = S))
    for (role, o) in ((:lower, Literal(zero(S))), (:upper, n), (:step, Literal(one(S))))
        setoperand!(ir, Use(ir, fo, role), o)
    end
    setattributes!(ir, fo; inclusive = false)
    k = first(arguments(ir, region(ir, fo, :body)))
    settype!(ir, k, S)
    x = defining_op(ir, rebind_iv!(ir, fo, I.add_int, lower; type = T, iv_first = false))
    b = Builder(ir, before(x); loc = ir.op_loc[fo.id])
    T <: Signed || (k = jl_call!(b, I.bitcast, Literal(T), k; type = T))
    setoperand!(ir, Use(ir, x, :args, 2), jl_call!(b, I.mul_int, k, Literal(s); type = T))
end

# Handle counters of at least 64 bits. In signed coordinates the loop counts
# `j` and the body reads `j + off`. Flipping the sign bit preserves unsigned
# order under signed comparison.
#
# An exclusive unsigned loop can use `[L, U)` directly since its contract
# guarantees that the last increment fits. For inclusive loops, wrap the
# original loop in an outer loop that selects the bounds and offset for each
# pass. If `U + step` fits, one pass over `[L, U + 1)` suffices. Otherwise
# run `[L, U)` and then visit `U` alone when `L <= U`. The second pass uses
# `[0, step)` with `off = U`, or `[0, 0)` for an empty range.
#
# An unsigned step larger than the signed maximum leaves room for at most
# one element before `U`. Use unit steps over `[0, Int(L < U))` with `off = L`
# and, for inclusive loops, `[0, Int(L <= U))` with `off = U`. Choose the form
# at run time if the step is unknown. Return the outer loop if created.
function peel_for!(ir::IR, fo::Op)
    materialize_operands!(ir, fo)
    I = Core.Intrinsics
    body = region(ir, fo, :body)
    iv = first(arguments(ir, body))
    T = type(ir, iv)
    S = signed(T)
    unsigned = !(T <: Signed)
    inclusive = attributes(ir, fo).inclusive
    loc = ir.op_loc[fo.id]
    b = Builder(ir, before(fo); loc)
    function constant(o, ::Type{X}) where {X}
        c = for_const(ir, o, X)
        return c === nothing ? o : Literal(c)
    end
    # Fold calls with literal arguments.
    function call!(b, f, args...; type)
        all(a -> a isa Literal, args) && return Literal(f((a.value for a in args)...))
        return jl_call!(b, f, args...; type)
    end
    select!(b, c, x, y; type) =
        c isa Literal ? (c.value ? x : y) : x == y ? x : jl_call!(b, Core.ifelse, c, x, y; type)
    L, U, st = (constant(operand(ir, fo, name), T) for name in (:lower, :upper, :step))
    init = collect(operands(ir, fo, :init))
    # Map the bounds into signed order.
    signed!(o) = unsigned ?
        call!(b, I.xor_int, call!(b, I.bitcast, Literal(S), o; type = S), Literal(typemin(S)); type = S) : o
    Ls, Us = signed!(L), signed!(U)
    # Compute the first pass's step, bounds and offset. For an unsigned
    # counter, add the sign-bit bias to the offset so the body recovers
    # the original value as `bitcast(T, j) + off`.
    O = unsigned ? T : S
    ordinary() = (unsigned ? call!(b, I.bitcast, Literal(S), st; type = S) : st, Ls, Us,
                  Literal(unsigned ? typemin(S) % T : zero(S)))
    large() = (Literal(one(S)), Literal(zero(S)),
               select!(b, call!(b, I.slt_int, Ls, Us; type = Bool), Literal(one(S)), Literal(zero(S)); type = S),
               L)
    big = unsigned ? call!(b, I.ult_int, Literal(typemax(S) % T), st; type = Bool) : Literal(false)
    step, lo0, hi0, off0 = big == Literal(false) ? ordinary() : big == Literal(true) ? large() :
        map((x, y, X) -> select!(b, big, x, y; type = X), large(), ordinary(), (S, S, S, O))
    outer = nothing
    if inclusive
        # Visit `U` once for a nonempty range. `[0, step)` contains one value,
        # even when a large unsigned step has been reduced to one.
        ne = call!(b, I.sle_int, Ls, Us; type = Bool)
        hi1 = select!(b, ne, step, Literal(zero(S)); type = S)
        if big == Literal(true)
            trips = Literal(S(2))
        else
            # If the final increment fits, include `U` in the first pass.
            whole = call!(b, I.sle_int, Us, call!(b, I.sub_int, Literal(typemax(S)), step; type = S); type = Bool)
            big isa Literal || (whole = call!(b, I.and_int, whole, call!(b, I.not_int, big; type = Bool); type = Bool))
            hi0 = select!(b, whole, call!(b, I.add_int, Us, Literal(one(S)); type = S), hi0; type = S)
            trips = select!(b, whole, Literal(one(S)), Literal(S(2)); type = S)
        end
        # The outer loop owns the original result IDs. Inner results must
        # hold both intermediate carries and final results.
        carries = Any[type(ir, v) for v in arguments(ir, body)[2:end]]
        restypes = Any[type(ir, v) for v in results(ir, fo)]
        n = length(carries)
        outer = add!(b, K_SCF_FOR, Literal(zero(S)), trips, Literal(one(S)), init...;
                     types = restypes, regions = 1, region_args = (Any[S, carries...],),
                     attributes = (; inclusive = false))
        swap_bindings!(ir, completion(fo), 1:n, completion(outer), 1:n)
        foreach((v, C, R) -> settype!(ir, v, Union{C, R}), results(ir, fo), carries, restypes)
        obody = region(ir, outer, :body)
        oargs = collect(arguments(ir, obody))
        ob = Builder(ir, at_end(obody); loc)
        first_trip = jl_call!(ob, Core.:(===), oargs[1], Literal(zero(S)); type = Bool)
        lo = select!(ob, first_trip, lo0, Literal(zero(S)); type = S)
        hi = select!(ob, first_trip, hi0, hi1; type = S)
        off = select!(ob, first_trip, off0, U; type = O)
        move!(ir, fo, at_end(obody))
        add!(ob, K_YIELD, results(ir, fo)...; loc)
        for (i, a) in enumerate(oargs[2:end])
            setoperand!(ir, Use(ir, fo, :init, i), a)
        end
    else
        lo, hi, off = lo0, hi0, off0
    end
    for (role, o) in ((:lower, lo), (:upper, hi), (:step, step))
        setoperand!(ir, Use(ir, fo, role), o)
    end
    setattributes!(ir, fo; inclusive = false)
    # Recover the original induction value at the start of the body.
    redefined!(ir, iv)
    settype!(ir, iv, S)
    bb = Builder(ir, at_start(body); loc)
    j = unsigned ? jl_call!(bb, I.bitcast, Literal(T), iv; type = T) : iv
    k = off == Literal(zero(S)) ? j : jl_call!(bb, I.add_int, j, off; type = T)
    k == iv && return outer
    substitute!(ir, Dict{Value, Any}(iv => k), body)
    # Restore the first conversion's input after substituting throughout the body.
    setoperand!(ir, unsigned ? Use(ir, defining_op(ir, j), :args, 2) : Use(ir, defining_op(ir, k), :args, 1), iv)
    return outer
end
