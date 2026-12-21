# Promote single-exit `core.loop` operations to `scf.while` or `scf.for`.
# Two patterns can satisfy the counted-loop contract in src/dialects/scf.jl.
#
# Julia's iteration protocol for `for i in a:b` tests for the final element
# before incrementing.
#
#     loop %init { (%iv, ...):
#       pre...
#       %c = %iv === %upper
#       %x..., %done = if %c {
#         done arm
#         yield ..., true
#       } else {
#         next arm
#         %n = %iv + %step
#         yield ..., false
#       }
#       if not_int(%done) { continue ... } else { break ... }
#       unreachable
#     }
#
# The inclusive `scf.for` runs `pre`, the next arm and a yield of the values
# formerly passed to `continue`. The next arm must be safe to run on the last
# iteration too (`next_arm_op`). The done arm must be removable. We need to
# prove that the loop starts with `lower <= upper` and reaches `upper` exactly.
# Constant endpoints can establish this directly. Otherwise `range_entry`
# checks the emptiness test and the branches that compute `upper`.
#
# Each result of the original loop corresponds to a value passed to `break`.
# It can be the final value of a carry, `upper` itself or an invariant value.
# A value computed before the exit test may also escape without a phi. Give
# it a separate carry with an absent initial input.
#
# A loop with a header test has a different shape.
#
#     pre...
#     if %c {
#       stay...
#       continue ...
#     } else { break ... }
#
# Move `pre` to the before region of an `scf.while`. The stay arm becomes
# the after region provided it reads no values defined by `pre`. The condition
# passes the loop arguments and any extra break values as its payload.
#
# If the test compares `iv < upper` or `iv <= upper` and the after region
# adds a positive constant step, `while_legal` checks whether the loop can
# become an exclusive or inclusive `scf.for`. A carry returns its initial
# value for a zero-trip loop. If the caller needs the final induction value,
# give it a separate carry that yields the increment.
#
# A range with a negative step mirrors the first pattern. It must start at
# or above `upper` and reach it exactly. The `scf.for` counts from `upper` to
# the first element, and the body computes the induction variable.
#
# Leave the loop unchanged when the result mapping or proof fails. Use
# `BigInt` for arithmetic on known endpoints to avoid overflow in the proof.
# Any other loop whose body ends in such a branch, or one that never
# completes, becomes an `scf.while` tested at the bottom. A loop whose
# `break` lies in an `if` that does not end the body stays a `core.loop`.

# These intrinsics are deterministic, effect-free and nonthrowing at the
# listed arity when all operands share a primitive type.
const TOTAL_INTRINSICS = let I = Core.Intrinsics
    Pair{Core.IntrinsicFunction, Int}[
        I.add_int => 2, I.sub_int => 2, I.mul_int => 2, I.and_int => 2, I.or_int => 2,
        I.xor_int => 2, I.eq_int => 2, I.ne_int => 2, I.slt_int => 2, I.sle_int => 2,
        I.ult_int => 2, I.ule_int => 2, I.neg_int => 1, I.not_int => 1]
end

# Julia defines shifts by counts at or beyond the value's width. The result
# is zero or, for `ashr_int`, the replicated sign bit. LLVM leaves that case
# undefined. Reject count types wider than the value type. Through Julia 1.13
# the runtime reads only the low bytes of such counts and can disagree with
# compiled code (julia#63460).
const SHIFT_INTRINSICS = let I = Core.Intrinsics
    (I.shl_int, I.lshr_int, I.ashr_int)
end

"""
    promote_loops!(ir) -> (whiles, fors)

Promote `core.loop` operations in single-exit IR, innermost first. Return
the number of loops that became `scf.while` and `scf.for` respectively.
Only rewrite a loop when the new form is provably equivalent.

- Julia's iteration protocol for a range (`for i in a:b`) tests for the
  last element before incrementing. It can become an inclusive `scf.for`
  when constant endpoints or the guards from `iterate` and the computation
  of the last element prove that the loop reaches its upper bound exactly.
  A range with a negative constant step counts from its last element up to
  its first.
- A loop tested at the top can become an `scf.while`. A test of `iv < upper`
  or `iv <= upper` can also support `scf.for` if the step is a positive
  constant, the final increment fits and an inclusive loop reaches `upper`
  whenever it runs.
- Any other loop whose body ends in a branch between `continue` and `break`,
  or in `continue` alone, becomes an `scf.while` tested at the bottom. A
  loop whose `break` lies in an `if` that does not end the body, as in
  `while a || b`, stays a `core.loop`.

The proof uses literals, constant bindings, `Const` lattice elements and
the guards above. It must hold throughout the IR's `valid_worlds`. A rewrite
can add or remove a binding read only if [`effects`](@ref) treats it as data,
meaning the read silently returns the same constant in every world. For
open-ended ranges this relies on Julia's invalidation of inferred code.
"""
function promote_loops!(ir::IR)
    loops = Op[]
    walk(op -> ir.op_kind[op.id] == K_LOOP && push!(loops, op), ir)
    isempty(loops) && return (; whiles = 0, fors = 0)
    # Skip loops containing token targets. Rewriting could erase a named operation.
    named = token_targets(ir)
    return batch!(ir) do
        whiles = fors = 0
        for lp in Iterators.reverse(loops)      # Reverse preorder visits inner loops first.
            if !isempty(named)
                inner = Op[lp]
                foreach(r -> walk(op -> push!(inner, op), ir, r), regions(ir, lp))
                any(in(named), inner) && continue
            end
            if for_from_loop!(ir, lp)
                fors += 1
            else
                wh = while_from_loop!(ir, lp)
                if wh === nothing
                    while_from_tail!(ir, lp) === nothing || (whiles += 1)
                elseif for_from_while!(ir, wh)
                    fors += 1
                else
                    whiles += 1
                end
            end
        end
        (; whiles, fors)
    end
end


## Queries

respos(ir::IR, v::Value) = Int(ir.val_index[v.id])

function iscall(ir::IR, op::Union{Op, Nothing}, @nospecialize(f), n::Int)
    op === nothing && return false
    ir.op_kind[op.id] == K_JL_CALL || return false
    length(operands(ir, op, :args)) == n || return false
    c = callee(ir, op)
    return c !== nothing && something(c) === f
end

# Include nested regions when testing where a value was defined.
inside(ir::IR, @nospecialize(o), r::Region) = o isa Value && encloses(ir, r, def_region(ir, o))

function typed_const(ir::IR, @nospecialize(o), ::Type{T}) where {T}
    c = known_constant(ir, o)
    c === nothing && return nothing
    x = something(c)
    return x isa T ? x : nothing
end

# Adapt public operands to the encoded form the lifts use.
fits(ir::IR, r::Value, @nospecialize(x)) = aliasable(ir.ext, ir, r, encode!(ir, x))
substitute!(ir::IR, subst::Dict{Value, Any}, r) =
    substitute_values!(ir, Dict{Value, Operand}(v => encode!(ir, x)::Operand for (v, x) in subst), r)

iv_type(@nospecialize(T)) = counted_type(T) ? T : nothing

isflat(ir::IR, op::Op) = !ownsregions(ir.op_kind[op.id]) && !isterminator(ir.op_kind[op.id])

# Prove that a call is total, deterministic and independent of memory
# wherever its operands are available. Imported flags may depend on a
# dominating test, such as a zero check before division.
#
# Check the callee and arity, then the operand types. Integer extensions
# require a wider target, truncation requires a narrower one and `bitcast`
# requires equal sizes. In each case the target must be a known fixed-width
# integer type (see Julia's `intrinsic_exct`).
function total_call(ir::IR, @nospecialize(f), args)
    nargs = length(args)
    f === Core.:(===) && return nargs == 2
    f === Core.ifelse && return nargs == 3 && operand_type(ir, args[1]) === Bool
    f isa Core.IntrinsicFunction || return false
    I = Core.Intrinsics
    if f in SHIFT_INTRINSICS
        nargs == 2 || return false
        T, S = operand_type(ir, args[1]), operand_type(ir, args[2])
        return fixed_width(T) && fixed_width(S) && sizeof(S) <= sizeof(T)
    elseif f === I.sext_int || f === I.zext_int || f === I.trunc_int
        nargs == 2 || return false
        c = known_constant(ir, args[1])
        c === nothing && return false
        T, S = something(c), operand_type(ir, args[2])
        fixed_width(T) && fixed_width(S) || return false
        return f === I.trunc_int ? sizeof(T) < sizeof(S) : sizeof(T) > sizeof(S)
    elseif f === I.bitcast
        nargs == 2 || return false
        c = known_constant(ir, args[1])
        c === nothing && return false
        T, S = something(c), operand_type(ir, args[2])
        return fixed_width(T) && fixed_width(S) && sizeof(T) == sizeof(S)
    end
    any(p -> p.first === f && p.second == nargs, TOTAL_INTRINSICS) || return false
    T = operand_type(ir, args[1])
    T isa DataType && isprimitivetype(T) || return false
    for i in 2:nargs
        operand_type(ir, args[i]) === T || return false
    end
    return true
end

fixed_width(@nospecialize(T)) = T isa DataType && T <: Base.BitInteger

# Assume the operands require no evaluation at the use site. A `TOTAL_CALL`
# can be removed if unused, executed speculatively or reused across evaluations.
# A `FIELD_READ` of a bits field on an immutable object is safe to speculate.
# Julia's `getfield_effects` can still withhold consistency because a pointer
# field may have different values in different processes. `NO_PROOF` leaves
# the decision to inference's flags.
@enum CallProof::UInt8 NO_PROOF TOTAL_CALL FIELD_READ

function call_proof(ir::IR, op::Op)
    ir.op_kind[op.id] == K_JL_CALL || return NO_PROOF
    c = callee(ir, op)
    c === nothing && return NO_PROOF
    f = something(c)
    args = operands(ir, op, :args)
    total_call(ir, f, args) && return TOTAL_CALL
    bits_field_read(ir, f, args) && return FIELD_READ
    return NO_PROOF
end

function bits_field_read(ir::IR, @nospecialize(f), args)
    f === Core.getfield && length(args) == 2 || return false
    T = operand_type(ir, args[1])
    name = known_constant(ir, args[2])
    T isa DataType && isconcretetype(T) && !ismutabletype(T) && name !== nothing || return false
    name = something(name)
    (name isa Int ? 1 <= name <= fieldcount(T) : name isa Symbol && hasfield(T, name)) ||
        return false
    return isbitstype(fieldtype(T, name))
end

# Include the callee when checking for evaluation at the use site.
evaluates(ir::IR, op::Op) = any(o -> evaluation(ir, o) !== nothing, words(ir, op))

# The next arm also runs on the final iteration after promotion. Require
# safe speculation, including operand evaluation. Inference facts stronger
# than the result type, such as a constant, may hold only in the original arm.
next_arm_op(ir::IR, op::Op) =
    speculatable(ir, op) && all(v -> lattice(ir, v) isa Type, results(ir, op))

# Hoist a single operation only when one evaluation can serve every iteration,
# including when the loop is empty. Its operands must already be available
# outside the loop. Avoid moving memory accesses across possible writes.
function hoistable(ir::IR, op::Op, lp::Op)
    isflat(ir, op) || return false
    s = effects(ir, op)
    s.speculatable && s.repeatable && s.memory === :none || return false
    return !any(o -> any(r -> inside(ir, o, r), regions(ir, lp)), operands(ir, op))
end

# Return `(object, field)` for a `getfield` with a constant field selector.
function field_read(ir::IR, @nospecialize(o))
    op = defining_op(ir, o)
    iscall(ir, op, Core.getfield, 2) || return nothing
    f = known_constant(ir, operands(ir, op, :args)[2])
    f === nothing && return nothing
    f = something(f)
    f isa Union{Int, Symbol} || return nothing
    return (operands(ir, op, :args)[1], f)
end

"""
Check whether `a` and `b` are identical operands, equal constants under
`===` or reads of the same field of the same immutable object. Julia's
`iterate` may read `r.start` and `r.stop` separately for the guard, initial
state and exit test. Reads from mutable objects can differ.
"""
function same_value(ir::IR, @nospecialize(a), @nospecialize(b))
    a == b && return true
    ca, cb = known_constant(ir, a), known_constant(ir, b)
    ca !== nothing && cb !== nothing && return something(ca) === something(cb)
    fa, fb = field_read(ir, a), field_read(ir, b)
    (fa === nothing || fb === nothing) && return false
    fa[2] === fb[2] && same_value(ir, fa[1], fb[1]) || return false
    T = operand_type(ir, fa[1])
    return T isa DataType && isconcretetype(T) && !ismutabletype(T)
end

# Return the operand under a chain of `not_int` calls, its polarity and the calls.
function strip_not(ir::IR, @nospecialize(o))
    inverted = false
    chain = Op[]
    while true
        op = defining_op(ir, o)
        iscall(ir, op, Core.Intrinsics.not_int, 1) || break
        push!(chain, op)
        o = operands(ir, op, :args)[1]
        inverted = !inverted
    end
    return o, inverted, chain
end

# Collect enclosing `(if, arm number)` pairs, innermost first.
function enclosing_arms(ir::IR, op::Op)
    out = Tuple{Op, Int}[]
    r = ir.op_parent[op.id]
    while true
        o = owner(ir, r)
        o === nothing && return out
        ir.op_kind[o.id] == K_IF && push!(out, (o, findfirst(==(r), collect(regions(ir, o)))))
        r = ir.op_parent[o.id]
    end
end

# Look for reads of `vals` in `r` and nested regions, excluding `skip`.
function reads_any(ir::IR, r::Region, vals, skip = ())
    found = false
    walk(ir, r) do op
        found && return
        op in skip && return
        for i in 1:ir.op_nopnd[op.id]
            o = ir.operands[ir.op_opnd[op.id] + i]
            isvalue(o) && value(o) in vals && (found = true; return)
        end
    end
    return found
end

# Match a trailing `if` with one `continue` arm and one `break` arm in either
# order, followed by `unreachable`. With `bare_leave`, the break arm must
# contain only the break.
function loop_tail(ir::IR, lp::Op; bare_leave::Bool = true)
    body = region(ir, lp, :body)
    t = terminator(ir, body)
    t !== nothing && ir.op_kind[t.id] == K_UNREACHABLE || return nothing
    disp = prev_op(ir, t)
    disp !== nothing && ir.op_kind[disp.id] == K_IF && ir.op_nres[disp.id] == 0 ||
        return nothing
    operand(ir, disp, :cond) isa Value || return nothing
    arms = collect(regions(ir, disp))
    kinds = [ir.op_kind[terminator(ir, r).id] for r in arms]
    k = findfirst(==(K_CONTINUE), kinds)
    k === nothing && return nothing
    stay, leave = arms[k], arms[3 - k]
    ir.op_kind[terminator(ir, leave).id] == K_BREAK || return nothing
    target(ir, only(edges(ir, terminator(ir, stay)))) == entry(body) || return nothing
    target(ir, only(edges(ir, terminator(ir, leave)))) == completion(lp) || return nothing
    bare_leave && first_op(ir, leave) != terminator(ir, leave) && return nothing
    # Reject any other exit, continue or return.
    issetequal(leaves(ir, lp), (terminator(ir, stay)::Op, terminator(ir, leave)::Op)) || return nothing
    return (; disp, stay, leave, stay_first = k == 1)
end

edge_args(ir::IR, t::Op) = collect(arguments(ir, only(edges(ir, t))))


## Converting Julia's iteration protocol to an inclusive scf.for

# Julia's `iterate` returns a done flag and the initial state. The loop
# runs only when the flag is false. On every such path we must prove
# `first <= upper` and that `upper - first` is a multiple of the positive
# step. For unit ranges the emptiness test suffices. For a `StepRange`,
# also inspect how Base computes the last element in `steprange_last`.
#
#     stop === start                -> stop                              (one iteration)
#     stop < start                  -> start - 1                         (empty range)
#     otherwise                     -> stop - rem(stop - start, step)    (on the grid)
#
# From Julia 1.14, the second test is `_isemptyrange`, equivalent here to
# `(stop !== start) & !(start < stop)`.
#
# Walk the tree of `if` results that compute `upper`. Combine comparisons
# from each path with facts from the emptiness test. Recognize comparisons
# through `not_int` and `=== true` and one level of `and_int` or `or_int`.
# A path succeeds if it contradicts the facts, if `first == upper`, if a unit
# step starts below `upper`, or if the remainder form has `first <= stop`.
# An unknown case prevents promotion.
#
# Split the emptiness test into alternatives. Within each alternative,
# expand each result at most once by following only single-use results below
# `upper`. Each arm contributes at most one conjunction of facts (`arm_cases`).
# Resolve each operand once per set of facts. The cost at each result grows
# with the number of facts along its path.

# A comparison using `<`, `<=` or `===` for the induction variable's type.
struct Atom
    f::Any
    a::Any
    b::Any
end
const Fact = Pair{Atom, Bool}

# Keep a separate cache of resolved operands for each set of path facts. A
# descending range (`down`) adds `-step` and must reach `upper` from above.
# `step` is always the positive distance between elements.
struct RangeProof
    ir::IR
    T::DataType
    first::Any
    upper::Any
    step::Any
    down::Bool
    resolved::IdDict{Vector{Fact}, IdDict{Any, Any}}
end
RangeProof(ir, T, first, upper, step, down::Bool = false) =
    RangeProof(ir, T, first, upper, step, down, IdDict{Vector{Fact}, IdDict{Any, Any}}())

less_than(T) = T <: Signed ? Core.Intrinsics.slt_int : Core.Intrinsics.ult_int
less_equal(T) = T <: Signed ? Core.Intrinsics.sle_int : Core.Intrinsics.ule_int

function if_yields(ir::IR, op::Union{Op, Nothing})
    op !== nothing && ir.op_kind[op.id] == K_IF || return nothing
    ys = [terminator(ir, r) for r in regions(ir, op)]
    all(y -> ir.op_kind[y.id] == K_YIELD, ys) || return nothing
    return ys
end

# Strip `not_int` and comparisons with Boolean literals, tracking polarity.
function bool_test(ir::IR, @nospecialize(c))
    inverted = false
    while true
        op = defining_op(ir, c)
        if iscall(ir, op, Core.Intrinsics.not_int, 1)
            c = operands(ir, op, :args)[1]
            inverted = !inverted
        elseif iscall(ir, op, Core.:(===), 2)
            x, y = operands(ir, op, :args)[1], operands(ir, op, :args)[2]
            k = typed_const(ir, x, Bool)
            k === nothing && ((x, y) = (y, x); k = typed_const(ir, x, Bool))
            k !== nothing && operand_type(ir, y) === Bool || break
            c = y
            inverted ⊻= !k
        else
            break
        end
    end
    return c, inverted
end

# Recognize comparisons on the induction variable's type.
function atom(P::RangeProof, @nospecialize(c))
    ir, T = P.ir, P.T
    op = defining_op(ir, c)
    for f in (less_than(T), less_equal(T), Core.:(===))
        iscall(ir, op, f, 2) || continue
        a, b = operands(ir, op, :args)[1], operands(ir, op, :args)[2]
        operand_type(ir, a) === T && operand_type(ir, b) === T && return Atom(f, a, b)
    end
    return nothing
end

# Describe `c == v` as alternatives, each a conjunction of facts. No alternatives
# means impossible. One empty conjunction means no new information. A true
# `and_int` or false `or_int` contributes facts from both operands. For the other
# two cases keep separate alternatives only when `split` is set.
function cases(P::RangeProof, @nospecialize(c), v::Bool; split::Bool = false)
    ir = P.ir
    c, inverted = bool_test(ir, c)
    v ⊻= inverted
    k = typed_const(ir, c, Bool)
    k !== nothing && return k == v ? [Fact[]] : Vector{Fact}[]
    function fact(@nospecialize(x), w)
        x, inv = bool_test(ir, x)
        a = atom(P, x)
        return a === nothing ? Fact[] : Fact[a => w ⊻ inv]
    end
    op = defining_op(ir, c)
    for (f, conj) in ((Core.Intrinsics.and_int, true), (Core.Intrinsics.or_int, false))
        iscall(ir, op, f, 2) || continue
        x, y = fact(operands(ir, op, :args)[1], v), fact(operands(ir, op, :args)[2], v)
        return v == conj ? [[x; y]] : split ? [x, y] : [Fact[]]
    end
    return [fact(c, v)]
end

# Discard alternatives inconsistent with the path. If several remain, add
# no facts so each arm needs only one visit. If none remain, skip the arm.
# In Julia 1.14 a failed `_isemptyrange` implies `start === stop` or
# `start < stop`. The preceding branch rules out equality.
function arm_cases(P::RangeProof, path::Vector{Fact}, @nospecialize(c), v::Bool)
    alts = filter(conj -> !inconsistent(P, assume(P, path, conj)), cases(P, c, v; split = true))
    return length(alts) <= 1 ? alts : [Fact[]]
end

# When the facts decide an `if` condition, follow the selected arm's yield.
function resolve(P::RangeProof, facts::Vector{Fact}, @nospecialize(o))
    known = get!(IdDict{Any, Any}, P.resolved, facts)
    return get!(known, o) do
        op = defining_op(P.ir, o)
        ys = if_yields(P.ir, op)
        ys === nothing && return o
        t = truth(P, facts, operand(P.ir, op, :cond))
        t === nothing && return o
        x = operands(P.ir, ys[t ? 1 : 2])[respos(P.ir, o)]
        return x isa Absent ? o : resolve(P, facts, x)
    end
end

# Resolve each operand using the existing facts before adding the conjunction.
function assume(P::RangeProof, facts::Vector{Fact}, conj)
    out = copy(facts)
    for (a, v) in conj
        push!(out, Atom(a.f, resolve(P, facts, a.a), resolve(P, facts, a.b)) => v::Bool)
    end
    return out
end

# Return `nothing` if these facts do not determine the condition.
function truth(P::RangeProof, facts::Vector{Fact}, @nospecialize(c))
    c, inverted = bool_test(P.ir, c)
    k = typed_const(P.ir, c, Bool)
    k !== nothing && return k ⊻ inverted
    a = atom(P, c)
    r = a === nothing ? nothing : holds(P, facts, a)::Union{Bool, Nothing}
    return r === nothing ? nothing : r ⊻ inverted
end

function holds(P::RangeProof, facts::Vector{Fact}, a::Atom)
    lt, eq, gt = order(P, facts, a.a, a.b)
    a.f === Core.:(===) && return eq
    a.f === less_than(P.T) && return lt
    return gt === nothing ? nothing : !gt
end

# Determine `a < b`, `a == b` and `b < a` in the order of `T`. Return `nothing`
# for each unknown relation. Use constants, path facts and two arithmetic
# rules. If `x` exceeds the minimum then `x - 1 < x`. For signed `p` and
# constant `q` with `0 <= q <= p`, the difference `p - q` is nonnegative.
#
# With `arith=false` the operands are already resolved. Resolving them again
# could recurse into this query. Later facts can refine an operand further,
# so match both the original and the resolved name. Contradictory facts
# describe an unreachable path.
function order(P::RangeProof, facts::Vector{Fact}, @nospecialize(a), @nospecialize(b); arith::Bool = true)
    ir, T = P.ir, P.T
    a0, b0 = a, b
    arith && ((a, b) = (resolve(P, facts, a), resolve(P, facts, b)))
    ca, cb = typed_const(ir, a, T), typed_const(ir, b, T)
    ca !== nothing && cb !== nothing && return (ca < cb, ca == cb, cb < ca)
    same_value(ir, a, b) && return (false, true, false)
    is(@nospecialize(x), @nospecialize(y), @nospecialize(y0)) =
        same_value(ir, x, y) || y0 !== y && same_value(ir, x, y0)
    lt = eq = gt = nothing
    for (f, v) in facts
        fwd = is(f.a, a, a0) && is(f.b, b, b0)
        fwd || is(f.a, b, b0) && is(f.b, a, a0) || continue
        if f.f === Core.:(===)
            eq = v
        elseif f.f === less_than(T)
            fwd ? (lt = v) : (gt = v)
        else                                    # `x <= y` is `!(y < x)`
            fwd ? (gt = !v) : (lt = !v)
        end
    end
    if arith
        decrement(P, facts, b, a) && (gt = true)
        decrement(P, facts, a, b) && (lt = true)
        if P.down
            increment(P, facts, b, a) && (lt = true)
            increment(P, facts, a, b) && (gt = true)
        end
        T <: Signed && cb === zero(T) && nonnegative(P, facts, a) && (lt = false)
    end
    # Exactly one of the three relations holds.
    lt === true && return (true, false, false)
    eq === true && return (false, true, false)
    gt === true && return (false, false, true)
    lt === false && eq === false && return (false, false, true)
    lt === false && gt === false && return (false, true, false)
    eq === false && gt === false && return (true, false, false)
    return (lt, eq, gt)
end

# Prove `y == x - 1 < x` by ruling out `x == typemin(T)`.
function decrement(P::RangeProof, facts::Vector{Fact}, @nospecialize(y), @nospecialize(x))
    ir, T = P.ir, P.T
    op = defining_op(ir, y)
    iscall(ir, op, Core.Intrinsics.sub_int, 2) && typed_const(ir, operands(ir, op, :args)[2], T) === one(T) &&
        same_value(ir, resolve(P, facts, operands(ir, op, :args)[1]), x) || return false
    c = typed_const(ir, x, T)
    c !== nothing && return c > typemin(T)
    for (f, _) in facts
        for (w, z) in ((f.a, f.b), (f.b, f.a))
            same_value(ir, z, x) && order(P, facts, w, x; arith = false)[1] === true && return true
        end
    end
    return false
end

# Prove `y == x + 1 > x` by ruling out `x == typemax(T)`. The empty arm of
# a descending range's last element starts one above the first element.
function increment(P::RangeProof, facts::Vector{Fact}, @nospecialize(y), @nospecialize(x))
    ir, T = P.ir, P.T
    op = defining_op(ir, y)
    iscall(ir, op, Core.Intrinsics.add_int, 2) && typed_const(ir, operands(ir, op, :args)[2], T) === one(T) &&
        same_value(ir, resolve(P, facts, operands(ir, op, :args)[1]), x) || return false
    c = typed_const(ir, x, T)
    c !== nothing && return c < typemax(T)
    for (f, _) in facts
        for (w, z) in ((f.a, f.b), (f.b, f.a))
            same_value(ir, z, x) && order(P, facts, x, w; arith = false)[1] === true && return true
        end
    end
    return false
end

# Recognize `d = p - q` with constant `q` and `0 <= q <= p` to rule out wraparound.
function nonnegative(P::RangeProof, facts::Vector{Fact}, @nospecialize(d))
    ir, T = P.ir, P.T
    op = defining_op(ir, d)
    iscall(ir, op, Core.Intrinsics.sub_int, 2) || return false
    p, q = operands(ir, op, :args)[1], operands(ir, op, :args)[2]
    c = typed_const(ir, resolve(P, facts, q), T)
    return c !== nothing && c >= zero(T) && order(P, facts, q, p)[3] === false
end

# Check whether any fact contradicts the rest.
function inconsistent(P::RangeProof, facts::Vector{Fact})
    for (i, (a, v)) in enumerate(facts)
        others = facts[[1:i-1; i+1:end]]
        r = holds(P, others, a)
        delete!(P.resolved, others)         # Only this query uses that set of facts.
        r === !v && return true
    end
    return false
end

# For `first <= stop`, subtracting `rem(stop - first, step)` from `stop`
# gives the last reachable value. Accept an unsigned remainder or prove
# that a signed difference is nonnegative. `urem_int` interprets the bits
# as unsigned, so bitcasts between `T` and `unsigned(T)` preserve the result.
# A descending range mirrors this: for `first >= stop`, the last value is
# `stop + rem(first - stop, step)`.
function remainder_leaf(P::RangeProof, facts::Vector{Fact}, @nospecialize(u))
    ir, T = P.ir, P.T
    I = Core.Intrinsics
    res(o) = resolve(P, facts, o)
    function uncast(@nospecialize(x))
        x = res(x)
        while (op = defining_op(ir, x); iscall(ir, op, I.bitcast, 2))
            y = res(operands(ir, op, :args)[2])
            operand_type(ir, x) in (T, unsigned(T)) && operand_type(ir, y) in (T, unsigned(T)) ||
                break
            x = y
        end
        return x
    end
    op = defining_op(ir, res(u))
    iscall(ir, op, P.down ? I.add_int : I.sub_int, 2) || return false
    stop0 = operands(ir, op, :args)[1]
    stop, r = res(stop0), res(operands(ir, op, :args)[2])
    operand_type(ir, stop) === T && operand_type(ir, r) === T || return false
    order(P, facts, P.first, stop0)[P.down ? 1 : 3] === false || return false
    # The difference is `stop - first`, or `first - stop` if descending.
    big_end, small_end = P.down ? (res(P.first), stop) : (stop, res(P.first))
    isdiff(d) = (dop = defining_op(ir, d);
                 iscall(ir, dop, I.sub_int, 2) && same_value(ir, res(operands(ir, dop, :args)[1]), big_end) &&
                 same_value(ir, res(operands(ir, dop, :args)[2]), small_end))
    function isstep(@nospecialize(s))
        s = uncast(s)
        c = something(typed_const(ir, s, T), typed_const(ir, s, unsigned(T)), Some(nothing))
        return c !== nothing && big(c) == big(P.step)
    end
    x = uncast(r)
    rop = defining_op(ir, x)
    if operand_type(ir, x) in (T, unsigned(T)) &&
       (iscall(ir, rop, I.urem_int, 2) || iscall(ir, rop, I.checked_urem_int, 2))
        # The exact difference is nonnegative and fits in the unsigned type.
        return isdiff(uncast(operands(ir, rop, :args)[1])) && isstep(operands(ir, rop, :args)[2])
    elseif T <: Signed && x === r &&
           (iscall(ir, rop, I.srem_int, 2) || iscall(ir, rop, I.checked_srem_int, 2))
        d = res(operands(ir, rop, :args)[1])
        return isdiff(d) && isstep(operands(ir, rop, :args)[2]) &&
               order(P, facts, d, Literal(zero(T)))[1] === false
    end
    return false
end

# Substitute `u` for `upper` in the entry facts. Prove `first <= u` and
# divisibility of `u - first` by the step on every feasible path, or
# `first >= u` and divisibility of `first - u` for a descending range.
function on_grid(P::RangeProof, entry::Vector{Fact}, path::Vector{Fact}, @nospecialize(u))
    ir = P.ir
    at(o) = same_value(ir, o, P.upper) ? u : o
    facts = assume(P, path, [Atom(a.f, at(a.a), at(a.b)) => v for (a, v) in entry])
    inconsistent(P, facts) && return true
    lt, eq, gt = order(P, facts, P.first, u)
    eq === true && return true
    P.step == one(P.T) && (P.down ? lt : gt) === false && return true
    remainder_leaf(P, facts, u) && return true
    # Follow the known arm of the defining `if`, or both arms if unknown.
    # Require a single use below `upper` to avoid revisiting shared results.
    op = defining_op(ir, u)
    ys = if_yields(ir, op)
    ys === nothing && return false
    u === P.upper || nuses(ir, u) == 1 || return false
    c = operand(ir, op, :cond)
    t = truth(P, path, c)
    for (k, v) in ((1, true), (2, false))
        t === !v && continue
        x = operands(ir, ys[k])[respos(ir, u)]
        for conj in (t === nothing ? arm_cases(P, path, c, v) : [Fact[]])
            x isa Absent && !inconsistent(P, assume(P, path, conj)) && return false
            x isa Absent || on_grid(P, entry, assume(P, path, conj), x) || return false
        end
    end
    return true
end

"""
Use the guard from Julia's inlined `iterate` to prove that `lower <= upper`
on entry and that adding the positive constant `step` reaches `upper`
exactly. The loop exits on `iv === upper`. With `down`, prove instead that
`lower >= upper` and that subtracting `step` reaches `upper` exactly.

    %g... = if %empty                         # the range's emptiness test
              yield true, #undef, ...
            else
              yield false, first, ...
            end
    if not_int(%flag) { ... loop %iv0 ... }   # %flag, %iv0 results of that `if`

The same `if` operation `g` must yield both `lower` and the flag. Its arms
must yield distinct `Bool` literals for the flag. The loop can be nested
anywhere inside the branch taken when the flag is false, possibly through
`not_int` calls. Use the first element yielded on that path, the emptiness
test and the branches that define `upper` to prove the range contract.
Return `g` and its nonempty arm number, or `nothing` if the proof fails.
"""
function range_entry(ir::IR, lp::Op, @nospecialize(lower), @nospecialize(upper), T::DataType,
                     @nospecialize(step), down::Bool = false)
    g = defining_op(ir, lower)
    ys = if_yields(ir, g)
    ys === nothing && return nothing
    for (gif, arm) in enclosing_arms(ir, lp)
        cond, inverted, _ = strip_not(ir, operand(ir, gif, :cond))
        defining_op(ir, cond) == g || continue
        flags = [operands(ir, y)[respos(ir, cond)] for y in ys]
        all(Base.Fix2(isa, Literal), flags) || continue
        fl = [f.value for f in flags]
        fl[1] isa Bool && fl[2] isa Bool && fl[1] != fl[2] || continue
        # Account for negations and arm order. Only a false flag enters the loop.
        (arm == 1) ⊻ inverted && continue
        entered = fl[1] ? 2 : 1
        first = operands(ir, ys[entered])[respos(ir, lower)]
        operand_type(ir, first) === T || return nothing
        P = RangeProof(ir, T, first, upper, step, down)
        for entry in cases(P, operand(ir, g, :cond), entered == 1; split = true)
            on_grid(P, entry, Fact[], upper) || return nothing
        end
        return (g, entered)
    end
    return nothing
end

"""
Check whether a loop that exits on `iv === upper` before incrementing can
become an inclusive `scf.for`. The induction variable, bounds and constant
step must share a fixed-width integer type `T`. The body runs at least
once, so require ordered endpoints and a step that reaches `upper` exactly.
Check constant endpoints directly or use `range_entry`.

A range counts up by a positive step or down by a negative one. Wrapping
addition of an unsigned step `s` is subtraction of `-s`, so try both
directions for an unsigned type. A signed step of `typemin(T)` has no
positive distance in `T` and stays a loop.

Return `(T, distance, guard, down)` on success and `nothing` on failure.
The distance between elements is positive. The guard is the result of
`range_entry`, or `nothing` for constant endpoints.
"""
function iterate_legal(ir::IR, lp::Op, @nospecialize(T), @nospecialize(lower), @nospecialize(upper),
                       @nospecialize(step))
    T = iv_type(T)
    T === nothing && return nothing
    operand_type(ir, lower) === T && operand_type(ir, upper) === T || return nothing
    st = typed_const(ir, step, T)
    (st === nothing || st == zero(T)) && return nothing
    lo, up = typed_const(ir, lower, T), typed_const(ir, upper, T)
    for down in (false, true)
        ok = down ? T <: Unsigned || st < zero(T) && st != typemin(T) : st > zero(T)
        ok || continue
        d = down ? -st : st                 # wraps to `2^w - st` for unsigned `T`
        if lo !== nothing && up !== nothing
            (down ? lo >= up : lo <= up) || continue
            abs(big(up) - big(lo)) % big(d) == 0 || continue
            return (T, d, nothing, down)
        end
        guard = range_entry(ir, lp, lower, upper, T, d, down)
        guard === nothing || return (T, d, guard, down)
    end
    return nothing
end

function for_from_loop!(ir::IR, lp::Op)
    tail = loop_tail(ir, lp)
    tail === nothing && return false
    (; disp, stay, leave, stay_first) = tail
    body = region(ir, lp, :body)
    args = collect(arguments(ir, body))
    init = collect(operands(ir, lp))
    first_op(ir, stay) == terminator(ir, stay) || return false
    cont_args = edge_args(ir, terminator(ir, stay))
    brk_args = edge_args(ir, terminator(ir, leave))

    # The final branch tests the preceding `if`'s done flag.
    flag, inverted, chain = strip_not(ir, operand(ir, disp, :cond))
    g = defining_op(ir, flag)
    g !== nothing && ir.op_kind[g.id] == K_IF && ir.op_parent[g.id] == body || return false
    # Only negations of the flag may intervene.
    cur = next_op(ir, g)
    for op in Iterators.reverse(chain)
        cur == op || return false
        cur = next_op(ir, cur)
    end
    cur == disp || return false
    fpos = respos(ir, flag)
    then_r, else_r = region(ir, g, :then), region(ir, g, :else)
    ty, ey = terminator(ir, then_r), terminator(ir, else_r)
    ir.op_kind[ty.id] == K_YIELD && ir.op_kind[ey.id] == K_YIELD || return false
    tf, ef = operands(ir, ty)[fpos], operands(ir, ey)[fpos]
    tf isa Literal && ef isa Literal && tf.value === true && ef.value === false ||
        return false            # Equality must select the done arm.
    # Continue when the flag is false.
    stay_first == inverted || return false
    c = defining_op(ir, operand(ir, g, :cond))
    iscall(ir, c, Core.:(===), 2) && ir.op_parent[c.id] == body || return false
    # Only the final branch and its transfers may use the results of `g`.
    # Keep the negation chain private to the branch.
    skip = push!(Set{Op}(chain), disp)
    gres = Set(results(ir, g))
    reads_any(ir, body, gres, union(skip, (terminator(ir, stay)::Op, terminator(ir, leave)::Op))) &&
        return false
    reads_any(ir, body, Set(v for op in chain for v in results(ir, op)), skip) && return false
    # Resolve each transfer's arguments along its own path.
    done = collect(operands(ir, ty))
    next = collect(operands(ir, ey))
    on(vals, o) = o isa Value && o in gres ? vals[respos(ir, o)] : o
    # Assign `cont` once because a closure below captures it.
    cont = [on(next, o) for o in cont_args]
    brk = [on(done, o) for o in brk_args]
    # The rewrite removes the done transfer, runs the next transfer on the
    # last iteration too and moves the loop transfers. None can evaluate an
    # operand at the use site.
    ev(os) = any(o -> evaluated(ir, o), os)
    (ev(done) || ev(next) || ev(cont_args) || ev(brk_args)) && return false

    # Identify the induction variable on either side of the equality. The
    # body or next arm must pass `add_int(iv, step)` back to this argument.
    found = nothing
    x, y = operands(ir, c, :args)
    for (a, u) in ((x, y), (y, x))
        a isa Value && a in args || continue
        ka = findfirst(==(a), args)::Int
        ia = defining_op(ir, cont[ka])
        iscall(ir, ia, Core.Intrinsics.add_int, 2) && operands(ir, ia, :args)[1] == a || continue
        p = ir.op_parent[ia.id]
        p == body || p == else_r || continue
        found = (ka, u, ia)
        break
    end
    found === nothing && return false
    k, upper, inc = found
    iv = args[k]
    lower = init[k]
    step = operands(ir, inc, :args)[2]
    # Promotion reads the upper bound and step only once. Expansion may
    # read the lower bound twice. Removing the test, negations or increment
    # must also preserve operand evaluation.
    (evaluated(ir, upper) || evaluated(ir, step) || evaluated(ir, lower)) && return false
    (evaluates(ir, c) || evaluates(ir, inc) || any(op -> evaluates(ir, op), chain)) &&
        return false
    legal = iterate_legal(ir, lp, type(ir, iv), lower, upper, step)
    legal === nothing && return false
    T, st, guard, down = legal
    # The upper bound must be invariant or safe to move before the loop.
    hoist = nothing
    if inside(ir, upper, body)
        hoist = defining_op(ir, upper)
        hoist !== nothing && ir.op_parent[hoist.id] == body && hoistable(ir, hoist, lp) ||
            return false
    end
    # The next arm now runs on the last iteration. The done arm disappears.
    for op in ops(ir, else_r)
        op == ey || next_arm_op(ir, op) || return false
    end
    for op in ops(ir, then_r)
        op == ty || isflat(ir, op) && removable(ir, op) || return false
    end
    # Compare initial values using the guard's nonempty arm.
    function initial(o)
        guard === nothing && return o
        gg, entered = guard
        defining_op(ir, o) == gg || return o
        return operands(ir, terminator(ir, regions(ir, gg)[entered]))[respos(ir, o)]
    end
    # Merge arguments with the same initial value and increment as the
    # induction variable unless doing so would remove an initial read.
    shadows = Int[]
    for j in eachindex(args)
        j == k && continue
        !evaluated(ir, init[j]) && cont[j] == cont[k] &&
            same_value(ir, initial(init[j]), initial(lower)) && push!(shadows, j)
    end
    carried = [j for j in eachindex(args) if j != k && !(j in shadows)]
    ivs = Set(args[pushfirst!(copy(shadows), k)])
    # Map each result to the upper bound, a final carry, an outer value
    # or a value computed on the last iteration.
    lres = collect(results(ir, lp))
    subst = Dict{Value, Any}()
    adopted = Dict{Int, Value}()        # carry index to loop result
    last = Tuple{Value, Value}[]        # result and its last-iteration value
    for (r, o) in zip(lres, brk)
        o isa Absent && return false
        if o isa Value && o in ivs
            fits(ir, r, upper) || return false
            subst[r] = upper
        elseif !inside(ir, o, body)
            fits(ir, r, o) || return false
            subst[r] = o
        else
            j = findfirst(j -> cont[j] == o, carried)
            if j === nothing
                # The body computes this value before each exit test. Give
                # it a carry that the body never reads. The guard or constant
                # endpoints guarantee at least one iteration, so the absent
                # initial input cannot reach the result.
                d = defining_op(ir, o)
                d !== nothing && ir.op_parent[d.id] == body && d != g && !(d in chain) &&
                    fits(ir, r, o) || return false
                i = findfirst(x -> x[2] == o, last)
                if i === nothing
                    push!(last, (r, o))
                else
                    fits(ir, r, last[i][1]) || return false
                    subst[r] = last[i][1]
                end
            elseif haskey(adopted, j)
                fits(ir, r, adopted[j]) || return false
                subst[r] = adopted[j]
            else
                adopted[j] = r
            end
        end
    end

    # Expose a constant start to downstream passes by using the first
    # element from the guard's nonempty arm when it is visible here and
    # requires no evaluation.
    start = lower
    if guard !== nothing
        x = initial(lower)
        if (x isa Literal || x isa Value && encloses(ir, def_region(ir, x), ir.op_parent[guard[1].id])) &&
           !evaluated(ir, x) && operand_type(ir, x) === T
            start = x
        end
    end

    loc = ir.op_loc[lp.id]
    hoist === nothing || move!(ir, hoist, before(lp))
    b = Builder(ir, before(lp); loc)
    types = Any[Any[type(ir, args[j]) for j in carried]; Any[type(ir, r) for (r, _) in last]]
    # A descending range counts from `upper` up to `start` and computes the
    # induction variable as `start + upper - counter`. Wrapping arithmetic
    # gives the exact value, which lies between the two endpoints.
    if down
        a, z = typed_const(ir, start, T), typed_const(ir, upper, T)
        sum = a !== nothing && z !== nothing ? Literal(Core.Intrinsics.add_int(a, z)) :
              jl_call!(b, Core.Intrinsics.add_int, start, upper; type = T)
    end
    # Preserve source locations through expansion by putting the loop at
    # the exit test and its yield at the increment.
    fo = add!(b, K_SCF_FOR, (down ? (upper, start) : (start, upper))..., Literal(st), init[carried]...,
              (Absent() for _ in last)...;
              types, regions = 1, region_args = (Any[T, types...],),
              attributes = (; inclusive = true), loc = ir.op_loc[c.id])
    fbody = region(ir, fo, :body)
    fb = Builder(ir, at_end(fbody); loc)
    if down
        swap_bindings!(ir, entry(body), carried, entry(fbody), 2:length(carried)+1)
        # Keep the induction variable's identity and facts for the computed value.
        x = add!(fb, K_JL_CALL, Literal(Core.Intrinsics.sub_int), sum, first(arguments(ir, fbody));
                 types = (T,), loc = ir.op_loc[inc.id])
        swap_bindings!(ir, entry(body), (k,), completion(x), (1,))
    else
        swap_bindings!(ir, entry(body), pushfirst!(copy(carried), k), entry(fbody), 1:length(carried)+1)
    end
    for (j, r) in adopted
        swap_bindings!(ir, completion(lp), (def(ir, r).k,), completion(fo), (j,))
    end
    for (i, (r, _)) in enumerate(last)
        swap_bindings!(ir, completion(lp), (def(ir, r).k,), completion(fo), (length(carried) + i,))
    end
    # Move the code before the exit test followed by the next arm.
    move_ops!(ir, first_op(ir, body), g, fb)
    move_ops!(ir, else_r, fb)
    add!(fb, K_YIELD, cont[carried]..., (o for (_, o) in last)...; loc = ir.op_loc[inc.id])
    shadow_subst = Dict{Value, Any}(args[j] => iv for j in shadows)
    # All substitution targets survive the rewrite and need no further substitution.
    substitute!(ir, shadow_subst, fbody)
    # Discard the increment and equality only if they have no remaining uses.
    reads_any(ir, fbody, results(ir, inc)) || discard!(ir, inc)
    discard!(ir, lp)
    if !reads_any(ir, fbody, results(ir, c), (c,)) && ir.op_parent[c.id] == fbody
        discard!(ir, c)
    end
    substitute!(ir, subst, ir.op_parent[fo.id])
    return true
end


## Converting a header-tested core.loop to scf.while

function while_from_loop!(ir::IR, lp::Op)
    tail = loop_tail(ir, lp)
    tail === nothing && return nothing
    (; disp, stay, leave, stay_first) = tail
    stay_first || return nothing        # Require the true arm to continue.
    body = region(ir, lp, :body)
    args = collect(arguments(ir, body))
    init = collect(operands(ir, lp))
    # The after region cannot see values defined by header operations.
    header = Set{Value}()
    cur = first_op(ir, body)
    while cur != disp
        union!(header, results(ir, cur))
        cur = next_op(ir, cur)
    end
    reads_any(ir, stay, header) && return nothing
    brk = edge_args(ir, terminator(ir, leave))
    any(Base.Fix2(isa, Absent), brk) && return nothing
    # The payload passes the break values on both paths.
    any(o -> evaluated(ir, o), brk) && return nothing
    # Start the payload with the loop arguments. Append break values as
    # needed to give every result a distinct slot.
    lres = collect(results(ir, lp))
    payload = Any[args...]
    ptypes = Any[type(ir, a) for a in args]
    pos = Int[]
    for (r, o) in zip(lres, brk)
        j = o isa Value ? findfirst(==(o), args) : nothing
        if j === nothing || j in pos
            push!(payload, o)
            push!(ptypes, type(ir, r))
            push!(pos, length(payload))
        else
            push!(pos, j)
        end
    end

    loc = ir.op_loc[lp.id]
    b = Builder(ir, before(lp); loc)
    wh = add!(b, K_SCF_WHILE, init...; types = ptypes, regions = 2,
              region_args = (Any[type(ir, a) for a in args], ptypes))
    before_r, after_r = region(ir, wh, :before), region(ir, wh, :after)
    swap_bindings!(ir, entry(body), eachindex(args), entry(before_r), eachindex(args))
    swap_bindings!(ir, completion(lp), eachindex(lres), completion(wh), pos)
    bb = Builder(ir, at_end(before_r); loc)
    move_ops!(ir, first_op(ir, body), disp, bb)
    add!(bb, K_SCF_CONDITION, operand(ir, disp, :cond), payload...; loc = ir.op_loc[disp.id])
    ab = Builder(ir, at_end(after_r); loc)
    move_ops!(ir, stay, ab)
    t = terminator(ir, stay)
    add!(ab, K_YIELD, edge_args(ir, t)...; loc = ir.op_loc[t.id])
    bargs = collect(arguments(ir, after_r))
    substitute!(ir, Dict{Value, Any}(zip(args, bargs)),
                       after_r)
    discard!(ir, lp)
    return wh
end


## Converting a bottom-tested core.loop to scf.while
#
# The body runs before the test, for example in a range with an unknown step,
# a loop with a `break` or `while c1 && c2`. Move the body up to the final
# branch to the before region. If the break arm holds only the `break`, the
# continue arm becomes the after region. The condition passes the values it
# reads from the before region, followed by those of the `break`.
#
#     loop %init { (%a...):                 while %init { (%a...):
#       body...                                body...
#       if %c {                                condition %c, %r..., %y...
#         stay...; continue %x...    ->      } after { (%r'..., %y'...):
#       } else { break %y... }                 stay...; yield %x...
#       unreachable                          }
#     }
#
# Here `%r...` are the values of the before region that `stay` and `%x...`
# read, and the after region reads `%r'...` instead. A loop whose body ends in
# `continue` never completes. Its condition is `true` and its after region is
# empty but for the yield.
#
# If the break arm holds operations too, or an operand of the `break` reads a
# binding, the loop stays a `core.loop`. The single-exit lift does not make
# such a loop: it moves the code of a break arm after the loop.

function while_from_tail!(ir::IR, lp::Op)
    body = region(ir, lp, :body)
    t = terminator(ir, body)
    t === nothing && return nothing
    args = collect(arguments(ir, body))
    init = collect(operands(ir, lp))
    lres = collect(results(ir, lp))
    if ir.op_kind[t.id] == K_CONTINUE
        target(ir, only(edges(ir, t))) == entry(body) && leaves(ir, lp) == [t] || return nothing
        disp = stay = leave = nothing
        ct = t
        brk = Any[Absent() for _ in lres]
        stay_first = true
    else
        tail = loop_tail(ir, lp; bare_leave = false)
        tail === nothing && return nothing
        (; disp, stay, leave, stay_first) = tail
        ct = terminator(ir, stay)
        brk = edge_args(ir, terminator(ir, leave))
        # The condition evaluates its payload on both paths.
        first_op(ir, leave) == terminator(ir, leave) && !any(o -> evaluated(ir, o), brk) || return nothing
    end
    cont = edge_args(ir, ct)
    # The condition continues on true. Negate the test if the first arm
    # breaks.
    c = disp === nothing ? Literal(true) : operand(ir, disp, :cond)
    # A slot can serve two purposes if they pass the same operand with the
    # same type, but each result needs a slot of its own.
    payload = Any[]
    ptypes = Any[]
    function slot!(o, T, taken = ())
        if !(o isa Absent)
            for j in eachindex(payload)
                payload[j] == o && ptypes[j] == T && !(j in taken) && return j
            end
        end
        push!(payload, o)
        push!(ptypes, T)
        return length(payload)
    end
    # The values of the before region that the continue arm reads.
    reads = Value[]
    function note!(op)
        for i in 1:ir.op_nopnd[op.id]
            o = ir.operands[ir.op_opnd[op.id] + i]
            isvalue(o) || continue
            v = value(o)
            def_region(ir, v) == body && !(v in reads) && push!(reads, v)
        end
    end
    stay === nothing ? note!(ct) : walk(note!, ir, stay)
    foreach(v -> slot!(v, type(ir, v)), reads)
    rpos = Int[]
    for (o, r) in zip(brk, lres)
        push!(rpos, slot!(o, type(ir, r), rpos))
    end

    loc = ir.op_loc[lp.id]
    b = Builder(ir, before(lp); loc)
    wh = add!(b, K_SCF_WHILE, init...; types = ptypes, regions = 2,
              region_args = (Any[type(ir, a) for a in args], ptypes))
    before_r, after_r = region(ir, wh, :before), region(ir, wh, :after)
    swap_bindings!(ir, entry(body), eachindex(args), entry(before_r), eachindex(args))
    swap_bindings!(ir, completion(lp), eachindex(lres), completion(wh), rpos)
    bb = Builder(ir, at_end(before_r); loc)
    move_ops!(ir, first_op(ir, body), something(disp, t), bb)
    cloc = disp === nothing ? ir.op_loc[t.id] : ir.op_loc[disp.id]
    ab = Builder(ir, at_end(after_r); loc)
    p = collect(arguments(ir, after_r))
    stay === nothing || move_ops!(ir, stay, ab)
    add!(ab, K_YIELD, cont...; loc = ir.op_loc[ct.id])
    substitute!(ir, Dict{Value, Any}(v => p[j] for (j, v) in enumerate(reads)), after_r)
    cond = stay_first ? c : jl_call!(bb, Core.Intrinsics.not_int, c; type = Bool)
    add!(bb, K_SCF_CONDITION, cond, payload...; loc = cloc)
    discard!(ir, lp)
    return wh
end


## Converting scf.while to scf.for

"""
Check whether a header test using intrinsic `f` and an update `iv + step`
can become a counted loop. The induction variable, bounds and positive
constant step must share a fixed-width type `T`. The comparison must match
its signedness.

- For `iv < upper` (`le=false`), the first update that reaches or crosses
  `upper` must fit. Unit steps always qualify. A larger step needs a
  constant upper bound with `upper + step - 1 <= typemax(T)` or constant
  endpoints that prove the last update fits.
- For `iv <= upper` (`le=true`), a nonempty loop must reach `upper` and
  then fail the test without wrapping. A unit step needs a constant
  `upper < typemax(T)`. A larger step needs constant endpoints and, for
  a nonempty range, a step that reaches `upper` with `upper + step`
  representable.

Return the step on success. Return `nothing` to retain the original
`scf.while` behavior, including wraparound.
"""
function while_legal(ir::IR, @nospecialize(T), @nospecialize(f), le::Bool,
                     @nospecialize(lower), @nospecialize(upper), @nospecialize(step))
    T = iv_type(T)
    T === nothing && return nothing
    I = Core.Intrinsics
    want = T <: Signed ? (le ? I.sle_int : I.slt_int) : (le ? I.ule_int : I.ult_int)
    f === want || return nothing
    operand_type(ir, lower) === T && operand_type(ir, upper) === T || return nothing
    st = typed_const(ir, step, T)
    st !== nothing && st > zero(T) || return nothing
    lo, up = typed_const(ir, lower, T), typed_const(ir, upper, T)
    tmax = big(typemax(T))
    if !le
        st == one(T) && return st           # `iv < upper` makes `iv + 1 <= upper`
        up === nothing && return nothing
        big(up) + big(st) - 1 <= tmax && return st
        lo === nothing && return nothing
        lo >= up && return st               # An empty loop never increments.
        last = big(lo) + div(big(up) - 1 - big(lo), big(st)) * big(st)
        return last + big(st) <= tmax ? st : nothing
    end
    if st == one(T)
        up === nothing && return nothing
        return big(up) < tmax ? st : nothing    # `upper + 1` fits and fails the test
    end
    (lo === nothing || up === nothing) && return nothing
    lo > up && return st                    # An empty loop never increments.
    (big(up) - big(lo)) % big(st) == 0 || return nothing
    return big(up) + big(st) <= tmax ? st : nothing
end

const WHILE_TESTS = (Core.Intrinsics.slt_int, Core.Intrinsics.sle_int,
                     Core.Intrinsics.ult_int, Core.Intrinsics.ule_int)

function for_from_while!(ir::IR, wh::Op)
    before_r, after_r = region(ir, wh, :before), region(ir, wh, :after)
    A = collect(arguments(ir, before_r))
    B = collect(arguments(ir, after_r))
    init = collect(operands(ir, wh))
    cnd = terminator(ir, before_r)
    P = collect(operands(ir, cnd, :payload))
    y = terminator(ir, after_r)
    Y = collect(operands(ir, y))
    # Match `iv < upper` or `iv <= upper` with `iv` a before-region argument.
    cmp = defining_op(ir, operand(ir, cnd, :cond))
    cmp !== nothing && ir.op_parent[cmp.id] == before_r || return false
    f = nothing
    for g in WHILE_TESTS
        iscall(ir, cmp, g, 2) && (f = g)
    end
    f === nothing && return false
    le = f === Core.Intrinsics.sle_int || f === Core.Intrinsics.ule_int
    x, upper = operands(ir, cmp, :args)[1], operands(ir, cmp, :args)[2]
    x isa Value && x in A || return false
    k = findfirst(==(x), A)
    q = findfirst(==(x), P)
    q === nothing && return false
    inc = defining_op(ir, Y[k])
    iscall(ir, inc, Core.Intrinsics.add_int, 2) && operands(ir, inc, :args)[1] == B[q] &&
        ir.op_parent[inc.id] == after_r || return false
    step = operands(ir, inc, :args)[2]
    lower = init[k]
    # The counted loop reads the upper bound and step once, may read the
    # lower bound twice and can eliminate both the test and the increment.
    (evaluated(ir, upper) || evaluated(ir, step) || evaluated(ir, lower)) && return false
    (evaluates(ir, cmp) || evaluates(ir, inc)) && return false
    st = while_legal(ir, type(ir, A[k]), f, le, lower, upper, step)
    st === nothing && return false
    T = type(ir, A[k])
    # The before region disappears. Hoist operations needed for the loop or
    # its payload and require the remaining operations to be removable.
    hoist = Set{Op}()
    function invariant(o)
        evaluated(ir, o) && return false
        inside(ir, o, before_r) || return true
        op = defining_op(ir, o)
        op !== nothing && ir.op_parent[op.id] == before_r && op != cmp &&
            hoistable(ir, op, wh) || return false
        push!(hoist, op)
        return true
    end
    invariant(upper) || return false
    # Classify payload entries as carries, the induction variable or invariants.
    role = Any[]
    for o in P
        if o isa Value && o in A
            push!(role, findfirst(==(o), A))
        elseif invariant(o)
            push!(role, o)
        else
            return false
        end
    end
    for op in ops(ir, before_r)
        op == cnd || op == cmp || op in hoist || isflat(ir, op) && removable(ir, op) ||
            return false
    end
    # Find the results used after the loop.
    wres = collect(results(ir, wh))
    used = falses(length(wres))
    parent = ir.op_parent[wh.id]
    walk(ir, parent) do op
        for i in 1:ir.op_nopnd[op.id]
            o = ir.operands[ir.op_opnd[op.id] + i]
            isvalue(o) && ir.val_def[value(o).id] == wh.id && (used[ir.val_index[value(o).id]] = true)
        end
    end
    carried = [i for i in eachindex(A) if i != k]
    ivc = any(j -> used[j] && role[j] == k, eachindex(P))
    # Allocate a result for each carry and another for the final induction
    # value if the code after the loop uses it.
    slot(i) = i == k ? length(carried) + 1 : findfirst(==(i), carried)::Int
    subst = Dict{Value, Any}()
    adopted = Dict{Int, Value}()
    for j in eachindex(P)
        used[j] || continue
        r = wres[j]
        if role[j] isa Int
            s = slot(role[j]::Int)
            if haskey(adopted, s)
                fits(ir, r, adopted[s]) || return false
                subst[r] = adopted[s]
            else
                adopted[s] = r
            end
        else
            fits(ir, r, role[j]) || return false
            subst[r] = role[j]
        end
    end
    # Map the after region's arguments to the new body or to invariant values.
    bsubst = Dict{Value, Any}()
    bargs = Dict{Int, Value}()          # before-region index to after-region argument
    for (j, b) in enumerate(B)
        if role[j] isa Int
            i = role[j]::Int
            if haskey(bargs, i)
                fits(ir, b, bargs[i]) || return false
                bsubst[b] = bargs[i]
            else
                bargs[i] = b
            end
        else
            fits(ir, b, role[j]) || return false
            bsubst[b] = role[j]
        end
    end

    for op in collect(ops(ir, before_r))
        op in hoist && move!(ir, op, before(wh))
    end
    loc = ir.op_loc[wh.id]
    b = Builder(ir, before(wh); loc)
    types = Any[type(ir, A[i]) for i in carried]
    ivc && push!(types, T)
    fo = add!(b, K_SCF_FOR, lower, upper, Literal(st), init[carried]..., (ivc ? (lower,) : ())...;
              types, regions = 1, region_args = (Any[T, types...],), attributes = (; inclusive = le),
              loc = ir.op_loc[cmp.id])
    for (s, r) in adopted
        swap_bindings!(ir, completion(wh), (def(ir, r).k,), completion(fo), (s,))
    end
    fbody = region(ir, fo, :body)
    from, to = [q], [1]
    for (s, i) in enumerate(carried)
        haskey(bargs, i) && (push!(from, findfirst(==(bargs[i]), B)); push!(to, s + 1))
    end
    swap_bindings!(ir, entry(after_r), from, entry(fbody), to)
    fb = Builder(ir, at_end(fbody); loc)
    move_ops!(ir, after_r, fb)
    add!(fb, K_YIELD, Y[carried]..., (ivc ? (result(ir, inc),) : ())...;
         loc = ir.op_loc[inc.id])
    substitute!(ir, bsubst, fbody)
    reads_any(ir, fbody, results(ir, inc)) || discard!(ir, inc)
    discard!(ir, wh)
    substitute!(ir, subst, parent)
    return true
end
