# Loop promotion (PLAN §3.8), after the counted-loop plan of IRStructurizer's branch
# `tb/forop-inclusive-bounds` (its PLAN.md §3-§4): a `core.loop` of single-exit output
# becomes an `scf.for` or `scf.while` where that is proved to do exactly the same.
# Recognize the shape, prove the counted-range contract (`src/dialects/scf.jl`), and only
# then rewrite; a loop that is not proved stays as it is, which is not an error.
#
# Two routes lead to a counted loop:
#
# - The iteration protocol, an equality exit before the increment (`for i in a:b`):
#
#       loop %init { (%iv, ...): pre...
#         %c = %iv === %upper
#         %x..., %done = if %c { done arm; yield ..., true } { next arm; %n = %iv + %step; yield ..., false }
#         if not_int(%done) { continue ... } { break ... }
#         unreachable }
#
#   becomes an inclusive `scf.for %lower, %upper, %step` whose body is `pre`, then the
#   next arm (run on the last iteration too, so it must be `next_arm_op`), then a yield of
#   what the loop continued with. The done arm is dropped, so it must be
#   removable. The loop must be entered only with `lower <= upper` and reach `upper` on
#   its step grid: constant endpoints prove that, or the emptiness test Julia's `iterate`
#   puts around the loop with the `if`s that compute `upper` (`range_entry`).
#
# - A header test: a loop whose body is `pre...; if %c { stay...; continue ... } { break
#   ... }` becomes an `scf.while` whose before region is `pre` and whose after region is
#   the stay arm, provided the stay arm reads nothing `pre` defines (as on the branch).
#   The condition's payload is the loop's arguments and then what the break carries, so
#   what the loop completes with is unchanged. If the test is `%iv < %upper` or `%iv <=
#   %upper` and the after region adds a positive constant step, the while becomes an
#   exclusive or inclusive `scf.for` once the final increment is proved representable
#   (`while_legal`).
#
# A loop result is what the loop breaks with. On the first route it maps to the final
# value of a carry, the upper bound itself (the induction variable at the exit), or a
# value defined outside the loop; on the second, the payload is the while's arguments,
# so a result is the final value of a carry or, on a zero-trip loop, its initial value,
# which is what the while returns too. The induction variable as a result of a
# header-tested loop is a carry of its own that yields the increment. Results the
# mapping cannot express keep the loop as it is.
#
# Proofs use constants (literals, constant bindings, `Const` lattice elements, compared in
# `BigInt`), the guard above and the conditions of the `if`s that compute `upper`, and
# nothing else: unknown facts fail.

# What Julia's flags say may be deleted where it is. Termination is checked separately,
# since Julia 1.11 never sets its flag.

# Intrinsics that neither throw nor have an effect on operands of one primitive type,
# with their number of arguments.
const TOTAL_INTRINSICS = let I = Core.Intrinsics
    Any[I.add_int => 2, I.sub_int => 2, I.mul_int => 2, I.and_int => 2, I.or_int => 2,
        I.xor_int => 2, I.eq_int => 2, I.ne_int => 2, I.slt_int => 2, I.sle_int => 2,
        I.ult_int => 2, I.ule_int => 2, I.neg_int => 1, I.not_int => 1]
end

"""
    promote_loops!(ir) -> (whiles, fors)

Promote the `core.loop`s of single-exit IR to `scf.while` and `scf.for` where they are
proved to do the same (see the top of `src/julia/promote.jl`), innermost first, and
return how many became each. A loop that is not proved stays as it is.

The proof holds over the IR's `valid_worlds`. A rewritten loop may read the callee of a
call where the loop did not, or not read it where the loop did, when that callee is
Julia's own spelling of a builtin or an intrinsic that no world in the range deprecates.
A range open at the top is trusted as inference trusted it for the types the IR holds:
were such a binding deprecated in a later world, the promoted IR would not know.
"""
function promote_loops!(ir::IR)
    loops = Op[]
    walk(op -> ir.op_kind[op.id] == K_LOOP && push!(loops, op), ir)
    isempty(loops) && return (; whiles = 0, fors = 0)
    # the rewrites erase some of the operations in a loop, which nothing may name
    named = token_targets(ir)
    return batch!(ir) do
        whiles = fors = 0
        for lp in Iterators.reverse(loops)      # preorder reversed: inner loops first
            if !isempty(named)
                inner = Op[lp]
                foreach(r -> walk(op -> push!(inner, op), ir, r), regions(ir, lp))
                any(in(named), inner) && continue
            end
            if for_from_loop!(ir, lp)
                fors += 1
            else
                wh = while_from_loop!(ir, lp)
                wh === nothing && continue
                if for_from_while!(ir, wh)
                    fors += 1
                else
                    whiles += 1
                end
            end
        end
        (; whiles, fors)
    end
end


## queries

respos(ir::IR, v::Value) = Int(ir.val_index[v.id])

# Whether `op` is a `julia.call` of `f` with `n` arguments.
function iscall(ir::IR, op::Union{Op, Nothing}, @nospecialize(f), n::Int)
    op === nothing && return false
    ir.op_kind[op.id] == K_JL_CALL || return false
    length(operands(ir, op, :args)) == n || return false
    c = callee(ir, op)
    return c !== nothing && something(c) === f
end

# Whether value operand `o` is defined in region `r` or a region inside it.
inside(ir::IR, @nospecialize(o), r::Region) = o isa Value && encloses(ir, r, def_region(ir, o))

# The constant `o` holds if it is one of type `T`.
function typed_const(ir::IR, @nospecialize(o), ::Type{T}) where {T}
    c = known_constant(ir, o)
    c === nothing && return nothing
    x = something(c)
    return x isa T ? x : nothing
end

# The lifts' aliasing check and substitution, which take operand words.
fits(ir::IR, r::Value, @nospecialize(x)) = aliasable(ir.ext, ir, r, encode!(ir, x))
substitute!(ir::IR, subst::Dict{Value, Any}, r) =
    substitute_values!(ir, Dict{Value, Operand}(v => encode!(ir, x) for (v, x) in subst), r)

# The counted-loop types: fixed-width integers (PLAN §3 of the branch).
iv_type(@nospecialize(T)) = counted_type(T) ? T : nothing

isflat(ir::IR, op::Op) = !ownsregions(ir.op_kind[op.id]) && !isterminator(ir.op_kind[op.id])

# Whether `op` cannot throw or have an effect wherever it runs: `===`, or an intrinsic
# that is total on operands of one primitive type, given the stored types (claims that
# hold wherever the operands are visible). Julia's flags cannot answer this: they hold
# where inference saw the operation and can rest on what dominated it there (a division
# after a test for zero does not throw).
function total_call(ir::IR, op::Op)
    ir.op_kind[op.id] == K_JL_CALL || return false
    c = callee(ir, op)
    c === nothing && return false
    f = something(c)
    args = operands(ir, op, :args)
    nargs = length(args)
    f === Core.:(===) && return nargs == 2
    k = findfirst(p -> p.first === f, TOTAL_INTRINSICS)
    k === nothing && return false
    nargs == TOTAL_INTRINSICS[k].second || return false
    Ts = [operand_type(ir, o) for o in args]
    T = first(Ts)
    return T isa DataType && isprimitivetype(T) && all(t -> t === T, Ts)
end

# Whether `op` may run where it did not, with the same result: a total call, or a read
# of a bits field of an immutable object, which only the operands' types decide.
function movable(ir::IR, op::Op)
    total_call(ir, op) && return true
    iscall(ir, op, Core.getfield, 2) || return false
    T = operand_type(ir, operands(ir, op, :args)[1])
    name = known_constant(ir, operands(ir, op, :args)[2])
    T isa DataType && isconcretetype(T) && !ismutabletype(T) && name !== nothing || return false
    name = something(name)
    (name isa Int ? 1 <= name <= fieldcount(T) : name isa Symbol && hasfield(T, name)) ||
        return false
    return isbitstype(fieldtype(T, name))
end

# Whether operand `o` is evaluated where it is used: a binding, which may be undefined,
# warn or change, or a literal the layer runs or reads in place (an expression, a binding
# partition). Promotion makes no such evaluation run where it did not, nor changes how
# often it runs. (Task P3 is to let a binding that is proved defined, silent and constant
# count as data.)
evaluated(ir::IR, @nospecialize(o)) =
    o isa GlobalRef || o isa Literal && in_place(ir.ext, o.value) !== nothing

# Whether evaluating call `op`'s operands reads nothing that may be undefined, warn or
# change: no argument is evaluated in place, and its callee is a spelling that reads the
# function it names silently wherever the call runs (`silent_callee`).
reads_nothing(ir::IR, op::Op) =
    silent_callee(ir, op) && !any(o -> evaluated(ir, o), operands(ir, op, :args))

# Whether the callee of call `op` is read silently and is the same function wherever the
# call runs: the function itself as a literal; its own name in `Core` or
# `Core.Intrinsics`, constants from Julia's first world that are never rebound; its own
# name in `Base`, the spelling Julia's inlining gives builtins and intrinsics, unless that
# binding is deprecated in a world of the IR's `valid_worlds` (in the current world
# without them); or, where Julia names a callee by the binding partition it resolved
# (1.14), a partition of a constant, not backdated, that carries no deprecation. Anything
# else, an alias in another module for one, could warn or throw when read even though it
# names the same function. A range of worlds open at the top is trusted as inference
# trusted it. (Task P3 is to give the Julia layer one predicate for bindings that are
# data, and to settle what an open range permits.)
function silent_callee(ir::IR, op::Op)
    c = callee(ir, op)
    c === nothing && return false
    f = something(c)
    x = operand(ir, op, :callee)
    if x isa GlobalRef
        x.name === nameof(f) || return false
        (x.mod === Core || x.mod === Core.Intrinsics) && return true
        return x.mod === Base && never_deprecated(x, julia_info(ir).valid_worlds)
    end
    x isa Literal || return false
    x.value === f && return true
    return silent_partition(x.value, f)
end

@static if isdefined(Base, :partition_restriction)
    const DEPRECATION_FLAGS = |(UInt8(0), (getfield(Base, n) for n in (:PARTITION_FLAG_DEPRECATED,
        :PARTITION_FLAG_DEPWARN, :PARTITION_FLAG_IMPLICITLY_DEPRECATED) if isdefined(Base, n))...)
    function silent_partition(@nospecialize(x), @nospecialize(f))
        x isa Core.BindingPartition || return false
        k = Base.binding_kind(x)
        return Base.is_defined_const_binding(k) && k != Base.PARTITION_KIND_BACKDATED_CONST &&
               x.kind & DEPRECATION_FLAGS == 0 && Base.partition_restriction(x) === f
    end
    # Whether binding `g` carries no deprecation in any world of `worlds`.
    function never_deprecated(g::GlobalRef, worlds)
        worlds === nothing && return !Base.isdeprecated(g.mod, g.name)
        b = convert(Core.Binding, g)
        w = worlds.min_world
        while true
            p = CC.lookup_binding_partition(w, b)
            p.kind & DEPRECATION_FLAGS == 0 || return false
            p.max_world >= worlds.max_world && return true
            w = p.max_world + 1
        end
    end
else
    silent_partition(@nospecialize(x), @nospecialize(f)) = false
    # (Julia 1.11 records no worlds: deprecation as it is now)
    never_deprecated(g::GlobalRef, worlds) = !Base.isdeprecated(g.mod, g.name)
end

# Whether `op` of the next arm may also run on the last iteration: a total call that
# evaluates no argument in place and whose results claim nothing beyond their types,
# since what inference knew inside the arm (a constant, say) need not hold there.
next_arm_op(ir::IR, op::Op) =
    total_call(ir, op) && reads_nothing(ir, op) &&
    all(v -> lattice(ir, v) isa Type, results(ir, op))

# Whether `op` can move to just before `lp`: it may run where it did not, evaluates no
# argument in place, and its value operands are defined outside `lp` (no transitive
# hoisting).
hoistable(ir::IR, op::Op, lp::Op) =
    movable(ir, op) && reads_nothing(ir, op) &&
    !any(o -> any(r -> inside(ir, o, r), regions(ir, lp)), operands(ir, op))

# A field read `getfield(object, field)` with a constant field: `(object, field)`.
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
Whether operands `a` and `b` are the same value: the same operand or the same constant,
or reads of the same constant field of the same immutable object. Julia's `iterate` of an
opaque range reads `r.start` and `r.stop` afresh for the guard, the initial state and
the exit test. A field of a mutable object may change between two reads.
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

# Follow a chain of `not_int`: the operand at its base, whether it is inverted, and the
# calls.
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

# The `if` arms that enclose `op`, innermost first: `(if, arm number)`.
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

# Whether any operation in region `r` (nested ones included) other than those in `skip`
# reads one of `vals`.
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

# The end of loop `lp`'s body when it is `if %c {...; continue} {...; break}; unreachable`
# (either polarity) and nothing else in the body continues it, leaves it or returns: the
# `if`, its arm that continues and its arm that breaks.
function loop_tail(ir::IR, lp::Op)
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
    first_op(ir, leave) == terminator(ir, leave) || return nothing
    # nothing else leaves the body: no other transfer to the loop, out of it, or `return`
    issetequal(leaves(ir, lp), (terminator(ir, stay), terminator(ir, leave))) || return nothing
    return (; disp, stay, leave, stay_first = k == 1)
end

edge_args(ir::IR, t::Op) = collect(arguments(ir, only(edges(ir, t))))


## the iteration protocol: core.loop to an inclusive scf.for

# The entry proof. Julia's `iterate` puts the loop in the arm of an `if` testing the done
# flag of an `if` that yields `(true, #undef...)` when the range is empty and `(false,
# first...)` otherwise. For a loop from `first` by a positive constant `step` that exits
# on `iv === upper`, the counted-range contract holds when, on every path on which that
# flag is false, `first <= upper` and `upper - first` is a multiple of `step`. A unit range's emptiness test
# says the first; a `StepRange`'s says `first === last || first < last`, and its `last`
# is a tree of `if`s (Base's `steprange_last`):
#
#     stop === start                -> stop                              (one iteration)
#     stop < start                  -> start - 1                         (empty: the test fails)
#     otherwise                     -> stop - rem(stop - start, step)    (on the grid)
#
# The proof walks that tree, splitting on the `if`s that `upper` is a result of, with
# what the path through them and the emptiness test say (facts: comparisons of the
# induction variable's type, through `not_int` and `=== true`, and one `and_int` or
# `or_int` of them), and closes each leaf by a contradiction among the facts, `upper`
# being `first`, a unit step with `first <= upper`, or the remainder form with `first <=
# stop`. Unknown facts fail. The walk expands each result in the tree at most once per
# alternative of the emptiness test: below `upper` it enters only results yielded once
# (by the arm it came from), and an arm adds one conjunction of facts (only the
# emptiness test is split into alternatives). An operand is resolved once per set of
# facts; the work at a result grows with the number of facts on its path.

# A comparison the proof reads: `f(a, b)` with `f` the induction variable type's `<`,
# `<=` or `===`.
struct Atom
    f::Any
    a::Any
    b::Any
end
const Fact = Pair{Atom, Bool}

# A loop from `first` by `step` in type `T` whose exit compares with `upper`, and what
# each operand resolves to under each set of facts.
struct RangeProof
    ir::IR
    T::DataType
    first::Any
    upper::Any
    step::Any
    resolved::IdDict{Vector{Fact}, Dict{Any, Any}}
end
RangeProof(ir, T, first, upper, step) =
    RangeProof(ir, T, first, upper, step, IdDict{Vector{Fact}, Dict{Any, Any}}())

less_than(T) = T <: Signed ? Core.Intrinsics.slt_int : Core.Intrinsics.ult_int
less_equal(T) = T <: Signed ? Core.Intrinsics.sle_int : Core.Intrinsics.ule_int

# The yields of an `if` whose arms both yield.
function if_yields(ir::IR, op::Union{Op, Nothing})
    op !== nothing && ir.op_kind[op.id] == K_IF || return nothing
    ys = [terminator(ir, r) for r in regions(ir, op)]
    all(y -> ir.op_kind[y.id] == K_YIELD, ys) || return nothing
    return ys
end

# A `Bool` operand through `not_int` and `=== true` (or `false`): what it tests, and
# whether inverted.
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

# The comparison a `Bool` operand is (`nothing` for anything else).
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

# What condition `c` being `v` says: alternatives, each a conjunction of facts. A
# constant gives none or one empty one; an `and_int` that is false or an `or_int` that
# is true the alternatives of its two operands if `split`, else one empty conjunction;
# one that is true (false) both operands' facts. What is not a comparison says nothing.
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

# What `o` is under `facts`: a result of an `if` whose condition they decide is what the
# taken arm yields.
function resolve(P::RangeProof, facts::Vector{Fact}, @nospecialize(o))
    known = get!(Dict{Any, Any}, P.resolved, facts)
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

# `facts` and the conjunction `conj`, whose operands are resolved under `facts`.
assume(P::RangeProof, facts::Vector{Fact}, conj) =
    Fact[facts; [Atom(a.f, resolve(P, facts, a.a), resolve(P, facts, a.b)) => v for (a, v) in conj]]

# Whether condition `c` is known under `facts`.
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

# What is known of `a < b`, `a == b` and `b < a` in the order of `T`: each `true`,
# `false` or `nothing`. Besides constants and the facts, two pieces of arithmetic: `x - 1
# < x` for an `x` that something is below, and `p - q >= 0` for a signed `p` and a
# constant `0 <= q <= p`. (Under facts that contradict each other, any answer is right:
# no path has them.) Without `arith`, `a` and `b` are taken as resolved: the facts'
# operands are, and resolving again could come back here.
function order(P::RangeProof, facts::Vector{Fact}, @nospecialize(a), @nospecialize(b); arith::Bool = true)
    ir, T = P.ir, P.T
    arith && ((a, b) = (resolve(P, facts, a), resolve(P, facts, b)))
    ca, cb = typed_const(ir, a, T), typed_const(ir, b, T)
    ca !== nothing && cb !== nothing && return (ca < cb, ca == cb, cb < ca)
    same_value(ir, a, b) && return (false, true, false)
    lt = eq = gt = nothing
    for (f, v) in facts
        fwd = same_value(ir, f.a, a) && same_value(ir, f.b, b)
        fwd || same_value(ir, f.a, b) && same_value(ir, f.b, a) || continue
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
        T <: Signed && cb === zero(T) && nonnegative(P, facts, a) && (lt = false)
    end
    # exactly one of the three holds
    lt === true && return (true, false, false)
    eq === true && return (false, true, false)
    gt === true && return (false, false, true)
    lt === false && eq === false && return (false, false, true)
    lt === false && gt === false && return (false, true, false)
    eq === false && gt === false && return (true, false, false)
    return (lt, eq, gt)
end

# Whether `y` is `x - 1` and below `x`: something is below `x`.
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

# Whether `d` is `p - q` with a constant `0 <= q <= p`, so that it does not wrap.
function nonnegative(P::RangeProof, facts::Vector{Fact}, @nospecialize(d))
    ir, T = P.ir, P.T
    op = defining_op(ir, d)
    iscall(ir, op, Core.Intrinsics.sub_int, 2) || return false
    p, q = operands(ir, op, :args)[1], operands(ir, op, :args)[2]
    c = typed_const(ir, resolve(P, facts, q), T)
    return c !== nothing && c >= zero(T) && order(P, facts, q, p)[3] === false
end

# Whether one fact contradicts what the others make known.
function inconsistent(P::RangeProof, facts::Vector{Fact})
    for (i, (a, v)) in enumerate(facts)
        others = facts[[1:i-1; i+1:end]]
        r = holds(P, others, a)
        delete!(P.resolved, others)         # a context of this query only
        r === !v && return true
    end
    return false
end

# Whether `u` is `stop - rem(stop - first, step)` with `first <= stop`: the remainder
# taken unsigned (through `bitcast`s between `T` and its unsigned type, which keep the
# value modulo 2^n), or signed of a difference known not to be negative. Then `first <=
# u` and `u - first` is a multiple of `step`.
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
    iscall(ir, op, I.sub_int, 2) || return false
    stop, r = res(operands(ir, op, :args)[1]), res(operands(ir, op, :args)[2])
    operand_type(ir, stop) === T && operand_type(ir, r) === T || return false
    order(P, facts, P.first, stop)[3] === false || return false
    isdiff(d) = (dop = defining_op(ir, d);
                 iscall(ir, dop, I.sub_int, 2) && same_value(ir, res(operands(ir, dop, :args)[1]), stop) &&
                 same_value(ir, res(operands(ir, dop, :args)[2]), res(P.first)))
    function isstep(@nospecialize(s))
        s = uncast(s)
        c = something(typed_const(ir, s, T), typed_const(ir, s, unsigned(T)), Some(nothing))
        return c !== nothing && big(c) == big(P.step)
    end
    x = uncast(r)
    rop = defining_op(ir, x)
    if operand_type(ir, x) === unsigned(T) &&
       (iscall(ir, rop, I.urem_int, 2) || iscall(ir, rop, I.checked_urem_int, 2))
        # `stop - first` is exact as an unsigned number, since `first <= stop`
        return isdiff(uncast(operands(ir, rop, :args)[1])) && isstep(operands(ir, rop, :args)[2])
    elseif T <: Signed && x === r &&
           (iscall(ir, rop, I.srem_int, 2) || iscall(ir, rop, I.checked_srem_int, 2))
        d = res(operands(ir, rop, :args)[1])
        return isdiff(d) && isstep(operands(ir, rop, :args)[2]) &&
               order(P, facts, d, Literal(zero(T)))[1] === false
    end
    return false
end

# Whether on every path consistent with `path` and the `entry` facts (in which `upper`
# stands for `u`) `first <= u` and `u - first` is a multiple of the step.
function on_grid(P::RangeProof, entry::Vector{Fact}, path::Vector{Fact}, @nospecialize(u))
    ir = P.ir
    at(o) = same_value(ir, o, P.upper) ? u : o
    facts = assume(P, path, [Atom(a.f, at(a.a), at(a.b)) => v for (a, v) in entry])
    inconsistent(P, facts) && return true
    _, eq, gt = order(P, facts, P.first, u)
    eq === true && return true
    P.step == one(P.T) && gt === false && return true
    remainder_leaf(P, facts, u) && return true
    # go into the `if` that `u` is a result of, the arm its condition takes if the facts
    # know it, else both; below `upper`, only for a result yielded once (by the arm we
    # came from), so that each result is expanded once
    op = defining_op(ir, u)
    ys = if_yields(ir, op)
    ys === nothing && return false
    u === P.upper || nuses(ir, u) == 1 || return false
    c = operand(ir, op, :cond)
    t = truth(P, path, c)
    for (k, v) in ((1, true), (2, false))
        t === !v && continue
        x = operands(ir, ys[k])[respos(ir, u)]
        for conj in (t === nothing ? cases(P, c, v) : [Fact[]])
            x isa Absent && !inconsistent(P, assume(P, path, conj)) && return false
            x isa Absent || on_grid(P, entry, assume(P, path, conj), x) || return false
        end
    end
    return true
end

"""
Prove that loop `lp`, from `lower` by the positive constant `step` and exiting on `iv ===
upper`, is entered only with `lower <= upper` and `upper` on the step grid, from the
guard of Julia's inlined `iterate`:

    %g... = if %empty                         # the range's emptiness test
              yield true, #undef, ...
            else
              yield false, first, ...
            end
    if not_int(%flag) { ... loop %iv0 ... }   # %flag, %iv0 results of that `if`

`lower` must be a result of `g`; `lp` must sit, possibly further nested, in an arm of an
`if` whose condition is the flag result of the same `g` (through `not_int`s), taken when
the flag is false; the flags must be distinct `Bool` literals; the flag-false arm yields
`first` at `lower`'s position. Then what the emptiness test says on that arm, and the
`if`s that define `upper`, must prove the contract (see above). Returns `g` and the number
of its entered arm, or `nothing`.
"""
function range_entry(ir::IR, lp::Op, @nospecialize(lower), @nospecialize(upper), T::DataType,
                     @nospecialize(step))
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
        # the arm is taken when the condition is true (arm 1) or false (arm 2); only the
        # path where the flag is false proves anything
        (arm == 1) ⊻ inverted && continue
        entered = fl[1] ? 2 : 1
        first = operands(ir, ys[entered])[respos(ir, lower)]
        operand_type(ir, first) === T || return nothing
        P = RangeProof(ir, T, first, upper, step)
        for entry in cases(P, operand(ir, g, :cond), entered == 1; split = true)
            on_grid(P, entry, Fact[], upper) || return nothing
        end
        return (g, entered)
    end
    return nothing
end

"""
Legality of the iteration-protocol route: a loop exiting on `iv === upper` before the
increment `iv + step`, as an inclusive `scf.for`. The induction variable, `lower` and
`upper` have one fixed-width integer type `T` and the step is a positive constant of it.
Constant endpoints must be ordered (the loop runs its body at least once, so `lower >
upper` would wrap) and `upper` on the step grid; otherwise `range_entry` must prove the
same from the range's guard. Returns `(T, step, guard)`, `guard` being what `range_entry`
found (or `nothing` for constant endpoints), or `nothing`.
"""
function iterate_legal(ir::IR, lp::Op, @nospecialize(T), @nospecialize(lower), @nospecialize(upper),
                       @nospecialize(step))
    T = iv_type(T)
    T === nothing && return nothing
    operand_type(ir, lower) === T && operand_type(ir, upper) === T || return nothing
    st = typed_const(ir, step, T)
    st !== nothing && st > zero(T) || return nothing
    lo, up = typed_const(ir, lower, T), typed_const(ir, upper, T)
    if lo !== nothing && up !== nothing
        lo <= up || return nothing
        (big(up) - big(lo)) % big(st) == 0 || return nothing
        return (T, st, nothing)
    end
    guard = range_entry(ir, lp, lower, upper, T, st)
    guard === nothing && return nothing
    return (T, st, guard)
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

    # the dispatch tests the done flag of the `if` just before it
    flag, inverted, chain = strip_not(ir, operand(ir, disp, :cond))
    g = defining_op(ir, flag)
    g !== nothing && ir.op_kind[g.id] == K_IF && ir.op_parent[g.id] == body || return false
    # nothing but the `not_int`s between them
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
        return false            # the equality must take the done arm (then) to `true`
    # the dispatch continues when the flag is false
    stay_first == inverted || return false
    # `if %iv === %upper`
    c = defining_op(ir, operand(ir, g, :cond))
    iscall(ir, c, Core.:(===), 2) && ir.op_parent[c.id] == body || return false
    # the results of `g` are read by nothing but the dispatch and its transfers, those of
    # the `not_int`s by nothing but each other and the dispatch
    skip = Set([chain; disp])
    gres = Set(results(ir, g))
    reads_any(ir, body, gres, union(skip, (terminator(ir, stay), terminator(ir, leave)))) &&
        return false
    reads_any(ir, body, Set(v for op in chain for v in results(ir, op)), skip) && return false
    # what each transfer carries on its own path
    done = collect(operands(ir, ty))
    next = collect(operands(ir, ey))
    on(vals, o) = o isa Value && o in gres ? vals[respos(ir, o)] : o
    # (new names: a closure below captures `cont`, which must be assigned once)
    cont = [on(next, o) for o in cont_args]
    brk = [on(done, o) for o in brk_args]
    # the rewrite drops the done arm's transfer, runs the next arm's on the last iteration
    # too and moves the loop's own: none of them may evaluate an operand in place
    ev(os) = any(o -> evaluated(ir, o), os)
    (ev(done) || ev(next) || ev(cont_args) || ev(brk_args)) && return false

    # which operand of the equality is the induction variable: a body argument whose
    # continuation is `add_int(iv, step)` defined in the body or the next arm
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
    # the loop read them at every iteration, the `scf.for` reads them once, and `lower`
    # twice once expanded; the exit test, its `not_int`s and (unless the next arm holds it)
    # the increment go
    (evaluated(ir, upper) || evaluated(ir, step) || evaluated(ir, lower)) && return false
    reads_nothing(ir, c) && reads_nothing(ir, inc) && all(op -> reads_nothing(ir, op), chain) ||
        return false
    legal = iterate_legal(ir, lp, type(ir, iv), lower, upper, step)
    legal === nothing && return false
    T, st, guard = legal
    # the upper bound is invariant: defined outside the loop, or hoistable
    hoist = nothing
    if inside(ir, upper, body)
        hoist = defining_op(ir, upper)
        hoist !== nothing && ir.op_parent[hoist.id] == body && hoistable(ir, hoist, lp) ||
            return false
    end
    # the next arm runs on the last iteration too; the done arm is dropped
    for op in ops(ir, else_r)
        op == ey || next_arm_op(ir, op) || return false
    end
    for op in ops(ir, then_r)
        op == ty || isflat(ir, op) && removable(ir, op) || return false
    end
    # the initial value of an argument, for comparing it with the induction variable's:
    # a result of the guard's `if` is the value its entered arm yields
    function initial(o)
        guard === nothing && return o
        gg, entered = guard
        defining_op(ir, o) == gg || return o
        return operands(ir, terminator(ir, regions(ir, gg)[entered]))[respos(ir, o)]
    end
    # shadows of the induction variable: carried as its increment from the same start (not
    # one entered with a read, which would go with the shadow: it stays a carry)
    shadows = Int[]
    for j in eachindex(args)
        j == k && continue
        !evaluated(ir, init[j]) && cont[j] == cont[k] &&
            same_value(ir, initial(init[j]), initial(lower)) && push!(shadows, j)
    end
    carried = [j for j in eachindex(args) if j != k && !(j in shadows)]
    ivs = Set(args[pushfirst!(copy(shadows), k)])
    # each result: the upper bound, the final value of a carry, or an outer value
    lres = collect(results(ir, lp))
    subst = Dict{Value, Any}()
    adopted = Dict{Int, Value}()        # position in `carried` => the result it is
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
            j === nothing && return false
            if haskey(adopted, j)
                fits(ir, r, adopted[j]) || return false
                subst[r] = adopted[j]
            else
                adopted[j] = r
            end
        end
    end

    # The loop runs only on the guard's entered arm, where `lower` is the range's first
    # element: start from that when it is visible at the loop and read nothing in place,
    # so that a consumer lowering the loop sees a constant start as one.
    start = lower
    if guard !== nothing
        x = initial(lower)
        if (x isa Literal || x isa Value && encloses(ir, def_region(ir, x), ir.op_parent[guard[1].id])) &&
           !evaluated(ir, x) && operand_type(ir, x) === T
            start = x
        end
    end

    # rewrite
    loc = ir.op_loc[lp.id]
    hoist === nothing || move!(ir, hoist, before(lp))
    b = Builder(ir, before(lp); loc)
    types = Any[type(ir, args[j]) for j in carried]
    # the loop is where the exit test was, its yield where the increment was: expansion
    # puts what it makes of them there
    fo = add!(b, K_SCF_FOR, start, upper, Literal(st), init[carried]...; types, regions = 1,
              region_args = (Any[T, types...],), attributes = (; inclusive = true),
              loc = ir.op_loc[c.id])
    fbody = region(ir, fo, :body)
    swap_bindings!(ir, entry(body), pushfirst!(copy(carried), k), entry(fbody), 1:length(carried)+1)
    for (j, r) in adopted
        swap_bindings!(ir, completion(lp), (def(ir, r).k,), completion(fo), (j,))
    end
    fb = Builder(ir, at_end(fbody); loc)
    # the body: what precedes the exit test, then the next arm, then the yield
    move_ops!(ir, first_op(ir, body), g, fb)
    move_ops!(ir, else_r, fb)
    add!(fb, K_YIELD, cont[carried]...; loc = ir.op_loc[inc.id])
    shadow_subst = Dict{Value, Any}(args[j] => iv for j in shadows)
    # (here and below, what a value is replaced by is never replaced itself: an outer
    # value, the upper bound, or a result or argument that stays)
    substitute!(ir, shadow_subst, fbody)
    # the increment and the equality, if nothing reads them now
    reads_any(ir, fbody, results(ir, inc)) || discard!(ir, inc)
    discard!(ir, lp)
    if !reads_any(ir, fbody, results(ir, c), (c,)) && ir.op_parent[c.id] == fbody
        discard!(ir, c)
    end
    substitute!(ir, subst, ir.op_parent[fo.id])
    return true
end


## a header test: core.loop to scf.while

function while_from_loop!(ir::IR, lp::Op)
    tail = loop_tail(ir, lp)
    tail === nothing && return nothing
    (; disp, stay, leave, stay_first) = tail
    stay_first || return nothing        # going on when the test holds, as on the branch
    body = region(ir, lp, :body)
    args = collect(arguments(ir, body))
    init = collect(operands(ir, lp))
    # the stay arm becomes the after region, which sees nothing the header defines
    header = Set{Value}()
    cur = first_op(ir, body)
    while cur != disp
        union!(header, results(ir, cur))
        cur = next_op(ir, cur)
    end
    reads_any(ir, stay, header) && return nothing
    brk = edge_args(ir, terminator(ir, leave))
    any(Base.Fix2(isa, Absent), brk) && return nothing
    # what the loop breaks with becomes the condition's payload, passed on both ways
    any(o -> evaluated(ir, o), brk) && return nothing
    # the payload: the arguments, then what the loop completes with if it is not one of
    # them already; every result gets a position of its own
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


## scf.while to scf.for

"""
Legality of the header-tested route: a while testing `iv < upper` (`le` false) or `iv <=
upper` (`le` true) with intrinsic `f`, whose after region continues with `iv + step`, as
an exclusive or inclusive `scf.for`. Besides one fixed-width type `T` for all of them, a
positive constant step and a comparison whose signedness is `T`'s:

- `<`: the first update reaching or crossing `upper` is representable. A unit step needs
  nothing more; a larger one a constant `upper` with `upper + step - 1 <= typemax`, or
  constant endpoints whose last update fits.
- `<=`: the update and the failed test that follows amount to stopping at `upper`. A unit
  step needs a constant `upper < typemax`; a larger one constant endpoints with `upper`
  on the step grid and `upper + step` representable.

Returns the step, or `nothing`: the while then keeps its own semantics, wrapping
included.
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
        lo >= up && return st               # statically empty: no update runs
        last = big(lo) + div(big(up) - 1 - big(lo), big(st)) * big(st)
        return last + big(st) <= tmax ? st : nothing
    end
    if st == one(T)
        up === nothing && return nothing
        return big(up) < tmax ? st : nothing    # `upper + 1` fits and fails the test
    end
    (lo === nothing || up === nothing) && return nothing
    lo > up && return st                    # statically empty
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
    # `if %iv < %upper` (or `<=`), `%iv` an argument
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
    # the loop read them at every iteration, the `scf.for` reads them once; `lower` may
    # become an operand twice; the test and the increment go
    (evaluated(ir, upper) || evaluated(ir, step) || evaluated(ir, lower)) && return false
    reads_nothing(ir, cmp) && reads_nothing(ir, inc) || return false
    st = while_legal(ir, type(ir, A[k]), f, le, lower, upper, step)
    st === nothing && return false
    T = type(ir, A[k])
    # the before region goes: what the loop and its payload need of it must be hoisted,
    # the rest removable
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
    # each payload position: the final value of a carry (argument `i`), the induction
    # variable, or an invariant value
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
    # which results are read after the loop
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
    # the results of the for: one per carried argument, then the induction variable's
    # final value if it is read
    slot(i) = i == k ? length(carried) + 1 : findfirst(==(i), carried)
    subst = Dict{Value, Any}()
    adopted = Dict{Int, Value}()
    for j in eachindex(P)
        used[j] || continue
        r = wres[j]
        if role[j] isa Int
            s = slot(role[j])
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
    # the after region's arguments: the induction variable, carries, invariant values
    bsubst = Dict{Value, Any}()
    bargs = Dict{Int, Value}()          # argument `i` => the after argument it is
    for (j, b) in enumerate(B)
        if role[j] isa Int
            i = role[j]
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

    # rewrite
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
