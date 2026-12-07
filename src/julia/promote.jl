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
#   its step grid: constant endpoints prove that, or, for a unit step, the guard Julia's
#   `iterate(::UnitRange)` puts around the loop (`unit_range_entry`).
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
# `BigInt`), the guard above, and nothing else: unknown facts fail.

# What Julia's flags say may be deleted where it is. Termination is checked separately,
# since Julia 1.11 never sets its flag.
const REMOVABLE = UInt32(CC.IR_FLAGS_REMOVABLE)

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
return how many became each. A loop that is not proved stays as it is. The use index is
dropped; listeners hear `:restructured`.
"""
function promote_loops!(ir::IR)
    check_idle(ir)
    loops = Op[]
    walk(op -> ir.op_kind[op.id] == K_LOOP && push!(loops, op), ir)
    whiles = fors = 0
    isempty(loops) && return (; whiles, fors)
    # the rewrites erase some of the operations in a loop, which nothing may name
    named = token_targets(ir)
    drop_useindex!(ir)
    empty!(ir.domcache)
    ir.sealing += 1
    try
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
    finally
        ir.sealing -= 1
        empty!(ir.pending)
    end
    notify!(ir, :restructured, NO_OP)
    return (; whiles, fors)
end


## queries

# The operation defining operand `o`, or `nothing` for an argument or a non-value.
function defop(ir::IR, o::Operand)
    isvalue(o) || return nothing
    d = ir.val_def[value(o).id]
    return d > 0 ? Op(d) : nothing
end
respos(ir::IR, o::Operand) = Int(ir.val_index[value(o).id])

# Whether `op` is a `julia.call` of `f` with `n` arguments.
function iscall(ir::IR, op::Union{Op, Nothing}, @nospecialize(f), n::Int)
    op === nothing && return false
    ir.op_kind[op.id] == K_JL_CALL || return false
    length(operands(ir, op)) == n + 1 || return false
    c = callee(ir, op)
    return c !== nothing && something(c) === f
end
callarg(ir::IR, op::Op, i::Int) = operands(ir, op)[i + 1]

# Whether value operand `o` is defined in region `r` or a region inside it.
inside(ir::IR, o::Operand, r::Region) = isvalue(o) && encloses(ir, r, def_region(ir, value(o)))

# The widened type of an operand: a value's stored type, a constant's type.
function jtype(ir::IR, o::Operand)
    isvalue(o) && return type(ir, value(o))
    c = known_constant(ir, o)
    return c === nothing ? nothing : typeof(something(c))
end

# The constant `o` holds if it is one of type `T`.
function typed_const(ir::IR, o::Operand, T::Type)
    c = known_constant(ir, o)
    return c !== nothing && something(c) isa T ? something(c) : nothing
end

# The counted-loop types: fixed-width integers (PLAN §3 of the branch).
iv_type(@nospecialize(T)) = counted_type(T) ? T : nothing

function terminates(ir::IR, op::Op)
    ir.op_flags[op.id] & CC.IR_FLAG_TERMINATES != 0 && return true
    # Julia 1.11 never sets the flag; trust builtins with bounded execution only
    # (`llvmcall` and `atomic_pointermodify` can run user code)
    VERSION >= v"1.12-" && return false
    ir.op_kind[op.id] == K_JL_CALL || return false
    c = callee(ir, op)
    c === nothing && return false
    f = something(c)
    return f === Core.getfield || f === Core.tuple || f === Core.:(===) ||
           f isa Core.IntrinsicFunction && f !== Core.Intrinsics.llvmcall &&
           f !== Core.Intrinsics.atomic_pointermodify
end

isflat(ir::IR, op::Op) = !ownsregions(ir.op_kind[op.id]) && !isterminator(ir.op_kind[op.id])
removable(ir::IR, op::Op) =
    isflat(ir, op) && ir.op_flags[op.id] & REMOVABLE == REMOVABLE && terminates(ir, op)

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
    nargs = length(operands(ir, op)) - 1
    f === Core.:(===) && return nargs == 2
    k = findfirst(p -> p.first === f, TOTAL_INTRINSICS)
    k === nothing && return false
    nargs == TOTAL_INTRINSICS[k].second || return false
    Ts = [jtype(ir, o) for o in operands(ir, op)[2:end]]
    T = first(Ts)
    return T isa DataType && isprimitivetype(T) && all(t -> t === T, Ts)
end

# Whether `op` may run where it did not, with the same result: a total call, or a read
# of a bits field of an immutable object, which only the operands' types decide.
function movable(ir::IR, op::Op)
    total_call(ir, op) && return true
    iscall(ir, op, Core.getfield, 2) || return false
    T = jtype(ir, callarg(ir, op, 1))
    name = known_constant(ir, callarg(ir, op, 2))
    T isa DataType && isconcretetype(T) && !ismutabletype(T) && name !== nothing || return false
    name = something(name)
    (name isa Int ? 1 <= name <= fieldcount(T) : name isa Symbol && hasfield(T, name)) ||
        return false
    return isbitstype(fieldtype(T, name))
end

# Whether `op` of the next arm may also run on the last iteration: a total call whose
# results claim nothing beyond their types, since what inference knew inside the arm (a
# constant, say) need not hold there.
next_arm_op(ir::IR, op::Op) =
    total_call(ir, op) && all(v -> lattice(ir, v) isa Type, results(ir, op))

# Whether `op` can move to just before `lp`: it may run where it did not, and its value
# operands are defined outside `lp` (no transitive hoisting).
hoistable(ir::IR, op::Op, lp::Op) =
    movable(ir, op) &&
    !any(o -> any(r -> inside(ir, o, r), regions(ir, lp)), operands(ir, op))

# A field read `getfield(object, field)` with a constant field: `(object, field)`.
function field_read(ir::IR, o::Operand)
    op = defop(ir, o)
    iscall(ir, op, Core.getfield, 2) || return nothing
    f = known_constant(ir, callarg(ir, op, 2))
    f === nothing && return nothing
    f = something(f)
    f isa Union{Int, Symbol} || return nothing
    return (callarg(ir, op, 1), f)
end

"""
Whether operands `a` and `b` are the same value: the same operand or the same constant,
or reads of the same constant field of the same immutable object. Julia's `iterate` of an
opaque range reads `r.start` and `r.stop` afresh for the guard, the initial state and
the exit test. A field of a mutable object may change between two reads.
"""
function same_value(ir::IR, a::Operand, b::Operand)
    a == b && return true
    ca, cb = known_constant(ir, a), known_constant(ir, b)
    ca !== nothing && cb !== nothing && return something(ca) === something(cb)
    fa, fb = field_read(ir, a), field_read(ir, b)
    (fa === nothing || fb === nothing) && return false
    fa[2] === fb[2] && same_value(ir, fa[1], fb[1]) || return false
    T = jtype(ir, fa[1])
    return T isa DataType && isconcretetype(T) && !ismutabletype(T)
end

# Follow a chain of `not_int`: the operand at its base, whether it is inverted, and the
# calls.
function strip_not(ir::IR, o::Operand)
    inverted = false
    chain = Op[]
    while true
        op = defop(ir, o)
        iscall(ir, op, Core.Intrinsics.not_int, 1) || break
        push!(chain, op)
        o = callarg(ir, op, 1)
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

# Replace operands in every operation of region `r`, nested ones included.
function substitute_in!(ir::IR, r::Region, subst::Dict{Value, Operand})
    isempty(subst) && return
    walk(ir, r) do op
        base = ir.op_opnd[op.id]
        for i in 1:ir.op_nopnd[op.id]
            o = ir.operands[base + i]
            isvalue(o) && haskey(subst, value(o)) && (ir.operands[base + i] = subst[value(o)])
        end
    end
end

# Erase `op` (and what it owns), which nothing reads any more.
function drop!(ir::IR, op::Op)
    unlink!(ir, op)
    kill!(ir, op)
end

# Give `op` the existing values `vals[k]` as its results at positions `pos[k]`.
function adopt_results_at!(ir::IR, op::Op, pos, vals)
    base = ir.op_res[op.id]
    for (k, v) in zip(pos, vals)
        ir.val_def[ir.results[base + k].id] = 0
        ir.results[base + k] = v
        ir.val_def[v.id] = op.id
        ir.val_index[v.id] = k
    end
end

# The end of loop `lp`'s body when it is `if %c {...; continue} {...; break}; unreachable`
# (either polarity) and nothing else in the body continues it, leaves it or returns: the
# `if`, its arm that continues and its arm that breaks.
function loop_tail(ir::IR, lp::Op)
    body = only(regions(ir, lp))
    t = terminator(ir, body)
    t !== nothing && ir.op_kind[t.id] == K_UNREACHABLE || return nothing
    disp = prev_op(ir, t)
    disp !== nothing && ir.op_kind[disp.id] == K_IF && ir.op_nres[disp.id] == 0 ||
        return nothing
    isvalue(operands(ir, disp)[1]) || return nothing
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

"""
Prove that loop `lp` is entered only with `lower <= upper`, from the guard of Julia's
inlined `iterate(::AbstractUnitRange)`:

    %g... = if slt_int(upper, first)          # ult_int for an unsigned type
              yield true, #undef, ...
            else
              yield false, first, ...
            end
    if not_int(%flag) { ... loop %iv0 ... }   # %flag, %iv0 results of that `if`

`lower` must be a result of `g`; `lp` must sit, possibly further nested, in an arm of an
`if` whose condition is the flag result of the same `g` (through `not_int`s), taken when
the flag is false; the flags must be distinct `Bool` literals; the flag-false arm must
yield `first` at `lower`'s position and be the arm on which the comparison was false;
the comparison's operands must be the same values as `upper` and `first`. Returns `g`
and the number of its entered arm, or `nothing`.
"""
function unit_range_entry(ir::IR, lp::Op, lower::Operand, upper::Operand, T::DataType)
    g = defop(ir, lower)
    g !== nothing && ir.op_kind[g.id] == K_IF || return nothing
    ys = [terminator(ir, r) for r in regions(ir, g)]
    all(y -> ir.op_kind[y.id] == K_YIELD, ys) || return nothing
    pos = respos(ir, lower)
    for (gif, arm) in enclosing_arms(ir, lp)
        cond, inverted, _ = strip_not(ir, operands(ir, gif)[1])
        defop(ir, cond) == g || continue
        fpos = respos(ir, cond)
        flags = [operands(ir, y)[fpos] for y in ys]
        all(isliteral, flags) || continue
        fl = [literal(ir, f) for f in flags]
        fl[1] isa Bool && fl[2] isa Bool && fl[1] != fl[2] || continue
        # the arm is taken when the condition is true (arm 1) or false (arm 2); only the
        # path where the flag is false proves anything
        (arm == 1) ⊻ inverted && continue
        entered = fl[1] ? 2 : 1
        first = operands(ir, ys[entered])[pos]
        gcond, ginv, _ = strip_not(ir, operands(ir, g)[1])
        cmp = defop(ir, gcond)
        less = T <: Signed ? Core.Intrinsics.slt_int : Core.Intrinsics.ult_int
        iscall(ir, cmp, less, 2) || return nothing
        # the comparison held on the entered arm: `upper < first`, no proof
        (entered == 1) ⊻ ginv && return nothing
        u, f = callarg(ir, cmp, 1), callarg(ir, cmp, 2)
        same_value(ir, u, upper) && same_value(ir, f, first) || return nothing
        jtype(ir, u) === T && jtype(ir, f) === T || return nothing
        return (g, entered)
    end
    return nothing
end

"""
Legality of the iteration-protocol route: a loop exiting on `iv === upper` before the
increment `iv + step`, as an inclusive `scf.for`. The induction variable, `lower` and
`upper` have one fixed-width integer type `T` and the step is a positive constant of it.
Constant endpoints must be ordered (the loop runs its body at least once, so `lower >
upper` would wrap) and `upper` on the step grid; otherwise the step must be one and the
unit-range guard must hold. Returns `(T, step, guard)`, `guard` being what
`unit_range_entry` found (or `nothing` for constant endpoints), or `nothing`.
"""
function iterate_legal(ir::IR, lp::Op, @nospecialize(T), lower::Operand, upper::Operand,
                       step::Operand)
    T = iv_type(T)
    T === nothing && return nothing
    jtype(ir, lower) === T && jtype(ir, upper) === T || return nothing
    st = typed_const(ir, step, T)
    st !== nothing && st > zero(T) || return nothing
    lo, up = typed_const(ir, lower, T), typed_const(ir, upper, T)
    if lo !== nothing && up !== nothing
        lo <= up || return nothing
        (big(up) - big(lo)) % big(st) == 0 || return nothing
        return (T, st, nothing)
    end
    st == one(T) || return nothing
    guard = unit_range_entry(ir, lp, lower, upper, T)
    guard === nothing && return nothing
    return (T, st, guard)
end

function for_from_loop!(ir::IR, lp::Op)
    tail = loop_tail(ir, lp)
    tail === nothing && return false
    (; disp, stay, leave, stay_first) = tail
    body = only(regions(ir, lp))
    args = collect(arguments(ir, body))
    init = collect(operands(ir, lp))
    first_op(ir, stay) == terminator(ir, stay) || return false
    cont = edge_args(ir, terminator(ir, stay))
    brk = edge_args(ir, terminator(ir, leave))

    # the dispatch tests the done flag of the `if` just before it
    flag, inverted, chain = strip_not(ir, operands(ir, disp)[1])
    g = defop(ir, flag)
    g !== nothing && ir.op_kind[g.id] == K_IF && ir.op_parent[g.id] == body || return false
    # nothing but the `not_int`s between them
    cur = next_op(ir, g)
    for op in Iterators.reverse(chain)
        cur == op || return false
        cur = next_op(ir, cur)
    end
    cur == disp || return false
    fpos = respos(ir, flag)
    then_r, else_r = regions(ir, g)
    ty, ey = terminator(ir, then_r), terminator(ir, else_r)
    ir.op_kind[ty.id] == K_YIELD && ir.op_kind[ey.id] == K_YIELD || return false
    tf, ef = operands(ir, ty)[fpos], operands(ir, ey)[fpos]
    isliteral(tf) && isliteral(ef) && literal(ir, tf) === true && literal(ir, ef) === false ||
        return false            # the equality must take the done arm (then) to `true`
    # the dispatch continues when the flag is false
    stay_first == inverted || return false
    # `if %iv === %upper`
    c = defop(ir, operands(ir, g)[1])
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
    on(vals, o) = isvalue(o) && value(o) in gres ? vals[respos(ir, o)] : o
    cont = [on(next, o) for o in cont]
    brk = [on(done, o) for o in brk]

    # which operand of the equality is the induction variable: a body argument whose
    # continuation is `add_int(iv, step)` defined in the body or the next arm
    found = nothing
    for (a, u) in ((callarg(ir, c, 1), callarg(ir, c, 2)), (callarg(ir, c, 2), callarg(ir, c, 1)))
        isvalue(a) && value(a) in args || continue
        k = findfirst(==(value(a)), args)
        inc = defop(ir, cont[k])
        iscall(ir, inc, Core.Intrinsics.add_int, 2) && callarg(ir, inc, 1) == a || continue
        p = ir.op_parent[inc.id]
        p == body || p == else_r || continue
        found = (k, u, inc)
        break
    end
    found === nothing && return false
    k, upper, inc = found
    iv = args[k]
    lower = init[k]
    step = callarg(ir, inc, 2)
    legal = iterate_legal(ir, lp, type(ir, iv), lower, upper, step)
    legal === nothing && return false
    T, st, guard = legal
    # the upper bound is invariant: defined outside the loop, or hoistable
    hoist = nothing
    if inside(ir, upper, body)
        hoist = defop(ir, upper)
        hoist !== nothing && ir.op_parent[hoist.id] == body && hoistable(ir, hoist, lp) ||
            return false
    end
    # the next arm runs on the last iteration too; the done arm is dropped
    for op in ops(ir, else_r)
        op == ey || next_arm_op(ir, op) || return false
    end
    for op in ops(ir, then_r)
        op == ty || removable(ir, op) || return false
    end
    # the initial value of an argument, for comparing it with the induction variable's:
    # a result of the guard's `if` is the value its entered arm yields
    function initial(o)
        guard === nothing && return o
        gg, entered = guard
        defop(ir, o) == gg || return o
        return operands(ir, terminator(ir, regions(ir, gg)[entered]))[respos(ir, o)]
    end
    # shadows of the induction variable: carried as its increment from the same start
    shadows = Int[]
    for j in eachindex(args)
        j == k && continue
        cont[j] == cont[k] && same_value(ir, initial(init[j]), initial(lower)) &&
            push!(shadows, j)
    end
    carried = [j for j in eachindex(args) if j != k && !(j in shadows)]
    ivs = Set(args[[k; shadows]])
    # each result: the upper bound, the final value of a carry, or an outer value
    lres = collect(results(ir, lp))
    subst = Dict{Value, Operand}()
    adopted = Dict{Int, Value}()        # position in `carried` => the result it is
    for (r, o) in zip(lres, brk)
        isabsent(o) && return false
        if isvalue(o) && value(o) in ivs
            aliasable(ir.ext, ir, r, upper) || return false
            subst[r] = upper
        elseif !inside(ir, o, body)
            aliasable(ir.ext, ir, r, o) || return false
            subst[r] = o
        else
            j = findfirst(j -> cont[j] == o, carried)
            j === nothing && return false
            if haskey(adopted, j)
                aliasable(ir.ext, ir, r, Operand(adopted[j])) || return false
                subst[r] = Operand(adopted[j])
            else
                adopted[j] = r
            end
        end
    end

    # rewrite
    loc = ir.op_loc[lp.id]
    hoist === nothing || (unlink!(ir, hoist); link!(ir, hoist, before(lp)))
    b = Builder(ir, before(lp); loc)
    types = Any[type(ir, args[j]) for j in carried]
    # the loop is where the exit test was, its yield where the increment was: expansion
    # puts what it makes of them there
    fo = add!(b, K_SCF_FOR, lower, upper, Literal(st), init[carried]...; types, regions = 1,
              region_args = (Any[T; types],), attributes = (; inclusive = true),
              loc = ir.op_loc[c.id])
    fbody = only(regions(ir, fo))
    adopt_arguments!(ir, fbody, [iv; args[carried]])
    for (j, r) in adopted
        adopt_results_at!(ir, fo, (j,), (r,))
    end
    fb = Builder(ir, at_end(fbody); loc)
    # the body: what precedes the exit test, then the next arm, then the yield
    stop = g
    cur = first_op(ir, body)
    while cur != stop
        op = cur
        cur = next_op(ir, op)
        unlink!(ir, op)
        link!(ir, op, fb.pos)
        advance!(fb, op)
    end
    move_body!(ir, else_r, fb)
    add!(fb, K_YIELD, cont[carried]...; loc = ir.op_loc[inc.id])
    shadow_subst = Dict{Value, Operand}(args[j] => Operand(iv) for j in shadows)
    substitute_in!(ir, fbody, shadow_subst)
    # the increment and the equality, if nothing reads them now
    reads_any(ir, fbody, results(ir, inc)) || drop!(ir, inc)
    retire!(ir, lp)
    if !reads_any(ir, fbody, results(ir, c), (c,)) && ir.op_parent[c.id] == fbody
        drop!(ir, c)
    end
    substitute_in!(ir, ir.op_parent[fo.id], subst)
    return true
end


## a header test: core.loop to scf.while

function while_from_loop!(ir::IR, lp::Op)
    tail = loop_tail(ir, lp)
    tail === nothing && return nothing
    (; disp, stay, leave, stay_first) = tail
    stay_first || return nothing        # going on when the test holds, as on the branch
    body = only(regions(ir, lp))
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
    any(isabsent, brk) && return nothing
    # the payload: the arguments, then what the loop completes with if it is not one of
    # them already; every result gets a position of its own
    lres = collect(results(ir, lp))
    payload = Operand[Operand(a) for a in args]
    ptypes = Any[type(ir, a) for a in args]
    pos = Int[]
    for (r, o) in zip(lres, brk)
        j = isvalue(o) ? findfirst(==(value(o)), args) : nothing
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
    before_r, after_r = regions(ir, wh)
    adopt_arguments!(ir, before_r, args)
    adopt_results_at!(ir, wh, pos, lres)
    bb = Builder(ir, at_end(before_r); loc)
    cur = first_op(ir, body)
    while cur != disp
        op = cur
        cur = next_op(ir, op)
        unlink!(ir, op)
        link!(ir, op, bb.pos)
        advance!(bb, op)
    end
    add!(bb, K_SCF_CONDITION, operands(ir, disp)[1], payload...; loc = ir.op_loc[disp.id])
    ab = Builder(ir, at_end(after_r); loc)
    move_body!(ir, stay, ab)
    t = terminator(ir, stay)
    add!(ab, K_YIELD, edge_args(ir, t)...; loc = ir.op_loc[t.id])
    bargs = collect(arguments(ir, after_r))
    substitute_in!(ir, after_r, Dict{Value, Operand}(a => Operand(x) for (a, x) in zip(args, bargs)))
    retire!(ir, lp)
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
                     lower::Operand, upper::Operand, step::Operand)
    T = iv_type(T)
    T === nothing && return nothing
    I = Core.Intrinsics
    want = T <: Signed ? (le ? I.sle_int : I.slt_int) : (le ? I.ule_int : I.ult_int)
    f === want || return nothing
    jtype(ir, lower) === T && jtype(ir, upper) === T || return nothing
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
    before_r, after_r = regions(ir, wh)
    A = collect(arguments(ir, before_r))
    B = collect(arguments(ir, after_r))
    init = collect(operands(ir, wh))
    cnd = terminator(ir, before_r)
    P = collect(operands(ir, cnd))[2:end]
    y = terminator(ir, after_r)
    Y = collect(operands(ir, y))
    # `if %iv < %upper` (or `<=`), `%iv` an argument
    cmp = defop(ir, operands(ir, cnd)[1])
    cmp !== nothing && ir.op_parent[cmp.id] == before_r || return false
    f = nothing
    for g in WHILE_TESTS
        iscall(ir, cmp, g, 2) && (f = g)
    end
    f === nothing && return false
    le = f === Core.Intrinsics.sle_int || f === Core.Intrinsics.ule_int
    x, upper = callarg(ir, cmp, 1), callarg(ir, cmp, 2)
    isvalue(x) && value(x) in A || return false
    k = findfirst(==(value(x)), A)
    q = findfirst(==(x), P)
    q === nothing && return false
    inc = defop(ir, Y[k])
    iscall(ir, inc, Core.Intrinsics.add_int, 2) && callarg(ir, inc, 1) == Operand(B[q]) &&
        ir.op_parent[inc.id] == after_r || return false
    step = callarg(ir, inc, 2)
    lower = init[k]
    st = while_legal(ir, type(ir, A[k]), f, le, lower, upper, step)
    st === nothing && return false
    T = type(ir, A[k])
    # the before region goes: what the loop and its payload need of it must be hoisted,
    # the rest removable
    hoist = Set{Op}()
    function invariant(o)
        inside(ir, o, before_r) || return true
        op = defop(ir, o)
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
        if isvalue(o) && value(o) in A
            push!(role, findfirst(==(value(o)), A))
        elseif invariant(o)
            push!(role, o)
        else
            return false
        end
    end
    for op in ops(ir, before_r)
        op == cnd || op == cmp || op in hoist || removable(ir, op) || return false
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
    subst = Dict{Value, Operand}()
    adopted = Dict{Int, Value}()
    for j in eachindex(P)
        used[j] || continue
        r = wres[j]
        if role[j] isa Int
            s = slot(role[j])
            if haskey(adopted, s)
                aliasable(ir.ext, ir, r, Operand(adopted[s])) || return false
                subst[r] = Operand(adopted[s])
            else
                adopted[s] = r
            end
        else
            aliasable(ir.ext, ir, r, role[j]) || return false
            subst[r] = role[j]
        end
    end
    # the after region's arguments: the induction variable, carries, invariant values
    bsubst = Dict{Value, Operand}()
    bargs = Dict{Int, Value}()          # argument `i` => the after argument it is
    for (j, b) in enumerate(B)
        if role[j] isa Int
            i = role[j]
            if haskey(bargs, i)
                aliasable(ir.ext, ir, b, Operand(bargs[i])) || return false
                bsubst[b] = Operand(bargs[i])
            else
                bargs[i] = b
            end
        else
            aliasable(ir.ext, ir, b, role[j]) || return false
            bsubst[b] = role[j]
        end
    end

    # rewrite
    for op in collect(ops(ir, before_r))
        op in hoist || continue
        unlink!(ir, op)
        link!(ir, op, before(wh))
    end
    loc = ir.op_loc[wh.id]
    b = Builder(ir, before(wh); loc)
    types = Any[type(ir, A[i]) for i in carried]
    ivc && push!(types, T)
    fo = add!(b, K_SCF_FOR, lower, upper, Literal(st), init[carried]..., (ivc ? (lower,) : ())...;
              types, regions = 1, region_args = (Any[T; types],), attributes = (; inclusive = le),
              loc = ir.op_loc[cmp.id])
    for (s, r) in adopted
        adopt_results_at!(ir, fo, (s,), (r,))
    end
    fbody = only(regions(ir, fo))
    fargs = collect(arguments(ir, fbody))
    fargs[1] = B[q]
    for (s, i) in enumerate(carried)
        haskey(bargs, i) && (fargs[s + 1] = bargs[i])
    end
    adopt_arguments!(ir, fbody, fargs)
    fb = Builder(ir, at_end(fbody); loc)
    move_body!(ir, after_r, fb)
    add!(fb, K_YIELD, Y[carried]..., (ivc ? (Operand(result(ir, inc)),) : ())...;
         loc = ir.op_loc[inc.id])
    substitute_in!(ir, fbody, bsubst)
    reads_any(ir, fbody, results(ir, inc)) || drop!(ir, inc)
    retire!(ir, wh)
    substitute_in!(ir, parent, subst)
    return true
end
