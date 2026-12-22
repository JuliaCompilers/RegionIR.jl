# Check which single-exit loops become `scf.for` or `scf.while`. Expand and
# execute the result against Julia, including cases with wraparound.

using RegionIR: IR, Op, ROOT, kind, ops, regions, arguments, results, operands, terminator,
                attributes, walk, verify, structurize, expand_loops!, promote_loops!,
                exclusive_loops!, type, region, setoperand!, setattributes!, Use, insert!,
                before, operand, result,
                Builder, add!, value!, yield!, return!, Literal, completion, entry,
                K_SCF_FOR, K_SCF_WHILE, K_SCF_CONDITION, K_LOOP, K_IF, K_YIELD, K_BREAK,
                K_CONTINUE, K_UNREACHABLE, K_JL_CALL

pr_ops(ir, k) = (out = Op[]; walk(op -> kind(ir, op) == k && push!(out, op), ir); out)
pr_count(ir) = (fors = length(pr_ops(ir, K_SCF_FOR)), whiles = length(pr_ops(ir, K_SCF_WHILE)),
                loops = length(pr_ops(ir, K_LOOP)))
inclusive_flags(ir) = [attributes(ir, op).inclusive for op in pr_ops(ir, K_SCF_FOR)]

# The single-exit profile enables promotion by default.
promoted(f, tt; kwargs...) =
    structurize(only(Base.code_ircode(f, tt))[1]; profile = :single_exit, kwargs...)

function run_promoted(ir, args...)
    expand_loops!(ir)
    verify(ir; profile = :single_exit)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    return rt_lower(back)(args...)
end

# Specialize on the first input's types and compare every input with Julia.
function promoted_matches(f, inputs)
    ir = promoted(f, Tuple{map(typeof, first(inputs))...})
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    return all(args -> isequal(oc(args...), f(args...)), inputs)
end

# Throw on the fourth visit so we can observe wraparound without hanging
# on an infinite loop.
const VISITS = Any[]
@noinline function visit!(i)
    push!(VISITS, i)
    length(VISITS) >= 4 && error("too many visits")
    return nothing
end

# Record the visited values and either the return value or `:threw`.
function visits(f, args...)
    empty!(VISITS)
    r = try f(args...) catch; :threw end
    return (copy(VISITS), r)
end

# This iterator resembles a unit range but wraps through zero. It visits
# `0xfe`, `0xff` and `0x00` before the equality test stops it.
struct PrWrapIter end
Base.iterate(::PrWrapIter) = (0xfe, 0xfe)
Base.iterate(::PrWrapIter, s::UInt8) = s == 0x00 ? nothing : (s + 0x01, s + 0x01)

const pr_some_global = 5
const pr_identical = Core.:(===)
const pr_zero = 0
# Reading the deprecated alias can warn. Leave `pr_undefined` undefined.
const pr_deprecated_identical = Core.:(===)
Base.deprecate(@__MODULE__, :pr_deprecated_identical)
# A constant binding that the continue arm of a hand-built loop reads.
const pr_late = 1000

# Count effects in both the exit and advance arms of `iterate`.
struct PrEffectIter{OnExit} end
Base.iterate(::PrEffectIter) = (Int8(1), Int8(1))
function Base.iterate(::PrEffectIter{OnExit}, i::Int8) where OnExit
    if i == Int8(3)
        OnExit && visit!(99)
        nothing
    else
        OnExit || visit!(Int(i))
        (i + Int8(1), i + Int8(1))
    end
end

# Equality means the iterator should continue.
struct PrEqualityContinues end
Base.iterate(::PrEqualityContinues) = (0x01, 0x01)
Base.iterate(::PrEqualityContinues, s::UInt8) = s == 0x03 ? (s + 0x01, s + 0x01) : nothing

@noinline pr_opaque_range(a, b) = a:b

# Use Base's `OrdinalRange` iteration with different ways to compute `last`.
# `:tile` models cuTile's unsigned remainder through bitcasts. `:iron` models
# IRON's `urem_int` in the original range type. The other cases test the
# proof against malformed endpoints and different emptiness tests.
struct PrRange{How, T} <: OrdinalRange{T, T}
    start::T
    step::T
    stop::T
    PrRange{How}(a::T, s::T, b::T) where {How, T} = new{How, T}(a, s, pr_last(Val(How), a, s, b))
end
Base.first(r::PrRange) = r.start
Base.step(r::PrRange) = r.step
Base.last(r::PrRange) = r.stop
Base.isempty(r::PrRange) = (r.start != r.stop) & ((r.step > zero(r.step)) != (r.stop > r.start))
Base.isempty(r::PrRange{:inverted}) =
    !((r.start != r.stop) & ((r.step > zero(r.step)) != (r.stop > r.start)))
@inline function pr_last(::Union{Val{:tile}, Val{:inverted}}, start::T, step::T, stop::T) where {T}
    U = unsigned(T)
    I = Core.Intrinsics
    stop == start && return stop
    if step > zero(step)
        stop < start && return start - oneunit(step)
        remain = I.bitcast(T, I.urem_int(I.bitcast(U, stop - start), I.bitcast(U, step)))
        return stop - remain
    else
        stop > start && return start + oneunit(step)
        remain = I.bitcast(T, I.urem_int(I.bitcast(U, start - stop), I.bitcast(U, -step)))
        return stop + remain
    end
end
@inline function pr_last(::Val{:iron}, start::T, step::T, stop::T) where {T}
    z = zero(step)
    step == z && throw(ArgumentError("step cannot be zero"))
    stop == start && return stop
    (step > z) != (stop > start) && return Base.steprange_last_empty(start, step, stop)
    absdiff, absstep = stop > start ? (stop - start, step) : (start - stop, -step)
    remain = Core.Intrinsics.urem_int(absdiff, absstep)
    return stop > start ? stop - remain : stop + remain
end
@inline pr_last(::Val{:offgrid}, start::T, step::T, stop::T) where {T} =
    stop == start ? stop : stop < start ? start - oneunit(step) : stop - oneunit(step)
# The divisor differs from the step.
@inline function pr_last(::Val{:offstep}, start::T, step::T, stop::T) where {T}
    stop == start && return stop
    stop < start && return start - oneunit(step)
    return stop - Core.Intrinsics.urem_int(stop - start, T(2))
end
# Casting the difference through `Bool` preserves only its low bit.
@inline function pr_last(::Val{:boolcast}, start::T, step::T, stop::T) where {T}
    I = Core.Intrinsics
    stop == start && return stop
    stop < start && return start - oneunit(step)
    return stop - I.urem_int(I.bitcast(T, I.bitcast(Bool, stop - start)), step)
end
# Exercise Julia 1.14's `_isemptyrange` test, including `start != stop`,
# on every supported Julia version.
@inline function pr_last(::Val{:base114}, start::T, step::T, stop::T) where {T}
    z = zero(step)
    step == z && throw(ArgumentError("step cannot be zero"))
    stop == start && return stop
    (start != stop) & ((step > z) != (stop > start)) &&
        return step > z ? start - oneunit(step) : start + oneunit(step)
    absdiff, absstep = stop > start ? (stop - start, step) : (start - stop, -step)
    remain = absdiff isa Signed && absdiff < zero(absdiff) ? pr_overflow_case(absdiff, absstep) :
             convert(typeof(absdiff), absdiff % absstep)
    return stop > start ? stop - remain : stop + remain
end
@noinline pr_overflow_case(d, s) = convert(typeof(d), unsigned(d) % s)

# Build the CFG that Julia 1.11 and 1.12 produce for `for i in first:upper`.
# The guard uses `cmp`. The loop counts iterations, computes `(next, done)`
# and branches on `not_int(done)`. Try both branch polarities for entering
# the loop when the flag is false. Use `bound=3` to test against the guard's
# upper bound or `bound=4` for an argument the guard never compared.
function unit_range_guard_ir(; bound::Int = 3, cmp::Symbol = :slt_int, inverted::Bool = false)
    guard = [(stmts = [(Expr(:call, GlobalRef(Base, cmp), Argument(3), Argument(2)), Bool),
                       (GotoIfNot(SSAValue(1), 3), Any)], succs = [2, 3]),
             (stmts = [(GotoNode(4), Any)], succs = [4]),
             (stmts = [(GotoNode(4), Any)], succs = [4])]
    flag = (PhiNode(Int32[2, 3], Any[true, false]), Bool)                  # %5
    iv0 = (PhiNode(Int32[3], Any[Argument(2)]), Int)                      # %6
    next_phi = Vector{Any}(undef, 2); next_phi[2] = SSAValue(16)
    loop(h, merge) = [
        (stmts = [(PhiNode(Int32[4, h + 5], Any[SSAValue(6), SSAValue(18)]), Int),   # %9 iv
                  (PhiNode(Int32[4, h + 5], Any[0, SSAValue(13)]), Int),             # %10 count
                  (GotoNode(h + 1), Any)], succs = [h + 1]),
        (stmts = [(Expr(:call, GlobalRef(Core, :(===)), SSAValue(9), Argument(bound)), Bool),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(10), 1), Int),
                  (GotoIfNot(SSAValue(12), h + 3), Any)], succs = [h + 2, h + 3]),
        (stmts = [(GotoNode(h + 4), Any)], succs = [h + 4]),
        (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(9), 1), Int),
                  (GotoNode(h + 4), Any)], succs = [h + 4]),
        (stmts = [(PhiNode(Int32[h + 2, h + 3], next_phi), Int),
                  (PhiNode(Int32[h + 2, h + 3], Any[true, false]), Bool),
                  (Expr(:call, GlobalRef(Base, :not_int), SSAValue(19)), Bool),
                  (GotoIfNot(SSAValue(20), h + 6), Any)], succs = [h + 5, h + 6]),
        (stmts = [(GotoNode(h), Any)], succs = [h]),
        (stmts = [(GotoNode(merge), Any)], succs = [merge]),
    ]
    exit_path(merge) = (stmts = [(GotoNode(merge), Any)], succs = [merge])
    blocks = if inverted
        vcat(guard,
             [(stmts = [flag, iv0, (GotoIfNot(SSAValue(5), 6), Any)], succs = [5, 6]),
              exit_path(13)],
             loop(6, 13),
             [(stmts = [(PhiNode(Int32[5, 12], Any[0, SSAValue(13)]), Int),
                        (ReturnNode(SSAValue(24)), Any)], succs = Int[])])
    else
        vcat(guard,
             [(stmts = [flag, iv0, (Expr(:call, GlobalRef(Base, :not_int), SSAValue(5)), Bool),
                        (GotoIfNot(SSAValue(7), 12), Any)], succs = [5, 12])],
             loop(5, 13),
             [exit_path(13),
              (stmts = [(PhiNode(Int32[11, 12], Any[SSAValue(13), 0]), Int),
                        (ReturnNode(SSAValue(25)), Any)], succs = Int[])])
    end
    return current_worlds(entry_preds!(build_ir(blocks, Any[Tuple{}, Int, Int, Int])))
end

# Record induction values in order and count increments that overflow.
# Stop after `PEEL_CAP` visits so even a range of 2^64 elements can be
# checked by comparing its prefix.
const PEELED = Any[]
const PEEL_CAP = 300
const BAD_INCREMENTS = Ref(0)
struct PeelCap <: Exception end
@noinline function peel_visit!(x)
    push!(PEELED, x)
    length(PEELED) >= PEEL_CAP && throw(PeelCap())
    return nothing
end
@noinline function peel_check!(iv::T, step::T) where {T}
    Base.add_with_overflow(iv, step)[2] && (BAD_INCREMENTS[] += 1)
    return nothing
end

# Build `scf.for a, b, step` over `T` with runtime bounds and a literal
# or runtime step. Force endpoint peeling even when `exclusive_loops!`
# would choose a simpler form. Check each resulting loop's increment on
# every iteration and record the original body's values and trip count.
function peel_ir(T, st; inclusive)
    nargs = st === :arg ? 3 : 2
    ir = IR(Any[Any; fill(T, nargs)])
    args = arguments(ir, ROOT)[2:end]
    b = Builder(ir)
    step = st === :arg ? args[3] : Literal(T(st))
    fo = add!(b, K_SCF_FOR, args[1], args[2], step, Literal(0); types = (Int,), regions = 1,
              region_args = ((T, Int),), attributes = (; inclusive))
    iv, n = arguments(ir, region(ir, fo, :body))
    bb = Builder(ir, region(ir, fo, :body))
    value!(bb, K_JL_CALL, Literal(peel_visit!), iv; type = Nothing)
    yield!(bb, value!(bb, K_JL_CALL, Literal(Core.Intrinsics.add_int), n, Literal(1); type = Int))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}; fill(T, nargs)])
    RegionIR.batch!(() -> RegionIR.peel_for!(ir, fo), ir)
    verify(ir; profile = :single_exit)
    fors = pr_ops(ir, K_SCF_FOR)
    @test length(fors) == (inclusive ? 2 : 1)
    @test all(fors) do op
        !attributes(ir, op).inclusive && type(ir, first(arguments(ir, region(ir, op, :body)))) <: Signed
    end
    for op in fors
        body = region(ir, op, :body)
        insert!(ir, RegionIR.at_start(body), K_JL_CALL, Literal(peel_check!),
                first(arguments(ir, body)), operand(ir, op, :step); types = (Nothing,))
    end
    verify(ir; profile = :single_exit)
    expand_loops!(ir)
    return rt_lower(CC.IRCode(ir))
end

# Compute the reference range in `BigInt`. Return `nothing` if a nonempty
# inclusive range misses `b` or an exclusive range's last increment overflows.
function peel_reference(a::T, b::T, s::T; inclusive) where {T}
    a, b, s = big(a), big(b), big(s)
    if inclusive
        a <= b && (b - a) % s != 0 && return nothing
        last = b
    else
        a < b && a + cld(b - a, s) * s > typemax(T) && return nothing
        last = b - 1
    end
    n = last < a ? 0 : div(last - a, s) + 1
    return (n, [T(a + i * s) for i in 0:min(n, PEEL_CAP) - 1])
end

# Count mismatches in the trip count or induction sequence. For capped
# ranges compare the first `PEEL_CAP` values.
function peel_matches(oc, T, s, inputs; inclusive, runtime_step)
    bad = 0
    for (a, b) in inputs
        want = peel_reference(a, b, s; inclusive)
        want === nothing && continue
        empty!(PEELED)
        got = try
            oc(a, b, (runtime_step ? (s,) : ())...)
        catch e
            e isa PeelCap || rethrow()
            :cap
        end
        n, first = want
        ok = n >= PEEL_CAP ? got === :cap && PEELED == first : got == n && PEELED == first
        ok || (bad += 1)
    end
    return bad
end

@testset "promotion" begin

@testset "inclusive ranges ending at typemax" begin
    tm_const() = (c = 0; for i in typemax(Int)-1:typemax(Int); c += 1; end; c)
    u8_full() = (c = 0; for i in 0x00:0xff; c += 1; end; c)
    i8_step() = (c = 0; for i in Int8(1):Int8(2):Int8(127); c += Int(i); end; c)
    for (f, want) in ((tm_const, 2), (u8_full, 256), (i8_step, sum(1:2:127)))
        ir = promoted(f, Tuple{})
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        @test inclusive_flags(ir) == [true]
        @test run_promoted(ir) == want == f()
    end
    # The entry guard proves a runtime unit range even when it ends at `typemax`.
    count_range(a, b) = (s = 0; for i in a:b; s += 1; end; s)
    for T in (Int, UInt8)
        ir = promoted(count_range, Tuple{T, T})
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        @test inclusive_flags(ir) == [true]
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        for (a, b) in ((typemax(T) - T(1), typemax(T)), (typemax(T), typemax(T)),
                       (T(5), T(1)), (T(1), T(5)), (typemin(T), typemin(T) + T(3)))
            @test oc(a, b) == count_range(a, b)
        end
    end
end

@testset "refused: a wrapping `<=` loop" begin
    # For `n == typemax(UInt8)`, `while i <= n` visits fe, ff, 00 and 01
    # before the body throws. An inclusive counted loop would stop at ff.
    # Keep the while loop unless we can prove `n < typemax(UInt8)`.
    le_wrap(i::UInt8, n::UInt8) = (while i <= n; visit!(i); i += 0x01; end; i)
    native = visits(le_wrap, 0xfe, 0xff)
    @test native == ([0xfe, 0xff, 0x00, 0x01], :threw)
    ir = promoted(le_wrap, Tuple{UInt8, UInt8})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test visits(oc, 0xfe, 0xff) == native
    @test visits(oc, 0x01, 0x03) == visits(le_wrap, 0x01, 0x03) == ([0x01, 0x02, 0x03], 0x04)
    # A constant bound below `typemax` supplies that proof.
    le_const(i::UInt8) = (while i <= 0xfe; i += 0x01; end; i)
    ir = promoted(le_const, Tuple{UInt8})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    @test inclusive_flags(ir) == [true]
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    for i in (0x00, 0xfd, 0xfe, 0xff)
        @test oc(i) == le_const(i)       # Check the final counter even after zero trips.
    end
end

@testset "refused: a wrapping custom iterator" begin
    # A unit-range guard would skip the whole loop. This iterator starts
    # above its endpoint and reaches it by wrapping.
    wrap_visits() = (for i in PrWrapIter(); visit!(i); end; nothing)
    native = visits(wrap_visits)
    @test native == ([0xfe, 0xff, 0x00], nothing)
    ir = promoted(wrap_visits, Tuple{})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir))) == native
end

@testset "refused: iterator effects and equality polarity" begin
    consume(r) = (s = 0; for i in r; s += Int(i); end; s)
    for on_exit in (true, false)
        r = PrEffectIter{on_exit}()
        native = visits(consume, r)
        @test native[1] == (on_exit ? [99] : [1, 2])
        ir = promoted(consume, Tuple{typeof(r)})
        @test pr_count(ir).fors == 0
        expand_loops!(ir)
        @test visits(rt_lower(CC.IRCode(ir)), r) == native
    end
    r = PrEqualityContinues()
    ir = promoted(consume, Tuple{typeof(r)})
    @test pr_count(ir).fors == 0
    @test run_promoted(ir, r) == consume(r) == 1
end

@testset "the unit-range guard, hand-built" begin
    for inverted in (false, true)
        code = unit_range_guard_ir(; inverted)
        CC.verify_ir(code)
        ir = structurize(code; profile = :single_exit)
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        for (a, b) in ((1, 5), (5, 1), (3, 3), (typemax(Int) - 1, typemax(Int)))
            @test oc(a, b, b) == length(a:b)
        end
    end
    # The exit compares against a bound the guard never checked.
    ir = structurize(unit_range_guard_ir(; bound = 4); profile = :single_exit)
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    @test run_promoted(ir, 1, 5, 5) == 5
    # The guard uses the wrong signedness for the induction variable.
    ir = structurize(unit_range_guard_ir(; cmp = :ult_int); profile = :single_exit)
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    @test run_promoted(ir, 1, 5, 5) == 5
end

@testset "what the next arm and the dispatch may hold" begin
    # This loop runs from -2 through 0. The next arm divides by `iv`, safe
    # only because the exit test excludes zero. Promotion would execute
    # the division on the final iteration despite the original safety flags.
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(PhiNode(Int32[1, 6], Any[-2, SSAValue(12)]), Int),
                  (PhiNode(Int32[1, 6], Any[0, SSAValue(5)]), Int),
                  (PhiNode(Int32[1, 6], Any[0, SSAValue(13)]), Int),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), SSAValue(2)), Int),
                  (Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), 0), Bool),
                  (GotoIfNot(SSAValue(6), 4), Any)], succs = [3, 4]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(Expr(:call, GlobalRef(Core.Intrinsics, :checked_sdiv_int), 10, SSAValue(2)), Int),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                  (GotoNode(5), Any)], succs = [5]),
        (stmts = [(PhiNode(Int32[4], Any[SSAValue(10)]), Int),
                  (PhiNode(Int32[4], Any[SSAValue(9)]), Int),
                  (PhiNode(Int32[3, 4], Any[true, false]), Bool),
                  (Expr(:call, GlobalRef(Base, :not_int), SSAValue(14)), Bool),
                  (GotoIfNot(SSAValue(15), 7), Any)], succs = [6, 7]),
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    code.stmts.flag[9] = CC.IR_FLAGS_REMOVABLE | CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_NOUB |
                         CC.IR_FLAG_TERMINATES
    code = current_worlds(entry_preds!(code))
    @test rt_lower(code)() == -3
    ir = structurize(code; profile = :single_exit)
    @test pr_count(ir).fors == 0
    @test run_promoted(ir) == -3
    # The loop visits only 0. Its untaken next arm calls `===` with one argument.
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(PhiNode(Int32[1, 6], Any[0, SSAValue(12)]), Int),
                  (PhiNode(Int32[1, 6], Any[7, SSAValue(5)]), Int),
                  (PhiNode(Int32[1, 6], Any[false, SSAValue(13)]), Bool),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), SSAValue(2)), Int),
                  (Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), 0), Bool),
                  (GotoIfNot(SSAValue(6), 4), Any)], succs = [3, 4]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(Expr(:call, GlobalRef(Core, :(===)), SSAValue(2)), Bool),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                  (GotoNode(5), Any)], succs = [5]),
        (stmts = [(PhiNode(Int32[4], Any[SSAValue(10)]), Int),
                  (PhiNode(Int32[4], Any[SSAValue(9)]), Bool),
                  (PhiNode(Int32[3, 4], Any[true, false]), Bool),
                  (Expr(:call, GlobalRef(Base, :not_int), SSAValue(14)), Bool),
                  (GotoIfNot(SSAValue(15), 7), Any)], succs = [6, 7]),
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    code = current_worlds(entry_preds!(code))
    @test rt_lower(code)() == 7
    ir = structurize(code; profile = :single_exit)
    @test pr_count(ir).fors == 0
    @test run_promoted(ir) == 7
    # This loop also visits only 0. Executing the next arm would add a
    # global read that could throw or warn. A silent constant or literal
    # permits promotion. Some Julia versions reject binding operands here,
    # so execute only the literal case.
    function next_arm_reads(x)
        code = build_ir([
            (stmts = [(GotoNode(2), Any)], succs = [2]),
            (stmts = [(PhiNode(Int32[1, 6], Any[0, SSAValue(12)]), Int),
                      (PhiNode(Int32[1, 6], Any[7, SSAValue(5)]), Int),
                      (PhiNode(Int32[1, 6], Any[false, SSAValue(13)]), Bool),
                      (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), SSAValue(2)), Int),
                      (Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), 0), Bool),
                      (GotoIfNot(SSAValue(6), 4), Any)], succs = [3, 4]),
            (stmts = [(GotoNode(5), Any)], succs = [5]),
            (stmts = [(Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), x), Bool),
                      (Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                      (GotoNode(5), Any)], succs = [5]),
            (stmts = [(PhiNode(Int32[4], Any[SSAValue(10)]), Int),
                      (PhiNode(Int32[4], Any[SSAValue(9)]), Bool),
                      (PhiNode(Int32[3, 4], Any[true, false]), Bool),
                      (Expr(:call, GlobalRef(Base, :not_int), SSAValue(14)), Bool),
                      (GotoIfNot(SSAValue(15), 7), Any)], succs = [6, 7]),
            (stmts = [(GotoNode(2), Any)], succs = [2]),
            (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
        ], Any[Tuple{}])
        return current_worlds(entry_preds!(code))
    end
    code = next_arm_reads(5)
    @test rt_lower(code)() == 7
    ir = structurize(code; profile = :single_exit)
    @test pr_count(ir).fors == 1
    @test run_promoted(ir) == 7
    # Defer verification because these edits deliberately put a nonconstant
    # binding in argument position.
    unchecked() do
    ir = structurize(code; profile = :single_exit, promote = false)
    cmp = only(op for op in pr_ops(ir, K_JL_CALL)
               if callee_is(ir, op, Core.:(===)) && operands(ir, op, :args)[2] == Literal(5))
    RegionIR.setoperand!(ir, RegionIR.Use(cmp, 3), GlobalRef(Main, :pr_undefined))
    @test promote_loops!(ir) == (; whiles = 1, fors = 0)
    # A deprecated alias for `===` can warn even though its value is
    # constant. Check the callee, arguments and values yielded by the arm
    # that promotion would remove.
    function edited(f)
        ir = structurize(code; profile = :single_exit, promote = false)
        cmp = only(op for op in pr_ops(ir, K_JL_CALL)
                   if callee_is(ir, op, Core.:(===)) &&
                      operands(ir, op, :args)[2] == Literal(5))
        f(ir, cmp)
        return promote_loops!(ir).fors
    end
    @test edited((ir, cmp) -> nothing) == 1
    @test edited((ir, cmp) -> RegionIR.setoperand!(ir, RegionIR.Use(cmp, 1), GlobalRef(Core, :(===)))) == 1
    @test edited((ir, cmp) -> RegionIR.setoperand!(ir, RegionIR.Use(cmp, 3), GlobalRef(Main, :pr_some_global))) == 1
    @test edited((ir, cmp) -> RegionIR.setoperand!(ir, RegionIR.Use(cmp, 1), GlobalRef(Main, :pr_identical))) == 1
    @test edited((ir, cmp) -> RegionIR.setoperand!(ir, RegionIR.Use(cmp, 1), GlobalRef(Main, :pr_deprecated_identical))) == 0
    # Expansion can use the start twice, once in the entry guard and again
    # to initialize the counter. Require a start that is safe to duplicate.
    for (g, fors) in ((:pr_undefined, 0), (:pr_zero, 1))
        @test edited() do ir, cmp
            lp = only(pr_ops(ir, K_LOOP))
            RegionIR.setoperand!(ir, RegionIR.Use(lp, 1), GlobalRef(Main, g))
        end == fors
    end
    for (name, fors) in ((:pr_undefined, 0), (:pr_some_global, 1))
        @test edited() do ir, cmp
            g = RegionIR.owner(ir, RegionIR.parent(ir, cmp))   # `cmp` is in the next arm.
            done = terminator(ir, regions(ir, g)[1])
            k = findfirst(o -> o isa RegionIR.Absent, collect(operands(ir, done)))
            RegionIR.setoperand!(ir, RegionIR.Use(done, k), GlobalRef(Main, name))
        end == fors
    end
    end
    # The next arm uses a constant tuple index of 1. Running it on the last
    # iteration would use `iv = 2`, invalidating that inference.
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(PhiNode(Int32[1, 6], Any[1, SSAValue(13)]), Int),
                  (PhiNode(Int32[1, 6], Any[3, SSAValue(5)]), Int),
                  (PhiNode(Int32[1, 6], Any[0, SSAValue(14)]), Int),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), SSAValue(4)), Int),
                  (Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), 2), Bool),
                  (GotoIfNot(SSAValue(6), 4), Any)], succs = [3, 4]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 0), Core.Const(1)),
                  (Expr(:call, GlobalRef(Core, :getfield), (10,), SSAValue(9)), Int),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                  (GotoNode(5), Any)], succs = [5]),
        (stmts = [(PhiNode(Int32[4], Any[SSAValue(11)]), Int),
                  (PhiNode(Int32[4], Any[SSAValue(10)]), Int),
                  (PhiNode(Int32[3, 4], Any[true, false]), Bool),
                  (Expr(:call, GlobalRef(Base, :not_int), SSAValue(15)), Bool),
                  (GotoIfNot(SSAValue(16), 7), Any)], succs = [6, 7]),
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    code = current_worlds(entry_preds!(code))
    @test rt_lower(code)() == 13
    ir = structurize(code; profile = :single_exit)
    @test pr_count(ir).fors == 0
    @test run_promoted(ir) == 13
    # The next arm adds to an integer carry. The carry becomes `nothing`
    # before the final iteration.
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(PhiNode(Int32[1, 6], Any[1, SSAValue(12)]), Int),
                  (PhiNode(Int32[1, 6], Any[4, SSAValue(5)]), Int),
                  (PhiNode(Int32[1, 6], Any[3, SSAValue(13)]), Union{Int, Nothing}),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), SSAValue(2)), Int),
                  (Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), 2), Bool),
                  (GotoIfNot(SSAValue(6), 4), Any)], succs = [3, 4]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(4), 10), Int),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                  (GotoNode(5), Any)], succs = [5]),
        (stmts = [(PhiNode(Int32[4], Any[SSAValue(10)]), Int),
                  (PhiNode(Int32[4], Any[nothing]), Nothing),
                  (PhiNode(Int32[3, 4], Any[true, false]), Bool),
                  (Expr(:call, GlobalRef(Base, :not_int), SSAValue(14)), Bool),
                  (GotoIfNot(SSAValue(15), 7), Any)], succs = [6, 7]),
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    code = current_worlds(entry_preds!(code))
    @test rt_lower(code)() == 7
    ir = structurize(code; profile = :single_exit)
    @test pr_count(ir).fors == 0
    @test run_promoted(ir) == 7
    # The negated done flag controls the loop and escapes as a result.
    # Removing the negation would lose a value used on both paths.
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(PhiNode(Int32[1, 6], Any[-2, SSAValue(9)]), Int),
                  (PhiNode(Int32[1, 6], Any[true, SSAValue(11)]), Bool),
                  (Expr(:call, GlobalRef(Core, :(===)), SSAValue(2), 0), Bool),
                  (GotoIfNot(SSAValue(4), 4), Any)], succs = [3, 4]),
        (stmts = [(GotoNode(5), Any)], succs = [5]),
        (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                  (GotoNode(5), Any)], succs = [5]),
        (stmts = [(PhiNode(Int32[4], Any[SSAValue(7)]), Int),
                  (PhiNode(Int32[3, 4], Any[true, false]), Bool),
                  (Expr(:call, GlobalRef(Base, :not_int), SSAValue(10)), Bool),
                  (GotoIfNot(SSAValue(11), 7), Any)], succs = [6, 7]),
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(11)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    code = current_worlds(entry_preds!(code))
    @test rt_lower(code)() == false
    ir = structurize(code; profile = :single_exit)
    @test pr_count(ir).fors == 0
    @test run_promoted(ir) == false
end

@testset "dynamic unit ranges" begin
    sum_opaque(a, b) = (s = 0; for i in pr_opaque_range(a, b); s += i; end; s)
    sum_arg(r::UnitRange{Int}) = (s = 0; for i in r; s += i; end; s)
    nested_dep(n) = (s = 0; for i in 1:n; for j in 1:i; s += i * j; end; end; s)
    in_if(b::Bool, n) = (s = 0; if b; for i in 1:n; s += i; end; end; s)
    last_iv(n) = (j = 0; for outer j in 1:n; end; j)
    for (f, inputs, nfor) in ((sum_opaque, [(2, 5), (5, 2)], 1),
                              (sum_arg, [(3:7,), (7:3,)], 1),
                              (nested_dep, [(4,), (0,)], 2),
                              (in_if, [(true, 4), (false, 4)], 1),
                              (last_iv, [(3,), (0,)], 1))
        ir = promoted(f, Tuple{map(typeof, first(inputs))...})
        @test pr_count(ir) == (fors = nfor, whiles = 0, loops = 0)
        @test all(inclusive_flags(ir))
        @test promoted_matches(f, inputs)
    end
    # Use the original first element to expose a constant start.
    ir = promoted(nested_dep, Tuple{Int})
    @test [operand(ir, op, :lower) for op in pr_ops(ir, K_SCF_FOR)] == [Literal(1), Literal(1)]
end

# A bottom-tested loop's body dominates its exit, so Julia can read the
# last iteration's value without a phi. Promotion needs an extra carry
# with an absent initial input. Also check `@isdefined` for an empty loop.
function pr_last_value(x, n)
    local y
    for k in 1:n
        y = x * k
    end
    return @isdefined(y) ? y : -1.0
end
function pr_last_two(x)
    y = z = x
    for k in 1:3
        y = x * k
        z = y + k
    end
    return (y, z)
end
@testset "a value of the last iteration" begin
    for (f, inputs) in ((pr_last_value, [(2.0, 3), (2.0, 0), (2.0, -1), (0.5, 1)]),
                        (pr_last_two, [(2.0,), (-1.5,)]))
        ir = promoted(f, Tuple{map(typeof, first(inputs))...})
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        fo = only(pr_ops(ir, K_SCF_FOR))
        @test any(o -> o isa RegionIR.Absent, operands(ir, fo, :init))
        @test promoted_matches(f, inputs)
        # Repeat after lowering to exclusive bounds.
        ir = promoted(f, Tuple{map(typeof, first(inputs))...})
        RegionIR.exclusive_loops!(ir)
        @test length(pr_ops(ir, K_SCF_FOR)) == 1
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        @test all(args -> isequal(oc(args...), f(args...)), inputs)
    end
end

# A later fact can refine an operand named by an earlier fact. Once `p`
# holds, `first` resolves to `a`. The proof must still find the comparison
# with `first`. Build this example in `UInt` with step 3 and no emptiness test.
#
#     p = k < 1
#     first = p ? a : b
#     q = stop < first
#     upper = q ? first : (c ? stop - urem(stop - first, 3) : first)
#
# Test `c = p` and `c = q | p`. In the latter case the enclosing branch
# rules out `q`, leaving `p`. Repeat with `stop` computed by an `if` and
# `first` supplied as an argument.
function pr_grid_ir(c_or::Bool, computed_stop::Bool)
    ir = IR(fill(UInt, 4); ext = fresh_info(Any[UInt, UInt, UInt, UInt]))
    k, y, z, w = arguments(ir, ROOT)
    b = Builder(ir)
    call(b, f, xs...; T = UInt) = value!(b, K_JL_CALL, Literal(f), xs...; type = T)
    branch(b, c) = add!(b, K_IF, c; types = (UInt,), regions = 2)
    arm(op, n) = Builder(ir, regions(ir, op)[n])
    I = Core.Intrinsics
    p = call(b, I.ult_int, k, Literal(UInt(1)); T = Bool)
    sel = branch(b, p)
    yield!(arm(sel, 1), y)
    yield!(arm(sel, 2), z)
    first, stop = computed_stop ? (w, result(ir, sel)) : (result(ir, sel), w)
    q = call(b, I.ult_int, stop, first; T = Bool)
    out = branch(b, q)
    yield!(arm(out, 1), first)
    ob = arm(out, 2)
    inner = branch(ob, c_or ? call(ob, I.or_int, q, p; T = Bool) : p)
    ib = arm(inner, 1)
    r = call(ib, I.urem_int, call(ib, I.sub_int, stop, first), Literal(UInt(3)))
    yield!(ib, call(ib, I.sub_int, stop, r))
    yield!(arm(inner, 2), first)
    yield!(ob, result(ir, inner))
    upper = result(ir, out)
    return!(b, upper)
    verify(ir)
    return ir, first, upper
end

@testset "the range proof keeps what it knew" begin
    for c_or in (true, false), computed_stop in (false, true)
        ir, first, upper = pr_grid_ir(c_or, computed_stop)
        P = RegionIR.RangeProof(ir, UInt, first, upper, UInt(3))
        proved = RegionIR.on_grid(P, RegionIR.Fact[], RegionIR.Fact[], upper)
        @test proved
    end
end

@testset "stepped ranges" begin
    # For a positive constant step, the guard and `steprange_last` must prove
    # that each nonempty range reaches `last` exactly. Fold the sequence into
    # a number and compare with Julia for every pair of 8-bit arguments.
    seq(h, k) = 31h + Int(k) + 1
    i8_one(n::Int8, ::Int8) = (h = 0; for k in Int8(1):Int8(3):n; h = seq(h, k); end; h)
    i8_top(n::Int8, ::Int8) = (h = 0; for k in Int8(120):Int8(3):n; h = seq(h, k); end; h)
    u8_one(n::UInt8, ::UInt8) = (h = 0; for k in 0x01:0x03:n; h = seq(h, k); end; h)
    u8_var(a::UInt8, n::UInt8) = (h = 0; for k in a:0x05:n; h = seq(h, k); end; h)
    tile_i8(a::Int8, n::Int8) = (h = 0; for k in PrRange{:tile}(a, Int8(3), n); h = seq(h, k); end; h)
    tile_u8(a::UInt8, n::UInt8) = (h = 0; for k in PrRange{:tile}(a, 0x02, n); h = seq(h, k); end; h)
    # Unsigned remainder works even for a computed or negative start.
    iron_i8(a::Int8, n::Int8) = (h = 0; for k in PrRange{:iron}(a, Int8(3), n); h = seq(h, k); end; h)
    iron_neg(n::Int8, ::Int8) = (h = 0; for k in PrRange{:iron}(Int8(-5), Int8(2), n); h = seq(h, k); end; h)
    iron_down(a::Int8, n::Int8) = (h = 0; for k in PrRange{:iron}(a, Int8(-3), n); h = seq(h, k); end; h)
    # For a signed difference that may wrap, Base can call an opaque
    # `overflow_case`. The loop becomes an `scf.while` when the proof stops there.
    i8_var(a::Int8, n::Int8) = (h = 0; for k in a:Int8(3):n; h = seq(h, k); end; h)
    i8_neg(n::Int8, ::Int8) = (h = 0; for k in Int8(-3):Int8(3):n; h = seq(h, k); end; h)
    # Julia 1.14's emptiness test also checks `start != stop`.
    b14_one(n::Int8, ::Int8) = (h = 0; for k in PrRange{:base114}(Int8(1), Int8(3), n); h = seq(h, k); end; h)
    b14_u8(a::UInt8, n::UInt8) = (h = 0; for k in PrRange{:base114}(a, 0x05, n); h = seq(h, k); end; h)
    b14_var(a::Int8, n::Int8) = (h = 0; for k in PrRange{:base114}(a, Int8(3), n); h = seq(h, k); end; h)
    # Include ranges that visit `typemax`.
    @test last(Int8(1):Int8(3):Int8(127)) == typemax(Int8)
    @test last(0x00:0x05:0xff) == last(0x01:0x02:0xff) == typemax(UInt8)
    for (f, T, nfor) in ((i8_one, Int8, 1), (i8_top, Int8, 1), (u8_one, UInt8, 1),
                         (u8_var, UInt8, 1), (tile_i8, Int8, 1), (tile_u8, UInt8, 1),
                         (iron_i8, Int8, 1), (iron_neg, Int8, 1), (iron_down, Int8, 1),
                         (i8_var, Int8, 0), (i8_neg, Int8, 0), (b14_one, Int8, 1),
                         (b14_u8, UInt8, 1), (b14_var, Int8, 0))
        ir = promoted(f, Tuple{T, T})
        @test pr_count(ir) == (fors = nfor, whiles = 1 - nfor, loops = 0)
        @test all(inclusive_flags(ir))
        @test promoted_matches(f, [(a, n) for a in typemin(T):typemax(T) for n in typemin(T):typemax(T)])
    end
    # Exercise cuTile's stepped loop at the limits of `Int32`.
    i32(n::Int32) = (h = 0; for k in Int32(1):Int32(2):n; h = seq(h, k); end; h)
    ir = promoted(i32, Tuple{Int32})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    @test promoted_matches(i32, [(Int32(n),) for n in (typemin(Int32), -1, 0, 1, 2, 3, 4, 100,
                                                       typemax(Int32) - 2, typemax(Int32) - 1, typemax(Int32))])
    # Test IRON's computed start near the limits of `Int32` and `Int64`.
    iron(a::T, n::T) where {T} = (h = 0; for k in PrRange{:iron}(a, T(3), n); h = seq(h, k); end; h)
    for T in (Int32, Int64)
        ir = promoted(iron, Tuple{T, T})
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        ends = T[typemin(T), typemin(T) + 1, -5, -1, 0, 1, 2, 7, typemax(T) - 3, typemax(T) - 1, typemax(T)]
        @test promoted_matches(iron, [(a, n) for a in ends for n in ends if big(n) - big(a) <= 30])
    end
    # The difference wraps and the last increment overflows. After peeling,
    # `typemin:typemax:typemax` must still visit `typemin`, -1 and `typemax - 1`.
    iron_max(a::Int64, n::Int64) = (h = 0; for k in PrRange{:iron}(a, typemax(Int64), n); h = seq(h, k); end; h)
    inputs = [(typemin(Int64), typemax(Int64)), (typemin(Int64), typemax(Int64) - 1), (Int64(-1), typemax(Int64))]
    ir = promoted(iron_max, Tuple{Int64, Int64})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    @test promoted_matches(iron_max, inputs)
    exclusive_loops!(ir)
    @test inclusive_flags(ir) == [false, false]
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test all(args -> oc(args...) == iron_max(args...), inputs)

    # Keep these as `scf.while` and preserve wraparound and errors.
    dyn(a::Int8, s::Int8, n::Int8) = (h = 0; for k in a:s:n; h = seq(h, k); end; h)
    ir = promoted(dyn, Tuple{Int8, Int8, Int8})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    ends = Int8[-128, -127, -1, 0, 1, 2, 126, 127]
    for a in ends, s in Int8[-128, -3, -1, 0, 1, 2, 5, 127], n in ends
        @test (try oc(a, s, n) catch e; e end) == (try dyn(a, s, n) catch e; e end)
    end
    down(n::Int8) = (h = 0; for k in n:Int8(-2):Int8(1); h = seq(h, k); end; h)
    opaque(r::StepRange{Int8, Int8}) = (h = 0; for k in r; h = seq(h, k); end; h)
    # A descending range counts up to its first element.
    for (f, inputs, nfor) in ((down, [(n,) for n in ends], 1),
                              (opaque, [(a:Int8(3):n,) for a in ends for n in ends], 0))
        ir = promoted(f, Tuple{typeof(inputs[1][1])})
        @test pr_count(ir) == (fors = nfor, whiles = 1 - nfor, loops = 0)
        @test promoted_matches(f, inputs)
    end
    # A malformed endpoint or an inverted guard can make the loop wrap.
    # Compare visits until the fourth one throws.
    offgrid(a::Int8, n::Int8) = (for k in PrRange{:offgrid}(a, Int8(3), n); visit!(k); end; nothing)
    inverted(a::Int8, n::Int8) = (for k in PrRange{:inverted}(a, Int8(3), n); visit!(k); end; nothing)
    boolcast(a::UInt8, n::UInt8) = (for k in PrRange{:boolcast}(a, 0x03, n); visit!(k); end; nothing)
    offstep(a::Int8, n::Int8) = (for k in PrRange{:offstep}(a, Int8(3), n); visit!(k); end; nothing)
    for (f, a, n) in ((offgrid, Int8(1), Int8(6)), (inverted, Int8(5), Int8(1)), (boolcast, 0x00, 0x04),
                      (offstep, Int8(0), Int8(4)))
        native = visits(f, a, n)
        @test native[2] == :threw
        T = typeof(a)
        ir = promoted(f, Tuple{T, T})
        @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        @test visits(oc, a, n) == native
        @test visits(oc, T(1), T(7)) == visits(f, T(1), T(7))
    end
end

@testset "header-tested loops" begin
    # A unit step with `<` is safe for any bound.
    lt(n) = (i = 0; s = 0; while i < n; s += i; i += 1; end; s)
    lt_iv(n) = (i = 0; while i < n; i += 1; end; i)      # The final counter escapes.
    for f in (lt, lt_iv)
        ir = promoted(f, Tuple{Int})
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        @test inclusive_flags(ir) == [false]
        @test promoted_matches(f, [(n,) for n in (-1, 0, 5)])
    end
    # Require a known positive step.
    zero_step(i::UInt8, n::UInt8) = (while i < n; visit!(i); i += 0x00; end; i)
    native = visits(zero_step, 0x01, 0x05)
    ir = promoted(zero_step, Tuple{UInt8, UInt8})
    @test pr_count(ir).fors == 0
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir)), 0x01, 0x05) == native
    neg_step(n) = (i = 10; s = 0; while i < n; s += i; i += -1; end; s)
    @test pr_count(promoted(neg_step, Tuple{Int})).fors == 0
    @test promoted_matches(neg_step, [(5,)])
    dyn_step(n, k) = (i = 0; s = 0; while i < n; s += i; i += k; end; s)
    @test pr_count(promoted(dyn_step, Tuple{Int, Int})).fors == 0
    @test promoted_matches(dyn_step, [(10, 3)])
    # An `Int8` increment by two can wrap even with a strict upper bound.
    lt2(i::Int8, n::Int8) = (while i < n; visit!(i); i += Int8(2); end; i)
    native = visits(lt2, Int8(126), Int8(127))
    @test native == (Int8[126, -128, -126, -124], :threw)
    ir = promoted(lt2, Tuple{Int8, Int8})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir)), Int8(126), Int8(127)) == native
    lt2_bad(i::Int8) = (while i < Int8(127); visit!(i); i += Int8(2); end; i)
    lt2_ok(i::Int8) = (while i < Int8(126); visit!(i); i += Int8(2); end; i)
    ir = promoted(lt2_bad, Tuple{Int8})
    @test pr_count(ir).fors == 0
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir)), Int8(126)) == native
    ir = promoted(lt2_ok, Tuple{Int8})
    @test inclusive_flags(ir) == [false]
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    for a in (Int8(120), Int8(125), Int8(126), Int8(127))
        @test visits(oc, a) == visits(lt2_ok, a)
    end
    # Constant endpoints prove that `123 + 2k` reaches 127 exactly.
    lt2_const() = (i = Int8(123); while i < Int8(127); visit!(i); i += Int8(2); end; i)
    ir = promoted(lt2_const, Tuple{})
    @test inclusive_flags(ir) == [false]
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir))) == visits(lt2_const) == (Int8[123, 125], Int8(127))
    # Check promotion of a stepped range with a constant step.
    stepped(n) = (s = 0; for i in 1:2:n; s += i; end; s)
    ir = promoted(stepped, Tuple{Int})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    @test promoted_matches(stepped, [(n,) for n in (typemin(Int), -1, 0, 1, 6, 7)])
    # Try `<=` with step 3. Cover exact alignment, a missed endpoint and
    # an aligned endpoint whose final update wraps.
    le3_aligned(x) = (i = Int8(1); s = 0; while i <= Int8(10); s += i * x; i += Int8(3); end; s)
    le3_offgrid(x) = (i = Int8(1); s = 0; while i <= Int8(11); s += i * x; i += Int8(3); end; s)
    le3_wrap(x::Int8) = (i = Int8(1); while i <= Int8(127); visit!(i); i += Int8(3); end; i)
    @test inclusive_flags(promoted(le3_aligned, Tuple{Int})) == [true]
    @test promoted_matches(le3_aligned, [(2,)])
    @test pr_count(promoted(le3_offgrid, Tuple{Int})).fors == 0
    @test promoted_matches(le3_offgrid, [(2,)])
    native = visits(le3_wrap, Int8(0))
    ir = promoted(le3_wrap, Tuple{Int8})
    @test pr_count(ir).fors == 0
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir)), Int8(0)) == native
end

@testset "exclusive loops" begin
    # Model a target with a signed, exclusive upper bound and wrapping
    # increments. Expanding a signed exclusive loop uses the same header
    # test (`slt_int`) and increment (`add_int`). Fold induction values into
    # a carry so the result depends on the sequence.
    seq(h, k) = 31h + (k % Int) + 1
    shapes(ir) = [(attributes(ir, op).inclusive, type(ir, first(arguments(ir, region(ir, op, :body)))))
                  for op in pr_ops(ir, K_SCF_FOR)]
    function lowered(f, tt; plus_one = false)
        ir = promoted(f, tt)
        if plus_one         # Reproduce cuTile's old `upper + 1` conversion.
            for op in pr_ops(ir, K_SCF_FOR)
                up = operand(ir, op, :upper)
                T = type(ir, first(arguments(ir, region(ir, op, :body))))
                add = insert!(ir, before(op), K_JL_CALL, Literal(Core.Intrinsics.add_int), up,
                              Literal(one(T)); types = (T,))
                setoperand!(ir, Use(op, 2), result(ir, add))
                setattributes!(ir, op; inclusive = false)
            end
        else
            exclusive_loops!(ir)
        end
        verify(ir; profile = :single_exit)
        shape = shapes(ir)
        plus_one || @test all(((inc, T),) -> !inc && T <: Signed, shape)
        if !plus_one        # A second pass must leave the IR unchanged.
            once = sprint(show, MIME"text/plain"(), ir)
            exclusive_loops!(ir)
            @test sprint(show, MIME"text/plain"(), ir) == once
        end
        expand_loops!(ir)
        return shape, rt_lower(CC.IRCode(ir))
    end
    matches(oc, f, inputs) = all(x -> oc(x...) == f(x...), inputs)
    all2(T) = [(a, b) for a in typemin(T):typemax(T) for b in typemin(T):typemax(T)]
    all1(T) = [(b,) for b in typemin(T):typemax(T)]

    # Sweep all 8-bit endpoint pairs. Expect a wider signed counter unless
    # a constant bound makes the original signed type sufficient.
    unit(a, b) = (h = 0; for k in a:b; h = seq(h, k); end; h)
    step3(a, b) = (h = 0; for k in PrRange{:tile}(a, oftype(a, 3), b); h = seq(h, k); end; h)
    step2(a, b) = (h = 0; for k in PrRange{:tile}(a, oftype(a, 2), b); h = seq(h, k); end; h)
    from1(n) = (h = 0; for k in one(n):n; h = seq(h, k); end; h)
    from_min(n) = (h = 0; for k in typemin(n)+one(n):n; h = seq(h, k); end; h)
    to100(a) = (h = 0; for k in a:oftype(a, 100); h = seq(h, k); end; h)
    le100(a) = (h = 0; k = a; while k <= oftype(a, 100); h = seq(h, k); k += one(a); end; h)
    to_top(a) = (h = 0; for k in a:typemax(a); h = seq(h, k); end; h)
    for (f, T, args, shape) in ((unit, Int8, all2, Int16), (unit, UInt8, all2, Int16),
                                (step3, Int8, all2, Int16), (step2, UInt8, all2, Int16),
                                (from1, Int8, all1, Int8), (from_min, Int8, all1, Int8),
                                (to100, Int8, all1, Int16), (le100, Int8, all1, Int8),
                                (to_top, Int8, all1, Int16),
                                (from1, UInt8, all1, Int16))
        tt = args === all1 ? Tuple{T} : Tuple{T, T}
        s, oc = lowered(f, tt)
        @test s == [(false, shape)]
        @test matches(oc, f, args(T))
        # The simple `upper + 1` conversion fails at `typemax`. Skip the even
        # step here because that version can loop forever.
        f === step2 && continue
        s, oc = lowered(f, tt; plus_one = true)
        @test matches(oc, f, args(T)) == (f === to100 || f === le100)
    end
    # These `Int16` ranges once wrapped to `typemin` on the GPU. Also test
    # an unsigned range across 2^31 and an exclusive `UInt32` comparison.
    lt(a::UInt32) = (h = 0; i = a; while i < 0x80000002; h = seq(h, i); i += 0x00000001; end; h)
    for (f, tt, inputs, shape) in
            ((step3, Tuple{Int16, Int16}, [(Int16(32760), Int16(32766)), (Int16(32759), Int16(32765))], Int32),
             (step2, Tuple{Int16, Int16}, [(Int16(32760), Int16(32767)), (Int16(32761), Int16(32767))], Int32),
             (unit, Tuple{UInt32, UInt32}, [(0x7ffffffe, 0x80000001), (0xfffffffe, 0xffffffff)], Int64),
             (lt, Tuple{UInt32}, [(0x7ffffffe,), (0x80000002,), (0xffffffff,)], Int64))
        s, oc = lowered(f, tt)
        @test s == [(false, shape)]
        @test matches(oc, f, inputs)
    end
    # For 64-bit `1:n`, count from zero up to but excluding `n`. The same
    # shift works for `UInt(1):n` in signed coordinates. Runtime bounds can
    # require peeling, which adds an outer loop with one or two iterations.
    edges64 = [typemin(Int), typemin(Int) + 1, -1, 0, 1, 2, typemax(Int) - 2, typemax(Int)]
    s, oc = lowered(from1, Tuple{Int})
    @test s == [(false, Int)]
    @test matches(oc, from1, [(n,) for n in edges64 if n < 100])
    near_top(a) = (h = 0; for k in a:typemax(a); h = seq(h, k); end; h)
    for (f, tt, inputs) in ((unit, Tuple{Int, Int}, [(typemax(Int) - 2, typemax(Int)), (typemax(Int), typemax(Int)),
                                                     (typemin(Int), typemin(Int) + 2), (5, 4), (0, 3)]),
                            (unit, Tuple{UInt, UInt}, [(typemax(UInt) - 2, typemax(UInt)), (UInt(2)^63 - 1, UInt(2)^63 + 1)]),
                            (step3, Tuple{Int, Int}, [(typemax(Int) - 6, typemax(Int)), (typemax(Int) - 7, typemax(Int) - 1), (1, 0)]),
                            (near_top, Tuple{Int}, [(typemax(Int) - 2,), (typemax(Int),)]))
        s, oc = lowered(f, tt)
        @test s == [(false, Int), (false, Int)]
        @test matches(oc, f, inputs)
    end
    s, oc = lowered(from1, Tuple{UInt})
    @test s == [(false, Int)]
    @test matches(oc, from1, [(n,) for n in UInt[0, 1, 2, 5]])
    # Starting at `typemax(Int) - 2` gives three visits when `n == typemax(Int)`.
    from_top3(n) = (h = 0; for k in typemax(Int)-2:n; h = seq(h, k); end; h)
    s, oc = lowered(from_top3, Tuple{Int})
    @test s == [(false, Int)]
    @test matches(oc, from_top3, [(typemax(Int),), (typemax(Int) - 1,), (typemax(Int) - 3,), (0,)])
    # An exclusive unsigned loop can cross its upper bound without landing
    # on it. Check a single signed loop both with a carry and with side effects.
    lt5(a::UInt) = (h = 0; i = a; while i < UInt(5); h = seq(h, i); i += UInt(2); end; h)
    lt5_visits(a::UInt) = (i = a; while i < UInt(5); visit!(i); i += UInt(2); end; nothing)
    s, oc = lowered(lt5, Tuple{UInt})
    @test s == [(false, Int)]
    @test matches(oc, lt5, [(a,) for a in UInt[0, 1, 4, 5, 6, typemax(UInt)]])
    s, oc = lowered(lt5_visits, Tuple{UInt})
    @test s == [(false, Int)]
    @test visits(oc, UInt(0)) == visits(lt5_visits, UInt(0)) == (UInt[0, 2, 4], nothing)
    # Start the inner range at the outer induction variable.
    nested32(n::Int32, m::Int32) = (h = 0; for i in Int32(1):n, j in i:m; h = seq(h, j); end; h)
    nested64(n::Int, m::Int) = (h = 0; for i in 1:n, j in i:m; h = seq(h, j); end; h)
    s, oc = lowered(nested32, Tuple{Int32, Int32})
    @test issetequal(s, [(false, Int32), (false, Int64)])
    @test matches(oc, nested32, [(Int32(n), m) for n in (0, 1, 3) for m in (Int32(-1), Int32(2), typemax(Int32))])
    s, oc = lowered(nested64, Tuple{Int, Int})
    @test s == [(false, Int), (false, Int), (false, Int)]      # Only the inner loop needs peeling.
    @test matches(oc, nested64, [(n, m) for n in (0, 1, 3) for m in (-1, 2, 4)])
    # The unsigned inner range starts at the value recovered from the
    # outer loop's signed counter.
    nested64u(n::UInt, m::UInt) = (h = 0; for i in UInt(1):n, j in i:m; h = seq(h, j); end; h)
    s, oc = lowered(nested64u, Tuple{UInt, UInt})
    @test s == [(false, Int), (false, Int), (false, Int)]
    @test matches(oc, nested64u, [(UInt(n), m) for n in (0, 1, 3) for m in UInt[0, 2, 4]])

    # Build `scf.for lo, hi, st` with literals or arguments (`:arg`). Compare
    # its trip count and folded sequence against a `BigInt` reference.
    function counted(T, lo, hi, st; inclusive)
        bounds = (lo, hi, st)
        nargs = count(==(:arg), bounds)
        ir = IR(Any[Any; fill(T, nargs)])
        argv = Iterators.Stateful(arguments(ir, ROOT)[2:end])
        b = Builder(ir)
        fo = add!(b, K_SCF_FOR, (x === :arg ? popfirst!(argv) : Literal(T(x)) for x in bounds)...,
                  Literal(0), Literal(zero(T)); types = (Int, T), regions = 1,
                  region_args = ((T, Int, T),), attributes = (; inclusive))
        iv, n, h = arguments(ir, region(ir, fo, :body))
        bb = Builder(ir, region(ir, fo, :body))
        I = Core.Intrinsics
        h3 = value!(bb, K_JL_CALL, Literal(I.mul_int), h, Literal(T(3)); type = T)
        yield!(bb, value!(bb, K_JL_CALL, Literal(I.add_int), n, Literal(1); type = Int),
               value!(bb, K_JL_CALL, Literal(I.add_int), h3, iv; type = T))
        return!(b, value!(b, K_JL_CALL, Literal(tuple), results(ir, fo)...; type = Tuple{Int, T}))
        ir.ext = fresh_info(Any[Tuple{}; fill(T, nargs)])
        return ir
    end
    function reference(T, lo, hi, st; inclusive)
        n, h, i = 0, zero(T), big(lo)
        while inclusive ? i <= hi : i < hi
            n += 1; h = h * T(3) + T(i); i += st
        end
        return (n, h)
    end
    function run_counted(T, lo, hi, st; inclusive, args = ())
        ir = counted(T, lo, hi, st; inclusive)
        exclusive_loops!(ir)
        verify(ir; profile = :single_exit)
        shape = shapes(ir)
        expand_loops!(ir)
        return shape, rt_lower(CC.IRCode(ir))(args...)
    end
    # Use `u + 1` if `u + step` fits. Otherwise widen the counter.
    @test run_counted(Int8, 121, 124, 3; inclusive = true) ==
          ([(false, Int8)], reference(Int8, 121, 124, 3; inclusive = true))
    @test run_counted(Int8, 123, 126, 3; inclusive = true) ==
          ([(false, Int16)], reference(Int8, 123, 126, 3; inclusive = true))
    # Widen a runtime step whose high bit is set.
    @test run_counted(UInt32, 1, 0x80000001, :arg; inclusive = true, args = (0x80000000,)) ==
          ([(false, Int64)], reference(UInt32, 1, 0x80000001, 0x80000000; inclusive = true))
    # Test runtime `UInt64` steps on either side of the signed maximum.
    # Only inclusive loops need a second loop to handle the endpoint.
    H, M = UInt64(2)^63, typemax(UInt64)
    for (lo, hi, st) in ((H - 5, H + 4, UInt64(3)), (M - 6, M, UInt64(3)), (UInt64(1), H + 2, H + 1),
                         (UInt64(5), UInt64(4), H + 1), (UInt64(0), M, M))
        for inclusive in (true, false)
            @test run_counted(UInt64, lo, hi, :arg; inclusive, args = (st,)) ==
                  (fill((false, Int), inclusive ? 2 : 1), reference(UInt64, lo, hi, st; inclusive))
        end
    end
    # Even with a step larger than the signed maximum, `upper + step` fits
    # here. One signed loop covers both the empty and singleton ranges.
    for lo in (UInt64(1), UInt64(2))
        @test run_counted(UInt64, :arg, 1, H; inclusive = true, args = (lo,)) ==
              ([(false, Int)], reference(UInt64, lo, UInt64(1), H; inclusive = true))
    end
    # Check an exclusive unsigned range that skips its endpoint and two empty ranges.
    for (lo, hi) in ((0, 5), (5, 5), (6, 5))
        @test run_counted(UInt64, lo, hi, 2; inclusive = false) ==
              ([(false, Int)], reference(UInt64, lo, hi, 2; inclusive = false))
    end

    # The inner loop starts at a known constant supplied by the outer loop.
    # Both counters shift down by one, invalidating the outer counter's old fact.
    M = typemax(Int)
    ir = IR(Any[Any, Int])
    b = Builder(ir)
    for_op(b, lo, hi, init) = add!(b, K_SCF_FOR, lo, hi, Literal(1), init; types = (Int,),
                                   regions = 1, region_args = ((Int, Int),),
                                   attributes = (; inclusive = true))
    outer = for_op(b, Literal(M), Literal(M), Literal(0))
    oi, oh = arguments(ir, region(ir, outer, :body))
    ob = Builder(ir, region(ir, outer, :body))
    inner = for_op(ob, oi, arguments(ir, ROOT)[2], oh)
    _, ih = arguments(ir, region(ir, inner, :body))
    ib = Builder(ir, region(ir, inner, :body))
    yield!(ib, value!(ib, K_JL_CALL, Literal(Core.Intrinsics.add_int), ih, Literal(1); type = Int))
    yield!(ob, only(results(ir, inner)))
    return!(b, only(results(ir, outer)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    RegionIR.julia_info(ir).lattice[oi] = Core.Const(M)
    exclusive_loops!(ir)
    verify(ir; profile = :single_exit)
    @test shapes(ir) == [(false, Int), (false, Int)]
    @test [operand(ir, op, :lower) for op in pr_ops(ir, K_SCF_FOR)] == [Literal(M - 1), Literal(M - 1)]
    @test RegionIR.lattice(ir, oi) === Int
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test (oc(M), oc(M - 1)) == (1, 0)

    # The last iteration consumes an earlier `1.5` and returns an `Int`.
    # The peeled inner loop must also carry `1.5` into the second pass,
    # so its result type must include `Float64`.
    M = typemax(Int)
    ir = IR(Any[Any, Int])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, arguments(ir, ROOT)[2], Literal(M), Literal(2), Literal(0.5);
              types = (Int,), regions = 1, region_args = ((Int, Union{Float64, Int}),),
              attributes = (; inclusive = true))
    iv, c = arguments(ir, region(ir, fo, :body))
    bb = Builder(ir, region(ir, fo, :body))
    jc(f, args...; type) = value!(bb, K_JL_CALL, Literal(f), args...; type)
    seen = jc(Core.ifelse, jc(===, c, Literal(1.5); type = Bool), Literal(7), Literal(8); type = Int)
    yield!(bb, jc(Core.ifelse, jc(===, iv, Literal(M); type = Bool), seen, Literal(1.5);
                  type = Union{Float64, Int}))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    exclusive_loops!(ir)
    verify(ir; profile = :single_exit)
    outer, inner = pr_ops(ir, K_SCF_FOR)
    @test type(ir, only(results(ir, outer))) === Int &&
          type(ir, only(results(ir, inner))) === Union{Float64, Int}
    expand_loops!(ir)
    @test rt_lower(CC.IRCode(ir))(M - 2) == 7
    # Now the carry is an `Int` and only the last iteration yields a `Float64`.
    ir = IR(Any[Any, Int])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, arguments(ir, ROOT)[2], Literal(M), Literal(2), Literal(0);
              types = (Float64,), regions = 1, region_args = ((Int, Int),),
              attributes = (; inclusive = true))
    iv, c = arguments(ir, region(ir, fo, :body))
    bb = Builder(ir, region(ir, fo, :body))
    at_top = jc(===, iv, Literal(M); type = Bool)
    yield!(bb, jc(Core.ifelse, at_top, jc(Core.ifelse, jc(===, c, Literal(1); type = Bool),
                                        Literal(1.5), Literal(2.5); type = Float64),
                  Literal(1); type = Union{Float64, Int}))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    exclusive_loops!(ir)
    verify(ir; profile = :single_exit)
    outer, inner = pr_ops(ir, K_SCF_FOR)
    @test type(ir, only(results(ir, outer))) === Float64 &&
          type(ir, only(results(ir, inner))) === Union{Float64, Int}
    # Both exclusive loops return their carries.
    @test all(op -> type(ir, arguments(ir, region(ir, op, :body))[2]) === Union{Float64, Int},
              (outer, inner))
    expand_loops!(ir)
    @test rt_lower(CC.IRCode(ir))(M - 2) == 1.5

    # `bound_read_ir` in test/scf.jl changes the bound's global inside the
    # body. Both widening and peeling must read it just once on entry.
    for T in (Int, Int32)
        ir = bound_read_ir(T)
        exclusive_loops!(ir)
        verify(ir; profile = :single_exit)
        @test shapes(ir) == (T === Int ? [(false, Int), (false, Int)] : [(false, Int64)])
        expand_loops!(ir)
        @test rt_lower(CC.IRCode(ir))(one(T)) == 2
        @test excl_upper == one(T)
    end
    # The singleton loop starts with a constant carry but yields a different
    # value. Converting to an exclusive bound makes that yield a possible
    # carry, so discard the old constant.
    ir = IR(Any[Any])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(1), Literal(2), Literal(1); types = (Float64,),
              regions = 1, region_args = ((Int, Int),), attributes = (; inclusive = true))
    _, c = arguments(ir, region(ir, fo, :body))
    yield!(Builder(ir, region(ir, fo, :body)), Literal(1.5))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}])
    RegionIR.julia_info(ir).lattice[c] = Core.Const(1)
    exclusive_loops!(ir)
    verify(ir; profile = :single_exit)
    @test shapes(ir) == [(false, Int)]
    @test RegionIR.lattice(ir, c) === type(ir, c) === Union{Float64, Int}
    expand_loops!(ir)
    @test rt_lower(CC.IRCode(ir))() == 1.5
    # The constant can change even when the type stays the same.
    ir = IR(Any[Any])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(1), Literal(2), Literal(1); types = (Int,),
              regions = 1, region_args = ((Int, Int),), attributes = (; inclusive = true))
    _, c = arguments(ir, region(ir, fo, :body))
    yield!(Builder(ir, region(ir, fo, :body)), Literal(2))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}])
    RegionIR.julia_info(ir).lattice[c] = Core.Const(1)
    exclusive_loops!(ir)
    @test RegionIR.lattice(ir, c) === type(ir, c) === Int
    expand_loops!(ir)
    @test rt_lower(CC.IRCode(ir))() == 2
    # The exclusive loop also tests the counter after its last iteration.
    # A constant valid inside the body can be wrong at that final test.
    ir = IR(Any[Any])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(1), Literal(2), Literal(0); types = (Int,),
              regions = 1, region_args = ((Int, Int),), attributes = (; inclusive = true))
    iv, c = arguments(ir, region(ir, fo, :body))
    bb = Builder(ir, region(ir, fo, :body))
    yield!(bb, value!(bb, K_JL_CALL, Literal(Core.Intrinsics.add_int), c, iv; type = Int))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}])
    RegionIR.julia_info(ir).lattice[iv] = Core.Const(1)
    exclusive_loops!(ir)
    @test shapes(ir) == [(false, Int)]
    expand_loops!(ir)
    @test RegionIR.lattice(ir, iv) === Int       # Export uses this value for the header phi.
    @test rt_lower(CC.IRCode(ir))() == 1
    # An empty loop returns its initial carries. Check that running the
    # conversion twice is harmless even when one carry yields another.
    ir = IR(Any[Any, Int])
    b = Builder(ir)
    L = arguments(ir, ROOT)[2]
    le = value!(b, K_JL_CALL, Literal(Core.Intrinsics.sle_int), L, Literal(1); type = Bool)
    x0 = value!(b, K_JL_CALL, Literal(Core.ifelse), le, Literal(1), Literal(2); type = Int)
    fo = add!(b, K_SCF_FOR, L, Literal(1), Literal(2), x0, Literal(1); types = (Int, Int),
              regions = 1, region_args = ((Int, Int, Int),), attributes = (; inclusive = true))
    _, c, d = arguments(ir, region(ir, fo, :body))
    yield!(Builder(ir, region(ir, fo, :body)), c, Literal(2))
    return!(b, value!(b, K_JL_CALL, Literal(tuple), results(ir, fo)...; type = Tuple{Int, Int}))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    RegionIR.julia_info(ir).lattice[c] = Core.Const(1)
    RegionIR.julia_info(ir).lattice[d] = Core.Const(1)
    exclusive_loops!(ir)
    @test RegionIR.lattice(ir, c) === RegionIR.lattice(ir, d) === Int
    once = sprint(show, MIME"text/plain"(), ir)
    exclusive_loops!(ir)
    @test sprint(show, MIME"text/plain"(), ir) == once
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test oc(1) == (1, 2) && oc(2) == (2, 1)

    # The second pass must use the upper bound saved on entry, even though
    # the first pass changed the global.
    ir = bound_read_ir(Int, typemax(Int); visit = peel_visit!)
    exclusive_loops!(ir)
    @test shapes(ir) == [(false, Int), (false, Int)]
    expand_loops!(ir)
    empty!(PEELED)
    @test rt_lower(CC.IRCode(ir))(typemax(Int) - 1) == 2
    @test excl_upper == 1 && PEELED == [typemax(Int) - 1, typemax(Int)]
end


@testset "the endpoint peel" begin
    # `exclusive_loops!` uses peeling for counters of at least 64 bits when
    # simpler conversions fail. Peeling itself works at any width. Test all
    # signed and unsigned 8-bit endpoint pairs with literal and runtime steps,
    # including steps above the signed maximum. Then test the limits of each width.
    BAD_INCREMENTS[] = 0
    for T in (Int8, UInt8), inclusive in (true, false)
        steps = T <: Signed ? T[1, 2, 3, 7, typemax(T)] : T[1, 2, 3, 7, 0x7f, 0x80, 0x81, 0xff]
        pairs = [(a, b) for a in typemin(T):typemax(T) for b in typemin(T):typemax(T)]
        for s in steps
            @test peel_matches(peel_ir(T, s; inclusive), T, s, pairs; inclusive, runtime_step = false) == 0
        end
        oc = peel_ir(T, :arg; inclusive)
        @test all(s -> peel_matches(oc, T, s, pairs; inclusive, runtime_step = true) == 0, steps)
    end
    for T in (Int16, UInt16, Int32, UInt32, Int64, UInt64, Int128, UInt128), inclusive in (true, false)
        steps = T[1, 2, 3, 7, typemax(signed(T)), (T <: Signed ? () : (typemax(signed(T)) % T + one(T), typemax(T)))...]
        ends = T[]
        for d in 0:10
            push!(ends, typemin(T) + T(d), typemax(T) - T(d), T(d))
            T <: Signed && push!(ends, -T(d))
        end
        T <: Unsigned && append!(ends, (typemax(signed(T)) % T - T(3)) .+ T.(0:6))
        pairs = [(a, b) for a in ends for b in ends]
        oc = peel_ir(T, :arg; inclusive)
        for s in steps
            @test peel_matches(peel_ir(T, s; inclusive), T, s, pairs; inclusive, runtime_step = false) == 0
            @test peel_matches(oc, T, s, pairs; inclusive, runtime_step = true) == 0
        end
    end
    @test BAD_INCREMENTS[] == 0
end

# Give the test and increment separate source lines.
function loc_lt(n)
    i = 0
    s = 0
    while i < n
        s += i
        i += 1
    end
    return s
end
function loc_nested(n)
    s = 0
    for i in 1:n
        for j in 1:i
            s += j
        end
    end
    return s
end

@testset "source locations of the test and the increment" begin
    # Promotion assigns the test location to the loop and the increment
    # location to its yield. Expansion must restore both locations.
    for (f, cmp, nfor) in ((loc_lt, Core.Intrinsics.slt_int, 1), (loc_nested, Core.:(===), 2))
        code, _ = only(Base.code_ircode(f, Tuple{Int}))
        lines(ir, op) = RegionIR.source_location(ir, op)
        calls(ir, g) = [op for op in pr_ops(ir, K_JL_CALL) if callee_is(ir, op, g)]
        plain = structurize(code; profile = :single_exit, promote = false)
        tests = Set(lines(plain, op) for op in calls(plain, cmp))
        incs = Set(lines(plain, op) for op in calls(plain, Core.Intrinsics.add_int))
        ir = structurize(code; profile = :single_exit)
        fos = pr_ops(ir, K_SCF_FOR)
        @test length(fos) == nfor
        for fo in fos
            y = terminator(ir, only(regions(ir, fo)))
            @test lines(ir, fo) in tests
            @test lines(ir, y) in incs
            @test lines(ir, fo) != lines(ir, y)
        end
        anchors = Dict(lines(ir, fo) => lines(ir, terminator(ir, only(regions(ir, fo))))
                       for fo in fos)
        last_op = length(ir.op_kind)
        expand_loops!(ir)
        made = [op for op in pr_ops(ir, K_JL_CALL) if op.id > last_op]
        compares = [op for op in made if !callee_is(ir, op, Core.Intrinsics.add_int)]
        increments = [op for op in made if callee_is(ir, op, Core.Intrinsics.add_int)]
        @test length(increments) == nfor
        @test all(op -> lines(ir, op) in keys(anchors), compares)
        @test all(op -> lines(ir, op) in values(anchors), increments)
        # Check the same locations in the exported line table.
        back = CC.IRCode(ir)
        @test length(back.stmts) > 0
    end
end

@testset "a header-tested comparison of the wrong signedness" begin
    # A signed counted loop would change the meaning of `ult_int(i, n)`
    # on `Int` arguments.
    function lt_ir(cmp::Symbol)
        current_worlds(entry_preds!(build_ir([
            (stmts = [(GotoNode(2), Any)], succs = [2]),
            (stmts = [(PhiNode(Int32[1, 3], Any[0, SSAValue(5)]), Int),
                      (Expr(:call, GlobalRef(Base, cmp), SSAValue(2), Argument(2)), Bool),
                      (GotoIfNot(SSAValue(3), 4), Any)], succs = [3, 4]),
            (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                      (GotoNode(2), Any)], succs = [2]),
            (stmts = [(ReturnNode(SSAValue(2)), Any)], succs = Int[]),
        ], Any[Tuple{}, Int])))
    end
    ir = structurize(lt_ir(:slt_int); profile = :single_exit)
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    @test run_promoted(ir, 5) == 5
    ir = structurize(lt_ir(:ult_int); profile = :single_exit)
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test oc(0) == 0 && oc(5) == 5
end

@testset "an inferred constant bound" begin
    # A `Core.Const` proves `upper < typemax(Int32)` for this `<=` loop.
    function const_upper(n::Int32)
        i = Int32(0)
        acc = Int32(0)
        upper = n + Int32(0)
        while i <= upper
            acc += i
            i += Int32(1)
        end
        return acc
    end
    code, _ = only(Base.code_ircode(const_upper, (Int32,)))
    @test pr_count(structurize(code; profile = :single_exit)).fors == 0
    code.stmts.type[1] = Core.Const(Int32(10))
    ir = structurize(code; profile = :single_exit)
    @test inclusive_flags(ir) == [true]
    @test run_promoted(ir, Int32(10)) == sum(Int32(0):Int32(10))
end

@testset "a while whose payload is not its arguments" begin
    # The header computes an extra result. Passing it alongside the arguments
    # gives the after region and the results a distinct signature.
    function header_value(n)
        i = 0
        while true
            x = i * i
            x < n || return x
            i += 1
        end
    end
    ir = promoted(header_value, Tuple{Int})
    wh = only(pr_ops(ir, K_SCF_WHILE))
    before, after = regions(ir, wh)
    @test length(arguments(ir, after)) == length(arguments(ir, before)) + 1
    @test length(results(ir, wh)) == length(arguments(ir, after))
    @test promoted_matches(header_value, [(n,) for n in (0, 1, 10, 50)])
end

@testset "a nested continue" begin
    # A nested `continue` skips the addition. An `scf.for` body must yield,
    # so encode the choice in an `if` and yield its result once. Check the
    # expanded loop by running it.
    function canonical(inclusive)
        ir = IR([Any, Int])
        n = arguments(ir, ROOT)[2]
        b = Builder(ir)
        fo = add!(b, K_SCF_FOR, Literal(1), n, Literal(1), Literal(0); types = (Int,),
                  regions = 1, region_args = ((Int, Int),), attributes = (; inclusive))
        body = only(regions(ir, fo))
        i, s = arguments(ir, body)
        bb = Builder(ir, body)
        c = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, Literal(3); type = Bool)
        iff = add!(bb, K_IF, c; types = (Int,), regions = 2)
        yield!(Builder(ir, regions(ir, iff)[1]), s)                 # skip the add
        eb = Builder(ir, regions(ir, iff)[2])
        yield!(eb, value!(eb, K_JL_CALL, Literal(Core.Intrinsics.add_int), s, i; type = Int))
        yield!(bb, only(results(ir, iff)))
        return!(b, only(results(ir, fo)))
        ir.ext = fresh_info(Any[Tuple{}, Int])
        return ir
    end
    ref(n, inclusive) = (s = 0; for i in (inclusive ? (1:n) : (1:n-1)); i < 3 || (s += i); end; s)
    for inclusive in (true, false)
        ir = canonical(inclusive)
        @test isempty(verify(ir; throw = false))
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        for n in -1:6
            @test oc(n) == ref(n, inclusive)
        end
    end
    # An explicit `continue` cannot exit the body of an `scf.for`.
    ir = canonical(true)
    fo = only(pr_ops(ir, K_SCF_FOR))
    iff = only(pr_ops(ir, K_IF))
    then_r = regions(ir, iff)[1]
    y = terminator(ir, then_r)
    RegionIR.unlink!(ir, y)
    RegionIR.kill!(ir, y)
    body = only(regions(ir, fo))
    add!(Builder(ir, then_r), K_CONTINUE;
         edges = ((entry(body), Any[arguments(ir, body)...]),))
    @test !isempty(verify(ir; throw = false))

    # Keep the equivalent `core.loop` with two explicit continues.
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = add!(b, K_LOOP, Literal(1), Literal(0); types = (Int,), regions = 1,
              region_args = ((Int, Int),))
    body = only(regions(ir, lp))
    i, s = arguments(ir, body)
    bb = Builder(ir, body)
    c = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), n, i; type = Bool)
    test = add!(bb, K_IF, c; regions = 2)
    add!(Builder(ir, regions(ir, test)[1]), K_BREAK; edges = ((completion(lp), Any[s]),))
    yield!(Builder(ir, regions(ir, test)[2]))
    i1 = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.add_int), i, Literal(1); type = Int)
    c3 = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, Literal(3); type = Bool)
    skip = add!(bb, K_IF, c3; regions = 2)
    add!(Builder(ir, regions(ir, skip)[1]), K_CONTINUE; edges = ((entry(body), Any[i1, s]),))
    yield!(Builder(ir, regions(ir, skip)[2]))
    s1 = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.add_int), s, i; type = Int)
    add!(bb, K_CONTINUE; edges = ((entry(body), Any[i1, s1]),))
    return!(b, only(results(ir, lp)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    @test isempty(verify(ir; throw = false))
    @test promote_loops!(ir) == (whiles = 0, fors = 0)
    oc = rt_lower(CC.IRCode(ir))
    for n in -1:6
        @test oc(n) == ref(n, true)
    end
end

@testset "a loop left by a return stays a loop" begin
    # A hand-built loop can return from an inner `if` even though the
    # single-exit lift avoids that shape. Neither SCF loop permits this exit.
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = add!(b, K_LOOP, Literal(0); types = (Int,), regions = 1, region_args = ((Int,),))
    body = only(regions(ir, lp))
    i, = arguments(ir, body)
    bb = Builder(ir, body)
    big = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), Literal(5), i; type = Bool)
    early = add!(bb, K_IF, big; regions = 2)
    return!(Builder(ir, regions(ir, early)[1]), Literal(-1))
    yield!(Builder(ir, regions(ir, early)[2]))
    c = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, n; type = Bool)
    test = add!(bb, K_IF, c; regions = 2)
    sb = Builder(ir, regions(ir, test)[1])
    i1 = value!(sb, K_JL_CALL, Literal(Core.Intrinsics.add_int), i, Literal(1); type = Int)
    add!(sb, K_CONTINUE; edges = ((entry(body), Any[i1]),))
    add!(Builder(ir, regions(ir, test)[2]), K_BREAK; edges = ((completion(lp), Any[i]),))
    add!(bb, K_UNREACHABLE)
    return!(b, only(results(ir, lp)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    @test isempty(verify(ir; throw = false))
    @test promote_loops!(ir) == (whiles = 0, fors = 0)
    @test isempty(verify(ir; throw = false))
    oc = rt_lower(CC.IRCode(ir))
    @test oc(3) == 3 && oc(10) == -1
end

# Compare outcomes, including what a call throws.
pr_outcome(f, args...) = try (:ok, f(args...)) catch e; (:threw, typeof(e), sprint(showerror, e)) end

# Compare every input with Julia, after verifying the promoted IR and again
# after lowering it to exclusive bounds.
function promoted_agrees(f, inputs; counts = nothing)
    ok = true
    for exclusive in (false, true)
        ir = promoted(f, Tuple{map(typeof, first(inputs))...})
        counts === nothing || exclusive || (ok &= pr_count(ir) == counts)
        exclusive && exclusive_loops!(ir)
        verify(ir; profile = :single_exit)
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        ok &= all(args -> isequal(pr_outcome(oc, args...), pr_outcome(f, args...)), inputs)
    end
    return ok
end

@noinline pr_note(x) = x

@testset "loops tested at the bottom" begin
    step_ends = [typemin(Int), typemin(Int) + 1, -7, -1, 0, 1, 2, 7, typemax(Int) - 1, typemax(Int)]
    # A step known at run time, including zero (Julia throws when it builds
    # the range, before the loop) and negative steps.
    dyn(a, s, b) = (h = 0; for k in a:s:b; h = 31h + k; end; h)
    small = -4:4
    @test promoted_agrees(dyn, [(a, s, b) for a in small for s in small for b in small];
                          counts = (fors = 0, whiles = 1, loops = 0))
    # Keep at most 30 elements. A wrapping difference makes Base call a helper.
    @test promoted_agrees(dyn, [(a, s, b) for a in step_ends for s in (typemin(Int), -3, 3, typemax(Int))
                                for b in step_ends if length(big(a):big(s):big(b)) <= 30])
    ir = promoted(dyn, Tuple{Int, Int, Int})
    expand_loops!(ir)
    @test pr_outcome(rt_lower(CC.IRCode(ir)), 1, 0, 3)[2] == ArgumentError

    # A `break`, a `return` with a value, a `return` from an `if` with code
    # after it, and `&&` or `||` in the condition of a `while`.
    brk(v::Vector{Int}) = (s = 0; for x in v; x < 0 && break; s += x; end; s)
    ret(v::Vector{Int}, y) = (for (i, x) in enumerate(v); x == y && return i; end; 0)
    function ret_if(v::Vector{Int}, n)
        s = 0
        for i in 1:n
            if v[i] > 5
                s += 100
                return s
            end
            s += v[i]
        end
        return -s
    end
    wand(v::Vector{Int}, n) = (i = 0; while i < n && v[i+1] != 7; i += 1; end; i)
    wor(v::Vector{Int}, n) = (i = 0; while i < n && (v[i+1] == 1 || v[i+1] == 2); i += 1; end; i)
    vs = [Int[], [1, 2, 3], [1, -2, 3], [7, 1], [1, 2, 9, 7], [-1]]
    for (f, inputs) in ((brk, [(v,) for v in vs]),
                        (ret, [(v, y) for v in vs for y in (-1, 3, 7)]),
                        (ret_if, [(v, n) for v in vs for n in 0:3]),
                        (wand, [(v, n) for v in vs for n in 0:4]),
                        (wor, [(v, n) for v in vs for n in 0:4]))
        ir = promoted(f, Tuple{map(typeof, first(inputs))...})
        @test pr_count(ir).loops == 0
        @test promoted_agrees(f, inputs)
    end

    # A test that breaks on true. The condition negates it.
    brk_first(n) = (i = 0; while true; i += 1; i > n && break; end; i)
    ir = promoted(brk_first, Tuple{Int})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    @test promoted_agrees(brk_first, [(n,) for n in (-3, 0, 1, 5)])
    # The lift puts the code after `c && break` in the continue arm. It
    # becomes the after region, which receives the values it reads from the
    # before region through the payload.
    w1(n) = (i = 0; s = 0; p = 1; while true; i += 1; s += i; i >= n && break; p *= 2; end; (s, p))
    ir = promoted(w1, Tuple{Int})
    wh = only(pr_ops(ir, K_SCF_WHILE))
    after_r = regions(ir, wh)[2]
    @test any(op -> callee_is(ir, op, Base.mul_int), ops(ir, after_r))
    @test promoted_agrees(w1, [(n,) for n in -1:6])

    # A `break` below an `if` that is not the last operation of the body
    # stays a `core.loop`: `while a || b`, or `c && break` inside an `if`.
    w28(n) = (i = 0; while i < n || pr_note(i) < 3; i += 1; end; i)
    w28b(n) = (i = 0; while true; i += 1; if i > n; pr_note(i) > 5 && break; end; end; i)
    for f in (w28, w28b)
        @test promoted_agrees(f, [(n,) for n in -1:8]; counts = (fors = 0, whiles = 0, loops = 1))
    end

    # Nested loops, and a loop whose results are used after it. An outer
    # range around an inner `scf.while` stays an `scf.while` too.
    nest(n, m) = (s = 0; for i in n:-2:1; for j in i:m:20; j > 10 && break; s = 31s + i * j; end; end; s)
    nest_for(n, m) = (s = 0; for i in n:-2:1; for j in 1:m; s = 31s + i * j; end; end; s)
    for (f, nfor) in ((nest, 0), (nest_for, 2))
        @test promoted_agrees(f, [(n, m) for n in -1:7 for m in (-2, 1, 3)];
                              counts = (fors = nfor, whiles = 2 - nfor, loops = 0))
    end
    function after(v::Vector{Int})
        i = 0
        s = 0
        while true
            i += 1
            i > length(v) && break
            s += v[i]
            s > 10 && break
        end
        return (i, s)
    end
    @test promoted_agrees(after, [(v,) for v in vs])

    # A loop that never completes.
    forever(n) = (i = 0; while true; visit!(i); i += n; end)
    ir = promoted(forever, Tuple{Int})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    wh = only(pr_ops(ir, K_SCF_WHILE))
    @test operand(ir, terminator(ir, regions(ir, wh)[1]), :cond) == Literal(true)
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir)), 2) == visits(forever, 2)
end

# A hand-built `core.loop` whose final test has operations in its continue
# arm, which reads the counter or the binding `pr_late`, and with `leave_ops`
# in its break arm too, which divides by the counter and can throw. With
# `global_in_break`, the `break` passes `pr_late`.
function pr_arms_ir(; stay_first::Bool, global_in_stay::Bool, leave_ops::Bool = true,
                    global_in_break::Bool = false)
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = add!(b, K_LOOP, Literal(-2), Literal(0); types = (Int, Int), regions = 1,
              region_args = ((Int, Int),))
    body = only(regions(ir, lp))
    i, s = arguments(ir, body)
    bb = Builder(ir, body)
    I = Core.Intrinsics
    call(b, f, xs...; T = Int) = value!(b, K_JL_CALL, Literal(f), xs...; type = T)
    add!(bb, K_JL_CALL, Literal(visit!), i; types = (Nothing,))
    i1 = call(bb, I.add_int, i, Literal(1))
    c = call(bb, stay_first ? I.slt_int : I.sle_int, stay_first ? i1 : n, stay_first ? n : i1; T = Bool)
    test = add!(bb, K_IF, c; regions = 2)
    stay, leave = regions(ir, test)[stay_first ? 1 : 2], regions(ir, test)[stay_first ? 2 : 1]
    sb = Builder(ir, stay)
    s1 = call(sb, I.add_int, s, global_in_stay ? GlobalRef(@__MODULE__, :pr_late) : i)
    add!(sb, K_CONTINUE; edges = ((entry(body), Any[i1, s1]),))
    lb = Builder(ir, leave)
    q = leave_ops ? call(lb, Base.checked_sdiv_int, Literal(100), i) : i
    add!(lb, K_BREAK; edges = ((completion(lp), Any[q, global_in_break ? GlobalRef(@__MODULE__, :pr_late) : s]),))
    add!(bb, K_UNREACHABLE)
    r = add!(b, K_JL_CALL, Literal(Core.tuple), results(ir, lp)...; types = (Tuple{Int, Int},))
    return!(b, only(results(ir, r)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    verify(ir; profile = :single_exit)
    return ir
end

@testset "operations in the arms of the final test" begin
    for stay_first in (true, false), global_in_stay in (false, true), leave_ops in (true, false),
        global_in_break in (false, true)
        # Julia 1.14 takes no binding of `Main` as an operand. There a read of
        # `pr_late` is a `julia.value`, an operation in its arm as `leave_ops` is.
        (global_in_stay || global_in_break) &&
            !RegionIR.value_binding(GlobalRef(@__MODULE__, :pr_late), nothing) && continue
        kw = (; stay_first, global_in_stay, leave_ops, global_in_break)
        ref = rt_lower(CC.IRCode(pr_arms_ir(; kw...)))
        ir = pr_arms_ir(; kw...)
        # Without a range of worlds, Julia 1.12 and later treat `pr_late` as a
        # read where it is used. Julia 1.11 checks bindings in the current
        # world, where `pr_late` is a constant.
        worlds = ir.ext.valid_worlds
        global_in_break && (ir.ext.valid_worlds = nothing)
        # Operations in the break arm, or a `break` that reads a binding,
        # would run on both paths in the condition: the loop stays.
        stays = leave_ops || global_in_break && VERSION >= v"1.12-"
        @test promote_loops!(ir) == (whiles = stays ? 0 : 1, fors = 0)
        ir.ext.valid_worlds = worlds
        verify(ir; profile = :single_exit)
        @test length(pr_ops(ir, K_LOOP)) == (stays ? 1 : 0)
        if !stays
            wh = only(pr_ops(ir, K_SCF_WHILE))
            @test !isempty(ops(ir, regions(ir, wh)[2]))
        end
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        # `n = 1` divides by zero when the loop ends at 0.
        for n in (-2, 0, 1, 2)
            @test visits(oc, n) == visits(ref, n)
        end
    end
end

@testset "descending ranges" begin
    seq(h, k) = 31h + (k % Int) + 1
    # Constant endpoints.
    f(a::Ptr{Int32}) = (s = Int32(0); for i in 10:-1:1; s += unsafe_load(a, i); end; s)
    ir = promoted(f, Tuple{Ptr{Int32}})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    fo = only(pr_ops(ir, K_SCF_FOR))
    @test operands(ir, fo)[1:3] == [Literal(1), Literal(10), Literal(1)]
    v = Int32.(1:10) .^ 2
    @test GC.@preserve v run_promoted(promoted(f, Tuple{Ptr{Int32}}), pointer(v)) == f(pointer(v))

    i8(n::Int8, ::Int8) = (h = 0; for k in n:Int8(-1):Int8(1); h = seq(h, k); end; h)
    i8_3(n::Int8, ::Int8) = (h = 0; for k in n:Int8(-3):Int8(10); h = seq(h, k); end; h)
    i8_zero(n::Int8, ::Int8) = (h = 0; for k in n:Int8(-2):Int8(0); h = seq(h, k); end; h)
    i8_max(n::Int8, ::Int8) = (h = 0; for k in typemax(Int8):Int8(-1):n; h = seq(h, k); end; h)
    u8(a::UInt8, n::UInt8) = (h = 0; for k in a:-1:n; h = seq(h, k); end; h)
    iron_down(a::Int8, n::Int8) = (h = 0; for k in PrRange{:iron}(a, Int8(-3), n); h = seq(h, k); end; h)
    # Base calls an opaque helper when `first - stop` may wrap, as it may for
    # a negative constant stop. Those ranges stay `scf.while`, as do the
    # ascending ones with a negative constant start.
    i8_var(a::Int8, n::Int8) = (h = 0; for k in a:Int8(-3):n; h = seq(h, k); end; h)
    i8_max3(n::Int8, ::Int8) = (h = 0; for k in typemax(Int8):Int8(-3):n; h = seq(h, k); end; h)
    i8_neg(n::Int8, ::Int8) = (h = 0; for k in n:Int8(-3):Int8(-100); h = seq(h, k); end; h)
    i8_min(n::Int8, ::Int8) = (h = 0; for k in n:Int8(-2):typemin(Int8); h = seq(h, k); end; h)
    for (f, T, nfor) in ((i8, Int8, 1), (i8_3, Int8, 1), (i8_zero, Int8, 1), (i8_max, Int8, 1),
                         (u8, UInt8, 1), (iron_down, Int8, 1), (i8_var, Int8, 0), (i8_max3, Int8, 0),
                         (i8_neg, Int8, 0), (i8_min, Int8, 0))
        @test promoted_agrees(f, [(a, n) for a in typemin(T):typemax(T) for n in typemin(T):typemax(T)];
                              counts = (fors = nfor, whiles = 1 - nfor, loops = 0))
    end
    # Wider counters near their limits, signed and unsigned. An unsigned
    # range with the step -1 iterates in `Int` up to 32 bits and in `UInt64`
    # with the step `typemax(UInt64)` for 64 bits.
    down1(a::T, n::T) where {T} = (h = 0; for k in a:(T <: Signed ? -one(T) : -1):n; h = seq(h, k); end; h)
    down3(n::T) where {T} = (h = 0; for k in n:T(-3):T(2); h = seq(h, k); end; h)
    for T in (Int16, Int32, Int64, UInt16, UInt32, UInt64)
        ends = T[typemin(T), typemin(T) + 1, typemin(T) + 2, 1, 2, 5, typemax(T) - 2, typemax(T) - 1, typemax(T)]
        T <: Signed && append!(ends, T[-5, -1, 0])
        @test promoted_agrees(down1, [(a, n) for a in ends for n in ends if 0 <= big(a) - big(n) <= 30 || n > a];
                              counts = (fors = 1, whiles = 0, loops = 0))
        T <: Signed || continue
        @test promoted_agrees(down3, [(n,) for n in [ends; T[8, 9, 10, 11, 12, 13, 14]] if big(n) <= 40];
                              counts = (fors = 1, whiles = 0, loops = 0))
    end
    # A descending counted loop keeps its results: the final carry, the
    # last element and a value of the last iteration.
    function last_k(n::Int)
        k = 0
        y = -1
        for outer k in n:-2:1
            y = 3k
        end
        return (k, y)
    end
    @test promoted_agrees(last_k, [(n,) for n in -1:6]; counts = (fors = 1, whiles = 0, loops = 0))
    # A `UInt64` range with the step -1, which Base stores as `typemax(UInt64)`.
    c5(a::UInt64, n::UInt64) = (s = 0; for i in a:-1:n; s += i % Int; end; s)
    u64 = UInt64[0, 1, 2, 5, typemax(UInt64) - 2, typemax(UInt64) - 1, typemax(UInt64)]
    @test promoted_agrees(c5, [(a, n) for a in u64 for n in u64 if a < n || a - n <= 30];
                          counts = (fors = 1, whiles = 0, loops = 0))
end

# Hand-build `core.loop`s that count down from constant endpoints, as the
# lift would for a range whose bounds inference knows. The increment adds
# `step`, which is negative or, for an unsigned counter, wraps.
function pr_down_ir(T, lo, up, step)
    ir = IR([Any])
    b = Builder(ir)
    lp = add!(b, K_LOOP, Literal(T(lo)), Literal(0); types = (Int,), regions = 1, region_args = ((T, Int),))
    body = only(regions(ir, lp))
    i, h = arguments(ir, body)
    bb = Builder(ir, body)
    I = Core.Intrinsics
    call(b, f, xs...; T) = value!(b, K_JL_CALL, Literal(f), xs...; type = T)
    w = call(bb, I.mul_int, h, Literal(31); T = Int)
    x = sizeof(T) == 8 ? call(bb, I.bitcast, Literal(Int), i; T = Int) :
        call(bb, T <: Signed ? I.sext_int : I.zext_int, Literal(Int), i; T = Int)
    h1 = call(bb, I.add_int, w, x; T = Int)
    c = call(bb, Core.:(===), i, Literal(T(up)); T = Bool)
    g = add!(bb, K_IF, c; types = (T, Bool), regions = 2)
    yield!(Builder(ir, regions(ir, g)[1]), RegionIR.Absent(), Literal(true))
    nb = Builder(ir, regions(ir, g)[2])
    yield!(nb, call(nb, I.add_int, i, Literal(step % T); T), Literal(false))
    nd = call(bb, I.not_int, results(ir, g)[2]; T = Bool)
    d = add!(bb, K_IF, nd; regions = 2)
    add!(Builder(ir, regions(ir, d)[1]), K_CONTINUE; edges = ((entry(body), Any[results(ir, g)[1], h1]),))
    add!(Builder(ir, regions(ir, d)[2]), K_BREAK; edges = ((completion(lp), Any[h1]),))
    add!(bb, K_UNREACHABLE)
    return!(b, only(results(ir, lp)))
    ir.ext = fresh_info(Any[Tuple{}])
    verify(ir; profile = :single_exit)
    return ir
end
pr_down_ref(T, lo, up, step) = (h = 0; i = T(lo); while true; h = 31h + i % Int; i === T(up) && return h; i += step % T; end)

@testset "descending constant endpoints" begin
    for T in (Int8, UInt8, Int64, UInt64), (lo, up, step) in (
            (typemax(T), typemin(T), -1), (typemin(T) + 4, typemin(T), -2), (typemax(T), typemax(T) - 6, -3),
            (5, 5, -1), (9, 1, -4))
        ir = pr_down_ir(T, lo, up, step)
        @test promote_loops!(ir) == (whiles = 0, fors = 1)
        fo = only(pr_ops(ir, K_SCF_FOR))
        @test operand(ir, fo, :lower) == Literal(T(up)) && operand(ir, fo, :upper) == Literal(T(lo))
        # A full range of 64 bits has too many elements to run.
        sizeof(T) == 8 && lo == typemax(T) && step == -1 && continue
        @test run_promoted(ir) == pr_down_ref(T, lo, up, step)
    end
    # Off the grid, the counter would pass `upper` and wrap. A step of
    # `typemin` has no positive distance in the signed type.
    for (T, lo, up, step) in ((Int8, 9, 2, -4), (UInt8, 9, 2, -4), (Int8, 0, -128, -128), (Int8, 1, 2, -1))
        ir = pr_down_ir(T, lo, up, step)
        @test promote_loops!(ir) == (whiles = 1, fors = 0)
        # These two end: `0:-128:-128` and an empty `1:-1:2`.
        T == Int8 && (lo, up) in ((0, -128), (1, 2)) && @test run_promoted(ir) == pr_down_ref(T, lo, up, step)
    end
end

@testset "options" begin
    f(n) = (s = 0; for i in 1:n; s += i; end; s)
    code, _ = only(Base.code_ircode(f, Tuple{Int}))
    @test pr_count(structurize(code; profile = :single_exit, promote = false)) ==
          (fors = 0, whiles = 0, loops = 1)
    @test_throws ArgumentError structurize(code; promote = true)
    @test_throws ArgumentError structurize(code; profile = :cfg, promote = true)
    # Promoted IR also satisfies `:exits`. Export requires expansion first.
    ir = structurize(code; profile = :single_exit)
    @test isempty(verify(ir; profile = :exits, throw = false))
    @test_throws ArgumentError CC.IRCode(ir)
    # A second promotion pass finds no further candidates.
    @test promote_loops!(ir) == (whiles = 0, fors = 0)
    # Preserve loops referenced by tokens.
    ir = structurize(code; profile = :single_exit, promote = false)
    lp = only(pr_ops(ir, K_LOOP))
    RegionIR.insert!(ir, RegionIR.after(lp), K_TEST_REF, RegionIR.Token(lp))
    @test promote_loops!(ir) == (whiles = 0, fors = 0)
    @test isempty(verify(ir; throw = false))
end

end
