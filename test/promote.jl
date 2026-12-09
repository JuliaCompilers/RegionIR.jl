# Loop promotion: single-exit loops to `scf.for` and `scf.while` only where proved,
# compared with Julia's execution (after `expand_loops!`), including loops that wrap.
# The cases follow IRStructurizer's counted-loop branch (`tb/forop-inclusive-bounds`,
# its PLAN.md §1 and §8, and its tests).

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

# `f` at `tt`, lifted to `:single_exit` with promotion (the default)
promoted(f, tt; kwargs...) =
    structurize(only(Base.code_ircode(f, tt))[1]; profile = :single_exit, kwargs...)

# Expand the loops of promoted IR, export it and run it.
function run_promoted(ir, args...)
    expand_loops!(ir)
    verify(ir; profile = :single_exit)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    return rt_lower(back)(args...)
end

# Whether `f` promoted at the types of `inputs[1]` returns what `f` does on each input.
function promoted_matches(f, inputs)
    ir = promoted(f, Tuple{map(typeof, first(inputs))...})
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    return all(args -> isequal(oc(args...), f(args...)), inputs)
end

# A body that records its visits and throws on the fourth, so that a loop that wraps
# around (or never ends) can be observed without hanging.
const VISITS = Any[]
@noinline function visit!(i)
    push!(VISITS, i)
    length(VISITS) >= 4 && error("too many visits")
    return nothing
end

# Run `f(args...)`: the visits, and what it returned or `:threw`.
function visits(f, args...)
    empty!(VISITS)
    r = try f(args...) catch; :threw end
    return (copy(VISITS), r)
end

# A custom iterator with the unit-range protocol shape whose state wraps: it starts at
# 0xfe and stops on equality with 0x00, so it visits fe, ff, 00.
struct PrWrapIter end
Base.iterate(::PrWrapIter) = (0xfe, 0xfe)
Base.iterate(::PrWrapIter, s::UInt8) = s == 0x00 ? nothing : (s + 0x01, s + 0x01)

const pr_some_global = 5
const pr_identical = Core.:(===)
const pr_zero = 0

# Effects in iterate's exit or advance arm keep their number of executions.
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

# Equality selects the continuation, not the exit.
struct PrEqualityContinues end
Base.iterate(::PrEqualityContinues) = (0x01, 0x01)
Base.iterate(::PrEqualityContinues, s::UInt8) = s == 0x03 ? (s + 0x01, s + 0x01) : nothing

@noinline pr_opaque_range(a, b) = a:b

# Ranges with a step whose `last` is computed as a consumer's overlay of Base's
# `steprange_last` does (`:tile`, cuTile's: an unsigned remainder through bitcasts, no
# throwing path), or wrongly: off the step grid (`:offgrid`), or with the emptiness test's
# polarity inverted (`:inverted`). `iterate` is Base's for an `OrdinalRange`.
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
@inline pr_last(::Val{:offgrid}, start::T, step::T, stop::T) where {T} =
    stop == start ? stop : stop < start ? start - oneunit(step) : stop - oneunit(step)
# the remainder of a difference that went through `Bool`, which keeps its lowest bit
@inline function pr_last(::Val{:boolcast}, start::T, step::T, stop::T) where {T}
    I = Core.Intrinsics
    stop == start && return stop
    stop < start && return start - oneunit(step)
    return stop - I.urem_int(I.bitcast(T, I.bitcast(Bool, stop - start)), step)
end

# Julia's inlined unit-range `iterate` as a hand-built CFG (the shape 1.11 and 1.12
# lower `for i in first:upper` to): the entry guard, and in the loop a branch yielding
# `(next, done)`, `not_int(done)` and the exit branch, the loop on the flag's false
# path in either polarity. `bound` is the argument the equality exit compares with (3:
# the guard's, 4: one the guard never ordered); `cmp` is the guard's test. The loop
# counts its iterations.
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
    # a dynamic unit range whose end is typemax at run time: the guard proves it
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
    # `while i <= n` over UInt8 entered with n = typemax: the increment wraps and the
    # loop visits fe, ff, 00, 01, ... until the body throws. An inclusive counted loop
    # would stop after ff. Without a constant bound proving `n < typemax`, it stays a
    # while, wrapping included.
    le_wrap(i::UInt8, n::UInt8) = (while i <= n; visit!(i); i += 0x01; end; i)
    native = visits(le_wrap, 0xfe, 0xff)
    @test native == ([0xfe, 0xff, 0x00, 0x01], :threw)
    ir = promoted(le_wrap, Tuple{UInt8, UInt8})
    @test pr_count(ir) == (fors = 0, whiles = 1, loops = 0)
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test visits(oc, 0xfe, 0xff) == native
    @test visits(oc, 0x01, 0x03) == visits(le_wrap, 0x01, 0x03) == ([0x01, 0x02, 0x03], 0x04)
    # a constant bound below typemax proves it
    le_const(i::UInt8) = (while i <= 0xfe; i += 0x01; end; i)
    ir = promoted(le_const, Tuple{UInt8})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
    @test inclusive_flags(ir) == [true]
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    for i in (0x00, 0xfd, 0xfe, 0xff)
        @test oc(i) == le_const(i)       # the escaping induction variable, zero trips included
    end
end

@testset "refused: a wrapping custom iterator" begin
    # the iteration protocol has the unit-range shape, but nothing orders the entry: a
    # counted loop with its `lower <= upper` guard would skip the whole loop
    wrap_visits() = (for i in PrWrapIter(); visit!(i); end; nothing)
    native = visits(wrap_visits)
    @test native == ([0xfe, 0xff, 0x00], nothing)
    ir = promoted(wrap_visits, Tuple{})
    @test pr_count(ir) == (fors = 0, whiles = 0, loops = 1)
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
    # the equality exit compares with a value the guard never ordered
    ir = structurize(unit_range_guard_ir(; bound = 4); profile = :single_exit)
    @test pr_count(ir) == (fors = 0, whiles = 0, loops = 1)
    @test run_promoted(ir, 1, 5, 5) == 5
    # the guard's test has the wrong signedness for the induction variable
    ir = structurize(unit_range_guard_ir(; cmp = :ult_int); profile = :single_exit)
    @test pr_count(ir) == (fors = 0, whiles = 0, loops = 1)
    @test run_promoted(ir, 1, 5, 5) == 5
end

@testset "what the next arm and the dispatch may hold" begin
    # an equality-exit loop from -2 to 0 whose next arm divides by the induction variable,
    # which inference flagged as safe to speculate there (the arm runs only for iv != 0);
    # a counted loop would run it on the last iteration too, and divide by zero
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
    # a loop that only visits 0, whose next arm (never run) calls `===` with one argument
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
    # a loop that only visits 0, whose next arm (never run) compares with a global: run
    # on the last iteration, that read could warn (a deprecated binding) or, in worlds
    # the IR does not cover, throw. Until a binding is proved silent and constant over
    # the worlds the IR runs in, the loop stays; with a literal in its place it is
    # counted. (Julia's own IR verifier takes no such binding in value position on every
    # version: the comparison is made one here, and that IR is not run.)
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
    ir = structurize(code; profile = :single_exit, promote = false)
    cmp = only(op for op in pr_ops(ir, K_JL_CALL)
               if RegionIR.callee(ir, op) == Some(Core.:(===)) && operands(ir, op, :args)[2] == Literal(5))
    RegionIR.setoperand!(ir, RegionIR.Use(cmp, 3), GlobalRef(Main, :pr_some_global))
    @test promote_loops!(ir) == (; whiles = 0, fors = 0)
    # nor when the comparison names `===` by an alias of its own, which may warn when read
    # (Julia's own spelling of it is silent); nor when the arm that is dropped yields a
    # value its read would make
    function edited(f)
        ir = structurize(code; profile = :single_exit, promote = false)
        cmp = only(op for op in pr_ops(ir, K_JL_CALL)
                   if RegionIR.callee(ir, op) == Some(Core.:(===)) &&
                      operands(ir, op, :args)[2] == Literal(5))
        f(ir, cmp)
        return promote_loops!(ir).fors
    end
    @test edited((ir, cmp) -> nothing) == 1
    @test edited((ir, cmp) -> RegionIR.setoperand!(ir, RegionIR.Use(cmp, 1), GlobalRef(Core, :(===)))) == 1
    @test edited((ir, cmp) -> RegionIR.setoperand!(ir, RegionIR.Use(cmp, 1), GlobalRef(Main, :pr_identical))) == 0
    # Julia's own spelling of a callee in `Base` counts only while no world of the IR's
    # deprecates it (in a process of its own: the binding is Base's)
    script = """
        using RegionIR
        g = GlobalRef(Base, :add_int)
        w0 = Base.get_world_counter()
        Base.deprecate(Base, :add_int)
        Base.deprecate(Base, :add_int, 0)
        w2 = Base.get_world_counter()
        print(RegionIR.never_deprecated(g, (; min_world = w0, max_world = typemax(UInt))), " ",
              RegionIR.never_deprecated(g, (; min_world = w2, max_world = typemax(UInt))))
        """
    env = copy(ENV)
    env["JULIA_LOAD_PATH"] = join([dirname(Base.active_project()), "@stdlib"],
                                  Sys.iswindows() ? ';' : ':')
    delete!(env, "JULIA_PROJECT")
    out = readchomp(setenv(`$(Base.julia_cmd()) --startup-file=no -e $script`, env))
    @test out == (VERSION >= v"1.12-" ? "false true" : "true true")
    # nor when the induction variable starts from a global, which the counted loop would
    # read twice once expanded (as its lower bound and to enter it)
    @test edited() do ir, cmp
        lp = only(pr_ops(ir, K_LOOP))
        RegionIR.setoperand!(ir, RegionIR.Use(lp, 1), GlobalRef(Main, :pr_zero))
    end == 0
    @test edited() do ir, cmp
        g = RegionIR.owner(ir, RegionIR.parent(ir, cmp))   # the exit test's `if`; cmp is in its next arm
        done = terminator(ir, regions(ir, g)[1])
        k = findfirst(o -> o isa RegionIR.Absent, collect(operands(ir, done)))
        RegionIR.setoperand!(ir, RegionIR.Use(done, k), GlobalRef(Main, :pr_some_global))
    end == 0
    # the next arm, run only for iv = 1, knows its index is the constant 1 and reads a
    # tuple with it; on the last iteration (iv = 2) neither would hold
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
    # the next arm adds to a carry that is an `Int` only while the loop goes on (it
    # becomes `nothing` on the way to the last iteration)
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
    # the loop goes on with the negated done flag and returns it: the dispatch's `not_int`
    # has a value on each path of its own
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
    # the loops start from the range's first element, not from the guard's result
    ir = promoted(nested_dep, Tuple{Int})
    @test [operand(ir, op, :lower) for op in pr_ops(ir, K_SCF_FOR)] == [Literal(1), Literal(1)]
end

# Julia 1.15 tests a `StepRange` for emptiness on its endpoints (`_isemptyrange`) and
# takes the difference with `-%`; the proof does not read that shape yet, so Base's
# stepped ranges stay loops there (computing the same). cuTile's overlays are unaffected.
BASE_STEPRANGE_PROVED = !isdefined(Base, :_isemptyrange)

@testset "stepped ranges" begin
    # A constant positive step: on every path into the loop, Julia's emptiness test and
    # the `if`s of `steprange_last` prove `first <= last` with `last` on the step grid.
    # Each function folds the visited sequence into a number and is compared with Julia
    # on every pair of 8-bit arguments, both ends of the type included.
    seq(h, k) = 31h + Int(k) + 1
    i8_one(n::Int8, ::Int8) = (h = 0; for k in Int8(1):Int8(3):n; h = seq(h, k); end; h)
    i8_top(n::Int8, ::Int8) = (h = 0; for k in Int8(120):Int8(3):n; h = seq(h, k); end; h)
    u8_one(n::UInt8, ::UInt8) = (h = 0; for k in 0x01:0x03:n; h = seq(h, k); end; h)
    u8_var(a::UInt8, n::UInt8) = (h = 0; for k in a:0x05:n; h = seq(h, k); end; h)
    tile_i8(a::Int8, n::Int8) = (h = 0; for k in PrRange{:tile}(a, Int8(3), n); h = seq(h, k); end; h)
    tile_u8(a::UInt8, n::UInt8) = (h = 0; for k in PrRange{:tile}(a, 0x02, n); h = seq(h, k); end; h)
    # Base's signed remainder of a difference that may wrap (a variable or negative start)
    # goes through an opaque `overflow_case`: not proved, and computed the same
    i8_var(a::Int8, n::Int8) = (h = 0; for k in a:Int8(3):n; h = seq(h, k); end; h)
    i8_neg(n::Int8, ::Int8) = (h = 0; for k in Int8(-3):Int8(3):n; h = seq(h, k); end; h)
    # the sweeps include ranges whose last element is `typemax`
    @test last(Int8(1):Int8(3):Int8(127)) == typemax(Int8)
    @test last(0x00:0x05:0xff) == last(0x01:0x02:0xff) == typemax(UInt8)
    for (f, T, nfor) in ((i8_one, Int8, 1), (i8_top, Int8, 1), (u8_one, UInt8, 1),
                         (u8_var, UInt8, 1), (tile_i8, Int8, 1), (tile_u8, UInt8, 1),
                         (i8_var, Int8, 0), (i8_neg, Int8, 0))
        ir = promoted(f, Tuple{T, T})
        if nfor == 1 && !(f in (tile_i8, tile_u8)) && !BASE_STEPRANGE_PROVED
            @test_broken pr_count(ir) == (fors = nfor, whiles = 0, loops = 1 - nfor)
        else
            @test pr_count(ir) == (fors = nfor, whiles = 0, loops = 1 - nfor)
        end
        @test all(inclusive_flags(ir))
        @test promoted_matches(f, [(a, n) for a in typemin(T):typemax(T) for n in typemin(T):typemax(T)])
    end
    # the shape of cuTile's StepRange kernel, at the ends of `Int32`
    i32(n::Int32) = (h = 0; for k in Int32(1):Int32(2):n; h = seq(h, k); end; h)
    ir = promoted(i32, Tuple{Int32})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0) broken = !BASE_STEPRANGE_PROVED
    @test promoted_matches(i32, [(Int32(n),) for n in (typemin(Int32), -1, 0, 1, 2, 3, 4, 100,
                                                       typemax(Int32) - 2, typemax(Int32) - 1, typemax(Int32))])

    # not counted loops: each stays a `loop` and computes what Julia does, wrapping included
    dyn(a::Int8, s::Int8, n::Int8) = (h = 0; for k in a:s:n; h = seq(h, k); end; h)
    ir = promoted(dyn, Tuple{Int8, Int8, Int8})
    @test pr_count(ir) == (fors = 0, whiles = 0, loops = 1)
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    ends = Int8[-128, -127, -1, 0, 1, 2, 126, 127]
    for a in ends, s in Int8[-128, -3, -1, 0, 1, 2, 5, 127], n in ends
        @test (try oc(a, s, n) catch e; e end) == (try dyn(a, s, n) catch e; e end)
    end
    down(n::Int8) = (h = 0; for k in n:Int8(-2):Int8(1); h = seq(h, k); end; h)
    opaque(r::StepRange{Int8, Int8}) = (h = 0; for k in r; h = seq(h, k); end; h)
    for (f, inputs) in ((down, [(n,) for n in ends]),
                        (opaque, [(a:Int8(3):n,) for a in ends for n in ends]))
        ir = promoted(f, Tuple{typeof(inputs[1][1])})
        @test pr_count(ir) == (fors = 0, whiles = 0, loops = 1)
        @test promoted_matches(f, inputs)
    end
    # a `last` off the step grid behind the real emptiness test, and the emptiness test
    # inverted: the loop wraps around until the fourth visit throws
    offgrid(a::Int8, n::Int8) = (for k in PrRange{:offgrid}(a, Int8(3), n); visit!(k); end; nothing)
    inverted(a::Int8, n::Int8) = (for k in PrRange{:inverted}(a, Int8(3), n); visit!(k); end; nothing)
    boolcast(a::UInt8, n::UInt8) = (for k in PrRange{:boolcast}(a, 0x03, n); visit!(k); end; nothing)
    for (f, a, n) in ((offgrid, Int8(1), Int8(6)), (inverted, Int8(5), Int8(1)), (boolcast, 0x00, 0x04))
        native = visits(f, a, n)
        @test native[2] == :threw
        T = typeof(a)
        ir = promoted(f, Tuple{T, T})
        @test pr_count(ir) == (fors = 0, whiles = 0, loops = 1)
        expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        @test visits(oc, a, n) == native
        @test visits(oc, T(1), T(7)) == visits(f, T(1), T(7))
    end
end

@testset "header-tested loops" begin
    # unit-step `<` promotes, whatever the bound
    lt(n) = (i = 0; s = 0; while i < n; s += i; i += 1; end; s)
    lt_iv(n) = (i = 0; while i < n; i += 1; end; i)      # the induction variable escapes
    for f in (lt, lt_iv)
        ir = promoted(f, Tuple{Int})
        @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0)
        @test inclusive_flags(ir) == [false]
        @test promoted_matches(f, [(n,) for n in (-1, 0, 5)])
    end
    # zero, negative and unknown steps are not counted loops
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
    # `<` with step 2 over Int8: the final update can wrap unless a constant bound says not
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
    # constant endpoints decide when the bound alone does not: 123 + 2k ends at 127
    lt2_const() = (i = Int8(123); while i < Int8(127); visit!(i); i += Int8(2); end; i)
    ir = promoted(lt2_const, Tuple{})
    @test inclusive_flags(ir) == [false]
    expand_loops!(ir)
    @test visits(rt_lower(CC.IRCode(ir))) == visits(lt2_const) == (Int8[123, 125], Int8(127))
    # a stepped range with a constant step is a counted loop (more under "stepped ranges")
    stepped(n) = (s = 0; for i in 1:2:n; s += i; end; s)
    ir = promoted(stepped, Tuple{Int})
    @test pr_count(ir) == (fors = 1, whiles = 0, loops = 0) broken = !BASE_STEPRANGE_PROVED
    @test promoted_matches(stepped, [(n,) for n in (typemin(Int), -1, 0, 1, 6, 7)])
    # `<=` with step 3: aligned, off the grid, and aligned with a wrapping final update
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
    # `exclusive_loops!` lowers counted loops for a target whose loop excludes its bound,
    # compares signed and increments with wrap-around. Expanding an exclusive loop of a
    # signed counter gives that target's loop (the test at the top, `add_int`, `slt_int`),
    # so running the expanded IR runs what the target would. Each function folds the
    # induction values into a carry.
    seq(h, k) = 31h + (k % Int) + 1
    shapes(ir) = [(attributes(ir, op).inclusive, type(ir, first(arguments(ir, region(ir, op, :body)))))
                  for op in pr_ops(ir, K_SCF_FOR)]
    function lowered(f, tt; plus_one = false)
        ir = promoted(f, tt)
        if plus_one         # what cuTile did before: `upper + 1`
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
        if !plus_one        # a second run changes nothing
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

    # every pair of 8-bit endpoints, `typemax` included: a counter of 32 bits or fewer
    # counts in a wider signed type, unless a constant bound makes its own type exact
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
        # `upper + 1` fails all but the bounds below `typemax` (with an even step it does
        # not end)
        f === step2 && continue
        s, oc = lowered(f, tt; plus_one = true)
        @test matches(oc, f, args(T)) == (f === to100 || f === le100)
    end
    # the two Int16 ranges that ran on from `typemin` (cuTile's GPU, before), an unsigned
    # range across 2^31, a header-tested `<` over UInt32 (exclusive and unsigned)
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
    # 64 bits: `1:n` counts from 0 below `n`, at `typemax` too; a runtime start or step,
    # or an unsigned counter, is a loop with the exit test before the increment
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
        @test isempty(s)
        @test matches(oc, f, inputs)
    end
    @test lowered(from1, Tuple{UInt})[1] == []
    # `1:n` counted from a constant just below `typemax`: three trips at `n == typemax`
    from_top3(n) = (h = 0; for k in typemax(Int)-2:n; h = seq(h, k); end; h)
    s, oc = lowered(from_top3, Tuple{Int})
    @test s == [(false, Int)]
    @test matches(oc, from_top3, [(typemax(Int),), (typemax(Int) - 1,), (typemax(Int) - 3,), (0,)])
    # an unsigned 64-bit loop that ends off its step grid: a loop tested at the top; also
    # with nothing carried but what its body does
    lt5(a::UInt) = (h = 0; i = a; while i < UInt(5); h = seq(h, i); i += UInt(2); end; h)
    lt5_visits(a::UInt) = (i = a; while i < UInt(5); visit!(i); i += UInt(2); end; nothing)
    s, oc = lowered(lt5, Tuple{UInt})
    @test isempty(s)
    @test matches(oc, lt5, [(a,) for a in UInt[0, 1, 4, 5, 6, typemax(UInt)]])
    s, oc = lowered(lt5_visits, Tuple{UInt})
    @test isempty(s)
    @test visits(oc, UInt(0)) == visits(lt5_visits, UInt(0)) == (UInt[0, 2, 4], nothing)
    # nested: the inner range starts at the outer induction variable
    nested32(n::Int32, m::Int32) = (h = 0; for i in Int32(1):n, j in i:m; h = seq(h, j); end; h)
    nested64(n::Int, m::Int) = (h = 0; for i in 1:n, j in i:m; h = seq(h, j); end; h)
    s, oc = lowered(nested32, Tuple{Int32, Int32})
    @test issetequal(s, [(false, Int32), (false, Int64)])
    @test matches(oc, nested32, [(Int32(n), m) for n in (0, 1, 3) for m in (Int32(-1), Int32(2), typemax(Int32))])
    s, oc = lowered(nested64, Tuple{Int, Int})
    @test s == [(false, Int)]
    @test matches(oc, nested64, [(n, m) for n in (0, 1, 3) for m in (-1, 2, 4)])

    # hand-built loops: `scf.for lo, hi, st` counting its trips and folding its induction
    # values, with each bound a literal or an argument (`:arg`), compared with the range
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
    # a constant upper bound: `u + 1` while `u + step` is representable, else wider
    @test run_counted(Int8, 121, 124, 3; inclusive = true) ==
          ([(false, Int8)], reference(Int8, 121, 124, 3; inclusive = true))
    @test run_counted(Int8, 123, 126, 3; inclusive = true) ==
          ([(false, Int16)], reference(Int8, 123, 126, 3; inclusive = true))
    # a runtime step of a wider counter, with its high bit set
    @test run_counted(UInt32, 1, 0x80000001, :arg; inclusive = true, args = (0x80000000,)) ==
          ([(false, Int64)], reference(UInt32, 1, 0x80000001, 0x80000000; inclusive = true))
    # an unsigned exclusive loop that ends off its grid, and an empty one
    for (lo, hi) in ((0, 5), (5, 5), (6, 5))
        @test run_counted(UInt64, lo, hi, 2; inclusive = false) ==
              ([], reference(UInt64, lo, hi, 2; inclusive = false))
    end

    # an inner loop that starts at the outer induction variable, known to be constant: both
    # count from one below their start, and the outer counter keeps no stale fact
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

    # a bound read from a global that the body changes (`bound_read_ir`, test/scf.jl): the
    # loop reads it once, on entry, whether it is expanded or counts in a wider type
    for T in (Int, Int32)
        ir = bound_read_ir(T)
        exclusive_loops!(ir)
        verify(ir; profile = :single_exit)
        @test shapes(ir) == (T === Int ? [] : [(false, Int64)])
        expand_loops!(ir)
        @test rt_lower(CC.IRCode(ir))(one(T)) == 2
        @test excl_upper == one(T)
    end
end

# loops whose test and increment are on lines of their own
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
    # a promoted loop is where its exit test was and its yield where its increment was;
    # expansion makes its comparisons at the one and its increment at the other
    for (f, cmp, nfor) in ((loc_lt, Core.Intrinsics.slt_int, 1), (loc_nested, Core.:(===), 2))
        code, _ = only(Base.code_ircode(f, Tuple{Int}))
        lines(ir, op) = RegionIR.source_location(ir, op)
        calls(ir, g) = [op for op in pr_ops(ir, K_JL_CALL) if RegionIR.callee(ir, op) == Some(g)]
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
        compares = [op for op in made if RegionIR.callee(ir, op) != Some(Core.Intrinsics.add_int)]
        increments = [op for op in made if RegionIR.callee(ir, op) == Some(Core.Intrinsics.add_int)]
        @test length(increments) == nfor
        @test all(op -> lines(ir, op) in keys(anchors), compares)
        @test all(op -> lines(ir, op) in values(anchors), increments)
        # and the exported line table says the same
        back = CC.IRCode(ir)
        @test length(back.stmts) > 0
    end
end

@testset "a header-tested comparison of the wrong signedness" begin
    # `while ult_int(i, n)` over Int: Julia never emits it, and the counted loop's signed
    # comparison would reinterpret it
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
    # a `Core.Const` bound is a proof: `upper < typemax(Int32)` for the `<=` loop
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
    # the loop completes with a value its header computes: the condition forwards the
    # arguments and that value, so the after region and the results have a signature of
    # their own (the scf.while acceptance case of PLAN §3.5)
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
    # A counted loop with a `continue` nested in an `if` that skips an addition: the
    # branch's fixture. `scf.for` bodies only yield, so its form here is one yield of
    # what the `if` gives, executed through the expansion.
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
    # a `continue` to a counted loop is no way to leave its body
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

    # the same loop as a `core.loop` with two continues stays one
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
    # `while i < n` whose body returns from inside an `if` (not single-exit output, but
    # IR promote_loops! may be given): neither an scf.while nor an scf.for may be left so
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

@testset "options" begin
    f(n) = (s = 0; for i in 1:n; s += i; end; s)
    code, _ = only(Base.code_ircode(f, Tuple{Int}))
    @test pr_count(structurize(code; profile = :single_exit, promote = false)) ==
          (fors = 0, whiles = 0, loops = 1)
    @test_throws ArgumentError structurize(code; promote = true)
    @test_throws ArgumentError structurize(code; profile = :cfg, promote = true)
    # promoted IR is single-exit and exits output too; export asks for expansion
    ir = structurize(code; profile = :single_exit)
    @test isempty(verify(ir; profile = :exits, throw = false))
    @test_throws ArgumentError CC.IRCode(ir)
    # promoting again finds nothing more
    @test promote_loops!(ir) == (whiles = 0, fors = 0)
    # a loop a token names stays a loop
    ir = structurize(code; profile = :single_exit, promote = false)
    lp = only(pr_ops(ir, K_LOOP))
    RegionIR.insert!(ir, RegionIR.after(lp), K_TEST_REF, RegionIR.Token(lp))
    @test promote_loops!(ir) == (whiles = 0, fors = 0)
    @test isempty(verify(ir; throw = false))
end

end
