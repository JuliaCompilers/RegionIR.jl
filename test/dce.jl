# Check which operations and slots survive dead-code elimination.

using RegionIR: IR, Op, Builder, Literal, Token, ROOT, add!, value!, if!, loop!, yield!,
                continue!, break!, return!, unreachable!, arguments, results, regions,
                operands, kind, walk, verify, isalive, dce!, removable, K_IF, K_LOOP,
                K_BLOCK

dce_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
dce_count(ir, k) = count(op -> kind(ir, op) == k, dce_ops(ir))
dce_printed(ir) = sprint(show, MIME"text/plain"(), ir)

# `pick %x` passes its required operand to the region selected by `arm`.
# Even an unused region argument must keep its input.
const DCE_PICK = RegionIR.register_kind!(:ext, :dce_pick; operands = [:x], regions = 2,
    attributes = [:arm => Int],
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [RegionIR.entry(regions(ir, op)[RegionIR.attributes(ir, op).arm])],
        entry_operands = (ir, op, t) -> [1],
        region_successors = (ir, op, r) -> [RegionIR.completion(op)]),
    summary = (; removable = true, speculatable = false, repeatable = false, memory = :write))

# An explicit terminator with no edges owns a region that yields its result.
const DCE_TERM = RegionIR.register_kind!(:ext, :dce_term; results = 1, regions = 1,
    terminator = RegionIR.EXPLICIT,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [RegionIR.entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [RegionIR.completion(op)]))

# Both terminators consume the flag and forward only the remaining operands.
# The first only transfers control. The second may have other effects.
const DCE_YIELD_IF = RegionIR.register_kind!(:ext, :dce_yield_if;
    operands = [:flag, Symbol("values...")], terminator = RegionIR.OWNER_DIRECTED,
    forwarded = 2, summary = RegionIR.STRUCTURAL_REMOVABLE)
const DCE_YIELD_ACT = RegionIR.register_kind!(:ext, :dce_yield_act;
    operands = [:flag, Symbol("values...")], terminator = RegionIR.OWNER_DIRECTED,
    forwarded = 2)

# `map %x` applies its body to each element of `x`. The body yields an element to the map
# rather than to a slot. The second version may have effects.
const DCE_APPLY = RegionIR.RegionOwner(
    entry_successors = (ir, op) -> (RegionIR.entry(only(regions(ir, op))), RegionIR.completion(op)),
    produced = (ir, op, t) -> 1:length(RegionIR.signature(ir, t)),
    applied = (ir, op) -> regions(ir, op))
const DCE_MAP = RegionIR.register_kind!(:ext, :dce_map; operands = [:x], results = 1,
    regions = 1, owner = DCE_APPLY, summary = TestSupport.TEST_PURE)
const DCE_MAP_ACT = RegionIR.register_kind!(:ext, :dce_map_act; operands = [:x], results = 1,
    regions = 1, owner = DCE_APPLY)

# Reading this undefined global must still throw after DCE.
const DCE_UNDEFINED = GlobalRef(@__MODULE__, :dce_undefined_global)
# A read of the deprecated constant can warn even though its value is known.
const dce_constant = 7
const DCE_CONSTANT = GlobalRef(@__MODULE__, :dce_constant)
const dce_deprecated = 7
Base.deprecate(@__MODULE__, :dce_deprecated)

@testset "dce" begin

@testset "removable" begin
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    y = value!(b, K_TEST_ADD, x, Literal(1); type = Int)
    eff = add!(b, K_TEST_EFFECT, x)
    pure_if = if!(b, c; types = (Int,)) do t, e, _
        yield!(t, value!(t, K_TEST_ADD, x, x; type = Int))
        yield!(e, x)
    end
    ret_if = if!(b, c) do t, e, _
        return!(t, x)
        yield!(e)
    end
    trap = block!(b) do bb, _
        if!(bb, c) do t, e, _
            unreachable!(t)
            yield!(e)
        end
        yield!(bb)
    end
    exit_blk = block!(b) do bb, blk
        if!(bb, c) do t, e, _
            break!(t, blk)
            yield!(e)
        end
        yield!(bb)
    end
    lp = loop!(b) do body, _, lp
        break!(body, lp)
    end
    return!(b, y)
    verify(ir)
    @test removable(ir, RegionIR.def(ir, y).op)
    @test !removable(ir, eff)
    @test removable(ir, pure_if)
    @test !removable(ir, ret_if)            # can return from the function
    @test !removable(ir, trap)              # can trap
    @test removable(ir, exit_blk)           # the break only completes its own block
    @test !removable(ir, lp)                # loops can diverge
    @test !removable(ir, RegionIR.terminator(ir, ROOT))
    # The core assumes an `if` condition is a truth value. Each layer enforces
    # that requirement (see test/julia.jl for Julia).
    ir = IR([Any, Any])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    iff = if!(b, c) do t, e, _
        yield!(t)
        yield!(e)
    end
    return!(b, Literal(7))
    verify(ir)
    @test removable(ir, iff)
    @test dce!(ir) == (; ops = 1, slots = 0)
end

@testset "what goes and what stays" begin
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    y = value!(b, K_TEST_ADD, x, Literal(1); type = Int)
    value!(b, K_TEST_ADD, y, y; type = Int)                 # the only use of y is dead
    named = add!(b, K_TEST_EFFECT, x)
    add!(b, K_TEST_REF, Token(named))                       # a live token use keeps its target
    if!(b, c; types = (Int,)) do t, e, _                     # unused result
        yield!(t, value!(t, K_TEST_ADD, x, x; type = Int))
        yield!(e, x)
    end
    if!(b, c) do t, e, _                                     # can return from the function
        return!(t, value!(t, K_TEST_ADD, x, Literal(2); type = Int))
        yield!(e)
    end
    loop!(b) do body, _, lp                                  # DCE conservatively keeps loops
        value!(body, K_TEST_ADD, x, x; type = Int)
        break!(body, lp)
    end
    return!(b, x)
    verify(ir)
    st = dce!(ir)
    verify(ir)
    @test st.ops == 4 && st.slots == 0          # y, y + y, the `if`, the loop's x + x
    @test dce_count(ir, K_IF) == 1 && dce_count(ir, K_LOOP) == 1
    @test isalive(ir, named)
    # Only the addition that supplies the return value survives.
    @test dce_count(ir, K_TEST_ADD) == 1
    # Check that a second pass leaves the IR unchanged.
    before = dce_printed(ir)
    @test dce!(ir) == (; ops = 0, slots = 0) && dce_printed(ir) == before
end

# The loop carries a live counter and a dead value that cycles through a `block`.
# Run DCE with and without the use index.
function dce_loop()
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    lp = loop!(b, x, Literal(0); types = (Int,)) do body, (i, d), lp
        d2 = only(results(ir, block!(body; types = (Int,)) do bb, blk
            if!(bb, c) do t, e, _
                break!(t, blk, value!(t, K_TEST_ADD, d, Literal(2); type = Int))
                yield!(e)
            end
            yield!(bb, value!(bb, K_TEST_ADD, d, Literal(3); type = Int))
        end))
        lt = value!(body, K_TEST_LT, i, Literal(10); type = Bool)
        if!(body, lt) do t, e, _
            continue!(t, lp, value!(t, K_TEST_ADD, i, Literal(1); type = Int), d2)
            break!(e, lp, i)
        end
        unreachable!(body)
    end
    return!(b, only(results(ir, lp)))
    verify(ir)
    return ir, lp
end

@testset "dead carries and cycles" begin
    outs = map((false, true)) do indexed
        ir, lp = dce_loop()
        indexed && RegionIR.nuses(ir, first(arguments(ir, ROOT)))
        st = dce!(ir)
        verify(ir)
        @test st.slots == 1                 # the dead carry counts as one slot, the block as one operation
        @test length(arguments(ir, only(regions(ir, lp)))) == 1
        @test length(operands(ir, lp)) == 1
        @test dce_count(ir, K_TEST_ADD) == 1 && dce_count(ir, K_BLOCK) == 0
        indexed && @test isempty(RegionIR.check_useindex(ir))
        dce_printed(ir)
    end
    @test outs[1] == outs[2]
end

@testset "what an owner cannot give up" begin
    # The loop supplies its induction variable even if the body ignores it.
    code = first(only(Base.code_ircode(n -> (s = 0; for _ in 1:n; s += 3; end; s), (Int,))))
    ir = RegionIR.structurize(code; profile = :single_exit)
    fo = only(filter(op -> kind(ir, op) == RegionIR.K_SCF_FOR, dce_ops(ir)))
    n = length(arguments(ir, only(regions(ir, fo))))
    dce!(ir)
    verify(ir; profile = :single_exit)
    @test length(arguments(ir, only(regions(ir, fo)))) == n
    RegionIR.expand_loops!(ir)
    @test execute(CC.IRCode(ir), 4) == 12
    # A required operand keeps both its slot and its defining operation live.
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    y = value!(b, K_TEST_ADD, x, Literal(1); type = Int)
    pk = add!(b, DCE_PICK, y; attributes = (; arm = 1), regions = 2, region_args = ((Int,), ()))
    add!(Builder(ir, regions(ir, pk)[1]), K_TEST_EFFECT, x)
    yield!(Builder(ir, regions(ir, pk)[1]))
    yield!(Builder(ir, regions(ir, pk)[2]))
    return!(b, x)
    verify(ir)
    @test dce!(ir) == (; ops = 0, slots = 0)
    @test isalive(ir, RegionIR.def(ir, y).op) && length(arguments(ir, regions(ir, pk)[1])) == 1
end

@testset "a region applied by its owner" begin
    function mapped(k; used = true)
        ir = IR([Vector{Int}])
        x = only(arguments(ir, ROOT))
        b = Builder(ir)
        m = add!(b, k, x; types = (Vector{Int},), regions = 1, region_args = ((Int,),))
        body = only(regions(ir, m))
        e = only(arguments(ir, body))
        bb = Builder(ir, body)
        value!(bb, K_TEST_MUL, e, e; type = Int)                 # unused
        yield!(bb, value!(bb, K_TEST_ADD, e, Literal(1); type = Int))
        return!(b, used ? only(results(ir, m)) : x)
        verify(ir)
        return ir, m
    end
    # The map uses what its body yields, but nothing else in it.
    ir, m = mapped(DCE_MAP)
    @test dce!(ir) == (; ops = 1, slots = 0)
    verify(ir)
    @test dce_count(ir, K_TEST_ADD) == 1 && dce_count(ir, K_TEST_MUL) == 0
    # An unused map goes with its body, unless it may have effects.
    ir, m = mapped(DCE_MAP; used = false)
    @test dce!(ir) == (; ops = 1, slots = 0)
    @test !isalive(ir, m) && dce_count(ir, K_TEST_ADD) == 0
    ir, m = mapped(DCE_MAP_ACT; used = false)
    @test dce!(ir) == (; ops = 1, slots = 0)
    @test isalive(ir, m) && dce_count(ir, K_TEST_ADD) == 1
end

@testset "branches between blocks" begin
    # Both edges from b1 supply the same unused argument of b2. The condition
    # is still needed even after DCE drops both inputs.
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[Int]]) do (b1, b2), cfg
        r1, r2 = regions(ir, cfg)
        lt = value!(b1, K_TEST_LT, x, Literal(3); type = Bool)
        condbr!(b1, lt, r2 => (value!(b1, K_TEST_ADD, x, Literal(1); type = Int),),
                r2 => (Literal(7),))
        return!(b2, x)
    end
    unreachable!(b)
    verify(ir)
    st = dce!(ir)
    verify(ir)
    @test st.ops == 1 && st.slots == 1
    @test isempty(arguments(ir, regions(ir, cfg)[2]))
    @test dce_count(ir, K_TEST_LT) == 1
end

@testset "an explicit terminator with a region" begin
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    t = add!(b, DCE_TERM; types = (Int,), regions = 1)
    tb = Builder(ir, only(regions(ir, t)))
    yield!(tb, value!(tb, K_TEST_ADD, x, x; type = Int))
    verify(ir)
    @test dce!(ir) == (; ops = 0, slots = 0)
    verify(ir)
end

# These tests deliberately use bindings where Julia's verifier rejects them.
# Check for any other verification failures.
beyond_bindings(ir) =
    filter(i -> !occursin("does not take as a value", i.message), verify(ir; throw = false))

@testset "a binding read stays" begin
    # The addition is removable on its own, but reading its operand can throw.
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    read = value!(b, K_TEST_ADD, x, DCE_UNDEFINED; type = Int)
    value!(b, K_TEST_ADD, x, Literal(1); type = Int)
    return!(b, x)
    @test !removable(ir, RegionIR.def(ir, read).op)
    @test dce!(ir) == (; ops = 1, slots = 0)
    @test isalive(ir, RegionIR.def(ir, read).op)
    # Yielding an undefined global keeps the `if` and that slot live,
    # regardless of whether the second result is used.
    for used in (false, true)
        ir = IR([Int, Bool])
        x, c = arguments(ir, ROOT)
        b = Builder(ir)
        iff = if!(b, c; types = (Int, Int)) do t, e, _
            yield!(t, DCE_UNDEFINED, x)
            yield!(e, x, x)
        end
        return!(b, used ? results(ir, iff)[2] : x)
        verify(ir)
        @test !removable(ir, iff)
        @test dce!(ir) == (; ops = 0, slots = used ? 0 : 1)
        @test isalive(ir, iff) && length(results(ir, iff)) == (used ? 2 : 1)
        @test operands(ir, RegionIR.terminator(ir, regions(ir, iff)[1]))[1] == DCE_UNDEFINED
        @test isempty(verify(ir; throw = false))
    end
    # Julia treats a constant as data only if reading it has no observable
    # effects. DCE must preserve reads that can throw or warn.
    for (g, slots) in ((DCE_CONSTANT, 1), (DCE_UNDEFINED, 0),
                       (GlobalRef(@__MODULE__, :dce_deprecated), 0))
        ir = IR([Int, Bool]; ext = fresh_info(Any[Int, Bool]))
        x, c = arguments(ir, ROOT)
        b = Builder(ir)
        iff = if!(b, c; types = (Int, Int)) do t, e, _
            yield!(t, g, x)
            yield!(e, x, x)
        end
        return!(b, results(ir, iff)[2])
        @test isempty(beyond_bindings(ir))
        @test dce!(ir) == (; ops = 0, slots)
        @test isempty(beyond_bindings(ir))
    end
    # A backedge that reads an undefined global keeps the loop carry live.
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    lp = loop!(b, x; types = ()) do body, (i,), lp
        if!(body, c) do t, e, _
            continue!(t, lp, DCE_UNDEFINED)
            break!(e, lp)
        end
        unreachable!(body)
    end
    return!(b, x)
    verify(ir)
    @test dce!(ir) == (; ops = 0, slots = 0)
    @test length(arguments(ir, only(regions(ir, lp)))) == 1
    # The same applies to an expression evaluated on the backedge.
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    lp = loop!(b, x; types = ()) do body, (i,), lp
        if!(body, c) do t, e, _
            continue!(t, lp, Literal(Expr(:static_parameter, 1)))
            break!(e, lp)
        end
        unreachable!(body)
    end
    return!(b, x)
    ir.ext = fresh_info(Any[Tuple{}])
    @test dce!(ir) == (; ops = 0, slots = 0)
    # A terminator can read a global without forwarding it. Keep the enclosing
    # block in that case, or when the terminator may have other effects.
    # A pure transfer with a literal flag allows the entire block to disappear.
    for (k, flag, stays) in ((DCE_YIELD_IF, DCE_UNDEFINED, true),
                             (DCE_YIELD_IF, Literal(true), false),
                             (DCE_YIELD_ACT, Literal(true), true))
        ir = IR([Int])
        x, = arguments(ir, ROOT)
        b = Builder(ir)
        blk = block!(b) do bb, _
            add!(bb, k, flag)
        end
        return!(b, x)
        verify(ir)
        @test removable(ir, blk) == !stays
        @test dce!(ir) == (; ops = stays ? 0 : 1, slots = 0)
        @test isalive(ir, blk) == stays
    end
end

@testset "Julia functions" begin
    for (f, tt, inputs) in ((acc_for, (Int,), [(0,), (3,)]),
                            (acc_cycle, (Int, Bool), [(4, true), (4, false)]),
                            (acc_while, (Int,), [(0,), (30,)]))
        for profile in (:exits, :single_exit)
            ir, _ = only(RegionIR.code_structured(f, tt; profile))
            dce!(ir)
            verify(ir; profile)
            @test runs_as(f, ir, inputs)
        end
    end
end


dce_range_sum(n) = (s = 0; for i in 1:n; s += i; end; s)
dce_absent(ir) = count(op -> any(o -> o isa RegionIR.Absent, operands(ir, op)), dce_ops(ir))

@testset "an unread result that a path leaves undefined" begin
    # For an empty range, `iterate` leaves the counter undefined. After loop
    # promotion the counter is unused. Dropping its slot also drops the absent
    # input, so emitters need no placeholder for the `yield`.
    ir, _ = only(RegionIR.code_structured(dce_range_sum, (Int,); profile = :single_exit))
    RegionIR.exclusive_loops!(ir)
    @test dce_absent(ir) > 0
    dce!(ir)
    @test dce_absent(ir) == 0
    verify(ir; profile = :single_exit)
    @test runs_as(dce_range_sum, ir, [(-1,), (0,), (1,), (10,)])
end

dce_checked(x) = (x > 0 || throw(ArgumentError("not positive")); x)

@testset "a statement Julia's optimizer may erase" begin
    # Inference marks exception construction as effect-free and nonthrowing.
    # Julia 1.11 allows removal without a termination flag. Later versions
    # supply that flag too.
    ir, _ = only(RegionIR.code_structured(dce_checked, (Int,); profile = :single_exit))
    # Match by result type because construction can be a call, an invoke or a `new`.
    ctor = only(op for op in dce_ops(ir)
                if length(results(ir, op)) == 1 && RegionIR.type(ir, RegionIR.result(ir, op)) === ArgumentError)
    @test removable(ir, ctor)
    # Julia keeps calls that never return regardless of their flags.
    thr = only(op for op in dce_ops(ir)
               if length(results(ir, op)) == 1 && RegionIR.type(ir, RegionIR.result(ir, op)) === Union{})
    RegionIR.replace!(ir, thr, RegionIR.K_JL_CALL, operands(ir, thr)...; types = (Union{},),
                      flags = UInt32(Core.Compiler.IR_FLAGS_REMOVABLE))
    @test !removable(ir, thr)
end

dce_half(x::Int, y::Int) = (q = x ÷ 2; q + y)

@testset "changing what an operation computes drops what was known of it" begin
    # Inference proves `x ÷ 2` cannot throw. Replacing it with `x ÷ y` must
    # invalidate that proof so a zero divisor still throws for an unused result.
    ir, _ = only(RegionIR.code_structured(dce_half, (Int, Int)))
    x, y = arguments(ir, ROOT)[2:3]
    d = only(op for op in dce_ops(ir) if callee_is(ir, op, Base.checked_sdiv_int))
    @test removable(ir, d)
    RegionIR.replace!(ir, d, RegionIR.K_JL_CALL, GlobalRef(Base, :checked_sdiv_int), x, y)
    @test !removable(ir, d)
    RegionIR.replace_uses!(ir, only(results(ir, d)) => Literal(0))
    dce!(ir)
    @test RegionIR.isalive(ir, d)
    @test_throws DivideError rt_lower(Core.Compiler.IRCode(ir))(1, 0)
end

end
