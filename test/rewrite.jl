# Rewrite integer intrinsics in imported IR and compare the result with Julia.

using RegionIR: rewrite!, RewriteRule, @rewrite, @rewriter, K_JL_CALL, Op, kind, walk,
                verify

rw_calls(ir, f) = count(op -> kind(ir, op) == K_JL_CALL &&
                              something(RegionIR.callee(ir, op), nothing) === f,
                        (out = Op[]; walk(op -> push!(out, op), ir); out))

# Implement `x ⊻ x → 0` through the driver's edit interface.
function rw_xor_self(d, op, m)
    RegionIR.replace_uses!(d, only(RegionIR.results(d.ir, op)) => 0)
    RegionIR.erase!(d, op)
    return true
end

const RW_RULES = RewriteRule[
    @rewrite Base.mul_int(~x, $(1)) => ~x
    @rewrite Base.add_int(Base.sub_int(~x, ~c), ~c) => ~x
    @rewrite Base.add_int(one_use(Base.mul_int(~x, ~y)), ~z) =>
             Base.sub_int(~z, Base.mul_int(Base.neg_int(~x), ~y))
    @rewriter Base.xor_int(~x, ~x) => rw_xor_self
]

rw_f(x::Int, y::Int) = (a = x * 1; b = (a - y) + y; c = b * y + x; c + (y ⊻ y))
rw_shared(x::Int, y::Int) = (m = x * y; (m + y) * m)       # the product has two uses
# Rewriting `p * 0` removes the second use of `p`.
rw_late(x::Int, y::Int) = (p = x * y; q = p + y; r = p * 0; q - r)
# A later rewrite reveals the callee hidden by the compiler barrier.
function rw_callee(x::Int)
    f = Base.compilerbarrier(:type, Base.neg_int)
    y = f(x)
    Base.donotdelete(f)
    return y
end
rw_zero(x::Float64, y::Float64) = (x * -0.0) + (x * y)

const RW_TYPE = (d, f, args, root) -> RegionIR.type(d.ir, root)
const RW_ORDER = RegionIR.register_kind!(:rwtest, :order;
                                         operands = [RegionIR.OperandRole(:op; token = true)])

@testset "rewrite" begin
    ir, _ = only(RegionIR.code_structured(rw_f, (Int, Int); profile = :exits))
    @test rw_calls(ir, Base.mul_int) == 2
    n = rewrite!(ir, RW_RULES; result_type = RW_TYPE)
    @test n == 4
    @test rw_calls(ir, Base.xor_int) == 0 && rw_calls(ir, Base.add_int) == 1
    @test rw_calls(ir, Base.neg_int) == 1 && rw_calls(ir, Base.mul_int) == 1
    @test isempty(verify(ir; throw = false))
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test all(a -> execute(back, a...) == rw_f(a...), [(1, 2), (-3, 5), (7, 0)])

    # Both `one_use` and an explicit guard can reject a match.
    ir, _ = only(RegionIR.code_structured(rw_shared, (Int, Int); profile = :exits))
    @test rewrite!(ir, RW_RULES; result_type = RW_TYPE) == 0
    guarded = RewriteRule[@rewrite(Base.mul_int(~x, ~y) => Base.mul_int(~y, ~x),
                                   (m, d) -> m.bindings[:x] isa RegionIR.Literal)]
    @test rewrite!(ir, guarded; result_type = RW_TYPE) == 0

    # The constant callback lets `$(v)` match a computed value.
    ir, _ = only(RegionIR.code_structured((x::Int, y::Int) -> x * (y - y + 1), (Int, Int);
                                         profile = :exits))
    one = (d, v) -> (o = RegionIR.def(d.ir, v);
                     o isa RegionIR.ResultOf &&
                     something(RegionIR.callee(d.ir, o.op), nothing) === Base.add_int ? Some(1) : nothing)
    @test rewrite!(ir, RW_RULES[1:1]; constant = one, result_type = RW_TYPE) == 1
    @test rw_calls(ir, Base.mul_int) == 0

    # Dropping one use should enable `one_use` in the same call to `rewrite!`.
    ir, _ = only(RegionIR.code_structured(rw_late, (Int, Int); profile = :exits))
    zero = RewriteRule[@rewrite(Base.mul_int(~x, $(0)) => Base.and_int($(0), $(0))),
                       RW_RULES[3]]
    @test rewrite!(ir, zero; result_type = RW_TYPE) == 2
    @test rewrite!(ir, zero; result_type = RW_TYPE) == 0
    @test rw_calls(ir, Base.neg_int) == 1
    back = CC.IRCode(ir)
    @test all(a -> execute(back, a...) == rw_late(a...), [(1, 2), (-3, 5)])

    # Revisit a call when a later rewrite reveals its callee.
    ir, _ = only(RegionIR.code_structured(rw_callee, (Int,); profile = :exits))
    known = RewriteRule[
        @rewrite(Base.neg_int(~x) => Base.sub_int($(0), ~x)),
        @rewriter(Base.donotdelete(~f) =>
                  (d, op, m) -> m.bindings[:f] isa RegionIR.Value &&
                                (RegionIR.replace_uses!(d, m.bindings[:f] => Base.neg_int); true))]
    @test rewrite!(ir, known; result_type = RW_TYPE) == 2
    @test rw_calls(ir, Base.sub_int) == 1 && rw_calls(ir, Base.neg_int) == 0
    @test execute(CC.IRCode(ir), 3) == -3

    # Swapping operands repeatedly exhausts the rewrite budget.
    ir, _ = only(RegionIR.code_structured((x::Int, y::Int) -> x + y, (Int, Int); profile = :exits))
    swap = RewriteRule[@rewrite Base.add_int(~x, ~y) => Base.add_int(~y, ~x)]
    @test_throws ErrorException rewrite!(ir, swap; result_type = RW_TYPE)
    @test isempty(verify(ir; throw = false))

    # A token reference keeps the original call even when its result is unused.
    ir, _ = only(RegionIR.code_structured(rw_f, (Int, Int); profile = :exits))
    a = only(op for op in (out = Op[]; walk(op -> push!(out, op), ir); out)
             if kind(ir, op) == K_JL_CALL &&
                something(RegionIR.callee(ir, op), nothing) === Base.mul_int &&
                RegionIR.operands(ir, op)[3] == RegionIR.Literal(1))
    RegionIR.insert!(ir, RegionIR.after(a), RW_ORDER, RegionIR.Token(a))
    @test rewrite!(ir, RW_RULES[1:1]; result_type = RW_TYPE) == 0
    RegionIR.replace_uses!(ir, only(RegionIR.results(ir, a)) => RegionIR.Literal(0))
    @test rewrite!(ir, RewriteRule[]; result_type = RW_TYPE) == 0
    @test RegionIR.isalive(ir, a)

    # For both literals and known constants, `isequal` distinguishes signed zeros.
    ir, _ = only(RegionIR.code_structured(rw_zero, (Float64, Float64); profile = :exits))
    zrule = RewriteRule[@rewrite(Base.mul_float(~x, $(0.0)) => Base.sub_float(~x, ~x))]
    @test rewrite!(ir, zrule; result_type = RW_TYPE) == 0
    for (c, n) in ((Some(-0.0), 0), (Some(missing), 0), (Some(0.0), 1))
        local ir = first(only(RegionIR.code_structured(rw_zero, (Float64, Float64);
                                                       profile = :exits)))
        @test rewrite!(ir, zrule; result_type = RW_TYPE,
                       constant = (d, v) -> RegionIR.def(d.ir, v) isa RegionIR.ArgumentOf ? c : nothing) == n
    end

    # Match a custom operation by kind.
    ir = RegionIR.IR(Any[Int])
    x, = RegionIR.arguments(ir, RegionIR.ROOT)
    local m, a
    RegionIR.batch!(ir) do
        b = RegionIR.Builder(ir)
        m = RegionIR.value!(b, K_TEST_MUL, x, RegionIR.Literal(1); type = Int)
        a = RegionIR.value!(b, K_TEST_ADD, m, x; type = Int)
        RegionIR.return!(b, a)
    end
    kinds = RewriteRule[@rewrite K_TEST_MUL(~x, $(1)) => ~x]
    @test rewrite!(ir, kinds; result_type = RW_TYPE) == 1
    add = RegionIR.def(ir, a).op
    @test [o for o in RegionIR.operands(ir, add)] == [x, x]
    @test !RegionIR.isalive(ir, m)

    # Replace a Julia call with nested operations from another dialect.
    ir, _ = only(RegionIR.code_structured((x::Int, y::Int) -> x + y, (Int, Int);
                                         profile = :exits))
    mixed = RewriteRule[@rewrite Base.add_int(~x, ~y) =>
                                 K_TEST_ADD(~x, K_TEST_MUL(~y, $(2)))]
    @test rewrite!(ir, mixed; result_type = RW_TYPE) == 1
    ks = [kind(ir, op) for op in (out = Op[]; walk(op -> push!(out, op), ir); out)]
    @test count(==(K_TEST_ADD), ks) == 1 && count(==(K_TEST_MUL), ks) == 1
    @test isempty(verify(ir; throw = false))

    # Without Julia inference facts, only the literal callee matches.
    ir = RegionIR.IR(Any[Any, Int])
    f, x = RegionIR.arguments(ir, RegionIR.ROOT)
    local zop
    RegionIR.batch!(ir) do
        b = RegionIR.Builder(ir)
        y = RegionIR.value!(b, K_JL_CALL, f, x; type = Int)
        z = RegionIR.value!(b, K_JL_CALL, RegionIR.Literal(Base.mul_int), y,
                            RegionIR.Literal(1); type = Int)
        zop = RegionIR.def(ir, z).op
        RegionIR.return!(b, z)
    end
    @test rewrite!(ir, RW_RULES; result_type = RW_TYPE) == 1
    @test !RegionIR.isalive(ir, zop)
    # An unresolved callee must never match the literal `nothing`.
    @test rewrite!(ir, RewriteRule[@rewrite nothing(~x) => ~x]; result_type = RW_TYPE) == 0
    # A Julia call requires at least a callee operand.
    ir = RegionIR.IR(Any[])
    @test_throws ArgumentError RegionIR.value!(RegionIR.Builder(ir), K_JL_CALL; type = Int)
end
