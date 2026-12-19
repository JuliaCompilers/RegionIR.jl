# Structural equivalence, structural hashing and the merging of owners by `cse!`.

using RegionIR: IR, Op, Builder, operands, OperandRole, value!, add!, build!, if!, loop!, yield!, break!, return!,
                region_builders, arguments, regions, results, result, def, isalive, kind,
                register_kind!, RegionOwner, Literal, ROOT, entry, completion, isentry,
                entry_region, isequivalent, structural_hash, cse!, verify, erase!, K_IF,
                K_LOOP

const EQ_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
const EQ_F = register_kind!(:eq, :f; operands = [Symbol("x...")], results = 1,
                            summary = EQ_PURE)
const EQ_ATTR = register_kind!(:eq, :attr; operands = [Symbol("x...")], results = 1,
                               attributes = [:a => Any], summary = EQ_PURE)
# A token user without effects, so that only the token keeps `cse!` from merging.
const EQ_REF = register_kind!(:eq, :ref; operands = [OperandRole(:of; token = true)],
                              summary = EQ_PURE)
const EQ_LOAD = register_kind!(:eq, :load; operands = [Symbol("x...")], results = 1,
    summary = (; removable = true, speculatable = true, repeatable = true, memory = :read))

# Owners that apply their regions to their operands, with every region argument produced
# by the owner itself, as in an elementwise map.
eq_owner() = RegionOwner(
    entry_successors = (ir, op) -> Tuple(entry(r) for r in regions(ir, op)),
    produced = (ir, op, t) ->
        isentry(t) ? (1:length(arguments(ir, entry_region(t)))) : (),
    region_successors = (ir, op, r) -> (completion(op),))
const EQ_MAP = register_kind!(:eq, :map; operands = [Symbol("args...")], results = 1,
                              regions = -1, owner = eq_owner(), summary = EQ_PURE)
# Each evaluation of `eq.fresh` gives a different result, whatever its body computes.
const EQ_FRESH = register_kind!(:eq, :fresh; operands = [Symbol("args...")], results = 1,
                                regions = -1, owner = eq_owner(),
                                summary = (; EQ_PURE..., repeatable = false))

# Build `kind(operands) { ^(args): yield f(args..., c) }` with one region per entry of
# `region_args`. Without `use_args`, each region yields `f(c)`.
function eq_map!(b::Builder, operands...; kind = EQ_MAP, type = Int, c = 1,
                 region_args = ((Int,),), flags = nothing, use_args = true)
    ir = b.ir
    op = build!(b, kind, operands...; types = (type,), regions = length(region_args),
                region_args, flags) do op
        for (rb, r) in zip(region_builders(b, op), regions(ir, op))
            args = use_args ? arguments(ir, r) : ()
            yield!(rb, value!(rb, EQ_F, args..., Literal(c); type))
        end
    end
    return op
end

function eq_ir(f, argtypes = Any[Int, Int])
    ir = IR(argtypes)
    RegionIR.batch!(() -> f(ir, Builder(ir), arguments(ir, ROOT)), ir)
    verify(ir)
    return ir
end

struct EqReal <: Real
    x::Int
end

eq_count(ir, k) = count(op -> kind(ir, op) == k, all_ops(ir))

# Equivalent operations hash the same. Check it wherever the tests expect equivalence.
function eq_equivalent(ir, a, b)
    e = isequivalent(ir, a, b)
    e && @test structural_hash(ir, a) == structural_hash(ir, b)
    @test isequivalent(ir, b, a) == e
    return e
end

@testset "structural equivalence" begin
    local m1, m2, m3, m4, m5, m6
    ir = eq_ir() do ir, b, (x, y)
        m1 = eq_map!(b, x)
        m2 = eq_map!(b, x)
        m3 = eq_map!(b, y)                                       # another operand
        m4 = eq_map!(b, x; c = 1.0)                              # `1.0 !== 1`
        m5 = eq_map!(b, x; flags = 4)
        m6 = eq_map!(b, x; type = Integer)
        return!(b, result(ir, m1))
    end
    @test eq_equivalent(ir, m1, m1)
    @test eq_equivalent(ir, m1, m2)
    @test !eq_equivalent(ir, m1, m3)
    @test !eq_equivalent(ir, m1, m4)
    @test !eq_equivalent(ir, m1, m5)
    @test !eq_equivalent(ir, m1, m6)
    @test structural_hash(ir, m1) != structural_hash(ir, m4)
    @test structural_hash(ir, m1, UInt(1)) != structural_hash(ir, m1)

    # Attributes compare by `===`, so `1` and `1.0` differ although they are `isequal`.
    local as
    ir = eq_ir() do ir, b, (x, y)
        as = [def(ir, value!(b, EQ_ATTR, x; type = Int, attributes = (; a))).op
              for a in (1, 1.0, 1)]
        return!(b, x)
    end
    @test !eq_equivalent(ir, as[1], as[2])
    @test eq_equivalent(ir, as[1], as[3])

    # Region arguments belong to their own region, even if all value types line up.
    local p, q
    ir = eq_ir() do ir, b, (x, y)
        p = eq_map!(b, x; region_args = ((Int,), ()), use_args = false)
        q = eq_map!(b, x; region_args = ((), (Int,)), use_args = false)
        return!(b, x)
    end
    @test !eq_equivalent(ir, p, q)
    @test structural_hash(ir, p) != structural_hash(ir, q)

    # A transfer out of both operations must have the same target. One into them must
    # correspond.
    local i1, i2, i3
    ir = eq_ir() do ir, b, (x, y)
        loop!(b; types = (Int,)) do body, _, lp
            i1 = if!(body, x; types = (Int,)) do t, e, op
                break!(t, lp, x)
                yield!(e, x)
            end
            i2 = if!(body, x; types = (Int,)) do t, e, op
                break!(t, lp, x)
                yield!(e, x)
            end
            i3 = if!(body, x; types = (Int,)) do t, e, op
                break!(t, op, x)
                yield!(e, x)
            end
            break!(body, lp, value!(body, EQ_F, result(ir, i1), result(ir, i2),
                                    result(ir, i3); type = Int))
        end |> lp -> return!(b, result(ir, lp))
    end
    @test eq_equivalent(ir, i1, i2)
    @test !eq_equivalent(ir, i1, i3)
    @test cse!(ir) == 0                     # the `break` leaves both `if`s

    # A cyclic literal hashes by identity.
    cyclic = Any[]
    push!(cyclic, cyclic)
    local c1, c2
    ir = eq_ir() do ir, b, (x, y)
        c1 = value!(b, EQ_F, x, Literal(cyclic); type = Int)
        c2 = value!(b, EQ_F, x, Literal(cyclic); type = Int)
        return!(b, c1)
    end
    @test eq_equivalent(ir, def(ir, c1).op, def(ir, c2).op)
    # Also inside an immutable object, which `hash` would follow.
    pair = :payload => cyclic
    ir = eq_ir() do ir, b, (x, y)
        c1 = value!(b, EQ_F, x, Literal(pair); type = Int)
        c2 = value!(b, EQ_F, x, Literal(pair); type = Int)
        return!(b, c1)
    end
    h = structural_hash(ir)
    @test eq_equivalent(ir, def(ir, c1).op, def(ir, c2).op)
    push!(cyclic, 1)                        # the literal is still the same object
    @test structural_hash(ir) == h
    # `hash` of a `Real` needs `decompose`, which a literal need not have.
    q = EqReal(1)
    ir = eq_ir() do ir, b, (x, y)
        c1 = value!(b, EQ_F, x, Literal(q); type = Int)
        c2 = value!(b, EQ_F, x, Literal(EqReal(1)); type = Int)
        return!(b, c1)
    end
    @test eq_equivalent(ir, def(ir, c1).op, def(ir, c2).op)

    # A token may name an operation that comes later. It must correspond like any other
    # handle, which the numbering before the comparison allows.
    local t1, t2, t3
    ir = eq_ir() do ir, b, (x, y)
        t1, t2, t3 = map((1, 1, 2)) do c
            m = eq_map!(b, x)
            body = only(regions(ir, m))
            named = def(ir, only(operands(ir, RegionIR.terminator(ir, body)))).op
            RegionIR.insert!(ir, RegionIR.at_start(body), EQ_REF,
                             RegionIR.Token(c == 1 ? named : m))
            m
        end
        return!(b, x)
    end
    @test eq_equivalent(ir, t1, t2)
    @test !eq_equivalent(ir, t1, t3)
    @test cse!(ir) == 0                     # a token pins what it names

    # Deeply nested IR, as the verifier allows.
    function nested(depth)
        ir = IR(Any[Int])
        RegionIR.batch!(ir) do
            b = Builder(ir)
            stack = Tuple{Builder, Op}[]
            for _ in 1:depth
                op = add!(b, RegionIR.K_BLOCK; types = (Int,), regions = 1)
                push!(stack, (b, op))
                b = Builder(ir, only(regions(ir, op)))
            end
            yield!(b, only(arguments(ir, ROOT)))
            for i in depth:-1:1
                outer, op = stack[i]
                (i == 1 ? return! : yield!)(outer, result(ir, op))
            end
        end
        return ir
    end
    a, b = nested(50_000), nested(50_000)
    @test isequivalent(a, b)
    @test structural_hash(a) == structural_hash(b)
end

@testset "equivalence of IRs" begin
    function build(ir, b, (x, y); c = 1)
        m = eq_map!(b, eq_map!(b, x; c) |> op -> result(ir, op), y)
        return!(b, result(ir, m))
    end
    a = eq_ir(build)
    # Allocate and erase handles first, so that every ID differs from `a`.
    b = eq_ir() do ir, bld, args
        junk = eq_map!(bld, args[1])
        build(ir, bld, args)
        erase!(ir, junk)
    end
    @test isequivalent(a, b) && isequivalent(b, a)
    @test structural_hash(a) == structural_hash(b)
    @test isequivalent(a, a)
    @test !isequivalent(a, eq_ir((ir, b, args) -> build(ir, b, args; c = 2)))
    @test !isequivalent(a, eq_ir(build, Any[Int, Integer]))
    @test structural_hash(a) != structural_hash(eq_ir(build, Any[Int, Integer]))

    # Values from outside an operation hash by first use, not by number.
    local u, v
    ir = eq_ir() do ir, b, (x, y)
        u = eq_map!(b, x)
        v = eq_map!(b, y)
        return!(b, x)
    end
    @test !isequivalent(ir, u, v)
    @test structural_hash(ir, u) == structural_hash(ir, v)
end

@testset "cse of owners" begin
    # The example of the issue: two equal products, each mapped elementwise.
    local e1, e2
    ir = eq_ir() do ir, b, (x, y)
        e1 = eq_map!(b, value!(b, EQ_F, x, y; type = Int))
        e2 = eq_map!(b, value!(b, EQ_F, x, y; type = Int))
        return!(b, value!(b, EQ_F, result(ir, e1), result(ir, e2); type = Int))
    end
    @test cse!(ir) == 2
    @test isalive(ir, e1) && !isalive(ir, e2)
    @test eq_count(ir, EQ_MAP) == 1
    verify(ir)

    # The contents are eliminated first, so equal owners with internal duplicates merge.
    ir = eq_ir() do ir, b, (x, y)
        is = map(1:2) do _
            if!(b, x; types = (Int,)) do t, e, _
                f1 = value!(t, EQ_F, x; type = Int)
                f2 = value!(t, EQ_F, x; type = Int)
                yield!(t, value!(t, EQ_F, f1, f2; type = Int))
                yield!(e, y)
            end
        end
        return!(b, value!(b, EQ_F, (result(ir, i) for i in is)...; type = Int))
    end
    @test cse!(ir) == 3
    @test eq_count(ir, K_IF) == 1
    verify(ir)

    # An owner is visible only in its region and the regions nested in it.
    ir = eq_ir() do ir, b, (x, y)
        outer = if!(b, y; types = (Int,)) do t, e, _
            yield!(t, result(ir, eq_map!(t, x)))
            yield!(e, result(ir, eq_map!(e, x)))
        end
        return!(b, result(ir, outer))
    end
    @test cse!(ir) == 0

    # Owners that are not repeatable, contents with effects and loops that may not
    # terminate stay.
    for make in (b -> eq_map!(b, arguments(b.ir, ROOT)[1]; kind = EQ_FRESH),
                 b -> build!(b, EQ_MAP, arguments(b.ir, ROOT)[1]; types = (Int,),
                             regions = 1, region_args = ((Int,),)) do op
                     rb = only(region_builders(b, op))
                     arg = only(arguments(b.ir, only(regions(b.ir, op))))
                     yield!(rb, value!(rb, EQ_LOAD, arg; type = Int))
                 end,
                 b -> loop!(b; types = (Int,)) do body, _, lp
                     break!(body, lp, value!(body, EQ_F, arguments(b.ir, ROOT)[1]; type = Int))
                 end)
        ir = eq_ir() do ir, b, args
            o1, o2 = make(b), make(b)
            return!(b, value!(b, EQ_F, result(ir, o1), result(ir, o2); type = Int))
        end
        @test cse!(ir) == 0
        @test count(op -> length(regions(ir, op)) > 0, all_ops(ir)) == 2
    end

    # The layer must accept the earlier result in place of the later one.
    ir = IR(Any[Int, Bool]; ext = fresh_info(Any[Int, Bool]))
    local j1, j2
    RegionIR.batch!(ir) do
        b = Builder(ir)
        x, c = arguments(ir, ROOT)
        js = map(1:2) do _
            if!(b, c; types = (Int,)) do t, e, _
                yield!(t, x)
                yield!(e, Literal(1))
            end
        end
        j1, j2 = js
        return!(b, value!(b, EQ_F, result(ir, j1), result(ir, j2); type = Int))
    end
    ir.ext.lattice[result(ir, j2)] = Core.Const(1)
    @test isequivalent(ir, j1, j2)
    @test cse!(ir) == 0
    ir.ext.lattice[result(ir, j1)] = Core.Const(1)
    @test cse!(ir) == 1

    # A `julia.call` counts as pure only through Julia's semantics: its flags or a proof.
    pure_flags = UInt32(CC.IR_FLAGS_REMOVABLE) | UInt32(CC.IR_FLAG_CONSISTENT)
    function call_maps(ext; f = exp, T = Float64, flags = UInt32(0))
        ir = IR(Any[T]; ext)
        x = only(arguments(ir, ROOT))
        b = Builder(ir)
        ms = map(1:2) do _
            build!(b, EQ_MAP, x; types = (T,), regions = 1, region_args = ((T,),)) do op
                rb = only(region_builders(b, op))
                arg = only(arguments(ir, only(regions(ir, op))))
                yield!(rb, value!(rb, RegionIR.K_JL_CALL, Literal(f), arg; type = T, flags))
            end
        end
        return!(b, value!(b, EQ_F, result(ir, ms[1]), result(ir, ms[2]); type = T))
        verify(ir)
        return cse!(ir)
    end
    @test call_maps(nothing) == 0
    @test call_maps(nothing; flags = pure_flags) == 0
    @test call_maps(fresh_info(Any[Float64])) == 0
    @test call_maps(fresh_info(Any[Float64]); flags = pure_flags) == 1
    @test call_maps(nothing; f = Core.Intrinsics.neg_int, T = Int) == 0
    @test call_maps(fresh_info(Any[Int]); f = Core.Intrinsics.neg_int, T = Int) == 1
end
