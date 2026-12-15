# Compare and hash operations and regions up to the numbering of their handles.

using RegionIR: IR, Op, Region, Builder, Literal, Absent, Token, ROOT, add!, value!, build!,
                if!, loop!, yield!, continue!, break!, return!, region_builders, arguments,
                results, result, regions, region, def, kind, walk, erase!, verify,
                isequivalent, structural_hash, register_kind!, RegionOwner, entry,
                completion, ops

const EQ_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
const EQ_F = register_kind!(:eq, :f; operands = [Symbol("x...")], results = 1,
                            attributes = [:a => Any], summary = EQ_PURE)
# `eq.each` runs its body with one argument per operand and returns what it yields.
const EQ_EACH = register_kind!(:eq, :each; operands = [Symbol("x...")], results = -1,
    regions = [:body],
    owner = RegionOwner(
        entry_successors = (ir, op) -> (entry(only(regions(ir, op))),),
        entry_operands = (ir, op, t) -> 1:length(RegionIR.operands(ir, op)),
        region_successors = (ir, op, r) -> (completion(op),)),
    summary = EQ_PURE)

eq_f(b, xs...; a = 0, type = Int, kwargs...) =
    value!(b, EQ_F, xs...; type, attributes = (; a), kwargs...)
eq_op(ir, v) = def(ir, v).op

# `body(bb, args...)` returns the yielded operands.
function eq_each(body, b::Builder, xs...; types = (Int,), argtypes = map(_ -> Int, xs))
    ir = b.ir
    return build!(b, EQ_EACH, xs...; types, regions = 1, region_args = (argtypes,)) do op
        bb = only(region_builders(b, op))
        yield!(bb, body(bb, arguments(ir, region(ir, op, :body))...)...)
    end
end

# `x * 2 + y` for each pair, summed in a loop that stops at a bound. With `shuffle`, create
# and erase operations first and fill the regions in another order so the IDs differ.
function eq_sample(; shuffle::Bool = false, lit = 2, T = Int, attr = 0, swap::Bool = false,
                   bound = Literal(10), carry = Int, extra::Bool = false, flags = nothing)
    ir = IR(Any[Nothing, T, T])
    _, x, y = arguments(ir, ROOT)
    b = Builder(ir)
    RegionIR.batch!(ir) do
        if shuffle
            junk = [add!(b, EQ_F, x; types = (Int,), attributes = (; a = k)) for k in 1:3]
            foreach(op -> erase!(ir, op), junk)
        end
        lp = add!(b, RegionIR.K_LOOP, Literal(0), Literal(0); types = (Int,), regions = 1,
                  region_args = ((Int, carry),))
        body = region(ir, lp, :body)
        i, acc = arguments(ir, body)
        bb = Builder(ir, body)
        shuffle && return!(b, result(ir, lp))
        lt = eq_f(bb, i, bound; type = Bool)
        iff = add!(bb, RegionIR.K_IF, lt; regions = 2)
        t, e = region_builders(bb, iff)
        function then!()
            xs = swap ? (y, x) : (x, y)
            each = eq_each(t, xs...; argtypes = (T, T)) do tb, u, v
                (eq_f(tb, eq_f(tb, u, Literal(lit); a = attr, flags), v),)
            end
            extra && eq_f(t, x)
            continue!(t, lp, eq_f(t, i, Literal(1)), eq_f(t, acc, result(ir, each)))
        end
        else!() = break!(e, lp, acc)
        shuffle ? (else!(); then!()) : (then!(); else!())
        RegionIR.unreachable!(bb)
        shuffle || return!(b, result(ir, lp))
    end
    return ir
end

eq_ops(ir, k) = (out = Op[]; walk(op -> kind(ir, op) == k && push!(out, op), ir); out)

@testset "structural equivalence" begin

@testset "the same function in two IRs" begin
    a, b = eq_sample(), eq_sample(; shuffle = true)
    @test RegionIR.nops(a) != RegionIR.nops(b)
    @test only(eq_ops(a, RegionIR.K_LOOP)) != only(eq_ops(b, RegionIR.K_LOOP))
    @test isequivalent(a, b) && isequivalent(b, a)
    @test isequivalent(a, ROOT, b, ROOT) && isequivalent(a, ROOT, ROOT)
    @test structural_hash(a) == structural_hash(b) == structural_hash(a, ROOT)
    @test structural_hash(a, ROOT, UInt(1)) == structural_hash(b, ROOT, UInt(1)) !=
          structural_hash(a)
    # The loops and their bodies correspond too, and their uses of the arguments pair up.
    la, lb = only(eq_ops(a, RegionIR.K_LOOP)), only(eq_ops(b, RegionIR.K_LOOP))
    @test isequivalent(a, la, b, lb) && structural_hash(a, la) == structural_hash(b, lb)
    ra, rb = region(a, la, :body), region(b, lb, :body)
    @test isequivalent(a, ra, b, rb) && structural_hash(a, ra) == structural_hash(b, rb)
    @test structural_hash(a, la) != structural_hash(a, ra) != structural_hash(a)
    @test !isequivalent(a, ra, b, ROOT)
    # Flags describe an operation without being part of it.
    flagged = eq_sample(; flags = 33)
    @test any(op -> RegionIR.flags(flagged, op) != 0, eq_ops(flagged, EQ_F))
    @test isequivalent(a, flagged) && structural_hash(a) == structural_hash(flagged)
end

@testset "what makes two functions differ" begin
    a = eq_sample()
    for (what, other) in (
            ("a literal of another type", eq_sample(; lit = 2.0)),
            ("a literal", eq_sample(; lit = 3)),
            ("an argument type", eq_sample(; T = Int32)),
            ("an attribute", eq_sample(; attr = 1)),
            ("an attribute of another type", eq_sample(; attr = 0.0)),
            ("the order of operands", eq_sample(; swap = true)),
            ("a binding for a literal", eq_sample(; bound = GlobalRef(Base, :pi))),
            ("an absent operand", eq_sample(; bound = Absent())),
            ("the type of a region argument", eq_sample(; carry = Integer)),
            ("an extra operation", eq_sample(; extra = true)))
        @testset "$what" begin
            @test !isequivalent(a, other) && !isequivalent(other, a)
            @test structural_hash(a) != structural_hash(other)
        end
    end
    # Data matches by `===`. Equal strings and tuples match, a mutable object only itself.
    v = [1, 2]
    @test isequivalent(eq_sample(; lit = "ab", attr = (1, 2.0)),
                       eq_sample(; lit = "a" * "b", attr = (1, 2.0)))
    @test structural_hash(eq_sample(; lit = "ab")) == structural_hash(eq_sample(; lit = "a" * "b"))
    @test isequivalent(eq_sample(; lit = v, attr = v), eq_sample(; lit = v, attr = v))
    @test structural_hash(eq_sample(; lit = v)) == structural_hash(eq_sample(; lit = v))
    @test !isequivalent(eq_sample(; lit = v), eq_sample(; lit = copy(v)))
    @test !isequivalent(eq_sample(; attr = v), eq_sample(; attr = copy(v)))
    @test isequivalent(eq_sample(; bound = GlobalRef(Base, :pi)),
                       eq_sample(; bound = GlobalRef(Base, :pi), shuffle = true))
    @test !isequivalent(eq_sample(; bound = GlobalRef(Base, :pi)),
                        eq_sample(; bound = GlobalRef(Core, :pi)))
    @test structural_hash(eq_sample(; bound = GlobalRef(Base, :pi))) !=
          structural_hash(eq_sample(; bound = GlobalRef(Base, :e)))
end

# Build `f(x)` twice in a region and return the operations that define the two results.
function eq_twins(make)
    ir = IR(Any[Int, Int, Float64])
    b = Builder(ir)
    vs = make(ir, b, arguments(ir, ROOT)...)
    return!(b, vs[end])
    verify(ir)
    return ir, map(v -> eq_op(ir, v), vs)
end

@testset "values defined outside" begin
    # Within one IR the two operations must read the same values.
    ir, (p, q, r, s) = eq_twins() do ir, b, x, y, z
        (eq_f(b, x, y), eq_f(b, x, y), eq_f(b, y, x), eq_f(b, x, z))
    end
    @test isequivalent(ir, p, q) && isequivalent(ir, p, p)
    @test !isequivalent(ir, p, r) && !isequivalent(ir, p, s)
    # The second form pairs them, here `x` with `y` and `y` with `x`.
    @test isequivalent(ir, p, ir, r) && structural_hash(ir, p) == structural_hash(ir, r)
    # Paired values have one type.
    @test !isequivalent(ir, p, ir, s) && structural_hash(ir, p) != structural_hash(ir, s)
    # The pairing is one to one in both directions.
    ir, (p, q) = eq_twins() do ir, b, x, y, z
        (eq_f(b, x, x), eq_f(b, x, y))
    end
    @test !isequivalent(ir, p, ir, q) && !isequivalent(ir, q, ir, p)
    @test structural_hash(ir, p) != structural_hash(ir, q)
    # A value defined inside one fragment cannot stand for an outside value of the other.
    ir, (p, q) = eq_twins() do ir, b, x, y, z
        e1 = eq_each(b, x) do bb, u
            (eq_f(bb, u, u),)
        end
        e2 = eq_each(b, x) do bb, u
            (eq_f(bb, u, x),)
        end
        (result(ir, e1), result(ir, e2))
    end
    @test !isequivalent(ir, p, q) && !isequivalent(ir, p, ir, q)
    @test structural_hash(ir, p) != structural_hash(ir, q)
    @test !isequivalent(ir, region(ir, p, :body), region(ir, q, :body))
    # Across two IRs the arguments of the compared regions are defined inside.
    ir2, (p2,) = eq_twins() do ir, b, x, y, z
        e1 = eq_each(b, y) do bb, u
            (eq_f(bb, u, u),)
        end
        (result(ir, e1),)
    end
    @test isequivalent(ir, p, ir2, p2) && structural_hash(ir, p) == structural_hash(ir2, p2)
    @test isequivalent(ir, region(ir, p, :body), ir2, region(ir2, p2, :body))
    @test_throws ArgumentError isequivalent(ir, p, Op(1000))
    @test_throws ArgumentError structural_hash(ir, Region(1000))
end

@testset "nesting, edges and tokens" begin
    # The same operations in the same order, nested differently.
    function nest(inside::Bool)
        ir = IR(Any[Int])
        x, = arguments(ir, ROOT)
        b = Builder(ir)
        e = eq_each(b, x; types = ()) do bb, u
            eq_f(bb, u)
            inside && eq_f(bb, u)
            ()
        end
        inside || eq_f(b, x)
        return!(b, x)
        return ir
    end
    @test !isequivalent(nest(true), nest(false))
    @test structural_hash(nest(true)) != structural_hash(nest(false))

    # A `break` completes the inner or the outer of two nested blocks.
    function exits(outer::Bool, n::Int = 1)
        ir = IR(Any[Int])
        x, = arguments(ir, ROOT)
        b = Builder(ir)
        local inner
        blk = block!(b; types = fill(Int, n)) do b1, o1
            inner = block!(b1; types = fill(Int, n)) do b2, o2
                break!(b2, outer ? o1 : o2, fill(x, n)...)
            end
            yield!(b1, results(ir, inner)...)
        end
        return!(b, results(ir, blk)[1])
        verify(ir)
        return ir, inner
    end
    (o1, i1), (o2, i2), (o3, _) = exits(true), exits(true), exits(false)
    @test isequivalent(o1, o2) && !isequivalent(o1, o3)
    @test structural_hash(o1) == structural_hash(o2) != structural_hash(o3)
    @test !isequivalent(o1, exits(true, 2)[1])
    # The outer block is outside the inner one. Two IRs pair it. One IR names it.
    @test isequivalent(o1, i1, o2, i2) && isequivalent(o1, i1, i1)
    @test structural_hash(o1, i1) == structural_hash(o2, i2)

    # A token names an operation inside the fragment or outside it.
    function named(k::Int)
        ir = IR(Any[Int])
        x, = arguments(ir, ROOT)
        b = Builder(ir)
        vs = [eq_f(b, x; a = i) for i in 1:2]
        each = eq_each(b, x; types = ()) do bb, u
            w = eq_f(bb, u)
            add!(bb, K_TEST_REF, Token(eq_op(ir, k == 0 ? w : vs[k])))
            ()
        end
        return!(b, x)
        return ir, each
    end
    (n1, e1), (n2, _), (n3, e3), (n0, e0) = named(1), named(1), named(2), named(0)
    @test isequivalent(n1, n2) && !isequivalent(n1, n3) && !isequivalent(n1, n0)
    @test structural_hash(n1) == structural_hash(n2) != structural_hash(n3)
    @test structural_hash(n1) != structural_hash(n0)
    @test isequivalent(n1, e1, n3, e3) && !isequivalent(n1, e1, n0, e0)
    @test structural_hash(n1, e1) == structural_hash(n3, e3) != structural_hash(n0, e0)
end

eq_poly(x::Int, n::Int) = (s = 0; for i in 1:n; s += i > x ? 2i : x; end; s)
eq_poly2(x::Int, n::Int) = (s = 0; for i in 1:n; s += i > x ? 3i : x; end; s)

@testset "imported Julia IR" begin
    for profile in (:cfg, :exits, :single_exit)
        a, _ = only(RegionIR.code_structured(eq_poly, (Int, Int); profile))
        b, _ = only(RegionIR.code_structured(eq_poly, (Int, Int); profile))
        c, _ = only(RegionIR.code_structured(eq_poly2, (Int, Int); profile))
        @test isequivalent(a, b) && structural_hash(a) == structural_hash(b)
        @test !isequivalent(a, c) && structural_hash(a) != structural_hash(c)
        # The functions also differ below the root, whose first argument is their type.
        @test length(collect(ops(a, ROOT))) == length(collect(ops(c, ROOT)))
        @test !all(((x, y),) -> isequivalent(a, x, c, y), zip(ops(a, ROOT), ops(c, ROOT)))
        # Source locations and inference facts do not enter.
        RegionIR.walk(op -> b.op_loc[op.id] = RegionIR.NO_LOC, b)
        RegionIR.walk(op -> foreach(v -> RegionIR.redefined!(b, v), results(b, op)), b)
        @test isequivalent(a, b) && structural_hash(a) == structural_hash(b)
    end
end

end
