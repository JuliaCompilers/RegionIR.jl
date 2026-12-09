using RegionIR: IR, Op, Value, Region, Kind, Use, Edge, Slot, Literal, Absent, Token,
                Builder, add!, value!, if!, loop!, yield!, continue!, break!, return!,
                unreachable!, verify, VerifierError, ROOT, NO_REGION, arguments, operands,
                results, regions, kind, attributes, owner, ops, terminator, def, ResultOf,
                ArgumentOf, type, unpack, literal, globalref, isvalue, isliteral,
                isbinding, isabsent, istoken, value, edges, target, signature, binding,
                incoming, transfers, Transfer, entry, completion, function_exit, isentry,
                entry_successors, region_successors, register_kind!, OperandRole,
                RegionOwner, EXPLICIT, OWNER_DIRECTED, EDGE_BLOCK, EDGE_COMPLETION, @k_str,
                K_IF, K_LOOP, K_BLOCK, K_CFG, K_YIELD, K_BR, K_BREAK, K_CONTINUE, K_RETURN

# Messages of the problems the verifier finds, without throwing.
problems(ir) = [i.message for i in verify(ir; throw=false)]
has_problem(ir, pat) = any(m -> occursin(pat, m), problems(ir))

# sum of 0:n-1 written with a loop, an if, continue and break
function sum_loop()
    ir = IR([Int])
    n, = arguments(ir, ROOT)
    b = Builder(ir)
    lp = loop!(b, Literal(0), Literal(0); types = (Int,)) do body, (i, acc), lp
        lt = value!(body, K_TEST_LT, i, n; type = Bool)
        if!(body, lt) do t, e, _
            continue!(t, lp, value!(t, K_TEST_ADD, i, Literal(1); type = Int),
                      value!(t, K_TEST_ADD, acc, i; type = Int))
            break!(e, lp, acc)
        end
        unreachable!(body)
    end
    return!(b, only(results(ir, lp)))
    return ir, lp
end

# Foreign region owners, registered as a dialect outside `core` would.
const EXT_BAD_EXIT = register_kind!(:ext, :bad_exit; regions = 1,
    owner = RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                        region_successors = (ir, op, r) -> [function_exit]))
const EXT_BAD_FORWARD = register_kind!(:ext, :bad_forward; regions = 1,
    owner = RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                        entry_operands = (ir, op, t) -> [1],
                        region_successors = (ir, op, r) -> [completion(op)]))
const EXT_BAD_PRODUCED = register_kind!(:ext, :bad_produced; operands = [:x], regions = 1,
    owner = RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                        entry_operands = (ir, op, t) -> Int[],
                        produced = (ir, op, t) -> [1, 1],
                        region_successors = (ir, op, r) -> [completion(op)]))
# indices that are not `Int`s
const EXT_BAD_INDEX = register_kind!(:ext, :bad_index; operands = [:x], regions = 1,
    owner = RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                        entry_operands = (ir, op, t) -> (1.0,),
                        region_successors = (ir, op, r) -> [completion(op)]))
# `select2 %c, %a, %b`: runs arm 1 with %a or arm 2 with %b; each arm gets its own operand
const EXT_SELECT2 = register_kind!(:ext, :select2; operands = [:cond, :a, :b], results = 1,
    regions = 2,
    owner = RegionOwner(entry_successors = (ir, op) -> [entry(r) for r in regions(ir, op)],
                        entry_operands = (ir, op, t) -> t == entry(regions(ir, op)[1]) ? [2] : [3],
                        region_successors = (ir, op, r) -> [completion(op)]))
# `for %lb, %ub, %init...`: the body gets the induction variable, produced by the loop,
# and the carries; its yield runs the next iteration or completes the loop with them.
# Entering may skip the body, completing with the initial carries.
const EXT_FOR = register_kind!(:ext, :for; operands = [:lb, :ub, Symbol("init...")],
    results = -1, regions = 1,
    owner = RegionOwner(
        entry_successors = (ir, op) -> [entry(only(regions(ir, op))), completion(op)],
        entry_operands = (ir, op, t) -> 3:length(operands(ir, op)),
        produced = (ir, op, t) -> isentry(t) ? [1] : Int[],
        region_successors = (ir, op, r) -> [entry(r), completion(op)]))
# `while %init...`: the before region computes a condition and forwards a payload to the
# after region or to the results; the after region yields the next before arguments.
const EXT_WHILE = register_kind!(:ext, :while; operands = [Symbol("init...")], results = -1,
    regions = 2,
    owner = RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[1])],
        entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
        region_successors = (ir, op, r) -> r == regions(ir, op)[1] ?
            [entry(regions(ir, op)[2]), completion(op)] : [entry(regions(ir, op)[1])]))
const EXT_CONDITION = register_kind!(:ext, :condition;
    operands = [:cond, Symbol("payload...")], terminator = OWNER_DIRECTED, forwarded = 2)

struct HoldsValue; v::Any; end
mutable struct Chain; next::Any; end
struct HoldsBits; v::Value; end

@testset "core" begin

@testset "handles and kinds" begin
    @test k"core.if" === K_IF
    @test Kind("test.add") === K_TEST_ADD
    @test Kind(:core, :loop) === K_LOOP
    @test sprint(show, K_IF) == "core.if"
    # registering the same description again is a no-op
    @test register_kind!(:test, :add; operands = [:lhs, :rhs], results = 1,
                         summary = TestSupport.TEST_PURE) === K_TEST_ADD
    @test_throws ErrorException register_kind!(:test, :add; operands = [:lhs, :rhs], results = 1)
    @test_throws ErrorException register_kind!(:test, :add; operands = [:x], results = 1)
    @test_throws ErrorException register_kind!(:test, :add; operands = [:lhs, :rhs],
                                               results = 1, summary = TestSupport.TEST_PURE,
                                               check = (ir, op) -> String[])
    # exits are sealed in core
    @test_throws ErrorException register_kind!(:ext, :jump; terminator = EXPLICIT,
                                               edges = [EDGE_COMPLETION])
    # a kind with regions describes them
    @test_throws ErrorException register_kind!(:ext, :region_op; regions = 1)
    # a variadic role comes last
    @test_throws ErrorException register_kind!(:ext, :bad; operands = [Symbol("a..."), :b])
    # an owner-directed terminator forwards values, never tokens
    @test_throws ErrorException register_kind!(:ext, :bad_yield; terminator = OWNER_DIRECTED,
                                               operands = [OperandRole(:t; token = true)])
    @test_throws ErrorException register_kind!(:ext, :bad_yield; terminator = OWNER_DIRECTED,
                                               operands = [:x], forwarded = 0)
    # the names of a kind's operand roles differ, and so do those of its regions
    @test_throws ErrorException register_kind!(:ext, :twice; operands = [:a, Symbol("a...")])
    @test_throws ErrorException register_kind!(:ext, :twice; regions = [:r, :r],
                                               owner = RegionIR.RegionOwner(
                                                   entry_successors = (ir, op) -> ()))
end

@testset "parts by role" begin
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    iff = if!(b, c; types = (Int,)) do t, e, _
        yield!(t, x)
        yield!(e, Literal(1))
    end
    lp = loop!(b, x, Literal(2); types = (Int,)) do body, (i, j), lp
        break!(body, lp, i)
    end
    return!(b, only(results(ir, lp)))
    @test RegionIR.operand(ir, iff, :cond) == c
    @test RegionIR.region(ir, iff, :then) == regions(ir, iff)[1]
    @test RegionIR.region(ir, iff, :else) == regions(ir, iff)[2]
    @test operands(ir, lp, :init) == [x, Literal(2)]
    @test RegionIR.region(ir, lp, :body) == only(regions(ir, lp))
    @test RegionIR.operand(ir, terminator(ir, ROOT), :value) == only(results(ir, lp))
    @test isempty(operands(ir, terminator(ir, RegionIR.region(ir, iff, :else)), :values)[2:end])
    # a name the kind does not have, a variadic role as one operand and the reverse
    @test_throws ArgumentError RegionIR.operand(ir, iff, :upper)
    @test_throws ArgumentError RegionIR.region(ir, lp, :then)
    @test_throws ArgumentError RegionIR.operand(ir, lp, :init)
    @test_throws ArgumentError operands(ir, iff, :cond)
    # optional named regions: a try has a body and may have a handler, which only one
    # that has it can be asked for
    for n in (0, 3)
        @test_throws ArgumentError add!(Builder(IR([Int])), RegionIR.K_TRY; regions = n)
    end
    for n in (1, 2)
        ir = IR([Int])
        b = Builder(ir)
        t = add!(b, RegionIR.K_TRY; regions = n)
        foreach(r -> yield!(Builder(ir, r)), regions(ir, t))
        return!(b, arguments(ir, ROOT)[1])
        @test isempty(problems(ir))
        @test RegionIR.region(ir, t, :body) == regions(ir, t)[1]
        if n == 2
            @test RegionIR.region(ir, t, :handler) == regions(ir, t)[2]
        else
            @test_throws ArgumentError RegionIR.region(ir, t, :handler)
        end
    end
    @test_throws ErrorException register_kind!(:ext, :opt; regions = 2, min_regions = 1,
                                               owner = RegionIR.RegionOwner(
                                                   entry_successors = (ir, op) -> ()))
    @test_throws ErrorException register_kind!(:ext, :opt; regions = [:a], min_regions = 2,
                                               owner = RegionIR.RegionOwner(
                                                   entry_successors = (ir, op) -> ()))
end

@testset "construction and reading" begin
    ir, lp = sum_loop()
    @test isempty(problems(ir))
    @test kind(ir, lp) === K_LOOP
    body = only(regions(ir, lp))
    @test owner(ir, body) == lp
    @test owner(ir, ROOT) === nothing
    @test RegionIR.parent(ir, lp) == ROOT
    i, acc = arguments(ir, body)
    @test def(ir, i) == ArgumentOf(body, 1)
    @test def(ir, only(results(ir, lp))) == ResultOf(lp, 1)
    @test type(ir, acc) === Int
    @test [kind(ir, op) for op in ops(ir, ROOT)] == [K_LOOP, K_RETURN]
    @test kind(ir, terminator(ir, body)) === k"core.unreachable"
    # operands in their public spelling
    init = operands(ir, lp)
    @test all(Base.Fix2(isa, Literal), init)
    @test init[1] == Literal(0)
    @test init[2].value === 0
    ret = terminator(ir, ROOT)
    @test only(operands(ir, ret)) == only(results(ir, lp))
    @test RegionIR.operand(ir, Use(ret, 1)) == only(results(ir, lp))
    # one closed union, inferred; what is read can be handed back to an edit
    @test eltype(init) == Union{Value, Literal, GlobalRef, Absent, Token}
    @test (@inferred Union{Value, Literal, GlobalRef, Absent, Token} init[2]) == Literal(0)
    @test operands(ir, RegionIR.insert!(ir, RegionIR.before(lp), K_TEST_ADD, init...;
                                        types = (Int,))) == init

    # literals are interned by ===, never confused with values or each other
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    s = value!(b, K_TEST_ADD, Literal(1), Literal(1.0); type = Any)
    t = value!(b, K_TEST_ADD, Literal(Core.SSAValue(1)), Literal(GlobalRef(Base, :sin)))
    u = value!(b, K_TEST_ADD, GlobalRef(Base, :sin), Absent())
    return!(b, u)
    @test isempty(problems(ir))
    a1, a2 = operands(ir, def(ir, s).op)
    @test a1.value === 1 && a2.value === 1.0
    q1, q2 = operands(ir, def(ir, t).op)
    @test q1 isa Literal && q1.value === Core.SSAValue(1)
    @test q2 isa Literal && q2.value === GlobalRef(Base, :sin)
    g, ab = operands(ir, def(ir, u).op)
    @test g isa GlobalRef && g === GlobalRef(Base, :sin)
    @test ab isa Absent
    # a stray SSAValue is not silently taken as a literal
    @test_throws ArgumentError add!(b, K_TEST_ADD, Core.SSAValue(1), x; types = (Int,))
    @test_throws ArgumentError add!(b, K_TEST_ADD, 1, x; types = (Int,))

    # an edge pairs its target with its arguments as a tuple, a pair or a vector, and
    # operands, types and edges come as tuples or vectors
    for edge in ((function_exit, ()), function_exit => [], Any[function_exit, ()],
                 Union{RegionIR.Target, Tuple{}}[function_exit, ()])
        ir = IR([Int])
        x, = arguments(ir, ROOT)
        b = Builder(ir)
        y = value!(b, K_TEST_ADD, [x, Literal(1)]...; type = Int)
        add!(b, K_RETURN, y; edges = [edge])
        @test isempty(problems(ir))
    end
    @test_throws ArgumentError add!(Builder(IR([Int])), K_RETURN, Literal(1);
                                    edges = [(1, ())])
    @test_throws ArgumentError add!(Builder(IR([Int])), K_TEST_EFFECT, Literal(1);
                                    flags = 1.0)
end

@testset "multiple results and attributes" begin
    ir = IR([Int, Int])
    x, y = arguments(ir, ROOT)
    b = Builder(ir)
    p = add!(b, K_TEST_PAIR, x, y; types = (Int, Float64))
    r1, r2 = results(ir, p)
    @test def(ir, r2) == ResultOf(p, 2)
    @test type(ir, r2) === Float64
    sc = add!(b, K_TEST_SCALE, r1; types = (Int,), attributes = (; factor = 3))
    @test attributes(ir, sc) == (; factor = 3)
    return!(b, only(results(ir, sc)))
    @test isempty(problems(ir))
    # attributes are checked against the kind
    @test_throws ArgumentError add!(b, K_TEST_SCALE, x; types = (Int,))
    @test_throws ArgumentError add!(b, K_TEST_SCALE, x; types = (Int,),
                                    attributes = (; factor = 1.5))
    @test_throws ArgumentError add!(b, K_TEST_SCALE, x; types = (Int,),
                                    attributes = (; factor = 1, extra = 2))
    # schema arity
    @test_throws ArgumentError add!(b, K_TEST_ADD, x; types = (Int,))
    @test_throws ArgumentError add!(b, K_TEST_ADD, x, y; types = (Int, Int))
    @test_throws ArgumentError add!(b, K_IF, x; types = (), regions = 1)
end

@testset "an embedded value fails to register or build" begin
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    @test_throws ArgumentError add!(b, K_TEST_ADD, Literal((x, 1)), x; types = (Int,))
    @test_throws ArgumentError add!(b, K_TEST_ADD, Literal([x]), x; types = (Int,))
    k = register_kind!(:ext, :holder; operands = [:x], results = 1,
                       attributes = [:payload => Any])
    @test_throws ArgumentError add!(b, k, x; types = (Int,),
                                    attributes = (; payload = (1, x)))
    @test_throws ArgumentError add!(b, k, x; types = (Int,),
                                    attributes = (; payload = Op(1)))
    # nothing was half-created by the failed attempts
    n = RegionIR.nops(ir)
    add!(b, k, x; types = (Int,), attributes = (; payload = (1, :x)))
    @test RegionIR.nops(ir) == n + 1
end

@testset "tokens" begin
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    e = add!(b, K_TEST_EFFECT, x)
    r = add!(b, K_TEST_REF, Token(e))
    @test only(operands(ir, r)) isa Token
    @test only(operands(ir, r)) == Token(e)
    return!(b, x)
    @test isempty(problems(ir))
    @test_throws ArgumentError add!(b, K_TEST_REF, x)
    @test_throws ArgumentError add!(b, K_TEST_EFFECT, Token(e))
end

@testset "control: edges, signatures, incoming" begin
    ir, lp = sum_loop()
    body = only(regions(ir, lp))
    ifop = first(o for o in ops(ir, body) if kind(ir, o) === K_IF)
    then_r, else_r = regions(ir, ifop)
    cont = terminator(ir, then_r)
    brk = terminator(ir, else_r)
    @test target(ir, only(edges(ir, cont))) == entry(body)
    @test target(ir, only(edges(ir, brk))) == completion(lp)
    @test length(arguments(ir, only(edges(ir, cont)))) == 2
    @test collect(signature(ir, entry(body))) == collect(arguments(ir, body))
    @test collect(signature(ir, completion(lp))) == collect(results(ir, lp))
    @test isempty(signature(ir, function_exit))
    @test collect(entry_successors(ir, lp)) == [entry(body)]
    @test collect(entry_successors(ir, ifop)) == [entry(then_r), entry(else_r)]
    @test collect(region_successors(ir, ifop, then_r)) == [completion(ifop)]
    @test isempty(region_successors(ir, lp, body))
    # the operation a target belongs to; none for the function's entry and exit
    @test owner(ir, entry(body)) == lp && owner(ir, completion(lp)) == lp
    @test owner(ir, completion(ifop)) == ifop && owner(ir, entry(else_r)) == ifop
    @test owner(ir, entry(ROOT)) === nothing && owner(ir, function_exit) === nothing
    # where a value is defined: an argument in its region, a result where its operation is
    i, acc = arguments(ir, body)
    @test RegionIR.def_region(ir, i) == body && RegionIR.def_region(ir, arguments(ir, ROOT)[1]) == ROOT
    @test RegionIR.def_region(ir, only(results(ir, lp))) == ROOT
    @test RegionIR.def_region(ir, arguments(ir, only(edges(ir, cont)))[1]) == then_r
    # an edge the terminator does not have has no arguments
    @test_throws BoundsError arguments(ir, Edge(cont, 2))
    @test_throws BoundsError arguments(ir, Edge(terminator(ir, body), 1))

    # the loop body is entered by the loop itself and by the continue
    inc = incoming(ir, entry(body))
    @test length(inc) == 2
    @test inc[1].source == lp
    @test inc[1].inputs == [Use(lp, 1), Use(lp, 2)]
    @test inc[2].source == only(edges(ir, cont))
    @test inc[2].inputs == [Use(cont, 1), Use(cont, 2)]
    # the loop completes only through the break
    inc = incoming(ir, completion(lp))
    @test length(inc) == 1 && inc[1].source == only(edges(ir, brk))
    # an if's arms are entered by the if, with nothing forwarded
    @test incoming(ir, entry(then_r)) == [Transfer(ifop, entry(then_r), Union{Use, Nothing}[])]
    @test length(incoming(ir, function_exit)) == 1
    # all of them in one walk, those without slots included
    ret = terminator(ir, ROOT)
    @test transfers(ir) == [
        Transfer(lp, entry(body), Union{Use, Nothing}[Use(lp, 1), Use(lp, 2)]),
        Transfer(ifop, entry(then_r), Union{Use, Nothing}[]),
        Transfer(ifop, entry(else_r), Union{Use, Nothing}[]),
        Transfer(only(edges(ir, cont)), entry(body), Union{Use, Nothing}[Use(cont, 1), Use(cont, 2)]),
        Transfer(only(edges(ir, brk)), completion(lp), Union{Use, Nothing}[Use(brk, 1)]),
        Transfer(only(edges(ir, ret)), function_exit, Union{Use, Nothing}[])]
    # an operation that owns no regions completes when it ran: nothing transfers there
    @test isempty(incoming(ir, completion(first(ops(ir, body)))))
    # the operation each transfer leaves from, and the operands it passes, per value bound
    @test [RegionIR.source_op(tr) for tr in transfers(ir)] == [lp, ifop, ifop, cont, brk, ret]
    tr = transfers(ir)[4]
    @test [RegionIR.operand(ir, u) for u in tr.inputs] ==
          collect(arguments(ir, only(edges(ir, cont))))
    @test length(signature(ir, tr.target)) == length(tr.inputs)
    # the edges of an explicit terminator, their targets and signatures: no allocation
    reads(ir, t) = (n = 0; for e in edges(ir, t); n += length(signature(ir, target(ir, e))); end; n)
    reads(ir, cont)
    @test (@allocated reads(ir, cont)) == 0

    # an arm that leaves early contributes nothing to the if's results
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    ifop = if!(b, c; types = (Int,)) do t, e, _
        return!(t, x)
        yield!(e, Literal(1))
    end
    return!(b, only(results(ir, ifop)))
    @test isempty(problems(ir))
    inc = incoming(ir, completion(ifop))
    @test length(inc) == 1
    @test inc[1].source == only(edges(ir, terminator(ir, regions(ir, ifop)[2])))
    # a yield's edge targets its owner's completion
    y = terminator(ir, regions(ir, ifop)[2])
    @test target(ir, only(edges(ir, y))) == completion(ifop)
end

@testset "a multi-level break and a labelled block" begin
    # block { loop { if c { break block(x) } else { continue } } } : the break leaves two
    # operations at once
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    blk = block!(b; types = (Int,)) do body, blk
        loop!(body) do lb, _, lp
            if!(lb, c) do t, e, _
                break!(t, blk, x)
                continue!(e, lp)
            end
            unreachable!(lb)
        end
        unreachable!(body)
    end
    return!(b, only(results(ir, blk)))
    @test isempty(problems(ir))
    @test length(incoming(ir, completion(blk))) == 1
end

@testset "cfg islands" begin unchecked() do
    # a diamond whose join block takes an argument, and a loop back to block 2
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[], Type[], Type[Int]]; types = (Int,)) do (b1, b2, b3, b4), cfg
        r1, r2, r3, r4 = regions(ir, cfg)
        y = value!(b1, K_TEST_ADD, x, Literal(1); type = Int)
        condbr!(b1, c, r2 => (), r3 => ())
        br!(b2, r4, y)
        z = value!(b3, K_TEST_MUL, y, Literal(2); type = Int)
        br!(b3, r4, z)
        w = only(arguments(ir, r4))
        yield!(b4, value!(b4, K_TEST_ADD, w, y; type = Int))
    end
    return!(b, only(results(ir, cfg)))
    @test isempty(problems(ir))
    r1, r2, r3, r4 = regions(ir, cfg)
    @test length(incoming(ir, entry(r4))) == 2

    # both edges of a branch to one block: two transfers
    ir = IR([Bool])
    c, = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[]]) do (b1, b2), cfg
        r2 = regions(ir, cfg)[2]
        condbr!(b1, c, r2 => (), r2 => ())
        yield!(b2)
    end
    unreachable!(b)
    @test isempty(problems(ir))
    r1, r2 = regions(ir, cfg)
    cb = terminator(ir, r1)
    @test filter(tr -> tr.target == entry(r2), transfers(ir)) == incoming(ir, entry(r2)) ==
          [Transfer(Edge(cb, 1), entry(r2), Union{Use, Nothing}[]),
           Transfer(Edge(cb, 2), entry(r2), Union{Use, Nothing}[])]
    @test incoming(ir, entry(r1)) == [Transfer(cfg, entry(r1), Union{Use, Nothing}[])]

    # the entry block takes the island's operands, and may be branched back to
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[Int], Type[]], x) do (b1, b2), cfg
        r1, r2 = regions(ir, cfg)
        i = only(arguments(ir, r1))
        c = value!(b1, K_TEST_LT, i, Literal(10); type = Bool)
        condbr!(b1, c, r1 => (value!(b1, K_TEST_ADD, i, Literal(1); type = Int),), r2 => ())
        yield!(b2)
    end
    unreachable!(b)
    @test isempty(problems(ir))
    r1 = first(regions(ir, cfg))
    inc = incoming(ir, entry(r1))
    @test inc[1] == Transfer(cfg, entry(r1), Union{Use, Nothing}[Use(cfg, 1)])
    @test length(inc) == 2
    # and the arity is checked
    ir = IR([Int])
    b = Builder(ir)
    cfg!(b, [Type[Int]]) do (b1,), _
        yield!(b1)
    end
    unreachable!(b)
    @test has_problem(ir, "forwards 0 values on entry")

    # a value from a sibling block that does not dominate the use
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    cfg!(b, [Type[], Type[], Type[], Type[]]; types = ()) do (b1, b2, b3, b4), cfg
        r1, r2, r3, r4 = regions(ir, cfg)
        condbr!(b1, c, r2 => (), r3 => ())
        y = value!(b2, K_TEST_ADD, x, Literal(1); type = Int)
        br!(b2, r4)
        br!(b3, r4)
        add!(b4, K_TEST_EFFECT, y)
        yield!(b4)
    end
    unreachable!(b)
    @test has_problem(ir, "not visible")
end end

@testset "printer" begin
    ir, lp = sum_loop()
    str = sprint(show, MIME"text/plain"(), ir)
    @test occursin("core.loop 0, 0 :: Int64 {", str)
    @test occursin("core.continue ^2(", str)
    @test occursin("core.break #$(lp.id)(", str)
    @test occursin("core.return %", str)
    # every region is printed, also those of a foreign kind
    k = register_kind!(:ext, :wrap; results = 1, regions = 1,
                       owner = RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                           region_successors = (ir, op, r) -> [completion(op)]))
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    w = add!(b, k; types = (Int,), regions = 1)
    yield!(Builder(ir, only(regions(ir, w))), x)
    return!(b, only(results(ir, w)))
    @test isempty(problems(ir))
    str = sprint(show, MIME"text/plain"(), ir)
    @test occursin("ext.wrap", str) && occursin("core.yield %1", str)
    # quoting and absence are visible
    ir = IR([Int])
    b = Builder(ir)
    v = value!(b, K_TEST_ADD, GlobalRef(Base, :pi), Literal(GlobalRef(Base, :pi)))
    add!(b, K_TEST_EFFECT, Absent(), Literal(:sym))
    return!(b, v)
    str = sprint(show, MIME"text/plain"(), ir)
    @test occursin("Base.pi, quote(Base.pi)", str)
    @test occursin("#undef, :sym", str)
end

@testset "verifier: missing terminators" begin
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    value!(b, K_TEST_ADD, x, x)
    @test has_problem(ir, "does not end in a terminator")
    @test_throws VerifierError verify(ir)

    ir = IR([Int])
    @test has_problem(ir, "is empty")

    # an operation that owns regions has to fill them
    ir = IR([Bool])
    c, = arguments(ir, ROOT)
    b = Builder(ir)
    add!(b, K_IF, c; regions = 2)
    unreachable!(b)
    @test count(m -> occursin("is empty", m), problems(ir)) == 2
    # the do-block helpers catch it where the region is built
    @test_throws ArgumentError if!(Builder(IR([Bool])), Literal(true)) do t, e, _
        yield!(t)
    end

    # a terminator in the middle
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    return!(b, x)
    return!(b, x)
    @test has_problem(ir, "terminator in the middle")
end

@testset "verifier: wrong arity" begin unchecked() do
    # break with too few values
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    lp = loop!(b; types = (Int, Int)) do body, _, lp
        break!(body, lp, x)
    end
    return!(b, x)
    @test has_problem(ir, "carries 1 values to completion(#$(lp.id)), which takes 2")

    # continue with too many
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    loop!(b, x) do body, _, lp
        continue!(body, lp, x, x)
    end
    unreachable!(b)
    @test has_problem(ir, "carries 2 values")

    # yield with the wrong count for the if's results
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    if!(b, c; types = (Int,)) do t, e, _
        yield!(t, x)
        yield!(e)
    end
    unreachable!(b)
    @test has_problem(ir, "carries 0 values")

    # a loop whose initial values do not match its body's arguments
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    lp = add!(b, K_LOOP, x; regions = 1, region_args = ((Int, Int),))
    unreachable!(Builder(ir, only(regions(ir, lp))))
    unreachable!(b)
    @test has_problem(ir, "forwards 1 values on entry")

    # a branch whose arguments do not match the block's
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    cfg!(b, [Type[], Type[Int, Int]]) do (b1, b2), cfg
        br!(b1, regions(ir, cfg)[2], x)
        yield!(b2)
    end
    unreachable!(b)
    @test has_problem(ir, "carries 1 values to entry")
end end

@testset "verifier: wrong target" begin unchecked() do
    # a branch out of a cfg island to a block of another island
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    c1 = cfg!(b, [Type[]]) do (b1,), _
        yield!(b1)
    end
    cfg!(b, [Type[]]) do (b1,), _
        br!(b1, only(regions(ir, c1)))
    end
    unreachable!(b)
    @test has_problem(ir, "must target a block of the enclosing cfg")

    # a branch outside any cfg
    ir = IR([Int])
    b = Builder(ir)
    br!(b, ROOT)
    @test has_problem(ir, "must target a block of the enclosing cfg")

    # break to an operation that does not enclose it
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    blk = block!(b) do body, _
        yield!(body)
    end
    break!(b, blk)
    @test has_problem(ir, "must complete an enclosing operation")

    # continue to a loop that does not enclose it
    ir = IR([Int])
    b = Builder(ir)
    lp = loop!(b) do body, _, lp
        break!(body, lp)
    end
    continue!(b, lp)
    @test has_problem(ir, "must re-enter an enclosing loop")

    # continue to a block, which cannot be re-entered
    ir = IR([Int])
    b = Builder(ir)
    block!(b) do body, blk
        continue!(body, only(regions(ir, blk)))
    end
    unreachable!(b)
    @test has_problem(ir, "must re-enter an enclosing loop")

    # a loop body cannot yield
    ir = IR([Int])
    b = Builder(ir)
    loop!(b) do body, _, _
        yield!(body)
    end
    unreachable!(b)
    @test has_problem(ir, "cannot yield")

    # nor can the function body
    ir = IR([Int])
    yield!(Builder(ir))
    @test has_problem(ir, "outside an operation that owns regions")
end end

@testset "verifier: visibility" begin unchecked() do
    # an operation's own result inside its region
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    if!(b, c; types = (Int,)) do t, e, ifop
        yield!(t, only(results(ir, ifop)))
        yield!(e, x)
    end
    unreachable!(b)
    @test has_problem(ir, "not visible")

    # a loop's result inside its body, also from a nested region
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    loop!(b; types = (Int,)) do body, _, lp
        if!(body, c) do t, e, _
            break!(t, lp, only(results(ir, lp)))
            continue!(e, lp)
        end
        unreachable!(body)
    end
    unreachable!(b)
    @test has_problem(ir, "not visible")

    # a value used outside the region that defines it
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    local inner
    if!(b, c) do t, e, _
        inner = value!(t, K_TEST_ADD, x, x; type = Int)
        yield!(t)
        yield!(e)
    end
    return!(b, inner)
    @test has_problem(ir, "not visible")

    # a use before the definition
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    e1 = add!(b, K_TEST_EFFECT, x)
    later = value!(b, K_TEST_ADD, x, x; type = Int)
    return!(b, later)
    b2 = Builder(ir, RegionIR.before(e1))
    add!(b2, K_TEST_EFFECT, later)
    @test has_problem(ir, "not visible")

    # problems come in preorder: the arm before what follows the `if`
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    local ev, tu
    if!(b, c) do t, e, _
        ev = value!(e, K_TEST_ADD, x, x; type = Int)
        tu = value!(t, K_TEST_ADD, ev, x; type = Int)
        yield!(t)
        yield!(e)
    end
    ru = value!(b, K_TEST_ADD, ev, x; type = Int)
    return!(b, x)
    @test [i.op for i in verify(ir; throw = false)] == [def(ir, tu).op, def(ir, ru).op]

    # an outer value inside a nested region is fine
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    y = value!(b, K_TEST_ADD, x, x; type = Int)
    if!(b, c; types = (Int,)) do t, e, _
        yield!(t, y)
        yield!(e, value!(e, K_TEST_MUL, y, x; type = Int))
    end
    unreachable!(b)
    @test isempty(problems(ir))
end end

@testset "verifier: definitions" begin
    # each result and argument records where it is defined
    ir, lp = sum_loop()
    body = only(regions(ir, lp))
    i, acc = arguments(ir, body)
    @test isempty(problems(ir))
    ir.val_index[i.id], ir.val_index[acc.id] = ir.val_index[acc.id], ir.val_index[i.id]
    @test count(m -> occursin("does not record its definition", m), problems(ir)) == 2
    ir.val_index[i.id], ir.val_index[acc.id] = ir.val_index[acc.id], ir.val_index[i.id]
    ir.val_def[i.id] = -ROOT.id
    @test has_problem(ir, "argument 1 ($i) of region $body does not record")
    ir.val_def[i.id] = -body.id
    n, = arguments(ir, ROOT)
    ir.val_index[n.id] = 2
    @test has_problem(ir, "argument 1 ($n) of region $ROOT does not record")
    ir.val_index[n.id] = 1
    res = only(results(ir, lp))
    ir.val_index[res.id] = 2
    @test has_problem(ir, "result 1 ($res) does not record")
    ir.val_index[res.id] = 1
    # a handle that names no value is reported, not looked up
    push!(ir.reg_args[ROOT.id], Value(0))
    @test has_problem(ir, "argument 2 (%0) of region $ROOT does not record")
    pop!(ir.reg_args[ROOT.id])
    # the function exit is one target
    ret = terminator(ir, ROOT)
    ir.edge_target[ir.op_edges[ret.id] + 1] = RegionIR.Target(0x03, 42)
    @test has_problem(ir, "must target the function exit")
end

@testset "verifier: deep nesting" begin
    # `block`s nested 10,000 deep: verifying and walking do not recurse on the stack
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    outer = b
    inner = Builder[]
    for _ in 1:10_000
        op = add!(b, K_BLOCK; regions = 1)
        push!(inner, b)
        b = Builder(ir, only(regions(ir, op)))
    end
    yield!(b)
    foreach(yield!, inner[2:end])
    return!(outer, x)
    @test isempty(problems(ir))
    @test isempty(verify(ir; profile = :exits, throw = false))
    @test isempty(verify(ir; profile = :single_exit, throw = false))
    n = 0
    RegionIR.walk(_ -> n += 1, ir)
    @test n == 2 * 10_000 + 1
end

@testset "hidden handles in payloads" begin
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    nested = foldl((acc, _) -> (acc,), 1:20; init = x)
    for payload in (Dict(:x => x), QuoteNode(x), HoldsValue(x), HoldsBits(x), nested,
                    Token(Op(1)), Any[1, Any[2, x]], Set([x]), Some(x), Ref(x),
                    Core.svec(1, x))
        @test_throws ArgumentError add!(b, K_TEST_ADD, Literal(payload), x; types = (Int,))
    end
    err = try
        add!(b, K_TEST_ADD, Literal(Dict(:x => x)), x; types = (Int,))
    catch err
        err
    end
    @test occursin("test.add, operand 1", err.msg)
    # Julia data that only looks like IR is accepted
    for payload in (Core.SSAValue(1), GlobalRef(Base, :sin), QuoteNode(Core.SSAValue(2)),
                    Expr(:call, :f, Core.SSAValue(3)), Dict(:a => 1), Int[1, 2, 3],
                    "str", :sym, Base, Int, sin, Core.svec(1, Core.SSAValue(1)))
        add!(b, K_TEST_ADD, Literal(payload), x; types = (Int,))
    end
    # a cyclic object terminates
    cyc = Any[1]
    push!(cyc, cyc)
    add!(b, K_TEST_ADD, Literal(cyc), x; types = (Int,))
    # however deep the object, without exhausting the stack
    chain(n, last) = foldl((c, _) -> Chain(c), 1:n; init = Chain(last))
    @test_throws ArgumentError add!(b, K_TEST_ADD, Literal(chain(200_000, x)), x;
                                    types = (Int,))
    add!(b, K_TEST_ADD, Literal(chain(200_000, nothing)), x; types = (Int,))
    # a literal that reaches a mutable object is checked again by the verifier
    ir2 = IR([Int])
    x2, = arguments(ir2, ROOT)
    b2 = Builder(ir2)
    arr = Any[0]
    add!(b2, K_TEST_ADD, Literal(arr), x2; types = (Int,))
    add!(b2, K_TEST_ADD, Literal((arr,)), x2; types = (Int,))
    add!(b2, K_TEST_ADD, Literal((1, :a)), x2; types = (Int,))
    return!(b2, x2)
    @test isempty(problems(ir2)) && length(ir2.literal_mutable) == 2
    arr[1] = x2
    @test count(m -> occursin("literal pool holds an IR handle", m), problems(ir2)) == 2
    return!(b, x)
    @test isempty(problems(ir))
end

@testset "failed construction leaves the IR consistent" begin
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    n = RegionIR.nops(ir)
    @test_throws InexactError add!(b, K_TEST_ADD, x, x; types = (Int,), flags = -1)
    @test RegionIR.nops(ir) == n
    y = value!(b, K_TEST_ADD, x, x; type = Int, flags = 7)
    @test RegionIR.flags(ir, def(ir, y).op) == 7
    return!(b, y)
    @test isempty(problems(ir))
    # bad region arguments are rejected before anything is created
    @test_throws MethodError add!(b, K_BLOCK; regions = 1, region_args = (nothing,))
    @test RegionIR.nops(ir) == n + 2
    # an attribute error names the location
    err = try
        add!(b, K_TEST_SCALE, x; types = (Int,), attributes = (; factor = Op(1)),
             loc = (Int32(7), Int32(0), Int32(0)))
    catch err
        err
    end
    @test occursin("(at (7, 0, 0))", err.msg)
    # a stale position is rejected before anything is created
    b2 = Builder(ir, RegionIR.at_end(Region(99)))
    @test_throws ArgumentError add!(b2, K_TEST_ADD, x, x; types = (Int,))
    @test RegionIR.nops(ir) == n + 2
end

@testset "the graph of a cfg's blocks" begin
    # 1 -> 5; 5 -> 2 | 3; 2 -> 4 by both edges; 3 -> 4; 4 -> 5 | 6; 6 returns; 7, which
    # nothing reaches, -> 4
    ir = IR([Bool])
    c = only(arguments(ir, ROOT))
    b = Builder(ir)
    cfg = cfg!(b, [Type[] for _ in 1:7]) do bs, cfg
        r = regions(ir, cfg)
        br!(bs[1], r[5])
        condbr!(bs[5], c, r[2] => (), r[3] => ())
        condbr!(bs[2], c, r[4] => (), r[4] => ())
        br!(bs[3], r[4])
        condbr!(bs[4], c, r[5] => (), r[6] => ())
        return!(bs[6], c)
        br!(bs[7], r[4])
    end
    unreachable!(b)
    verify(ir)
    g = RegionIR.CFGBlocks(ir, cfg)
    @test g.blocks == collect(regions(ir, cfg))
    @test all(k -> g.index[g.blocks[k]] == k, 1:7)
    @test collect(g.succs[2]) == [4, 4]
    @test [e.k for e in g.edges[2]] == [1, 2]
    @test collect(g.preds[4]) == [2, 2, 3, 7]
    @test g.order == [1, 5, 3, 2, 4, 6]
    @test g.rank == [1, 4, 3, 5, 2, 6, 0]
    @test g.idom == [1, 5, 5, 5, 1, 4, 0]
end

@testset "malformed control does not crash the verifier" begin unchecked() do
    ir = IR([Int])
    b = Builder(ir)
    add!(b, K_CFG; regions = 0)
    unreachable!(b)
    @test has_problem(ir, "at least one block")
    @test_throws ArgumentError cfg!((bs, op) -> nothing, Builder(IR()), [])

    ir = IR([Int])
    b = Builder(ir)
    cfg!(b, [Type[]]) do (b1,), _
        add!(b1, K_BR; edges = ((entry(Region(9999)), ()),))
    end
    unreachable!(b)
    @test has_problem(ir, "must target a block of the enclosing cfg")

    ir = IR([Int])
    b = Builder(ir)
    loop!(b) do body, _, _
        continue!(body, Region(0))
    end
    unreachable!(b)
    @test has_problem(ir, "must re-enter an enclosing loop")
end end

@testset "foreign region owners" begin
    # an owner-directed terminator cannot forward past its operands
    far = register_kind!(:ext, :far_yield; terminator = OWNER_DIRECTED,
                         forwarded = typemax(Int))
    ir = IR([Int])
    b = Builder(ir)
    blk = add!(b, K_BLOCK; regions = 1)
    @test_throws ArgumentError add!(Builder(ir, only(regions(ir, blk))), far)

    # an owner cannot direct control out of itself
    ir = IR([Int])
    b = Builder(ir)
    w = add!(b, EXT_BAD_EXIT; regions = 1)
    yield!(Builder(ir, only(regions(ir, w))))
    unreachable!(b)
    @test has_problem(ir, "not one of its regions or its completion")

    # forwarding an operand it does not have
    ir = IR([Int])
    b = Builder(ir)
    w = add!(b, EXT_BAD_FORWARD; regions = 1, region_args = ((Int,),))
    yield!(Builder(ir, only(regions(ir, w))))
    unreachable!(b)
    @test has_problem(ir, "not its own value operands")

    # producing the same slot twice
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    w = add!(b, EXT_BAD_PRODUCED, x; regions = 1, region_args = ((Int, Int),))
    yield!(Builder(ir, only(regions(ir, w))))
    unreachable!(b)
    @test has_problem(ir, "produces slots [1, 1]")
    @test isempty(incoming(ir, entry(only(regions(ir, w)))))

    # an index that is not an `Int` is a problem the verifier reports, and the transfer
    # it would make is not one
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    w = add!(b, EXT_BAD_INDEX, x; regions = 1, region_args = ((Int,),))
    yield!(Builder(ir, only(regions(ir, w))))
    unreachable!(b)
    @test has_problem(ir, "forwards operands Any[1.0]")
    @test isempty(incoming(ir, entry(only(regions(ir, w)))))

    # each successor gets its own operands
    ir = IR([Bool, Int, Float64])
    c, a, f = arguments(ir, ROOT)
    b = Builder(ir)
    s = add!(b, EXT_SELECT2, c, a, f; types = (Any,), regions = 2,
             region_args = ((Int,), (Float64,)))
    r1, r2 = regions(ir, s)
    yield!(Builder(ir, r1), only(arguments(ir, r1)))
    yield!(Builder(ir, r2), only(arguments(ir, r2)))
    return!(b, only(results(ir, s)))
    @test isempty(problems(ir))
    @test only(incoming(ir, entry(r1))).inputs == [Use(s, 2)]
    @test only(incoming(ir, entry(r2))).inputs == [Use(s, 3)]

    # a counted loop
    ir = IR([Int, Int])
    lb, ub = arguments(ir, ROOT)
    b = Builder(ir)
    fo = add!(b, EXT_FOR, lb, ub, Literal(0); types = (Int,), regions = 1,
              region_args = ((Int, Int),))
    body = only(regions(ir, fo))
    iv, acc = arguments(ir, body)
    bb = Builder(ir, body)
    yield!(bb, value!(bb, K_TEST_ADD, acc, iv; type = Int))
    return!(b, only(results(ir, fo)))
    @test isempty(problems(ir))
    y = terminator(ir, body)
    @test [target(ir, e) for e in edges(ir, y)] == [entry(body), completion(fo)]
    inc = incoming(ir, entry(body))
    @test inc[1] == Transfer(fo, entry(body), Union{Use, Nothing}[nothing, Use(fo, 3)])
    @test inc[2] == Transfer(Edge(y, 1), entry(body), Union{Use, Nothing}[nothing, Use(y, 1)])
    inc = incoming(ir, completion(fo))
    @test inc[1] == Transfer(fo, completion(fo), Union{Use, Nothing}[Use(fo, 3)])  # zero trips
    @test inc[2] == Transfer(Edge(y, 2), completion(fo), Union{Use, Nothing}[Use(y, 1)])
    # a yield with the wrong number of carries fails for both successors
    ir2 = IR([Int])
    lb, = arguments(ir2, ROOT)
    b = Builder(ir2)
    fo = add!(b, EXT_FOR, lb, lb, Literal(0); types = (Int,), regions = 1,
              region_args = ((Int, Int),))
    yield!(Builder(ir2, only(regions(ir2, fo))))
    unreachable!(b)
    @test count(m -> occursin("carries 0 values", m), problems(ir2)) == 2
    # and neither is a transfer, which the owner's own still are
    body2 = only(regions(ir2, fo))
    @test transfers(ir2) == [Transfer(fo, entry(body2), Union{Use, Nothing}[nothing, Use(fo, 3)]),
                             Transfer(fo, completion(fo), Union{Use, Nothing}[Use(fo, 3)])]

    # a while loop whose before and after signatures differ
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    wh = add!(b, EXT_WHILE, x; types = (Int, Bool), regions = 2,
              region_args = ((Int,), (Int, Bool)))
    before, after = regions(ir, wh)
    i, = arguments(ir, before)
    bb = Builder(ir, before)
    c = value!(bb, K_TEST_LT, i, Literal(10); type = Bool)
    add!(bb, EXT_CONDITION, c, i, c)
    ab = Builder(ir, after)
    j, _ = arguments(ir, after)
    yield!(ab, value!(ab, K_TEST_ADD, j, Literal(1); type = Int))
    return!(b, first(results(ir, wh)))
    @test isempty(problems(ir))
    cond = terminator(ir, before)
    e1, e2 = edges(ir, cond)
    @test target(ir, e1) == entry(after) && target(ir, e2) == completion(wh)
    # both edges forward the same uses: the payload, not the condition
    @test RegionIR.edge_slots(ir, e1) == RegionIR.edge_slots(ir, e2) == 2:3
    @test length(incoming(ir, entry(before))) == 2
end

@testset "side tables" begin
    m = RegionIR.OpMap{Int}(-1)
    @test m[Op(5)] == -1
    m[Op(5)] = 3
    m[Op(200)] = 4
    @test m[Op(5)] == 3 && m[Op(200)] == 4 && m[Op(6)] == -1
    @test haskey(m, Op(5)) && !haskey(m, Op(6))
    @test sort!(collect(m); by = first) == [Op(5) => 3, Op(200) => 4]
    delete!(m, Op(5))
    @test m[Op(5)] == -1 && length(m) == 1
    # the handle of nothing is never stored
    @test m[RegionIR.NO_OP] == -1 && get(m, RegionIR.NO_OP, 0) == 0
    @test !haskey(m, RegionIR.NO_OP) && !haskey(RegionIR.OpMap{Int}(0), RegionIR.NO_OP)
    @test delete!(m, RegionIR.NO_OP) === m
    @test_throws ArgumentError m[RegionIR.NO_OP] = 1
    # a copy keeps the default and is independent
    c = copy(m)
    @test c isa RegionIR.OpMap{Int} && c[Op(99)] == -1 && c[Op(200)] == 4
    c[Op(200)] = 5
    @test m[Op(200)] == 4
end

@testset "an expired view stays in bounds" begin
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    adds = [only(results(ir, add!(b, K_TEST_ADD, x, Literal(i); types = (Int,)))) for i in 1:50]
    return!(b, x)
    last_add = def(ir, adds[end]).op
    os = operands(ir, last_add)
    ws = RegionIR.all_words(ir, last_add)
    foreach(v -> RegionIR.erase!(ir, def(ir, v).op), adds)
    RegionIR.compact!(ir)           # the pools shrink to what is live
    @test_throws BoundsError os[1]
    @test_throws BoundsError collect(os)   # (which indexes the view `@inbounds`)
    @test ws[1] isa RegionIR.Operand       # the old pool, as it was
end

@testset "a terminator's edges may carry its own results" begin unchecked() do
    # `ext.fork %x -> ^a, ^b`: a terminator with a result that both successors receive
    k = register_kind!(:ext, :fork; operands = [:x], results = 1, terminator = EXPLICIT,
                       edges = [EDGE_BLOCK, EDGE_BLOCK])
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    cfg!(b, [Type[], Type[Int], Type[]]) do (b1, b2, b3), cfg
        r1, r2, r3 = regions(ir, cfg)
        inv = add!(b1, k, x; types = (Int,), edges = ((entry(r2), (Absent(),)), (entry(r3), ())))
        res = only(results(ir, inv))
        # patch the argument in, as an importer would
        ir.operands[ir.op_opnd[inv.id] + 2] = RegionIR.Operand(res)
        yield!(b2)
        add!(b3, K_TEST_EFFECT, res)
        yield!(b3)
    end
    unreachable!(b)
    @test isempty(problems(ir))
    # but not as its own operand
    ir = IR([Int])
    b = Builder(ir)
    cfg!(b, [Type[], Type[]]) do (b1, b2), cfg
        r2 = regions(ir, cfg)[2]
        inv = add!(b1, k, Absent(); types = (Int,), edges = ((entry(r2), ()), (entry(r2), ())))
        ir.operands[ir.op_opnd[inv.id] + 1] = RegionIR.Operand(only(results(ir, inv)))
        yield!(b2)
    end
    unreachable!(b)
    @test has_problem(ir, "not visible")
end end

@testset "a terminator that owns a region" begin
    # `ext.guard %x -> ^b { ... }`: jumps to its one successor, and enters its region
    # (which never completes) with `x` on the way
    k = register_kind!(:ext, :guard; operands = [:x], terminator = EXPLICIT,
                       edges = [EDGE_BLOCK], regions = 1,
                       owner = RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                           entry_operands = (ir, op, t) -> [1]))
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    local g, inner
    cfg = cfg!(b, [Type[], Type[]]) do (b1, b2), cfg
        r2 = regions(ir, cfg)[2]
        g = add!(b1, k, x; edges = ((entry(r2), ()),), regions = 1, region_args = ((Int,),))
        inner = only(regions(ir, g))
        unreachable!(Builder(ir, inner))
        yield!(b2)
    end
    unreachable!(b)
    @test isempty(problems(ir))
    r2 = regions(ir, cfg)[2]
    trs = transfers(ir)
    @test Transfer(g, entry(inner), Union{Use, Nothing}[Use(g, 1)]) in trs
    @test Transfer(Edge(g, 1), entry(r2), Union{Use, Nothing}[]) in trs
    for t in (entry(inner), entry(r2))
        @test filter(tr -> tr.target == t, trs) == incoming(ir, t)
    end
end

@testset "only the core writes the columns of an IR" begin
    # an assignment to a column or an element of one (plain, updating or broadcast), or a
    # mutating call on one, in any file outside src/core (a write through another name for
    # a column is not seen)
    cols = join(fieldnames(RegionIR.IR), "|")
    assign = Regex("\\.($cols)(\\[(?:[^\\[\\]]|\\[[^\\[\\]]*\\])*\\])*\\s*" *
                   "\\.?(?:[-+*/\\\\^%&|⊻]|<<|>>>?|÷)?=(?![=>])")
    calls = Regex("\\b(?:(?:push|append|empty|filter|deleteat|insert|resize|splice|pop|" *
                  "pushfirst|popfirst|fill|sort|reverse|unique|copyto|setindex|sizehint|" *
                  "circshift|permute|keepat)!\\(\\s*[\\w.]*\\.|" *
                  "(?:map|broadcast)!\\([^,]*,\\s*[\\w.]*\\.|" *
                  "(?:setfield|setproperty)!\\([^,]*,\\s*:)($cols)\\b")
    src = joinpath(pkgdir(RegionIR), "src")
    writes = String[]
    for (root, _, files) in walkdir(src), f in files
        first(splitpath(relpath(root, src))) == "core" && continue
        endswith(f, ".jl") || continue
        text = read(joinpath(root, f), String)
        for re in (assign, calls), m in eachmatch(re, text)
            line = count(==('\n'), view(text, 1:m.offset)) + 1
            push!(writes, "$(relpath(joinpath(root, f), src)):$line: $(m.match)")
        end
    end
    @test isempty(writes)
    # the scan sees one
    @test occursin(assign, "    ir.val_def[ir.results[base + k].id] = 0")
    @test occursin(assign, "ir.operands[lo:hi] .= words")
    @test occursin(assign, "ir.op_flags[i] |= mask")
    @test occursin(calls, "push!(F.ir.reg_args[r.id], v)")
    @test occursin(calls, "copyto!(\n    ir.operands, 3, words)")
    @test occursin(calls, "setfield!(ir, :op_flags, flags)")
    @test occursin(calls, "map!(identity, ir.op_flags, flags)")
    @test !occursin(assign, "ir.op_kind[op.id] == K_CFG") && !occursin(assign, "x = ir.op_kind[i]")
end

@testset "the core does not depend on the compiler" begin
    for (root, _, files) in walkdir(joinpath(pkgdir(RegionIR), "src", "core")), f in files
        src = read(joinpath(root, f), String)
        @test !occursin("Compiler", src)
    end
end

end
