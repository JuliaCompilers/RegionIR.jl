# The `scf` dialect: counted and condition loops, their verification, and their exact
# expansion into `core` control flow for export.

using RegionIR: IR, ROOT, Literal, Builder, add!, value!, yield!, return!, break!, regions,
                arguments, results, operands, terminator, ops, verify, kind, completion,
                entry, expand_loops!, K_SCF_FOR, K_SCF_WHILE, K_SCF_CONDITION, K_IF,
                K_LOOP, K_BLOCK, K_BREAK, K_CONTINUE, K_YIELD, K_JL_CALL, K_RETURN

scf_problems(ir) = [i.message for i in verify(ir; throw = false)]

# `for iv in lo:st:hi` (or `lo:st:hi-1` when not inclusive), counting the iterations and
# keeping the last induction variable: returns `(count, last)`.
function counted_ir(lo::T, hi::T, st::T; inclusive::Bool) where {T}
    ir = IR([Any])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(lo), Literal(hi), Literal(st), Literal(0), Literal(lo);
              types = (Int, T), regions = 1, region_args = ((T, Int, T),),
              attributes = (; inclusive))
    body = only(regions(ir, fo))
    iv, n, _ = arguments(ir, body)
    bb = Builder(ir, body)
    yield!(bb, value!(bb, K_JL_CALL, Literal(Core.Intrinsics.add_int), n, Literal(1); type = Int), iv)
    tup = value!(b, K_JL_CALL, Literal(tuple), results(ir, fo)...; type = Tuple{Int, T})
    return!(b, tup)
    ir.ext = fresh_info(Any[Tuple{}])
    return ir
end

function run_expanded(ir, args...)
    expand_loops!(ir)
    verify(ir; profile = :exits)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    return rt_lower(back)(args...)
end

# `while` whose before region takes `i` and whose after region and results take
# `(i, i < 10)`: the acceptance case of docs/design.md §3.5. Returns its first result.
function while_ir()
    ir = IR([Any, Int])
    x = arguments(ir, ROOT)[2]
    b = Builder(ir)
    wh = add!(b, K_SCF_WHILE, x; types = (Int, Bool), regions = 2,
              region_args = ((Int,), (Int, Bool)))
    before, after = regions(ir, wh)
    i, = arguments(ir, before)
    bb = Builder(ir, before)
    c = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, Literal(10); type = Bool)
    add!(bb, K_SCF_CONDITION, c, i, c)
    ab = Builder(ir, after)
    j, _ = arguments(ir, after)
    yield!(ab, value!(ab, K_JL_CALL, Literal(Core.Intrinsics.add_int), j, Literal(1); type = Int))
    return!(b, first(results(ir, wh)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    return ir, wh
end

# A counted loop from argument 2 to a bound read from global `excl_upper`, which its body
# lowers to 1 (`excl_lower_bound!`); returns its trip count.
excl_lower_bound!(x) = (global excl_upper = x; nothing)
function bound_read_ir(T)
    global excl_upper = T(2)
    ir = IR(Any[Any, T])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, arguments(ir, ROOT)[2], GlobalRef(@__MODULE__, :excl_upper),
              Literal(one(T)), Literal(0); types = (Int,), regions = 1,
              region_args = ((T, Int),), attributes = (; inclusive = true))
    _, n = arguments(ir, only(regions(ir, fo)))
    bb = Builder(ir, only(regions(ir, fo)))
    value!(bb, K_JL_CALL, Literal(excl_lower_bound!), Literal(one(T)); type = Nothing)
    yield!(bb, value!(bb, K_JL_CALL, Literal(Core.Intrinsics.add_int), n, Literal(1); type = Int))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}, T])
    return ir
end

@testset "scf" begin

@testset "counted loops at the edges of their types" begin
    for (lo, hi, st, inclusive, want) in (
            (typemax(Int) - 1, typemax(Int), 1, true, (2, typemax(Int))),
            (0x00, 0xff, 0x01, true, (256, 0xff)),
            (Int8(120), Int8(127), Int8(1), true, (8, Int8(127))),
            (Int8(1), Int8(127), Int8(2), true, (64, Int8(127))),
            (UInt8(0x70), UInt8(0x90), UInt8(1), true, (33, 0x90)),
            (5, 1, 1, true, (0, 5)),                # empty: the initial carries
            (0, 10, 3, false, (4, 9)),
            (5, 5, 1, false, (0, 5)),
            (0xf0, 0xff, 0x01, false, (15, 0xfe)))
        ir = counted_ir(lo, hi, st; inclusive)
        @test isempty(scf_problems(ir))
        @test run_expanded(ir) == want
        @test isempty(filter(op -> kind(ir, op) == K_SCF_FOR, collect(ops(ir, ROOT))))
    end
end

@testset "a bound read in place is read once, on entry" begin
    # the expansion tests the upper bound after every iteration; the loop read it once
    @test run_expanded(bound_read_ir(Int), 1) == 2
    @test excl_upper == 1
end

@testset "a counted loop of unknown type is not expanded" begin
    # nothing changes, not even the while inside it, which would be expanded first
    ir = IR([Any])
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(3), Literal(1), Literal(0); types = (Int,),
              regions = 1, region_args = ((Any, Int),), attributes = (; inclusive = true))
    body = only(regions(ir, fo))
    _, s = arguments(ir, body)
    fb = Builder(ir, body)
    wh = add!(fb, K_SCF_WHILE, s; types = (Int,), regions = 2, region_args = ((Int,), (Int,)))
    before, after = regions(ir, wh)
    i, = arguments(ir, before)
    bb = Builder(ir, before)
    add!(bb, K_SCF_CONDITION,
         value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, Literal(10); type = Bool), i)
    ab = Builder(ir, after)
    yield!(ab, value!(ab, K_JL_CALL, Literal(Core.Intrinsics.add_int),
                      only(arguments(ir, after)), Literal(1); type = Int))
    yield!(fb, only(results(ir, wh)))
    return!(b, only(results(ir, fo)))
    ir.ext = fresh_info(Any[Tuple{}])
    @test only(scf_problems(ir)) == "the induction variable's type Any is not a fixed-width integer"
    printed = sprint(show, MIME"text/plain"(), ir)
    @test_throws ArgumentError expand_loops!(ir)
    @test sprint(show, MIME"text/plain"(), ir) == printed
    @test length(scf_problems(ir)) == 1
end

@testset "while with differing signatures" begin
    ir, wh = while_ir()
    @test isempty(scf_problems(ir))
    res = collect(results(ir, wh))
    expand_loops!(ir)
    # the loop took over the results, and they kept their ids
    lp = only(filter(op -> kind(ir, op) == K_LOOP, collect(ops(ir, ROOT))))
    @test collect(results(ir, lp)) == res
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    oc = rt_lower(back)
    @test oc(3) == 10       # runs the after region until the condition fails
    @test oc(20) == 20      # completes from the before region at once
    # expanding again changes nothing
    printed = sprint(show, MIME"text/plain"(), ir)
    expand_loops!(ir)
    @test sprint(show, MIME"text/plain"(), ir) == printed
end

@testset "nested loops" begin
    # a counted loop in a while's after region: sum of 1:j for each j the while visits
    ir = IR([Any, Int])
    x = arguments(ir, ROOT)[2]
    b = Builder(ir)
    wh = add!(b, K_SCF_WHILE, x, Literal(0); types = (Int, Int), regions = 2,
              region_args = ((Int, Int), (Int, Int)))
    before, after = regions(ir, wh)
    i, acc = arguments(ir, before)
    bb = Builder(ir, before)
    c = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, Literal(4); type = Bool)
    add!(bb, K_SCF_CONDITION, c, i, acc)
    ab = Builder(ir, after)
    j, a = arguments(ir, after)
    fo = add!(ab, K_SCF_FOR, Literal(1), j, Literal(1), a; types = (Int,), regions = 1,
              region_args = ((Int, Int),), attributes = (; inclusive = true))
    fb = Builder(ir, only(regions(ir, fo)))
    k, s = arguments(ir, only(regions(ir, fo)))
    yield!(fb, value!(fb, K_JL_CALL, Literal(Core.Intrinsics.add_int), s, k; type = Int))
    j1 = value!(ab, K_JL_CALL, Literal(Core.Intrinsics.add_int), j, Literal(1); type = Int)
    yield!(ab, j1, only(results(ir, fo)))
    return!(b, last(results(ir, wh)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    @test isempty(scf_problems(ir))
    @test run_expanded(ir, 1) == 1 + 3 + 6       # j = 1, 2, 3
end

@testset "verification" begin
    # a before region that yields instead of testing
    ir = IR([Any, Int])
    x = arguments(ir, ROOT)[2]
    b = Builder(ir)
    wh = add!(b, K_SCF_WHILE, x; types = (Int,), regions = 2, region_args = ((Int,), (Int,)))
    before, after = regions(ir, wh)
    yield!(Builder(ir, before), only(arguments(ir, before)))
    yield!(Builder(ir, after), only(arguments(ir, after)))
    return!(b, only(results(ir, wh)))
    @test any(contains("before region ends in core.yield"), scf_problems(ir))

    # a condition outside a while
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    iff = add!(b, K_IF, c; regions = 2)
    add!(Builder(ir, regions(ir, iff)[1]), K_SCF_CONDITION, c)
    yield!(Builder(ir, regions(ir, iff)[2]))
    return!(b, Literal(0))
    @test any(contains("only the before region"), scf_problems(ir))

    # a break out of a counted loop, a zero step, mismatched types
    ir = counted_ir(1, 10, 1; inclusive = true)
    fo = first(ops(ir, ROOT))
    body = only(regions(ir, fo))
    y = terminator(ir, body)
    RegionIR.unlink!(ir, y)
    RegionIR.kill!(ir, y)
    bb = Builder(ir, body)
    break!(bb, fo, Literal(0), Literal(1))
    @test any(m -> contains(m, "core.break") && contains(m, "leaves it"), scf_problems(ir))
    @test any(contains("ends in core.break"), scf_problems(ir))
    ir = counted_ir(1, 10, 0; inclusive = false)
    @test any(contains("step 0 is not positive"), scf_problems(ir))
    ir = counted_ir(Int8(1), Int8(10), Int8(1); inclusive = true)
    @test any(contains("`upper` has type Int64"),
              problems_after(() -> RegionIR.setoperand!(ir, RegionIR.Use(first(ops(ir, ROOT)), 2), Literal(10)), ir))
    # an edit of the loop's own operands
    ir = counted_ir(1, 10, 1; inclusive = true)
    fo = first(ops(ir, ROOT))
    @test any(contains("step 0 is not positive"),
              problems_after(() -> RegionIR.setoperand!(ir, RegionIR.Use(fo, 3), Literal(0)), ir))
    # constant ranges the contract excludes
    @test any(contains("not on the step grid"), scf_problems(counted_ir(Int8(1), Int8(6), Int8(2); inclusive = true)))
    @test isempty(scf_problems(counted_ir(Int8(1), Int8(7), Int8(2); inclusive = true)))
    @test any(contains("wraps"), scf_problems(counted_ir(Int8(126), Int8(127), Int8(2); inclusive = false)))
    @test isempty(scf_problems(counted_ir(Int8(123), Int8(127), Int8(2); inclusive = false)))
    @test any(contains("not a fixed-width integer"), scf_problems(counted_ir(1.0, 3.0, 1.0; inclusive = true)))
end

@testset "a malformed loop is reported, not checked" begin
    ir = counted_ir(1, 10, 1; inclusive = true)
    body = only(regions(ir, first(ops(ir, ROOT))))
    iv = first(arguments(ir, body))
    ir.reg_args[body.id][1] = RegionIR.Value(Int32(0))
    @test any(contains("argument 1 (%0) of region $body does not record"), scf_problems(ir))
    ir.reg_args[body.id][1] = iv
    @test isempty(scf_problems(ir))
end

@testset "no way out of an scf loop's body" begin
    # an outer loop around an scf loop whose body holds, in an `if` arm, a `return`, a
    # `break` out of the outer loop or a `continue` of it
    function escaping(k, how)
        ir = IR([Any, Bool])
        c = arguments(ir, ROOT)[2]
        b = Builder(ir)
        outer = add!(b, K_LOOP; regions = 1, region_args = ((),))
        obody = only(regions(ir, outer))
        ob = Builder(ir, obody)
        if k == K_SCF_FOR
            sc = add!(ob, K_SCF_FOR, Literal(1), Literal(3), Literal(1); regions = 1,
                      region_args = ((Int,),), attributes = (; inclusive = true))
            r = only(regions(ir, sc))
        else
            sc = add!(ob, K_SCF_WHILE; regions = 2, region_args = ((), ()))
            add!(Builder(ir, regions(ir, sc)[1]), K_SCF_CONDITION, c)
            r = regions(ir, sc)[2]
        end
        rb = Builder(ir, r)
        iff = add!(rb, K_IF, c; regions = 2)
        xb = Builder(ir, regions(ir, iff)[1])
        how === :return ? return!(xb, Literal(1)) :
        how === :break ? add!(xb, K_BREAK; edges = ((completion(outer), Any[]),)) :
                         add!(xb, K_CONTINUE; edges = ((entry(obody), Any[]),))
        yield!(Builder(ir, regions(ir, iff)[2]))
        yield!(rb)
        add!(ob, K_BREAK; edges = ((completion(outer), Any[]),))
        return!(b, Literal(0))
        return ir
    end
    for k in (K_SCF_FOR, K_SCF_WHILE), how in (:return, :break, :continue)
        msgs = scf_problems(escaping(k, how))
        @test any(contains("leaves it"), msgs)
    end
    # a target that does not exist is reported by the structural verifier, not a crash
    for t in (entry(RegionIR.Region(9999)), completion(RegionIR.Op(9999)))
        ir = IR([Any, Bool])
        c = arguments(ir, ROOT)[2]
        b = Builder(ir)
        fo = add!(b, K_SCF_FOR, Literal(1), Literal(3), Literal(1); regions = 1,
                  region_args = ((Int,),), attributes = (; inclusive = true))
        fb = Builder(ir, only(regions(ir, fo)))
        iff = add!(fb, K_IF, c; regions = 2)
        add!(Builder(ir, regions(ir, iff)[1]), RegionIR.iscompletion(t) ? K_BREAK : K_CONTINUE;
             edges = ((t, Any[]),))
        yield!(Builder(ir, regions(ir, iff)[2]))
        yield!(fb)
        return!(b, Literal(0))
        @test !isempty(scf_problems(ir))
    end
    # transfers between what is nested in the body are its own
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(3), Literal(1); regions = 1,
              region_args = ((Int,),), attributes = (; inclusive = true))
    fb = Builder(ir, only(regions(ir, fo)))
    inner = add!(fb, K_LOOP; regions = 1, region_args = ((),))
    ib = Builder(ir, only(regions(ir, inner)))
    iff = add!(ib, K_IF, c; regions = 2)
    add!(Builder(ir, regions(ir, iff)[1]), K_BREAK; edges = ((completion(inner), Any[]),))
    yield!(Builder(ir, regions(ir, iff)[2]))
    add!(ib, K_CONTINUE; edges = ((entry(only(regions(ir, inner))), Any[]),))
    yield!(fb)
    return!(b, Literal(0))
    @test isempty(scf_problems(ir))
end

@testset "edits that break an scf loop's contract" begin
    # replacing the after region's yield by a return
    ir, wh = while_ir()
    after = regions(ir, wh)[2]
    ret(ir, r) = RegionIR.replace!(ir, terminator(ir, r), K_RETURN, Literal(1);
                                   edges = ((RegionIR.function_exit, ()),))
    @test any(contains("leaves it"), problems_after(() -> ret(ir, after), ir))
    # and a yield of an `if` in a counted loop's body
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(3), Literal(1); regions = 1,
              region_args = ((Int,),), attributes = (; inclusive = true))
    fb = Builder(ir, only(regions(ir, fo)))
    iff = add!(fb, K_IF, c; regions = 2)
    yield!(Builder(ir, regions(ir, iff)[1]))
    yield!(Builder(ir, regions(ir, iff)[2]))
    yield!(fb)
    return!(b, Literal(0))
    @test isempty(scf_problems(ir))
    @test any(contains("leaves it"), problems_after(() -> ret(ir, regions(ir, iff)[1]), ir))
end

@testset "moves and types that break an scf loop's contract" begin
    # an `if` that returns, moved into a counted loop's body
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    fo = add!(b, K_SCF_FOR, Literal(1), Literal(3), Literal(1); regions = 1,
              region_args = ((Int,),), attributes = (; inclusive = true))
    yield!(Builder(ir, only(regions(ir, fo))))
    iff = add!(b, K_IF, c; regions = 2)
    return!(Builder(ir, regions(ir, iff)[1]), Literal(1))
    yield!(Builder(ir, regions(ir, iff)[2]))
    return!(b, Literal(0))
    ir.ext = fresh_info(Any[Any, Bool])
    @test isempty(scf_problems(ir))
    # the induction variable given a type the range cannot have, by the Julia layer's
    # rules
    iv = first(arguments(ir, only(regions(ir, fo))))
    @test any(contains("fixed-width"), problems_after(() -> RegionIR.settype!(ir, iv, Union{}), ir))
    RegionIR.settype!(ir, iv, Int)
    @test any(contains("leaves it"),
              problems_after(() -> RegionIR.move!(ir, iff, RegionIR.at_start(only(regions(ir, fo)))), ir))
end

@testset "natural loops" begin
    # everything in their regions repeats
    ir = counted_ir(1, 10, 1; inclusive = true)
    fo = first(ops(ir, ROOT))
    @test natural_loop(ir, fo) == Set(ops(ir, only(regions(ir, fo))))
    ir, wh = while_ir()
    before, after = regions(ir, wh)
    @test natural_loop(ir, wh) == Set([ops(ir, before)...; ops(ir, after)...])
    # what control cannot re-enter is not a loop
    @test_throws ArgumentError natural_loop(ir, last(collect(ops(ir, ROOT))))
    # nor is a cfg, whose blocks branch to each other, even in a cycle
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[], Type[]]) do (b1, b2, b3), cfg
        _, r2, r3 = regions(ir, cfg)
        br!(b1, r2)
        condbr!(b2, c, r2 => (), r3 => ())
        yield!(b3)
    end
    return!(b, Literal(0))
    @test isempty(scf_problems(ir))
    @test_throws ArgumentError natural_loop(ir, cfg)
    # nor are regions that run one after the other
    seq = RegionIR.register_kind!(:ext, :seq; regions = 2, owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[1])],
        region_successors = (ir, op, r) -> r == regions(ir, op)[1] ?
                                           [entry(regions(ir, op)[2])] : [completion(op)]))
    ir = IR([Any])
    b = Builder(ir)
    sq = add!(b, seq; regions = 2)
    foreach(r -> yield!(Builder(ir, r)), regions(ir, sq))
    return!(b, Literal(0))
    @test isempty(scf_problems(ir))
    @test_throws ArgumentError natural_loop(ir, sq)
    # what runs once before the cycle is not in it
    lp3 = RegionIR.register_kind!(:ext, :setup_loop; regions = 3, owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[1])],
        region_successors = (ir, op, r) -> begin
            s, a, b = regions(ir, op)
            r == s ? [entry(a)] : r == a ? [entry(b)] : [entry(a), completion(op)]
        end))
    ir = IR([Any])
    b = Builder(ir)
    sl = add!(b, lp3; regions = 3)
    foreach(r -> yield!(Builder(ir, r)), regions(ir, sl))
    return!(b, Literal(0))
    @test isempty(scf_problems(ir))
    s, a, b2 = regions(ir, sl)
    @test natural_loop(ir, sl) == Set([terminator(ir, a), terminator(ir, b2)])
    # a loop whose body never gets back to its yield repeats nothing
    ir = counted_ir(1, 10, 1; inclusive = true)
    fo = first(ops(ir, ROOT))
    body = only(regions(ir, fo))
    blk = add!(Builder(ir, RegionIR.before(terminator(ir, body))), K_BLOCK; regions = 1)
    add!(Builder(ir, only(regions(ir, blk))), RegionIR.K_UNREACHABLE)
    @test isempty(scf_problems(ir))
    @test isempty(natural_loop(ir, fo))
end

@testset "a loop a token names is not rewritten" begin
    ir = counted_ir(1, 5, 1; inclusive = true)
    fo = first(ops(ir, ROOT))
    RegionIR.insert!(ir, RegionIR.after(fo), K_TEST_REF, RegionIR.Token(fo))
    @test isempty(scf_problems(ir))
    @test_throws ArgumentError expand_loops!(ir)
    @test kind(ir, first(ops(ir, ROOT))) == K_SCF_FOR
    @test isempty(scf_problems(ir))
end

@testset "export asks for expansion" begin
    ir, _ = while_ir()
    err = try CC.IRCode(ir); nothing catch e; e end
    @test err isa ArgumentError && occursin("expand_loops!", err.msg)
end


@testset "expanding a counted loop inside a while" begin
    ir = IR([Any, Int])
    x = arguments(ir, ROOT)[2]
    b = Builder(ir)
    wh = add!(b, K_SCF_WHILE, x, Literal(0); types = (Int, Int), regions = 2,
              region_args = ((Int, Int), (Int, Int)))
    before, after = regions(ir, wh)
    i, acc = arguments(ir, before)
    bb = Builder(ir, before)
    c = value!(bb, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, Literal(4); type = Bool)
    add!(bb, K_SCF_CONDITION, c, i, acc)
    ab = Builder(ir, after)
    j, a = arguments(ir, after)
    fo = add!(ab, K_SCF_FOR, Literal(1), j, Literal(1), a; types = (Int,), regions = 1,
              region_args = ((Int, Int),), attributes = (; inclusive = true))
    fb = Builder(ir, only(regions(ir, fo)))
    k, s = arguments(ir, only(regions(ir, fo)))
    yield!(fb, value!(fb, K_JL_CALL, Literal(Core.Intrinsics.add_int), s, k; type = Int))
    j1 = value!(ab, K_JL_CALL, Literal(Core.Intrinsics.add_int), j, Literal(1); type = Int)
    yield!(ab, j1, only(results(ir, fo)))
    return!(b, last(results(ir, wh)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    @test_throws ArgumentError CC.IRCode(ir)
    RegionIR.expand_loops!(ir)
    @test isempty(scf_problems(ir))
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test rt_lower(back)(1) == 1 + 3 + 6
end

@testset "editing carries" begin
    using RegionIR: add_carry!, add_payload!, add_input!, Slot, Use, uses, nuses,
                    setoperand!, check_useindex
    # a counted loop: add a carry that counts the iterations from 7, read it after the
    # loop, then remove the carry that kept the last induction variable
    ir = counted_ir(1, 5, 1; inclusive = true)
    fo = first(ops(ir, ROOT))
    body = only(regions(ir, fo))
    @test nuses(ir, first(results(ir, fo))) == 1        # builds the use index
    arg, res = add_carry!(ir, fo, Int; init = Literal(7))
    @test length(results(ir, fo)) == 3 && length(arguments(ir, body)) == 4
    @test only(uses(ir, arg)) == Use(terminator(ir, body), 3)
    y = terminator(ir, body)
    inc = RegionIR.insert!(ir, RegionIR.before(y), K_JL_CALL, Literal(Core.Intrinsics.add_int),
                           arg, Literal(1); types = (Int,))
    setoperand!(ir, Use(y, 3), only(results(ir, inc)))
    tup = RegionIR.prev_op(ir, terminator(ir, ROOT))
    RegionIR.replace!(ir, tup, K_JL_CALL, Literal(tuple), results(ir, fo)[1], res;
                      types = (Tuple{Int, Int},))
    @test isempty(check_useindex(ir))
    @test isempty(scf_problems(ir))
    # the second carry (the last induction variable) is passed on and not read
    @test_throws ArgumentError remove_carry!(ir, fo, 1)     # its result is read
    remove_carry!(ir, fo, 2)
    @test length(results(ir, fo)) == 2 && length(arguments(ir, body)) == 3
    @test isempty(check_useindex(ir))
    @test isempty(scf_problems(ir))
    # a carry whose initial value does not exist: nothing changes
    @test_throws ArgumentError add_carry!(ir, fo, Int; init = RegionIR.Value(Int32(10_000)))
    @test length(results(ir, fo)) == 2 && isempty(check_useindex(ir))
    # a carry continued with a given value, removed again by an index of another
    # integer type
    a2, r2 = add_carry!(ir, fo, Int; init = Literal(1), next = first(arguments(ir, body)))
    @test operands(ir, terminator(ir, body))[3] == first(arguments(ir, body))
    remove_carry!(ir, fo, Int32(3))
    @test length(results(ir, fo)) == 2 && isempty(check_useindex(ir))
    @test run_expanded(ir) == (5, 12)

    # a while: a new argument of the before region, passed on as payload, read after it
    ir, wh = while_ir()
    before, after = regions(ir, wh)
    @test nuses(ir, first(results(ir, wh))) == 1
    a = add_input!(ir, entry(before), Int; value = src -> src == wh ? Literal(100) : RegionIR.Absent())
    p, r = add_payload!(ir, wh, Int; value = a)
    @test length(arguments(ir, after)) == 3 && length(results(ir, wh)) == 3
    # the after region passes it on, plus one
    y = terminator(ir, after)
    inc = RegionIR.insert!(ir, RegionIR.before(y), K_JL_CALL, Literal(Core.Intrinsics.add_int),
                           p, Literal(1); types = (Int,))
    setoperand!(ir, Use(y, 2), only(results(ir, inc)))
    ret = terminator(ir, ROOT)
    tup = RegionIR.insert!(ir, RegionIR.before(ret), K_JL_CALL, Literal(tuple),
                           first(results(ir, wh)), r; types = (Tuple{Int, Int},))
    setoperand!(ir, Use(ret, 1), only(results(ir, tup)))
    @test isempty(check_useindex(ir))
    @test isempty(scf_problems(ir))
    # the second payload slot (the condition) is not read: remove it
    @test_throws ArgumentError remove_payload!(ir, wh, 3)    # its result is read
    remove_payload!(ir, wh, Int32(2))
    @test length(arguments(ir, after)) == 2 && length(results(ir, wh)) == 2
    @test isempty(check_useindex(ir))
    @test isempty(scf_problems(ir))
    # a before argument goes with the operand and the yield operand that feed it, once
    # nothing reads it
    @test_throws ArgumentError RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(before), 2)])   # passed on
    b = add_input!(ir, entry(before), Int; value = src -> src == wh ? Literal(0) : RegionIR.Absent())
    @test length(operands(ir, wh)) == 3 && length(operands(ir, terminator(ir, after))) == 3
    RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(before), 3)])
    @test length(operands(ir, wh)) == 2 && length(operands(ir, terminator(ir, after))) == 2
    @test isempty(check_useindex(ir))
    @test run_expanded(ir, 3) == (10, 107)       # 7 runs of the after region
end

@testset "threading state through a loop" begin
    using RegionIR: add_loop_state!, Use, before, setoperand!, check_useindex, nuses, loop!,
                    if!, continue!, unreachable!
    add(b, x, y) = value!(b, K_JL_CALL, Literal(Core.Intrinsics.add_int), x, y; type = Int)
    mul(b, x, y) = value!(b, K_JL_CALL, Literal(Core.Intrinsics.mul_int), x, y; type = Int)
    # the next state of a stream: 3s + x
    step(b, s, x) = add(b, mul(b, s, Literal(3)), x)
    stream(s, xs) = foldl((s, x) -> 3s + x, xs; init = s)
    # make the function return its first result and the states
    function return_states!(ir, op, states)
        ret = terminator(ir, ROOT)
        tup = RegionIR.insert!(ir, before(ret), K_JL_CALL, Literal(tuple),
                               first(results(ir, op)), states...;
                               types = (Tuple{Int, ntuple(_ -> Int, length(states))...},))
        setoperand!(ir, Use(ret, 1), only(results(ir, tup)))
    end
    function lowered(ir)
        expand_loops!(ir)
        verify(ir; profile = :exits)
        back = CC.IRCode(ir)
        CC.verify_ir(back)
        return rt_lower(back)
    end
    function check(ir)
        @test isempty(check_useindex(ir))
        @test isempty(scf_problems(ir))
    end

    # scf.for over 1:n, summing: two states, one fed the counter
    function for_ir()
        ir = IR([Any, Int])
        b = Builder(ir)
        fo = add!(b, K_SCF_FOR, Literal(1), arguments(ir, ROOT)[2], Literal(1), Literal(0);
                  types = (Int,), regions = 1, region_args = ((Int, Int),),
                  attributes = (; inclusive = true))
        body = only(regions(ir, fo))
        iv, acc = arguments(ir, body)
        bb = Builder(ir, body)
        yield!(bb, add(bb, acc, iv))
        return!(b, first(results(ir, fo)))
        ir.ext = fresh_info(Any[Tuple{}, Int])
        return ir, fo
    end
    ir, fo = for_ir()
    @test nuses(ir, first(results(ir, fo))) == 1          # builds the use index
    states = add_loop_state!(ir, fo, Int, [Literal(5), Literal(7)]) do rs, args
        body = only(rs)
        @test length(args) == 1 && length(args[1]) == 2
        @test args[1] == arguments(ir, body)[3:4]
        y = terminator(ir, body)
        yb = Builder(ir, before(y))
        row = [step(yb, args[1][1], first(arguments(ir, body))), step(yb, args[1][2], Literal(1))]
        term -> (@test term == y; row)
    end
    @test states == results(ir, fo)[2:3]
    return_states!(ir, fo, states)
    check(ir)
    f = lowered(ir)
    for n in (0, 1, 4)
        @test f(n) == (sum(1:n), stream(5, 1:n), stream(7, ones(Int, n)))
    end

    # scf.while: the before region steps the state by its counter, and its condition
    # passes that to the after region and out; the after region steps it by 100
    ir, wh = while_ir()
    states = add_loop_state!(ir, wh, Int, [Literal(1)]) do rs, args
        before_r, after_r = rs
        c, y = terminator(ir, before_r), terminator(ir, after_r)
        @test args == [arguments(ir, before_r)[2:2], arguments(ir, after_r)[3:3]]
        cb = Builder(ir, before(c))
        at_c = step(cb, only(args[1]), first(arguments(ir, before_r)))
        at_y = step(Builder(ir, before(y)), only(args[2]), Literal(100))
        term -> term == c ? [at_c] : term == y ? [at_y] : error("not an exit: $term")
    end
    @test states == results(ir, wh)[3:3]
    return_states!(ir, wh, states)
    check(ir)
    function while_ref(x)
        s = 1
        while true
            s = 3s + x
            x < 10 || return (x, s)
            s = 3s + 100
            x += 1
        end
    end
    f = lowered(ir)
    for x in (10, 9, 6)                # the after region runs 0, 1 and 4 times
        @test f(x) == while_ref(x)
    end

    # core.loop: a `continue` from an `if` passes one row, a `break` from the other arm
    # another; a `return` from inside carries none
    function loop_ir()
        ir = IR([Any, Int])
        n = arguments(ir, ROOT)[2]
        b = Builder(ir)
        lp = loop!(b, Literal(0); types = (Int,)) do body, (i,), lp
            if!(body, value!(body, K_JL_CALL, Literal(Core.Intrinsics.slt_int), n,
                             Literal(0); type = Bool)) do t, e, _
                return!(t, Literal((-1, -1)))
                yield!(e)
            end
            if!(body, value!(body, K_JL_CALL, Literal(Core.Intrinsics.slt_int), i, n;
                             type = Bool)) do t, e, _
                continue!(t, lp, add(t, i, Literal(1)))
                break!(e, lp, i)
            end
            unreachable!(body)
        end
        return!(b, first(results(ir, lp)))
        ir.ext = fresh_info(Any[Tuple{}, Int])
        return ir, lp
    end
    ir, lp = loop_ir()
    @test nuses(ir, first(results(ir, lp))) == 1
    states = add_loop_state!(ir, lp, Int, [Literal(2)]) do rs, args
        body = only(rs)
        s = only(only(args))
        @test s == arguments(ir, body)[2]
        empty!(args[1])             # the callback's copy: the edit keeps its own
        rows = Dict{RegionIR.Op, Vector{Any}}()
        RegionIR.walk(ir, body) do x
            k = kind(ir, x)
            if k == K_CONTINUE
                rows[x] = [step(Builder(ir, before(x)), s, first(arguments(ir, body)))]
            elseif k == K_BREAK
                rows[x] = [add(Builder(ir, before(x)), s, Literal(1000))]
            end
        end
        term -> rows[term]
    end
    return_states!(ir, lp, states)
    check(ir)
    loop_ref(n) = (n, stream(2, 0:n-1) + 1000)
    f = lowered(ir)
    for n in (0, 1, 4)
        @test f(n) == loop_ref(n)
    end
    @test f(-1) == (-1, -1)        # a return carries no state

    # nested core.loops, each threading the state: the inner one runs j = 0, 1, and its
    # body continues the outer loop at j = 2, a transfer of the outer loop's state only
    function nested_ir()
        ir = IR([Any, Int])
        n = arguments(ir, ROOT)[2]
        b = Builder(ir)
        lt(b, x, y) = value!(b, K_JL_CALL, Literal(Core.Intrinsics.slt_int), x, y; type = Bool)
        outer = loop!(b, Literal(0); types = (Int,)) do ob, (i,), outer
            if!(ob, lt(ob, i, n)) do t, e, _
                yield!(t)
                break!(e, outer, i)
            end
            loop!(ob, Literal(0)) do ib, (j,), inner
                if!(ib, lt(ib, j, Literal(2))) do t, e, _
                    continue!(t, inner, add(t, j, Literal(1)))
                    continue!(e, outer, add(e, i, Literal(1)))
                end
                unreachable!(ib)
            end
            unreachable!(ob)
        end
        return!(b, first(results(ir, outer)))
        ir.ext = fresh_info(Any[Tuple{}, Int])
        return ir, outer
    end
    ir, outer = nested_ir()
    @test nuses(ir, first(results(ir, outer))) == 1          # builds the use index
    at_exit = Dict{RegionIR.Op, Vector{Any}}()
    asked = RegionIR.Op[]
    states = add_loop_state!(ir, outer, Int, [Literal(2)]) do rs, args
        s = only(only(args))
        body = only(rs)
        inner = only(op for op in ops(ir, body) if kind(ir, op) == K_LOOP)
        RegionIR.walk(ir, body) do x
            kind(ir, x) == K_BREAK && (at_exit[x] = [s])
        end
        add_loop_state!(ir, inner, Int, [s]) do irs, iargs
            t = only(only(iargs))
            j = first(arguments(ir, only(irs)))
            RegionIR.walk(ir, only(irs)) do x
                kind(ir, x) == K_CONTINUE || return
                into_inner = RegionIR.target(ir, RegionIR.Edge(x, 1)) == entry(only(irs))
                at_exit[x] = [into_inner ? step(Builder(ir, before(x)), t, j) :
                              add(Builder(ir, before(x)), t, Literal(1000))]
            end
            term -> (push!(asked, term); at_exit[term])
        end
        term -> (push!(asked, term); at_exit[term])
    end
    # each continue was asked for once, by the loop it continues
    @test length(asked) == 3 && allunique(asked)
    return_states!(ir, outer, states)
    check(ir)
    function nested_ref(n)
        s = 2
        for i in 0:n-1
            s = 3(3s + 0) + 1 + 1000
        end
        return (n, s)
    end
    f = lowered(ir)
    for n in (0, 1, 4)
        @test f(n) == nested_ref(n)
    end

    # what is refused, before anything changes
    ir, fo = for_ir()
    called = Ref(false)
    nop = (rs, args) -> (called[] = true; _ -> Any[])
    b = Builder(ir, before(fo))
    iff = RegionIR.if!(b, Literal(true)) do t, e, _
        yield!(t); yield!(e)
    end
    printed = sprint(show, MIME"text/plain"(), ir)
    @test_throws ArgumentError add_loop_state!(nop, ir, iff, Int, [Literal(1)])   # not a loop
    @test_throws ArgumentError add_loop_state!(nop, ir, fo, Int,
                                               [RegionIR.Value(Int32(10_000))])  # no such value
    @test_throws ArgumentError add_loop_state!(nop, ir, fo, Int, [RegionIR.Token(fo)])
    @test !called[] && sprint(show, MIME"text/plain"(), ir) == printed
    # a break that passes no value to a loop with one result (the continue is well formed:
    # nothing is added to the body either)
    ir = IR([Any])
    lp = loop!(Builder(ir), Literal(0); types = (Int,)) do body, (i,), lp
        if!(body, Literal(true)) do t, e, _
            continue!(t, lp, i)
            break!(e, lp)
        end
        unreachable!(body)
    end
    return!(Builder(ir), Literal(nothing))
    printed = sprint(show, MIME"text/plain"(), ir)
    @test_throws ArgumentError add_loop_state!(nop, ir, lp, Int, [Literal(1)])
    @test !called[] && sprint(show, MIME"text/plain"(), ir) == printed

    # a callback that throws, or a state that answers a row of the wrong length for one
    # terminator after a good row for another, leaves the states added and fed their
    # placeholders: no row is written
    ir, fo = for_ir()
    @test_throws ErrorException add_loop_state!((rs, args) -> error("walk failed"),
                                                ir, fo, Int, [Literal(5)])
    @test length(results(ir, fo)) == 2
    check(ir)
    ir, wh = while_ir()
    @test nuses(ir, first(results(ir, wh))) == 1
    before_r, after_r = regions(ir, wh)
    c, y = terminator(ir, before_r), terminator(ir, after_r)
    @test_throws ArgumentError add_loop_state!(ir, wh, Int, [Literal(5)]) do rs, args
        term -> term == c ? Any[Literal(1)] : Any[]
    end
    @test operands(ir, c)[end] == last(arguments(ir, before_r))   # the payload placeholder
    @test operands(ir, y)[end] == Literal(5)                      # the back edge's
    check(ir)
    # ... and a callback that leaves a transfer into the loop short of the new slot
    ir, wh = while_ir()
    before_r, after_r = regions(ir, wh)
    c = terminator(ir, before_r)
    @test_throws ArgumentError add_loop_state!(ir, wh, Int, [Literal(5)]) do rs, args
        y = terminator(ir, after_r)
        RegionIR.replace!(ir, y, K_YIELD, first(operands(ir, y)))
        term -> Any[Literal(1)]
    end
    @test operands(ir, c)[end] == last(arguments(ir, before_r))

    # no state: the callback still walks, nothing is added
    ir, fo = for_ir()
    called[] = false
    @test add_loop_state!((rs, args) -> (called[] = true; @test args == [[]];
                                         _ -> error()), ir, fo, Int, []) == []
    @test called[] && length(results(ir, fo)) == 1
end

end
