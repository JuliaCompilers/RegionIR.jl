# Loop-continuation extraction on `:exits` output: what it moves, what it leaves, and
# execution through export against Julia.

using RegionIR: IR, ROOT, Op, Value, Literal, Builder, kind, ops, regions, operands,
                results, arguments, edges, target, walk, verify, natural_loop, completion,
                extract_continuations!, code_structured, loop!, if!, block!, yield!,
                break!, continue!, return!, value!, unreachable!, add!,
                K_LOOP, K_BLOCK, K_IF, K_YIELD, K_BREAK, K_CONTINUE, K_RETURN,
                K_UNREACHABLE, K_JL_CALL

xc_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
xc_ops(ir, k) = filter(op -> kind(ir, op) == k, xc_ops(ir))
xc_text(ir) = sprint(show, MIME"text/plain"(), ir)

# Lift `f` at `tt`, extract, verify, and compare the export with `f` on every input.
function extracted_matches(f, tt, inputs)
    ir, _ = only(code_structured(f, tt))
    out = extract_continuations!(ir)
    verify(ir; profile = :exits)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    oc = rt_lower(back)
    return all(args -> isequal(f(args...), oc(args...)), inputs), ir, out
end

# two exits to a common suffix, each with its own value for it
function xc_merge(v::Vector{Int}, t::Int)
    i = 1
    local r
    while true
        x = v[i]
        if x == t
            r = x * 2
            break
        end
        if i >= length(v)
            r = -i
            break
        end
        i += 1
    end
    s = r + i
    return s * 3
end

# two exits, each with its own returning tail
function xc_returns(v::Vector{Int}, t::Int)
    i = 1
    while true
        x = v[i]
        x == t && return x * 2
        i >= length(v) && return -i - 7
        i += 1
    end
end

# an early return of a value with no code of its own, and a tail after the loop
function xc_bare(v::Vector{Int}, t::Int)
    i = 1
    while i <= length(v)
        x = @inbounds v[i]
        x == t && return t
        i += 1
    end
    return i * 2 + 1
end

# a loop's one exit, whose tail reads the loop's carries
function xc_tail(n::Int)
    i = 0
    s = 0
    while i < n
        s += i * i
        i += 1
    end
    return s * 2 + i
end

# two loops in sequence: extracting the first moves the second, whose operand then
# reads the first one's result
function xc_twice(n::Int)
    i = 0
    while i < n
        i += 2
    end
    j = i
    while j > 3
        j -= 3
    end
    return i * 10 + j
end

# a loop whose exit ends a GC preservation region begun in it
function xc_preserve(x::Vector{Int}, n::Int)
    i = 0
    while true
        token = Base.@_gc_preserve_begin x
        if i >= n
            GC.safepoint()
            Base.@_gc_preserve_end token
            return i
        end
        Base.@_gc_preserve_end token
        i += 1
    end
end

# A region owner whose region must end in `unreachable`, and a terminator that
# completes its owner as `yield` does.
const XC_SINK = RegionIR.register_kind!(:xctest, :sink; regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [RegionIR.entry(only(regions(ir, op)))]),
    check = (ir, op) -> kind(ir, RegionIR.terminator(ir, only(regions(ir, op)))) == K_UNREACHABLE ?
                        String[] : ["the region of a sink must end in unreachable"])
const XC_FINISH = RegionIR.register_kind!(:xctest, :finish; operands = [Symbol("values...")],
                                          terminator = RegionIR.OWNER_DIRECTED)

# a return from an inner loop, the only way out of both
function xc_nested(t::Int)
    i = 0
    while true
        j = 0
        while j <= i
            if i * j >= t
                return i * 100 + j
            end
            j += 1
        end
        i += 1
    end
end

@testset "extract" begin

@testset "two exits to a common suffix" begin
    inputs = [([1, 5, 3], 5), ([1, 2, 3], 9), ([7], 7), ([4, 4], 4)]
    ir, _ = only(code_structured(xc_merge, Tuple{Vector{Int}, Int}))
    lp = only(xc_ops(ir, K_LOOP))
    merge = only(filter(blk -> !isempty(results(ir, blk)), xc_ops(ir, K_BLOCK)))
    r = only(results(ir, merge))
    i = only(arguments(ir, only(regions(ir, lp))))
    @test extract_continuations!(ir) == [lp => :extracted]
    verify(ir; profile = :exits)
    oc = rt_lower(CC.IRCode(ir))
    @test all(args -> oc(args...) == xc_merge(args...), inputs)
    # the merge label is gone; the loop took over its result and has a fresh one for `i`
    @test !RegionIR.isalive(ir, merge)
    @test all(blk -> isempty(results(ir, blk)), xc_ops(ir, K_BLOCK))
    res = collect(results(ir, lp))
    @test length(res) == 2 && res[1] == r && res[2] != i
    # the suffix follows the loop once, reading both
    tail = collect(ops(ir, ROOT))
    k = findfirst(==(lp), tail)
    @test kind(ir, tail[end]) == K_RETURN && length(tail) - k == 3
    @test Set(RegionIR.value(o) for o in operands(ir, tail[k + 1]) if RegionIR.isvalue(o)) == Set(res)
    @test count(op -> kind(ir, op) == K_RETURN, xc_ops(ir)) == 1
    # both exits break to the loop with their own value for `r`, and `i`
    brk = filter(op -> target(ir, only(edges(ir, op))) == completion(lp), xc_ops(ir, K_BREAK))
    @test length(brk) == 2
    args = [collect(RegionIR.arguments(ir, only(edges(ir, op)))) for op in brk]
    @test all(a -> length(a) == 2 && RegionIR.value(a[2]) == i, args)
    @test allunique(first.(args))
    @test all(a -> kind(ir, RegionIR.def(ir, RegionIR.value(a[1])).op) == K_JL_CALL, args)
    # the loop's region ends in its back edge
    @test kind(ir, last(collect(ops(ir, only(regions(ir, lp)))))) == K_CONTINUE
    # idempotent
    before = xc_text(ir)
    @test extract_continuations!(ir) == [lp => :none]
    @test xc_text(ir) == before
end

@testset "distinct returning tails" begin
    ir, _ = only(code_structured(xc_returns, Tuple{Vector{Int}, Int}))
    before = xc_text(ir)
    lp = only(xc_ops(ir, K_LOOP))
    @test extract_continuations!(ir) == [lp => :several]
    @test xc_text(ir) == before
    @test count(op -> kind(ir, op) == K_RETURN, xc_ops(ir)) == 2
    ok, _, _ = extracted_matches(xc_returns, Tuple{Vector{Int}, Int},
                                 [([1, 5, 3], 5), ([1, 2, 3], 9)])
    @test ok
    # f2 of PLAN §1 returns from its loop in two places too
    ir, _ = only(code_structured(f2, Tuple{Vector{Int}, Int}))
    @test last.(extract_continuations!(ir)) == [:several]
end

@testset "a bare return stays an exit" begin
    ok, ir, out = extracted_matches(xc_bare, Tuple{Vector{Int}, Int},
                                    [([1, 5, 3], 5), ([1, 2, 3], 9), (Int[], 1)])
    @test ok
    lp = only(xc_ops(ir, K_LOOP))
    @test out == [lp => :extracted]
    rets = xc_ops(ir, K_RETURN)
    @test length(rets) == 2
    @test count(r -> RegionIR.encloses(ir, only(regions(ir, lp)), RegionIR.parent(ir, r)), rets) == 1
    @test kind(ir, last(collect(ops(ir, ROOT)))) == K_RETURN
end

@testset "a tail that reads the carries" begin
    ok, ir, out = extracted_matches(xc_tail, Tuple{Int}, [(n,) for n in -1:5])
    @test ok
    lp = only(xc_ops(ir, K_LOOP))
    @test out == [lp => :extracted]
    # fresh results stand for the carries the tail reads
    body = only(regions(ir, lp))
    @test length(results(ir, lp)) == 2
    @test isempty(intersect(results(ir, lp), arguments(ir, body)))
    # what is left in the loop's region beside the natural loop is the exit edge
    inside = filter(op -> RegionIR.encloses(ir, body, RegionIR.parent(ir, op)), xc_ops(ir))
    @test all(op -> kind(ir, op) in (K_YIELD, K_BREAK), setdiff(inside, natural_loop(ir, lp)))
    @test kind(ir, last(collect(ops(ir, ROOT)))) == K_RETURN
end

@testset "a return from an inner loop" begin
    ok, ir, out = extracted_matches(xc_nested, Tuple{Int}, [(t,) for t in 0:12])
    @test ok
    outer, inner = xc_ops(ir, K_LOOP)
    @test RegionIR.encloses(ir, only(regions(ir, outer)), RegionIR.parent(ir, inner))
    @test out == [outer => :extracted, inner => :extracted]
    # the return follows the outer loop; the inner loop's exit, which goes on with the
    # outer one, follows the inner loop
    @test kind(ir, last(collect(ops(ir, ROOT)))) == K_RETURN
    @test kind(ir, last(collect(ops(ir, only(regions(ir, outer)))))) == K_CONTINUE
    @test any(op -> target(ir, only(edges(ir, op))) == completion(outer), xc_ops(ir, K_BREAK))
end

@testset "two loops in sequence" begin
    ok, ir, out = extracted_matches(xc_twice, Tuple{Int}, [(n,) for n in -1:9])
    @test ok
    first_, second = xc_ops(ir, K_LOOP)
    @test out == [first_ => :extracted, second => :extracted]
    @test RegionIR.parent(ir, first_) == RegionIR.parent(ir, second) == ROOT
    @test any(o -> RegionIR.isvalue(o) && RegionIR.value(o) in results(ir, first_),
              operands(ir, second))
end

# A preservation token cannot reach `gc_preserve_end` through a loop result.
@testset "a GC preservation token" begin
    ok, ir, out = extracted_matches(xc_preserve, Tuple{Vector{Int}, Int}, [([1], n) for n in 0:3])
    @test ok
    @test last.(out) == [:unsupported]
    code = CC.IRCode(ir)
    for st in code.stmts.stmt
        Meta.isexpr(st, :gc_preserve_end) || continue
        @test all(a -> Meta.isexpr(code.stmts.stmt[a.id], :gc_preserve_begin), st.args)
    end
end

# Built by hand: a merge label whose body also falls through to it, and a continuation
# that reads a value the loop defines besides the label's result.
@testset "a label that falls through" begin
    jl(b, f, args...) = value!(b, K_JL_CALL, Literal(f), args...; type = Int)
    jb(b, f, args...) = value!(b, K_JL_CALL, Literal(f), args...; type = Bool)
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = loop!(b, Literal(0)) do body, (i,), lp
        i2 = jl(body, Core.Intrinsics.add_int, i, Literal(1))
        blk = block!(body; types = (Int,)) do bb, blk
            c = jb(bb, Core.Intrinsics.slt_int, i2, n)
            if!(bb, c) do t, e, _
                d = jb(t, Core.Intrinsics.slt_int, Literal(5), i2)
                if!(t, d) do t2, e2, _
                    break!(t2, blk, i2)
                    yield!(e2)
                end
                continue!(t, lp, i2)
                yield!(e)
            end
            m = jl(bb, Core.Intrinsics.mul_int, i2, Literal(3))
            yield!(bb, m)
        end
        r = jl(body, Core.Intrinsics.add_int, only(results(ir, blk)), i)
        return!(body, r)
    end
    unreachable!(b)
    ir.ext = fresh_info(Any[Tuple{}, Int])
    verify(ir; profile = :exits)
    ref = rt_lower(CC.IRCode(ir))
    blk = only(xc_ops(ir, K_BLOCK))
    res = only(results(ir, blk))
    RegionIR.uses(ir, res)              # build the use index
    heard = Symbol[]
    RegionIR.listen!((_, ev) -> push!(heard, ev.kind), ir)
    @test extract_continuations!(ir) == [lp => :extracted]
    verify(ir; profile = :exits)
    @test heard == [:restructured]
    @test !RegionIR.has_useindex(ir)
    @test isempty(xc_ops(ir, K_BLOCK))
    # the loop took over the label's result, and has a fresh one for `i`
    @test results(ir, lp)[1] == res && length(results(ir, lp)) == 2
    brk = xc_ops(ir, K_BREAK)
    @test length(brk) == 2 && all(op -> target(ir, only(edges(ir, op))) == completion(lp), brk)
    @test all(op -> length(RegionIR.arguments(ir, only(edges(ir, op)))) == 2, brk)
    @test RegionIR.nuses(ir, res) == 1
    @test RegionIR.has_useindex(ir) && isempty(RegionIR.check_useindex(ir))
    oc = rt_lower(CC.IRCode(ir))
    @test all(k -> oc(k) == ref(k), -1:9)
    @test oc(3) == 3 * 3 + 2 && oc(9) == 6 + 5
end

# A loop that completes already: its continuation cannot take its completion.
@testset "a loop that completes" begin
    jl(b, f, args...) = value!(b, K_JL_CALL, Literal(f), args...; type = Int)
    jb(b, f, args...) = value!(b, K_JL_CALL, Literal(f), args...; type = Bool)
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = loop!(b, Literal(0); types = (Int,)) do body, (i,), lp
        c = jb(body, Core.Intrinsics.slt_int, i, n)
        if!(body, c) do t, e, _
            yield!(t)
            break!(e, lp, i)
        end
        d = jb(body, Core.Intrinsics.slt_int, Literal(5), i)
        if!(body, d) do t, e, _
            return!(t, jl(t, Core.Intrinsics.mul_int, i, Literal(2)))
            yield!(e)
        end
        continue!(body, lp, jl(body, Core.Intrinsics.add_int, i, Literal(1)))
    end
    return!(b, only(results(ir, lp)))
    ir.ext = fresh_info(Any[Tuple{}, Int])
    verify(ir; profile = :exits)
    before = xc_text(ir)
    @test extract_continuations!(ir) == [lp => :unsupported]
    @test xc_text(ir) == before
end

# Built by hand in the test dialect: a label named by token is kept.
@testset "a label named by token" begin
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    local blk
    lp = loop!(b, Literal(0)) do body, (i,), lp
        blk = block!(body; types = (Int,)) do bb, blk
            c = value!(bb, RegionIR.K_TEST_LT, i, n)
            if!(bb, c) do t, e, _
                continue!(t, lp, value!(t, RegionIR.K_TEST_ADD, i, Literal(1)))
                yield!(e)
            end
            yield!(bb, i)
        end
        return!(body, value!(body, RegionIR.K_TEST_ADD, only(results(ir, blk)), Literal(1)))
    end
    unreachable!(b)
    insert!(ir, RegionIR.before(lp), RegionIR.K_TEST_REF, RegionIR.Token(blk))
    verify(ir; profile = :exits)
    @test extract_continuations!(ir) == [lp => :extracted]
    verify(ir; profile = :exits)
    @test only(xc_ops(ir, K_BLOCK)) == blk
    @test RegionIR.next_op(ir, blk) == RegionIR.terminator(ir, only(regions(ir, lp)))
    @test kind(ir, RegionIR.next_op(ir, blk)) == K_BREAK
    @test RegionIR.value(only(RegionIR.arguments(ir, only(edges(ir, RegionIR.next_op(ir, blk)))))) ==
          only(results(ir, blk))
end

# A continuation with a `continue` that control never reaches cannot move: the
# `continue` would be out of its loop.
@testset "a dead continue" begin
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = loop!(b, Literal(0)) do body, (i,), lp
        c = value!(body, RegionIR.K_TEST_LT, i, n)
        if!(body, c) do t, e, _
            continue!(t, lp, value!(t, RegionIR.K_TEST_ADD, i, Literal(1)))
            add!(e, RegionIR.K_TEST_EFFECT, i)
            block!(e) do bb, _
                return!(bb, i)
            end
            continue!(e, lp, i)
        end
        unreachable!(body)
    end
    unreachable!(b)
    verify(ir; profile = :exits)
    before = xc_text(ir)
    @test extract_continuations!(ir) == [lp => :unsupported]
    @test xc_text(ir) == before
end

# The continuation ends the loop's region in its place: not where that region's owner
# wants another terminator.
@testset "a region that must end in unreachable" begin
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    local lp
    RegionIR.build!(b, XC_SINK; regions = 1) do sink
        sb = Builder(ir, RegionIR.at_end(only(regions(ir, sink))))
        lp = loop!(sb, Literal(0)) do body, (i,), lp
            c = value!(body, RegionIR.K_TEST_LT, i, n)
            if!(body, c) do t, e, _
                continue!(t, lp, value!(t, RegionIR.K_TEST_ADD, i, Literal(1)))
                yield!(e)
            end
            return!(body, value!(body, RegionIR.K_TEST_ADD, i, Literal(2)))
        end
        unreachable!(sb)
    end
    unreachable!(b)
    verify(ir; profile = :exits)
    before = xc_text(ir)
    @test extract_continuations!(ir) == [lp => :unsupported]
    @test xc_text(ir) == before
end

# A label completed by a terminator other than `yield` is kept.
@testset "a label with another terminator" begin
    ir = IR([Any, Int])
    n = arguments(ir, ROOT)[2]
    b = Builder(ir)
    local blk
    lp = loop!(b, Literal(0)) do body, (i,), lp
        blk = block!(body; types = (Any,)) do bb, blk
            c = value!(bb, RegionIR.K_TEST_LT, i, n)
            if!(bb, c) do t, e, _
                continue!(t, lp, value!(t, RegionIR.K_TEST_ADD, i, Literal(1)))
                yield!(e)
            end
            add!(bb, XC_FINISH, i)
        end
        return!(body, value!(body, RegionIR.K_TEST_ADD, only(results(ir, blk)), Literal(1)))
    end
    unreachable!(b)
    verify(ir; profile = :exits)
    @test extract_continuations!(ir) == [lp => :extracted]
    verify(ir; profile = :exits)
    @test RegionIR.isalive(ir, blk) && kind(ir, RegionIR.next_op(ir, blk)) == K_BREAK
end

@testset "corpus shapes" begin
    for (f, tt, inputs) in ((f1, Tuple{Int, Bool}, [(3, true)]),
                            (f3, Tuple{Int, Int}, [(1, 2), (-1, 2), (1, -2)]))
        ok, _, out = extracted_matches(f, tt, inputs)
        @test ok && isempty(out)
    end
end

end
