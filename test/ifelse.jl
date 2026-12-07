# If/else recovery on `:exits` output: the shapes it rewrites, what it leaves, and
# execution through export against Julia.

using RegionIR: IR, ROOT, Op, Literal, Builder, add!, kind, ops, regions, operands, results,
                arguments, edges, target, walk, verify, completion, completed_op,
                form_ifelse!, extract_continuations!, code_structured, loop!, if!, block!,
                yield!, break!, continue!, return!, value!, unreachable!,
                K_LOOP, K_BLOCK, K_IF, K_YIELD, K_BREAK, K_RETURN

ie_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
ie_ops(ir, k) = filter(op -> kind(ir, op) == k, ie_ops(ir))
ie_text(ir) = sprint(show, MIME"text/plain"(), ir)
ie_target(ir, b) = completed_op(target(ir, only(edges(ir, b))))
# `break`s to a `block` or an `if`: what a C emitter spells `goto`, unless it falls out
ie_jumps(ir) = count(b -> kind(ir, ie_target(ir, b)) != K_LOOP, ie_ops(ir, K_BREAK))

# Lift `f` at `tt` (extracting loop continuations first), run the pass, verify, and
# compare the export with `f` on every input.
function ifelse_matches(f, tt, inputs; extract = true)
    ir, _ = only(code_structured(f, tt))
    return ifelse_matches(f, ir, inputs; extract)
end
function ifelse_matches(f, ir::IR, inputs; extract = true)
    extract && extract_continuations!(ir)
    n = form_ifelse!(ir)
    verify(ir; profile = :exits)
    oc = rt_lower(CC.IRCode(ir))
    return all(args -> isequal(f(args...), oc(args...)), inputs), ir, n
end

# an if/elseif/else whose first arm holds another if/else, merging into one value
function ie_diamond(x::Int, y::Int)
    if x > 0
        if y > 0
            r = x + y
        else
            r = x - y
        end
    elseif x < -5
        r = 2x
    else
        r = y * 3
    end
    return r + 1
end

# an else-if chain with an arm that returns
function ie_chain(x::Int)
    if x == 1
        r = 10
    elseif x == 2
        r = 20
    elseif x == 3
        r = 30
    elseif x == 4
        return -1
    else
        r = x
    end
    return r * 2
end

# a merge of two values
function ie_pair(x::Int, y::Int)
    if x > y
        a = x; b = y
    elseif x == 0
        a = 1; b = 2
    else
        a = y; b = x
    end
    return a - b
end

# a value undefined on one path
function ie_undef(x::Int)
    if x > 0
        y = x * 2
    end
    if x > 5
        return y
    end
    return 0
end

# breaks from guards nested three deep
function ie_nested(x::Int, y::Int, z::Int)
    if x > 0
        if y > 0
            if z > 0
                r = 1
            else
                r = 2
            end
        else
            r = 3
        end
        s = r + y
    else
        if z > 0
            s = 4
        else
            s = 5
        end
    end
    return s * x
end

# merges without values: side effects only
@noinline ie_note(log::Vector{Int}, k::Int) = (push!(log, k); nothing)
function ie_effects(log::Vector{Int}, x::Int)
    if x > 3
        ie_note(log, 1)
    elseif x > 1
        ie_note(log, 2)
    elseif x == 0
        ie_note(log, 3)
    end
    ie_note(log, 4)
    return length(log)
end

@noinline ie_maythrow(x::Int) = x == 3 ? error("three") : x

# guards in a loop, leaving it with values for the code after it
function ie_loop(v::Vector{Int}, t::Int)
    r = 0
    for i in eachindex(v)
        if v[i] == t
            r = i
            break
        end
        if v[i] < 0
            r = -i
            break
        end
    end
    return r + 1
end

const IE_CHECKED = RegionIR.register_kind!(:ietest, :checked; check = (ir, op) -> String[])

@testset "ifelse" begin

@testset "an if/elseif/else with a nested if/else" begin
    inputs = [(a, b) for a in -7:7 for b in -2:2]
    ir, _ = only(code_structured(ie_diamond, Tuple{Int, Int}))
    merges = filter(blk -> !isempty(results(ir, blk)), ie_ops(ir, K_BLOCK))
    vals = reduce(vcat, [collect(results(ir, blk)) for blk in merges])
    @test ie_jumps(ir) == 3
    ok, ir, n = ifelse_matches(ie_diamond, ir, inputs)
    @test ok && n == 3
    @test isempty(ie_ops(ir, K_BLOCK)) && isempty(ie_ops(ir, K_BREAK))
    # the merges' values are now results of `if`s, keeping their ids
    @test all(v -> kind(ir, RegionIR.def(ir, v).op) == K_IF, vals)
    @test length(ie_ops(ir, K_IF)) == 3
    @test all(op -> length(results(ir, op)) == 1, ie_ops(ir, K_IF))
    # every arm ends in a `yield`
    @test all(op -> all(r -> kind(ir, RegionIR.terminator(ir, r)) == K_YIELD, regions(ir, op)),
              ie_ops(ir, K_IF))
    # idempotent
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
    # it uses only what `:single_exit` allows
    verify(ir; profile = :single_exit)
end

@testset "an else-if chain with a returning arm" begin
    ok, ir, n = ifelse_matches(ie_chain, Tuple{Int}, [(a,) for a in -1:6])
    @test ok && n == 3
    @test isempty(ie_ops(ir, K_BREAK)) && isempty(ie_ops(ir, K_BLOCK))
    # the chain nests: each `if` after the first is in an arm of the one before
    ifs = ie_ops(ir, K_IF)
    @test length(ifs) == 4
    @test all(k -> RegionIR.owner(ir, RegionIR.parent(ir, ifs[k])) == ifs[k - 1], 2:4)
    @test count(op -> kind(ir, op) == K_RETURN, ie_ops(ir)) == 2
    @test form_ifelse!(ir) == 0
    verify(ir; profile = :single_exit)
end

@testset "two values, and an undefined one" begin
    ok, ir, n = ifelse_matches(ie_pair, Tuple{Int, Int}, [(a, b) for a in -2:2 for b in -2:2])
    @test ok && n == 2
    @test isempty(ie_ops(ir, K_BREAK))
    @test all(op -> length(results(ir, op)) == 2, filter(op -> !isempty(results(ir, op)), ie_ops(ir, K_IF)))
    ok, ir, n = ifelse_matches(ie_undef, Tuple{Int}, [(a,) for a in -1:7])
    @test ok && n == 1
    # the arm where `y` is undefined yields an absent value
    ys = filter(op -> kind(ir, op) == K_YIELD && any(RegionIR.isabsent, operands(ir, op)), ie_ops(ir))
    @test length(ys) == 1
end

@testset "breaks from nested guards" begin
    ok, ir, n = ifelse_matches(ie_nested, Tuple{Int, Int, Int},
                               [(a, b, c) for a in -1:1 for b in -1:1 for c in -1:1])
    @test ok && n == 4
    @test isempty(ie_ops(ir, K_BREAK)) && isempty(ie_ops(ir, K_BLOCK))
    verify(ir; profile = :single_exit)
end

@testset "merges without values" begin
    f = (x, log) -> ie_effects(log, x)
    log1, log2 = Int[], Int[]
    ir, _ = only(code_structured(ie_effects, Tuple{Vector{Int}, Int}))
    @test form_ifelse!(ir) == 3
    verify(ir; profile = :exits)
    @test ie_jumps(ir) == 0
    @test all(op -> isempty(results(ir, op)), ie_ops(ir, K_IF))
    oc = rt_lower(CC.IRCode(ir))
    for x in -1:5
        empty!(log1); empty!(log2)
        @test ie_effects(log1, x) == oc(log2, x) && log1 == log2
    end
    # without results, it is what the arms hold that marks the `if`s made
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
end

@testset "guards in a loop" begin
    inputs = [([1, 2, 3], 2), ([1, -2, 3], 3), ([1, 2], 9), (Int[], 1)]
    for extract in (true, false)
        ok, ir, n = ifelse_matches(ie_loop, Tuple{Vector{Int}, Int}, inputs; extract)
        @test ok && n > 0
        @test form_ifelse!(ir) == 0
    end
end

@testset "Base functions" begin
    # loop-free: every jump goes, and the output is in `:single_exit` form
    xs = (-10.0, -1.0, -0.0, 0.0, 0.3, 1.0, 3.0, 1e5, 1e300, NaN)
    ok, ir, n = ifelse_matches(sin, Tuple{Float64}, [(x,) for x in xs])
    @test ok && n > 0 && ie_jumps(ir) == 0
    verify(ir; profile = :single_exit)
    ok, ir, n = ifelse_matches(log, Tuple{Float64}, [(x,) for x in (0.0, 1e-310, 0.5, 1.0, 2.0, 1e300, Inf, NaN)])
    @test ok && n > 0 && ie_jumps(ir) == 0
    ok, ir, n = ifelse_matches(exp, Tuple{Float64}, [(x,) for x in (-1000.0, -10.0, -1e-20, 0.0, 0.5, 10.0, 709.0, 1000.0, NaN)])
    @test ok && n > 0
    @test form_ifelse!(ir) == 0
    ok, ir, n = ifelse_matches(^, Tuple{Float64, Float64},
                               [(x, y) for x in (0.5, 2.0, 3.0, 1e-300) for y in (0.5, 2.0, -1.5, 100.0, 1e10)])
    @test ok && n > 0
    @test form_ifelse!(ir) == 0
end

# Built by hand in the test dialect: the guard's arm leaves the block from inside a loop.
@testset "a break from a loop" begin
    ir = IR([Any, Bool, Int])
    _, c, n = arguments(ir, ROOT)
    b = Builder(ir)
    blk = block!(b; types = (Any,)) do bb, blk
        if!(bb, c) do t, e, _
            loop!(t, Literal(0)) do body, (i,), lp
                d = value!(body, RegionIR.K_TEST_LT, i, n)
                if!(body, d) do t2, e2, _
                    break!(t2, blk, i)
                    yield!(e2)
                end
                continue!(body, lp, value!(body, RegionIR.K_TEST_ADD, i, Literal(1)))
            end
            unreachable!(t)
            yield!(e)
        end
        yield!(bb, value!(bb, RegionIR.K_TEST_ADD, n, Literal(1)))
    end
    return!(b, only(results(ir, blk)))
    verify(ir; profile = :exits)
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
end

# A break across a merge: the code after the merge is reached on two paths, so the
# break stays, while the merge's own break goes.
@testset "a break across a merge" begin
    ir = IR([Any, Bool, Bool, Int])
    _, a, c, n = arguments(ir, ROOT)
    b = Builder(ir)
    local brk
    blk = block!(b; types = (Any,)) do bb, blk
        block!(bb) do b2, blk2
            if!(b2, a) do t, e, _
                break!(t, blk2)
                yield!(e)
            end
            if!(b2, c) do t, e, _
                brk = break!(t, blk, Literal(1))
                yield!(e)
            end
            yield!(b2)
        end
        yield!(bb, value!(bb, RegionIR.K_TEST_ADD, n, Literal(2)))
    end
    return!(b, only(results(ir, blk)))
    verify(ir; profile = :exits)
    @test form_ifelse!(ir) == 1
    verify(ir; profile = :exits)
    @test only(ie_ops(ir, K_BLOCK)) == blk
    @test only(ie_ops(ir, K_BREAK)) == brk && ie_target(ir, brk) == blk
    @test form_ifelse!(ir) == 0
end

# One break to the block cannot go (it leaves a loop): the guard before it still
# becomes an if/else, and the block stays as the loop's target.
@testset "a block that stays" begin
    ir = IR([Any, Bool, Bool, Int])
    _, a, c, n = arguments(ir, ROOT)
    b = Builder(ir)
    blk = block!(b; types = (Any,)) do bb, blk
        if!(bb, a) do t, e, _
            loop!(t, Literal(0)) do body, (i,), lp
                break!(body, blk, i)
            end
            unreachable!(t)
            yield!(e)
        end
        if!(bb, c) do t, e, _
            break!(t, blk, Literal(1))
            yield!(e)
        end
        yield!(bb, value!(bb, RegionIR.K_TEST_ADD, n, Literal(2)))
    end
    return!(b, only(results(ir, blk)))
    verify(ir; profile = :exits)
    res = only(results(ir, blk))
    @test form_ifelse!(ir) == 1
    verify(ir; profile = :exits)
    @test only(ie_ops(ir, K_BLOCK)) == blk && only(results(ir, blk)) == res
    body = collect(ops(ir, only(regions(ir, blk))))
    @test kind(ir, body[end]) == K_YIELD && kind(ir, body[end - 1]) == K_IF
    @test length(results(ir, body[end - 1])) == 1
    @test ie_target(ir, only(ie_ops(ir, K_BREAK))) == blk
    @test form_ifelse!(ir) == 0
end

# The break that leaves a loop breaks to the `if` that takes over the block's result,
# so the block can go.
@testset "a break from a loop, retargeted" begin
    ts = Any[Tuple{}, Bool, Int]
    ir = IR(ts; ext = fresh_info(ts))
    _, a, n = arguments(ir, ROOT)
    b = Builder(ir)
    local residual
    blk = block!(b; types = (Int,)) do body, blk
        if!(body, a) do t, e, _
            break!(t, blk, n)
            yield!(e)
        end
        loop!(body) do lb, _, _
            residual = break!(lb, blk, Literal(17))
        end
        unreachable!(body)
    end
    v = only(results(ir, blk))
    return!(b, v)
    verify(ir; profile = :exits)
    ref = rt_lower(CC.IRCode(ir))
    @test form_ifelse!(ir) == 1
    verify(ir; profile = :exits)
    x = RegionIR.def(ir, v).op
    @test kind(ir, x) == K_IF && isempty(ie_ops(ir, K_BLOCK))
    @test ie_target(ir, residual) == x
    oc = rt_lower(CC.IRCode(ir))
    @test [oc(c, 9) for c in (false, true)] == [ref(c, 9) for c in (false, true)] == [17, 9]
end

# A merge without values whose code ends in a break to an outer one: the inner `if` made
# is a guard for the outer block once the inner block is dissolved, in the same run.
@testset "a guard exposed by dissolving" begin
    ir = IR([Any, Bool])
    _, c = arguments(ir, ROOT)
    b = Builder(ir)
    outer = block!(b) do body, outer
        block!(body) do ib, inner
            if!(ib, c) do t, e, _
                break!(t, inner)
                yield!(e)
            end
            break!(ib, outer)
        end
        add!(body, RegionIR.K_TEST_EFFECT, c)
        yield!(body)
    end
    return!(b, Literal(nothing))
    verify(ir; profile = :exits)
    @test form_ifelse!(ir) == 2
    verify(ir; profile = :exits)
    @test isempty(ie_ops(ir, K_BLOCK)) && isempty(ie_ops(ir, K_BREAK))
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
end

# What a token names keeps what it does: a named block stays (its guard is rewritten),
# a named break keeps its target, a named yield its owner.
@testset "named by token" begin
    function build(named)
        ir = IR([Any, Bool, Bool, Int])
        _, a, c, n = arguments(ir, ROOT)
        b = Builder(ir)
        local brk, y
        blk = block!(b; types = (Any,)) do bb, blk
            if!(bb, a) do t, e, _
                break!(t, blk, Literal(1))
                yield!(e)
            end
            if!(bb, c) do t, e, _
                brk = break!(t, blk, n)
                yield!(e)
            end
            y = yield!(bb, value!(bb, RegionIR.K_TEST_ADD, n, Literal(2)))
        end
        return!(b, only(results(ir, blk)))
        it = named == :block ? blk : named == :break ? brk : y
        insert!(ir, RegionIR.before(blk), RegionIR.K_TEST_REF, RegionIR.Token(it))
        verify(ir; profile = :exits)
        return ir, blk, brk, y
    end
    ir, blk, _, _ = build(:block)
    @test form_ifelse!(ir) == 2
    verify(ir; profile = :exits)
    @test only(ie_ops(ir, K_BLOCK)) == blk && isempty(ie_ops(ir, K_BREAK))
    # the first guard goes; the named break stays a break to the block, which stays
    ir, blk, brk, _ = build(:break)
    @test form_ifelse!(ir) == 1
    verify(ir; profile = :exits)
    @test only(ie_ops(ir, K_BLOCK)) == blk && only(ie_ops(ir, K_BREAK)) == brk
    @test ie_target(ir, brk) == blk
    @test form_ifelse!(ir) == 0
    ir, blk, _, y = build(:yield)
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
    # a named `return` moves into an arm and still returns
    ir = IR([Any, Bool, Bool])
    _, a, c = arguments(ir, ROOT)
    b = Builder(ir)
    local ret
    blk = block!(b) do body, blk
        if!(body, a) do t, e, _
            if!(t, c) do t2, e2, _
                break!(t2, blk)
                yield!(e2)
            end
            ret = return!(t, Literal(1))
            yield!(e)
        end
        yield!(body)
    end
    insert!(ir, RegionIR.before(blk), RegionIR.K_TEST_REF, RegionIR.Token(ret))
    return!(b, Literal(2))
    verify(ir; profile = :exits)
    @test form_ifelse!(ir) == 1
    verify(ir; profile = :exits)
    @test isempty(ie_ops(ir, K_BREAK)) && isempty(ie_ops(ir, K_BLOCK))
    @test RegionIR.isalive(ir, ret)
    @test form_ifelse!(ir) == 0
end

@testset "edit protocol" begin
    ir, _ = only(code_structured(ie_diamond, Tuple{Int, Int}))
    RegionIR.uses(ir, first(RegionIR.arguments(ir, ROOT)))      # build the use index
    heard = Symbol[]
    RegionIR.listen!((_, ev) -> push!(heard, ev.kind), ir)
    @test form_ifelse!(ir) == 3
    @test heard == [:restructured]
    @test !RegionIR.has_useindex(ir)
    RegionIR.uses(ir, first(RegionIR.arguments(ir, ROOT)))
    @test isempty(RegionIR.check_useindex(ir))
    @test form_ifelse!(ir) == 0
    @test heard == [:restructured]
    # not while an operation is being built
    b = Builder(ir, RegionIR.before(last(collect(ops(ir, ROOT)))))
    @test_throws Exception block!(b) do bb, _
        form_ifelse!(ir)
        yield!(bb)
    end
end

@testset "what it leaves alone" begin
    # `:single_exit` output has no break it could replace
    for promote in (false, true)
        ir, _ = only(code_structured(ie_loop, Tuple{Vector{Int}, Int}; profile = :single_exit, promote))
        before = ie_text(ir)
        @test form_ifelse!(ir) == 0
        @test ie_text(ir) == before
    end
    # an operation whose kind has a check, which may depend on what surrounds it:
    # the whole function stays
    ir = IR([Any, Bool, Int])
    _, c, n = arguments(ir, ROOT)
    b = Builder(ir)
    blk = block!(b; types = (Any,)) do bb, blk
        if!(bb, c) do t, e, _
            break!(t, blk, n)
            yield!(e)
        end
        add!(bb, IE_CHECKED)
        yield!(bb, value!(bb, RegionIR.K_TEST_ADD, n, Literal(2)))
    end
    return!(b, only(results(ir, blk)))
    verify(ir; profile = :exits)
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
    # an unstructured island
    f = x -> try; ie_maythrow(x) > 0 ? 1 : x < -1 ? 2 : 3; catch; 0; end
    ir, _ = only(code_structured(f, Tuple{Int}; islands = :allow))
    before = ie_text(ir)
    @test form_ifelse!(ir) == 0
    @test ie_text(ir) == before
end

end
