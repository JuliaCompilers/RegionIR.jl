using RegionIR: IR, Op, Value, Literal, Absent, Token, Builder, JuliaInfo, inline!, verify,
                ROOT, arguments, operands, results, regions, kind, ops, terminator, walk,
                before, value!, return!, if!, yield!, break!, replace!, code_structured, julia_info,
                K_IF, K_YIELD, K_RETURN, K_UNREACHABLE, K_JL_CALL, K_JL_INVOKE, K_JL_VALUE

inline_printed(ir) = sprint(show, MIME"text/plain"(), ir)
inline_outcome(g, x) = try (:ok, g(x...)) catch e; (:throw, typeof(e)) end

# Inline `f` into `g(x) = f(x)` assembled from scratch, and compare the result with `f`.
function inline_into_root(f, argtypes, inputs; world = Base.get_world_counter())
    src, _ = only(code_structured(f, argtypes; profile = :single_exit, world))
    dst = IR(JuliaInfo, Any[Tuple{}, argtypes.parameters...]; world)
    b = Builder(dst)
    y = inline!(b, src, (Literal(f), arguments(dst, ROOT)[2:end]...))
    return!(b, y)
    verify(dst; profile = :single_exit)
    RegionIR.expand_loops!(dst)
    g = rt_lower(CC.IRCode(dst))
    return dst, all(x -> isequal(inline_outcome(g, x), inline_outcome(f, x)), inputs)
end

returns_in(ir) = count(op -> kind(ir, op) == K_RETURN, all_ops(ir))

il_abs(x) = x > 0 ? 2x : -x
function il_nested(x)
    if x > 0
        if x > 5
            return x - 5
        else
            return 1.0
        end
    else
        return nothing
    end
end
il_checked(x) = (x == 0 && error("zero"); x + 1)
il_tuple(x) = (x, x + 1)
il_const(x) = 7
il_sum(v) = (s = 0; for x in v; s += x; end; s)
function il_guard(x)
    x > 20 && return 3x
    return x - 1
end
# Both outer arms continue to `2x`, so the inner returns cannot become yields.
function il_mixed(x)
    if x < 0
        x < -5 && return 100
        x += 1
    else
        x > 8 && return 101
        x -= 1
    end
    return 2x
end
il_never(x) = throw(ArgumentError("never"))
il_try(x) = try; x < 0 && error(); x; catch; 0; end
il_inbounds(v, i) = (Base.@_propagate_inbounds_meta; v[i])
@noinline il_scale(x) = x > 0 ? 3x : x - 1
const JL_INLINE_CONST = 3
il_kernel(v) = (s = 0; for x in v; s += il_scale(x); end; s)

@testset "inline" begin

@testset "returns become the value of the copy" begin
    w = Base.get_world_counter()
    ints = [(-3,), (0,), (2,), (9,)]
    for (f, T, inputs) in ((il_abs, Tuple{Int}, ints), (il_nested, Tuple{Int}, ints),
                           (il_checked, Tuple{Int}, ints), (il_tuple, Tuple{Int}, ints),
                           (il_const, Tuple{Int}, ints), (identity, Tuple{Int}, ints),
                           (il_guard, Tuple{Int}, [(3,), (30,)]),
                           (il_sum, Tuple{Vector{Int}}, [(Int[],), ([1, 2, 3],)]))
        dst, ok = inline_into_root(f, T, inputs; world = w)
        @test ok
        @test returns_in(dst) == 1
    end
    # Both arms of `c ? x : y` yield to one `if` result.
    dst, _ = inline_into_root(il_abs, Tuple{Int}, []; world = w)
    i = only(op for op in all_ops(dst) if kind(dst, op) == K_IF)
    @test length(results(dst, i)) == 1
    @test all(r -> kind(dst, terminator(dst, r)) == K_YIELD, regions(dst, i))
    @test count(op -> kind(dst, op) == K_UNREACHABLE, all_ops(dst)) == 0
    # The arms of a returning tree join in a union.
    dst, _ = inline_into_root(il_nested, Tuple{Int}, []; world = w)
    outer = first(op for op in ops(dst, ROOT) if kind(dst, op) == K_IF)
    @test RegionIR.type(dst, only(results(dst, outer))) == Union{Int, Float64, Nothing}
end

@testset "a call inside a loop" begin
    w = Base.get_world_counter()
    dst, _ = only(code_structured(il_kernel, (Vector{Int},); profile = :single_exit, world = w))
    src, _ = only(code_structured(il_scale, (Int,); profile = :single_exit, world = w))
    call = only(op for op in all_ops(dst) if callee_is(dst, op, il_scale))
    y = inline!(Builder(dst, before(call)), src, collect(operands(dst, call)))
    replace!(dst, call => [y])
    verify(dst; profile = :single_exit)
    @test !any(op -> callee_is(dst, op, il_scale), all_ops(dst))
    RegionIR.expand_loops!(dst)
    g = rt_lower(CC.IRCode(dst))
    for v in (Int[], [1, -2, 3])
        @test g(v) == il_kernel(v)
    end
end

@testset "arguments" begin
    w = Base.get_world_counter()
    src, _ = only(code_structured(il_abs, (Int,); profile = :single_exit, world = w))
    dst = IR(JuliaInfo, Any[Tuple{}, Int, Float64]; world = w)
    _, x, y = arguments(dst, ROOT)
    @test clone_refused(() -> inline!(Builder(dst), src, (Literal(il_abs),)), dst)
    @test clone_refused(() -> inline!(Builder(dst), src, (Literal(il_abs), y)), dst)
    @test clone_refused(() -> inline!(Builder(dst), src, (Literal(il_abs), Absent())), dst)
    @test clone_refused(() -> inline!(Builder(dst), src, (Literal(il_abs), Literal(1.0))), dst)
    @test clone_refused(() -> inline!(Builder(dst), src, (Literal(il_tuple), x)), dst)
    @test clone_refused(() -> inline!(Builder(dst), dst, (Literal(il_abs), x)), dst)
    # A literal argument is at least as precise as the inferred `Int`.
    b = Builder(dst)
    r = inline!(b, src, (Literal(il_abs), Literal(-4)))
    return!(b, r)
    verify(dst; profile = :single_exit)
    @test rt_lower(CC.IRCode(dst))(1, 2.0) == 4
    # A constant binding is passed as its value.
    dst = IR(JuliaInfo, Any[Tuple{}, Int]; world = w)
    b = Builder(dst)
    return!(b, inline!(b, src, (GlobalRef(@__MODULE__, :il_abs), GlobalRef(@__MODULE__, :JL_INLINE_CONST))))
    verify(dst; profile = :single_exit)
    @test rt_lower(CC.IRCode(dst))(0) == 6
    # Code inferred for a constant argument cannot take a value.
    spec = IR(JuliaInfo, Any[Core.Const(il_const), Core.Const(2)]; world = w)
    return!(Builder(spec), Literal(7))
    dst = IR(JuliaInfo, Any[Tuple{}, Int]; world = w)
    @test clone_refused(dst) do
        inline!(Builder(dst), spec, (Literal(il_const), arguments(dst, ROOT)[2]))
    end
    # A destination without Julia semantics.
    plain = IR(Any[Tuple{}, Int])
    @test clone_refused(plain) do
        inline!(Builder(plain), src, (Literal(il_abs), arguments(plain, ROOT)[2]))
    end
end

@testset "unsupported callees" begin
    w = Base.get_world_counter()
    for (f, T) in ((il_mixed, Tuple{Int}), (il_never, Tuple{Int}), (il_try, Tuple{Int}),
                   (il_inbounds, Tuple{Vector{Int}, Int}))
        src, _ = only(code_structured(f, T; profile = :single_exit, world = w))
        dst = IR(JuliaInfo, Any[Tuple{}, T.parameters...]; world = w)
        @test clone_refused(dst) do
            inline!(Builder(dst), src, (Literal(f), arguments(dst, ROOT)[2:end]...))
        end
    end
    # A static parameter belongs to the callee's frame.
    src = IR(JuliaInfo, Any[Core.Const(il_const), Int]; world = w)
    b = Builder(src)
    t = value!(b, RegionIR.K_JL_STATIC_PARAMETER, Literal(1); type = Any)
    return!(b, t)
    dst = IR(JuliaInfo, Any[Tuple{}, Int]; world = w)
    @test clone_refused(dst) do
        inline!(Builder(dst), src, (Literal(il_const), arguments(dst, ROOT)[2]))
    end
    # In `:exits` form, a `break` can complete the returning `if` and reach the
    # return after it.
    src = IR(JuliaInfo, Any[Core.Const(il_const), Bool]; world = w)
    c = arguments(src, ROOT)[2]
    b = Builder(src)
    if!(b, c) do t, e, outer
        if!(t, c) do t2, e2, _
            break!(t2, outer)
            yield!(e2)
        end
        return!(t, Literal(1))
        return!(e, Literal(2))
    end
    return!(b, Literal(3))
    verify(src; profile = :exits)
    dst = IR(JuliaInfo, Any[Tuple{}, Bool]; world = w)
    @test clone_refused(dst) do
        inline!(Builder(dst), src, (Literal(il_const), arguments(dst, ROOT)[2]))
    end
    # A binding that is not constant cannot stand for an argument.
    @eval jl_inline_var = 1
    src, _ = only(code_structured(il_abs, (Int,); profile = :single_exit, world = w))
    dst = IR(JuliaInfo, Any[Tuple{}, Int]; world = w)
    @test clone_refused(dst) do
        inline!(Builder(dst), src, (Literal(il_abs), GlobalRef(@__MODULE__, :jl_inline_var)))
    end
end

end
