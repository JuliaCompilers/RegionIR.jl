using RegionIR: IR, Op, Value, Literal, Token, Builder, JuliaInfo, add!, value!, if!, loop!,
                yield!, continue!, break!, return!, clone!, verify, ROOT, arguments,
                operands, results, regions, region, kind, ops, terminator, edges, target,
                entry, completion, function_exit, before, after, at_end, nuses, walk,
                lattice, flags, effects, julia_info, setlayer!, structurize, code_structured,
                K_IF, K_LOOP, K_CFG, K_YIELD, K_BREAK, K_CONTINUE, K_RETURN, K_JL_CALL,
                K_JL_VALUE

struct ClonedRules end

# A layer that accepts copies between its IRs, except of a `break`.
struct CopyableRules end
const CLONE_CHECKED = Any[]
function RegionIR.check_clone(::CopyableRules, ::CopyableRules, dst, src, ops, map)
    push!(CLONE_CHECKED, (; dst, src, ops = Set(ops), map, entries = copy(map)))
    any(op -> kind(src, op) == K_BREAK, ops) &&
        throw(ArgumentError("this layer cannot copy a break"))
    return nothing
end
const JL_CLONE_CONST = 41

clone_printed(ir) = sprint(show, MIME"text/plain"(), ir)

# A refused clone throws ArgumentError and leaves the destination unchanged,
# including its literal and binding pools.
function clone_refused(f, dst)
    state(ir) = (clone_printed(ir), length(ir.literals), length(ir.bindings), length(ir.op_kind))
    before = state(dst)
    try
        f()
        return false
    catch err
        err isa ArgumentError || rethrow()
    end
    return state(dst) == before && isempty(RegionIR.check_useindex(dst))
end

# ^1(%x): loop with a carried sum, breaking out with it.
function counting_loop()
    ir = IR(Any[Int])
    b = Builder(ir)
    n = only(arguments(ir, ROOT))
    lp = loop!(b, Literal(0), Literal(0); types = (Int,)) do body, (i, s), op
        c = value!(body, K_TEST_LT, n, i; type = Bool)
        if!(body, c) do t, e, _
            break!(t, op, s)
            yield!(e)
        end
        i2 = value!(body, K_TEST_ADD, i, Literal(1); type = Int)
        s2 = value!(body, K_TEST_ADD, s, i; type = Int)
        continue!(body, op, i2, s2)
    end
    return!(b, only(results(ir, lp)))
    return ir, lp
end

@testset "clone" begin

@testset "an operation with its regions, within one IR" begin
    ir, lp = counting_loop()
    verify(ir)
    nuses(ir, only(results(ir, lp)))        # build the use index first
    m = clone!(Builder(ir, after(lp)), ir, lp)
    copy = m[lp]
    @test copy != lp && kind(ir, copy) == K_LOOP
    # The copied `break` completes the copy and the `continue` re-enters its body.
    body = region(ir, copy, :body)
    term = terminator(ir, body)
    @test kind(ir, term) == K_CONTINUE && target(ir, only(edges(ir, term))) == entry(body)
    brk = m[only(o for o in ops(ir, region(ir, lp, :body)) if kind(ir, o) == K_IF)]
    @test target(ir, only(edges(ir, terminator(ir, regions(ir, brk)[1])))) == completion(copy)
    # The copy reads the function argument, which lies outside it.
    n = only(arguments(ir, ROOT))
    @test nuses(ir, n) == 2
    verify(ir)
    @test isempty(RegionIR.check_useindex(ir))
    # Every nested operation is mapped.
    src_ops = Op[]
    walk(o -> push!(src_ops, o), ir, region(ir, lp, :body))
    @test all(o -> haskey(m, o), src_ops)
end

@testset "substitutions and recorded values" begin
    ir, lp = counting_loop()
    n = only(arguments(ir, ROOT))
    b = Builder(ir, before(lp))
    k = value!(b, K_TEST_OPAQUE; type = Int)
    map = Dict{Value, Any}(n => k)
    m = clone!(Builder(ir, after(lp)), ir, lp; map)
    @test map[only(results(ir, lp))] == only(results(ir, m[lp]))
    i, s = arguments(ir, region(ir, lp, :body))
    @test map[i] == arguments(ir, region(ir, m[lp], :body))[1]
    @test nuses(ir, k) == 1 && nuses(ir, n) == 1
    verify(ir)
    # A definition inside the copy cannot be substituted.
    @test clone_refused(ir) do
        clone!(Builder(ir, after(lp)), ir, lp; map = Dict{Value, Any}(i => k))
    end
    # A literal cannot hold a handle.
    @test clone_refused(ir) do
        clone!(Builder(ir, after(lp)), ir, lp; map = Dict{Value, Any}(n => Literal(k)))
    end
    # The map must hold the copies.
    @test clone_refused(ir) do
        clone!(Builder(ir, after(lp)), ir, lp; map = Dict{Value, Literal}(n => Literal(1)))
    end
end

@testset "a region into an empty region" begin
    ir, lp = counting_loop()
    dst = IR(Any[Int])
    b = Builder(dst)
    map = Dict{Value, Any}(only(arguments(ir, ROOT)) => only(arguments(dst, ROOT)))
    m = clone!(b, ir, ROOT; map)
    verify(dst)
    @test clone_printed(dst) == clone_printed(ir)
    @test kind(dst, m[lp]) == K_LOOP
    # The region form fills an unterminated region at its end.
    @test clone_refused(dst) do
        clone!(Builder(dst), ir, ROOT; map)
    end
end

@testset "references that leave the copy" begin
    ir, lp = counting_loop()
    dst = IR(Any[Int])
    # Between IRs, an outside value needs a substitution.
    @test clone_refused(dst) do
        clone!(Builder(dst), ir, ROOT)
    end
    # The body continues to its own entry and breaks to the loop, both outside.
    body = region(ir, lp, :body)
    lp2 = loop!(Builder(dst), Literal(0), Literal(0); types = (Int,)) do b2, _, op
        @test clone_refused(dst) do
            clone!(b2, ir, body; map = Dict{Value, Any}(zip(arguments(ir, body),
                                                              arguments(dst, region(dst, op, :body)))))
        end
        continue!(b2, op, arguments(dst, region(dst, op, :body))...)
    end
    # Within one IR, cloning into the copy itself is refused.
    @test clone_refused(ir) do
        clone!(Builder(ir, before(terminator(ir, body))), ir, lp)
    end
end

@testset "layers between IRs" begin
    f(x) = x > 0 ? x + 1 : x - 1
    w = Base.get_world_counter()
    src, _ = only(code_structured(f, (Int,); world = w))
    test = first(ops(src, ROOT))
    map(dst) = Dict{Value, Any}(zip(arguments(src, ROOT), arguments(dst, ROOT)))
    function into(dst)
        return!(Builder(dst), arguments(dst, ROOT)[2])
        return () -> clone!(Builder(dst, before(terminator(dst, ROOT))), src, test; map = map(dst))
    end
    plain = IR(Any[typeof(f), Int])
    @test clone_refused(into(plain), plain)
    converted = IR(JuliaInfo, Any[typeof(f), Int]; world = w)
    attempt = into(converted)
    setlayer!(converted, ClonedRules())
    @test clone_refused(attempt, converted)
    @static if VERSION >= v"1.12-"
        later = IR(JuliaInfo, Any[typeof(f), Int];
                   world = julia_info(src).valid_worlds.max_world + 1)
        attempt = into(later)
        @test clone_refused(attempt, later)
        @test occursin("the same `world`",
                       sprint(showerror, try attempt() catch e; e end))
    end
    same = IR(JuliaInfo, Any[typeof(f), Int]; world = w)
    into(same)()
    verify(same)
end

@testset "a layer that decides on copies" begin
    ir, lp = counting_loop()
    setlayer!(ir, CopyableRules())
    body = region(ir, lp, :body)
    i = first(arguments(ir, body))
    add = only(o for o in ops(ir, body) if kind(ir, o) == K_TEST_ADD &&
                                           Literal(1) in operands(ir, o))
    dst = IR((Int,))
    x = only(arguments(dst, ROOT))
    ret = return!(Builder(dst), x)
    # Without the layer's consent, copies between IRs are refused.
    @test clone_refused(dst) do
        clone!(Builder(dst, before(ret)), ir, add; map = Dict{Value, Any}(i => x))
    end
    setlayer!(dst, CopyableRules())
    empty!(CLONE_CHECKED)
    map = Dict{Value, Any}(i => x)
    m = clone!(Builder(dst, before(ret)), ir, add; map)
    seen = only(CLONE_CHECKED)
    @test seen.dst === dst && seen.src === ir && seen.ops == Set([add])
    @test seen.map === map && seen.entries == Dict{Value, Any}(i => x)
    @test kind(dst, m[add]) == K_TEST_ADD && operands(dst, m[add])[1] == x
    # The hook sees nested operations, between IRs and within one.
    @test clone_refused(dst) do
        clone!(Builder(dst, before(ret)), ir, lp;
               map = Dict{Value, Any}(only(arguments(ir, ROOT)) => x))
    end
    @test K_BREAK in [kind(ir, op) for op in last(CLONE_CHECKED).ops]
    @test clone_refused(ir) do
        clone!(Builder(ir, after(lp)), ir, lp)
    end
end

clone_outcome(g, x) = try (:ok, g(x...)) catch e; (:throw, typeof(e)) end

# Copy each function's whole body into an IR assembled from scratch and run it.
function clone_and_run(f, argtypes, inputs; profile)
    w = Base.get_world_counter()
    src, _ = only(code_structured(f, argtypes; profile, world = w))
    dst = IR(JuliaInfo, Any[Core.Const(f), argtypes.parameters...]; world = w)
    map = Dict{Value, Any}(zip(arguments(src, ROOT), arguments(dst, ROOT)))
    nuses(dst, arguments(dst, ROOT)[2])     # Forward references update a built index.
    m = clone!(Builder(dst), src, ROOT; map)
    verify(dst; profile)
    @test isempty(RegionIR.check_useindex(dst))
    # Facts and flags follow the copies.
    walk(src) do op
        @test flags(dst, m[op]) == flags(src, op)
        @test julia_info(dst).info[m[op]] === julia_info(src).info[op]
        @test effects(dst, m[op]) == effects(src, op)
        for (v, c) in zip(results(src, op), results(dst, m[op]))
            @test lattice(dst, c) == lattice(src, v)
        end
    end
    profile === :single_exit && RegionIR.expand_loops!(dst)
    g = rt_lower(CC.IRCode(dst))
    return all(x -> isequal(clone_outcome(g, x), clone_outcome(f, x)), inputs)
end

cl_dyn(x) = DomainError(x)
cl_sum(v) = (s = 0; for x in v; x < 0 && error("negative"); s += x; end; s)
cl_count(n) = (s = 0; for i in 1:n; s += i * i; end; s)
cl_while(n) = (i = 1; while i < n; i *= 3; end; i)
function cl_catch(x)
    y = 0
    try
        x < 0 && throw(DomainError(x))
        y = x + 1
    catch
        y = -1
    end
    return y
end

@testset "Julia functions into an IR assembled from scratch" begin
    vs = [Int[], [1, 2, 3], [1, -2, 3]]
    @test clone_and_run(cl_sum, Tuple{Vector{Int}}, [(v,) for v in vs]; profile = :exits)
    @test clone_and_run(cl_sum, Tuple{Vector{Int}}, [(v,) for v in vs]; profile = :single_exit)
    # `scf.for`, `scf.while`, raw exception handling with tokens, and a `cfg` whose
    # uses can precede their definitions in region order.
    @test clone_and_run(cl_count, Tuple{Int}, [(0,), (5,)]; profile = :single_exit)
    @test clone_and_run(cl_while, Tuple{Int}, [(0,), (100,)]; profile = :single_exit)
    @test clone_and_run(cl_catch, Tuple{Int}, [(-1,), (4,)]; profile = :exits)
    @test clone_and_run(cl_catch, Tuple{Int}, [(-1,), (4,)]; profile = :cfg)
    @test clone_and_run(cl_sum, Tuple{Vector{Int}}, [(v,) for v in vs]; profile = :cfg)
end

@testset "Julia substitutions" begin
    f(x) = x + 1
    w = Base.get_world_counter()
    src, _ = only(code_structured(f, (Int,); world = w))
    dst = IR(JuliaInfo, Any[Core.Const(f), Float64]; world = w)
    fx, y = arguments(dst, ROOT)
    pf, px = arguments(src, ROOT)
    # A Float64 cannot stand for the Int the code was inferred for.
    @test clone_refused(dst) do
        clone!(Builder(dst), src, ROOT; map = Dict{Value, Any}(pf => fx, px => y))
    end
    # A binding read is evaluated where it is used.
    @eval jl_clone_global = 1
    @test clone_refused(dst) do
        clone!(Builder(dst), src, ROOT;
               map = Dict{Value, Any}(pf => fx, px => GlobalRef(@__MODULE__, :jl_clone_global)))
    end
    # A constant binding is passed as its value.
    @test clone_refused(dst) do
        clone!(Builder(dst), src, ROOT;
               map = Dict{Value, Any}(pf => fx, px => GlobalRef(@__MODULE__, :JL_CLONE_CONST)))
    end
    m = clone!(Builder(dst), src, ROOT; map = Dict{Value, Any}(pf => fx, px => Literal(41)))
    verify(dst)
    @test rt_lower(CC.IRCode(dst))(0.0) == 42
    # Call info inferred for the replaced operand still holds for a more precise one.
    src, _ = only(code_structured(cl_dyn, (Int,); world = w))
    call = only(op for op in all_ops(src) if !(julia_info(src).info[op] isa CC.NoCallInfo))
    dst = IR(JuliaInfo, Any[Core.Const(cl_dyn), Int]; world = w)
    m = clone!(Builder(dst), src, ROOT;
               map = Dict{Value, Any}(arguments(src, ROOT)[1] => arguments(dst, ROOT)[1],
                                      arguments(src, ROOT)[2] => Literal(5)))
    @test julia_info(dst).info[m[call]] === julia_info(src).info[call]
    @test rt_lower(CC.IRCode(dst))(0) == DomainError(5)
    # After `setlayer!`, nothing checks a substitution, so its call info is dropped.
    setlayer!(src, ClonedRules())
    x = arguments(src, ROOT)[2]
    m = clone!(Builder(src, after(call)), src, call; map = Dict{Value, Any}(x => Literal("s")))
    @test julia_info(src).info[m[call]] isa CC.NoCallInfo
    m = clone!(Builder(src, after(call)), src, call)
    @test julia_info(src).info[m[call]] === julia_info(src).info[call]
end

@testset "code tied to its function's frame" begin
    w = Base.get_world_counter()
    for x in (Literal(Expr(:boundscheck)), Literal(Expr(:call, :f, Expr(:static_parameter, 1))))
        src = IR(JuliaInfo, Any[Core.Const(identity), Int]; world = w)
        b = Builder(src)
        y = value!(b, K_JL_VALUE, x; type = Any)
        return!(b, y)
        dst = IR(JuliaInfo, Any[Core.Const(identity), Int]; world = w)
        @test clone_refused(dst) do
            clone!(Builder(dst), src, ROOT; map = Dict{Value, Any}(zip(arguments(src, ROOT),
                                                                        arguments(dst, ROOT))))
        end
    end
    src = IR(JuliaInfo, Any[Core.Const(identity), Int]; world = w)
    b = Builder(src)
    t = value!(b, RegionIR.K_JL_STATIC_PARAMETER, Literal(1); type = Any)
    return!(b, t)
    dst = IR(JuliaInfo, Any[Core.Const(identity), Int]; world = w)
    @test clone_refused(dst) do
        clone!(Builder(dst), src, ROOT; map = Dict{Value, Any}(zip(arguments(src, ROOT),
                                                                    arguments(dst, ROOT))))
    end
end

end
