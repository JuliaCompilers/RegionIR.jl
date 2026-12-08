# The single-exit lift: execution against Julia, the profile, and what it builds.

using RegionIR: IR, ROOT, Op, kind, ops, regions, operands, results, terminator, edges,
                walk, verify, LiftError, K_CFG, K_IF, K_LOOP, K_BLOCK, K_YIELD, K_BREAK,
                K_CONTINUE, K_RETURN, K_UNREACHABLE

se_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
se_ops(ir, k) = filter(op -> kind(ir, op) == k, se_ops(ir))

# Lift `code` to `:single_exit` (with its loops promoted if `promote`), verify it,
# export it, and compare with `f` (a function) or with `code` itself run as is, on every
# input.
function single_matches(f, code, inputs; muxes = nothing, promote = false)
    ir = IR(code)
    st = RegionIR.lift!(ir; profile = :single_exit, promote)
    verify(ir; profile = :single_exit)
    muxes === nothing || @test st.muxes == muxes
    promote && RegionIR.expand_loops!(ir)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    oc = rt_lower(back)
    ref = f === nothing ? rt_lower(code) : f
    return all(args -> isequal(ref(args...), oc(args...)), inputs), ir
end

# a loop whose exit is also reached by a path that skips it
function se_bypass(n, c)
    s = 0
    if c
        for i in 1:n
            s += i
        end
    end
    return s
end

# a value computed in the loop and read only on one of its exits
function se_exit_value(v::Vector{Int}, t::Int)
    for i in eachindex(v)
        y = v[i] * 2
        y == t && return y
        v[i] < 0 && return -1
    end
    return 0
end

# both arms of a branch in a loop leave it, one by continuing
function se_both(n)
    s = 0
    i = 0
    while true
        i += 1
        i > n && break
        if isodd(i)
            s += i
            continue
        else
            s -= 1
        end
    end
    return s
end

# nested loops whose inner induction variable escapes both
function se_nested(x::Float32)
    j = 0
    for i in 1:2
        for outer j in 1:2
            x = x * (i + j)
        end
    end
    return x + j
end

# a GC preservation token made in a loop and ended after it, on the exit path
function se_preserve(x::Vector{Int}, n::Int)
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

# the same, generic over the element type
function se_preserve_sp(x::Vector{T}, n::Int) where {T}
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

# the same, preserving a global
const SE_ROOT = [1, 2, 3]
se_root_var = [4, 5]
function se_preserve_global(n::Int)
    i = 0
    while true
        token = Base.@_gc_preserve_begin SE_ROOT
        if i >= n
            GC.safepoint()
            Base.@_gc_preserve_end token
            return i
        end
        Base.@_gc_preserve_end token
        i += 1
    end
end

@testset "single exit" begin

@testset "execution" begin
    for (f, tt, inputs) in (
            (se_bypass, Tuple{Int, Bool}, [(n, c) for n in 0:3 for c in (true, false)]),
            (se_exit_value, Tuple{Vector{Int}, Int}, [([1, 2, 3], 4), ([1, -2, 3], 6), ([1, 2], 9), (Int[], 0)]),
            (se_both, Tuple{Int}, [(n,) for n in 0:6]),
            (se_nested, Tuple{Float32}, [(1.5f0,)]),
            (f1, Tuple{Int, Bool}, [(3, true)]),
            (f2, Tuple{Vector{Int}, Int}, [([3, 9, 4], t) for t in (9, 4, 100)]),
            (f3, Tuple{Int, Int}, [(1, 2), (-1, 2), (1, -2)]))
        code, _ = only(Base.code_ircode(f, tt))
        for promote in (false, true)
            ok, _ = single_matches(f, code, inputs; promote)
            @test ok
        end
    end
end

@testset "the shapes of the exits lift" begin
    add(a, b) = Expr(:call, GlobalRef(Base, :add_int), a, b)
    mul(a, b) = Expr(:call, GlobalRef(Base, :mul_int), a, b)
    lt(a, b) = Expr(:call, GlobalRef(Base, :slt_int), a, b)
    # two entries and two latches with distinct values on all four edges
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(PhiNode(Int32[2, 3, 5, 6], Any[10, 20, SSAValue(7), SSAValue(10)]), Int),
                  (lt(SSAValue(4), 100), Bool), (GotoIfNot(SSAValue(5), 7), Any)], succs = [5, 7]),
        (stmts = [(add(SSAValue(4), 7), Int), (lt(SSAValue(7), 50), Bool),
                  (GotoIfNot(SSAValue(8), 4), Any)], succs = [6, 4]),
        (stmts = [(mul(SSAValue(4), 3), Int), (GotoNode(4), Any)], succs = [4]),
        (stmts = [(ReturnNode(SSAValue(4)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    ok, ir = single_matches(nothing, code, [(true,), (false,)])
    @test ok
    @test length(se_ops(ir, K_CONTINUE)) == 1     # one latch
    # the entry block heads a loop whose back edge swaps two carries
    code = build_ir([
        (stmts = [(PhiNode(Int32[0, 2], Any[1, SSAValue(2)]), Int),
                  (PhiNode(Int32[0, 2], Any[2, SSAValue(1)]), Int),
                  (PhiNode(Int32[0, 2], Any[0, SSAValue(6)]), Int),
                  (lt(SSAValue(3), Argument(2)), Bool), (GotoIfNot(SSAValue(4), 3), Any)], succs = [2, 3]),
        (stmts = [(add(SSAValue(3), 1), Int), (GotoNode(1), Any)], succs = [1]),
        (stmts = [(Expr(:call, GlobalRef(Base, :sub_int), SSAValue(1), SSAValue(2)), Int),
                  (ReturnNode(SSAValue(8)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    entry_preds!(code)
    ok, _ = single_matches(nothing, code, [(n,) for n in 0:5])
    @test ok
    # irreducible control flow: a multiplexer, then the lift
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(PhiNode(Int32[1, 4], Any[0, SSAValue(8)]), Int),
                  (add(SSAValue(2), 1), Int), (GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1, 2], Any[100, SSAValue(3)]), Int),
                  (lt(SSAValue(5), 10), Bool), (GotoIfNot(SSAValue(6), 5), Any)], succs = [4, 5]),
        (stmts = [(add(SSAValue(5), 2), Int), (GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    ok, _ = single_matches(nothing, code, [(true,), (false,)])
    @test ok
    # a phi narrower than its one input, and one without any
    code = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Base, :identity), Argument(2)), Any),
                  (GotoIfNot(Argument(3), 3), Any)], succs = [2, 3]),
        (stmts = [(PhiNode(Int32[1], Any[SSAValue(1)]), Int),
                  (ReturnNode(SSAValue(3)), Any)], succs = Int[]),
        (stmts = [(ReturnNode(0), Any)], succs = Int[]),
    ], Any[Tuple{}, Int, Bool])
    entry_preds!(code)
    ok, ir = single_matches(nothing, code, [(5, true), (5, false)])
    @test ok
    @test RegionIR.type(ir, only(results(ir, only(se_ops(ir, K_BLOCK))))) == Int
    # an inner loop that exits straight to the outer loop's header, which the outer loop
    # has already taken the arguments of
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),
        (stmts = [(PhiNode(Int32[1, 4], Any[0, SSAValue(7)]), Int),
                  (lt(SSAValue(2), Argument(2)), Bool), (GotoIfNot(SSAValue(3), 6), Any)], succs = [3, 6]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(PhiNode(Int32[3, 5], Any[SSAValue(2), SSAValue(7)]), Int),
                  (add(SSAValue(6), 1), Int), (lt(SSAValue(7), 7), Bool),
                  (GotoIfNot(SSAValue(8), 2), Any)], succs = [5, 2]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(ReturnNode(SSAValue(2)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    entry_preds!(code)
    ok, ir = single_matches(nothing, code, [(n,) for n in (0, 3, 10)])
    @test ok && length(se_ops(ir, K_LOOP)) == 2
    # a join whose argument no edge gives a value and nothing reads: it goes
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(PhiNode(Int32[2, 3], Vector{Any}(undef, 2)), Int),
                  (ReturnNode(1), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    ok, ir = single_matches(nothing, code, [(true,), (false,)])
    @test ok && isempty(results(ir, only(se_ops(ir, K_IF))))
end

# Handles taken before the lift name the same operations and values after it: the
# operations of the blocks move into the structured ones, and block arguments become
# their arguments and results unless they are replaced by their one input. The lift makes
# no value that does not survive it, and leaves the operand and result pools packed.
@testset "handles and pools after the lift" begin
    for (f, tt) in ((se_exit_value, Tuple{Vector{Int}, Int}), (f2, Tuple{Vector{Int}, Int}),
                    (se_both, Tuple{Int}), (f3, Tuple{Int, Int}))
        code, _ = only(Base.code_ircode(f, tt))
        ir = IR(code)
        cfg = first(ops(ir, ROOT))
        before = [(op, kind(ir, op), collect(results(ir, op)), length(operands(ir, op)))
                  for r in regions(ir, cfg) for op in ops(ir, r)
                  if !RegionIR.isterminator(kind(ir, op))]
        args = [(v, RegionIR.type(ir, v)) for r in regions(ir, cfg) for v in RegionIR.arguments(ir, r)]
        nv = RegionIR.nvalues(ir)
        st = RegionIR.lift!(ir; profile = :single_exit, promote = false)
        for (op, k, res, n) in before
            @test RegionIR.isalive(ir, op) && kind(ir, op) == k && results(ir, op) == res
            @test length(operands(ir, op)) == n
        end
        @test count(((v, _),) -> !RegionIR.isalive(ir, v), args) == st.aliased
        for (v, T) in args
            RegionIR.isalive(ir, v) || continue
            d = RegionIR.def(ir, v)
            @test RegionIR.type(ir, v) == T
            @test (d isa RegionIR.ResultOf ? results(ir, d.op) : RegionIR.arguments(ir, d.region))[d.k] == v
            @test kind(ir, d isa RegionIR.ResultOf ? d.op : RegionIR.owner(ir, d.region)) in
                  (K_IF, K_LOOP, K_BLOCK)
        end
        @test all(id -> RegionIR.isalive(ir, RegionIR.Value(Int32(id))), nv+1:RegionIR.nvalues(ir))
        @test packed(ir)
    end
end

@testset "a GC preservation token does not leave its loop" begin
    # `gc_preserve_end` must name its `gc_preserve_begin`: the token cannot become a
    # loop result, so the exit path begins a new one (the first is left open)
    function check(f, code, inputs)
        for promote in (false, true)
            if f === nothing    # not run: an opaque closure has no static parameters
                ir = IR(code)
                RegionIR.lift!(ir; profile = :single_exit, promote)
                verify(ir; profile = :single_exit)
                RegionIR.expand_loops!(ir)
            else
                ok, ir = single_matches(f, code, inputs; promote)
                @test ok
            end
            back = CC.IRCode(ir)
            ends = [st for st in back.stmts.stmt if Meta.isexpr(st, :gc_preserve_end)]
            @test length(ends) == 2
            for st in ends
                @test all(a -> Meta.isexpr(back.stmts.stmt[a.id], :gc_preserve_begin), st.args)
            end
        end
    end
    code, _ = only(Base.code_ircode(se_preserve, Tuple{Vector{Int}, Int}))
    check(se_preserve, code, [([1], n) for n in 0:3])
    # a constant global is read again; any other global is first read into a value
    # what the compiler makes of a constant global (the global itself, read again, or on
    # 1.14 its binding partition); another global, read into a value first
    code, _ = only(Base.code_ircode(se_preserve_global, Tuple{Int}))
    k = findfirst(st -> Meta.isexpr(st, :gc_preserve_begin), code.stmts.stmt)
    for x in (code.stmts.stmt[k].args[1], GlobalRef(Main, :se_root_var))
        code.stmts.stmt[k] = Expr(:gc_preserve_begin, x)
        check(se_preserve_global, code, [(n,) for n in 0:3])
    end
    # a static parameter, evaluated into a value first
    code, _ = only(Base.code_ircode(se_preserve_sp, Tuple{Vector{Int}, Int}))
    k = findfirst(st -> Meta.isexpr(st, :gc_preserve_begin), code.stmts.stmt)
    code.stmts.stmt[k] = Expr(:gc_preserve_begin, Expr(:static_parameter, 1))
    check(nothing, code, [])
    # an expression that is not one statement of its own: not evaluated again, refused
    code.stmts.stmt[k] = Expr(:gc_preserve_begin, Expr(:call, GlobalRef(Base, :identity), 1))
    err = try RegionIR.lift!(IR(code); profile = :single_exit) catch e; e end
    @test err isa RegionIR.LiftError && contains(err.message, "evaluate it again")
end

@testset "profile" begin
    code, _ = only(Base.code_ircode(f2, Tuple{Vector{Int}, Int}))
    single = structurize(code; profile = :single_exit, promote = false)
    @test isempty(verify(single; profile = :single_exit, throw = false))
    # the exits lift returns from inside the loop, which single exit does not allow
    exits = structurize(code)
    msgs = [i.message for i in verify(exits; profile = :single_exit, throw = false)]
    @test any(contains("core.return inside a loop"), msgs)
    # single-exit output is also valid with exits
    @test isempty(verify(single; profile = :exits, throw = false))
    # one loop, and it is left only by breaking out of it
    lp = only(se_ops(single, K_LOOP))
    @test isempty(filter(op -> RegionIR.encloses(single, only(regions(single, lp)),
                                                 RegionIR.parent(single, op)),
                         se_ops(single, K_RETURN)))
end

@testset "exception handling becomes a try" begin
    function h(x)
        try
            x > 0 && error("no")
            return 1
        catch
            return 2
        end
    end
    code, _ = only(Base.code_ircode(h, Tuple{Int}))
    for islands in (:forbid, :allow)
        ir = structurize(code; profile = :single_exit, islands)
        @test count(op -> kind(ir, op) == RegionIR.K_TRY, all_ops(ir)) == 1
        @test rt_lower(CC.IRCode(ir))(1) == 2
        @test rt_lower(CC.IRCode(ir))(0) == 1
    end
end

end
