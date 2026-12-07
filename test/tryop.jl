# The `try` operation and cells on hand-built IR: the region-owner interface, printing,
# uses, verification, and export to `IRCode` with the leave actions of each exit, run
# and compared with the expected results. Lifting Julia's exception handling is tested
# in test/exceptions.jl. (Ported from IRStructurizer's test/tryop.jl, whose `TryOp`,
# `LeaveOp` and upsilon lists the `try` op, `break` and cells replace.)

using RegionIR: IR, ROOT, Builder, Literal, Absent, Token, Cell, add!, value!, result,
                arguments, regions, results, operands, verify, entry, completion,
                entry_successors, region_successors, users, uses, walk, kind,
                try!, cell!, cell_set!, cell_get!, if!, loop!, yield!, break!, continue!,
                return!, unreachable!, left_trys, edges, terminator,
                K_TRY, K_CELL, K_CELL_SET, K_CELL_GET, K_JL_CALL, K_JL_POP_EXCEPTION,
                K_BREAK, K_YIELD

@noinline tryop_g(x::Int) = x > 10 ? error("big: $x") : x + 1
@noinline tryop_throw(x::Int) = error("negative: $x")
const TRYOP_SV = Base.ScopedValues.ScopedValue(1)
@noinline tryop_readsv() = TRYOP_SV[]

# Hand-built Julia IR with these argument types (the first is the closure's).
function tryop_ir(f, argtypes; check = true)
    ir = IR(Any[argtypes...])
    ir.ext = fresh_info(Any[argtypes...])
    f(Builder(ir), arguments(ir, ROOT)[2:end]..., ir)
    check && verify(ir)
    return ir
end

jcall(b, f, args...; type) = value!(b, K_JL_CALL, Literal(f), args...; type)
pop!_(b, t) = add!(b, K_JL_POP_EXCEPTION, Token(t); types = (Nothing,))

"""`f(x) = try tryop_g(x) catch; -x end`: the cell holds `x` for the handler, which pops
the exception and yields `-x`."""
tryop_basic() = tryop_ir(Any[Any, Int]) do b, x, ir
    c = cell!(b, Int)
    cell_set!(b, c, x)
    t = try!(b; types = (Int,)) do body, h, t
        yield!(body, jcall(body, tryop_g, x; type = Int))
        v = cell_get!(h, c)
        pop!_(h, t)
        yield!(h, jcall(h, Core.Intrinsics.neg_int, v; type = Int))
    end
    return!(b, result(ir, t))
end

"""`f(x) = try (x < 0 && exit the try with -3x); tryop_g(x) catch; 0 end`: the exit from
the `if` arm breaks to the try."""
tryop_leave() = tryop_ir(Any[Any, Int]) do b, x, ir
    t = try!(b; types = (Int,)) do body, h, t
        neg = jcall(body, Core.Intrinsics.slt_int, x, Literal(0); type = Bool)
        if!(body, neg) do th, el, _
            break!(th, t, jcall(th, Core.Intrinsics.mul_int, x, Literal(-3); type = Int))
            yield!(el)
        end
        yield!(body, jcall(body, tryop_g, x; type = Int))
        pop!_(h, t)
        yield!(h, Literal(0))
    end
    return!(b, result(ir, t))
end

"""`f(x) = (y = x; try x < 0 ? tryop_throw(x) : (y = x + 1); tryop_g(x) catch; y end)`:
a set in the arm after one that cannot return."""
tryop_set_in_arm() = tryop_ir(Any[Any, Int]) do b, x, ir
    c = cell!(b, Int)
    cell_set!(b, c, x)
    t = try!(b; types = (Int,)) do body, h, t
        neg = jcall(body, Core.Intrinsics.slt_int, x, Literal(0); type = Bool)
        if!(body, neg) do th, el, _
            jcall(th, tryop_throw, x; type = Union{})
            unreachable!(th)
            cell_set!(el, c, jcall(el, Core.Intrinsics.add_int, x, Literal(1); type = Int))
            yield!(el)
        end
        yield!(body, jcall(body, tryop_g, x; type = Int))
        v = cell_get!(h, c)
        pop!_(h, t)
        yield!(h, v)
    end
    return!(b, result(ir, t))
end

"""`f(a, b) = try a && exit the try with 11; b ? 22 : 33 catch; 0 end`: an `if` after one
whose arm leaves the body."""
tryop_if_after_leave() = tryop_ir(Any[Any, Bool, Bool]) do b, a, c, ir
    t = try!(b; types = (Int,)) do body, h, t
        if!(body, a) do th, el, _
            break!(th, t, Literal(11))
            yield!(el)
        end
        i = if!(body, c; types = (Int,)) do th, el, _
            yield!(th, Literal(22))
            yield!(el, Literal(33))
        end
        yield!(body, result(ir, i))
        pop!_(h, t)
        yield!(h, Literal(0))
    end
    return!(b, result(ir, t))
end

"""Nested trys:

    f(x) = try
        y = try tryop_g(x) catch; x > 20 && exit the outer try with -1; 0 end
        tryop_g(y)
    catch
        -2
    end

The inner handler breaks to the outer try, leaving the outer body."""
tryop_nested() = tryop_ir(Any[Any, Int]) do b, x, ir
    t = try!(b; types = (Int,)) do body, h, outer
        inner = try!(body; types = (Int,)) do ib, ih, inner
            yield!(ib, jcall(ib, tryop_g, x; type = Int))
            pop!_(ih, inner)
            big = jcall(ih, Core.Intrinsics.slt_int, Literal(20), x; type = Bool)
            if!(ih, big) do th, el, _
                break!(th, outer, Literal(-1))
                yield!(el)
            end
            yield!(ih, Literal(0))
        end
        yield!(body, jcall(body, tryop_g, result(ir, inner); type = Int))
        pop!_(h, outer)
        yield!(h, Literal(-2))
    end
    return!(b, result(ir, t))
end

"""`f(x) = try tryop_g(x) catch; rethrow() end`."""
tryop_rethrow() = tryop_ir(Any[Any, Int]) do b, x, ir
    t = try!(b; types = (Int,)) do body, h, t
        yield!(body, jcall(body, tryop_g, x; type = Int))
        jcall(h, rethrow; type = Union{})
        unreachable!(h)
    end
    return!(b, result(ir, t))
end

"""A try that only sets a scope around `tryop_readsv()`: the empty scope `nothing` when
`scoped`, else no scope operand at all."""
tryop_scope(scoped::Bool) = tryop_ir(Any[Any]) do b, ir
    t = try!(b, (scoped ? (Literal(nothing),) : ())...; types = (Int,), handler = false) do body, _, t
        yield!(body, jcall(body, tryop_readsv; type = Int))
    end
    return!(b, result(ir, t))
end

"""A loop whose body is a try: `continue` and `break` from the body leave it each time.

    f(n) = (s = 0; i = 0; while true; i += 1; try
               i > n && break; s += tryop_g(i); continue
           catch; s -= 100; break; end end; s)"""
tryop_loop() = tryop_ir(Any[Any, Int]) do b, n, ir
    lp = loop!(b, Literal(0), Literal(0); carry_types = (Int, Int), types = (Int,)) do lb, (i0, s), lp
        i = jcall(lb, Core.Intrinsics.add_int, i0, Literal(1); type = Int)
        c = cell!(lb, Int)
        cell_set!(lb, c, s)
        try!(lb) do body, h, t
            done = jcall(body, Core.Intrinsics.slt_int, n, i; type = Bool)
            if!(body, done) do th, el, _
                break!(th, lp, s)
                yield!(el)
            end
            s2 = jcall(body, Core.Intrinsics.add_int, s, jcall(body, tryop_g, i; type = Int); type = Int)
            continue!(body, lp, i, s2)
            v = cell_get!(h, c)
            pop!_(h, t)
            break!(h, lp, jcall(h, Core.Intrinsics.sub_int, v, Literal(100); type = Int))
        end
        unreachable!(lb)
    end
    return!(b, result(ir, lp))
end

const Op_ = RegionIR.Op
tryop_of(ir) = (out = RegionIR.Op[]; walk(op -> kind(ir, op) == K_TRY && push!(out, op), ir); out)

@testset "try and cells" begin

@testset "the region-owner interface" begin
    ir = tryop_basic()
    t = only(tryop_of(ir))
    body, handler = regions(ir, t)
    # the handler can be reached as soon as the try is entered
    @test entry_successors(ir, t) == [entry(body), entry(handler)]
    @test region_successors(ir, t, body) == [completion(t)]
    @test region_successors(ir, t, handler) == [completion(t)]
    @test isempty(arguments(ir, body)) && isempty(arguments(ir, handler))
    # a scope-only try has its body alone
    ir = tryop_scope(true)
    t = only(tryop_of(ir))
    @test length(regions(ir, t)) == 1
    @test entry_successors(ir, t) == [entry(only(regions(ir, t)))]
    @test RegionIR.unpack(ir, only(operands(ir, t))) == Literal(nothing)
    ir = tryop_scope(false)
    @test isempty(operands(ir, only(tryop_of(ir))))
end

@testset "leave actions" begin
    # the trys whose body a transfer leaves, innermost first
    ir = tryop_nested()
    outer, inner = tryop_of(ir)
    exits = Dict{RegionIR.Op, Vector{RegionIR.Op}}()
    walk(ir) do op
        kind(ir, op) in (K_BREAK, K_YIELD) || return
        es = edges(ir, op)
        isempty(es) || (exits[op] = left_trys(ir, first(es)))
    end
    # the inner body's yield leaves the inner try; the inner handler's break to the
    # outer try leaves only the outer body; the outer body's yield leaves the outer try
    @test terminator(ir, regions(ir, inner)[1]) in keys(exits)
    @test exits[terminator(ir, regions(ir, inner)[1])] == [inner]
    @test exits[terminator(ir, regions(ir, inner)[2])] == Op_[]
    @test exits[terminator(ir, regions(ir, outer)[1])] == [outer]
    @test exits[terminator(ir, regions(ir, outer)[2])] == Op_[]
    brk = only(op for op in keys(exits) if kind(ir, op) == K_BREAK)
    @test exits[brk] == [outer]
    # `continue` and `break` to a loop from a try body in it leave the try
    ir = tryop_loop()
    t = only(tryop_of(ir))
    walk(ir) do op
        kind(ir, op) in (RegionIR.K_CONTINUE, K_BREAK) || return
        inbody = RegionIR.encloses(ir, regions(ir, t)[1], RegionIR.parent(ir, op))
        @test left_trys(ir, only(edges(ir, op))) == (inbody ? [t] : Op_[])
    end
end

@testset "printing" begin
    s = sprint(show, MIME"text/plain"(), tryop_basic())
    @test occursin(r"%\d+ = core.cell :: (RegionIR\.)?Cell{Int64}", s)
    @test occursin(r"core.cell_set %\d+, %\d+", s)
    @test occursin(r"#\d+: %\d+ = core.try :: Int64 \{", s)
    @test occursin(r"%\d+ = core.cell_get %\d+ :: Int64", s)
    @test occursin(r"julia.pop_exception token\(#\d+\)", s)
    s = sprint(show, MIME"text/plain"(), tryop_scope(true))
    @test occursin("core.try nothing :: Int64", s)
end

@testset "uses" begin
    ir = tryop_basic()
    c = only(results(ir, only(op for op in all_ops(ir) if kind(ir, op) == K_CELL)))
    # a cell's handle is used by its accesses, and by nothing else
    @test sort([kind(ir, op).id for op in users(ir, c)]) == sort([K_CELL_SET.id, K_CELL_GET.id])
    x = arguments(ir, ROOT)[2]
    @test length(uses(ir, x)) == 2          # stored in the cell, and the call
    # the scope is an operand like any other
    ir = tryop_ir(Any[Any, Any]) do b, sc, ir
        t = try!(b, sc; types = (Int,), handler = false) do body, _, t
            yield!(body, jcall(body, tryop_readsv; type = Int))
        end
        return!(b, result(ir, t))
    end
    @test only(users(ir, arguments(ir, ROOT)[2])) == only(tryop_of(ir))
end

@testset "verification" begin
    unchecked(f) = (RegionIR.CHECK_EDITS[] = false; try f() finally RegionIR.CHECK_EDITS[] = true end)
    problems(ir) = join((i.message for i in verify(ir; throw = false)), "; ")
    # the arity of the try's results on every exit
    ir = unchecked(() -> tryop_ir(Any[Any, Int]; check = false) do b, x, ir
        t = try!(b; types = (Int,)) do body, h, t
            yield!(body)
            yield!(h, x)
        end
        return!(b, result(ir, t))
    end)
    @test occursin("carries 0 values", problems(ir))
    # a try has a body and at most one handler, no arguments, at most one scope, which
    # is not absent
    for (scope, nregions, args) in (((Absent(),), 2, ()), ((Literal(1), Literal(2)), 2, ()),
                                    ((), 3, ()), ((), 2, (Int,)))
        ir = IR(Any[Any])
        b = Builder(ir)
        t = add!(b, K_TRY, scope...; regions = nregions,
                 region_args = Tuple(k == 1 ? args : () for k in 1:nregions))
        foreach(r -> yield!(Builder(ir, r)), regions(ir, t))
        return!(b, Literal(0))
        @test !isempty(verify(ir; throw = false))
    end
    # a cell's handle is only the cell of its accesses
    ir = IR(Any[Any])
    b = Builder(ir)
    c = cell!(b, Int)
    return!(b, c)
    @test occursin("other than as the cell", problems(ir))
    ir = IR(Any[Any, Int])
    b = Builder(ir)
    x = arguments(ir, ROOT)[2]
    c = cell!(b, Int)
    add!(b, K_CELL_SET, c, Absent())
    add!(b, K_CELL_SET, x, x)
    return!(b, Literal(0))
    p = problems(ir)
    @test occursin("an absent value", p)
    @test occursin("is not a cell's handle", p)
    # a value of a `Cell` type that is no cell's handle: the kind check reads only the
    # operand's type, the verifier where it comes from
    ir = IR(Any[Any, Cell{Int}])
    b = Builder(ir)
    y = arguments(ir, ROOT)[2]
    cell_get!(b, y)
    return!(b, Literal(0))
    p = problems(ir)
    @test occursin("its cell $y is not a cell's handle", p)
    @test !occursin("Cell` type", p)
    # checked edits refuse an access to what is not a cell
    ir = tryop_basic()
    g = only(op for op in all_ops(ir) if kind(ir, op) == K_CELL_GET)
    x = arguments(ir, ROOT)[2]
    @test_throws ArgumentError RegionIR.replace!(ir, g, K_CELL_GET, x; types = (Int,))
    @test_throws ArgumentError RegionIR.setoperand!(ir, RegionIR.Use(g, 1), x)
    @test isempty(verify(ir; throw = false))
    # `pop_exception` names a try with a handler, and runs in that handler or after it
    ir = tryop_basic()
    t = only(tryop_of(ir))
    unchecked() do
        add!(Builder(ir, RegionIR.before(first(RegionIR.ops(ir, regions(ir, t)[1])))),
             K_JL_POP_EXCEPTION, Token(t); types = (Nothing,))
    end
    @test occursin("neither in the handler of the try it names nor after it", problems(ir))
    ir = tryop_basic()
    t = only(tryop_of(ir))
    pop!_(Builder(ir, RegionIR.before(terminator(ir, ROOT))), t)
    @test isempty(verify(ir; throw = false))         # after the try
    ir = unchecked(() -> tryop_ir(Any[Any]; check = false) do b, ir
        t = try!(b; handler = false) do body, _, t
            yield!(body)
        end
        pop!_(b, t)
        return!(b, Literal(0))
    end)
    @test occursin("names a try without a handler", problems(ir))
    # a pop after an `if` whose arm holds the try, and whose other arm returns, runs
    # only after the try
    ir = tryop_ir(Any[Any, Bool]) do b, c, ir
        local t
        if!(b, c) do th, el, _
            t = try!(th) do body, h, t
                yield!(body)
                pop!_(h, t)
                yield!(h)
            end
            yield!(th)
            return!(el, Literal(1))
        end
        pop!_(b, t)
        return!(b, Literal(0))
    end
    @test isempty(verify(ir; throw = false))
    oc = rt_lower(CC.IRCode(ir))
    @test oc(true) == 0 && oc(false) == 1
    # a pop after the `if` whose arm holds the try is not after the try
    ir = unchecked(() -> tryop_ir(Any[Any, Bool]; check = false) do b, c, ir
        local t
        if!(b, c) do th, el, _
            t = try!(th) do body, h, t
                yield!(body)
                yield!(h)
            end
            yield!(th)
            yield!(el)
        end
        pop!_(b, t)
        return!(b, Literal(0))
    end)
    @test occursin("nor after it", problems(ir))
end

@testset "statements" begin
    # `pop_exception` names its handler by token; cells have no Julia statement form
    ir = tryop_basic()
    t = only(tryop_of(ir))
    p = only(op for op in all_ops(ir) if kind(ir, op) == K_JL_POP_EXCEPTION)
    @test RegionIR.statement(x -> x, ir, p) == Expr(:pop_exception, Token(t))
    for k in (K_CELL, K_CELL_SET, K_CELL_GET)
        op = first(op for op in all_ops(ir) if kind(ir, op) == k)
        @test_throws ArgumentError RegionIR.statement(ir, op)
    end
    @test_throws ArgumentError RegionIR.statement(ir, t)
end

@testset "export" begin
    # Exported to `EnterNode`, `:leave`, `UpsilonNode`, `PhiCNode` and `pop_exception`;
    # the result passes Julia's verifier and catches, popping the exception stack.
    for (ir, cases) in ((tryop_basic(), (1 => 2, 20 => -20)),
                        (tryop_leave(), (-2 => 6, 1 => 2, 20 => 0)),
                        (tryop_set_in_arm(), (-3 => -3, 4 => 5, 20 => 21)),
                        (tryop_nested(), (1 => 3, 10 => -2, 15 => 1, 25 => -1)),
                        (tryop_loop(), (0 => 0, 3 => 9, 10 => 65, 11 => -35)))
        code = CC.IRCode(ir)
        @test (CC.verify_ir(code); true)
        stmts = code.stmts.stmt
        @test count(s -> s isa Core.EnterNode, stmts) == length(tryop_of(ir))
        @test any(s -> s isa Core.PhiCNode, stmts) ==
              any(op -> kind(ir, op) == K_CELL_GET, all_ops(ir))
        # Julia ends a block at each `:leave`
        for (k, s) in enumerate(stmts)
            Meta.isexpr(s, :leave) || continue
            @test k == last(code.cfg.blocks[CC.block_for_inst(code.cfg, k)].stmts)
        end
        oc = rt_lower(code)
        for (x, expected) in cases
            @test oc(x) == expected
            @test isempty(current_exceptions())
        end
    end
    # the `break` and `continue` from the loop's try body leave it, the handler's
    # `break` does not
    code = CC.IRCode(tryop_loop())
    @test count(s -> Meta.isexpr(s, :leave), code.stmts.stmt) == 2
    # the inner handler's exit leaves only the outer try
    code = CC.IRCode(tryop_nested())
    @test count(s -> Meta.isexpr(s, :leave) && length(s.args) == 1, code.stmts.stmt) ==
          count(s -> Meta.isexpr(s, :leave), code.stmts.stmt)
    # the code after an `if` whose arm leaves the body falls through to the right block
    oc = rt_lower(CC.IRCode(tryop_if_after_leave()))
    for (a, b, expected) in ((false, false, 33), (false, true, 22), (true, false, 11))
        @test oc(a, b) == expected
    end
    # a handler that rethrows
    oc = rt_lower(CC.IRCode(tryop_rethrow()))
    @test oc(1) == 2
    @test_throws "big: 20" oc(20)
    @test isempty(current_exceptions())
    # the empty scope operand is kept: the body does not see the caller's bindings
    for (scoped, expected) in ((true, 1), (false, 5))
        code = CC.IRCode(tryop_scope(scoped))
        enter = only(s for s in code.stmts.stmt if s isa Core.EnterNode)
        @test enter.catch_dest == 0
        @test isdefined(enter, :scope) == scoped
        oc = rt_lower(code)
        @test Base.ScopedValues.with(() -> oc(), TRYOP_SV => 5) == expected
    end
    # a cell declared in a loop is unassigned again at each declaration: Julia keeps
    # one storage for the call
    ir = tryop_ir(Any[Any, Int]) do b, n, ir
        lp = loop!(b, Literal(0); types = (Int,)) do lb, (i,), lp
            c = cell!(lb, Int)
            first_ = jcall(lb, Core.Intrinsics.slt_int, i, Literal(1); type = Bool)
            if!(lb, first_) do th, el, _
                cell_set!(th, c, Literal(42))
                yield!(th)
                yield!(el)
            end
            try!(lb) do body, h, t
                yield!(body)
                cell_get!(h, c)
                pop!_(h, t)
                yield!(h)
            end
            i2 = jcall(lb, Core.Intrinsics.add_int, i, Literal(1); type = Int)
            done = jcall(lb, Core.Intrinsics.slt_int, n, i2; type = Bool)
            if!(lb, done) do th, el, _
                break!(th, lp, i2)
                yield!(el)
            end
            continue!(lb, lp, i2)
        end
        return!(b, result(ir, lp))
    end
    code = CC.IRCode(ir)
    @test (CC.verify_ir(code); true)
    phic = only(s for s in code.stmts.stmt if s isa Core.PhiCNode)
    @test length(phic.values) == 2
    @test any(v -> code.stmts.stmt[v.id] == Core.UpsilonNode(), phic.values)
    @test rt_lower(code)(3) == 4
    # a read gives the cell's content type
    ir = tryop_basic()
    g = only(op for op in all_ops(ir) if kind(ir, op) == K_CELL_GET)
    RegionIR.CHECK_EDITS[] = false
    try
        r = only(results(ir, g))
        ir.val_type[r.id] = Float64
    finally
        RegionIR.CHECK_EDITS[] = true
    end
    @test any(i -> occursin("gives a `Float64`", i.message), verify(ir; throw = false))
    # forgetting the facts forgets what a cell holds, not that it is one
    ir = tryop_basic()
    RegionIR.forget_facts!(ir)
    c = only(results(ir, only(op for op in all_ops(ir) if kind(ir, op) == K_CELL)))
    @test RegionIR.type(ir, c) == Cell{Any}
    @test isempty(verify(ir; throw = false))
    @test rt_lower(CC.IRCode(ir))(20) == -20
    # Julia IR has one phic per cell
    ir = tryop_basic()
    h = regions(ir, only(tryop_of(ir)))[2]
    c = only(results(ir, only(op for op in all_ops(ir) if kind(ir, op) == K_CELL)))
    cell_get!(Builder(ir, RegionIR.at_start(h)), c)
    @test_throws "read twice" CC.IRCode(ir)
end

end
