# Check the exit-preserving lift, structured export and natural loop analysis.

using RegionIR: IR, ROOT, Op, Value, Literal, Absent, Builder, kind, ops, regions,
                operands, arguments, results, terminator, edges, target, walk, verify,
                VerifierError, structurize, code_structured, LiftError, isabsent,
                isliteral, isvalue, literal, unpack, completion, entry, if!, loop!, yield!,
                break!, continue!, return!, add!, value!, K_CFG, K_IF, K_LOOP, K_BLOCK,
                K_YIELD, K_BREAK, K_CONTINUE, K_RETURN, K_UNREACHABLE, K_BR, K_CONDBR,
                K_JL_CALL
using Core: SSAValue, GotoNode, GotoIfNot, ReturnNode, PhiNode, Argument

include(joinpath(@__DIR__, "..", "bench", "shapes.jl"))

# Return true only on the first call after a reset.
const T4_TICKS = Ref(0)
t4_again() = (T4_TICKS[] += 1) < 2

st_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
st_ops(ir, k) = filter(op -> kind(ir, op) == k, st_ops(ir))

# Count operands carried by transfers and loop initializers after lifting.
function carried(ir)
    n = 0
    for op in st_ops(ir)
        k = kind(ir, op)
        if k == K_YIELD
            n += length(operands(ir, op))
        elseif k == K_BREAK || k == K_CONTINUE
            n += length(RegionIR.arguments(ir, only(edges(ir, op))))
        elseif k == K_LOOP
            n += length(operands(ir, op))
        end
    end
    return n
end

# Count edge inputs, including operands supplied to the CFG entry.
function cfg_slots(ir)
    cfg = first(ops(ir, ROOT))
    n = length(operands(ir, cfg))
    for r in regions(ir, cfg)
        t = terminator(ir, r)
        RegionIR.isexplicit(ir, t) || continue
        for e in edges(ir, t)
            n += length(RegionIR.arguments(ir, e))
        end
    end
    return n
end

# Count fresh results of a preceding `block` or `try` that initialize a loop.
# Exclude original block arguments in `args` because the corresponding CFG
# edges already account for them, even if their bindings moved.
function forwarded(ir, args)
    n = 0
    for lp in st_ops(ir, K_LOOP)
        prev = RegionIR.prev_op(ir, lp)
        (prev === nothing || !(kind(ir, prev) in (K_BLOCK, RegionIR.K_TRY))) && continue
        rs = results(ir, prev)
        n += count(o -> o isa Value && o in rs && !(o in args),
                   operands(ir, lp))
    end
    return n
end

# Check slot counts against the actual IR. Each original slot survives unless
# the lift substitutes its input. Extra operands can come from forwarding a
# label result into a loop or carrying a definition out of a protected body.
function lift_checked(code)
    ir = IR(code)
    # Count slots after merging duplicate phis, which we test separately.
    RegionIR.merge_same_args!(ir, first(ops(ir, ROOT)))
    slots = cfg_slots(ir)
    args = [a for r in regions(ir, first(ops(ir, ROOT))) for a in arguments(ir, r)]
    st = RegionIR.lift!(ir)
    verify(ir; profile = :exits)
    # A multiplexer introduces its own slots before the lift.
    if st.muxes == 0
        aliased = count(a -> !RegionIR.isalive(ir, a), args)
        # A `try` result can also initialize a loop. Only the lift knows
        # whether it forwarded a label result or exposed a protected value.
        fw = st.trys == 0 ? forwarded(ir, args) : st.forwarded
        @test carried(ir) == slots - aliased + fw + st.try_carries
        @test st.aliased == aliased && st.forwarded == fw
        @test st.branch_slots + st.init_slots + st.aliased + st.retained == slots
    end
    return ir, st
end

# Compare the exported code with `f` on each input.
function lifted_matches(f, code, inputs)
    ir, _ = lift_checked(code)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    oc = rt_lower(back)
    return all(args -> isequal(f(args...), oc(args...)), inputs)
end

# For hand-built IR, use the unmodified code as the reference.
function same_execution(code, inputs)
    ir, st = lift_checked(code)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    a, b = rt_lower(code), rt_lower(back)
    return all(args -> isequal(a(args...), b(args...)), inputs), ir, st
end

# The protected body exits directly to a loop header. The handler returns.
function eh_loop_after_leave_ir()
    code = build_ir([
        (stmts = [(Core.EnterNode(5), Any)], succs = [2, 5]),
        (stmts = [(Expr(:leave, SSAValue(1)), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[2, 4], Any[0, SSAValue(3)]), Int),
                  (GotoIfNot(Argument(2), 6), Any)], succs = [4, 6]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(ReturnNode(-1), Any)], succs = Int[]),
        (stmts = [(ReturnNode(SSAValue(3)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    return entry_preds!(code; handlers = [5])
end

@testset "structurize" begin

@testset "f2 returns from inside its loop" begin
    code, _ = only(Base.code_ircode(f2, Tuple{Vector{Int}, Int}))
    ir, st = lift_checked(code)
    lp = only(st_ops(ir, K_LOOP))
    body = only(regions(ir, lp))
    # Both early returns remain inside the loop region.
    rets = filter(op -> RegionIR.encloses(ir, body, RegionIR.parent(ir, op)), st_ops(ir, K_RETURN))
    @test length(rets) == 2
    # The loop carries one value per distinct header phi. The value and
    # iteration state of `eachindex` have identical inputs.
    blocks = code.cfg.blocks
    hdr = only(i for (i, b) in enumerate(blocks) if any(p -> p >= i, b.preds))
    nphis = count(i -> code.stmts.stmt[i] isa PhiNode, blocks[hdr].stmts)
    @test length(operands(ir, lp)) == length(arguments(ir, body)) == nphis - 1
    @test st.init_slots == length(operands(ir, lp)) && st.forwarded == 0
    @test isempty(st_ops(ir, K_CFG))
    # The return paths are inside the region but cannot reach another iteration.
    nl = natural_loop(ir, lp)
    @test !any(in(nl), rets)
    for r in rets
        @test RegionIR.prev_op(ir, r) ∉ nl
        @test RegionIR.parent(ir, RegionIR.prev_op(ir, r)) == RegionIR.parent(ir, r)
    end
    @test any(op -> kind(ir, op) == K_CONTINUE, nl)
    @test first(ops(ir, body)) in nl
    v = [3, 9, 4]
    for t in (9, 4, 100, -1)
        @test lifted_matches(f2, code, [(v, t), (Int[], t)])
    end
end

@testset "shapes" begin
    for (f, tt, inputs) in ((f1, Tuple{Int, Bool}, [(3, true)]),
                            (f3, Tuple{Int, Int}, [(1, 2), (-1, 2), (1, -2)]))
        code, _ = only(Base.code_ircode(f, tt))
        @test lifted_matches(f, code, inputs)
    end
end

# Each of the two entry edges and two backedges supplies a different value.
@testset "two entries, two latches" begin
    add(a, b) = Expr(:call, GlobalRef(Base, :add_int), a, b)
    mul(a, b) = Expr(:call, GlobalRef(Base, :mul_int), a, b)
    lt(a, b) = Expr(:call, GlobalRef(Base, :slt_int), a, b)
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),                # 1
        (stmts = [(GotoNode(4), Any)], succs = [4]),                                  # 2
        (stmts = [(GotoNode(4), Any)], succs = [4]),                                  # 3
        (stmts = [(PhiNode(Int32[2, 3, 5, 6], Any[10, 20, SSAValue(7), SSAValue(10)]), Int),
                  (lt(SSAValue(4), 100), Bool),
                  (GotoIfNot(SSAValue(5), 7), Any)], succs = [5, 7]),                 # 4
        (stmts = [(add(SSAValue(4), 7), Int), (lt(SSAValue(7), 50), Bool),
                  (GotoIfNot(SSAValue(8), 4), Any)], succs = [6, 4]),                 # 5
        (stmts = [(mul(SSAValue(4), 3), Int), (GotoNode(4), Any)], succs = [4]),      # 6
        (stmts = [(ReturnNode(SSAValue(4)), Any)], succs = Int[]),                    # 7
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    CC.verify_ir(code)
    ok, ir, st = same_execution(code, [(true,), (false,)])
    @test ok
    @test rt_lower(code)(true) == 104
    lp = only(st_ops(ir, K_LOOP))
    # One block joins the entry edges. Each latch continues the loop independently.
    @test st.forwarded == 1
    @test length(st_ops(ir, K_CONTINUE)) == 2
    @test all(op -> length(RegionIR.arguments(ir, only(edges(ir, op)))) == 1,
              st_ops(ir, K_CONTINUE))
end

# The backedge swaps two loop arguments at CFG entry.
@testset "loop at the entry, swapped carries" begin
    code = build_ir([
        (stmts = [(PhiNode(Int32[0, 2], Any[1, SSAValue(2)]), Int),
                  (PhiNode(Int32[0, 2], Any[2, SSAValue(1)]), Int),
                  (PhiNode(Int32[0, 2], Any[0, SSAValue(6)]), Int),
                  (Expr(:call, GlobalRef(Base, :slt_int), SSAValue(3), Argument(2)), Bool),
                  (GotoIfNot(SSAValue(4), 3), Any)], succs = [2, 3]),
        (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), 1), Int),
                  (GotoNode(1), Any)], succs = [1]),
        (stmts = [(Expr(:call, GlobalRef(Base, :sub_int), SSAValue(1), SSAValue(2)), Int),
                  (ReturnNode(SSAValue(8)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    entry_preds!(code)
    CC.verify_ir(code)
    ok, ir, st = same_execution(code, [(0,), (1,), (4,), (5,)])
    @test ok
    @test rt_lower(code)(5) == 1
    lp = only(st_ops(ir, K_LOOP))
    @test kind(ir, first(ops(ir, ROOT))) == K_LOOP
    @test st.init_slots == 3
end

# Both arms branch to the same block with different arguments.
@testset "both edges to one block" begin
    ir = IR([Any, Bool])
    _, c = arguments(ir, ROOT)
    b = Builder(ir)
    cfg!(b, [Type[], Type[Int]]) do (b1, b2), cfg
        r2 = regions(ir, cfg)[2]
        condbr!(b1, c, r2 => (Literal(1),), r2 => (Literal(2),))
        RegionIR.return!(b2, only(arguments(ir, r2)))
    end
    RegionIR.unreachable!(b)
    ir.ext = fresh_info(Any[Tuple{}, Bool])
    st = RegionIR.lift!(ir)
    verify(ir; profile = :exits)
    @test st.blocks == 1 && st.branch_slots == 2
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test execute(back, true) == 1
    @test execute(back, false) == 2
end

# A `block` binds the undefined input. Export must leave the phi input absent.
@testset "one undefined input" begin
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(PhiNode(Int32[1], Any[]), Int),
                  (GotoIfNot(Argument(3), 4), Any)], succs = [3, 4]),
        (stmts = [(ReturnNode(0), Any)], succs = Int[]),
        (stmts = [(Expr(:call, GlobalRef(Base, :add_int), SSAValue(2), 1), Int),
                  (ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool, Bool])
    resize!(code.stmts.stmt[2].values, 1)       # one edge, no value
    entry_preds!(code)
    CC.verify_ir(code)
    ir, st = lift_checked(code)
    @test st.retained == 1 && st.absent == 1 && st.aliased == 0
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    oc = rt_lower(back)
    @test oc(false, true) == 0
    @test oc(true, true) == 0
end

# Substituting the wider input would lose the phi's type refinement.
@testset "one wider input" begin
    code = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Base, :identity), Argument(2)), Any),
                  (GotoIfNot(Argument(3), 3), Any)], succs = [2, 3]),
        (stmts = [(PhiNode(Int32[1], Any[SSAValue(1)]), Int),
                  (ReturnNode(SSAValue(3)), Any)], succs = Int[]),
        (stmts = [(ReturnNode(0), Any)], succs = Int[]),
    ], Any[Tuple{}, Int, Bool])
    entry_preds!(code)
    CC.verify_ir(code)
    ir, st = lift_checked(code)
    @test st.retained == 1 && st.aliased == 0
    blk = only(st_ops(ir, K_BLOCK))
    @test RegionIR.type(ir, only(results(ir, blk))) == Int
    back = CC.IRCode(ir)
    @test rt_lower(back)(5, true) == 5
end

# A nested guard exits the loop to a `block` that returns values.
@testset "a nested guard breaks out" begin
    function g4(n::Int, k::Int)
        acc = 0
        for i in 1:n
            if i == k
                acc = -acc
                break
            elseif i > 2k
                acc += 100
                break
            end
            acc += i
        end
        return acc
    end
    code, _ = only(Base.code_ircode(g4, Tuple{Int, Int}))
    @test lifted_matches(g4, code, [(n, k) for n in 0:6 for k in 0:4])
    ir, _ = lift_checked(code)
    @test any(op -> !isempty(results(ir, op)), st_ops(ir, K_BLOCK))
    @test any(op -> RegionIR.kind(ir, RegionIR.owner(ir, RegionIR.parent(ir, op))) == K_IF,
              st_ops(ir, K_BREAK))
end

@testset "irreducible control flow" begin
    add(a, b) = Expr(:call, GlobalRef(Base, :add_int), a, b)
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),                # 1
        (stmts = [(PhiNode(Int32[1, 4], Any[0, SSAValue(8)]), Int),
                  (add(SSAValue(2), 1), Int), (GotoNode(3), Any)], succs = [3]),      # 2
        (stmts = [(PhiNode(Int32[1, 2], Any[100, SSAValue(3)]), Int),
                  (Expr(:call, GlobalRef(Base, :slt_int), SSAValue(5), 10), Bool),
                  (GotoIfNot(SSAValue(6), 5), Any)], succs = [4, 5]),                 # 3
        (stmts = [(add(SSAValue(5), 2), Int), (GotoNode(2), Any)], succs = [2]),      # 4
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),                    # 5
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    CC.verify_ir(code)
    # The lift needs a multiplexer to give the cycle a unique entry.
    ir = IR(code)
    st = RegionIR.lift!(ir)
    @test st.muxes == 1
    verify(ir; profile = :exits)
    oc = rt_lower(CC.IRCode(ir))
    @test oc(true) == rt_lower(code)(true) && oc(false) == rt_lower(code)(false)
end

function kept_index_sum(xs::Vector{Int}, n::Int)
    s = 0
    for x in xs
        try
            s += div(x, n)
        catch
            s -= 1
        end
        x > 100 && break
    end
    return s
end
function kept_index_max(xs::Vector{Int}, n::Int)
    m = 0
    for x in xs
        x > n && break
        x > m && (m = x)
    end
    return m == 0 ? n : m
end

# Building the use index before lifting must preserve the output and leave
# the index valid after each pass.
@testset "the lifts keep a use index" begin
    for (f, profile, after!) in ((kept_index_max, :exits, RegionIR.form_ifelse!),
                                 (kept_index_sum, :single_exit, RegionIR.expand_loops!))
        code = only(Base.code_ircode(f, (Vector{Int}, Int)))[1]
        cold, warm = IR(code), IR(code)
        RegionIR.useindex!(warm)
        for ir in (cold, warm)
            RegionIR.lift!(ir; profile)
            @test packed(ir) && (ir.useindex !== nothing) == (ir === warm)
            after!(ir)
        end
        @test sprint(show, MIME"text/plain"(), cold) == sprint(show, MIME"text/plain"(), warm)
        @test (RegionIR.nops(cold), RegionIR.nvalues(cold), RegionIR.nregions(cold)) ==
              (RegionIR.nops(warm), RegionIR.nvalues(warm), RegionIR.nregions(warm))
        @test cold.useindex === nothing && (warm.useindex !== nothing)
        @test isempty(RegionIR.check_useindex(warm))
    end
    # A CFG that never completes makes later token uses dead. Discard them
    # before redirecting the surviving references to their new `try`.
    ir = IR(only(Base.code_ircode(kept_index_sum, (Vector{Int}, Int)))[1])
    cfg = first(ops(ir, ROOT))
    enter = only(op for r in regions(ir, cfg) for op in ops(ir, r)
                 if kind(ir, op) == RegionIR.K_JL_ENTER)
    insert!(ir, RegionIR.before(RegionIR.terminator(ir, ROOT)), K_TEST_REF, RegionIR.Token(enter))
    RegionIR.useindex!(ir)
    RegionIR.batch!(ir) do
        RegionIR.lift_single!(ir, cfg, RegionIR.prepare_handlers!(ir, cfg))
    end
    @test ir.useindex !== nothing && isempty(RegionIR.check_useindex(ir))
end

# The outer loop has a single entry, but the nested cycle has two.
@testset "irreducible inside a loop" begin
    add(a, b) = Expr(:call, GlobalRef(Base, :add_int), a, b)
    lt(a, b) = Expr(:call, GlobalRef(Base, :slt_int), a, b)
    code = build_ir([
        (stmts = [(GotoNode(2), Any)], succs = [2]),                                   # 1
        (stmts = [(PhiNode(Int32[1, 7], Any[0, SSAValue(14)]), Int),                   # 2
                  (PhiNode(Int32[1, 7], Any[0, SSAValue(15)]), Int),
                  (lt(SSAValue(2), 3), Bool), (GotoIfNot(SSAValue(4), 8), Any)], succs = [3, 8]),
        (stmts = [(GotoIfNot(Argument(2), 5), Any)], succs = [4, 5]),                 # 3
        (stmts = [(PhiNode(Int32[3, 6], Any[0, SSAValue(10)]), Int),                   # 4
                  (add(SSAValue(7), 1), Int), (GotoNode(5), Any)], succs = [5]),
        (stmts = [(PhiNode(Int32[3, 4], Any[10, SSAValue(8)]), Int),                   # 5
                  (lt(SSAValue(10), 5), Bool), (GotoIfNot(SSAValue(11), 7), Any)], succs = [6, 7]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),                                    # 6
        (stmts = [(add(SSAValue(2), 1), Int), (add(SSAValue(3), SSAValue(10)), Int),   # 7
                  (GotoNode(2), Any)], succs = [2]),
        (stmts = [(ReturnNode(SSAValue(3)), Any)], succs = Int[]),                      # 8
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    CC.verify_ir(code)
    @test rt_lower(code)(true) == 15 && rt_lower(code)(false) == 30
    ok, ir, st = same_execution(code, [(true,), (false,)])
    @test ok && st.muxes == 1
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
    ir = structurize(code)
    @test length(st_ops(ir, RegionIR.K_TRY)) == 1
    oc = rt_lower(CC.IRCode(ir))
    @test oc(1) == 2 && oc(0) == 1
    # Only `y` needs an extra transfer operand. The protected body defines
    # it and the code after the `try` reads it through the `try` result.
    function k(x)
        local y
        try
            y = x > 0 ? error("no") : x - 1
        catch
            return 0
        end
        return y * 2
    end
    code, _ = only(Base.code_ircode(k, Tuple{Int}))
    ir, st = lift_checked(code)
    @test st.trys == 1 && st.try_carries == 1
    @test length(results(ir, only(st_ops(ir, RegionIR.K_TRY)))) == 1
    oc = rt_lower(CC.IRCode(ir))
    @test oc(1) == 0 && oc(-3) == -8
    # The `try` serves as the label for the following loop header. It forwards
    # the initial value without carrying any extra definition out of the body.
    code = eh_loop_after_leave_ir()
    CC.verify_ir(code)
    ir, st = lift_checked(code)
    @test st.trys == 1 && st.forwarded == 1 && st.try_carries == 0
    t = only(st_ops(ir, RegionIR.K_TRY))
    @test kind(ir, RegionIR.next_op(ir, t)) == K_LOOP
    # Insert a block between the leave and the loop header. That block now
    # supplies the initial value, which the `try` must expose as a result
    # because the protected body defines it.
    code = build_ir([
        (stmts = [(Core.EnterNode(6), Any)], succs = [2, 6]),
        (stmts = [(Argument(3), Int), (Expr(:leave, SSAValue(1)), Any)], succs = [3]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(PhiNode(Int32[3, 5], Any[SSAValue(2), SSAValue(5)]), Int),
                  (GotoIfNot(Argument(2), 7), Any)], succs = [5, 7]),
        (stmts = [(GotoNode(4), Any)], succs = [4]),
        (stmts = [(ReturnNode(-1), Any)], succs = Int[]),
        (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool, Int])
    entry_preds!(code; handlers = [6])
    CC.verify_ir(code)
    ir, st = lift_checked(code)
    @test st.forwarded == 0 && st.init_slots == 1 && st.try_carries == 1
    @test rt_lower(CC.IRCode(ir))(false, 42) == rt_lower(code)(false, 42) == 42
end

@testset "a cfg island inside a protected body stays one" begin
    # Julia imports flat CFGs, so build a nested one by hand. A definition
    # visible across blocks of that CFG needs no extra `try` result.
    ir = IR(eh_loop_after_leave_ir())
    cfg = first(ops(ir, ROOT))
    r = regions(ir, cfg)[2]
    b = Builder(ir, RegionIR.before(first(ops(ir, r))))
    cfg!(b, [Type[], Type[]]; types = (Int,)) do (c1, c2), inner
        x = value!(c1, RegionIR.K_JL_VALUE, Literal(10); type = Int)
        br!(c1, regions(ir, inner)[2])
        yield!(c2, x)
    end
    verify(ir)
    st = RegionIR.lift!(ir)
    @test st.try_carries == 0
    verify(ir)
    @test any(i -> occursin("unstructured cfg", i.message),
              verify(ir; profile = :exits, throw = false))
end

# Translating a flat chain must keep both output nesting and stack usage bounded.
@testset "long chains" begin
    function depth(ir)
        deepest = 0
        walk(ir) do op
            r, k = RegionIR.parent(ir, op), 0
            while r != ROOT
                r, k = RegionIR.parent_region(ir, r), k + 1
            end
            deepest = max(deepest, k)
        end
        return deepest
    end
    n = 10_000
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    cfg!(b, [Type[] for _ in 1:n]) do bs, cfg
        rs = regions(ir, cfg)
        for i in 1:n-1
            br!(bs[i], rs[i+1])
        end
        return!(bs[n], Literal(1))
    end
    RegionIR.unreachable!(b)
    RegionIR.lift_exits!(ir, first(ops(ir, ROOT)))
    verify(ir; profile = :exits)
    @test depth(ir) == 0
    # Repeated `c || return i` guards nest the returns and leave the rest flat.
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    cfg!(b, [Type[] for _ in 1:2n+1]) do bs, cfg
        rs = regions(ir, cfg)
        for i in 1:n
            condbr!(bs[2i-1], c, rs[2i+1] => (), rs[2i] => ())
            return!(bs[2i], Literal(i))
        end
        return!(bs[2n+1], Literal(0))
    end
    RegionIR.unreachable!(b)
    RegionIR.lift_exits!(ir, first(ops(ir, ROOT)))
    verify(ir; profile = :exits)
    @test depth(ir) == 1
end

# A backedge to the outer entry reruns the nested CFG. Its block argument
# must receive a fresh input on every visit.
@testset "nested cfg at the entry" begin
    ir = IR([Any])
    b = Builder(ir)
    cfg!(b, [Type[], Type[]]) do (b1, b2), outer
        r1, r2 = regions(ir, outer)
        inner = cfg!(b1, [Type[String]], Literal("initial"); types = (String,)) do (ib,), icfg
            yield!(ib, only(arguments(ir, only(regions(ir, icfg)))))
        end
        s = only(results(ir, inner))
        c = value!(b1, K_JL_CALL, Literal(t4_again); type = Bool)
        condbr!(b1, c, r1 => (), r2 => ())
        return!(b2, s)
    end
    RegionIR.unreachable!(b)
    ir.ext = fresh_info(Any[Tuple{}])
    verify(ir)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    T4_TICKS[] = 0
    @test rt_lower(back)() == "initial"
    @test T4_TICKS[] == 2
end

# Skip blocks reachable only from dead code during export.
@testset "dead branches in a cfg" begin
    ir = IR([Any])
    b = Builder(ir)
    cfg!(b, [Type[], Type[]]) do (b1, b2), cfg
        r2 = regions(ir, cfg)[2]
        outer = block!(b1; types = (Int,)) do body, _
            block!(body) do inner, _
                return!(inner, Literal(1))
            end
            yield!(body, Literal(5))
        end
        br!(b1, r2)
        return!(b2, only(results(ir, outer)))
    end
    RegionIR.unreachable!(b)
    ir.ext = fresh_info(Any[Tuple{}])
    verify(ir)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test rt_lower(back)() == 1
end

# A `break` targeting the CFG must still complete its replacement.
@testset "lifting edited IR" begin
    ir = IR([Any])
    b = Builder(ir)
    cfg = cfg!(b, [Type[]]; types = (Int,)) do (b1,), cfg
        break!(b1, cfg, Literal(7))
    end
    return!(b, only(results(ir, cfg)))
    verify(ir)
    x = only(results(ir, cfg))
    @test length(RegionIR.uses(ir, x)) == 1
    RegionIR.lift_exits!(ir, cfg)
    verify(ir; profile = :exits)
    @test ir.useindex !== nothing && isempty(RegionIR.check_useindex(ir))
    @test length(RegionIR.uses(ir, x)) == 1
    @test kind(ir, only(st_ops(ir, K_BLOCK))) == K_BLOCK
end

# Code after an operation that never completes must add no predecessors on export.
@testset "dead exits" begin
    ir = IR([Any])
    b = Builder(ir)
    outer = block!(b; types = (Int,)) do body, outer
        block!(body) do inner, _
            return!(inner, Literal(1))
        end
        yield!(body, Literal(5))
    end
    return!(b, only(results(ir, outer)))
    ir.ext = fresh_info(Any[Tuple{}])
    verify(ir)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test !any(s -> s isa PhiNode, back.stmts.stmt)
    @test rt_lower(back)() == 1
end

@testset "profiles" begin
    code, _ = only(Base.code_ircode(f2, Tuple{Vector{Int}, Int}))
    flat = structurize(code; profile = :cfg)
    @test isempty(verify(flat; profile = :cfg, throw = false))
    @test !isempty(verify(flat; profile = :exits, throw = false))
    lifted = structurize(code)
    @test isempty(verify(lifted; profile = :exits, throw = false))
    @test !isempty(verify(lifted; profile = :cfg, throw = false))
    @test_throws ArgumentError verify(lifted; profile = :nonsense)
    @test only(code_structured(f2, Tuple{Vector{Int}, Int})).first isa IR
end

# Check verifier diagnostics after deliberately corrupting lifted IR.
@testset "verifier on lifted IR" begin
    code, _ = only(Base.code_ircode(f2, Tuple{Vector{Int}, Int}))
    has(ir, msg) = any(i -> occursin(msg, i.message), verify(ir; throw = false))
    fresh() = (ir = IR(code); RegionIR.lift!(ir); ir)
    unchecked() do
        # Target a loop that does not enclose the break.
        ir = fresh()
        brk = first(st_ops(ir, K_BREAK))
        other = only(st_ops(ir, K_LOOP))
        # Write storage directly because the edit API rejects this target.
        e = only(edges(ir, brk))
        @test_throws ArgumentError RegionIR.redirect!(ir, e, completion(other), ())
        RegionIR.set_words!(ir, brk, RegionIR.Operand[], [0])
        ir.edge_target[RegionIR.edge_row(ir, e)] = completion(other)
        @test has(ir, "must complete an enclosing operation")
        # Supply one fewer operand than the target expects.
        ir = fresh()
        brk = first(filter(op -> length(RegionIR.arguments(ir, only(edges(ir, op)))) > 0,
                           st_ops(ir, K_BREAK)))
        words = collect(RegionIR.all_words(ir, brk))
        RegionIR.set_words!(ir, brk, words[1:end-1], [length(words) - 1])
        @test has(ir, "carries")
        # Use a value outside the loop body that defines it.
        ir = fresh()
        lp = only(st_ops(ir, K_LOOP))
        inner = first(results(ir, first(filter(op -> kind(ir, op) == K_JL_CALL,
                                                 collect(ops(ir, only(regions(ir, lp))))))))
        ret = last(st_ops(ir, K_RETURN))
        RegionIR.setoperand!(ir, RegionIR.Use(ret, 1), inner)
        @test has(ir, "not visible")
        # Read a `block` result inside its own body.
        ir = fresh()
        blk = first(filter(op -> !isempty(results(ir, op)), st_ops(ir, K_BLOCK)))
        y = terminator(ir, only(regions(ir, blk)))
        RegionIR.setoperand!(ir, RegionIR.Use(y, 1), first(results(ir, blk)))
        @test has(ir, "not visible")
    end
end


# A two-entry cycle requires a multiplexer before lifting.
function two_entries(x)
    x > 0 && @goto second
    @label first_entry
    x += 1
    @label second
    x += 2
    x < 10 && @goto first_entry
    return x
end

# Check that each transfer targets an operation or region in this IR or
# the function exit. Grouping by target must preserve the order of `incoming`.
function transfers_match_incoming(ir)
    trs = RegionIR.transfers(ir)
    targets = RegionIR.Target[RegionIR.function_exit]
    walk(ir) do op
        RegionIR.ownsregions(kind(ir, op)) || return
        push!(targets, completion(op))
        foreach(r -> push!(targets, entry(r)), regions(ir, op))
    end
    all(tr -> tr.target in targets, trs) || return false
    byt = Dict{RegionIR.Target, Vector{RegionIR.Transfer}}()
    foreach(tr -> push!(get!(Vector{RegionIR.Transfer}, byt, tr.target), tr), trs)
    return all(t -> get(byt, t, RegionIR.Transfer[]) == RegionIR.incoming(ir, t), targets)
end

@testset "duplicate phis" begin
    # Some Julia versions generate duplicate phis for `sin`. Check that the lift
    # merges them before building results. Two results are duplicates here if
    # every incoming transfer supplies the same input to both.
    function same_results(ir)
        rows = Dict{RegionIR.Op, Vector{Vector{Any}}}()
        for tr in RegionIR.transfers(ir)
            RegionIR.iscompletion(tr.target) || continue
            push!(get!(Vector{Vector{Any}}, rows, RegionIR.completed_op(tr.target)),
                  Any[u === nothing ? nothing : RegionIR.operand(ir, u) for u in tr.inputs])
        end
        return count(rows) do (op, rs)
            n = length(results(ir, op))
            any(j -> any(i -> all(r -> r[i] !== nothing && r[i] == r[j], rs), 1:j-1), 1:n)
        end
    end
    # Julia 1.15 has no duplicates here. The hand-built cases below check merge counts.
    code, _ = only(Base.code_ircode(sin, Tuple{Float64}))
    xs = [0.0, 0.5, 1.0, 2.0, 3.0, 10.0, 1e6, -7.5, Inf, NaN]
    for profile in (:exits, :single_exit)
        ir = IR(code)
        RegionIR.lift!(ir; profile)
        verify(ir; profile)
        @test same_results(ir) == 0
        profile === :single_exit && RegionIR.expand_loops!(ir)
        oc = rt_lower(CC.IRCode(ir))
        @test all(x -> isequal(oc(x), sin(x)), xs[1:end-2])
        @test_throws DomainError oc(Inf)
    end
    # The narrow phi receives `"wide"` on a path where only the wider phi is
    # read. Identical inputs alone cannot justify merging these two definitions.
    for T in (Int, Core.Const(7))
        phi() = PhiNode(Int32[2, 3], Any[7, "wide"])
        code = entry_preds!(build_ir([
            (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
            (stmts = [(GotoNode(4), Any)], succs = [4]),
            (stmts = [(GotoNode(4), Any)], succs = [4]),
            (stmts = [(phi(), T), (phi(), Any), (GotoIfNot(Argument(2), 6), Any)], succs = [5, 6]),
            (stmts = [(ReturnNode(SSAValue(4)), Any)], succs = Int[]),
            (stmts = [(ReturnNode(SSAValue(5)), Any)], succs = Int[]),
        ], Any[Tuple{}, Bool]))
        for profile in (:exits, :single_exit)
            ir = IR(code)
            @test RegionIR.lift!(ir; profile).merged == 0
            oc = rt_lower(CC.IRCode(ir))
            @test oc(true) === 7 && oc(false) == "wide"
        end
    end
    # Only the two `Int` phis may merge, in any order.
    for types in ([Any, Int, Int], [Int, Any, Int], [Int, Int, Any])
        phi() = PhiNode(Int32[2, 3], Any[7, 8])
        code = entry_preds!(build_ir([
            (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
            (stmts = [(GotoNode(4), Any)], succs = [4]),
            (stmts = [(GotoNode(4), Any)], succs = [4]),
            (stmts = [(phi(), types[1]), (phi(), types[2]), (phi(), types[3]),
                      (Expr(:call, GlobalRef(Core, :tuple), SSAValue(4), SSAValue(5), SSAValue(6)), Tuple{Any, Any, Any}),
                      (ReturnNode(SSAValue(7)), Any)], succs = Int[]),
        ], Any[Tuple{}, Bool]))
        ir = IR(code)
        @test RegionIR.lift!(ir; profile = :exits).merged == 1
        oc = rt_lower(CC.IRCode(ir))
        @test oc(true) === (7, 7, 7) && oc(false) === (8, 8, 8)
    end
end

@testset "transfers of lifted code" begin
    checked = Dict(:exits => 0, :single_exit => 0)
    kinds = Set{RegionIR.Kind}()
    # Include an `scf.while` whose after region takes its own payload and an
    # `scf.for` with a counter.
    function header_value(n)
        i = 0
        while true
            x = i * i
            x < n || return x
            i += 1
        end
    end
    counted(n) = (s = 0; for i in 1:n; s += i; end; s)
    cases = [corpus(); (header_value, Tuple{Int}); (counted, Tuple{Int});
             (two_entries, Tuple{Int})]
    for (f, tt) in cases, profile in (:exits, :single_exit)
        codes = try
            Base.code_ircode(f, tt)
        catch
            continue
        end
        for (code, _) in codes
            ir = structurize(code; profile)
            walk(op -> RegionIR.ownsregions(kind(ir, op)) && push!(kinds, kind(ir, op)), ir)
            @test transfers_match_incoming(ir)
            checked[profile] += 1
        end
    end
    @test checked[:exits] > 100 && checked[:single_exit] > 100
    # Also check the CFG before lifting.
    ir = structurize(first(only(Base.code_ircode(two_entries, Tuple{Int}))); profile = :cfg)
    push!(kinds, kind(ir, first(ops(ir, ROOT))))
    @test transfers_match_incoming(ir)
    # Ensure the corpus exercised all built-in region owners.
    @test issubset([K_CFG, K_IF, K_LOOP, K_BLOCK, RegionIR.K_TRY, RegionIR.K_SCF_FOR,
                    RegionIR.K_SCF_WHILE], kinds)
end

end
