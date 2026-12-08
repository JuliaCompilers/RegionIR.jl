# The edits the mutation layer exists for (PLAN §3.6, §3.7): a dead loop carry removed
# from each kind of loop, including a dead cycle; cuTile's conversion of scalars to tiles
# around a counted loop; the same edits with and without the use index; a lift that
# keeps a block argument narrower than its one input. Each edited function is run again
# through Julia where Julia semantics apply.

using RegionIR: IR, Op, Value, Slot, Use, Literal, ROOT, walk, kind, operands, results,
                regions, arguments, terminator, entry, completion, signature, transfers,
                incoming, erase!, setoperand!, replace_uses!, replace!,
                settype!, verify, uses, nuses, unpack,
                K_LOOP, K_SCF_FOR, K_SCF_WHILE, K_JL_CALL, K_BLOCK, K_IF

acc_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)
acc_ops(ir, k) = filter(op -> kind(ir, op) == k, acc_ops(ir))
acc_printed(ir) = sprint(show, MIME"text/plain"(), ir)

# Whether `op` calls `Base.f`.
calls(ir, op, f::Symbol) = kind(ir, op) == K_JL_CALL &&
    something(RegionIR.callee(ir, op), nothing) === getfield(Base, f)

# The call of `f` whose operands after the callee include the literal `x`.
function call_with(ir, f::Symbol, x)
    only(op for op in acc_ops(ir, K_JL_CALL)
         if calls(ir, op, f) &&
            any(o -> RegionIR.isliteral(o) && RegionIR.literal(ir, o) === x,
                operands(ir, op)[2:end]))
end
arg_of(ir, op, i) = RegionIR.value(operands(ir, op)[i + 1])

# Every transfer into a target of `ts` carries as many values as the target has slots.
rows_fit(ir, ts) = all(tr -> !(tr.target in ts) || length(tr.inputs) == length(signature(ir, tr.target)),
                       transfers(ir)) &&
                   all(t -> all(inc -> length(inc.inputs) == length(signature(ir, t)), incoming(ir, t)), ts)

# `ir`, edited, still computes `f` on `inputs` (exported to Julia IR, loops expanded).
function runs_as(f, ir, inputs)
    any(op -> kind(ir, op) in (K_SCF_FOR, K_SCF_WHILE), acc_ops(ir)) && RegionIR.expand_loops!(ir)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    return all(args -> execute(back, args...) == f(args...), inputs)
end

acc_for(n::Int) = (s = 0; d = 0; for i in 1:n; s += i; d += 3; end; s)
acc_while(n::Int) = (i = 1; s = 0; d = 0; while i * i < n; s += i; d += 3; i += 1; end; s)
acc_cycle(n::Int, c::Bool) = (s = 0; d = 0; for i in 1:n; s += i; d = (c ? d * 2 : d + 1); end; s)

# cuTile's scalar elimination (canonicalize.jl): the scalars of a kernel become 0-d
# tiles, around a counted loop. The tile type is a stand-in; the consumer's layer checks
# its own rules and Julia's no longer apply.
module AccTiles
struct Tile{T, S} end
totile(x) = x
addi(a, b) = a + b
end
using .AccTiles: Tile

struct TileLayer end         # the consumer's rules
tile_shape(@nospecialize(T)) = T isa DataType && T <: Tile ? T.parameters[2] : nothing
function RegionIR.layer_problems(::TileLayer, ir::IR)
    out = Pair{Op, String}[]
    for op in acc_ops(ir)
        if kind(ir, op) == K_SCF_FOR
            iv = first(arguments(ir, only(regions(ir, op))))
            Ts = Any[RegionIR.type(ir, iv); [RegionIR.isvalue(o) ? RegionIR.type(ir, RegionIR.value(o)) : nothing
                                            for o in operands(ir, op)[1:3]]]
            all(T -> T == Tile{Int32, Tuple{}}, Ts) ||
                push!(out, op => "a counted loop of $(Ts): not 0-d Int32 tiles")
        elseif kind(ir, op) == K_JL_CALL && RegionIR.callee(ir, op) == Some(AccTiles.addi)
            shapes = [tile_shape(RegionIR.type(ir, RegionIR.value(o))) for o in operands(ir, op)[2:end]]
            allequal(shapes) && shapes[1] !== nothing ||
                push!(out, op => "tile shapes $shapes do not agree")
        elseif kind(ir, op) == K_IF
            c = unpack(ir, operands(ir, op)[1])
            c isa Literal && c.value isa Bool ||
                c isa Value && RegionIR.type(ir, c) <: Union{Bool, Tile{Bool}} ||
                push!(out, op => "a branch on $c, not a Bool or a Bool tile")
        end
    end
    return out
end

acc_kernel(n::Int32) = (s = Int32(0); for i in Int32(1):n; s += i; end; s)
acc_branch(x::Int32, c::Bool) = c ? x : x + Int32(1)

@testset "acceptance" begin

@testset "a dead carry of a core.loop" begin
    ir, _ = only(RegionIR.code_structured(acc_for, (Int,); profile = :exits))
    lp = only(acc_ops(ir, K_LOOP))
    body = only(regions(ir, lp))
    add3 = call_with(ir, :add_int, 3)
    d = arg_of(ir, add3, 1)
    k = findfirst(==(d), arguments(ir, body))
    n = length(arguments(ir, body))
    # neither part of the cycle can go first
    @test_throws ArgumentError erase!(ir, RegionIR.Op[]; slots = [Slot(entry(body), k)])
    @test_throws ArgumentError erase!(ir, add3)
    erase!(ir, [add3]; slots = [Slot(entry(body), k)])
    @test length(arguments(ir, body)) == n - 1 && !RegionIR.isalive(ir, d)
    @test length(operands(ir, lp)) == n - 1 && rows_fit(ir, [entry(body)])
    @test isempty(verify(ir; profile = :exits, throw = false))
    @test runs_as(acc_for, ir, [(-1,), (0,), (1,), (5,)])
end

@testset "a dead carry of an scf.for" begin
    ir, _ = only(RegionIR.code_structured(acc_for, (Int,); profile = :single_exit))
    fo = only(acc_ops(ir, K_SCF_FOR))
    body = only(regions(ir, fo))
    add3 = call_with(ir, :add_int, 3)
    d = arg_of(ir, add3, 1)
    k = findfirst(==(d), arguments(ir, body))          # the induction variable is first
    res = results(ir, fo)[k-1]
    nres = length(results(ir, fo))
    @test nuses(ir, res) == 0
    # the body argument and the result are one carry: both slots go together
    erase!(ir, [add3]; slots = [Slot(entry(body), k), Slot(completion(fo), k - 1)])
    @test length(results(ir, fo)) == nres - 1 && length(arguments(ir, body)) == nres
    @test !RegionIR.isalive(ir, d) && !RegionIR.isalive(ir, res)
    @test length(operands(ir, fo)) == 3 + nres - 1
    @test length(operands(ir, terminator(ir, body))) == nres - 1
    @test rows_fit(ir, [entry(body), completion(fo)])
    @test isempty(verify(ir; profile = :single_exit, throw = false))
    @test runs_as(acc_for, ir, [(-1,), (0,), (1,), (5,)])
end

@testset "a dead carry of an scf.while" begin
    ir, _ = only(RegionIR.code_structured(acc_while, (Int,); profile = :single_exit))
    wh = only(acc_ops(ir, K_SCF_WHILE))
    bef, aft = regions(ir, wh)
    add3 = call_with(ir, :add_int, 3)
    d_after = arg_of(ir, add3, 1)
    j = findfirst(==(d_after), arguments(ir, aft))
    cond = terminator(ir, bef)
    d_before = RegionIR.value(operands(ir, cond)[1 + j])
    i = findfirst(==(d_before), arguments(ir, bef))
    @test nuses(ir, results(ir, wh)[j]) == 0
    slots = [Slot(entry(bef), i), Slot(entry(aft), j), Slot(completion(wh), j)]
    erase!(ir, [add3]; slots)
    @test !any(v -> RegionIR.isalive(ir, v), (d_after, d_before))
    @test rows_fit(ir, [entry(bef), entry(aft), completion(wh)])
    @test isempty(verify(ir; profile = :single_exit, throw = false))
    @test runs_as(acc_while, ir, [(0,), (1,), (2,), (30,)])
end

@testset "a dead cycle through a block" begin
    ir, _ = only(RegionIR.code_structured(acc_cycle, (Int, Bool); profile = :exits))
    lp = only(acc_ops(ir, K_LOOP))
    body = only(regions(ir, lp))
    mul = call_with(ir, :mul_int, 2)
    add1 = only(op for op in acc_ops(ir, K_JL_CALL)
                if calls(ir, op, :add_int) &&
                   unpack(ir, operands(ir, op)[3]) == Literal(1) &&
                   arg_of(ir, op, 1) == arg_of(ir, mul, 1))
    d = arg_of(ir, mul, 1)
    k = findfirst(==(d), arguments(ir, body))
    # the `block` that joins the two arms' values of `d`
    blk = RegionIR.owner(ir, RegionIR.parent(ir, add1))
    @test kind(ir, blk) == K_BLOCK
    erase!(ir, [mul, add1]; slots = [Slot(entry(body), k), Slot(completion(blk), 1)])
    @test isempty(results(ir, blk)) && !RegionIR.isalive(ir, d)
    @test rows_fit(ir, [entry(body), completion(blk)])
    @test isempty(verify(ir; profile = :exits, throw = false))
    @test runs_as(acc_cycle, ir, [(n, c) for n in (0, 1, 4) for c in (true, false)])
end

@testset "dead carries by DCE" begin
    for (f, tt, inputs) in ((acc_for, (Int,), [(0,), (1,), (5,)]),
                            (acc_while, (Int,), [(0,), (2,), (30,)]),
                            (acc_cycle, (Int, Bool), [(n, c) for n in (0, 4) for c in (true, false)]))
        for profile in (:exits, :single_exit)
            ir, _ = only(RegionIR.code_structured(f, tt; profile))
            nargs = sum(op -> sum(r -> length(arguments(ir, r)), regions(ir, op); init = 0), acc_ops(ir))
            st = RegionIR.dce!(ir)
            @test st.slots > 0
            @test sum(op -> sum(r -> length(arguments(ir, r)), regions(ir, op); init = 0), acc_ops(ir)) < nargs
            @test isempty(verify(ir; profile, throw = false))
            # nothing that adds 3 is left
            @test !any(op -> kind(ir, op) == K_JL_CALL &&
                             any(o -> RegionIR.isliteral(o) && RegionIR.literal(ir, o) === 3,
                                 operands(ir, op)), acc_ops(ir))
            @test runs_as(f, ir, inputs)
        end
    end
end

@testset "edits with and without the use index" begin
    # one sequence of edits, some refused, on a fresh IR with and without the index
    function sequence(indexed)
        ir, _ = only(RegionIR.code_structured(acc_cycle, (Int, Bool); profile = :exits))
        indexed && nuses(ir, first(arguments(ir, ROOT)))
        outcomes = Symbol[]
        attempt(f) = push!(outcomes, try f(); :done catch err; err isa ArgumentError || rethrow(); :refused end)
        mul = call_with(ir, :mul_int, 2)
        lp = only(acc_ops(ir, K_LOOP))
        body = only(regions(ir, lp))
        d = arg_of(ir, mul, 1)
        k = findfirst(==(d), arguments(ir, body))
        attempt(() -> erase!(ir, mul))                              # its result is used
        attempt(() -> erase!(ir, RegionIR.Op[]; slots = [Slot(entry(body), k)]))      # the argument is used
        attempt(() -> setoperand!(ir, Use(mul, 3), Literal(4)))
        x = RegionIR.insert!(ir, RegionIR.before(mul), K_JL_CALL, GlobalRef(Base, :add_int),
                             d, Literal(7); types = (Int,))
        attempt(() -> replace_uses!(ir, only(results(ir, mul)) => only(results(ir, x))))
        attempt(() -> erase!(ir, mul))                              # now unused
        attempt(() -> erase!(ir, x))                                # used by the break
        attempt(() -> RegionIR.move!(ir, x, RegionIR.at_start(body)))
        attempt(() -> settype!(ir, only(results(ir, x)), Integer))
        return ir, outcomes
    end
    a, oa = sequence(false)
    b, ob = sequence(true)
    @test oa == ob == [:refused, :refused, :done, :done, :done, :refused, :done, :done]
    @test acc_printed(a) == acc_printed(b)
    @test b.useindex !== nothing && isempty(RegionIR.check_useindex(b))
end

# A phi whose inference result is narrower than its one input stays a block argument (a
# `block` yielding the input defines it); one that claims no more is replaced by it.
@testset "a narrower block argument is kept" begin
    for (phitype, kept) in ((Core.Const(1), true), (Int, false))
        code = build_ir([
            (stmts = [(Expr(:call, GlobalRef(Base, :identity), 1), Int),
                      (GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
            (stmts = [(PhiNode(Int32[1], Any[SSAValue(1)]), phitype),
                      (ReturnNode(SSAValue(3)), Any)], succs = Int[]),
            (stmts = [(ReturnNode(0), Any)], succs = Int[]),
        ], Any[Tuple{}, Bool])
        entry_preds!(code)
        CC.verify_ir(code)
        for profile in (:exits, :single_exit)
            ir = RegionIR.IR(code)
            st = RegionIR.lift!(ir; profile)
            verify(ir; profile)
            @test st.aliased == (kept ? 0 : 1)
            if profile === :exits
                @test st.retained == (kept ? 1 : 0)
            end
            back = CC.IRCode(ir)
            CC.verify_ir(back)
            @test (Core.Const(1) in back.stmts.type) == kept
            @test execute(back, true) == 1 && execute(back, false) == 0
        end
    end
end

@testset "scalars to tiles around a counted loop" begin
    ir, _ = only(RegionIR.code_structured(acc_kernel, (Int32,); profile = :single_exit))
    fo = only(acc_ops(ir, K_SCF_FOR))
    body = only(regions(ir, fo))
    T0 = Tile{Int32, Tuple{}}
    # the consumer leaves Julia's semantics and converts in one batch: the IR is valid
    # under neither layer between the edits
    info = RegionIR.julia_info(ir)
    adds = Op[]
    RegionIR.batch!(ir) do
        RegionIR.setlayer!(ir, TileLayer())
        # the bounds and step become tiles made before the loop
        for i in 1:3
            o = operands(ir, fo)[i]
            t = RegionIR.insert!(ir, RegionIR.before(fo), K_JL_CALL,
                                 GlobalRef(AccTiles, :totile), unpack(ir, o); types = (T0,))
            setoperand!(ir, Use(fo, i), only(results(ir, t)))
        end
        # every scalar in the loop: its arguments, results and the additions
        foreach(v -> settype!(ir, v, T0), arguments(ir, body))
        foreach(v -> settype!(ir, v, T0), results(ir, fo))
        for op in collect(RegionIR.ops(ir, body))
            kind(ir, op) == K_JL_CALL || continue
            a, b = (unpack(ir, o) for o in operands(ir, op)[2:end])
            push!(adds, replace!(ir, op, K_JL_CALL, Literal(AccTiles.addi), a, b;
                                 types = (T0,)))
        end
        # the initial carry, a literal, becomes a tile too
        init = RegionIR.insert!(ir, RegionIR.before(fo), K_JL_CALL,
                                GlobalRef(AccTiles, :totile), unpack(ir, operands(ir, fo)[4]);
                                types = (T0,))
        setoperand!(ir, Use(fo, 4), only(results(ir, init)))
    end
    @test isempty(verify(ir; profile = :single_exit, throw = false))
    # the Julia layer's data stays, its facts maintained, and its queries answer
    @test RegionIR.julia_info(ir) === info
    @test all(op -> RegionIR.callee(ir, op) == Some(AccTiles.addi), adds)
    @test all(v -> RegionIR.lattice(ir, v) === T0, arguments(ir, body))
    # a wrong shape is the consumer's to find
    s = arguments(ir, body)[2]
    @test any(contains("tile shapes"),
              problems_after(() -> settype!(ir, s, Tile{Int32, Tuple{16}}), ir))
    settype!(ir, s, T0)
    @test isempty(verify(ir; throw = false))
    # the IR has left Julia's semantics: no export, no loop expansion
    before = acc_printed(ir)
    @test_throws ArgumentError CC.IRCode(ir)
    @test_throws ArgumentError RegionIR.expand_loops!(ir)
    @test acc_printed(ir) == before
    # the same retyping under Julia's layer does not verify: the loop's counter is not a
    # fixed-width integer there
    ir2, _ = only(RegionIR.code_structured(acc_kernel, (Int32,); profile = :single_exit))
    fo2 = only(acc_ops(ir2, K_SCF_FOR))
    @test any(contains("not a fixed-width integer"), problems_after(ir2) do
        RegionIR.batch!(ir2) do
            foreach(v -> settype!(ir2, v, T0), arguments(ir2, only(regions(ir2, fo2))))
        end
    end)
end

@testset "a branch on a tile" begin
    ir, _ = only(RegionIR.code_structured(acc_branch, (Int32, Bool); profile = :single_exit))
    iff = only(acc_ops(ir, K_IF))
    c = arguments(ir, ROOT)[3]
    T0 = Tile{Bool, Tuple{}}
    # under Julia's rules a branch condition is a `Bool`
    @test any(contains("not a Bool"), problems_after(() -> settype!(ir, c, T0), ir))
    # converted, the consumer's rule for conditions applies in their place
    RegionIR.batch!(ir) do
        RegionIR.setlayer!(ir, TileLayer())
        settype!(ir, c, T0)
    end
    @test isempty(verify(ir; throw = false))
    @test any(contains("not a Bool or a Bool tile"),
              problems_after(() -> settype!(ir, c, Tile{Int32, Tuple{}}), ir))
    settype!(ir, c, Tile{Bool, Tuple{16}})
    @test isempty(verify(ir; throw = false))
end

end
