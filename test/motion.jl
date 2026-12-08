# CSE and LICM (src/passes/cse.jl, licm.jl) over kinds that describe their effects.

using RegionIR: cse!, licm!, speculatable, interferes, Builder, value!, add!, if!, loop!,
                yield!, continue!, break!, return!, unreachable!, ROOT, results, operands,
                regions, register_kind!, Literal, isalive, verify

const MT_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
# a pure computation
const MT_F = register_kind!(:mt, :f; operands = [Symbol("x...")], results = 1,
                            summary = MT_PURE)
# a computation with an effect, whose result is still the same each time (a logged sum;
# the log is ordered by its operands)
const MT_LOGGED = register_kind!(:mt, :logged; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = true, memory = :ordered))
# a fresh object each time: removable, not repeatable
const MT_NEW = register_kind!(:mt, :new; results = 1,
    summary = (; removable = true, speculatable = true, repeatable = false, memory = :none))
# memory: plain reads and writes, and ones ordered by their operands (tokens)
const MT_LOAD = register_kind!(:mt, :load; operands = [Symbol("x...")], results = 1,
    summary = (; removable = true, speculatable = true, repeatable = true, memory = :read))
const MT_OLOAD = register_kind!(:mt, :oload; operands = [Symbol("x...")], results = 1,
    summary = (; removable = true, speculatable = true, repeatable = true, memory = :ordered))
const MT_STORE = register_kind!(:mt, :store; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :write))
const MT_OSTORE = register_kind!(:mt, :ostore; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :ordered))
# an ordered writer of another dialect, which `mt`'s tokens do not order
const MT2_OSTORE = register_kind!(:mt2, :ostore; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :ordered))

mt_global::Int = 1                     # a binding that may change
# a pure computation with an attribute
const MT_ATTR = register_kind!(:mt, :attr; operands = [Symbol("x...")], results = 1,
                               attributes = [:a => Any], summary = MT_PURE)
mt_count(ir, k) = count(op -> RegionIR.kind(ir, op) == k,
                        (out = RegionIR.Op[]; RegionIR.walk(op -> push!(out, op), ir); out))

function mt_ir(f, argtypes = Any[Int])
    ir = RegionIR.IR(argtypes)
    RegionIR.batch!(() -> f(ir, Builder(ir), RegionIR.arguments(ir, ROOT)), ir)
    return ir
end

@testset "cse" begin
    local outer, inner, a1, a2
    ir = mt_ir() do ir, b, (x,)
        outer = value!(b, MT_F, x, Literal(1); type = Int)
        if!(b, Literal(true); types = (Int,)) do t, e, _
            inner = value!(t, MT_F, x, Literal(1); type = Int)     # visible from outside
            a1 = value!(t, MT_F, x, Literal(2); type = Int)
            yield!(t, value!(t, MT_F, inner, a1; type = Int))
            a2 = value!(e, MT_F, x, Literal(2); type = Int)        # the other arm's own
            yield!(e, a2)
        end
        after = value!(b, MT_F, x, Literal(2); type = Int)          # not the arms'
        value!(b, MT_F, x, Literal(1); type = Float64)              # another result type
        logged = [value!(b, MT_LOGGED, x; type = Int) for _ in 1:2]
        fresh = [value!(b, MT_NEW; type = Int) for _ in 1:2]
        loads = [value!(b, MT_LOAD, x; type = Int) for _ in 1:2]
        global_ops = [value!(b, MT_F, GlobalRef(@__MODULE__, :mt_global); type = Int)
                      for _ in 1:2]
        return!(b, value!(b, MT_F, outer, after, logged..., fresh..., loads...,
                          global_ops...; type = Int))
    end
    # only the inner copy of `f(x, 1)` goes: the arms do not share, nor what follows the
    # `if`, nor effects, fresh objects, reads, or another result type
    @test cse!(ir) == 1
    @test !isalive(ir, inner) && isalive(ir, a1) && isalive(ir, a2)
    @test mt_count(ir, MT_LOGGED) == 2 && mt_count(ir, MT_NEW) == 2
    @test mt_count(ir, MT_LOAD) == 2
    @test isempty(verify(ir; throw = false))
    # attributes compare by identity: `1` is not `1.0`; a duplicate a token names stays
    local named
    ir = mt_ir() do ir, b, (x,)
        ys = [value!(b, MT_ATTR, x; type = Int, attributes = (; a)) for a in (1, 1.0, 1)]
        named = value!(b, MT_F, x; type = Int)
        twin = value!(b, MT_F, x; type = Int)
        add!(b, RegionIR.K_TEST_REF, RegionIR.Token(RegionIR.def(ir, twin).op))
        return!(b, value!(b, MT_F, ys..., named, twin; type = Int))
    end
    @test cse!(ir) == 1
    @test mt_count(ir, MT_ATTR) == 2 && mt_count(ir, MT_F) == 3
end

@testset "licm" begin
    # a loop whose body computes invariants, reads and writes; with ordered kinds, the
    # load and the store take the same token and no chain of tokens orders them, which
    # by the `mt` dialect's threading says they touch disjoint memory
    function loop_ir(store_kind)
        local lp
        ir = mt_ir(Any[Int, Int]) do ir, b, (x, tok)
            lp = loop!(b, Literal(0); types = (Int,)) do body, (i,), lp
                inv = value!(body, MT_F, x, Literal(1); type = Int)
                inv2 = value!(body, MT_F, inv, Literal(2); type = Int)   # moves after `inv`
                var = value!(body, MT_F, i, inv2; type = Int)            # uses the counter
                fresh = value!(body, MT_NEW; type = Int)
                logged = value!(body, MT_LOGGED, x; type = Int)
                load = value!(body, store_kind == MT_STORE ? MT_LOAD : MT_OLOAD, x, tok;
                              type = Int)
                st = value!(body, store_kind, var, tok; type = Int)
                c = value!(body, MT_F, var, load, fresh, logged, st; type = Bool)
                if!(body, c) do t, e, _
                    continue!(t, lp, var)
                    break!(e, lp, var)
                end
                unreachable!(body)
            end
            return!(b, only(results(ir, lp)))
        end
        return ir, lp
    end
    for (store, loads_move) in ((MT_STORE, false), (MT_OSTORE, true), (MT2_OSTORE, false))
        ir, lp = loop_ir(store)
        load_kind = store == MT_STORE ? MT_LOAD : MT_OLOAD
        @test interferes(ir, only(op for op in RegionIR.ops(ir, only(regions(ir, lp)))
                                  if RegionIR.kind(ir, op) == load_kind), lp) == !loads_move
        @test licm!(ir) == 2 + loads_move
        outside = [RegionIR.kind(ir, op) for op in RegionIR.ops(ir, ROOT)]
        @test count(==(MT_F), outside) == 2
        @test (load_kind in outside) == loads_move
        @test !(MT_NEW in outside) && !(MT_LOGGED in outside) && !(store in outside)
        @test isempty(verify(ir; throw = false))
        @test licm!(ir) == 0
    end
    # a read ordered after a store in the loop is not invariant
    ir = mt_ir(Any[Int, Int]) do ir, b, (x, tok)
        lp = loop!(b, Literal(0); types = (Int,)) do body, (i,), lp
            st = value!(body, MT_OSTORE, i, tok; type = Int)
            load = value!(body, MT_OLOAD, x, st; type = Int)
            c = value!(body, MT_F, load, i; type = Bool)
            if!(body, c) do t, e, _
                continue!(t, lp, load)
                break!(e, lp, load)
            end
            unreachable!(body)
        end
        return!(b, only(results(ir, lp)))
    end
    @test licm!(ir) == 0
    # a loop whose own summary claims nothing (it may write on entry or between
    # iterations) keeps a read in its body; the same body in `scf.for` lets it move
    mt_for = register_kind!(:mt, :for; operands = [:lower, :upper, :step, Symbol("init...")],
                            results = -1, regions = 1, owner = RegionIR.SCF_FOR_OWNER)
    for (k, moves) in ((mt_for, false), (RegionIR.K_SCF_FOR, true))
        ir = mt_ir() do ir, b, (x,)
            fo = add!(b, k, Literal(1), Literal(3), Literal(1), Literal(0); types = (Int,),
                      regions = 1, region_args = ((Int, Int),),
                      attributes = k == mt_for ? (;) : (; inclusive = true))
            body = only(regions(ir, fo))
            bb = Builder(ir, body)
            yield!(bb, value!(bb, MT_LOAD, x; type = Int))
            return!(b, only(results(ir, fo)))
        end
        @test licm!(ir) == moves
        @test isempty(verify(ir; throw = false))
    end
    @test !speculatable(mt_ir() do ir, b, (x,)
        return!(b, value!(b, MT_STORE, x; type = Int))
    end, RegionIR.Op(2))
    # a total Julia call is speculatable, unless its callee or an argument is evaluated
    # where it runs
    for (f, arg, yes) in ((Literal(===), Literal(1), true),
                          (Literal(===), Literal(Expr(:static_parameter, 1)), false),
                          (Literal(===), GlobalRef(@__MODULE__, :mt_global), false),
                          (GlobalRef(Core, :(===)), Literal(1), false))
        local call
        ir = mt_ir() do ir, b, (x,)
            v = value!(b, RegionIR.K_JL_CALL, f, x, arg; type = Bool)
            call = RegionIR.def(ir, v).op
            return!(b, v)
        end
        ir.ext = fresh_info(Any[Tuple{}])
        @test speculatable(ir, call) == yes
    end
end
