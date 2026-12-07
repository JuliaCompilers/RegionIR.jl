# The `:single_exit` profile as a table of terminators and where they may go (PLAN §3.8),
# each boundary with a fixture that passes and one that does not, checked against
# IRStructurizer 0.8's `validate_terminators` where its IR can express the shape. That
# validator does not check every rule; where it accepts what the profile refuses, the
# row records the gap. The rows for `try` come with structured exceptions (task 6).

using RegionIR: IR, ROOT, Builder, Literal, arguments, regions, results, verify, add!,
                if!, loop!, block!, cfg!, yield!, break!, continue!, return!, unreachable!,
                K_IF, K_LOOP
import IRStructurizer as Old

# Build `ir` through `f(b, c)` (the root's builder and its `Bool` argument), unchecked:
# some fixtures are wrong on purpose.
function profile_fixture(f)
    ir = IR([Bool])
    c = only(arguments(ir, ROOT))
    RegionIR.CHECK_EDITS[] = false
    try
        f(Builder(ir), c, ir)
    finally
        RegionIR.CHECK_EDITS[] = true
    end
    return ir
end

single_exit_ok(ir; islands = :forbid) =
    isempty(verify(ir; profile = :single_exit, islands, throw = false))

# IRStructurizer 0.8's verdict on a structured body.
function legacy_ok(blk::Old.Block)
    try
        Old.validate_terminators(blk)
        return true
    catch
        return false
    end
end

lblock(term, stmts...) = (b = Old.Block(); for (i, s) in enumerate(stmts); push!(b, 100 + i, s, Any); end;
                          b.terminator = term; b)
lif(t, e) = Old.IfOp(Core.Argument(2), t, e)
lloop(body) = Old.LoopOp(body, Old.IRValue[])

# (description, the fixture, whether the profile accepts it, the legacy shape or
# `nothing` if 0.8 cannot express it, 0.8's verdict)
const PROFILE_TABLE = Any[
    ("yield from the arms of an if",
     (b, c, ir) -> (if!(b, c) do t, e, _; yield!(t); yield!(e); end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), lif(lblock(Old.YieldOp()), lblock(Old.YieldOp()))), true),
    ("an arm without a terminator",
     (b, c, ir) -> (op = add!(b, K_IF, c; regions = 2); yield!(Builder(ir, regions(ir, op)[1]));
                    return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), lif(lblock(Old.YieldOp()), lblock(nothing))), false),
    ("continue and break from a loop's body",
     (b, c, ir) -> (loop!(b) do body, _, lp; break!(body, lp); end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), lloop(lblock(Old.BreakOp()))), true),
    ("continue and break through if arms",
     (b, c, ir) -> (loop!(b) do body, _, lp
                        if!(body, c) do t, e, _; continue!(t, lp); break!(e, lp); end
                        unreachable!(body)
                    end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), lloop(lblock(nothing, lif(lblock(Old.ContinueOp()), lblock(Old.BreakOp()))))),
     true),
    ("a break with the wrong number of values",
     (b, c, ir) -> (lp = loop!(b; types = (Int,)) do body, _, lp; break!(body, lp); end;
                    return!(b, only(results(ir, lp)))),
     false, lblock(Core.ReturnNode(0), lloop(lblock(Old.BreakOp(Old.IRValue[1])))), false),
    ("continue to an outer loop across an inner one",
     (b, c, ir) -> (loop!(b) do ob, _, outer
                        loop!(ob) do ib, _, _; continue!(ib, outer); end
                        unreachable!(ob)
                    end; return!(b, Literal(0))),
     false, nothing, nothing),
    ("break to an outer loop across an inner one",
     (b, c, ir) -> (loop!(b) do ob, _, outer
                        loop!(ob) do ib, _, _; break!(ib, outer); end
                        unreachable!(ob)
                    end; return!(b, Literal(0))),
     false, nothing, nothing),
    ("break to a block",
     (b, c, ir) -> (block!(b) do body, blk; break!(body, blk); end; return!(b, Literal(0))),
     false, nothing, nothing),
    ("break out of an if outside any loop",
     (b, c, ir) -> (if!(b, c) do t, e, iff; break!(t, iff); yield!(e); end; return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), lif(lblock(Old.BreakOp()), lblock(Old.YieldOp()))), true),
    ("return in the function body",
     (b, c, ir) -> return!(b, Literal(0)),
     true, lblock(Core.ReturnNode(0)), true),
    ("return in an if arm outside any loop",
     (b, c, ir) -> (if!(b, c) do t, e, _; return!(t, Literal(1)); yield!(e); end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), lif(lblock(Core.ReturnNode(1)), lblock(Old.YieldOp()))), true),
    ("return in a loop's body",
     (b, c, ir) -> (loop!(b) do body, _, _; return!(body, Literal(1)); end; unreachable!(b)),
     false, lblock(nothing, lloop(lblock(Core.ReturnNode(1)))), true),
    ("return in an if arm inside a loop",
     (b, c, ir) -> (loop!(b) do body, _, lp
                        if!(body, c) do t, e, _; return!(t, Literal(1)); continue!(e, lp); end
                        unreachable!(body)
                    end; unreachable!(b)),
     false, lblock(nothing, lloop(lblock(nothing, lif(lblock(Core.ReturnNode(1)), lblock(Old.ContinueOp()))))),
     true),
    ("unreachable in a loop's body",
     (b, c, ir) -> (loop!(b) do body, _, lp; unreachable!(body); end; unreachable!(b)),
     false, lblock(nothing, lloop(lblock(Core.ReturnNode()))), true),
    ("unreachable after a loop that never completes, in a loop's body",
     (b, c, ir) -> (loop!(b) do ob, _, _
                        loop!(ob) do ib, _, inner; continue!(ib, inner); end
                        unreachable!(ob)
                    end; unreachable!(b)),
     true, lblock(nothing, lloop(lblock(nothing, lloop(lblock(Old.ContinueOp()))))), true),
]

@testset "single-exit profile" begin
    gaps = String[]
    for (what, build, ok, legacy, legacy_verdict) in PROFILE_TABLE
        ir = profile_fixture(build)
        @test single_exit_ok(ir) == ok
        legacy === nothing && continue
        @test legacy_ok(legacy) == legacy_verdict
        legacy_verdict == ok || push!(gaps, what)
    end
    # IRStructurizer 0.8's validator does not check where a return goes, nor where a
    # break out of an if leads
    @test sort(gaps) == sort(["break out of an if outside any loop", "return in a loop's body",
                              "return in an if arm inside a loop", "unreachable in a loop's body"])

    # an unstructured island only where islands are allowed
    ir = profile_fixture() do b, c, ir
        cfg!(b, [Type[]]) do (b1,), _; return!(b1, Literal(0)); end
        unreachable!(b)
    end
    @test !single_exit_ok(ir)
    @test single_exit_ok(ir; islands = :allow)

@testset "malformed IR is reported, not a crash" begin
    # an `if` arm without a terminator: the profile is not checked on it
    ir = IR([Any, Bool])
    c = arguments(ir, ROOT)[2]
    b = Builder(ir)
    lp = add!(b, K_LOOP; regions = 1, region_args = ((),))
    lb = Builder(ir, only(regions(ir, lp)))
    iff = add!(lb, K_IF, c; regions = 2)
    add!(Builder(ir, regions(ir, iff)[2]), RegionIR.K_BREAK;
         edges = ((RegionIR.completion(lp), Any[]),))
    unreachable!(lb)
    return!(b, Literal(0))
    @test !isempty(verify(ir; profile = :single_exit, throw = false))
end
end
