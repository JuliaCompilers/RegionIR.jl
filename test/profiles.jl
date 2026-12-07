# The `:single_exit` profile as a table of terminators and where they may go (PLAN §3.8),
# each boundary with a fixture that passes and one that does not, checked against
# IRStructurizer 0.8's `validate_terminators` where its IR can express the shape. That
# validator does not check every rule; where it accepts what the profile refuses, the
# row records the gap.

using RegionIR: IR, ROOT, Builder, Literal, arguments, regions, results, verify, add!,
                if!, loop!, block!, cfg!, try!, yield!, break!, continue!, return!,
                unreachable!, K_IF, K_LOOP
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
ltry(body, handler) = Old.TryOp(body, handler)
lyield() = lblock(Old.YieldOp())
# a try with an empty handler around `f(body, t)`, which fills the body
tried(f, b) = try!(b) do body, h, t; f(body, t); yield!(h); end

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
    # trys
    ("yield from a try's body and handler",
     (b, c, ir) -> (tried((body, t) -> yield!(body), b); return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), ltry(lyield(), lyield())), true),
    ("break to a try from its body, through an if arm",
     (b, c, ir) -> (tried(b) do body, t
                        if!(body, c) do th, el, _; break!(th, t); yield!(el); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), ltry(lblock(Old.YieldOp(), lif(lblock(Old.LeaveOp()), lyield())),
                                           lyield())), true),
    ("break to a try from the handler of a try inside it",
     (b, c, ir) -> (tried(b) do body, outer
                        try!(body) do ib, ih, _; yield!(ib); break!(ih, outer); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), ltry(lblock(Old.YieldOp(), ltry(lyield(), lblock(Old.LeaveOp()))),
                                           lyield())), true),
    ("break to a try from the body of a try inside it",
     (b, c, ir) -> (tried(b) do body, outer
                        try!(body) do ib, ih, _; break!(ib, outer); yield!(ih); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     false, nothing, nothing),
    ("break to a try from its own handler",
     (b, c, ir) -> (try!(b) do body, h, t; yield!(body); break!(h, t); end; return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), ltry(lyield(), lblock(Old.LeaveOp()))), false),
    ("break to a try across a loop",
     (b, c, ir) -> (tried(b) do body, t
                        loop!(body) do lb, _, _; break!(lb, t); end
                        unreachable!(body)
                    end; return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), ltry(lblock(nothing, lloop(lblock(Old.LeaveOp()))), lyield())),
     false),
    ("break to a loop out of a try's body",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        tried((body, t) -> break!(body, lp), lb)
                        continue!(lb, lp)
                    end; return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), lloop(lblock(Old.ContinueOp(), ltry(lblock(Old.BreakOp()), lyield())))),
     false),
    ("continue a loop out of a try's handler",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; yield!(body); continue!(h, lp); end
                        break!(lb, lp)
                    end; return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), lloop(lblock(Old.BreakOp(), ltry(lyield(), lblock(Old.ContinueOp()))))),
     false),
    ("a loop inside a try's body, broken out of",
     (b, c, ir) -> (tried(b) do body, t
                        loop!(body) do lb, _, lp; break!(lb, lp); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), ltry(lblock(Old.YieldOp(), lloop(lblock(Old.BreakOp()))), lyield())),
     true),
    ("return in a try's body",
     (b, c, ir) -> (tried((body, t) -> return!(body, Literal(1)), b); return!(b, Literal(0))),
     false, lblock(Core.ReturnNode(0), ltry(lblock(Core.ReturnNode(1)), lyield())), false),
    ("return in a try's handler outside any loop",
     (b, c, ir) -> (try!(b) do body, h, _; yield!(body); return!(h, Literal(1)); end;
                    return!(b, Literal(0))),
     true, lblock(Core.ReturnNode(0), ltry(lyield(), lblock(Core.ReturnNode(1)))), true),
    ("return in a try's handler inside a loop",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; yield!(body); return!(h, Literal(1)); end
                        continue!(lb, lp)
                    end; unreachable!(b)),
     false, lblock(nothing, lloop(lblock(Old.ContinueOp(), ltry(lyield(), lblock(Core.ReturnNode(1)))))),
     true),
    ("unreachable in a try's body inside a loop",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; unreachable!(body); yield!(h); end
                        continue!(lb, lp)
                    end; unreachable!(b)),
     true, lblock(nothing, lloop(lblock(Old.ContinueOp(), ltry(lblock(Core.ReturnNode()), lyield())))),
     true),
    ("unreachable after a try that never completes, in a loop",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; unreachable!(body); unreachable!(h); end
                        unreachable!(lb)
                    end; unreachable!(b)),
     true, lblock(nothing, lloop(lblock(Core.ReturnNode(), ltry(lblock(Core.ReturnNode()),
                                                                  lblock(Core.ReturnNode()))))),
     true),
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
                              "return in an if arm inside a loop", "unreachable in a loop's body",
                              "return in a try's handler inside a loop"])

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
