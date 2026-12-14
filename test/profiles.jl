# Check which terminators and targets the `:single_exit` profile accepts.

using RegionIR: IR, ROOT, Builder, Literal, arguments, regions, results, verify, add!, if!,
                loop!, yield!, break!, continue!, return!, unreachable!, K_IF, K_LOOP

# Pass the root builder, the Boolean argument and the IR to `f`.
# Defer verification because some fixtures are deliberately invalid.
function profile_fixture(f)
    ir = IR([Bool])
    c = only(arguments(ir, ROOT))
    f(Builder(ir), c, ir)
    return ir
end

single_exit_ok(ir) = isempty(verify(ir; profile = :single_exit, throw = false))

# Let `f` fill the protected body and give the handler an empty yield.
tried(f, b) = try!(b) do body, h, t; f(body, t); yield!(h); end

# Each row gives the description, builder and expected verification result.
const PROFILE_TABLE = Any[
    ("yield from the arms of an if",
     (b, c, ir) -> (if!(b, c) do t, e, _; yield!(t); yield!(e); end; return!(b, Literal(0))),
     true),
    ("an arm without a terminator",
     (b, c, ir) -> (op = add!(b, K_IF, c; regions = 2); yield!(Builder(ir, regions(ir, op)[1]));
                    return!(b, Literal(0))),
     false),
    ("continue and break from a loop's body",
     (b, c, ir) -> (loop!(b) do body, _, lp; break!(body, lp); end; return!(b, Literal(0))),
     true),
    ("continue and break through if arms",
     (b, c, ir) -> (loop!(b) do body, _, lp
                        if!(body, c) do t, e, _; continue!(t, lp); break!(e, lp); end
                        unreachable!(body)
                    end; return!(b, Literal(0))),
     true),
    ("a break with the wrong number of values",
     (b, c, ir) -> (lp = loop!(b; types = (Int,)) do body, _, lp; break!(body, lp); end;
                    return!(b, only(results(ir, lp)))),
     false),
    ("continue to an outer loop across an inner one",
     (b, c, ir) -> (loop!(b) do ob, _, outer
                        loop!(ob) do ib, _, _; continue!(ib, outer); end
                        unreachable!(ob)
                    end; return!(b, Literal(0))),
     false),
    ("break to an outer loop across an inner one",
     (b, c, ir) -> (loop!(b) do ob, _, outer
                        loop!(ob) do ib, _, _; break!(ib, outer); end
                        unreachable!(ob)
                    end; return!(b, Literal(0))),
     false),
    ("break to a block",
     (b, c, ir) -> (block!(b) do body, blk; break!(body, blk); end; return!(b, Literal(0))),
     false),
    ("break out of an if outside any loop",
     (b, c, ir) -> (if!(b, c) do t, e, iff; break!(t, iff); yield!(e); end; return!(b, Literal(0))),
     false),
    ("return in the function body",
     (b, c, ir) -> return!(b, Literal(0)),
     true),
    ("return in an if arm outside any loop",
     (b, c, ir) -> (if!(b, c) do t, e, _; return!(t, Literal(1)); yield!(e); end; return!(b, Literal(0))),
     true),
    ("return in a loop's body",
     (b, c, ir) -> (loop!(b) do body, _, _; return!(body, Literal(1)); end; unreachable!(b)),
     false),
    ("return in an if arm inside a loop",
     (b, c, ir) -> (loop!(b) do body, _, lp
                        if!(body, c) do t, e, _; return!(t, Literal(1)); continue!(e, lp); end
                        unreachable!(body)
                    end; unreachable!(b)),
     false),
    ("unreachable in a loop's body",
     (b, c, ir) -> (loop!(b) do body, _, lp; unreachable!(body); end; unreachable!(b)),
     false),
    ("unreachable after a loop that never completes, in a loop's body",
     (b, c, ir) -> (loop!(b) do ob, _, _
                        loop!(ob) do ib, _, inner; continue!(ib, inner); end
                        unreachable!(ob)
                    end; unreachable!(b)),
     true),
    # Protected bodies and handlers
    ("yield from a try's body and handler",
     (b, c, ir) -> (tried((body, t) -> yield!(body), b); return!(b, Literal(0))),
     true),
    ("break to a try from its body, through an if arm",
     (b, c, ir) -> (tried(b) do body, t
                        if!(body, c) do th, el, _; break!(th, t); yield!(el); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     true),
    ("break to a try from the handler of a try inside it",
     (b, c, ir) -> (tried(b) do body, outer
                        try!(body) do ib, ih, _; yield!(ib); break!(ih, outer); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     true),
    ("break to a try from the body of a try inside it",
     (b, c, ir) -> (tried(b) do body, outer
                        try!(body) do ib, ih, _; break!(ib, outer); yield!(ih); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     false),
    ("break to a try from its own handler",
     (b, c, ir) -> (try!(b) do body, h, t; yield!(body); break!(h, t); end; return!(b, Literal(0))),
     false),
    ("break to a try across a loop",
     (b, c, ir) -> (tried(b) do body, t
                        loop!(body) do lb, _, _; break!(lb, t); end
                        unreachable!(body)
                    end; return!(b, Literal(0))),
     false),
    ("break to a loop out of a try's body",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        tried((body, t) -> break!(body, lp), lb)
                        continue!(lb, lp)
                    end; return!(b, Literal(0))),
     false),
    ("continue a loop out of a try's handler",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; yield!(body); continue!(h, lp); end
                        break!(lb, lp)
                    end; return!(b, Literal(0))),
     false),
    ("a loop inside a try's body, broken out of",
     (b, c, ir) -> (tried(b) do body, t
                        loop!(body) do lb, _, lp; break!(lb, lp); end
                        yield!(body)
                    end; return!(b, Literal(0))),
     true),
    ("return in a try's body",
     (b, c, ir) -> (tried((body, t) -> return!(body, Literal(1)), b); return!(b, Literal(0))),
     false),
    ("return in a try's handler outside any loop",
     (b, c, ir) -> (try!(b) do body, h, _; yield!(body); return!(h, Literal(1)); end;
                    return!(b, Literal(0))),
     true),
    ("return in a try's handler inside a loop",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; yield!(body); return!(h, Literal(1)); end
                        continue!(lb, lp)
                    end; unreachable!(b)),
     false),
    ("unreachable in a try's body inside a loop",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; unreachable!(body); yield!(h); end
                        continue!(lb, lp)
                    end; unreachable!(b)),
     true),
    ("unreachable after a try that never completes, in a loop",
     (b, c, ir) -> (loop!(b) do lb, _, lp
                        try!(lb) do body, h, _; unreachable!(body); unreachable!(h); end
                        unreachable!(lb)
                    end; unreachable!(b)),
     true),
]

@testset "single-exit profile" begin
    for (_, build, ok) in PROFILE_TABLE
        @test single_exit_ok(profile_fixture(build)) == ok
    end

    # Even a single-block CFG violates the profile.
    ir = profile_fixture() do b, c, ir
        cfg!(b, [Type[]]) do (b1,), _; return!(b1, Literal(0)); end
        unreachable!(b)
    end
    @test !single_exit_ok(ir)

@testset "malformed IR is reported, not a crash" begin
    # A missing arm terminator must fail structural verification before profile checks.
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
