# Editing: the primitives, the use index, listeners, atomic signature edits.

using Random
using RegionIR: IR, Op, Value, Region, Use, Edge, Slot, Literal, Absent, Token, Builder,
                add!, value!, if!, loop!, block!, cfg!, yield!, br!, condbr!, continue!,
                break!, return!, unreachable!, verify, ROOT, arguments, operands,
                all_operands, results, regions, kind, ops, terminator, def, ResultOf, type,
                unpack, edges, target, entry, completion, signature, binding, incoming,
                before, after, at_start, at_end_of_body, uses, users, nuses, has_useindex,
                drop_useindex!, setoperand!, replace_uses!, replace!, replace_terminator!,
                erase!, move!, redirect!, add_input!, remove_input!, settype!,
                setattributes!, listen!, unlisten!, EditEvent, walk, isalive,
                K_IF, K_LOOP, K_CFG, K_BR, K_CONDBR, K_YIELD, K_TEST_ADD, K_TEST_MUL,
                K_TEST_LT, K_TEST_EFFECT, K_TEST_OPAQUE, K_TEST_PAIR, K_TEST_SCALE,
                K_TEST_REF

index_ok(ir) = isempty(RegionIR.check_useindex(ir))
well_formed(ir) = isempty(verify(ir; throw = false)) && index_ok(ir)
printed(ir) = sprint(show, MIME"text/plain"(), ir)

# Whether `f()` is refused with an ArgumentError, leaving `ir` exactly as it was.
function refused(f, ir)
    before = printed(ir)
    try
        f()
        return false
    catch err
        err isa ArgumentError || rethrow()
    end
    return printed(ir) == before && well_formed(ir)
end

# Foreign owners for the edits the core cannot make without them.
# `one`: a block with exactly one result.
const EXT_ONE = RegionIR.register_kind!(:ext, :one; results = 1, regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)]))
# `grow`: a block entered with its operands, which can take more but not fewer.
const EXT_GROW = RegionIR.register_kind!(:ext, :grow; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# `twin %init...`: enters both regions with all its operands; can grow, which it does
# for both at once.
const EXT_TWIN = RegionIR.register_kind!(:ext, :twin; operands = [Symbol("init...")],
    regions = 2,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(r) for r in regions(ir, op)],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# `choose %arm, %x`: enters the region `%arm` (a literal) names; only the first takes `%x`.
const EXT_CHOOSE = RegionIR.register_kind!(:ext, :choose; operands = [:arm, :x], regions = 2,
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[unpack(ir, operands(ir, op)[1]).value])],
        entry_operands = (ir, op, t) -> [2],
        region_successors = (ir, op, r) -> [completion(op)]))
# `reloop %again`: a block that its body may re-enter while `%again` (a literal) is true.
const EXT_RELOOP = RegionIR.register_kind!(:ext, :reloop; operands = [:again], regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 reentry = (ir, op) -> unpack(ir, operands(ir, op)[1]).value ?
                                                       [only(regions(ir, op))] : Region[]))
# `forget %init...`: like `grow`, but its shrink hook keeps forwarding the removed
# argument to itself, which is wrong.
const EXT_FORGET = RegionIR.register_kind!(:ext, :forget; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o),
                                 shrink_entry = (ir, op, t, k) ->
                                     [RegionIR.Operand(arguments(ir, Region(t.id))[k])]))
# `pick %x`: enters the region its `arm` attribute names; only the first takes `%x`.
const EXT_PICK = RegionIR.register_kind!(:ext, :pick; operands = [:x], regions = 2,
    attributes = [:arm => Int],
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[RegionIR.attributes(ir, op).arm])],
        entry_operands = (ir, op, t) -> [1],
        region_successors = (ir, op, r) -> [completion(op)]))

# `needs_value %x`: its check asks for a value, not a literal.
const EXT_NEEDS_VALUE = RegionIR.register_kind!(:ext, :needs_value; operands = [:x],
    check = (ir, op) -> RegionIR.isvalue(operands(ir, op)[1]) ? String[] : ["needs a value"])

# x -> y = x + 1; z = if c (y * y) else (x); loop i from z: if i < 10 continue i + y else break i
function sample()
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    y = value!(b, K_TEST_ADD, x, Literal(1); type = Int)
    ifop = if!(b, c; types = (Int,)) do t, e, _
        yield!(t, value!(t, K_TEST_MUL, y, y; type = Int))
        yield!(e, x)
    end
    z = only(results(ir, ifop))
    lp = loop!(b, z; types = (Int,)) do body, (i,), lp
        lt = value!(body, K_TEST_LT, i, Literal(10); type = Bool)
        if!(body, lt) do t, e, _
            continue!(t, lp, value!(t, K_TEST_ADD, i, y; type = Int))
            break!(e, lp, i)
        end
        unreachable!(body)
    end
    return!(b, only(results(ir, lp)))
    verify(ir)
    return ir, (; x, c, y, ifop, z, lp)
end

all_ops(ir) = (out = Op[]; walk(op -> push!(out, op), ir); out)

# a cfg island: four blocks, a loop back to the second, values carried as block arguments
function sample_cfg()
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[Int], Type[Int, Int], Type[Int], Type[Int]], x;
               types = (Int,)) do (b1, b2, b3, b4), cfg
        r1, r2, r3, r4 = regions(ir, cfg)
        a = only(arguments(ir, r1))
        y = value!(b1, K_TEST_ADD, a, Literal(1); type = Int)
        br!(b1, r2, y, a)
        i, acc = arguments(ir, r2)
        lt = value!(b2, K_TEST_LT, i, Literal(5); type = Bool)
        condbr!(b2, lt, r3 => (value!(b2, K_TEST_ADD, acc, i; type = Int),), r4 => (acc,))
        n = only(arguments(ir, r3))
        br!(b3, r2, value!(b3, K_TEST_ADD, i, Literal(1); type = Int), n)
        yield!(b4, only(arguments(ir, r4)))
    end
    return!(b, only(results(ir, cfg)))
    verify(ir)
    return ir, (; x, c)
end

# Random edits on random IR: after each one the IR verifies and the index matches a scan.
# Returns the kind of edit tried => `:applied`, `:refused` or `:skipped` (nothing to edit).
function random_edit!(rng, ir, roots)
    live = filter(op -> isalive(ir, op), all_ops(ir))
    plain = filter(op -> !RegionIR.isterminator(kind(ir, op)), live)
    vals = Value[v for op in live for v in results(ir, op)]
    for op in live, r in regions(ir, op)
        append!(vals, arguments(ir, r))
    end
    append!(vals, roots)
    # mostly a function argument, which is visible everywhere; else any value, which the
    # primitives must refuse where it is not visible
    pick() = rand(rng, Bool) ? rand(rng, roots) : rand(rng, vals)
    choice = rand(rng, 1:10)
    try
        if choice == 1                                   # insert
            anchor = rand(rng, live)
            pos = rand(rng, Bool) || RegionIR.isterminator(kind(ir, anchor)) ?
                  before(anchor) : after(anchor)
            a, b = rand(rng, vals), rand(rng, vals)
            RegionIR.insert!(ir, pos, rand(rng, (K_TEST_ADD, K_TEST_MUL)), a, b;
                             types = (Int,))
        elseif choice == 2 && !isempty(plain)            # erase
            erase!(ir, rand(rng, plain))
        elseif choice == 3                               # set an operand
            op = rand(rng, live)
            n = length(all_operands(ir, op))
            n == 0 && return choice => :skipped
            k = rand(rng, 1:n)
            RegionIR.istoken(all_operands(ir, op)[k]) && return choice => :skipped
            setoperand!(ir, Use(op, k), rand(rng, Bool) ? rand(rng, vals) : Literal(rand(rng, 1:9)))
        elseif choice == 4 && !isempty(plain)            # move
            op = rand(rng, plain)
            anchor = rand(rng, live)
            move!(ir, op, before(anchor))
        elseif choice == 5                               # replace all uses by an argument
            v = rand(rng, vals)
            replace_uses!(ir, v => rand(rng, roots))
        elseif choice == 6 && !isempty(plain)            # replace an add by a multiply
            op = rand(rng, plain)
            kind(ir, op) in (K_TEST_ADD, K_TEST_MUL) || return choice => :skipped
            a = rand(rng, Bool) ? unpack(ir, operands(ir, op)[1]) : pick()
            replace!(ir, op, K_TEST_MUL, a, unpack(ir, operands(ir, op)[2]))
        elseif choice == 7                               # grow or shrink a loop's carries
            lps = filter(op -> kind(ir, op) == K_LOOP, live)
            isempty(lps) && return choice => :skipped
            lp = rand(rng, lps)
            body = only(regions(ir, lp))
            args = arguments(ir, body)
            if rand(rng, Bool) || length(args) == 1
                add_input!(ir, entry(body), Int; value = src -> pick())
            else
                remove_input!(ir, Slot(entry(body), length(args)))
            end
        elseif choice == 8                               # redirect a branch in a cfg
            brs = filter(op -> kind(ir, op) in (K_BR, K_CONDBR), live)
            isempty(brs) && return choice => :skipped
            t = rand(rng, brs)
            e = rand(rng, edges(ir, t))
            cfg = RegionIR.owner(ir, RegionIR.parent(ir, t))
            r = rand(rng, regions(ir, cfg))
            redirect!(ir, e, entry(r), [pick() for _ in arguments(ir, r)])
        elseif choice == 9                               # grow or shrink a block's arguments
            cfgs = filter(op -> kind(ir, op) == K_CFG, live)
            isempty(cfgs) && return choice => :skipped
            cfg = rand(rng, cfgs)
            r = rand(rng, regions(ir, cfg))
            args = arguments(ir, r)
            if rand(rng, Bool) || isempty(args)
                add_input!(ir, entry(r), Int; value = src -> pick())
            else
                remove_input!(ir, Slot(entry(r), rand(rng, 1:length(args))))
            end
        elseif choice == 10                              # a loop, keeping its body
            lps = filter(op -> kind(ir, op) == K_LOOP, live)
            isempty(lps) && return choice => :skipped
            lp = rand(rng, lps)
            opnds = Any[unpack(ir, o) for o in operands(ir, lp)]
            rand(rng, Bool) && push!(opnds, pick())     # one too many: refused
            replace!(ir, lp, K_LOOP, opnds...; regions = :keep)
        else
            return choice => :skipped
        end
        return choice => :applied
    catch err
        err isa ArgumentError || rethrow()      # a refused edit changes nothing
        return choice => :refused
    end
end

@testset "editing" begin

@testset "use index" begin
    ir, s = sample()
    @test !has_useindex(ir)
    @test nuses(ir, s.y) == 3                  # y * y, and i + y
    @test has_useindex(ir)
    mul = def(ir, first(results(ir, only(filter(o -> kind(ir, o) == K_TEST_MUL, all_ops(ir)))))).op
    # duplicate operands: two uses, one user
    @test count(u -> u.op == mul, uses(ir, s.y)) == 2
    @test count(==(mul), users(ir, s.y)) == 1
    # edge arguments are uses
    brk = only(filter(o -> kind(ir, o) == RegionIR.K_BREAK, all_ops(ir)))
    i = only(arguments(ir, only(regions(ir, s.lp))))
    @test Use(brk, 1) in uses(ir, i)
    @test index_ok(ir)
    # replacing all uses replaces both occurrences in one operation
    @test replace_uses!(ir, s.y => s.x) == 3
    @test nuses(ir, s.y) == 0 && well_formed(ir)
    @test unpack.(Ref(ir), operands(ir, mul)) == [s.x, s.x]
    drop_useindex!(ir)
    @test !has_useindex(ir) && nuses(ir, s.x) == 5 && index_ok(ir)
end

@testset "erasing" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    # a result still used: refused, nothing changes
    n = RegionIR.nops(ir)
    @test_throws ArgumentError erase!(ir, yop)
    @test isalive(ir, yop) && well_formed(ir)
    # a terminator is replaced, never erased, and a region has only one
    @test_throws ArgumentError erase!(ir, terminator(ir, ROOT))
    @test_throws ArgumentError RegionIR.insert!(ir, RegionIR.at_end(ROOT), RegionIR.K_UNREACHABLE)
    @test_throws ArgumentError RegionIR.insert!(ir, before(yop), RegionIR.K_UNREACHABLE)
    # an unused operation goes, with what is nested in it
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    @test well_formed(ir)
    erase!(ir, eff)
    @test !isalive(ir, eff) && well_formed(ir)
    # an operation whose regions define values used nowhere else
    replace_uses!(ir, s.z => s.x)
    erase!(ir, s.ifop)
    @test !isalive(ir, s.ifop) && well_formed(ir)
    # a token holds on to the operation it names
    ir, s = sample()
    eff = RegionIR.insert!(ir, after(def(ir, s.y).op), K_TEST_EFFECT, s.x)
    ref = RegionIR.insert!(ir, after(eff), K_TEST_REF, Token(eff))
    @test_throws ArgumentError erase!(ir, eff)
    erase!(ir, ref)
    erase!(ir, eff)
    @test well_formed(ir)
end

@testset "moving keeps handles" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    # into the then arm, before the multiply: still visible to i + y in the loop? no
    then_r = regions(ir, s.ifop)[1]
    @test_throws ArgumentError move!(ir, yop, at_start(then_r))
    @test RegionIR.parent(ir, yop) == ROOT && well_formed(ir)
    # earlier in its region is fine; the handle and its result keep their ids
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    move!(ir, yop, before(eff))
    @test def(ir, s.y) == ResultOf(yop, 1) && kind(ir, yop) == K_TEST_ADD
    @test first(ops(ir, ROOT)) == yop
    @test well_formed(ir)
    # after its users is refused
    @test_throws ArgumentError move!(ir, yop, before(terminator(ir, ROOT)))
    @test well_formed(ir)
    # an operation cannot go into its own region
    @test_throws ArgumentError move!(ir, s.ifop, at_start(regions(ir, s.ifop)[1]))
    # nor take a `continue` out of its loop
    inner_if = only(filter(o -> kind(ir, o) == K_IF && RegionIR.parent(ir, o) != ROOT,
                           all_ops(ir)))
    @test_throws ArgumentError move!(ir, inner_if, before(terminator(ir, ROOT)))
    @test RegionIR.parent(ir, inner_if) == only(regions(ir, s.lp)) && well_formed(ir)
    # nor move something above the definitions its nested operations use
    @test_throws ArgumentError move!(ir, s.ifop, before(yop))
    @test well_formed(ir)
end

@testset "walking while editing" begin
    # an edit at a visited operation, which keeps the regions being walked
    ir, s = sample()
    then_r, else_r = regions(ir, s.ifop)
    seen = Op[]
    walk(ir) do op
        push!(seen, op)
        op == terminator(ir, then_r) &&
            replace!(ir, s.ifop, K_IF, s.c; types = (Int,), regions = :keep)
    end
    @test terminator(ir, else_r) in seen && terminator(ir, ROOT) in seen
    @test well_formed(ir)
end

@testset "operands and types" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    setoperand!(ir, Use(yop, 2), Literal(5))
    @test unpack(ir, operands(ir, yop)[2]) == Literal(5) && well_formed(ir)
    # a value not visible there is refused
    i = only(arguments(ir, only(regions(ir, s.lp))))
    @test_throws ArgumentError setoperand!(ir, Use(yop, 1), i)
    # nor a wider type
    any_v = RegionIR.insert!(ir, before(yop), K_TEST_OPAQUE; types = (Any,))
    @test_throws ArgumentError setoperand!(ir, Use(yop, 1), only(results(ir, any_v)))
    @test well_formed(ir)
    # a type may only narrow
    @test refused(() -> settype!(ir, s.y, Integer), ir)
    settype!(ir, s.y, Int)
    @test type(ir, s.y) === Int
    sc = RegionIR.insert!(ir, after(yop), K_TEST_SCALE, s.x; types = (Int,),
                          attributes = (; factor = 2))
    setattributes!(ir, sc; factor = 3)
    @test RegionIR.attributes(ir, sc) == (; factor = 3)
    @test_throws ArgumentError setattributes!(ir, sc; factor = "three")
end

@testset "replacing" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    ir.op_loc[yop.id] = (Int32(7), Int32(0), Int32(0))
    new = replace!(ir, yop, K_TEST_MUL, s.x, Literal(2))
    @test !isalive(ir, yop) && def(ir, s.y) == ResultOf(new, 1)
    @test RegionIR.location(ir, new) == (Int32(7), Int32(0), Int32(0))
    @test well_formed(ir)
    # a different number of results needs the old ones unused
    @test_throws ArgumentError replace!(ir, new, K_TEST_PAIR, s.x, s.x; types = (Int, Int))
    @test well_formed(ir)
    # a refused replacement leaves `op` in place with its results and uses
    inner = only(results(ir, first(ops(ir, regions(ir, s.ifop)[1]))))
    nu = nuses(ir, s.y)
    @test_throws ArgumentError replace!(ir, new, K_TEST_ADD, inner, Literal(1))
    @test_throws ArgumentError replace!(ir, new, K_TEST_ADD, s.x, Literal(1); types = (Any,))
    @test isalive(ir, new) && def(ir, s.y) == ResultOf(new, 1) && type(ir, s.y) == Int
    @test nuses(ir, s.y) == nu && well_formed(ir)
    # kept regions must fit the replacement: here the body takes one argument, not two
    @test_throws ArgumentError replace!(ir, s.lp, K_LOOP, s.z, s.z; regions = :keep)
    @test RegionIR.owner(ir, only(regions(ir, s.lp))) == s.lp && well_formed(ir)
    # a terminator's arity is checked too
    yld = terminator(ir, regions(ir, s.ifop)[2])
    @test_throws ArgumentError replace!(ir, yld, K_YIELD, s.x, s.x)
    @test terminator(ir, regions(ir, s.ifop)[2]) == yld && well_formed(ir)
    # keeping regions: the loop becomes a loop again, breaks follow
    lp2 = replace!(ir, s.lp, K_LOOP, s.z; regions = :keep)
    @test RegionIR.owner(ir, only(regions(ir, lp2))) == lp2
    brk = only(filter(o -> kind(ir, o) == RegionIR.K_BREAK, all_ops(ir)))
    @test target(ir, only(edges(ir, brk))) == completion(lp2)
    @test well_formed(ir)
    # a terminator
    t = replace_terminator!(ir, ROOT, RegionIR.K_RETURN, s.x;
                            edges = ((RegionIR.function_exit, ()),))
    @test terminator(ir, ROOT) == t && well_formed(ir)
end

@testset "signatures" begin
    # a loop carry: initializer, body argument and every back edge together
    ir, s = sample()
    body = only(regions(ir, s.lp))
    j = add_input!(ir, entry(body), Int; value = src -> src isa Op ? Literal(0) : s.x)
    @test arguments(ir, body)[2] == j
    @test length(operands(ir, s.lp)) == 2
    cont = only(filter(o -> kind(ir, o) == RegionIR.K_CONTINUE, all_ops(ir)))
    @test unpack(ir, all_operands(ir, cont)[2]) == s.x
    @test well_formed(ir)
    remove_input!(ir, Slot(entry(body), 2))
    @test length(arguments(ir, body)) == 1 && length(operands(ir, s.lp)) == 1
    @test well_formed(ir)

    # a result of an if: one more value from each arm's yield
    r = add_input!(ir, completion(s.ifop), Int; value = src -> s.x)
    @test results(ir, s.ifop)[2] == r && well_formed(ir)
    # a used slot cannot go
    RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT, r)
    @test_throws ArgumentError remove_input!(ir, Slot(completion(s.ifop), 2))

    # a throwing callback leaves everything as it was
    nargs, nops_ = length(arguments(ir, body)), length(all_operands(ir, cont))
    @test_throws ErrorException add_input!(ir, entry(body), Int;
                                           value = src -> src isa Op ? Literal(0) : error("no"))
    @test length(arguments(ir, body)) == nargs && length(all_operands(ir, cont)) == nops_
    @test well_formed(ir)
    # an if's arms are entered with nothing, and it has no edit for that
    @test_throws ArgumentError add_input!(ir, entry(regions(ir, s.ifop)[1]), Int;
                                          value = src -> s.x)
    @test well_formed(ir)
    # so does a value that is not visible where it would be passed: the then arm's
    # product, fed to the loop's back edge
    prod = only(results(ir, first(ops(ir, regions(ir, s.ifop)[1]))))
    @test_throws ArgumentError add_input!(ir, entry(body), Int;
                                          value = src -> src isa Op ? Literal(0) : prod)
    @test length(arguments(ir, body)) == nargs && length(all_operands(ir, cont)) == nops_
    @test well_formed(ir)
    # ... or the loop's own result as its initial value
    @test_throws ArgumentError add_input!(ir, entry(body), Int;
                                          value = src -> src isa Op ? only(results(ir, s.lp)) : s.x)
    @test length(operands(ir, s.lp)) == nargs && well_formed(ir)
end

@testset "control edits and operand relocation" begin
    # a diamond whose join takes an argument, and a condbr with two edges to one block
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    local cfg
    cfg = cfg!(b, [Type[], Type[], Type[Int]]; types = (Int,)) do (b1, b2, b3), cfg
        r1, r2, r3 = regions(ir, cfg)
        condbr!(b1, c, r3 => (x,), r3 => (Literal(1),))
        yield!(b2, x)
        yield!(b3, only(arguments(ir, r3)))
    end
    return!(b, only(results(ir, cfg)))
    verify(ir)
    r1, r2, r3 = regions(ir, cfg)
    cb = terminator(ir, r1)
    @test length(incoming(ir, entry(r3))) == 2
    @test nuses(ir, x) == 2        # the edge argument and the yield
    # two edges from one terminator: redirect one
    redirect!(ir, edges(ir, cb)[2], entry(r2), ())
    @test target(ir, edges(ir, cb)[2]) == entry(r2) && well_formed(ir)
    # the wrong number of arguments is refused
    @test_throws ArgumentError redirect!(ir, edges(ir, cb)[1], entry(r3), ())
    # growing the join's signature moves the condbr's words to a fresh range
    old = ir.op_opnd[cb.id]
    add_input!(ir, entry(r3), Int; value = src -> x)
    @test ir.op_opnd[cb.id] != old
    @test well_formed(ir)
    @test [unpack(ir, o) for o in RegionIR.arguments(ir, edges(ir, cb)[1])] == [x, x]
    # the words left behind are not uses
    @test nuses(ir, x) == 3
    remove_input!(ir, Slot(entry(r3), 2))
    @test well_formed(ir)
    @test_throws ArgumentError remove_input!(ir, Slot(entry(r3), 1))   # yielded
end

@testset "refused edits change nothing" begin
    ir, s = sample()
    uses(ir, s.x)                                   # with the index attached
    ret = terminator(ir, ROOT)
    @test refused(() -> RegionIR.insert!(ir, after(ret), K_TEST_EFFECT, s.x), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, Value(Int32(10_000))), ir)
    # operations with regions are built with a Builder
    @test refused(() -> RegionIR.insert!(ir, before(ret), RegionIR.K_BLOCK; regions = 1), ir)
    eff = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    @test refused(() -> move!(ir, eff, after(ret)), ir)
    @test refused(() -> replace!(ir, eff, RegionIR.K_BLOCK; regions = 1), ir)

    # a token may not name an erased operation, or the one being replaced
    @test refused(() -> replace!(ir, eff, K_TEST_REF, Token(eff); types = ()), ir)
    gone = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    erase!(ir, gone)
    ref = RegionIR.insert!(ir, before(ret), K_TEST_REF, Token(eff))
    @test refused(() -> setoperand!(ir, Use(ref, 1), Token(gone)), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_REF, Token(gone)), ir)

    # every use is checked before any changes: `m` is visible at the loop's use of `y`,
    # not at the then arm's
    m = only(results(ir, RegionIR.insert!(ir, before(s.lp), K_TEST_ADD, s.x, Literal(5);
                                           types = (Int,))))
    @test refused(() -> replace_uses!(ir, s.y => m), ir)
    @test refused(() -> replace_uses!(ir, s.y => s.x, s.y => m), ir)

    # a stale token entry in the index is noticed
    RegionIR.useindex!(ir).tokens[gone.id] = Int32[1]
    @test !index_ok(ir)

    # the pairs apply at once
    ir = IR([Int, Int])
    p, q = arguments(ir, ROOT)
    b = Builder(ir)
    add = RegionIR.def(ir, value!(b, K_TEST_ADD, p, q; type = Int)).op
    return!(b, p)
    @test replace_uses!(ir, p => q, q => p) == 3
    @test [unpack(ir, o) for o in operands(ir, add)] == [q, p]
    @test well_formed(ir)
end

@testset "handles that name nothing are refused" begin
    ir, s = sample()
    uses(ir, s.x)
    ret = terminator(ir, ROOT)
    body = only(regions(ir, s.lp))
    gone = RegionIR.insert!(ir, before(s.ifop), K_TEST_ADD, s.x, s.x; types = (Int,))
    erase!(ir, gone)
    @test refused(() -> add_input!(ir, completion(gone), Int; value = _ -> s.x), ir)
    @test refused(() -> add_input!(ir, entry(Region(Int32(999))), Int; value = _ -> s.x), ir)
    @test refused(() -> remove_input!(ir, Slot(entry(ROOT), 7)), ir)
    @test refused(() -> remove_input!(ir, Slot(RegionIR.function_exit, 1)), ir)
    @test refused(() -> replace_uses!(ir, Value(Int32(999)) => s.x), ir)
    @test refused(() -> replace_uses!(ir, Value(Int32(0)) => s.x), ir)
    @test refused(() -> replace_uses!(ir, only(results(ir, gone)) => s.x), ir)
    @test refused(() -> setoperand!(ir, Use(ret, 5), s.x), ir)
    # a loop replaced together with its body
    replace!(ir, s.lp, K_TEST_ADD, s.z, s.z)
    @test refused(() -> add_input!(ir, entry(body), Int; value = _ -> s.x), ir)
    @test refused(() -> remove_input!(ir, Slot(entry(body), 1)), ir)
    @test refused(() -> add_input!(ir, completion(s.lp), Int; value = _ -> s.x), ir)

    ir, s = sample_cfg()
    uses(ir, s.x)
    cfg = first(ops(ir, ROOT))
    t2 = terminator(ir, regions(ir, cfg)[2])
    @test refused(() -> redirect!(ir, Edge(t2, 1), entry(Region(Int32(999))), []), ir)
    @test refused(() -> redirect!(ir, Edge(t2, 1), completion(Op(Int32(999))), []), ir)
    @test refused(() -> redirect!(ir, Edge(t2, 3), entry(regions(ir, cfg)[4]), [s.x]), ir)
    ret = terminator(ir, ROOT)
    @test refused(() -> redirect!(ir, Edge(ret, 1), RegionIR.Target(0x03, 42), []), ir)
    @test refused(() -> replace_terminator!(ir, Region(Int32(999)), RegionIR.K_UNREACHABLE), ir)

    # arguments of the wrong kind
    ir, s = sample()
    ret = terminator(ir, ROOT)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x; flags = 1.0), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x;
                                         attributes = 1), ir)
    eff = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    @test refused(() -> replace!(ir, eff, K_TEST_EFFECT, s.x; attributes = 1), ir)
end

@testset "replacing a terminator checks its cfg" begin
    # b1 branches to b2, which defines y and goes to b4, or to b3, which returns; b4 uses y
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[], Type[], Type[]]; types = (Int,)) do (b1, b2, b3, b4), cfg
        r1, r2, r3, r4 = regions(ir, cfg)
        condbr!(b1, c, r2 => (), r3 => ())
        y = value!(b2, K_TEST_ADD, x, Literal(1); type = Int)
        br!(b2, r4)
        return!(b3, x)
        yield!(b4, y)
    end
    return!(b, only(results(ir, cfg)))
    verify(ir)
    r3, r4 = regions(ir, cfg)[3:4]
    # branching from b3 to b4 too means y no longer dominates its use
    @test refused(() -> replace_terminator!(ir, r3, K_BR; edges = ((entry(r4), ()),)), ir)
end

@testset "signature edits need the kinds to fit" begin
    # an owner with exactly one result cannot get a second
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    one = add!(b, EXT_ONE; types = (Int,), regions = 1)
    yield!(Builder(ir, only(regions(ir, one))), x)
    return!(b, only(results(ir, one)))
    verify(ir)
    @test refused(() -> add_input!(ir, completion(one), Int; value = src -> x), ir)

    # an owner that can grow its entry but not shrink it
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    g = add!(b, EXT_GROW, x; regions = 1, region_args = ((Int,),))
    yield!(Builder(ir, only(regions(ir, g))))
    return!(b, x)
    verify(ir)
    body = only(regions(ir, g))
    @test refused(() -> remove_input!(ir, Slot(entry(body), 1)), ir)
    add_input!(ir, entry(body), Int; value = src -> x)
    @test length(operands(ir, g)) == 2 && well_formed(ir)

    # an attribute that changes where an owner goes is checked like any transfer
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    pk = add!(b, EXT_PICK, x; attributes = (; arm = 1), regions = 2, region_args = ((Int,), ()))
    yield!(Builder(ir, regions(ir, pk)[1]))
    yield!(Builder(ir, regions(ir, pk)[2]))
    return!(b, x)
    verify(ir)
    @test refused(() -> setattributes!(ir, pk; arm = 2), ir)
    # ... also when the owner's callback throws
    before = printed(ir)
    @test_throws BoundsError setattributes!(ir, pk; arm = 3)
    @test printed(ir) == before && well_formed(ir)

    # ... and so is an operand that does
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    ch = add!(b, EXT_CHOOSE, Literal(1), x; regions = 2, region_args = ((Int,), ()))
    yield!(Builder(ir, regions(ir, ch)[1]))
    yield!(Builder(ir, regions(ir, ch)[2]))
    return!(b, x)
    verify(ir)
    @test refused(() -> setoperand!(ir, Use(ch, 1), Literal(2)), ir)
    # ... including what it allows inside: here, whether the body may `continue`
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    rl = add!(b, EXT_RELOOP, Literal(true); regions = 1)
    continue!(Builder(ir, only(regions(ir, rl))), only(regions(ir, rl)))
    return!(b, x)
    verify(ir)
    @test refused(() -> setoperand!(ir, Use(rl, 1), Literal(false)), ir)
    # ... wherever inside it that is
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    rl = add!(b, EXT_RELOOP, Literal(true); regions = 1)
    bb = Builder(ir, only(regions(ir, rl)))
    blk = add!(bb, RegionIR.K_BLOCK; regions = 1)
    continue!(Builder(ir, only(regions(ir, blk))), only(regions(ir, rl)))
    unreachable!(bb)
    return!(b, x)
    verify(ir)
    @test refused(() -> setoperand!(ir, Use(rl, 1), Literal(false)), ir)
    setoperand!(ir, Use(rl, 1), Literal(true))
    @test well_formed(ir)
    # the check of every operation an edit changes runs, inside an owner it changes too
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    g = add!(b, EXT_GROW, x; regions = 1, region_args = ((Int,),))
    bb = Builder(ir, only(regions(ir, g)))
    nv = add!(bb, EXT_NEEDS_VALUE, x)
    yield!(bb)
    return!(b, x)
    verify(ir)
    uses(ir, x)
    @test refused(() -> replace_uses!(ir, x => Literal(0)), ir)
    @test refused(() -> setoperand!(ir, Use(nv, 1), Literal(0)), ir)

    # a hook that grows one target must leave the owner's other targets fitting
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    tw = add!(b, EXT_TWIN, x; regions = 2, region_args = ((Int,), (Int,)))
    yield!(Builder(ir, regions(ir, tw)[1]))
    yield!(Builder(ir, regions(ir, tw)[2]))
    return!(b, x)
    verify(ir)
    @test refused(() -> add_input!(ir, entry(regions(ir, tw)[1]), Int; value = src -> x), ir)
end

@testset "edits are announced once complete" begin
    # a listener that throws sees the whole replacement made
    ir = IR([Int, Int])
    p, q = arguments(ir, ROOT)
    b = Builder(ir)
    add = RegionIR.def(ir, value!(b, K_TEST_ADD, p, q; type = Int)).op
    return!(b, p)
    f = listen!((ir, ev) -> error("listener"), ir)
    @test_throws ErrorException replace_uses!(ir, p => q, q => p)
    unlisten!(ir, f)
    @test [unpack(ir, o) for o in operands(ir, add)] == [q, p] && well_formed(ir)

    # listeners hear of what a builder makes once it is sealed, and then all of it
    ir, s = sample()
    seen = Op[]
    listen!(ir) do ir, ev
        verify(ir)
        push!(seen, ev.op)
    end
    nb = Builder(ir, before(terminator(ir, ROOT)))
    blk = block!(nb; types = (Int,)) do body, blk
        yield!(body, value!(body, K_TEST_ADD, s.x, Literal(1); type = Int))
    end
    @test length(seen) == 3 && first(seen) == blk
    # a helper whose operation does not seal or verify leaves nothing behind, and nothing
    # is announced; nor may anything else edit the IR while it builds
    empty!(seen)
    ret = terminator(ir, ROOT)
    @test refused(() -> block!((body, blk) -> nothing, Builder(ir, before(ret))), ir)
    before_ = printed(ir)
    @test_throws RegionIR.VerifierError block!(Builder(ir, before(ret)); types = (Int,)) do body, blk
        yield!(body)
    end
    @test printed(ir) == before_ && well_formed(ir)
    @test refused(ir) do
        block!(Builder(ir, before(ret))) do body, blk
            settype!(ir, s.y, Int)
            yield!(body)
        end
    end
    # builders add only inside what is being built, and not after a terminator
    @test refused(ir) do
        block!(Builder(ir, before(ret))) do body, blk
            add!(Builder(ir, before(ret)), K_TEST_EFFECT, s.x)
            yield!(body)
        end
    end
    @test refused(() -> block!((body, blk) -> yield!(body), Builder(ir, after(ret))), ir)
    # ... the innermost one: an inner build that fails and is caught leaves nothing in the
    # outer one
    before_ = printed(ir)
    outer = block!(Builder(ir, before(ret))) do body, blk
        try
            block!(body) do inner, _
                add!(body, K_TEST_EFFECT, s.x)
                error("inner")
            end
        catch
        end
        yield!(body)
    end
    @test length(collect(ops(ir, only(regions(ir, outer))))) == 1 && well_formed(ir)
    erase!(ir, outer)
    @test printed(ir) == before_
    empty!(seen)
    # nor with a value that does not exist, index attached
    uses(ir, s.x)
    @test refused(ir) do
        if!(Builder(ir, before(ret)), Value(Int32(10_000))) do t, e, _
            yield!(t)
            yield!(e)
        end
    end
    @test isempty(seen)
    # the builder's unchecked path is not public
    @test_throws MethodError RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT,
                                              s.x; check = false)
end

@testset "unchecked edits still keep what they need" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    tmp = RegionIR.insert!(ir, before(yop), K_TEST_ADD, s.x, Literal(2); types = (Int,))
    t = only(results(ir, tmp))
    RegionIR.CHECK_EDITS[] = false
    try
        # the replacement would use the result it erases
        @test refused(() -> replace!(ir, tmp, K_TEST_EFFECT, t; types = ()), ir)
        # a hook that keeps the argument a removal erases
        ir = IR([Int])
        x = only(arguments(ir, ROOT))
        b = Builder(ir)
        fg = add!(b, EXT_FORGET, x; regions = 1, region_args = ((Int,),))
        yield!(Builder(ir, only(regions(ir, fg))))
        return!(b, x)
        @test refused(() -> remove_input!(ir, Slot(entry(only(regions(ir, fg))), 1)), ir)
    finally
        RegionIR.CHECK_EDITS[] = true
    end
end

@testset "listeners" begin
    ir, s = sample()
    seen = EditEvent[]
    f = listen!((ir, ev) -> push!(seen, ev), ir)
    yop = def(ir, s.y).op
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    setoperand!(ir, Use(eff, 1), Literal(1))
    move!(ir, eff, after(yop))
    erase!(ir, eff)
    @test [e.kind for e in seen] == [:inserted, :operand, :moved, :erased]
    @test all(e -> e.op == eff, seen)
    unlisten!(ir, f)
    RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    @test length(seen) == 4

    # a listener that removes itself, or adds another, while it is told of an event
    ir, s = sample()
    heard = Symbol[]
    l1 = listen!(ir) do ir, ev
        push!(heard, :first)
        unlisten!(ir, l1)
        listen!((ir, ev) -> push!(heard, :third), ir)
    end
    listen!((ir, ev) -> push!(heard, :second), ir)
    RegionIR.insert!(ir, before(s.ifop), K_TEST_EFFECT, s.x)
    @test heard == [:first, :second]
    RegionIR.insert!(ir, before(s.ifop), K_TEST_EFFECT, s.x)
    @test heard == [:first, :second, :second, :third]
    # ... from the next event of the same edit on
    ir, s = sample()
    heard = Symbol[]
    l1 = listen!(ir) do ir, ev
        push!(heard, :first)
        unlisten!(ir, l1)
    end
    listen!((ir, ev) -> push!(heard, :second), ir)
    @test replace_uses!(ir, s.y => s.x) == 3
    @test heard == [:first, :second, :second, :second]
end


@testset "random edit sequences" begin
    outcomes = Dict{Pair{Int, Symbol}, Int}()
    for seed in 1:80
        rng = Xoshiro(seed)
        ir, s = isodd(seed) ? sample() : sample_cfg()
        roots = collect(arguments(ir, ROOT))[1:1]
        uses(ir, s.x)                            # attach the index
        for step in 1:60
            before = printed(ir)
            o = random_edit!(rng, ir, roots)
            outcomes[o] = get(outcomes, o, 0) + 1
            if o.second != :applied && printed(ir) != before
                @error "seed $seed, step $step: $o changed the IR"
                @test false
                break
            end
            problems = verify(ir; throw = false)
            idx = RegionIR.check_useindex(ir)
            if !isempty(problems) || !isempty(idx)
                @error "seed $seed, step $step" problems idx
                @test false
                break
            end
        end
        @test well_formed(ir)
    end
    # the sequences exercise every kind of edit, not just the refusals
    @test all(k -> get(outcomes, k => :applied, 0) > 0, 1:10)
    @test sum(get(outcomes, k => :refused, 0) for k in 1:10) > 0
end

@testset "facts are the editor's claims" begin
    # a constant reaches a call through a block argument; inference typed both
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1, 2], Any[1, 1]), Core.Const(1)),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), 1), Core.Const(2)),
                  (ReturnNode(SSAValue(4)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    # derived flags, some version-specific, and one from the source
    derived = UInt32(CC.IR_FLAGS_EFFECTS | CC.IR_FLAG_REFINED)
    isdefined(CC, :IR_FLAG_THROW_BLOCK) && (derived |= UInt32(CC.IR_FLAG_THROW_BLOCK))
    code.stmts.flag[4] = derived | UInt32(CC.IR_FLAG_INBOUNDS)
    entry_preds!(code)
    function parts(r)
        call = only(ops_of(r, K_JL_CALL))
        blk = regions(r, first(ops(r, ROOT)))[2]
        e = only(edges(r, terminator(r, blk)))
        return call, only(results(r, call)), only(RegionIR.edge_uses(r, e)), e
    end
    effects(r, op) = RegionIR.flags(r, op) & UInt32(CC.IR_FLAGS_EFFECTS)

    r = IR(current_worlds(code))
    call, res, edge, e = parts(r)
    @test lattice(r, res) === Core.Const(2) && known_constant(r, res) == Some(2)
    # one edge carrying 3 would make the claims false: refused, also as a re-fed transfer
    @test refused(() -> setoperand!(r, edge, Literal(3)), r)
    @test refused(() -> redirect!(r, e, target(r, e), (Literal(3),)), r)
    # folding the block argument to the constant it is claimed to be keeps every fact
    setoperand!(r, Use(call, 2), Literal(1))
    @test lattice(r, res) === Core.Const(2) && effects(r, call) != 0
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[4] === Core.Const(2) && execute(back, true) == 2

    # changing what is computed comes after forgetting; then only types are claimed
    r = IR(current_worlds(code))
    call, res, edge, e = parts(r)
    seen = EditEvent[]
    listen!((ir, ev) -> push!(seen, ev), r)
    RegionIR.forget_facts!(r)
    @test first(seen).kind == :forgotten && all(ev -> ev.kind == :type, seen[2:end])
    @test RegionIR.flags(r, call) == UInt32(CC.IR_FLAG_INBOUNDS)
    redirect!(r, e, target(r, e), (Literal(3),))
    @test refused(() -> setoperand!(r, edge, Literal(3.0)), r)
    @test lattice(r, res) === Any && known_constant(r, res) === nothing
    @test known_constant(r, operands(r, call)[3]) == Some(1)    # literals still are
    @test effects(r, call) == 0
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[3] === Any && back.stmts.type[4] === Any
    @test back.stmts.flag[4] == UInt32(CC.IR_FLAG_INBOUNDS)
    @test back.argtypes == code.argtypes
    @test execute(back, true) == 4 && execute(back, false) == 2

    # the case that showed the claims matter: a constant typed as a singleton
    sc = build_ir([(stmts = [(Expr(:call, GlobalRef(Core, :ifelse), true, GlobalRef(Base, :sin),
                                   GlobalRef(Base, :cos)), Core.Const(sin)),
                             (ReturnNode(SSAValue(1)), Any)], succs = Int[])], Any[Tuple{}])
    r = IR(current_worlds(sc))
    call = only(ops_of(r, K_JL_CALL))
    @test refused(() -> setoperand!(r, Use(call, 2), Literal(false)), r)
    RegionIR.forget_facts!(r)
    setoperand!(r, Use(call, 2), Literal(false))
    @test known_constant(r, only(results(r, call))) === nothing
    @test CC.IRCode(r).stmts.type[1] === Any

    # forgetting is announced even where no type changes; argument types stay
    ac = build_ir([(stmts = [(Expr(:call, GlobalRef(Base, :add_int), Argument(2), 1), Any),
                             (ReturnNode(SSAValue(1)), Any)], succs = Int[])],
                  Any[Tuple{}, Core.Const(2)])
    r = IR(current_worlds(ac))
    call = only(ops_of(r, K_JL_CALL))
    seen = EditEvent[]
    listen!((ir, ev) -> push!(seen, ev), r)
    RegionIR.forget_facts!(r)
    @test [ev.kind for ev in seen] == [:forgotten] && effects(r, call) == 0
    @test lattice(r, arguments(r, ROOT)[2]) === Core.Const(2)
    @test CC.IRCode(r).argtypes[2] === Core.Const(2)

    # an expression Julia evaluates in place of an argument stands for its value
    sc = build_ir([(stmts = [(Expr(:call, GlobalRef(Core, :tuple), Expr(:static_parameter, 1)),
                              Core.Const((Int,))),
                             (ReturnNode(SSAValue(1)), Any)], succs = Int[])], Any[Tuple{}])
    # (nightly's `VarState` also records where a static parameter is defined)
    spstate(t) = fieldcount(CC.VarState) == 3 ? CC.VarState(t, typemin(Int), false) :
                                                CC.VarState(t, false)
    push!(sc.sptypes, spstate(Core.Const(Int)), spstate(Core.Const(1)))
    r = IR(current_worlds(sc))
    call = only(ops_of(r, K_JL_CALL))
    @test refused(() -> setoperand!(r, Use(call, 2), Literal(Expr(:static_parameter, 2))), r)
    setoperand!(r, Use(call, 2), Literal(Int))
    @test lattice(r, only(results(r, call))) === Core.Const((Int,))

    # a type may only narrow, and what is known narrows with it: nothing widens, least of
    # all a function argument's, which the claims about the body rest on
    r = IR(current_worlds(code))
    call, res, _ = parts(r)
    settype!(r, res, Int)
    @test lattice(r, res) === Core.Const(2)
    ec = build_ir([(stmts = [(Expr(:call, GlobalRef(Core, :ifelse), Argument(2),
                                   GlobalRef(Base, :sin), GlobalRef(Base, :cos)), Core.Const(sin)),
                             (ReturnNode(SSAValue(1)), Any)], succs = Int[])],
                  Any[Tuple{}, Core.Const(true)])
    re = IR(current_worlds(ec))
    arg = arguments(re, ROOT)[2]
    settype!(re, arg, Bool)
    @test lattice(re, arg) === Core.Const(true) && CC.IRCode(re).argtypes[2] === Core.Const(true)
    @test refused(() -> settype!(r, res, Any), r)
    RegionIR.CHECK_EDITS[] = false
    try
        settype!(r, res, Any)
    finally
        RegionIR.CHECK_EDITS[] = true
    end
    @test type(r, res) === Any

    # a replacement inherits no call info or flags; a result it keeps keeps its facts
    r = IR(current_worlds(code))
    call, res, _ = parts(r)
    new = replace!(r, call, K_JL_CALL, (unpack(r, o) for o in operands(r, call))...)
    @test julia_info(r).info[new] === CC.NoCallInfo()
    @test RegionIR.flags(r, new) == RegionIR.kindinfo(K_JL_CALL).effects
    @test lattice(r, res) === Core.Const(2)
    # ... and an `IR_FLAG_UNUSED` its creator passes is a claim export checks
    new = replace!(r, new, K_JL_CALL, (unpack(r, o) for o in operands(r, new))...;
                   flags = RegionIR.UNUSED_FLAG | UInt32(CC.IR_FLAGS_EFFECTS))
    @test RegionIR.flags(r, new) & RegionIR.UNUSED_FLAG == 0
    @test CC.IRCode(r).stmts.flag[4] & RegionIR.UNUSED_FLAG == 0

    # `IR_FLAG_UNUSED` is not a flag of the IR: export sets it where the value is unused
    uc = build_ir([(stmts = [(Expr(:call, GlobalRef(Base, :add_int), Argument(2), 1), Int),
                             (ReturnNode(Argument(2)), Any)], succs = Int[])], Any[Tuple{}, Int])
    uc.stmts.flag[1] = UInt32(CC.IR_FLAGS_EFFECTS) | RegionIR.UNUSED_FLAG
    r = IR(current_worlds(uc))
    call = only(ops_of(r, K_JL_CALL))
    @test RegionIR.flags(r, call) & RegionIR.UNUSED_FLAG == 0
    @test CC.IRCode(r).stmts.flag[1] & RegionIR.UNUSED_FLAG != 0
    ret = terminator(r, ROOT)
    ret = RegionIR.kind(r, ret) == RegionIR.K_RETURN ? ret :
          terminator(r, only(regions(r, first(ops(r, ROOT)))))
    setoperand!(r, Use(ret, 1), only(results(r, call)))
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.flag[1] & RegionIR.UNUSED_FLAG == 0 && execute(back, 5) == 6
end

end
