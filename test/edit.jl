# Editing: the primitives and their eager checks, the use index, signature edits, the
# debug switch and `batch!`, what `verify` finds after an edit, and the Julia layer's
# facts.

using Random
using RegionIR: IR, Op, Value, Region, Use, Edge, Slot, Literal, Absent, Token, Builder,
                add!, value!, if!, loop!, block!, cfg!, yield!, br!, condbr!, continue!,
                break!, return!, unreachable!, verify, ROOT, arguments, operands,
                results, regions, kind, ops, terminator, def, ResultOf, type,
                unpack, edges, target, entry, completion, signature, binding, incoming,
                before, after, at_start, uses, users, nuses, setoperand!, replace_uses!,
                replace!, replace_terminator!, erase!, move!, move_body!, redirect!, add_input!, settype!,
                setattributes!, batch!, walk, isalive, VerifierError,
                K_IF, K_LOOP, K_BLOCK, K_CFG, K_BR, K_CONDBR, K_YIELD, K_TEST_ADD, K_TEST_MUL,
                K_TEST_LT, K_TEST_EFFECT, K_TEST_OPAQUE, K_TEST_PAIR, K_TEST_SCALE,
                K_TEST_REF

index_ok(ir) = isempty(RegionIR.check_useindex(ir))
well_formed(ir) = isempty(verify(ir; throw = false)) && index_ok(ir)
printed(ir) = sprint(show, MIME"text/plain"(), ir)

# Whether `f()` is refused by an eager check, an `ArgumentError`, leaving `ir` as it was.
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

# Foreign owners and kinds, for what the core cannot know about them.
# `one`: a block with exactly one result.
const EXT_ONE = RegionIR.register_kind!(:ext, :one; results = 1, regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)]))
# `grow`: a block entered with its operands, which can take more.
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
        entry_successors = (ir, op) -> [entry(regions(ir, op)[operands(ir, op)[1].value])],
        entry_operands = (ir, op, t) -> [2],
        region_successors = (ir, op, r) -> [completion(op)]))
# `reloop %again`: a block that its body may re-enter while `%again` (a literal) is true.
const EXT_RELOOP = RegionIR.register_kind!(:ext, :reloop; operands = [:again], regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 reentry = (ir, op) -> operands(ir, op)[1].value ?
                                                       [only(regions(ir, op))] : Region[]))
# `pick %x`: enters the region its `arm` attribute names; only the first takes `%x`.
const EXT_PICK = RegionIR.register_kind!(:ext, :pick; operands = [:x], regions = 2,
    attributes = [:arm => Int],
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[RegionIR.attributes(ir, op).arm])],
        entry_operands = (ir, op, t) -> [1],
        region_successors = (ir, op, r) -> [completion(op)]))
# `needs_value %x`: its check asks for a value, not a literal.
const EXT_NEEDS_VALUE = RegionIR.register_kind!(:ext, :needs_value; operands = [:x],
    check = (ir, op) -> operands(ir, op)[1] isa Value ? String[] : ["needs a value"])
# `argloop %init...`: a loop that its body may re-enter only while the body has at least
# two arguments.
const EXT_ARGLOOP = RegionIR.register_kind!(:ext, :argloop; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 reentry = (ir, op) -> length(arguments(ir, only(regions(ir, op)))) >= 2 ?
                                                       [only(regions(ir, op))] : Region[],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# `oddexit %init...`: a block whose body may yield only while it has an odd number of
# arguments.
const EXT_ODDEXIT = RegionIR.register_kind!(:ext, :oddexit; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> isodd(length(arguments(ir, r))) ?
                                                                    [completion(op)] : RegionIR.Target[],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# `yield1 %x...`: a `yield` of at most one value.
const EXT_YIELD1 = RegionIR.register_kind!(:ext, :yield1; operands = [Symbol("values...")],
    terminator = RegionIR.OWNER_DIRECTED,
    check = (ir, op) -> length(operands(ir, op)) <= 1 ? String[] : ["yields more than one value"])
# `not_bool %x`: its check refuses a `Bool` operand.
const EXT_NOT_BOOL = RegionIR.register_kind!(:ext, :not_bool; operands = [:x],
    check = (ir, op) -> RegionIR.operand_type(ir, operands(ir, op)[1]) === Bool ?
                        ["a Bool"] : String[])
# `exits`: a block that something inside must leave by an explicit terminator.
function holds_explicit(ir, op)
    n = 0
    for r in regions(ir, op)
        walk(o -> n += RegionIR.isexplicit_terminator(ir, o), ir, r)
    end
    return n > 0
end
const EXT_EXITS = RegionIR.register_kind!(:ext, :exits; regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)]),
    check = (ir, op) -> holds_explicit(ir, op) ? String[] : ["nothing inside leaves it"])
# `ints`: a block whose results are all `Int`s.
const EXT_INTS = RegionIR.register_kind!(:ext, :ints; results = -1, regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)]),
    check = (ir, op) -> all(v -> type(ir, v) === Int, results(ir, op)) ? String[] : ["a result is not an Int"])
# `br1`: a branch between the blocks of a cfg that passes at most one value.
const EXT_BR1 = RegionIR.register_kind!(:ext, :br1; terminator = RegionIR.EXPLICIT,
    edges = [RegionIR.EDGE_BLOCK],
    check = (ir, op) -> length(RegionIR.all_words(ir, op)) <= 1 ? String[] : ["passes more than one value"])

# A call info inference could have given.
struct EditTestInfo <: CC.CallInfo end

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

# Random valid edits on random IR (they use the function's first argument, which every
# operation can see, and literals), or edits an eager check refuses. Returns the kind of
# edit tried => `:applied`, `:refused` or `:skipped` (nothing to edit).
function random_edit!(rng, ir, root)
    live = filter(op -> isalive(ir, op), all_ops(ir))
    plain = filter(op -> !RegionIR.isterminator(kind(ir, op)), live)
    vals = Value[v for op in live for v in results(ir, op)]
    for op in live, r in regions(ir, op)
        append!(vals, arguments(ir, r))
    end
    pick() = rand(rng, Bool) ? root : Literal(rand(rng, 1:9))
    choice = rand(rng, 1:10)
    try
        if choice == 1                                   # insert
            anchor = rand(rng, live)
            RegionIR.insert!(ir, before(anchor), rand(rng, (K_TEST_ADD, K_TEST_MUL)),
                             pick(), pick(); types = (Int,))
        elseif choice == 2 && !isempty(plain)            # erase, refused if used
            erase!(ir, rand(rng, plain))
        elseif choice == 3                               # set an operand
            op = rand(rng, live)
            n = length(RegionIR.all_words(ir, op))
            n == 0 && return choice => :skipped
            k = rand(rng, 1:n)
            RegionIR.istoken(RegionIR.all_words(ir, op)[k]) && return choice => :skipped
            setoperand!(ir, Use(op, k), pick())
        elseif choice == 4                               # move what only uses the root
            movable = filter(plain) do op
                isempty(regions(ir, op)) && all(v -> nuses(ir, v) == 0, results(ir, op)) &&
                    all(o -> !(o isa Value) || o == root, operands(ir, op))
            end
            isempty(movable) && return choice => :skipped
            move!(ir, rand(rng, movable), before(rand(rng, live)))
        elseif choice == 5                               # replace all uses by the root
            replace_uses!(ir, rand(rng, vals) => root)
        elseif choice == 6 && !isempty(plain)            # replace an add by a multiply
            op = rand(rng, plain)
            kind(ir, op) in (K_TEST_ADD, K_TEST_MUL) || return choice => :skipped
            a = rand(rng, Bool) ? operands(ir, op)[1] : pick()
            replace!(ir, op, K_TEST_MUL, a, operands(ir, op)[2])
        elseif choice == 7                               # grow or shrink a loop's carries
            lps = filter(op -> kind(ir, op) == K_LOOP, live)
            isempty(lps) && return choice => :skipped
            body = only(regions(ir, rand(rng, lps)))
            args = arguments(ir, body)
            if rand(rng, Bool) || length(args) == 1
                add_input!(ir, entry(body), Int; value = src -> pick())
            else
                RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(body), length(args))])
            end
        elseif choice == 8                               # feed a branch other values
            brs = filter(op -> kind(ir, op) in (K_BR, K_CONDBR), live)
            isempty(brs) && return choice => :skipped
            e = rand(rng, edges(ir, rand(rng, brs)))
            t = target(ir, e)
            redirect!(ir, e, t, [pick() for _ in signature(ir, t)])
        elseif choice == 9                               # grow or shrink a block's arguments
            cfgs = filter(op -> kind(ir, op) == K_CFG, live)
            isempty(cfgs) && return choice => :skipped
            r = rand(rng, regions(ir, rand(rng, cfgs)))
            args = arguments(ir, r)
            if rand(rng, Bool) || isempty(args)
                add_input!(ir, entry(r), Int; value = src -> pick())
            else
                RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(r), rand(rng, 1:length(args)))])
            end
        elseif choice == 10                              # a loop, keeping its body
            lps = filter(op -> kind(ir, op) == K_LOOP, live)
            isempty(lps) && return choice => :skipped
            lp = rand(rng, lps)
            replace!(ir, lp, K_LOOP, (o for o in operands(ir, lp))...)
        else
            return choice => :skipped
        end
        return choice => :applied
    catch err
        err isa ArgumentError || rethrow()      # an eager check changes nothing
        return choice => :refused
    end
end

@testset "editing" begin

@testset "use index" begin
    ir, s = sample()
    @test ir.useindex === nothing
    @test nuses(ir, s.y) == 3                  # y * y, and i + y
    @test ir.useindex !== nothing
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
    @test operands(ir, mul) == [s.x, s.x]
    ir.useindex = nothing
    @test ir.useindex === nothing && nuses(ir, s.x) == 5 && index_ok(ir)
    # many users, each once, in the order of the index, also for many pairs at once
    ir = IR([Int])
    x, = arguments(ir, ROOT)
    b = Builder(ir)
    adds = [RegionIR.def(ir, value!(b, K_TEST_ADD, x, x; type = Int)).op for _ in 1:40]
    return!(b, x)
    us = users(ir, x)
    @test sort(us; by = op -> op.id) == [adds; terminator(ir, ROOT)]
    @test us == unique([u.op for u in uses(ir, x)])
    vs = [only(results(ir, op)) for op in adds]
    @test refused(() -> replace_uses!(ir, (v => x for v in vs)..., vs[7] => x), ir)
    @test replace_uses!(ir, (v => x for v in vs)...) == 0 && index_ok(ir)
end

@testset "erasing" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    # a result still used: refused, nothing changes
    @test refused(() -> erase!(ir, yop), ir)
    # a terminator is replaced, never erased, and a region has only one
    @test refused(() -> erase!(ir, terminator(ir, ROOT)), ir)
    @test refused(() -> RegionIR.insert!(ir, RegionIR.at_end(ROOT), RegionIR.K_UNREACHABLE), ir)
    @test refused(() -> RegionIR.insert!(ir, before(yop), RegionIR.K_UNREACHABLE), ir)
    # an unused operation goes, with what is nested in it
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    @test well_formed(ir)
    erase!(ir, eff)
    @test !isalive(ir, eff) && well_formed(ir)
    replace_uses!(ir, s.z => s.x)
    erase!(ir, s.ifop)
    @test !isalive(ir, s.ifop) && well_formed(ir)
    # a token holds on to the operation it names
    ir, s = sample()
    eff = RegionIR.insert!(ir, after(def(ir, s.y).op), K_TEST_EFFECT, s.x)
    ref = RegionIR.insert!(ir, after(eff), K_TEST_REF, Token(eff))
    @test refused(() -> erase!(ir, eff), ir)
    erase!(ir, ref)
    erase!(ir, eff)
    @test well_formed(ir)
    # an operation with regions whose values are used outside, whether or not the index
    # was built before
    for indexed in (false, true)
        ir, s = sample()
        indexed && nuses(ir, s.x)
        @test refused(() -> erase!(ir, s.ifop), ir)
    end
end

@testset "erasing with slots" begin
    # the loop's carry `i` and the `i + y` that continues it: `i` is also read by the
    # test and the break, so neither goes
    ir, s = sample()
    body = only(regions(ir, s.lp))
    inc = only(filter(o -> kind(ir, o) == K_TEST_ADD && RegionIR.parent(ir, o) != ROOT, all_ops(ir)))
    @test refused(() -> erase!(ir, inc), ir)
    @test refused(() -> erase!(ir, RegionIR.Op[]; inputs = [arguments(ir, body)[1]]), ir)
    @test refused(() -> erase!(ir, RegionIR.Op[]; inputs = [Literal(1)]), ir)
    @test refused(() -> RegionIR.erase_slots!(ir, [inc], [Slot(entry(body), 1)]), ir)
    # a slot fed by a fixed operand, or of the function's arguments, cannot go, nor can
    # a slot named twice
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    pk = add!(b, EXT_PICK, x; attributes = (; arm = 1), regions = 2, region_args = ((Int,), ()))
    yield!(Builder(ir, regions(ir, pk)[1]))
    yield!(Builder(ir, regions(ir, pk)[2]))
    return!(b, x)
    verify(ir)
    arm = regions(ir, pk)[1]
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(arm), 1)]), ir)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(ROOT), 1)]), ir)
    @test refused(() -> RegionIR.erase_slots!(ir, Op[], [Slot(entry(arm), 1), Slot(entry(arm), 1)]), ir)
    # a malformed transfer into the target refuses the edit: `grow` enters its body
    # with two values for one argument
    ir = unchecked() do
        r = IR([Int])
        x = only(arguments(r, ROOT))
        b = Builder(r)
        g = add!(b, EXT_GROW, x, x; regions = 1, region_args = ((Int,),))
        yield!(Builder(r, only(regions(r, g))))
        return!(b, x)
        r
    end
    g = first(ops(ir, ROOT))
    before_ = printed(ir)
    @test_throws ArgumentError RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(only(regions(ir, g))), 1)])
    @test printed(ir) == before_
    # a block's results, fed by its yield and by a break from inside an `if`: the second
    # goes with the additions that feed it
    ir, s = sample()
    nb = Builder(ir, before(terminator(ir, ROOT)))
    blk = block!(nb; types = (Int, Int)) do body, blk
        if!(body, s.c) do t, e, _
            break!(t, blk, s.x, value!(t, K_TEST_ADD, s.x, Literal(2); type = Int))
            yield!(e)
        end
        yield!(body, s.x, value!(body, K_TEST_ADD, s.x, Literal(3); type = Int))
    end
    verify(ir)
    adds = filter(op -> kind(ir, op) == K_TEST_ADD &&
                        RegionIR.encloses(ir, only(regions(ir, blk)), RegionIR.parent(ir, op)),
                  all_ops(ir))
    @test length(adds) == 2
    RegionIR.erase_slots!(ir, adds, [Slot(completion(blk), 2)])
    @test length(results(ir, blk)) == 1 && well_formed(ir)
    @test length(incoming(ir, completion(blk))) == 2 &&
          all(t -> length(t.inputs) == 1, incoming(ir, completion(blk)))
end

@testset "moving keeps handles" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    # earlier in its region; the handle and its result keep their ids
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    move!(ir, yop, before(eff))
    @test def(ir, s.y) == ResultOf(yop, 1) && kind(ir, yop) == K_TEST_ADD
    @test first(ops(ir, ROOT)) == yop
    @test well_formed(ir)
    # an operation cannot go into its own region, nor after a terminator
    @test refused(() -> move!(ir, s.ifop, at_start(regions(ir, s.ifop)[1])), ir)
    @test refused(() -> move!(ir, eff, after(terminator(ir, ROOT))), ir)
    @test refused(() -> move!(ir, terminator(ir, ROOT), before(eff)), ir)
    # nor away from what the edges inside it go to: the `continue` and the `break` of the
    # loop
    inner_if = only(filter(o -> kind(ir, o) == K_IF && RegionIR.parent(ir, o) != ROOT, all_ops(ir)))
    @test refused(() -> move!(ir, inner_if, before(terminator(ir, ROOT))), ir)
end

@testset "moving a region's body" begin
    for indexed in (false, true)
        ir, s = sample()
        indexed && uses(ir, s.x)
        then_r = regions(ir, s.ifop)[1]
        mul = first(ops(ir, then_r))
        ir.op_loc[mul.id] = (Int32(3), Int32(0), Int32(0))
        prev = RegionIR.prev_op(ir, s.ifop)
        # before the `if`, keeping the operation, its result and its location; the
        # terminator stays
        @test move_body!(ir, then_r, before(s.ifop)) === nothing
        @test RegionIR.parent(ir, mul) == ROOT && RegionIR.next_op(ir, mul) == s.ifop
        @test RegionIR.prev_op(ir, mul) == prev
        @test RegionIR.location(ir, mul) == (Int32(3), Int32(0), Int32(0))
        @test collect(ops(ir, then_r)) == [terminator(ir, then_r)]
        @test well_formed(ir)
        # an empty body moves nothing
        @test move_body!(ir, then_r, before(s.ifop)) === nothing && well_formed(ir)
        # not into itself, nor after a terminator
        body = only(regions(ir, s.lp))
        inner_if = only(filter(o -> kind(ir, o) == K_IF && RegionIR.parent(ir, o) == body, all_ops(ir)))
        @test refused(() -> move_body!(ir, body, at_start(regions(ir, inner_if)[1])), ir)
        @test refused(() -> move_body!(ir, body, before(inner_if)), ir)
        @test refused(() -> move_body!(ir, body, RegionIR.at_end(ROOT)), ir)
    end
    # nor away from what an edge inside it goes to, which is checked before anything moves
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    local add
    ifop = if!(b, c) do t, e, ifop
        add = RegionIR.def(ir, value!(t, K_TEST_ADD, x, Literal(1); type = Int)).op
        block!(t) do bb, _
            break!(bb, ifop)
        end
        yield!(t)
        yield!(e)
    end
    return!(b, x)
    verify(ir)
    @test refused(() -> move_body!(ir, regions(ir, ifop)[1], before(ifop)), ir)
    @test RegionIR.parent(ir, add) == regions(ir, ifop)[1]
    # several operations keep their order, wherever they go
    for (pos, at) in ((r -> at_start(ROOT), 1), (r -> after(first(ops(ir, ROOT))), 2),
                      (r -> before(r), 2))
        ir = IR([Int, Bool])
        x, c = arguments(ir, ROOT)
        b = Builder(ir)
        local a1, a2
        lead = RegionIR.def(ir, value!(b, K_TEST_ADD, x, x; type = Int)).op
        ifop = if!(b, c) do t, e, _
            a1 = RegionIR.def(ir, value!(t, K_TEST_ADD, x, Literal(1); type = Int)).op
            a2 = RegionIR.def(ir, value!(t, K_TEST_ADD, only(results(ir, a1)), Literal(2); type = Int)).op
            yield!(t)
            yield!(e)
        end
        return!(b, x)
        move_body!(ir, regions(ir, ifop)[1], pos(ifop))
        rest = filter(!in((a1, a2)), collect(ops(ir, ROOT)))
        @test collect(ops(ir, ROOT)) == [rest[1:at-1]; a1; a2; rest[at:end]]
        @test rest == [lead, ifop, terminator(ir, ROOT)] && well_formed(ir)
    end
end

# An edge goes to a target of an operation that encloses it, so every edge to a target is
# inside the target's operation: what a signature edit finds and an erase takes along.
@testset "edges stay inside their targets" begin
    ir = IR([Int, Bool])
    x, c = arguments(ir, ROOT)
    b = Builder(ir)
    a = block!(b; types = (Int,)) do bb, a
        yield!(bb, x)
    end
    local inner
    other = block!(b) do bb, other
        inner = block!(bb) do ib, _
            break!(ib, other)
        end
        yield!(bb)
    end
    return!(b, x)
    verify(ir)
    brk = terminator(ir, only(regions(ir, inner)))
    @test refused(() -> redirect!(ir, only(edges(ir, brk)), completion(a), [x]), ir)
    @test refused(() -> RegionIR.insert!(ir, before(terminator(ir, ROOT)), RegionIR.K_BREAK;
                                         edges = ((completion(a), (x,)),)), ir)
    @test refused(() -> move!(ir, inner, before(terminator(ir, ROOT))), ir)
    @test refused(() -> replace!(ir, brk, RegionIR.K_BREAK; edges = ((completion(a), (x,)),)), ir)
    # nor to an operation without regions, or the function's arguments
    eff = RegionIR.insert!(ir, before(a), K_TEST_EFFECT, x)
    @test refused(() -> redirect!(ir, only(edges(ir, brk)), completion(eff), []), ir)
    @test refused(() -> redirect!(ir, only(edges(ir, brk)), entry(ROOT), [x, c]), ir)
    # a replacement with fewer results keeps its regions only if what completes it from
    # inside still fits
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    a = block!(b; types = (Int,)) do bb, a
        block!(bb) do ib, _
            break!(ib, a, x)
        end
        yield!(bb, x)
    end
    return!(b, x)
    verify(ir)
    @test refused(() -> replace!(ir, a, K_BLOCK; types = ()), ir)
end

@testset "walking while editing" begin
    # an edit at a visited operation, which keeps the regions being walked
    ir, s = sample()
    then_r, else_r = regions(ir, s.ifop)
    seen = Op[]
    walk(ir) do op
        push!(seen, op)
        op == terminator(ir, then_r) &&
            replace!(ir, s.ifop, K_IF, s.c; types = (Int,))
    end
    @test terminator(ir, else_r) in seen && terminator(ir, ROOT) in seen
    @test well_formed(ir)
    # erasing the visited operation skips what was nested in it
    ir, s = sample()
    inner = Set(op for r in regions(ir, s.ifop) for op in RegionIR.ops(ir, r))
    seen = Op[]
    walk(ir) do op
        push!(seen, op)
        op == s.ifop && (RegionIR.replace_uses!(ir, s.z => s.x); RegionIR.erase!(ir, op))
    end
    @test s.ifop in seen && isempty(intersect(seen, inner))
    @test terminator(ir, ROOT) in seen
end

@testset "operands, types and attributes" begin
    ir, s = sample()
    yop = def(ir, s.y).op
    setoperand!(ir, Use(yop, 2), Literal(5))
    @test operands(ir, yop)[2] == Literal(5) && well_formed(ir)
    # a value that does not exist, a token where a value goes, an operand out of range
    @test refused(() -> setoperand!(ir, Use(yop, 1), Value(Int32(10_000))), ir)
    @test refused(() -> setoperand!(ir, Use(yop, 1), Token(yop)), ir)
    @test refused(() -> setoperand!(ir, Use(yop, 3), s.x), ir)
    # any type
    settype!(ir, s.y, Integer)
    @test type(ir, s.y) === Integer && well_formed(ir)
    sc = RegionIR.insert!(ir, after(yop), K_TEST_SCALE, s.x; types = (Int,),
                          attributes = (; factor = 2))
    setattributes!(ir, sc; factor = 3)
    @test RegionIR.attributes(ir, sc) == (; factor = 3)
    @test refused(() -> setattributes!(ir, sc; factor = "three"), ir)
end

@testset "replacing in place" begin
    for indexed in (false, true)
        ir, s = sample()
        indexed && uses(ir, s.x)
        yop = def(ir, s.y).op
        nxt = RegionIR.next_op(ir, yop)
        ir.op_loc[yop.id] = (Int32(7), Int32(0), Int32(0))
        seen = RegionIR.OpMap{Symbol}(:none)
        seen[yop] = :add
        # the same operation, in its place, with its location, its result and its uses
        @test replace!(ir, yop, K_TEST_MUL, s.x, Literal(2); types = (Integer,)) === yop
        @test kind(ir, yop) == K_TEST_MUL && collect(operands(ir, yop)) == [s.x, Literal(2)]
        @test def(ir, s.y) == ResultOf(yop, 1) && type(ir, s.y) === Integer
        @test RegionIR.next_op(ir, yop) == nxt && seen[yop] === :add
        @test RegionIR.location(ir, yop) == (Int32(7), Int32(0), Int32(0))
        @test nuses(ir, s.y) == 3 && well_formed(ir)
        # a different number of results needs the old ones unused, and makes new ones
        @test refused(() -> replace!(ir, yop, K_TEST_PAIR, s.x, s.x; types = (Int, Int)), ir)
        tmp = RegionIR.insert!(ir, before(yop), K_TEST_ADD, s.x, Literal(2); types = (Int,))
        old = only(results(ir, tmp))
        replace!(ir, tmp, K_TEST_PAIR, s.x, s.x; types = (Int, Int))
        @test !isalive(ir, old) && length(results(ir, tmp)) == 2 && well_formed(ir)
        # ... and not to use them
        tmp2 = RegionIR.insert!(ir, before(yop), K_TEST_ADD, s.x, Literal(2); types = (Int,))
        @test refused(() -> replace!(ir, tmp2, K_TEST_EFFECT, only(results(ir, tmp2)); types = ()), ir)
        # an owner keeps its regions, as many as the new kind takes: the breaks still
        # complete it
        body = only(regions(ir, s.lp))
        @test replace!(ir, s.lp, K_LOOP, s.c) === s.lp
        @test only(regions(ir, s.lp)) == body && RegionIR.owner(ir, body) == s.lp
        @test refused(() -> replace!(ir, s.lp, K_TEST_ADD, s.z, s.z), ir)
        brk = only(filter(o -> kind(ir, o) == RegionIR.K_BREAK, all_ops(ir)))
        @test target(ir, only(edges(ir, brk))) == completion(s.lp)
        replace!(ir, s.lp, K_LOOP, s.z)
        @test well_formed(ir)
        # a try takes the regions of an `if` (a body and a handler), not those of a cfg
        # of four blocks (its optional handler aside, its regions are fixed)
        @test replace!(ir, s.ifop, RegionIR.K_TRY; types = (Int,)) === s.ifop
        @test length(regions(ir, s.ifop)) == 2 && well_formed(ir)
        cir, _ = sample_cfg()
        cfg = first(all_ops(cir))
        @test refused(() -> replace!(cir, cfg, RegionIR.K_TRY; types = (Int,)), cir)
        # a token holds on to what it names, from outside or from a region it keeps
        ref = RegionIR.insert!(ir, before(yop), K_TEST_REF, Token(tmp))
        @test refused(() -> replace!(ir, tmp, K_TEST_PAIR, s.x, Literal(1); types = (Int, Int)), ir)
        erase!(ir, ref)
        ref = RegionIR.insert!(ir, at_start(body), K_TEST_REF, Token(s.lp))
        @test refused(() -> replace!(ir, s.lp, K_LOOP, s.x), ir)
        erase!(ir, ref)
        # a terminator, whose edges must fit their targets, which own regions
        @test refused(() -> replace_terminator!(ir, ROOT, RegionIR.K_RETURN, s.x;
                                                edges = ((RegionIR.function_exit, (s.x,)),)), ir)
        ret = terminator(ir, ROOT)
        @test refused(() -> replace!(ir, ret, RegionIR.K_BREAK; edges = ((completion(ret), ()),)), ir)
        @test refused(() -> replace!(ir, ret, RegionIR.K_BREAK; edges = ((completion(yop), ()),)), ir)
        @test refused(() -> replace!(ir, ret, K_TEST_ADD, s.x, s.x; types = (Int,)), ir)
        # ... and whose edges may come and go
        @test replace_terminator!(ir, ROOT, RegionIR.K_UNREACHABLE) === ret
        @test isempty(edges(ir, ret)) && well_formed(ir)
        @test replace_terminator!(ir, ROOT, RegionIR.K_RETURN, s.x;
                                  edges = ((RegionIR.function_exit, ()),)) === ret
        @test length(edges(ir, ret)) == 1 && well_formed(ir)
        # a two-way branch becomes a jump
        ir, s = sample_cfg()
        indexed && uses(ir, s.x)
        cfg = first(ops(ir, ROOT))
        r2, r3, r4 = regions(ir, cfg)[2:4]
        cb = terminator(ir, r2)
        acc = arguments(ir, r2)[2]
        rows(op) = [(target(ir, e), collect(arguments(ir, e))) for e in edges(ir, op)]
        # a jump that becomes a two-way branch takes new edge rows, leaving the others (in
        # a batch: the branch to the third block takes the second's dominance away)
        br1 = terminator(ir, regions(ir, cfg)[1])
        y, a = collect(arguments(ir, only(edges(ir, br1))))
        cb_rows = rows(cb)
        batch!(ir) do
            replace!(ir, br1, K_CONDBR, s.c; edges = ((entry(r2), (y, a)), (entry(r3), (y,))))
            @test rows(br1) == [(entry(r2), [y, a]), (entry(r3), [y])]
            @test rows(cb) == cb_rows && index_ok(ir)
            replace!(ir, br1, K_BR; edges = ((entry(r2), (y, a)),))
        end
        @test rows(br1) == [(entry(r2), [y, a])] && well_formed(ir)
        add = def(ir, only(arguments(ir, edges(ir, cb)[1]))).op
        replace!(ir, cb, K_BR; edges = ((entry(r4), (acc,)),))
        @test length(edges(ir, cb)) == 1 && target(ir, only(edges(ir, cb))) == entry(r4)
        @test collect(arguments(ir, only(edges(ir, cb)))) == [acc]
        @test nuses(ir, only(results(ir, add))) == 0 && index_ok(ir)
        replace!(ir, cb, K_CONDBR, s.c; edges = ((entry(r3), (s.x,)), (entry(r4), (acc,))))
        @test length(edges(ir, cb)) == 2 && well_formed(ir)
    end
end

@testset "replacing by values" begin
    for indexed in (false, true)
        ir, s = sample()
        indexed && uses(ir, s.x)
        yop = def(ir, s.y).op
        # the results' uses take the values, the operation goes
        @test replace!(ir, yop => (s.x,)) === nothing
        @test !isalive(ir, yop) && !isalive(ir, s.y) && nuses(ir, s.x) == 4 && well_formed(ir)
        @test nuses(ir, s.y) == 0
        # an edge argument is a use like any other
        cont = only(filter(o -> kind(ir, o) == RegionIR.K_CONTINUE, all_ops(ir)))
        next = def(ir, only(arguments(ir, only(edges(ir, cont))))).op
        i = only(arguments(ir, only(regions(ir, s.lp))))
        replace!(ir, next => (i,))
        @test collect(arguments(ir, only(edges(ir, cont)))) == [i] && well_formed(ir)
        # nor what is defined inside the operation, or a token naming what is inside it
        @test refused(() -> replace!(ir, s.lp => (i,)), ir)
        # several results at once, any operand
        p = RegionIR.insert!(ir, before(s.ifop), K_TEST_PAIR, s.x, s.x; types = (Int, Int))
        a, b = results(ir, p)
        u1 = RegionIR.insert!(ir, before(s.ifop), K_TEST_ADD, a, b; types = (Int,))
        @test refused(() -> replace!(ir, p => (b, Literal(3))), ir)     # erased with it
        @test refused(() -> replace!(ir, p => (s.x,)), ir)              # one per result
        @test refused(() -> replace!(ir, p => s.x), ir)
        @test refused(() -> replace!(ir, p => (s.x, Token(u1))), ir)    # no token
        ref = RegionIR.insert!(ir, before(u1), K_TEST_REF, Token(p))
        @test refused(() -> replace!(ir, p => (s.x, Literal(3))), ir)   # named by a token
        erase!(ir, ref)
        replace!(ir, p => (s.c, Literal(3)))
        @test collect(operands(ir, u1)) == [s.c, Literal(3)] && index_ok(ir)
        # an owner goes with what is nested in it, which nothing else may use
        inner = def(ir, only(operands(ir, terminator(ir, regions(ir, s.ifop)[1])))).op
        @test refused(() -> replace!(ir, s.ifop => (only(results(ir, inner)),)), ir)
        @test refused(() -> replace!(ir, terminator(ir, ROOT) => ()), ir)
        ref = RegionIR.insert!(ir, before(s.ifop), K_TEST_REF, Token(inner))
        @test refused(() -> replace!(ir, s.ifop => (s.x,)), ir)
        erase!(ir, ref)
        # (a token inside it that names something inside it goes with both)
        e1 = RegionIR.insert!(ir, before(inner), K_TEST_EFFECT, s.x)
        RegionIR.insert!(ir, before(inner), K_TEST_REF, Token(e1))
        replace!(ir, s.ifop => (s.x,))
        @test !isalive(ir, s.ifop) && !isalive(ir, inner) && well_formed(ir)
    end
end

@testset "signatures" begin
    # a loop carry: initializer, body argument and every back edge together
    ir, s = sample()
    body = only(regions(ir, s.lp))
    j = add_input!(ir, entry(body), Int; value = src -> src isa Op ? Literal(0) : s.x)
    @test arguments(ir, body)[2] == j
    @test length(operands(ir, s.lp)) == 2
    cont = only(filter(o -> kind(ir, o) == RegionIR.K_CONTINUE, all_ops(ir)))
    @test unpack(ir, RegionIR.all_words(ir, cont)[2]) == s.x
    @test well_formed(ir)
    RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(body), 2)])
    @test length(arguments(ir, body)) == 1 && length(operands(ir, s.lp)) == 1
    @test well_formed(ir)

    # a result of an if: one more value from each arm's yield
    r = add_input!(ir, completion(s.ifop), Int; value = src -> s.x)
    @test results(ir, s.ifop)[2] == r && well_formed(ir)
    # a used slot cannot go
    RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT, r)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(completion(s.ifop), 2)]), ir)

    # a throwing callback leaves everything as it was
    @test_throws ErrorException add_input!(ir, entry(body), Int;
                                           value = src -> src isa Op ? Literal(0) : error("no"))
    @test length(arguments(ir, body)) == 1 && well_formed(ir)
    # an if's arms are entered with nothing, and it has no edit for that
    @test refused(() -> add_input!(ir, entry(regions(ir, s.ifop)[1]), Int; value = src -> s.x), ir)
    # nor do the function's arguments change
    @test refused(() -> add_input!(ir, entry(ROOT), Int; value = src -> s.x), ir)
    # an owner with exactly one result cannot get a second
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    one = add!(b, EXT_ONE; types = (Int,), regions = 1)
    yield!(Builder(ir, only(regions(ir, one))), x)
    return!(b, only(results(ir, one)))
    verify(ir)
    @test refused(() -> add_input!(ir, completion(one), Int; value = src -> x), ir)
    # a foreign owner that can grow its entry, and shrinks by losing an operand
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    g = add!(b, EXT_GROW, x; regions = 1, region_args = ((Int,),))
    yield!(Builder(ir, only(regions(ir, g))))
    return!(b, x)
    verify(ir)
    body = only(regions(ir, g))
    add_input!(ir, entry(body), Int; value = src -> x)
    @test length(operands(ir, g)) == 2 && well_formed(ir)
    RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(body), 1)])
    @test length(operands(ir, g)) == 1 && length(arguments(ir, body)) == 1 && well_formed(ir)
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
    @test refused(() -> redirect!(ir, edges(ir, cb)[1], entry(r3), ()), ir)
    # growing the join's signature moves the condbr's words to a fresh range
    old = ir.op_opnd[cb.id]
    add_input!(ir, entry(r3), Int; value = src -> x)
    @test ir.op_opnd[cb.id] != old
    @test well_formed(ir)
    @test [o for o in RegionIR.arguments(ir, edges(ir, cb)[1])] == [x, x]
    # the words left behind are not uses
    @test nuses(ir, x) == 3
    RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(r3), 2)])
    @test well_formed(ir)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(r3), 1)]), ir)   # yielded
end

@testset "eager checks change nothing" begin
    ir, s = sample()
    uses(ir, s.x)                                   # with the index attached
    ret = terminator(ir, ROOT)
    @test refused(() -> RegionIR.insert!(ir, after(ret), K_TEST_EFFECT, s.x), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, Value(Int32(10_000))), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_ADD, s.x; types = (Int,)), ir)
    # operations with regions are built with a Builder
    @test refused(() -> RegionIR.insert!(ir, before(ret), RegionIR.K_BLOCK; regions = 1), ir)
    eff = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    @test refused(() -> move!(ir, eff, after(ret)), ir)
    # nor does a replacement change how many regions an operation owns
    @test refused(() -> replace!(ir, eff, RegionIR.K_BLOCK), ir)

    # a token may not name an erased operation, or the one being replaced
    @test refused(() -> replace!(ir, eff, K_TEST_REF, Token(eff); types = ()), ir)
    gone = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    erase!(ir, gone)
    @test refused(() -> replace!(ir, eff, K_TEST_REF, Token(gone); types = ()), ir)
    ref = RegionIR.insert!(ir, before(ret), K_TEST_REF, Token(eff))
    @test refused(() -> setoperand!(ir, Use(ref, 1), Token(gone)), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_REF, Token(gone)), ir)
    # a value replaced twice, or by one that does not exist
    @test refused(() -> replace_uses!(ir, s.y => s.x, s.y => s.x), ir)
    @test refused(() -> replace_uses!(ir, s.y => Value(Int32(10_000))), ir)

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
    @test [o for o in operands(ir, add)] == [q, p]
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
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(ROOT), 7)]), ir)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(RegionIR.function_exit, 1)]), ir)
    @test refused(() -> replace_uses!(ir, Value(Int32(999)) => s.x), ir)
    @test refused(() -> replace_uses!(ir, Value(Int32(0)) => s.x), ir)
    @test refused(() -> replace_uses!(ir, only(results(ir, gone)) => s.x), ir)
    @test refused(() -> setoperand!(ir, Use(ret, 5), s.x), ir)
    @test refused(() -> settype!(ir, only(results(ir, gone)), Int), ir)
    @test refused(() -> move!(ir, gone, before(ret)), ir)
    @test refused(() -> erase!(ir, gone), ir)
    # a loop erased together with its body, its result forwarded
    replace!(ir, s.lp => (s.z,))
    @test refused(() -> add_input!(ir, entry(body), Int; value = _ -> s.x), ir)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(body), 1)]), ir)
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

# What the primitives do not check is `verify`'s to find, right after the edit with the
# debug switch on.
@testset "what verify finds after an edit" begin
    has(problems, msg) = any(contains(msg), problems)
    ir, s = sample()
    # a value used where it is not visible, a loop's carry fed too few values
    yop = def(ir, s.y).op
    i = only(arguments(ir, only(regions(ir, s.lp))))
    @test has(problems_after(() -> setoperand!(ir, Use(yop, 1), i), ir), "not visible")
    ir, s = sample()
    @test has(problems_after(() -> replace!(ir, s.lp, K_LOOP, s.z, s.z), ir),
              "forwards 2 values")
    ir, s = sample()
    @test has(problems_after(() -> move!(ir, def(ir, s.y).op, before(terminator(ir, ROOT))), ir),
              "not visible")

    # a branch that no longer lets a definition dominate its use: b1 branches to b2,
    # which defines y and goes to b4, or to b3, which returns; b4 uses y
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
    @test has(problems_after(() -> replace_terminator!(ir, r3, K_BR; edges = ((entry(r4), ()),)), ir),
              "not visible")
    # b1 branches to b2 or b5, b5 to b2; b2 defines y and goes through b3 to b4, which
    # uses y: sending b5 to b3 instead leaves b4's immediate dominator (b3) as it was, but
    # b3's is now b1
    ir = IR([Bool, Int])
    c, x = arguments(ir, ROOT)
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[], Type[], Type[], Type[]]; types = (Int,)) do (b1, b2, b3, b4, b5), cfg
        r1, r2, r3, r4, r5 = regions(ir, cfg)
        condbr!(b1, c, r2 => (), r5 => ())
        y = value!(b2, K_TEST_ADD, x, Literal(1); type = Int)
        br!(b2, r3)
        br!(b3, r4)
        yield!(b4, y)
        br!(b5, r2)
    end
    return!(b, only(results(ir, cfg)))
    verify(ir)
    r3, r5 = regions(ir, cfg)[3], regions(ir, cfg)[5]
    @test has(problems_after(() -> redirect!(ir, only(edges(ir, terminator(ir, r5))), entry(r3), ()), ir),
              "not visible")

    # an operation's check that reads the explicit terminators inside it
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    ex = add!(b, EXT_EXITS; regions = 1)
    eb = Builder(ir, only(regions(ir, ex)))
    blk = block!(eb) do bb, _
        return!(bb, x)
    end
    yield!(eb)
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> erase!(ir, blk), ir), "nothing inside leaves it")
    # a check that reads the type of an operand given another one
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    a = value!(b, K_TEST_OPAQUE; type = Any)
    add!(b, EXT_NOT_BOOL, a)
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> settype!(ir, a, Bool), ir), "a Bool")
    # an attribute, an operand or a signature that changes what an owner allows inside
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    pk = add!(b, EXT_PICK, x; attributes = (; arm = 1), regions = 2, region_args = ((Int,), ()))
    yield!(Builder(ir, regions(ir, pk)[1]))
    yield!(Builder(ir, regions(ir, pk)[2]))
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> setattributes!(ir, pk; arm = 2), ir), "forwards 1 values")
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    ch = add!(b, EXT_CHOOSE, Literal(1), x; regions = 2, region_args = ((Int,), ()))
    yield!(Builder(ir, regions(ir, ch)[1]))
    yield!(Builder(ir, regions(ir, ch)[2]))
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> setoperand!(ir, Use(ch, 1), Literal(2)), ir), "forwards 1 values")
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
    @test has(problems_after(() -> setoperand!(ir, Use(rl, 1), Literal(false)), ir),
              "re-enter an enclosing loop")
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    al = add!(b, EXT_ARGLOOP, x, x; regions = 1, region_args = ((Int, Int),))
    body = only(regions(ir, al))
    bb = Builder(ir, body)
    blk = add!(bb, RegionIR.K_BLOCK; regions = 1)
    continue!(Builder(ir, only(regions(ir, blk))), body, arguments(ir, body)...)
    unreachable!(bb)
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(body), 2)]), ir),
              "re-enter an enclosing loop")
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    oe = add!(b, EXT_ODDEXIT, x; regions = 1, region_args = ((Int,),))
    yield!(Builder(ir, only(regions(ir, oe))))
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> add_input!(ir, entry(only(regions(ir, oe))), Int; value = src -> x), ir),
              "cannot yield")
    # the check of an operation an edit changes, inside an owner
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    g = add!(b, EXT_GROW, x; regions = 1, region_args = ((Int,),))
    gb = Builder(ir, only(regions(ir, g)))
    add!(gb, EXT_NEEDS_VALUE, x)
    yield!(gb)
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> replace_uses!(ir, x => Literal(0)), ir), "needs a value")
    # the checks of the operations feeding a new slot, and of its owner
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    blk = block!(b; types = (Int,)) do bb, _
        add!(bb, EXT_YIELD1, x)
    end
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> add_input!(ir, completion(blk), Int; value = src -> x), ir),
              "more than one value")
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    ints = add!(b, EXT_INTS; types = (Int,), regions = 1)
    yield!(Builder(ir, only(regions(ir, ints))), x)
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> add_input!(ir, completion(ints), Any; value = src -> x), ir),
              "not an Int")
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    cfg = cfg!(b, [Type[], Type[Int]]) do (b1, b2), cfg
        add!(b1, EXT_BR1; edges = ((entry(regions(ir, cfg)[2]), (x,)),))
        yield!(b2)
    end
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> add_input!(ir, entry(regions(ir, cfg)[2]), Int; value = src -> x), ir),
              "more than one value")
    # the growth of one of two targets an owner enters with the same operands
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    tw = add!(b, EXT_TWIN, x; regions = 2, region_args = ((Int,), (Int,)))
    yield!(Builder(ir, regions(ir, tw)[1]))
    yield!(Builder(ir, regions(ir, tw)[2]))
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> add_input!(ir, entry(regions(ir, tw)[1]), Int; value = src -> x), ir),
              "forwards 2 values")
end

# A layer whose question to a lift asks for uses: the use index it builds sees what the
# lift has taken out of the IR for a while.
struct UsesLayer end
RegionIR.aliasable(::UsesLayer, ir::IR, arg::Value, input::RegionIR.Operand) =
    (nuses(ir, arg); true)

@testset "a lift that builds the use index" begin
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    cfg!(b, [Type[Int]], x) do (b1,), cfg
        a = only(arguments(ir, only(regions(ir, cfg))))
        return!(b1, value!(b1, K_TEST_ADD, a, Literal(1); type = Int))
    end
    unreachable!(b)
    ir.ext = UsesLayer()
    verify(ir)
    RegionIR.lift_exits!(ir, first(ops(ir, ROOT)))
    @test well_formed(ir) && nuses(ir, x) == 1
end

@testset "the debug switch and batches" begin
    # with the switch on, the first edit that leaves the IR invalid throws, and the IR
    # stays as the edit left it
    Base.ScopedValues.with(RegionIR.DEBUG => true) do
        ir, s = sample()
        @test ir.debug
        yop = def(ir, s.y).op
        i = only(arguments(ir, only(regions(ir, s.lp))))
        @test_throws VerifierError setoperand!(ir, Use(yop, 1), i)
        @test operands(ir, yop)[1] == i
        # a batch waits until it is done: here, an edit in two steps
        ir, s = sample()
        yop = def(ir, s.y).op
        tmp = batch!(ir) do
            t = RegionIR.insert!(ir, after(yop), K_TEST_ADD, s.y, Literal(0); types = (Int,))
            setoperand!(ir, Use(yop, 1), only(results(ir, t)))      # invalid for now
            setoperand!(ir, Use(yop, 1), s.x)
            t
        end
        @test isalive(ir, tmp) && well_formed(ir)
        # batches nest; the outermost verifies, unless it throws
        @test_throws VerifierError batch!(ir) do
            batch!(ir) do
                setoperand!(ir, Use(yop, 1), i)
            end
            @test ir.depth == 1
        end
        @test ir.depth == 0
        setoperand!(ir, Use(yop, 1), s.x)
        @test_throws ErrorException batch!(ir) do
            setoperand!(ir, Use(yop, 1), i)
            error("abandoned")
        end
        @test ir.depth == 0 && operands(ir, yop)[1] == i
    end
    # building is not editing: a builder never verifies, even with the switch on
    Base.ScopedValues.with(RegionIR.DEBUG => true) do
        ir = IR([Int])
        b = Builder(ir)
        y = value!(b, K_TEST_ADD, only(arguments(ir, ROOT)), Literal(1); type = Int)
        block!(b) do bb, _
            yield!(bb)
        end
        return!(b, y)
        @test well_formed(ir)
        # a do-block helper whose region has no terminator is refused where it was built
        ir = IR([Int])
        @test_throws ArgumentError block!((body, blk) -> nothing, Builder(ir))
    end
    # an IR made with the switch off never verifies itself
    ir, s = unchecked(sample)
    @test !ir.debug
    i = only(arguments(ir, only(regions(ir, s.lp))))
    setoperand!(ir, Use(def(ir, s.y).op, 1), i)
    @test !isempty(verify(ir; throw = false))
    # the builder's unchecked path is not public
    @test_throws MethodError RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT,
                                              s.x; check = false)
end

@testset "random edit sequences" begin
    outcomes = Dict{Pair{Int, Symbol}, Int}()
    for seed in 1:80
        rng = Xoshiro(seed)
        ir, s = isodd(seed) ? sample() : sample_cfg()
        root = first(arguments(ir, ROOT))
        uses(ir, s.x)                            # attach the index
        for step in 1:60
            before = printed(ir)
            o = random_edit!(rng, ir, root)
            outcomes[o] = get(outcomes, o, 0) + 1
            if o.second != :applied && printed(ir) != before
                @error "seed $seed, step $step: $o changed the IR"
                @test false
                break
            end
            problems = verify(ir; throw = false)
            idx = RegionIR.check_useindex(ir)
            if !isempty(problems) || !isempty(idx)
                @error "seed $seed, step $step: $o" problems idx
                @test false
                break
            end
        end
        @test well_formed(ir)
    end
    # the sequences exercise every kind of edit
    @test all(k -> get(outcomes, k => :applied, 0) > 0, 1:10)
end

# The end of a lift rewrites the operand and result pools to hold only what live
# operations use (`compact!`): handles, operands and results are as before, and a use
# index, if there was one, still matches a scan (tokens included) and keeps up with later
# edits; an IR without one stays without.
@testset "compacting the pools" begin
    snapshot(ir) = [(op, kind(ir, op), collect(RegionIR.all_words(ir, op)), collect(results(ir, op)))
                    for op in all_ops(ir)]
    nlive(f, ir) = sum(id -> isalive(ir, Op(Int32(id))) ? length(f(ir, Op(Int32(id)))) : 0,
                       1:RegionIR.nops(ir))
    for seed in 1:12, warm in (false, true)
        rng = Xoshiro(seed)
        ir, s = isodd(seed) ? sample() : sample_cfg()
        root = first(arguments(ir, ROOT))
        uses(ir, root)
        eff = RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT, root)
        ref = RegionIR.insert!(ir, after(eff), K_TEST_REF, Token(eff))
        foreach(_ -> random_edit!(rng, ir, root), 1:40)
        # a live operation outside any region keeps its words and results
        loose = RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_ADD, root, root;
                                 types = (Int,))
        RegionIR.unlink!(ir, loose)
        warm || (ir.useindex = nothing)
        text, snap = printed(ir), [snapshot(ir); (loose, K_TEST_ADD, collect(RegionIR.all_words(ir, loose)), collect(results(ir, loose)))]
        vals = Value[v for (_, _, _, res) in snap for v in res]
        before_uses = warm ? [Set(uses(ir, v)) for v in vals] : nothing
        RegionIR.compact!(ir)
        @test printed(ir) == text &&
              [snapshot(ir); (loose, K_TEST_ADD, collect(RegionIR.all_words(ir, loose)), collect(results(ir, loose)))] == snap
        @test length(ir.operands) == nlive(RegionIR.all_words, ir)
        @test length(ir.results) == nlive(results, ir)
        @test (ir.useindex !== nothing) == warm
        if warm
            @test index_ok(ir) && [Set(uses(ir, v)) for v in vals] == before_uses
            @test RegionIR.token_uses(ir, eff) == (isalive(ir, ref) ? [Use(ref, 1)] : Use[])
            @test count(u -> u.op == loose, uses(ir, root)) == 2
        end
        for _ in 1:20
            random_edit!(rng, ir, root)
            @test well_formed(ir)
        end
        @test !warm || (ir.useindex !== nothing)
    end
end

@testset "facts are the editor's" begin
    # a constant reaches a call through a block argument; inference typed both
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1, 2], Any[1, 1]), Core.Const(1)),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), 1), Core.Const(2)),
                  (ReturnNode(SSAValue(4)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    parts(r) = (call = only(ops_of(r, K_JL_CALL)); (call, only(results(r, call))))

    # folding the block argument to the constant it is keeps the call's facts, but not
    # its call info, which rests on its operands
    r = IR(current_worlds(code))
    call, res = parts(r)
    @test lattice(r, res) === Core.Const(2) && known_constant(r, res) == Some(2)
    info = julia_info(r)
    info.info[call] = EditTestInfo()
    setoperand!(r, Use(call, 2), Literal(1))
    @test info.info[call] === CC.NoCallInfo()
    @test lattice(r, res) === Core.Const(2)
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[4] === Core.Const(2) && execute(back, true) == 2

    # a replacement keeps the result's id and the type it is given, and nothing inference
    # said about it or the call: here the same type, no longer the constant
    r = IR(current_worlds(code))
    call, res = parts(r)
    julia_info(r).info[call] = EditTestInfo()
    @test replace!(r, call, K_JL_CALL, GlobalRef(Base, :add_int),
                   operands(r, call)[2], Literal(2)) === call
    @test def(r, res) == ResultOf(call, 1) && type(r, res) === Int
    @test lattice(r, res) === Int && known_constant(r, res) === nothing
    @test julia_info(r).info[call] === CC.NoCallInfo()
    @test RegionIR.flags(r, call) == 0
    # ... nor the flags of a phi its result stood for
    info = julia_info(r)
    info.arg_flags[res] = UInt32(0x10)
    replace!(r, call, K_JL_CALL, (o for o in operands(r, call))...)
    @test !haskey(info.arg_flags, res)
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[4] === Int && execute(back, true) == 3

    # a type keeps what fits it and drops what does not, for good
    r = IR(current_worlds(code))
    call, res = parts(r)
    settype!(r, res, Int)
    @test lattice(r, res) === Core.Const(2)
    settype!(r, res, String)
    @test lattice(r, res) === String
    settype!(r, res, Any)
    @test lattice(r, res) === Any && known_constant(r, res) === nothing
    # ... also a function argument's; a type from another type system is any type
    ec = build_ir([(stmts = [(Expr(:call, GlobalRef(Core, :ifelse), Argument(2),
                                   GlobalRef(Base, :sin), GlobalRef(Base, :cos)), Core.Const(sin)),
                             (ReturnNode(SSAValue(1)), Any)], succs = Int[])],
                  Any[Tuple{}, Core.Const(true)])
    re = IR(current_worlds(ec))
    arg = arguments(re, ROOT)[2]
    settype!(re, arg, Bool)
    @test lattice(re, arg) === Core.Const(true) && CC.IRCode(re).argtypes[2] === Core.Const(true)
    v = only(results(re, only(ops_of(re, K_JL_CALL))))
    settype!(re, v, Val{:tile})
    @test lattice(re, v) === Val{:tile}

    # `IR_FLAG_UNUSED` is not a flag of the IR: import strips it, and export never sets
    # it, not even from an operation's flags, so a value an edit made used is not
    # exported as unused
    uc = build_ir([(stmts = [(Expr(:call, GlobalRef(Base, :add_int), Argument(2), 1), Int),
                             (ReturnNode(Argument(2)), Any)], succs = Int[])], Any[Tuple{}, Int])
    uc.stmts.flag[1] = UInt32(CC.IR_FLAGS_EFFECTS) | RegionIR.UNUSED_FLAG
    r = IR(current_worlds(uc))
    call = only(ops_of(r, K_JL_CALL))
    @test RegionIR.flags(r, call) & RegionIR.UNUSED_FLAG == 0
    @test CC.IRCode(r).stmts.flag[1] == CC.IR_FLAGS_EFFECTS
    ret = terminator(r, ROOT)
    ret = RegionIR.kind(r, ret) == RegionIR.K_RETURN ? ret :
          terminator(r, only(regions(r, first(ops(r, ROOT)))))
    setoperand!(r, Use(ret, 1), only(results(r, call)))
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.flag[1] & RegionIR.UNUSED_FLAG == 0 && execute(back, 5) == 6
    replace!(r, call, K_JL_CALL, (o for o in operands(r, call))...;
             flags = RegionIR.UNUSED_FLAG | UInt32(CC.IR_FLAGS_EFFECTS))
    @test CC.IRCode(r).stmts.flag[1] & RegionIR.UNUSED_FLAG == 0
    # ... nor from the flags of the phi a block argument stands for
    r = IR(current_worlds(code))
    v = only(arguments(r, regions(r, first(ops(r, ROOT)))[3]))
    julia_info(r).arg_flags[v] |= RegionIR.UNUSED_FLAG
    back = CC.IRCode(r)
    @test back.stmts.stmt[3] isa PhiNode && back.stmts.flag[3] & RegionIR.UNUSED_FLAG == 0
    # a replacement is not a terminator's type or `GotoNode`
    r = IR(current_worlds(uc))
    info = julia_info(r)
    ret = terminator(r, ROOT)
    ret = RegionIR.kind(r, ret) == RegionIR.K_RETURN ? ret :
          terminator(r, only(regions(r, first(ops(r, ROOT)))))
    info.stmt_type[ret] = Int
    info.goto[ret] = true
    replace!(r, ret, RegionIR.K_RETURN, (o for o in operands(r, ret))...;
             edges = ((RegionIR.function_exit, ()),))
    @test !haskey(info.stmt_type, ret) && !haskey(info.goto, ret)
end

end
