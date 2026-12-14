using Random
using RegionIR: IR, Op, Value, Region, Use, Edge, Slot, Literal, Absent, Token, Builder,
                add!, value!, if!, loop!, yield!, continue!, break!, return!, unreachable!,
                verify, ROOT, arguments, operands, results, regions, kind, ops, terminator,
                def, ResultOf, type, unpack, edges, target, entry, completion, signature,
                binding, incoming, before, after, at_start, uses, users, nuses,
                setoperand!, replace_uses!, replace!, erase!, move!, move_body!, redirect!,
                add_input!, settype!, setattributes!, batch!, walk, isalive, VerifierError,
                K_IF, K_LOOP, K_BLOCK, K_CFG, K_BR, K_CONDBR, K_YIELD

index_ok(ir) = isempty(RegionIR.check_useindex(ir))
well_formed(ir) = isempty(verify(ir; throw = false)) && index_ok(ir)
printed(ir) = sprint(show, MIME"text/plain"(), ir)

# A rejected edit must throw ArgumentError and leave the IR and use index unchanged.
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

# These custom operations exercise constraints supplied by a dialect.
const EXT_ONE = RegionIR.register_kind!(:ext, :one; results = 1, regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)]))
# Adding an argument to the body of `grow` requires a new operand.
const EXT_GROW = RegionIR.register_kind!(:ext, :grow; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# Both regions of `twin` share the same operands, so adding one affects both entries.
const EXT_TWIN = RegionIR.register_kind!(:ext, :twin; operands = [Symbol("init...")],
    regions = 2,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(r) for r in regions(ir, op)],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# The first operand selects the arm that receives the second operand.
const EXT_CHOOSE = RegionIR.register_kind!(:ext, :choose; operands = [:arm, :x], regions = 2,
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[operands(ir, op)[1].value])],
        entry_operands = (ir, op, t) -> [2],
        region_successors = (ir, op, r) -> [completion(op)]))
# The literal operand controls whether the body allows re-entry.
const EXT_RELOOP = RegionIR.register_kind!(:ext, :reloop; operands = [:again], regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 reentry = (ir, op) -> operands(ir, op)[1].value ?
                                                       [only(regions(ir, op))] : Region[]))
# Here an attribute selects the arm that receives x.
const EXT_PICK = RegionIR.register_kind!(:ext, :pick; operands = [:x], regions = 2,
    attributes = [:arm => Int],
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> [entry(regions(ir, op)[RegionIR.attributes(ir, op).arm])],
        entry_operands = (ir, op, t) -> [1],
        region_successors = (ir, op, r) -> [completion(op)]))
const EXT_NEEDS_VALUE = RegionIR.register_kind!(:ext, :needs_value; operands = [:x],
    check = (ir, op) -> operands(ir, op)[1] isa Value ? String[] : ["needs a value"])
# Re-entry depends on the number of body arguments.
const EXT_ARGLOOP = RegionIR.register_kind!(:ext, :argloop; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> [completion(op)],
                                 reentry = (ir, op) -> length(arguments(ir, only(regions(ir, op)))) >= 2 ?
                                                       [only(regions(ir, op))] : Region[],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
# The body may yield only when it has an odd number of arguments.
const EXT_ODDEXIT = RegionIR.register_kind!(:ext, :oddexit; operands = [Symbol("init...")],
    regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 entry_operands = (ir, op, t) -> 1:length(operands(ir, op)),
                                 region_successors = (ir, op, r) -> isodd(length(arguments(ir, r))) ?
                                                                    [completion(op)] : RegionIR.Target[],
                                 grow_entry = (ir, op, t, o) -> push!(collect(operands(ir, op)), o)))
const EXT_YIELD1 = RegionIR.register_kind!(:ext, :yield1; operands = [Symbol("values...")],
    terminator = RegionIR.OWNER_DIRECTED,
    check = (ir, op) -> length(operands(ir, op)) <= 1 ? String[] : ["yields more than one value"])
const EXT_NOT_BOOL = RegionIR.register_kind!(:ext, :not_bool; operands = [:x],
    check = (ir, op) -> RegionIR.operand_type(ir, operands(ir, op)[1]) === Bool ?
                        ["a Bool"] : String[])
# This check depends on the terminators nested inside the operation.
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
const EXT_INTS = RegionIR.register_kind!(:ext, :ints; results = -1, regions = 1,
    owner = RegionIR.RegionOwner(entry_successors = (ir, op) -> [entry(only(regions(ir, op)))],
                                 region_successors = (ir, op, r) -> [completion(op)]),
    check = (ir, op) -> all(v -> type(ir, v) === Int, results(ir, op)) ? String[] : ["a result is not an Int"])
const EXT_BR1 = RegionIR.register_kind!(:ext, :br1; terminator = RegionIR.EXPLICIT,
    edges = [RegionIR.EDGE_BLOCK],
    check = (ir, op) -> length(RegionIR.all_words(ir, op)) <= 1 ? String[] : ["passes more than one value"])

struct EditTestInfo <: CC.CallInfo end

# The loop starts at y * y or x and adds y while the counter is below 10.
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

# The back edge from block 3 to block 2 carries the counter and accumulator.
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

# Use the first function argument and literals as replacements so they are visible
# everywhere. Return the choice and its outcome. Skip edits that have no suitable target.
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
        if choice == 1
            anchor = rand(rng, live)
            RegionIR.insert!(ir, before(anchor), rand(rng, (K_TEST_ADD, K_TEST_MUL)),
                             pick(), pick(); types = (Int,))
        elseif choice == 2 && !isempty(plain)
            erase!(ir, rand(rng, plain))
        elseif choice == 3
            op = rand(rng, live)
            n = length(RegionIR.all_words(ir, op))
            n == 0 && return choice => :skipped
            k = rand(rng, 1:n)
            RegionIR.istoken(RegionIR.all_words(ir, op)[k]) && return choice => :skipped
            setoperand!(ir, Use(op, k), pick())
        elseif choice == 4  # move only operations with no users and no local dependencies
            movable = filter(plain) do op
                isempty(regions(ir, op)) && all(v -> nuses(ir, v) == 0, results(ir, op)) &&
                    all(o -> !(o isa Value) || o == root, operands(ir, op))
            end
            isempty(movable) && return choice => :skipped
            move!(ir, rand(rng, movable), before(rand(rng, live)))
        elseif choice == 5
            replace_uses!(ir, rand(rng, vals) => root)
        elseif choice == 6 && !isempty(plain)
            op = rand(rng, plain)
            kind(ir, op) in (K_TEST_ADD, K_TEST_MUL) || return choice => :skipped
            a = rand(rng, Bool) ? operands(ir, op)[1] : pick()
            replace!(ir, op, K_TEST_MUL, a, operands(ir, op)[2])
        elseif choice == 7  # add or remove a loop carry
            lps = filter(op -> kind(ir, op) == K_LOOP, live)
            isempty(lps) && return choice => :skipped
            body = only(regions(ir, rand(rng, lps)))
            args = arguments(ir, body)
            if rand(rng, Bool) || length(args) == 1
                add_input!(ir, entry(body), Int; value = src -> pick())
            else
                RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(body), length(args))])
            end
        elseif choice == 8  # change the arguments without changing the target
            brs = filter(op -> kind(ir, op) in (K_BR, K_CONDBR), live)
            isempty(brs) && return choice => :skipped
            e = rand(rng, edges(ir, rand(rng, brs)))
            t = target(ir, e)
            redirect!(ir, e, t, [pick() for _ in signature(ir, t)])
        elseif choice == 9  # add or remove a block argument
            cfgs = filter(op -> kind(ir, op) == K_CFG, live)
            isempty(cfgs) && return choice => :skipped
            r = rand(rng, regions(ir, rand(rng, cfgs)))
            args = arguments(ir, r)
            if rand(rng, Bool) || isempty(args)
                add_input!(ir, entry(r), Int; value = src -> pick())
            else
                RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(r), rand(rng, 1:length(args)))])
            end
        elseif choice == 10  # replace a loop and reuse its body
            lps = filter(op -> kind(ir, op) == K_LOOP, live)
            isempty(lps) && return choice => :skipped
            lp = rand(rng, lps)
            replace!(ir, lp, K_LOOP, (o for o in operands(ir, lp))...)
        else
            return choice => :skipped
        end
        return choice => :applied
    catch err
        err isa ArgumentError || rethrow()
        return choice => :refused
    end
end

@testset "editing" begin

@testset "use index" begin
    ir, s = sample()
    @test ir.useindex === nothing
    @test nuses(ir, s.y) == 3  # twice in y * y, once in i + y
    @test ir.useindex !== nothing
    mul = def(ir, first(results(ir, only(filter(o -> kind(ir, o) == K_TEST_MUL, all_ops(ir)))))).op
    # Each occurrence counts as a use. A user appears only once.
    @test count(u -> u.op == mul, uses(ir, s.y)) == 2
    @test count(==(mul), users(ir, s.y)) == 1
    brk = only(filter(o -> kind(ir, o) == RegionIR.K_BREAK, all_ops(ir)))
    i = only(arguments(ir, only(regions(ir, s.lp))))
    @test Use(brk, 1) in uses(ir, i)
    @test index_ok(ir)
    @test replace_uses!(ir, s.y => s.x) == 3
    @test nuses(ir, s.y) == 0 && well_formed(ir)
    @test operands(ir, mul) == [s.x, s.x]
    ir.useindex = nothing
    @test ir.useindex === nothing && nuses(ir, s.x) == 5 && index_ok(ir)
    # Even with many users, the order follows the first occurrence in the use index.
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
    @test refused(() -> erase!(ir, yop), ir)
    # A region must keep its single terminator throughout an edit.
    @test refused(() -> erase!(ir, terminator(ir, ROOT)), ir)
    @test refused(() -> RegionIR.insert!(ir, RegionIR.at_end(ROOT), RegionIR.K_UNREACHABLE), ir)
    @test refused(() -> RegionIR.insert!(ir, before(yop), RegionIR.K_UNREACHABLE), ir)
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    @test well_formed(ir)
    erase!(ir, eff)
    @test !isalive(ir, eff) && well_formed(ir)
    replace_uses!(ir, s.z => s.x)
    erase!(ir, s.ifop)
    @test !isalive(ir, s.ifop) && well_formed(ir)
    # An operation stays live while a token refers to it.
    ir, s = sample()
    eff = RegionIR.insert!(ir, after(def(ir, s.y).op), K_TEST_EFFECT, s.x)
    ref = RegionIR.insert!(ir, after(eff), K_TEST_REF, Token(eff))
    @test refused(() -> erase!(ir, eff), ir)
    erase!(ir, ref)
    erase!(ir, eff)
    @test well_formed(ir)
    # Erasure must detect external uses even before the first use query.
    for indexed in (false, true)
        ir, s = sample()
        indexed && nuses(ir, s.x)
        @test refused(() -> erase!(ir, s.ifop), ir)
    end
end

@testset "erasing with slots" begin
    # Removing the back edge's addition would still leave the condition and break using i.
    ir, s = sample()
    body = only(regions(ir, s.lp))
    inc = only(filter(o -> kind(ir, o) == K_TEST_ADD && RegionIR.parent(ir, o) != ROOT, all_ops(ir)))
    @test refused(() -> erase!(ir, inc), ir)
    @test refused(() -> erase!(ir, RegionIR.Op[]; inputs = [arguments(ir, body)[1]]), ir)
    @test refused(() -> erase!(ir, RegionIR.Op[]; inputs = [Literal(1)]), ir)
    @test refused(() -> RegionIR.erase_slots!(ir, [inc], [Slot(entry(body), 1)]), ir)
    # Function arguments and slots fed by fixed operands cannot be removed.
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
    # The owner already passes two values for a single argument.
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
    # Remove the additions feeding the second result through both break and yield.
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
    eff = RegionIR.insert!(ir, before(yop), K_TEST_EFFECT, s.x)
    move!(ir, yop, before(eff))
    @test def(ir, s.y) == ResultOf(yop, 1) && kind(ir, yop) == K_TEST_ADD
    @test first(ops(ir, ROOT)) == yop
    @test well_formed(ir)
    @test refused(() -> move!(ir, s.ifop, at_start(regions(ir, s.ifop)[1])), ir)
    @test refused(() -> move!(ir, eff, after(terminator(ir, ROOT))), ir)
    @test refused(() -> move!(ir, terminator(ir, ROOT), before(eff)), ir)
    # Moving the inner if outside the loop would invalidate its continue and break.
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
        # Hoist the multiplication while leaving the yield in its original region.
        @test move_body!(ir, then_r, before(s.ifop)) === nothing
        @test RegionIR.parent(ir, mul) == ROOT && RegionIR.next_op(ir, mul) == s.ifop
        @test RegionIR.prev_op(ir, mul) == prev
        @test RegionIR.location(ir, mul) == (Int32(3), Int32(0), Int32(0))
        @test collect(ops(ir, then_r)) == [terminator(ir, then_r)]
        @test well_formed(ir)
        @test move_body!(ir, then_r, before(s.ifop)) === nothing && well_formed(ir)
        body = only(regions(ir, s.lp))
        inner_if = only(filter(o -> kind(ir, o) == K_IF && RegionIR.parent(ir, o) == body, all_ops(ir)))
        @test refused(() -> move_body!(ir, body, at_start(regions(ir, inner_if)[1])), ir)
        @test refused(() -> move_body!(ir, body, before(inner_if)), ir)
        @test refused(() -> move_body!(ir, body, RegionIR.at_end(ROOT)), ir)
    end
    # The nested break must stay in the if, so even the preceding addition must stay put.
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
    # The operations must keep their relative order at all three insertion points.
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

# Signature edits and erasure need only search inside the owner for incoming edges.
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
    eff = RegionIR.insert!(ir, before(a), K_TEST_EFFECT, x)
    @test refused(() -> redirect!(ir, only(edges(ir, brk)), completion(eff), []), ir)
    @test refused(() -> redirect!(ir, only(edges(ir, brk)), entry(ROOT), [x, c]), ir)
    # Both the nested break and the yield still supply the block's result.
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
    # Replacing the if during a visit to its then arm must not skip the else arm.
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
    # Erasing the current operation skips its nested regions.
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
    @test refused(() -> setoperand!(ir, Use(yop, 1), Value(Int32(10_000))), ir)
    @test refused(() -> setoperand!(ir, Use(yop, 1), Token(yop)), ir)
    @test refused(() -> setoperand!(ir, Use(yop, 3), s.x), ir)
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
        # Keeping the result count preserves result handles and uses.
        @test replace!(ir, yop, K_TEST_MUL, s.x, Literal(2); types = (Integer,)) === yop
        @test kind(ir, yop) == K_TEST_MUL && collect(operands(ir, yop)) == [s.x, Literal(2)]
        @test def(ir, s.y) == ResultOf(yop, 1) && type(ir, s.y) === Integer
        @test RegionIR.next_op(ir, yop) == nxt && seen[yop] === :add
        @test RegionIR.location(ir, yop) == (Int32(7), Int32(0), Int32(0))
        @test nuses(ir, s.y) == 3 && well_formed(ir)
        # Changing the result count requires unused results and creates fresh handles.
        @test refused(() -> replace!(ir, yop, K_TEST_PAIR, s.x, s.x; types = (Int, Int)), ir)
        tmp = RegionIR.insert!(ir, before(yop), K_TEST_ADD, s.x, Literal(2); types = (Int,))
        old = only(results(ir, tmp))
        replace!(ir, tmp, K_TEST_PAIR, s.x, s.x; types = (Int, Int))
        @test !isalive(ir, old) && length(results(ir, tmp)) == 2 && well_formed(ir)
        # The replacement itself cannot use a result it removes.
        tmp2 = RegionIR.insert!(ir, before(yop), K_TEST_ADD, s.x, Literal(2); types = (Int,))
        @test refused(() -> replace!(ir, tmp2, K_TEST_EFFECT, only(results(ir, tmp2)); types = ()), ir)
        # The replacement keeps its regions and remains the target of nested breaks.
        body = only(regions(ir, s.lp))
        @test replace!(ir, s.lp, K_LOOP, s.c) === s.lp
        @test only(regions(ir, s.lp)) == body && RegionIR.owner(ir, body) == s.lp
        @test refused(() -> replace!(ir, s.lp, K_TEST_ADD, s.z, s.z), ir)
        brk = only(filter(o -> kind(ir, o) == RegionIR.K_BREAK, all_ops(ir)))
        @test target(ir, only(edges(ir, brk))) == completion(s.lp)
        replace!(ir, s.lp, K_LOOP, s.z)
        @test well_formed(ir)
        # A try can reuse two arms as its body and handler. Four regions exceed its limit.
        @test replace!(ir, s.ifop, RegionIR.K_TRY; types = (Int,)) === s.ifop
        @test length(regions(ir, s.ifop)) == 2 && well_formed(ir)
        cir, _ = sample_cfg()
        cfg = first(all_ops(cir))
        @test refused(() -> replace!(cir, cfg, RegionIR.K_TRY; types = (Int,)), cir)
        # A token can prevent replacement even from inside a region the operation owns.
        ref = RegionIR.insert!(ir, before(yop), K_TEST_REF, Token(tmp))
        @test refused(() -> replace!(ir, tmp, K_TEST_PAIR, s.x, Literal(1); types = (Int, Int)), ir)
        erase!(ir, ref)
        ref = RegionIR.insert!(ir, at_start(body), K_TEST_REF, Token(s.lp))
        @test refused(() -> replace!(ir, s.lp, K_LOOP, s.x), ir)
        erase!(ir, ref)
        ret = terminator(ir, ROOT)
        @test refused(() -> replace!(ir, ret, RegionIR.K_RETURN, s.x;
                                     edges = ((RegionIR.function_exit, (s.x,)),)), ir)
        @test refused(() -> replace!(ir, ret, RegionIR.K_BREAK; edges = ((completion(ret), ()),)), ir)
        @test refused(() -> replace!(ir, ret, RegionIR.K_BREAK; edges = ((completion(yop), ()),)), ir)
        @test refused(() -> replace!(ir, ret, K_TEST_ADD, s.x, s.x; types = (Int,)), ir)
        # Replacing a terminator can remove or add edges.
        @test replace!(ir, ret, RegionIR.K_UNREACHABLE) === ret
        @test isempty(edges(ir, ret)) && well_formed(ir)
        @test replace!(ir, ret, RegionIR.K_RETURN, s.x;
                       edges = ((RegionIR.function_exit, ()),)) === ret
        @test length(edges(ir, ret)) == 1 && well_formed(ir)
        ir, s = sample_cfg()
        indexed && uses(ir, s.x)
        cfg = first(ops(ir, ROOT))
        r2, r3, r4 = regions(ir, cfg)[2:4]
        cb = terminator(ir, r2)
        acc = arguments(ir, r2)[2]
        rows(op) = [(target(ir, e), collect(arguments(ir, e))) for e in edges(ir, op)]
        # Adding an edge must leave the other branch's rows intact. Use a batch because the
        # temporary edge to block 3 bypasses a definition in block 2.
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
        @test replace!(ir, yop => (s.x,)) === nothing
        @test !isalive(ir, yop) && !isalive(ir, s.y) && nuses(ir, s.x) == 4 && well_formed(ir)
        @test nuses(ir, s.y) == 0
        # Replacements also update edge arguments.
        cont = only(filter(o -> kind(ir, o) == RegionIR.K_CONTINUE, all_ops(ir)))
        next = def(ir, only(arguments(ir, only(edges(ir, cont))))).op
        i = only(arguments(ir, only(regions(ir, s.lp))))
        replace!(ir, next => (i,))
        @test collect(arguments(ir, only(edges(ir, cont)))) == [i] && well_formed(ir)
        # Erasing the loop would invalidate its body argument.
        @test refused(() -> replace!(ir, s.lp => (i,)), ir)
        p = RegionIR.insert!(ir, before(s.ifop), K_TEST_PAIR, s.x, s.x; types = (Int, Int))
        a, b = results(ir, p)
        u1 = RegionIR.insert!(ir, before(s.ifop), K_TEST_ADD, a, b; types = (Int,))
        @test refused(() -> replace!(ir, p => (b, Literal(3))), ir)  # b would be erased
        @test refused(() -> replace!(ir, p => (s.x,)), ir)  # missing second result
        @test refused(() -> replace!(ir, p => s.x), ir)
        @test refused(() -> replace!(ir, p => (s.x, Token(u1))), ir)  # tokens cannot replace values
        ref = RegionIR.insert!(ir, before(u1), K_TEST_REF, Token(p))
        @test refused(() -> replace!(ir, p => (s.x, Literal(3))), ir)  # a token names p
        erase!(ir, ref)
        replace!(ir, p => (s.c, Literal(3)))
        @test collect(operands(ir, u1)) == [s.c, Literal(3)] && index_ok(ir)
        # External references to nested definitions prevent removal of the owner.
        inner = def(ir, only(operands(ir, terminator(ir, regions(ir, s.ifop)[1])))).op
        @test refused(() -> replace!(ir, s.ifop => (only(results(ir, inner)),)), ir)
        @test refused(() -> replace!(ir, terminator(ir, ROOT) => ()), ir)
        ref = RegionIR.insert!(ir, before(s.ifop), K_TEST_REF, Token(inner))
        @test refused(() -> replace!(ir, s.ifop => (s.x,)), ir)
        erase!(ir, ref)
        # An internal token and its target can disappear together.
        e1 = RegionIR.insert!(ir, before(inner), K_TEST_EFFECT, s.x)
        RegionIR.insert!(ir, before(inner), K_TEST_REF, Token(e1))
        replace!(ir, s.ifop => (s.x,))
        @test !isalive(ir, s.ifop) && !isalive(ir, inner) && well_formed(ir)
    end
end

@testset "signatures" begin
    # A new loop carry needs an initializer, a body argument and a value on every back edge.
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

    # Both arms must yield the additional result.
    r = add_input!(ir, completion(s.ifop), Int; value = src -> s.x)
    @test results(ir, s.ifop)[2] == r && well_formed(ir)
    RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT, r)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(completion(s.ifop), 2)]), ir)

    # Failure on the back edge must leave the initializer and body unchanged.
    @test_throws ErrorException add_input!(ir, entry(body), Int;
                                           value = src -> src isa Op ? Literal(0) : error("no"))
    @test length(arguments(ir, body)) == 1 && well_formed(ir)
    # The arms of an if and the function entry have fixed signatures.
    @test refused(() -> add_input!(ir, entry(regions(ir, s.ifop)[1]), Int; value = src -> s.x), ir)
    @test refused(() -> add_input!(ir, entry(ROOT), Int; value = src -> s.x), ir)
    # This custom operation has a fixed result count.
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    one = add!(b, EXT_ONE; types = (Int,), regions = 1)
    yield!(Builder(ir, only(regions(ir, one))), x)
    return!(b, only(results(ir, one)))
    verify(ir)
    @test refused(() -> add_input!(ir, completion(one), Int; value = src -> x), ir)
    # The owner's operands and the body's arguments must grow and shrink together.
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
    # Both edges initially target block 3. Redirect just the second edge to block 2.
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
    redirect!(ir, edges(ir, cb)[2], entry(r2), ())
    @test target(ir, edges(ir, cb)[2]) == entry(r2) && well_formed(ir)
    @test refused(() -> redirect!(ir, edges(ir, cb)[1], entry(r3), ()), ir)
    # Adding an argument moves the branch operands to a fresh range in the pool.
    old = ir.op_opnd[cb.id]
    add_input!(ir, entry(r3), Int; value = src -> x)
    @test ir.op_opnd[cb.id] != old
    @test well_formed(ir)
    @test [o for o in RegionIR.arguments(ir, edges(ir, cb)[1])] == [x, x]
    # The use index must ignore the old range.
    @test nuses(ir, x) == 3
    RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(r3), 2)])
    @test well_formed(ir)
    @test refused(() -> RegionIR.erase_slots!(ir, RegionIR.Op[], [Slot(entry(r3), 1)]), ir)   # yielded
end

@testset "eager checks change nothing" begin
    ir, s = sample()
    uses(ir, s.x)  # build the use index
    ret = terminator(ir, ROOT)
    @test refused(() -> RegionIR.insert!(ir, after(ret), K_TEST_EFFECT, s.x), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, Value(Int32(10_000))), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_ADD, s.x; types = (Int,)), ir)
    # Only a builder can create an operation with regions.
    @test refused(() -> RegionIR.insert!(ir, before(ret), RegionIR.K_BLOCK; regions = 1), ir)
    eff = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    @test refused(() -> move!(ir, eff, after(ret)), ir)
    @test refused(() -> replace!(ir, eff, RegionIR.K_BLOCK), ir)

    # The replacement cannot refer to itself or an erased operation through a token.
    @test refused(() -> replace!(ir, eff, K_TEST_REF, Token(eff); types = ()), ir)
    gone = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    erase!(ir, gone)
    @test refused(() -> replace!(ir, eff, K_TEST_REF, Token(gone); types = ()), ir)
    ref = RegionIR.insert!(ir, before(ret), K_TEST_REF, Token(eff))
    @test refused(() -> setoperand!(ir, Use(ref, 1), Token(gone)), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_REF, Token(gone)), ir)
    @test refused(() -> replace_uses!(ir, s.y => s.x, s.y => s.x), ir)
    @test refused(() -> replace_uses!(ir, s.y => Value(Int32(10_000))), ir)

    # Inject a stale token use to check that the index validator catches it.
    RegionIR.useindex!(ir).tokens[gone.id] = Int32[1]
    @test !index_ok(ir)

    # Simultaneous replacements can swap two values.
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
    # Replacing the loop with its initializer invalidates both the loop and its body.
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

    ir, s = sample()
    ret = terminator(ir, ROOT)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x; flags = 1.0), ir)
    @test refused(() -> RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x;
                                         attributes = 1), ir)
    eff = RegionIR.insert!(ir, before(ret), K_TEST_EFFECT, s.x)
    @test refused(() -> replace!(ir, eff, K_TEST_EFFECT, s.x; attributes = 1), ir)
end

# Debug mode runs the verifier after edits to catch errors beyond the eager checks.
@testset "what verify finds after an edit" begin
    has(problems, msg) = any(contains(msg), problems)
    ir, s = sample()
    yop = def(ir, s.y).op
    i = only(arguments(ir, only(regions(ir, s.lp))))
    @test has(problems_after(() -> setoperand!(ir, Use(yop, 1), i), ir), "not visible")
    ir, s = sample()
    @test has(problems_after(() -> replace!(ir, s.lp, K_LOOP, s.z, s.z), ir),
              "forwards 2 values")
    ir, s = sample()
    @test has(problems_after(() -> move!(ir, def(ir, s.y).op, before(terminator(ir, ROOT))), ir),
              "not visible")

    # Replacing the return in block 3 with a branch to block 4 bypasses the definition of y.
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
    @test has(problems_after(() -> replace!(ir, terminator(ir, r3), K_BR; edges = ((entry(r4), ()),)), ir),
              "not visible")
    # Redirecting block 5 to block 3 bypasses the definition of y in block 2. Block 3 still
    # immediately dominates the use in block 4, but its own immediate dominator changes.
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

    # Erasing the nested block removes the only explicit terminator inside the owner.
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
    # Changing the producer's result type can invalidate a user's operand.
    ir = IR([Int])
    x = only(arguments(ir, ROOT))
    b = Builder(ir)
    a = value!(b, K_TEST_OPAQUE; type = Any)
    add!(b, EXT_NOT_BOOL, a)
    return!(b, x)
    verify(ir)
    @test has(problems_after(() -> settype!(ir, a, Bool), ir), "a Bool")
    # An owner's control flow can depend on attributes, operands or the body signature.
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
    # A substitution can violate a nested operation's operand constraints.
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
    # A new slot can invalidate the owner or any terminator that feeds it.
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
    # Growing one entry also changes the operands forwarded to the other region.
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

# Force the lift to build its use index while some operations are temporarily detached.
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
    # Debug verification runs after the edit. A failure leaves the change in place.
    Base.ScopedValues.with(RegionIR.DEBUG => true) do
        ir, s = sample()
        @test ir.debug
        yop = def(ir, s.y).op
        i = only(arguments(ir, only(regions(ir, s.lp))))
        @test_throws VerifierError setoperand!(ir, Use(yop, 1), i)
        @test operands(ir, yop)[1] == i
        # A batch can repair a temporary violation before verification.
        ir, s = sample()
        yop = def(ir, s.y).op
        tmp = batch!(ir) do
            t = RegionIR.insert!(ir, after(yop), K_TEST_ADD, s.y, Literal(0); types = (Int,))
            setoperand!(ir, Use(yop, 1), only(results(ir, t)))      # invalid for now
            setoperand!(ir, Use(yop, 1), s.x)
            t
        end
        @test isalive(ir, tmp) && well_formed(ir)
        # Only the outermost batch verifies, and only on normal return.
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
    # A builder can work with incomplete IR even in debug mode.
    Base.ScopedValues.with(RegionIR.DEBUG => true) do
        ir = IR([Int])
        b = Builder(ir)
        y = value!(b, K_TEST_ADD, only(arguments(ir, ROOT)), Literal(1); type = Int)
        block!(b) do bb, _
            yield!(bb)
        end
        return!(b, y)
        @test well_formed(ir)
        # The do-block helper still checks for a terminator.
        ir = IR([Int])
        @test_throws ArgumentError block!((body, blk) -> nothing, Builder(ir))
    end
    # Each IR captures the debug setting at construction.
    ir, s = unchecked(sample)
    @test !ir.debug
    i = only(arguments(ir, only(regions(ir, s.lp))))
    setoperand!(ir, Use(def(ir, s.y).op, 1), i)
    @test !isempty(verify(ir; throw = false))
    @test_throws MethodError RegionIR.insert!(ir, before(terminator(ir, ROOT)), K_TEST_EFFECT,
                                              s.x; check = false)
end

@testset "random edit sequences" begin
    outcomes = Dict{Pair{Int, Symbol}, Int}()
    for seed in 1:80
        rng = Xoshiro(seed)
        ir, s = isodd(seed) ? sample() : sample_cfg()
        root = first(arguments(ir, ROOT))
        uses(ir, s.x)  # build the use index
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
    @test all(k -> get(outcomes, k => :applied, 0) > 0, 1:10)
end

# Compaction preserves live handles. It updates the use index only if one exists.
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
        # A detached operation remains live and must retain its operands and results.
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
    # Inference knows the values of both the block argument and the call that uses it.
    code = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1, 2], Any[1, 1]), Core.Const(1)),
                  (Expr(:call, GlobalRef(Base, :add_int), SSAValue(3), 1), Core.Const(2)),
                  (ReturnNode(SSAValue(4)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(code)
    parts(r) = (call = only(ops_of(r, K_JL_CALL)); (call, only(results(r, call))))

    # Folding the block argument to its constant preserves the call result. Changing an
    # operand invalidates the call info.
    r = IR(current_worlds(code))
    call, res = parts(r)
    @test lattice(r, res) === Core.Const(2) && something(known_constant(r, res)) === 2
    info = julia_info(r)
    info.info[call] = EditTestInfo()
    setoperand!(r, Use(call, 2), Literal(1))
    @test info.info[call] === CC.NoCallInfo()
    @test lattice(r, res) === Core.Const(2)
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[4] === Core.Const(2) && execute(back, true) == 2

    # Replacing the call preserves the result handle and type but clears the inferred
    # constant, call info and flags.
    r = IR(current_worlds(code))
    call, res = parts(r)
    julia_info(r).info[call] = EditTestInfo()
    @test replace!(r, call, K_JL_CALL, GlobalRef(Base, :add_int),
                   operands(r, call)[2], Literal(2)) === call
    @test def(r, res) == ResultOf(call, 1) && type(r, res) === Int
    @test lattice(r, res) === Int && known_constant(r, res) === nothing
    @test julia_info(r).info[call] === CC.NoCallInfo()
    @test RegionIR.flags(r, call) == 0
    # Replacement also clears any phi flags associated with the result.
    info = julia_info(r)
    info.arg_flags[res] = UInt32(0x10)
    replace!(r, call, K_JL_CALL, (o for o in operands(r, call))...)
    @test !haskey(info.arg_flags, res)
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[4] === Int && execute(back, true) == 3

    # Both inputs change from 1 to 5. The old constant still fits the type. The pass must
    # clear it and the phi flags with `redefined!`, then update the user's facts.
    r = IR(current_worlds(code))
    call, res = parts(r)
    v = only(arguments(r, regions(r, first(ops(r, ROOT)))[3]))
    for tr in RegionIR.incoming(r, RegionIR.entry(regions(r, first(ops(r, ROOT)))[3])),
        (w, u) in RegionIR.bindings(r, tr)
        setoperand!(r, u, Literal(5))
    end
    settype!(r, v, Int)
    @test lattice(r, v) === Core.Const(1) && something(known_constant(r, v)) === 1
    @test haskey(julia_info(r).arg_flags, v)
    @test RegionIR.redefined!(r, v) === v
    @test type(r, v) === Int && lattice(r, v) === Int && known_constant(r, v) === nothing
    @test !haskey(julia_info(r).arg_flags, v)
    @test lattice(r, res) === Core.Const(2)
    replace!(r, call, K_JL_CALL, (o for o in operands(r, call))...; types = (Int,))
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test back.stmts.type[3] === Int && execute(back, true) == 6

    # Widening the type cannot recover a constant discarded by an earlier type change.
    r = IR(current_worlds(code))
    call, res = parts(r)
    settype!(r, res, Int)
    @test lattice(r, res) === Core.Const(2)
    settype!(r, res, String)
    @test lattice(r, res) === String
    settype!(r, res, Any)
    @test lattice(r, res) === Any && known_constant(r, res) === nothing
    # Compatible facts also survive type changes on function arguments.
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

    # An edit can introduce a use of a previously unused value. Strip `IR_FLAG_UNUSED` on
    # import and export, even if an edit explicitly sets it.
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
    # Export must also strip the unused flag from reconstructed phi nodes.
    r = IR(current_worlds(code))
    v = only(arguments(r, regions(r, first(ops(r, ROOT)))[3]))
    julia_info(r).arg_flags[v] |= RegionIR.UNUSED_FLAG
    back = CC.IRCode(r)
    @test back.stmts.stmt[3] isa PhiNode && back.stmts.flag[3] & RegionIR.UNUSED_FLAG == 0
    # A replacement terminator must discard the imported statement type and goto marker.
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
