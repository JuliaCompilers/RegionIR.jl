# CSE and LICM (src/passes/cse.jl, licm.jl) over kinds that describe their effects, and
# the effects themselves.

using RegionIR: cse!, licm!, effects, speculatable, interferes, Builder, value!, add!, if!,
                loop!, yield!, continue!, break!, return!, unreachable!, ROOT, results,
                operands, regions, register_kind!, Literal, isalive, verify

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

# Bindings the tests of constant bindings read, in a module of their own: constants (one
# of a mutable object), a typed global, a deprecated constant, and names defined,
# redefined and deprecated as the tests go.
module MTB
const scale = 3
const table = [10, 20, 30]
global counter::Int = 0
const dep = 5
const alias_target = 7
const dep_identical = Core.:(===)
const k = 2                     # redefined by a test
mt_redef(x::Int, n::Int) = (t = 0; for i in 1:n; t += x * k + i; end; t)
const flagged = 1               # deprecated in a world after its definition, then not
const nothing_const = nothing
global unassigned::Nothing      # typed as a singleton, never assigned
end
Base.deprecate(MTB, :dep)
Base.deprecate(MTB, :dep_identical)
const MT_DEFINED = Base.get_world_counter()
Base.deprecate(MTB, :flagged)
const MT_DEPRECATED = Base.get_world_counter()
Base.deprecate(MTB, :flagged, 0)       # (Julia 1.12 keeps the deprecation)
const MT_RESTORED = Base.get_world_counter()

# Whether binding `g` is data in `ir` (interned if it was not).
mt_data(ir, g::GlobalRef) = RegionIR.evaluation(ir, RegionIR.intern_binding!(ir, g)) === nothing

# An IR of the Julia layer with the given worlds (a `WorldRange`, or `nothing`).
function mt_julia_ir(worlds)
    ir = RegionIR.IR(Any[Tuple{}])
    ir.ext = fresh_info(Any[Tuple{}])
    ir.ext.valid_worlds = worlds
    return ir
end
mt_worlds(a, b) = @static VERSION >= v"1.12-" ? CC.WorldRange(a, b) : nothing

# a pure computation with an attribute
const MT_ATTR = register_kind!(:mt, :attr; operands = [Symbol("x...")], results = 1,
                               attributes = [:a => Any], summary = MT_PURE)
mt_ops(ir) = (out = RegionIR.Op[]; RegionIR.walk(op -> push!(out, op), ir); out)
mt_count(ir, k) = count(op -> RegionIR.kind(ir, op) == k, mt_ops(ir))
# Whether `op` is inside a loop.
function mt_in_loop(ir, op)
    r = RegionIR.parent(ir, op)
    while (o = RegionIR.owner(ir, r)) !== nothing
        RegionIR.kind(ir, o) in (RegionIR.K_LOOP, RegionIR.K_SCF_FOR, RegionIR.K_SCF_WHILE) && return true
        r = RegionIR.parent(ir, o)
    end
    return false
end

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
        add!(b, K_TEST_REF, RegionIR.Token(RegionIR.def(ir, twin).op))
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
    # where it runs (a binding that is not data)
    for (f, arg, yes) in ((Literal(===), Literal(1), true),
                          (Literal(===), Literal(Expr(:static_parameter, 1)), false),
                          (Literal(===), GlobalRef(@__MODULE__, :mt_global), false),
                          (GlobalRef(Core, :(===)), Literal(1), true),
                          (GlobalRef(MTB, :dep_identical), Literal(1), false),
                          (Literal(===), GlobalRef(MTB, :scale), true),
                          (Literal(===), GlobalRef(MTB, :undefined_name), false))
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

# a loop whose body computes the same size twice
mt_sizes(s::String, n::Int) = (t = 0; for i in 1:n; t += sizeof(s) * i + sizeof(s); end; t)

@testset "effects" begin
    # on a bare IR: a constant summary answers for the action, and reading a binding
    # operand adds to it: not removable (the global may be undefined), not speculatable,
    # a read, which tokens do not order
    g = GlobalRef(@__MODULE__, :mt_global)
    local ops
    ir = mt_ir() do ir, b, (x,)
        ops = [RegionIR.def(ir, value!(b, k, x, a; type = Int)).op
               for (k, a) in ((MT_F, Literal(1)), (MT_F, g), (MT_LOAD, g), (MT_OLOAD, g),
                              (MT_OLOAD, x), (MT_STORE, g))]
        return!(b, g)
    end
    @test effects(ir, ops[1]) == MT_PURE
    @test effects(ir, ops[2]) ==
          (; removable = false, speculatable = false, repeatable = true, memory = :read)
    @test effects(ir, ops[3]).memory === :read && !speculatable(ir, ops[3])
    @test effects(ir, ops[4]).memory === :write && effects(ir, ops[5]).memory === :ordered
    @test interferes(ir, ops[4], ops[5]) && !interferes(ir, ops[5], ops[5])
    @test effects(ir, ops[6]).memory === :write
    @test effects(ir, RegionIR.terminator(ir, ROOT)).memory === :read
    @test_throws ArgumentError effects(ir, RegionIR.Op(1000))
    # a constant summary is read as registered, whatever the types it was written with
    k = register_kind!(:mt, :loose; results = 1,
                       summary = NamedTuple{(:removable, :speculatable, :repeatable, :memory),
                                            Tuple{Bool, Bool, Bool, Any}}((true, true, true, :none)))
    ir = mt_ir() do ir, b, (x,)
        return!(b, value!(b, k; type = Int))
    end
    @test effects(ir, RegionIR.def(ir, operands(ir, RegionIR.terminator(ir, ROOT))[1]).op) ==
          MT_PURE

    # a Julia statement's summary answers for its whole evaluation: inference's flags
    # prove a call through a deprecated binding removable (on Julia 1.11, whose inference
    # ignores deprecation), which `effects` keeps; a binding that is data is a literal; an
    # expression among its operands is run where it runs, and could do anything
    flags = UInt32(CC.IR_FLAGS_REMOVABLE | CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_TERMINATES)
    local calls
    ir = mt_ir() do ir, b, (x,)
        calls = [RegionIR.def(ir, value!(b, RegionIR.K_JL_CALL, f, x, arg; type = Bool,
                                         flags)).op
                 for (f, arg) in ((Literal(===), Literal(1)), (GlobalRef(MTB, :dep_identical), Literal(1)),
                                  (Literal(===), Literal(Expr(:static_parameter, 1))),
                                  (GlobalRef(Core, :(===)), Literal(1)))]
        return!(b, x)
    end
    ir.ext = fresh_info(Any[Tuple{}])
    @test effects(ir, calls[1]) ==
          (; removable = true, speculatable = true, repeatable = true, memory = :none)
    @test effects(ir, calls[2]) ==
          (; removable = true, speculatable = false, repeatable = true, memory = :read)
    @test effects(ir, calls[3]) ==
          (; removable = true, speculatable = false, repeatable = false, memory = :write)
    @test effects(ir, calls[4]) == effects(ir, calls[1])
    # a summary given as a constant: a binding that is data adds nothing, one that is not
    # makes the operation a read that may throw (where the IR has no Julia layer, every
    # binding is one)
    local pure
    ir = mt_ir() do ir, b, (x,)
        pure = [RegionIR.def(ir, value!(b, MT_F, x, g; type = Int)).op
                for g in (GlobalRef(MTB, :scale), GlobalRef(MTB, :undefined_name))]
        return!(b, x)
    end
    read = (; removable = false, speculatable = false, repeatable = true, memory = :read)
    @test effects(ir, pure[1]) == effects(ir, pure[2]) == read
    ir.ext = fresh_info(Any[Tuple{}])
    @test effects(ir, pure[1]) == MT_PURE && effects(ir, pure[2]) == read
    # ... as does one that only checks it is given a `Bool`
    local check
    ir = mt_ir() do ir, b, (x,)
        check = RegionIR.def(ir, value!(b, RegionIR.K_JL_CHECK_BOOL,
                                        Literal(Expr(:static_parameter, 1)); type = Bool)).op
        return!(b, x)
    end
    ir.ext = fresh_info(Any[Tuple{}])
    @test effects(ir, check) ==
          (; removable = false, speculatable = false, repeatable = false, memory = :write)

    # on imported Julia IR: the two sizes are one, whether Julia names `sizeof` by the
    # function (1.12 on) or by its binding in `Core`, a constant; nothing moves, since
    # `sizeof` is not total and the arithmetic on it is not invariant
    for profile in (:exits, :single_exit)
        ir, _ = only(RegionIR.code_structured(mt_sizes, Tuple{String, Int}; profile))
        sizes = count(op -> RegionIR.kind(ir, op) == RegionIR.K_JL_CALL &&
                            RegionIR.callee(ir, op) == Some(Core.sizeof),
                      (out = RegionIR.Op[]; RegionIR.walk(op -> push!(out, op), ir); out))
        @test cse!(ir) == max(sizes - 1, 0)
        @test licm!(ir) == 0
        @test isempty(verify(ir; throw = false))
        @test runs_as(mt_sizes, ir, [("ab", 0), ("abc", 4)])
    end
    # a `pi` stays where it is: its refinement rests on where it runs
    local p
    ir = mt_ir(Any[Any]) do ir, b, (x,)
        lp = loop!(b; types = (Int,)) do body, _, lp
            v = value!(body, RegionIR.K_JL_PI, x; type = Int, attributes = (; type = Int))
            p = RegionIR.def(ir, v).op
            break!(body, lp, v)
        end
        return!(b, only(results(ir, lp)))
    end
    ir.ext = fresh_info(Any[Any])
    @test !speculatable(ir, p) && effects(ir, p).memory === :none
    @test licm!(ir) == 0
end
@testset "constant bindings" begin
    w = Base.get_world_counter()
    ir = mt_julia_ir(mt_worlds(w, w))
    # data: a constant, read silently, the same object in every world of the IR; a
    # constant array is the same array (what reads its elements do is their own)
    for name in (:scale, :table)
        @test mt_data(ir, GlobalRef(MTB, name))
    end
    @test known_constant(ir, GlobalRef(MTB, :table)) == Some(MTB.table)
    @test mt_data(ir, GlobalRef(Base, :add_int)) && mt_data(ir, GlobalRef(Core, :(===)))
    # not data: a typed global (it may change), an undefined name, a deprecated constant
    # (its read warns, or throws under `--depwarn=error`), whose value is still known
    @test !mt_data(ir, GlobalRef(MTB, :counter))
    @test !mt_data(ir, GlobalRef(MTB, :undefined_name))
    @test !mt_data(ir, GlobalRef(MTB, :dep)) && known_constant(ir, GlobalRef(MTB, :dep)) == Some(5)
    # `nothing` is a constant like any other; a binding typed `Nothing` may be unassigned
    @test mt_data(ir, GlobalRef(MTB, :nothing_const)) &&
          known_constant(ir, GlobalRef(MTB, :nothing_const)) == Some(nothing)
    @test !mt_data(ir, GlobalRef(MTB, :unassigned)) &&
          known_constant(ir, GlobalRef(MTB, :unassigned)) === nothing
    # a bare IR: the core knows nothing of bindings, every one is a read
    bare = RegionIR.IR(Any[Tuple{}])
    @test !mt_data(bare, GlobalRef(MTB, :scale))

    @static if VERSION >= v"1.12-"
        # without worlds of its own an IR proves nothing (the current world need not be
        # the one it runs in); `known_constant` still answers in the current world
        ir = mt_julia_ir(nothing)
        @test !mt_data(ir, GlobalRef(MTB, :scale)) && known_constant(ir, GlobalRef(MTB, :scale)) == Some(3)

        # every world of the range counts: a redefinition, a deprecation and its removal
        # in the middle of a range whose two ends agree, a backdated constant
        w0 = Base.get_world_counter()
        Core.eval(MTB, :(const redefined = 1))
        w1 = Base.get_world_counter()
        Core.eval(MTB, :(const redefined = 2))
        w2 = Base.get_world_counter()
        Core.eval(MTB, :(const redefined = 1))
        w3 = Base.get_world_counter()
        g = GlobalRef(MTB, :redefined)
        @test mt_data(mt_julia_ir(mt_worlds(w1, w1)), g)
        @test known_constant(mt_julia_ir(mt_worlds(w2, w2)), g) == Some(2)
        @test !mt_data(mt_julia_ir(mt_worlds(w1, w3)), g)
        @test known_constant(mt_julia_ir(mt_worlds(w1, w3)), g) === nothing
        @test !mt_data(mt_julia_ir(mt_worlds(w0, w1)), g)       # backdated before `w1`
        v1, v2, v3 = MT_DEFINED, MT_DEPRECATED, MT_RESTORED
        g = GlobalRef(MTB, :flagged)
        @test mt_data(mt_julia_ir(mt_worlds(v1, v1)), g)
        @test !mt_data(mt_julia_ir(mt_worlds(v1, v2)), g)
        @test known_constant(mt_julia_ir(mt_worlds(v1, v2)), g) == Some(1)
        @test !mt_data(mt_julia_ir(mt_worlds(v2, v2)), g)
        # silent at both ends, deprecated in between (from 1.13, which can lift a
        # deprecation)
        @test mt_data(mt_julia_ir(mt_worlds(v3, v3)), g) == !Base.isdeprecated(MTB, :flagged)
        @test !mt_data(mt_julia_ir(mt_worlds(v1, v3)), g)

        # a frozen binding partition (Julia 1.14 puts them in optimized IR) is data when
        # it is a constant read silently; quoted, it is a partition object
        info = fresh_info(Any[Tuple{}])
        part(name, w = Base.get_world_counter()) =
            CC.lookup_binding_partition(w, convert(Core.Binding, GlobalRef(MTB, name)))
        @test RegionIR.in_place(info, part(:scale)) === nothing
        @test RegionIR.in_place(info, part(:dep)) === :read
        @test RegionIR.in_place(info, part(:counter)) === :read
        @test RegionIR.in_place(info, part(:redefined, w0)) === :read      # backdated
        @test RegionIR.in_place(info, QuoteNode(part(:dep))) === nothing

        # a range open at the top is trusted as inference trusted it, and answered anew
        # once a later world changes the binding
        Core.eval(MTB, :(const opened = 1))
        ir = mt_julia_ir(mt_worlds(Base.get_world_counter(), typemax(UInt)))
        g = GlobalRef(MTB, :opened)
        @test mt_data(ir, g)
        Core.eval(MTB, :(const opened = 2))
        @test !mt_data(ir, g)
        # ... but on 1.12 and 1.13 not through an import, in worlds not seen yet:
        # deprecating the importing name does not invalidate code that reads through it
        Core.eval(MTB, :(module Importer; import ..MTB: alias_target; end))
        g = GlobalRef(Base.invokelatest(getglobal, MTB, :Importer), :alias_target)
        wi = Base.get_world_counter()
        @test mt_data(mt_julia_ir(mt_worlds(wi, wi)), g)
        for top in (wi + 1, typemax(UInt))
            @test mt_data(mt_julia_ir(mt_worlds(wi, top)), g) == isdefined(CC, :binding_access_key)
        end
    end

    # an IR that advances its world reads in worlds its range does not describe: no
    # binding is data once a `latestworld` is inserted, or made in place
    for how in (:insert, :replace)
        ir = mt_julia_ir(mt_worlds(w, w))
        g = GlobalRef(MTB, :scale)
        local op
        RegionIR.batch!(ir) do
            b = RegionIR.Builder(ir)
            op = RegionIR.def(ir, value!(b, RegionIR.K_JL_CALL, Literal(Core.Intrinsics.add_int), Literal(1), g;
                                              type = Int)).op
            return!(b, Literal(nothing))
        end
        @test mt_data(ir, g) && speculatable(ir, op)
        if how === :insert
            RegionIR.insert!(ir, RegionIR.before(op), RegionIR.K_JL_LATESTWORLD; types = (Nothing,))
        else
            other = RegionIR.insert!(ir, RegionIR.before(op), RegionIR.K_JL_VALUE, Literal(1); types = (Int,))
            @test mt_data(ir, g)
            RegionIR.replace!(ir, other, RegionIR.K_JL_LATESTWORLD; types = (Nothing,))
        end
        @test !mt_data(ir, g) && !speculatable(ir, op)
        # once seen, always: not even erasing it makes the IR's worlds describe its reads
        lw = only(o for o in RegionIR.ops(ir, ROOT) if RegionIR.kind(ir, o) == RegionIR.K_JL_LATESTWORLD)
        RegionIR.erase!(ir, lw)
        @test !mt_data(ir, g)
    end
end

# Functions whose calls name constant bindings: two equal products, a product in a loop
# (which may run zero times), a guarded division in a loop, and reads of a constant array
# the loop writes.
mt_square(x::Int) = (x * MTB.scale + 1) * (x * MTB.scale + 1)
mt_hoist(x::Int, n::Int) = (t = 0; for i in 1:n; t += x * MTB.scale + i; end; t)
mt_guarded(x::Int, n::Int) = (t = 0; for i in 1:n; x != 0 && (t += div(MTB.scale * 10, x) + i); end; t)
function mt_mutable(n::Int)
    MTB.table[1] = 10
    s = 0
    for i in 1:n
        s += MTB.table[1]
        MTB.table[1] += i
    end
    return s
end

@testset "passes on Julia calls with constant bindings" begin
    for profile in (:exits, :single_exit)
        ir, _ = only(RegionIR.code_structured(mt_square, Tuple{Int}; profile))
        @test cse!(ir) >= 1
        @test isempty(verify(ir; throw = false))
        @test runs_as(mt_square, ir, [(0,), (3,), (-7,)])
        ir, _ = only(RegionIR.code_structured(mt_hoist, Tuple{Int, Int}; profile))
        # (the product, which names `mul_int` through a binding, is what moves out of the
        # loop; inference may have put the constant's value in place of its binding)
        product = only(op for op in mt_ops(ir) if RegionIR.kind(ir, op) == RegionIR.K_JL_CALL &&
                                                   RegionIR.callee(ir, op) == Some(Core.Intrinsics.mul_int))
        @test mt_in_loop(ir, product)
        @test licm!(ir) >= 1
        @test !mt_in_loop(ir, product)
        @test isempty(verify(ir; throw = false))
        @test runs_as(mt_hoist, ir, [(2, 0), (2, 5), (-1, 3)])
        for f in (mt_guarded, mt_mutable)
            ir, _ = only(RegionIR.code_structured(f, Tuple{fill(Int, f === mt_guarded ? 2 : 1)...}; profile))
            licm!(ir); cse!(ir); dce!(ir)
            @test isempty(verify(ir; throw = false))
            @test runs_as(f, ir, f === mt_guarded ? [(0, 3), (2, 3), (5, 0)] : [(0,), (1,), (4,)])
        end
    end

    @static if VERSION >= v"1.12-"
        # a redefinition after the transform: in the worlds the IR was made for, the moved
        # code computes what the code as imported does; over a range that now spans both
        # definitions the binding is no longer data; IR made in the new world computes
        # with the new constant
        code, _ = only(Base.code_ircode(MTB.mt_redef, (Int, Int)))
        plain = rt_lower(code)
        ir = RegionIR.structurize(code; profile = :exits)
        @test licm!(ir) >= 1
        moved = rt_lower(CC.IRCode(ir))
        @test moved(3, 4) == plain(3, 4) == MTB.mt_redef(3, 4) == 34
        Core.eval(MTB, :(const k = 5))
        @test moved(3, 4) == plain(3, 4) == 34          # (compiled before the change)
        @test Base.invokelatest(MTB.mt_redef, 3, 4) == 70
        g = GlobalRef(MTB, :k)
        @test mt_data(ir, g)                        # the IR's worlds end before the change
        info = RegionIR.julia_info(ir)
        info.valid_worlds = CC.WorldRange(info.valid_worlds.min_world, typemax(UInt))
        @test !mt_data(ir, g)
        code, _ = only(Base.invokelatest(Base.code_ircode, MTB.mt_redef, (Int, Int)))
        ir = RegionIR.structurize(code; profile = :exits)
        @test licm!(ir) >= 1
        @test Base.invokelatest(rt_lower(CC.IRCode(ir)), 3, 4) == 70
    end
end

@testset "promotion hoists what the effective summary lets it" begin
    # the upper bound of a loop moves before it only if one evaluation may serve every
    # iteration, run where it did not, and reads no memory the loop could write; one that
    # may trap where it did not run (a division) stays
    trap = register_kind!(:mt, :trap; operands = [Symbol("x...")], results = 1,
        summary = (; removable = false, speculatable = false, repeatable = true, memory = :none))
    for (k, yes) in ((MT_F, true), (MT_LOAD, false), (MT_NEW, false), (MT_LOGGED, false),
                     (trap, false))
        local op, lp
        ir = mt_ir() do ir, b, (x,)
            lp = loop!(b; types = (Int,)) do body, _, lp
                op = RegionIR.def(ir, value!(body, k, (k == MT_NEW ? () : (x,))...; type = Int)).op
                break!(body, lp, RegionIR.result(ir, op))
            end
            return!(b, only(results(ir, lp)))
        end
        @test RegionIR.hoistable(ir, op, lp) == yes
    end
end
