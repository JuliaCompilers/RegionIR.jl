# Check how effect summaries guide CSE and loop-invariant code motion.

using RegionIR: cse!, licm!, effects, speculatable, interferes, Builder, value!, add!, if!,
                loop!, yield!, continue!, break!, return!, unreachable!, ROOT, results,
                operands, regions, register_kind!, Literal, isalive, verify

const MT_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
const MT_F = register_kind!(:mt, :f; operands = [Symbol("x...")], results = 1,
                            summary = MT_PURE)
# A logged sum produces a repeatable result, but each evaluation writes a
# log entry ordered by the operands.
const MT_LOGGED = register_kind!(:mt, :logged; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = true, memory = :ordered))
# An unused allocation can disappear. Repeated allocations produce distinct objects.
const MT_NEW = register_kind!(:mt, :new; results = 1,
    summary = (; removable = true, speculatable = true, repeatable = false, memory = :none))
# Compare ordinary memory accesses with accesses ordered by token operands.
const MT_LOAD = register_kind!(:mt, :load; operands = [Symbol("x...")], results = 1,
    summary = (; removable = true, speculatable = true, repeatable = true, memory = :read))
const MT_OLOAD = register_kind!(:mt, :oload; operands = [Symbol("x...")], results = 1,
    summary = (; removable = true, speculatable = true, repeatable = true, memory = :ordered))
const MT_STORE = register_kind!(:mt, :store; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :write))
const MT_OSTORE = register_kind!(:mt, :ostore; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :ordered))
# The `mt` tokens impose no ordering on writes in the `mt2` dialect.
const MT2_OSTORE = register_kind!(:mt2, :ostore; operands = [Symbol("x...")], results = 1,
    summary = (; removable = false, speculatable = false, repeatable = false, memory = :ordered))

mt_global::Int = 1                     # mutable binding

# Keep changes to bindings local to this module. Tests below define,
# redefine and deprecate names across worlds.
module MTB
const scale = Int64(3)
const table = [10, 20, 30]
global counter::Int = 0
const dep = 5
const alias_target = 7
const dep_identical = Core.:(===)
const k = 2                     # redefined after code motion
mt_redef(x::Int, n::Int) = (t = 0; for i in 1:n; t += x * k + i; end; t)
const flagged = 1               # deprecated and then restored where supported
const nothing_const = nothing
global unassigned::Nothing      # singleton type without an assigned value
end
Base.deprecate(MTB, :dep)
Base.deprecate(MTB, :dep_identical)
const MT_DEFINED = Base.get_world_counter()
Base.deprecate(MTB, :flagged)
const MT_DEPRECATED = Base.get_world_counter()
Base.deprecate(MTB, :flagged, 0)       # Julia 1.12 retains the deprecation
const MT_RESTORED = Base.get_world_counter()

# Intern the binding and check whether it counts as data in this IR.
mt_data(ir, g::GlobalRef) = RegionIR.evaluation(ir, RegionIR.intern_binding!(ir, g)) === nothing

# Use `nothing` to model Julia IR with no known world range.
function mt_julia_ir(worlds)
    ir = RegionIR.IR(Any[Tuple{}])
    ir.ext = fresh_info(Any[Tuple{}])
    ir.ext.valid_worlds = worlds
    return ir
end
mt_worlds(a, b) = @static VERSION >= v"1.12-" ? CC.WorldRange(a, b) : nothing

const MT_ATTR = register_kind!(:mt, :attr; operands = [Symbol("x...")], results = 1,
                               attributes = [:a => Any], summary = MT_PURE)
mt_ops(ir) = (out = RegionIR.Op[]; RegionIR.walk(op -> push!(out, op), ir); out)
mt_count(ir, k) = count(op -> RegionIR.kind(ir, op) == k, mt_ops(ir))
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
            inner = value!(t, MT_F, x, Literal(1); type = Int)     # can reuse `outer`
            a1 = value!(t, MT_F, x, Literal(2); type = Int)
            yield!(t, value!(t, MT_F, inner, a1; type = Int))
            a2 = value!(e, MT_F, x, Literal(2); type = Int)        # `a1` is out of scope
            yield!(e, a2)
        end
        after = value!(b, MT_F, x, Literal(2); type = Int)          # neither arm's result is visible
        value!(b, MT_F, x, Literal(1); type = Float64)              # different result type
        logged = [value!(b, MT_LOGGED, x; type = Int) for _ in 1:2]
        fresh = [value!(b, MT_NEW; type = Int) for _ in 1:2]
        loads = [value!(b, MT_LOAD, x; type = Int) for _ in 1:2]
        global_ops = [value!(b, MT_F, GlobalRef(@__MODULE__, :mt_global); type = Int)
                      for _ in 1:2]
        return!(b, value!(b, MT_F, outer, after, logged..., fresh..., loads...,
                          global_ops...; type = Int))
    end
    # Only the inner `f(x, 1)` can reuse an earlier result. The remaining
    # duplicates cross scopes, have effects, allocate, read memory or differ in type.
    @test cse!(ir) == 1
    @test !isalive(ir, inner) && isalive(ir, a1) && isalive(ir, a2)
    @test mt_count(ir, MT_LOGGED) == 2 && mt_count(ir, MT_NEW) == 2
    @test mt_count(ir, MT_LOAD) == 2
    @test isempty(verify(ir; throw = false))
    # Attribute identity distinguishes `1` from `1.0`. A token reference pins a duplicate.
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
    # The core does not interpret flags, so operations that differ in them stay apart.
    ir = mt_ir() do ir, b, (x,)
        ys = [value!(b, MT_F, x; type = Int, flags) for flags in (1, 2, 1)]
        return!(b, value!(b, MT_F, ys...; type = Int))
    end
    @test cse!(ir) == 1
    @test mt_count(ir, MT_F) == 3
end

@testset "licm" begin
    # In `mt`, an ordered load and store that consume the same token without
    # depending on each other access disjoint memory. Compare that case with
    # plain accesses and with a store from a different dialect.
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
    # A load that depends on a store in the loop must stay in the loop.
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
    # An unknown loop owner may write on entry or between iterations. A load
    # in its body must stay there, even if `scf.for` would let it move.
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
    # Speculating a total Julia call also requires that evaluating the callee
    # and arguments at the call site has no observable effects.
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

mt_sizes(s::String, n::Int) = (t = 0; for i in 1:n; t += sizeof(s) * i + sizeof(s); end; t)

@testset "effects" begin
    # A constant summary describes the operation itself. Without the Julia
    # layer, each binding operand adds a read outside token ordering. The
    # global may be undefined, so the read prevents removal and speculation.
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
    # A constant summary can declare a wider field type than its actual value.
    k = register_kind!(:mt, :loose; results = 1,
                       summary = NamedTuple{(:removable, :speculatable, :repeatable, :memory),
                                            Tuple{Bool, Bool, Bool, Any}}((true, true, true, :none)))
    ir = mt_ir() do ir, b, (x,)
        return!(b, value!(b, k; type = Int))
    end
    @test effects(ir, RegionIR.def(ir, operands(ir, RegionIR.terminator(ir, ROOT))[1]).op) ==
          MT_PURE

    # Julia's inference flags cover the whole statement. On 1.11, inference
    # can mark calls through deprecated bindings removable. Preserve that flag
    # while still reporting a read. A constant binding can act as a literal,
    # whereas an expression evaluated at the call site can have arbitrary effects.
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
    # For a custom operation with a fixed summary, the Julia layer can
    # recognize a constant as data. The undefined name still adds a read
    # that can throw.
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
    # Even a Boolean check must account for evaluation of its operand.
    local check
    ir = mt_ir() do ir, b, (x,)
        check = RegionIR.def(ir, value!(b, RegionIR.K_JL_CHECK_BOOL,
                                        Literal(Expr(:static_parameter, 1)); type = Bool)).op
        return!(b, x)
    end
    ir.ext = fresh_info(Any[Tuple{}])
    @test effects(ir, check) ==
          (; removable = false, speculatable = false, repeatable = false, memory = :write)

    # CSE can reuse `sizeof` whether Julia refers to the function directly
    # (1.12 onward) or through its constant binding in Core. LICM cannot hoist
    # it because it may throw. The arithmetic also depends on the counter.
    for profile in (:exits, :single_exit)
        ir, _ = only(RegionIR.code_structured(mt_sizes, Tuple{String, Int}; profile))
        sizes = count(op -> RegionIR.kind(ir, op) == RegionIR.K_JL_CALL &&
                            callee_is(ir, op, Core.sizeof),
                      (out = RegionIR.Op[]; RegionIR.walk(op -> push!(out, op), ir); out))
        @test cse!(ir) == max(sizes - 1, 0)
        @test licm!(ir) == 0
        @test isempty(verify(ir; throw = false))
        @test runs_as(mt_sizes, ir, [("ab", 0), ("abc", 4)])
    end
    # A `pi` refinement depends on its position in the control flow.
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
# Exercise strength reduction, counter widening and peeling the final iteration.
mt_scaled(x::Int, n::Int) = (t = 0; for i in 1:n; t += x * 8 + i; end; t)
mt_narrow(a::Int32, b::Int32) = (t = 0; for i in a:b; t = 3t + Int(i); end; t)
mt_wide(a::UInt, b::UInt) = (t = 0; for i in a:b; t = 3t + (i % Int); end; t)

@testset "a created call has the effects its semantics prove" begin
    I = Core.Intrinsics
    total = (; removable = true, speculatable = true, repeatable = true, memory = :none)
    none = (; removable = false, speculatable = false, repeatable = false, memory = :write)
    # Without inference flags, infer effects from the callee, arity and
    # operand types. Here `:x`, `:t` and `:f` denote arguments of type `Int64`,
    # `DataType` and `Float64`, respectively.
    for (f, args, T, want) in (
            (I.add_int, (:x, Literal(Int64(1))), Int64, total),
            (I.add_int, (:x, Literal(Int32(1))), Int64, none),   # mixed widths
            (I.add_int, (:x,), Int64, none),                     # missing operand
            (I.not_int, (:x,), Int64, total),
            (I.slt_int, (:x, :x), Bool, total),
            (I.shl_int, (:x, Literal(UInt8(70))), Int64, total), # shift beyond the value width
            (I.ashr_int, (:x, :x), Int64, total),
            (I.lshr_int, (:x, Literal(Int128(3))), Int64, none), # wider shift count
            (I.shl_int, (:x, :f), Int64, none),                  # floating-point shift count
            (I.shl_int, (:f, :x), Float64, none),
            (I.shl_int, (:x, Literal(1), Literal(1)), Int64, none),
            (I.sext_int, (Literal(Int128), :x), Int128, total),
            (I.zext_int, (Literal(UInt128), :x), UInt128, total),
            (I.trunc_int, (Literal(Int8), :x), Int8, total),
            (I.sext_int, (Literal(Int32), :x), Int32, none),     # narrower destination
            (I.zext_int, (Literal(Int64), :x), Int64, none),     # same width
            (I.trunc_int, (Literal(Int64), :x), Int64, none),
            (I.sext_int, (Literal(Float64), :x), Float64, none), # floating-point destination
            (I.sext_int, (:t, :x), Any, none),                   # unknown destination type
            (I.sext_int, (Literal(Int128), :f), Int128, none),
            (I.bitcast, (Literal(UInt64), :x), UInt64, total),
            (I.bitcast, (Literal(Int32), :x), Int32, none),      # different width
            (I.bitcast, (Literal(Float64), :x), Float64, none),  # floating-point destination
            (I.bitcast, (Literal(Int64), :f), Int64, none),      # floating-point source
            (I.bitcast, (:t, :x), Any, none),                    # unknown destination type
            (Core.ifelse, (Literal(true), :x, :f), Any, total),
            (Core.ifelse, (:x, :x, :x), Int64, none),            # integer condition
            (Core.ifelse, (Literal(true), :x), Int64, none),
            (===, (:x, Literal(Expr(:static_parameter, 1))), Bool, none),  # evaluated at the call
            (I.add_int, (:x, GlobalRef(@__MODULE__, :mt_global)), Int64, none),
            (I.add_int, (:x, GlobalRef(MTB, :scale)), Int64, total))  # constant binding
        local call
        ir = mt_ir(Any[Int64, DataType, Float64]) do ir, b, (x, t, fl)
            ops = map(a -> a === :x ? x : a === :t ? t : a === :f ? fl : a, args)
            v = value!(b, RegionIR.K_JL_CALL, Literal(f), ops...; type = T)
            call = RegionIR.def(ir, v).op
            return!(b, v)
        end
        ir.ext = fresh_info(Any[Tuple{}])
        @test RegionIR.flags(ir, call) == 0
        @test effects(ir, call) == want
    end
    # A `Union{}` result prevents removal even for an otherwise total intrinsic.
    local never
    ir = mt_ir() do ir, b, (x,)
        never = RegionIR.def(ir, value!(b, RegionIR.K_JL_CALL, Literal(I.add_int), x, x;
                                        type = Union{})).op
        return!(b, x)
    end
    ir.ext = fresh_info(Any[Tuple{}])
    @test effects(ir, never) == (; total..., removable = false)

    # Rewrite `x * 8` as a shift with no inference flags. LICM can hoist the
    # shift even when the loop runs zero times. CSE can reuse it, and DCE can
    # remove an unused copy. Check the combined result against Julia.
    shl(ir) = filter(op -> RegionIR.kind(ir, op) == RegionIR.K_JL_CALL &&
                           callee_is(ir, op, I.shl_int), mt_ops(ir))
    for profile in (:exits, :single_exit)
        ir, _ = only(RegionIR.code_structured(mt_scaled, (Int, Int); profile))
        rules = RewriteRule[@rewrite Base.mul_int(~x, $(8)) => Core.Intrinsics.shl_int(~x, $(UInt8(3)))]
        @test rewrite!(ir, rules; result_type = RW_TYPE) == 1
        s = only(shl(ir))
        @test RegionIR.flags(ir, s) == 0 && effects(ir, s) == total
        @test mt_in_loop(ir, s)
        copy = RegionIR.insert!(ir, RegionIR.after(s), RegionIR.K_JL_CALL, operands(ir, s)...;
                                types = (Int,))
        RegionIR.replace_uses!(ir, RegionIR.result(ir, s) => RegionIR.result(ir, copy))
        @test licm!(ir) >= 1
        @test !any(op -> mt_in_loop(ir, op), shl(ir))
        @test cse!(ir) >= 1
        unused = RegionIR.insert!(ir, RegionIR.after(only(shl(ir))), RegionIR.K_JL_CALL,
                                  operands(ir, s)...; types = (Int,))
        @test dce!(ir).ops >= 1 && !isalive(ir, unused)
        @test length(shl(ir)) == 1
        @test isempty(verify(ir; throw = false, profile))
        @test runs_as(mt_scaled, ir, [(3, 0), (3, 4), (-5, 7), (typemax(Int), 2), (1, -3)])
    end

    # Widening the counter introduces casts with no inference flags.
    ir = promoted(mt_narrow, Tuple{Int32, Int32})
    before_lowering = Set(mt_ops(ir))
    exclusive_loops!(ir)
    made = filter(op -> RegionIR.kind(ir, op) == RegionIR.K_JL_CALL && !(op in before_lowering),
                  mt_ops(ir))
    casts = filter(op -> something(RegionIR.callee(ir, op)) in (I.sext_int, I.trunc_int), made)
    @test length(casts) == 3 && length(made) == 4      # three casts and an `add_int` for the bound
    @test all(op -> RegionIR.flags(ir, op) == 0 && effects(ir, op) == total, made)
    licm!(ir); cse!(ir); dce!(ir)
    @test isempty(verify(ir; throw = false, profile = :single_exit))
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    @test all(((a, b),) -> oc(a, b) == mt_narrow(a, b),
              [(Int32(1), Int32(0)), (Int32(1), Int32(5)), (typemax(Int32) - Int32(2), typemax(Int32)),
               (typemin(Int32), typemin(Int32) + Int32(3))])
    # Peeling the final iteration adds selections, casts and comparisons without flags.
    ir = promoted(mt_wide, Tuple{UInt, UInt})
    before_lowering = Set(mt_ops(ir))
    exclusive_loops!(ir)
    made = filter(op -> RegionIR.kind(ir, op) == RegionIR.K_JL_CALL && !(op in before_lowering),
                  mt_ops(ir))
    @test any(op -> something(RegionIR.callee(ir, op)) === Core.ifelse, made) &&
          any(op -> something(RegionIR.callee(ir, op)) === I.bitcast, made)
    @test all(op -> RegionIR.flags(ir, op) == 0 && effects(ir, op) == total, made)
    licm!(ir); cse!(ir); dce!(ir)
    @test isempty(verify(ir; throw = false, profile = :single_exit))
    expand_loops!(ir)
    oc = rt_lower(CC.IRCode(ir))
    M = typemax(UInt)
    @test all(((a, b),) -> oc(a, b) == mt_wide(a, b),
              [(UInt(1), UInt(0)), (UInt(3), UInt(9)), (M - 2, M), (M, M), (UInt(2)^63 - 2, UInt(2)^63 + 1)])
end

# DCE's removability query must agree with the full effect summary, including
# for calls built without inference flags and operands evaluated at the call site.
@testset "the removable field DCE reads" begin
    n = differ = 0
    for (f, tt) in corpus(), profile in (:exits, :single_exit), flagless in (false, true)
        irs = try
            RegionIR.code_structured(f, tt; profile)
        catch
            continue
        end
        for (ir, _) in irs, op in mt_ops(ir)
            flagless && RegionIR.kind(ir, op) == RegionIR.K_JL_CALL && (ir.op_flags[op.id] = 0)
            same = RegionIR.removable_effect(ir, op) == effects(ir, op).removable
            same || @error "removable differs" f profile op RegionIR.kind(ir, op)
            differ += !same
            n += 1
        end
    end
    @test n > 10_000 && differ == 0
    flags = UInt32(CC.IR_FLAGS_REMOVABLE | CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_TERMINATES)
    for fl in (UInt32(0), flags), (f, arg) in ((Literal(===), Literal(Expr(:static_parameter, 1))),
                                               (Literal(===), GlobalRef(@__MODULE__, :mt_global)),
                                               (Literal(Core.Intrinsics.add_int), Literal(1)))
        local call
        ir = mt_ir() do ir, b, (x,)
            call = RegionIR.def(ir, value!(b, RegionIR.K_JL_CALL, f, x, arg; type = Int, flags = fl)).op
            return!(b, x)
        end
        ir.ext = fresh_info(Any[Tuple{}])
        @test RegionIR.removable_effect(ir, call) == effects(ir, call).removable
    end
end

@testset "constant bindings" begin
# Disable per-edit verification for these fixtures. From Julia 1.14 onward,
# Julia's verifier rejects bindings outside Core and Base as arguments.
# These tests deliberately use such bindings.
unchecked() do
    w = Base.get_world_counter()
    ir = mt_julia_ir(mt_worlds(w, w))
    # A constant binding counts as data if every world provides the same object
    # and reads have no observable effects. Reading array elements is a separate access.
    for name in (:scale, :table)
        @test mt_data(ir, GlobalRef(MTB, name))
    end
    @test something(known_constant(ir, GlobalRef(MTB, :table))) === MTB.table
    @test mt_data(ir, GlobalRef(Base, :add_int)) && mt_data(ir, GlobalRef(Core, :(===)))
    # A typed global may change and an undefined name can throw. The deprecated
    # constant has a known value, but reads warn or throw under `--depwarn=error`.
    @test !mt_data(ir, GlobalRef(MTB, :counter))
    @test !mt_data(ir, GlobalRef(MTB, :undefined_name))
    @test !mt_data(ir, GlobalRef(MTB, :dep)) && something(known_constant(ir, GlobalRef(MTB, :dep))) === 5
    # Distinguish a constant value of `nothing` from an unassigned `Nothing` binding.
    @test mt_data(ir, GlobalRef(MTB, :nothing_const)) &&
          something(known_constant(ir, GlobalRef(MTB, :nothing_const))) === nothing
    @test !mt_data(ir, GlobalRef(MTB, :unassigned)) &&
          known_constant(ir, GlobalRef(MTB, :unassigned)) === nothing
    # Without the Julia layer, every binding counts as a read.
    bare = RegionIR.IR(Any[Tuple{}])
    @test !mt_data(bare, GlobalRef(MTB, :scale))

    @static if VERSION >= v"1.12-"
        # Without a world range, `known_constant` can answer for the current
        # world but cannot guarantee the same value when the IR runs.
        ir = mt_julia_ir(nothing)
        @test !mt_data(ir, GlobalRef(MTB, :scale)) && something(known_constant(ir, GlobalRef(MTB, :scale))) === 3

        # Matching endpoints are insufficient. Check for redefinition and
        # deprecation inside the range, and for backdated constants.
        w0 = Base.get_world_counter()
        Core.eval(MTB, :(const redefined = 1))
        w1 = Base.get_world_counter()
        Core.eval(MTB, :(const redefined = 2))
        w2 = Base.get_world_counter()
        Core.eval(MTB, :(const redefined = 1))
        w3 = Base.get_world_counter()
        g = GlobalRef(MTB, :redefined)
        @test mt_data(mt_julia_ir(mt_worlds(w1, w1)), g)
        @test something(known_constant(mt_julia_ir(mt_worlds(w2, w2)), g)) === 2
        @test !mt_data(mt_julia_ir(mt_worlds(w1, w3)), g)
        @test known_constant(mt_julia_ir(mt_worlds(w1, w3)), g) === nothing
        @test !mt_data(mt_julia_ir(mt_worlds(w0, w1)), g)       # the range starts before the first definition
        v1, v2, v3 = MT_DEFINED, MT_DEPRECATED, MT_RESTORED
        g = GlobalRef(MTB, :flagged)
        @test mt_data(mt_julia_ir(mt_worlds(v1, v1)), g)
        @test !mt_data(mt_julia_ir(mt_worlds(v1, v2)), g)
        @test something(known_constant(mt_julia_ir(mt_worlds(v1, v2)), g)) === 1
        @test !mt_data(mt_julia_ir(mt_worlds(v2, v2)), g)
        # Julia 1.13 and later can lift a deprecation. The intermediate world
        # still rules out treating the whole range as data.
        @test mt_data(mt_julia_ir(mt_worlds(v3, v3)), g) == !Base.isdeprecated(MTB, :flagged)
        @test !mt_data(mt_julia_ir(mt_worlds(v1, v3)), g)

        # Julia 1.14 can embed frozen binding partitions in optimized IR. A
        # partition for a constant with no read effects is data. Quoting any
        # partition yields the partition object itself.
        info = fresh_info(Any[Tuple{}])
        part(name, w = Base.get_world_counter()) =
            CC.lookup_binding_partition(w, convert(Core.Binding, GlobalRef(MTB, name)))
        @test RegionIR.in_place(info, part(:scale)) === nothing
        @test RegionIR.in_place(info, part(:dep)) === :read
        @test RegionIR.in_place(info, part(:counter)) === :read
        @test RegionIR.in_place(info, part(:redefined, w0)) === :read      # backdated
        @test RegionIR.in_place(info, QuoteNode(part(:dep))) === nothing

        # An open-ended range follows inference's validity assumptions.
        # Recheck the binding if a later world changes it.
        Core.eval(MTB, :(const opened = 1))
        ir = mt_julia_ir(mt_worlds(Base.get_world_counter(), typemax(UInt)))
        g = GlobalRef(MTB, :opened)
        @test mt_data(ir, g)
        Core.eval(MTB, :(const opened = 2))
        @test !mt_data(ir, g)
        # On Julia 1.12 and 1.13, deprecating an imported name does not
        # invalidate code that reads it. Avoid assuming reads through the
        # import stay free of effects in future worlds.
        Core.eval(MTB, :(module Importer; import ..MTB: alias_target; end))
        g = GlobalRef(Base.invokelatest(getglobal, MTB, :Importer), :alias_target)
        wi = Base.get_world_counter()
        @test mt_data(mt_julia_ir(mt_worlds(wi, wi)), g)
        for top in (wi + 1, typemax(UInt))
            @test mt_data(mt_julia_ir(mt_worlds(wi, top)), g) == isdefined(CC, :binding_access_key)
        end
    end

    # After `latestworld`, reads may fall outside the IR's world range.
    # Both insertion and replacement must invalidate the binding facts.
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
        # Removing `latestworld` cannot restore the original proof.
        lw = only(o for o in RegionIR.ops(ir, ROOT) if RegionIR.kind(ir, o) == RegionIR.K_JL_LATESTWORLD)
        RegionIR.erase!(ir, lw)
        @test !mt_data(ir, g)
    end
end
end

# Exercise duplicate and loop-invariant products, a guarded division and
# reads of a constant array that the loop modifies.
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
        # Find the product by callee. Inference may already have substituted
        # the constant's value for its binding.
        product = only(op for op in mt_ops(ir) if RegionIR.kind(ir, op) == RegionIR.K_JL_CALL &&
                                                   callee_is(ir, op, Core.Intrinsics.mul_int))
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
        # Redefine `k` after hoisting. Code compiled in the original worlds
        # must keep the old value. An IR spanning both definitions can no longer
        # treat the binding as data. Fresh IR must use the new value.
        code, _ = only(Base.code_ircode(MTB.mt_redef, (Int, Int)))
        plain = rt_lower(code)
        ir = RegionIR.structurize(code; profile = :exits)
        @test licm!(ir) >= 1
        moved = rt_lower(CC.IRCode(ir))
        @test moved(3, 4) == plain(3, 4) == MTB.mt_redef(3, 4) == 34
        Core.eval(MTB, :(const k = 5))
        @test moved(3, 4) == plain(3, 4) == 34          # compiled before the change
        @test Base.invokelatest(MTB.mt_redef, 3, 4) == 70
        g = GlobalRef(MTB, :k)
        @test mt_data(ir, g)                        # the IR's world range ends before the change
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
    # Hoisting an upper bound requires a repeatable calculation that can
    # safely run early and reads no memory the loop may write. A trapping
    # operation must stay guarded.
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
