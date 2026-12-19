# Check what survives a round trip through Julia's `IRCode` and `:cfg` form.

using RegionIR: IR, Value, ROOT, Literal, Absent, kind, ops, regions, operands, arguments,
                results, unpack, isvalue, isliteral, isbinding, istoken, literal,
                globalref, token, attributes, terminator, edges, target, walk, verify,
                lattice, known_constant, callee, source_location, julia_info, ImportError,
                structurize, code_structured, K_CFG, K_BR, K_CONDBR, K_RETURN, K_JL_CALL,
                K_JL_VALUE, K_JL_UPSILON, K_JL_PHIC, K_JL_ENTER, K_JL_PI, K_JL_INVOKE,
                JuliaInfo, Builder, value!, return!, type, removable, defining_op
using Core: SSAValue, GotoNode, GotoIfNot, ReturnNode, PhiNode, PiNode, Argument
using Base.ScopedValues

const JL = Base.JuliaSyntax

ops_of(ir, k) = filter(op -> kind(ir, op) == k, all_ops(ir))

# Compare phis as sets of assigned inputs. Export orders edges by block
# and omits unassigned inputs.
phi_inputs(p::PhiNode) = Set((p.edges[i], p.values[i]) for i in eachindex(p.edges)
                             if isassigned(p.values, i))

same_stmt(a, b) = a isa PhiNode && b isa PhiNode ? phi_inputs(a) == phi_inputs(b) :
                  a isa Core.PhiCNode && b isa Core.PhiCNode ? a.values == b.values : a == b


@static if VERSION >= v"1.12-"
    locs(code) = [CC.getdebugidx(code.debuginfo, i) for i in 1:length(code.stmts)]
else
    locs(code) = code.stmts.line
end

"""
Return the differences between the original `a` and the round trip `b`.
Compare statements, types, flags, call info, locations, the CFG and function
metadata. Ignore `IR_FLAG_UNUSED` because import strips it.
"""
function differences(a::CC.IRCode, b::CC.IRCode)
    d = String[]
    length(a.stmts) == length(b.stmts) ||
        return ["$(length(a.stmts)) statements became $(length(b.stmts))"]
    la, lb = locs(a), locs(b)
    for i in 1:length(a.stmts)
        same_stmt(a.stmts.stmt[i], b.stmts.stmt[i]) ||
            push!(d, "%$i: $(a.stmts.stmt[i]) became $(b.stmts.stmt[i])")
        a.stmts.type[i] == b.stmts.type[i] ||
            push!(d, "%$i: type $(a.stmts.type[i]) became $(b.stmts.type[i])")
        a.stmts.flag[i] & ~RegionIR.UNUSED_FLAG == b.stmts.flag[i] ||
            push!(d, "%$i: flags $(a.stmts.flag[i]) became $(b.stmts.flag[i])")
        a.stmts.info[i] === b.stmts.info[i] ||
            push!(d, "%$i: call info $(a.stmts.info[i]) became $(b.stmts.info[i])")
        la[i] == lb[i] || push!(d, "%$i: location $(la[i]) became $(lb[i])")
    end
    length(a.cfg.blocks) == length(b.cfg.blocks) || push!(d, "block count")
    for (x, y) in zip(a.cfg.blocks, b.cfg.blocks)
        x.stmts == y.stmts && Set(x.preds) == Set(y.preds) && Set(x.succs) == Set(y.succs) ||
            push!(d, "block $x became $y")
    end
    a.cfg.index == b.cfg.index || push!(d, "cfg index")
    a.argtypes == b.argtypes || push!(d, "argtypes")
    a.sptypes == b.sptypes || push!(d, "sptypes")
    a.meta == b.meta || push!(d, "meta")
    @static if VERSION >= v"1.12-"
        a.valid_worlds == b.valid_worlds || push!(d, "valid_worlds")
        for f in (:def, :linetable, :edges, :firstline)
            getfield(a.debuginfo, f) == getfield(b.debuginfo, f) || push!(d, "debuginfo.$f")
        end
    else
        a.linetable == b.linetable || push!(d, "linetable")
    end
    return d
end

# Import drops unreachable blocks and moves statements interleaved with
# phis after them. Skip statement-by-statement comparisons in these cases.
function normalized(code::CC.IRCode)
    blocks = code.cfg.blocks
    for b in blocks
        seen_other = false
        for i in b.stmts
            x = code.stmts.stmt[i]
            x isa PhiNode ? (seen_other && return true) :
                RegionIR.phiblock_stmt(x) ? (seen_other = true) : break
        end
    end
    seen = falses(length(blocks))
    work = [1]
    while !isempty(work)
        b = pop!(work)
        seen[b] && continue
        seen[b] = true
        append!(work, blocks[b].succs)
    end
    return !all(seen)
end

@noinline jl_mightthrow(x::Int) = x > 5 ? error("big") : x
jl_first_callee(x) = x + 1
jl_second_callee(x) = x + 2
const JL_SV_TEST = ScopedValue(1)
@noinline jl_readsv_test() = JL_SV_TEST[]

# Inlining produces two frames with distinct methods and line numbers.
@noinline jl_loc_leaf(x) = Base.inferencebarrier(x)::Int
const JL_LOC_LINE = @__LINE__
@inline jl_loc_inner(x) = jl_loc_leaf(x) + 1
jl_loc_outer(x) = 2 * jl_loc_inner(x)

function conditional_upsilon(x::Int)
    y = 0
    try
        if x > 0
            y = x
        end
        jl_mightthrow(x)
    catch
        return y
    end
    return -y
end

function corpus()
    cases = Any[
        (JL.parse_call_chain, Tuple{JL.ParseState, JL.ParseStreamPosition, Bool}),
        (JL.parse_string, Tuple{JL.ParseState, Bool}),
        (Base.tryparse_internal, Tuple{Type{Int}, String, Int, Int, Int, Bool}),
        (sort!, Tuple{Vector{Int}}),
        (Base.print_to_string, Tuple{Int, String, Float64}),
        (Base.Ryu.writeshortest, Tuple{Vector{UInt8}, Int, Float64}),
        (conditional_upsilon, Tuple{Int}),
        (x -> @with(JL_SV_TEST => x, jl_readsv_test() + 1), Tuple{Int}),
        (x -> try jl_mightthrow(x) finally jl_mightthrow(1) end, Tuple{Int}),
    ]
    for m in (Base.Math, Base.Unicode, Base.Ryu), name in names(m; all = true)
        isdefined(m, name) || continue
        f = getfield(m, name)
        f isa Function || continue
        for meth in methods(f)
            sig = meth.sig
            sig isa DataType && all(isconcretetype, sig.parameters[2:end]) || continue
            push!(cases, (f, Tuple{sig.parameters[2:end]...}))
        end
    end
    return cases
end

jl_anywhile(x, n::Int) = (i = 0; while i * i < n; i += 1; end; i)
struct JlOtherRules end
jl_absentf(x::Int, c::Bool) = (y = c ? x * 3 : x - 1; y + 1)
# Applies its body to each element and uses what it yields.
const JL_MAP = RegionIR.register_kind!(:ext, :jl_map; operands = [:x], results = 1, regions = 1,
    owner = RegionIR.RegionOwner(
        entry_successors = (ir, op) -> (RegionIR.entry(only(regions(ir, op))),
                                        RegionIR.completion(op)),
        produced = (ir, op, t) -> 1:length(RegionIR.signature(ir, t)),
        applied = (ir, op) -> regions(ir, op)),
    summary = (; removable = true, speculatable = false, repeatable = false, memory = :none))
jl_absentloop(n::Int) = (s = 0; for i in 1:n; s += i; end; s)
jl_newsome(x::Int) = Some(x)
const JL_TRUE = true

@testset "julia" begin

@testset "import" begin
    f(x) = x > 0 ? x + 1 : x - 1
    ir = only(code_structured(f, Tuple{Int}; profile = :cfg)).first
    cfg = first(ops(ir, ROOT))
    @test kind(ir, cfg) == K_CFG
    @test length(regions(ir, cfg)) == 3
    @test kind(ir, terminator(ir, regions(ir, cfg)[1])) == K_CONDBR
    call = first(ops_of(ir, K_JL_CALL))
    g, z, x = operands(ir, call)
    # Call roles separate the callee from the arguments.
    @test RegionIR.operand(ir, call, :callee) == g
    @test operands(ir, call, :args) == [z, x]
    # Julia 1.14 can resolve a binding reference to a binding partition.
    @test g isa GlobalRef ? g == GlobalRef(Base, :slt_int) : g isa Literal
    @test z isa Literal && z.value === 0
    @test x isa Value && x == arguments(ir, ROOT)[2]
    @test something(callee(ir, call)) === Base.slt_int
    # Check the public operand forms and the types they evaluate to.
    @test known_constant(ir, x) === nothing
    @test something(known_constant(ir, z)) === 0
    @test something(known_constant(ir, GlobalRef(Base, :slt_int))) === Base.slt_int
    @test something(known_constant(ir, Literal(QuoteNode(:s)))) === :s
    @test known_constant(ir, Literal(:(f(x)))) === nothing
    @test known_constant(ir, Absent()) === nothing
    @test RegionIR.operand_type(ir, z) === Int
    @test RegionIR.operand_type(ir, x) === RegionIR.type(ir, x)
    @test RegionIR.operand_type(ir, Literal(Int)) === Core.Typeof(Int)   # `Type{Int}` before 1.15
    @test RegionIR.operand_type(ir, Absent()) === Any
    @test RegionIR.defining_op(ir, x) === nothing
    @test RegionIR.defining_op(ir, only(results(ir, call))) == call
    @test RegionIR.defining_op(ir, z) === nothing
    # Keep the original lattice element alongside the widened type.
    code = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Core, :tuple), 1, Argument(2)), Core.Const((1, 2))),
                  (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}, Core.Const(2)])
    entry_preds!(code)
    ir = IR(code)
    t = only(results(ir, only(ops_of(ir, K_JL_CALL))))
    @test RegionIR.type(ir, t) === Tuple{Int, Int}
    @test lattice(ir, t) === Core.Const((1, 2))
    @test something(known_constant(ir, t)) === (1, 2)
    a = arguments(ir, ROOT)[2]
    @test RegionIR.type(ir, a) === Int && lattice(ir, a) === Core.Const(2)
    @test something(known_constant(ir, a)) === 2
    # A singleton type identifies its only instance, including `nothing`.
    nir = IR(Any[Any, Union{Int, Nothing}])
    local p
    RegionIR.batch!(nir) do
        b = RegionIR.Builder(nir)
        p = RegionIR.value!(b, K_JL_PI, arguments(nir, ROOT)[2]; type = Nothing,
                            attributes = (; type = Nothing))
        RegionIR.return!(b, p)
    end
    nir.ext = fresh_info(Any[Any, Union{Int, Nothing}])
    @test lattice(nir, p) === Nothing && something(known_constant(nir, p)) === nothing
    # Resolve bindings over the IR's recorded worlds. Without a recorded
    # range the query uses the current world and can see later definitions.
    m = Module()
    g = GlobalRef(m, :later)
    RegionIR.intern_binding!(nir, g)
    @test known_constant(nir, g) === nothing
    nir.ext.valid_worlds = nothing
    Core.eval(m, :(const later = 3))
    @test something(known_constant(nir, g)) === 3
    @test known_constant(nir, GlobalRef(m, :elsewhere)) === nothing

    # Equal types can have different representations. Resolving the second
    # after the first used to reach an unreachable instruction in Some(x).
    A = Core.eval(m, :(const A = Integer))
    B = Core.eval(m, :(const B = Union{T, U} where {T<:Integer, U<:Integer}))
    @test A == B && A !== B
    for (name, T) in ((:A, A), (:B, B))
        @test something(known_constant(nir, GlobalRef(m, name))) === T
        @test something(known_constant(nir, Literal(T))) === T
        @test something(known_constant(nir, Literal(QuoteNode(T)))) === T
        @test something(RegionIR.const_of(Core.Const(T))) === T
    end
    @static if VERSION >= v"1.12-"
        # An open-ended range includes the redefinition, so the value can vary.
        Core.eval(m, :(const again = 1))
        h = GlobalRef(m, :again)
        RegionIR.intern_binding!(nir, h)
        nir.ext.valid_worlds = CC.WorldRange(Base.get_world_counter(), typemax(UInt))
        @test something(known_constant(nir, h)) === 1
        Core.eval(m, :(const again = 2))
        @test known_constant(nir, h) === nothing
        # Restrict the query to the world just after redefinition.
        w = Base.get_world_counter()
        nir.ext.valid_worlds = CC.WorldRange(w, w)
        @test something(known_constant(nir, h)) === 2
    end
    back = CC.IRCode(ir)
    @test back.stmts.type[1] === Core.Const((1, 2)) && back.argtypes[2] === Core.Const(2)
end

@testset "round trip reproduces untouched code" begin
    compared = 0
    for (f, tt) in corpus()
        codes = try
            Base.code_ircode(f, tt)
        catch
            continue
        end
        for (code, _) in codes
            normalized(code) && continue
            ir = IR(code)
            @test isempty(verify(ir; throw = false))
            back = CC.IRCode(ir)
            CC.verify_ir(back)
            d = differences(code, back)
            isempty(d) || @error "round trip of $f$tt differs" d[1:min(end, 5)]
            @test isempty(d)
            compared += 1
        end
    end
    @test compared > 100
end

# Julia 1.14 represents `cglobal` as `Expr(:foreignglobal)`. Earlier versions
# use a call. Check that both names and pointers survive a round trip and
# produce the same address after each lift.
jl_cglobal(p::Ptr{Cvoid}) = cglobal(Base.inferencebarrier(p), Cint)
@testset "the address of a C global" begin
    for (f, tt, inputs) in ((Base.generating_output, Tuple{Bool}, [(false,), (true,)]),
                            (Base.identify_package, Tuple{String}, [("Test",), ("NoSuchPackage",)]),
                            (jl_cglobal, Tuple{Ptr{Cvoid}}, [(Ptr{Cvoid}(UInt(64)),)]))
        code, _ = only(Base.code_ircode(f, tt))
        ir = IR(code)
        @test length(ops_of(ir, RegionIR.Kind(:julia, :foreignglobal))) ==
              count(s -> Meta.isexpr(s, :foreignglobal), code.stmts.stmt)
        back = CC.IRCode(ir)
        CC.verify_ir(back)
        @test normalized(code) || isempty(differences(code, back))
        @test isempty(rt_check(Any[], f, code, inputs))
    end
end

# Inference cannot prove that the branch condition is a `Bool`.
jl_anybranch(x) = (Base.inferencebarrier(x) ? 1 : 2) + 1

@testset "a branch on a condition that may not be a Bool" begin
    code = only(Base.code_ircode(jl_anybranch, Tuple{Any})).first
    for profile in (:cfg, :exits)
        ir = only(code_structured(jl_anybranch, Tuple{Any}; profile)).first
        checks = [op for op in ops_of(ir, RegionIR.K_JL_CHECK_BOOL)]
        @test length(checks) == 1
        @test !RegionIR.removable(ir, only(checks))
        back = CC.IRCode(ir)
        CC.verify_ir(back)
        profile == :cfg && @test isempty(differences(code, back))
        @test execute(back, true) == 2 && execute(back, false) == 3
        err = try execute(back, 1) catch e; e end
        @test err isa TypeError && err.func === :if
    end
    # A standalone check needs its own branch to preserve the original error.
    # A second use of its result must still see the checked value.
    for uses in (0, 1)
        ir = only(code_structured(jl_anybranch, Tuple{Any}; profile = :exits)).first
        blk = only(ops_of(ir, RegionIR.K_BLOCK))
        RegionIR.replace_uses!(ir, only(results(ir, blk)) => Literal(1))
        RegionIR.erase!(ir, blk)
        check = only(ops_of(ir, RegionIR.K_JL_CHECK_BOOL))
        if uses == 1
            ret = RegionIR.terminator(ir, RegionIR.ROOT)
            RegionIR.replace!(ir, ret, RegionIR.K_RETURN, only(results(ir, check));
                              edges = ((RegionIR.function_exit, ()),))
        end
        @test isempty(verify(ir; throw = false))
        back = CC.IRCode(ir)
        CC.verify_ir(back)
        @test execute(back, true) == (uses == 1 ? true : 2)
        @test execute(back, false) == (uses == 1 ? false : 2)
        err = try execute(back, 1) catch e; e end
        @test err isa TypeError && err.func === :if
    end
end

# The enclosing handler must still catch the `TypeError`.
jl_trycheck(x) = try
    Base.inferencebarrier(x) ? 10 : 20
catch e
    e isa TypeError && e.func === :if ? -1 : -2
end

@testset "a check without its branch inside a try" begin
    ir = only(code_structured(jl_trycheck, Tuple{Any}; profile = :exits)).first
    back = CC.IRCode(ir)        # The unchanged branch absorbs the check.
    @test !any(s -> s isa PhiNode && s.values == Any[false, true], back.stmts.stmt)
    blk = only(ops_of(ir, RegionIR.K_BLOCK))
    RegionIR.replace!(ir, blk => (Literal(5),))
    @test isempty(verify(ir; throw = false))
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test execute(back, true) == execute(back, false) == 5
    @test execute(back, 1) == -1
end

# `core.if`, `core.condbr` and `scf.condition` rely on a Boolean condition.
# The Julia layer requires a `Bool` literal or a value typed within `Bool`,
# such as the result of `julia.check_bool`.
@testset "the Julia layer's rule for branch conditions" begin
    problems(ir) = [i.message for i in verify(ir; throw = false)]
    function problems(f, ir)
        try
            f()
        catch err
            err isa RegionIR.VerifierError || rethrow()
        end
        return problems(ir)
    end
    notbool(ms) = any(contains("not a Bool"), ms)
    function anyif(checked)
        ir = IR([Any, Any])
        c = arguments(ir, ROOT)[2]
        b = RegionIR.Builder(ir)
        checked && (c = RegionIR.value!(b, RegionIR.K_JL_CHECK_BOOL, c; type = Bool))
        RegionIR.if!(b, c) do t, e, _
            RegionIR.yield!(t)
            RegionIR.yield!(e)
        end
        RegionIR.return!(b, Literal(7))
        ir.ext = fresh_info(Any[Tuple{}, Any])
        return ir
    end
    # Reject an unchecked condition even if DCE could erase the branch.
    @test notbool(problems(anyif(false)))
    # DCE can remove the branch once the separate check preserves its error.
    ir = anyif(true)
    verify(ir)
    @test RegionIR.dce!(ir) == (; ops = 1, slots = 0)
    chk = only(ops_of(ir, RegionIR.K_JL_CHECK_BOOL))
    @test any(contains("gives a Any"),
              problems(() -> RegionIR.settype!(ir, only(results(ir, chk)), Any), ir))
    # Converted IR follows the consumer's condition rules.
    ir = anyif(false)
    RegionIR.setlayer!(ir, JlOtherRules())
    @test isempty(problems(ir))
    # Bypass the imported check with the original condition or a global.
    ir = only(code_structured(jl_anybranch, Tuple{Any}; profile = :cfg)).first
    br = only(ops_of(ir, K_CONDBR))
    x = arguments(ir, ROOT)[2]
    @test notbool(problems(() -> RegionIR.setoperand!(ir, RegionIR.Use(br, 1), x), ir))
    @test notbool(problems(() -> RegionIR.setoperand!(ir, RegionIR.Use(br, 1),
                                                      GlobalRef(Base, :jl_flag)), ir))
    RegionIR.setoperand!(ir, RegionIR.Use(br, 1), Literal(true))
    @test isempty(problems(ir))
    # Expansion uses the `scf.while` condition in a `core.if`.
    ir = only(code_structured(jl_anywhile, Tuple{Any, Int}; profile = :single_exit)).first
    cond = only(ops_of(ir, RegionIR.K_SCF_CONDITION))
    x = arguments(ir, ROOT)[2]
    @test notbool(problems(() -> RegionIR.setoperand!(ir, RegionIR.Use(cond, 1), x), ir))
    # Both lifts can replace a single-input `Bool` phi with a quoted `Bool`
    # or a value of type `Union{}`. Keep the phi for a binding partition
    # because Julia can read the binding at the use site.
    inputs = Any[(QuoteNode(true), Any, 1), (Argument(2), Union{}, 1)]
    VERSION >= v"1.15-" && push!(inputs, (Base.lookup_binding_partition(
        Base.get_world_counter(), GlobalRef(@__MODULE__, :JL_TRUE)), Any, 0))
    for (x, argtype, aliased) in inputs, profile in (:exits, :single_exit)
        code = build_ir([
            (stmts = [(GotoNode(2), Any)], succs = [2]),
            (stmts = [(PhiNode(Int32[1], Any[x]), Bool), (GotoIfNot(SSAValue(2), 4), Any)],
             succs = [3, 4]),
            (stmts = [(ReturnNode(1), Any)], succs = Int[]),
            (stmts = [(ReturnNode(2), Any)], succs = Int[]),
        ], Any[Tuple{}, argtype])
        entry_preds!(code)
        ir = RegionIR.IR(code)
        @test RegionIR.lift!(ir; profile).aliased == aliased
        @test isempty(verify(ir; profile, throw = false))
        argtype === Union{} || @test execute(CC.IRCode(ir), nothing) == 1
    end
end

# Julia represents an undefined slot by omitting a phi edge. Only transfer
# inputs have this representation on export.
@testset "the Julia layer's rule for absent operands" begin
    # Defer verification so the tests can inspect deliberately invalid IR.
    lift() = unchecked(() -> only(code_structured(jl_absentf, Tuple{Int, Bool};
                                                  profile = :single_exit)).first)
    messages(ir) = [i.message for i in verify(ir; throw = false)]
    rule = ": in Julia IR only what a transfer passes to a slot can be undefined"
    call(ir) = first(ops_of(ir, K_JL_CALL))
    for (role, i, msg) in ((:args, 1, "operand 2 (`args`) is absent"),
                           (:callee, 0, "operand 1 (`callee`) is absent"))
        ir = lift()
        RegionIR.setoperand!(ir, i == 0 ? RegionIR.Use(ir, call(ir), role) :
                                          RegionIR.Use(ir, call(ir), role, i), Absent())
        @test messages(ir) == [msg * rule]
        # After conversion the consumer decides where absence is legal.
        RegionIR.setlayer!(ir, JlOtherRules())
        @test isempty(messages(ir))
    end
    # With `DEBUG` enabled, the edit itself must fail.
    ir = only(code_structured(jl_absentf, Tuple{Int, Bool}; profile = :single_exit)).first
    @test_throws RegionIR.VerifierError RegionIR.setoperand!(ir, RegionIR.Use(ir, call(ir), :args, 1), Absent())
    # A value-returning `ReturnNode` requires a defined operand.
    ir = lift()
    ret = only(ops_of(ir, K_RETURN))
    RegionIR.setoperand!(ir, RegionIR.Use(ret, 1), Absent())
    @test messages(ir) == ["operand 1 (`value`) is absent" * rule]
    @test_throws "cannot export Absent()" CC.IRCode(ir)
    # Report the missing condition once, without an extra type error.
    ir = lift()
    RegionIR.setoperand!(ir, RegionIR.Use(only(ops_of(ir, RegionIR.K_IF)), 1), Absent())
    @test messages(ir) == ["operand 1 (`cond`) is absent" * rule]
    # An absent yield leaves the `if` result undefined on that path.
    # Export omits the corresponding phi edge.
    ir = lift()
    y = terminator(ir, RegionIR.region(ir, only(ops_of(ir, RegionIR.K_IF)), :then))
    RegionIR.setoperand!(ir, RegionIR.Use(y, 1), Absent())
    @test isempty(messages(ir))
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test execute(back, 2, false) == 2
    # Compare the verifier's transfer inputs with `transfers` for CFG edges,
    # yields, initial loop values and `scf.condition` payloads.
    for (f, argtypes) in ((jl_absentf, Tuple{Int, Bool}), (jl_anywhile, Tuple{Any, Int}),
                          (jl_absentloop, Tuple{Int})),
        (profile, promote) in ((:cfg, false), (:exits, false), (:single_exit, false),
                               (:single_exit, true))
        ir = only(code_structured(f, argtypes; profile, promote)).first
        @test transfer_inputs_agree(ir)
    end
    # The owner of an applied region uses what it yields, so that must be defined.
    ir = lift()
    x = arguments(ir, ROOT)[2]
    m = RegionIR.add!(RegionIR.Builder(ir, RegionIR.before(terminator(ir, ROOT))), JL_MAP, x;
                      types = (Int,), regions = 1, region_args = ((Int,),))
    RegionIR.yield!(RegionIR.Builder(ir, only(regions(ir, m))), Absent())
    @test messages(ir) == ["operand 1 (`values`) is absent" * rule]
end

@testset "roles of julia.new" begin
    ir = only(code_structured(jl_newsome, Tuple{Int}; profile = :single_exit)).first
    new = only(ops_of(ir, RegionIR.Kind(:julia, :new)))
    x = arguments(ir, ROOT)[2]
    @test RegionIR.operand(ir, new, :type) == Literal(Some{Int})
    @test collect(operands(ir, new, :args)) == [x]
    @test operands(ir, new)[2:end] == operands(ir, new, :args)
    @test execute(CC.IRCode(ir), 3) == Some(3)
end

@testset "normalization" begin
    # Dropping an unreachable block also removes its phi input.
    ir = build_ir([
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1, 2], Any[1, 2]), Int), (ReturnNode(SSAValue(3)), Any)],
         succs = Int[]),
    ], Any[Tuple{}])
    r = IR(ir)
    @test length(regions(r, first(ops(r, ROOT)))) == 2
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test length(back.cfg.blocks) == 2
    @test execute(back) == 1

    # The `cfg` operands supply entry inputs to the first block's phis,
    # including when a backedge also reaches it.
    ir = build_ir([
        (stmts = [(PhiNode(Int32[0, 2], Any[0, SSAValue(2)]), Int),
                  (Expr(:call, Base.add_int, SSAValue(1), 1), Int),
                  (Expr(:call, Base.slt_int, SSAValue(2), Argument(2)), Bool),
                  (GotoIfNot(SSAValue(3), 3), Any), ], succs = [2, 3]),
        (stmts = [(GotoNode(1), Any)], succs = [1]),
        (stmts = [(ReturnNode(SSAValue(2)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    entry_preds!(ir)
    r = IR(ir)
    cfg = first(ops(r, ROOT))
    @test length(regions(r, cfg)) == 3
    @test [o for o in operands(r, cfg)] == [Literal(0)]
    @test isempty(verify(r; throw = false))
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test isempty(differences(ir, back))
    @test execute(back, 5) == 5

    ir = build_ir([
        (stmts = [(PhiNode(Int32[0], Any[7]), Int), (ReturnNode(SSAValue(1)), Any)],
         succs = Int[]),
    ], Any[Tuple{}])
    entry_preds!(ir)
    CC.verify_ir(ir)
    r = structurize(ir; profile = :cfg)
    back = CC.IRCode(r)
    @test isempty(differences(ir, back))
    @test execute(back) == 7

    # Before compaction, a deleted statement can precede a block's phis.
    ir = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(nothing, Nothing), (PhiNode(Int32[1, 2], Any[1, 2]), Int),
                  (ReturnNode(SSAValue(4)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(ir)
    r = IR(ir)
    @test length(arguments(r, regions(r, first(ops(r, ROOT)))[3])) == 1
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test execute(back, true) == 2 && execute(back, false) == 1
    # A literal can also precede the phis.
    ir = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(42, Int), (PhiNode(Int32[1, 2], Any[1, 2]), Int),
                  (Expr(:call, Base.add_int, SSAValue(3), SSAValue(4)), Int),
                  (ReturnNode(SSAValue(5)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    entry_preds!(ir)
    r = IR(ir)
    @test isempty(verify(r; throw = false))
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test execute(back, true) == 44 && execute(back, false) == 43

    # A nonreturning call ends the block. The following block is dead.
    ir = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 4]),
        (stmts = [(Expr(:call, GlobalRef(Core, :throw), ErrorException("no")), Union{})],
         succs = Int[]),
        (stmts = [(ReturnNode(1), Any)], succs = Int[]),
        (stmts = [(ReturnNode(2), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    ir.stmts.stmt[1] = GotoIfNot(Argument(2), 4)
    entry_preds!(ir)
    CC.verify_ir(ir)
    r = IR(ir)
    @test isempty(verify(r; throw = false))
    @test length(regions(r, first(ops(r, ROOT)))) == 3
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test execute(back, false) == 2
    @test_throws ErrorException execute(back, true)
end

@testset "conditional branches to one block" begin
    # Julia rejects a `GotoIfNot` that jumps to its fallthrough block.
    # Split one edge even when both pass the same arguments. Preserve
    # evaluation of the condition.
    for args in (((), ()), ((Literal(1),), (Literal(1),)), ((Literal(1),), (Literal(2),)))
        nargs = length(args[1])
        ir = IR([Any, Bool])
        _, c = arguments(ir, ROOT)
        b = RegionIR.Builder(ir)
        cfg!(b, [Type[], Type[Int for _ in 1:nargs]]) do (b1, b2), cfg
            r2 = regions(ir, cfg)[2]
            condbr!(b1, c, r2 => args[1], r2 => args[2])
            RegionIR.return!(b2, nargs == 0 ? Literal(0) : only(arguments(ir, r2)))
        end
        RegionIR.unreachable!(b)
        ir.ext = fresh_info(Any[Tuple{}, Bool])
        verify(ir)
        back = CC.IRCode(ir)
        CC.verify_ir(back)
        want = nargs == 0 ? 0 : args[1][1].value
        @test execute(back, true) == want
        @test execute(back, false) == (nargs == 0 ? 0 : args[2][1].value)
        # A non-Boolean condition still throws.
        back.argtypes[2] = Any
        @test_throws TypeError rt_lower(back)(nothing)
    end
end

@testset "undefined phi inputs" begin
    # Compare a missing edge with an explicitly unassigned input.
    vals = Vector{Any}(undef, 2)
    vals[2] = 2
    ir = build_ir([
        (stmts = [(GotoIfNot(Argument(2), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1], Any[1]), Int),
                  (PhiNode(Int32[2, 1], vals), Int),
                  (ReturnNode(Argument(2)), Any)], succs = Int[]),
    ], Any[Tuple{}, Bool])
    r = IR(ir)
    verify(r)
    b2 = regions(r, first(ops(r, ROOT)))[2]
    @test all(o -> o == Absent(), arguments(r, only(edges(r, terminator(r, b2)))))
    back = CC.IRCode(r)
    CC.verify_ir(back)
    p1, p2 = back.stmts.stmt[3], back.stmts.stmt[4]
    @test phi_inputs(p1) == Set([(Int32(1), 1)])
    @test phi_inputs(p2) == Set([(Int32(1), 2)])
    @test execute(back, true) == true
end

@testset "a phi input wider than the phi" begin
    # Keep an `Any` input to an `Int` phi without inserting a `pi`.
    ir = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Base, :inferencebarrier), Argument(2)), Any),
                  (GotoIfNot(Argument(3), 3), Any)], succs = [2, 3]),
        (stmts = [(GotoNode(3), Any)], succs = [3]),
        (stmts = [(PhiNode(Int32[1, 2], Any[SSAValue(1), 0]), Int),
                  (ReturnNode(SSAValue(4)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int, Bool])
    entry_preds!(ir)
    r = IR(ir)
    @test isempty(verify(r; throw = false))
    @test isempty(ops_of(r, K_JL_PI))
    arg = only(arguments(r, regions(r, first(ops(r, ROOT)))[3]))
    @test RegionIR.type(r, arg) === Int
    back = CC.IRCode(r)
    @test isempty(differences(ir, back))
    @test execute(back, 3, false) == 3
end

@testset "quoting and bindings" begin
    # A bare `GlobalRef` names a binding. Quoted references, including
    # an `SSAValue` nested inside quoted data, are literals.
    ir = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Core, :tuple), GlobalRef(Base, :pi),
                        QuoteNode(GlobalRef(Base, :pi)), QuoteNode(SSAValue(1)),
                        QuoteNode(Expr(:call, :f, SSAValue(1)))), Tuple),
                  (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    ir = current_worlds(ir)
    r = IR(ir)
    call = only(ops_of(r, K_JL_CALL))
    f, g, q, s, e = operands(r, call)
    @test f isa GlobalRef && g isa GlobalRef
    @test q isa Literal && q.value == QuoteNode(GlobalRef(Base, :pi))
    @test s isa Literal && s.value == QuoteNode(SSAValue(1))
    @test e isa Literal
    # None of these operands adds an SSA use.
    @test !any(Base.Fix2(isa, Value), operands(r, call))
    back = CC.IRCode(r)
    @test back.stmts.stmt[1] == ir.stmts.stmt[1]
    t = execute(back)
    @test t[1] === Base.pi && t[2] == GlobalRef(Base, :pi) && t[3] == SSAValue(1)
    @test t[4] == Expr(:call, :f, SSAValue(1))
    @test something(known_constant(r, q)) === GlobalRef(Base, :pi)
    @test something(known_constant(r, g)) === Base.pi
    # An edit can supply a literal reference without a quote. Export quotes
    # it to prevent Julia from reading the global or SSA value.
    RegionIR.setoperand!(r, RegionIR.Use(call, 3), Literal(GlobalRef(@__MODULE__, :jl_never_defined)))
    RegionIR.setoperand!(r, RegionIR.Use(call, 4), Literal(SSAValue(1)))
    t = execute(CC.IRCode(r))
    @test t[2] == GlobalRef(@__MODULE__, :jl_never_defined) && t[3] == SSAValue(1)
    # Data fields such as `meta` arguments retain their original quoting.
    meta = Expr(:meta, :probe, GlobalRef(Base, :pi))
    ir = build_ir([(stmts = [(meta, Any), (ReturnNode(nothing), Any)], succs = Int[])], Any[Tuple{}])
    @test CC.IRCode(IR(current_worlds(ir))).stmts.stmt[1] == meta

    # Reject an SSA reference hidden in an unquoted expression.
    ir = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Core, :tuple), 1), Tuple),
                  (Expr(:call, GlobalRef(Core, :tuple), Expr(:foo, SSAValue(1))), Tuple),
                  (ReturnNode(SSAValue(2)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    err = try IR(ir) catch e; e end
    @test err isa ImportError && err.stmt == 2 && occursin("%1", err.message)
    # Reject heads without codecs.
    ir = build_ir([
        (stmts = [(Expr(:mystery, 1), Any), (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    err = try IR(ir) catch e; e end
    @test err isa ImportError && occursin("mystery", err.message)
    # Reject missing destinations even when the CFG lists them as successors.
    code, _ = only(Base.code_ircode(jl_anywhile, Tuple{Int, Int}))
    k = findfirst(x -> x isa GotoNode, code.stmts.stmt)
    for label in (999, length(code.cfg.blocks) + 1)
        code.stmts.stmt[k] = GotoNode(label)
        err = try IR(code) catch e; e end
        @test err isa ImportError && err.stmt == k && occursin("block $label", err.message)
    end
    b = CC.block_for_inst(code.cfg, k)
    code.cfg.blocks[b].succs[1] = 999
    err = try IR(code) catch e; e end
    @test err isa ImportError && err.stmt == k && err.loc == RegionIR.stmt_loc(code, k) &&
          occursin("successor 999", err.message)
end

@testset "Julia metadata holds only literal fields" begin
    code, _ = only(Base.code_ircode(identity, (Int,)))
    ir = unchecked(() -> structurize(code))
    arg = last(arguments(ir, ROOT))
    ret = terminator(ir, ROOT)
    meta = RegionIR.insert!(ir, RegionIR.before(ret), RegionIR.Kind(:julia, :meta),
                            Literal(:probe), arg; types = (Any,))
    @test any(i -> i.op == meta && occursin("literal", i.message), verify(ir; throw = false))
    @test_throws ArgumentError CC.IRCode(ir)

    cyclic = Expr(:tuple)
    push!(cyclic.args, cyclic, Argument(2))
    for x in (Argument(2), SSAValue(1), Expr(:tuple, Argument(2)), Core.SlotNumber(1), cyclic)
        RegionIR.setoperand!(ir, RegionIR.Use(meta, 2), Literal(x))
        @test_throws RegionIR.VerifierError verify(ir)
        @test_throws ArgumentError CC.IRCode(ir)
    end
    for x in (GlobalRef(Base, :identity), QuoteNode(Argument(2)))
        RegionIR.setoperand!(ir, RegionIR.Use(meta, 2), Literal(x))
        verify(ir)
        out = CC.IRCode(ir)
        @test first(out.stmts.stmt) == Expr(:meta, :probe, x)
        @test isempty(verify(IR(out)))
    end
end

@testset "loop initializers use Julia operand types" begin
    ir = IR(Any[Tuple{}]; ext = fresh_info(Any[Tuple{}]))
    b = RegionIR.Builder(ir)
    init = Literal(QuoteNode(:x))
    RegionIR.batch!(ir) do
        loop = RegionIR.loop!(b, init; types = (Symbol,)) do body, (x,), lp
            @test RegionIR.type(ir, x) === Symbol
            RegionIR.break!(body, lp, x)
        end
        RegionIR.return!(b, RegionIR.result(ir, loop))
    end
    verify(ir)
    @test execute(CC.IRCode(ir)) === :x
end

@testset "an upsilon writes at most one value and has no SSA users" begin
    code, _ = only(Base.code_ircode(conditional_upsilon, (Int,)))
    for extra in (true, false)
        ir = unchecked(() -> IR(code))
        u = first(ops_of(ir, K_JL_UPSILON))
        if extra
            RegionIR.insert!(ir, RegionIR.after(u), K_JL_UPSILON, Literal(1), Literal(2);
                             types = (Int,))
        else
            RegionIR.insert!(ir, RegionIR.after(u), K_JL_VALUE, RegionIR.result(ir, u);
                             types = (Any,))
        end
        @test any(i -> occursin("upsilon", i.message), verify(ir; profile = :cfg, throw = false))
        @test_throws ArgumentError CC.IRCode(ir)
    end
end

@testset "each upsilon writes to one phic" begin
    code, _ = only(Base.code_ircode(conditional_upsilon, (Int,)))
    ir = unchecked(() -> IR(code))
    p = only(ops_of(ir, K_JL_PHIC))
    writes = operands(ir, p, :upsilons)
    T = RegionIR.type(ir, RegionIR.result(ir, p))
    # Even one shared write is invalid. Check both boundaries without running it.
    q = RegionIR.insert!(ir, RegionIR.after(p), K_JL_PHIC, first(writes); types = (T,))
    issues = verify(ir; profile = :cfg, throw = false)
    @test any(i -> i.op == q && occursin("already", i.message), issues)
    @test_throws ArgumentError CC.IRCode(ir)
    RegionIR.setlayer!(ir, JlOtherRules())
    @test isempty(verify(ir; profile = :cfg, throw = false))

    # A phic must list each write at most once.
    ir = unchecked(() -> IR(code))
    p = only(ops_of(ir, K_JL_PHIC))
    RegionIR.setoperand!(ir, RegionIR.Use(ir, p, :upsilons, 2),
                         first(operands(ir, p, :upsilons)))
    @test_throws RegionIR.VerifierError verify(ir)
    @test_throws ArgumentError CC.IRCode(ir)
    @test_throws RegionIR.LiftError RegionIR.lift!(ir)

    # A token can name a live operation of the wrong kind.
    ir = unchecked(() -> IR(code))
    p = only(ops_of(ir, K_JL_PHIC))
    RegionIR.setoperand!(ir, RegionIR.Use(ir, p, :upsilons, 1),
                         RegionIR.Token(only(ops_of(ir, K_JL_ENTER))))
    @test any(i -> i.op == p && occursin("upsilon", i.message),
              verify(ir; profile = :cfg, throw = false))
    @test_throws ArgumentError CC.IRCode(ir)

    # Independent writes of the same values can feed two reads.
    ir = IR(code)
    p = only(ops_of(ir, K_JL_PHIC))
    copies = map(operands(ir, p, :upsilons)) do t
        u = t.op
        U = RegionIR.type(ir, RegionIR.result(ir, u))
        RegionIR.Token(RegionIR.insert!(ir, RegionIR.after(u), K_JL_UPSILON,
                                        operands(ir, u)...; types = (U,)))
    end
    q = RegionIR.insert!(ir, RegionIR.after(p), K_JL_PHIC, copies...; types = (T,))
    RegionIR.replace_uses!(ir, RegionIR.result(ir, p) => RegionIR.result(ir, q))
    verify(ir; profile = :cfg)
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test isempty(rt_compare(Any[], conditional_upsilon, rt_lower(back), [(-1,), (3,), (7,)]))
end

@testset "exception handling" begin
    # Only one branch updates the value that reaches the handler.
    code, _ = only(Base.code_ircode(conditional_upsilon, (Int,)))
    r = IR(code)
    verify(r)
    phic = only(ops_of(r, K_JL_PHIC))
    ups = [o.op for o in operands(r, phic)]
    @test all(u -> kind(r, u) == K_JL_UPSILON, ups)
    @test length(ups) >= 2
    back = CC.IRCode(r)
    @test isempty(differences(code, back))
    @test isempty(rt_compare(Any[], conditional_upsilon, rt_lower(back), [(-1,), (3,), (7,)]))
    # Making an arm unreachable also removes its upsilon from the exported phic.
    br = only(filter(op -> kind(r, op) == K_CONDBR &&
                           any(u -> RegionIR.encloses(r, RegionIR.parent(r, u),
                                                      RegionIR.entry_region(target(r, edges(r, op)[1]))) ||
                                    RegionIR.parent(r, u) == RegionIR.entry_region(target(r, edges(r, op)[1])),
                               ups), all_ops(r)))
    skip = edges(r, br)[2]
    RegionIR.replace!(r, br, K_BR; edges = ((target(r, skip), [o for o in arguments(r, skip)]),))
    verify(r; profile = :cfg)
    back = CC.IRCode(r)
    CC.verify_ir(back)
    @test rt_lower(back)(7) == 0

    # An upsilon without a value marks an undefined path. Exercise two
    # handlers with phics and an `enter` that passes block arguments.
    thr = (Expr(:call, Core.throw, ErrorException("a")), Union{})
    ir = build_ir([
        (stmts = [(Core.EnterNode(3), Any)], succs = [2, 3]),
        (stmts = [(Core.UpsilonNode(), Union{}), thr, (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(Core.PhiCNode(Any[SSAValue(2)]), Union{}), (Core.EnterNode(5), Any)],
         succs = [4, 5]),
        (stmts = [(PhiNode(Int32[3], Any[SSAValue(5)]), Union{}),
                  (PhiNode(Int32[3], Any[SSAValue(5)]), Any),
                  (Core.UpsilonNode(SSAValue(7)), Union{}), thr, (ReturnNode(), Union{})],
         succs = Int[]),
        (stmts = [(Core.PhiCNode(Any[SSAValue(9)]), Union{}),
                  (Expr(:pop_exception, SSAValue(6)), Nothing), (GotoNode(6), Any)],
         succs = [6]),
        (stmts = [(Expr(:pop_exception, SSAValue(1)), Nothing),
                  (ReturnNode(Argument(2)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    ir.stmts.flag .= UInt32(0)
    entry_preds!(ir; handlers = [3, 5])
    CC.verify_ir(ir)
    r = IR(ir)
    verify(r)
    valueless = filter(u -> isempty(operands(r, u)), ops_of(r, K_JL_UPSILON))
    @test length(valueless) == 1
    @test length(ops_of(r, K_JL_PHIC)) == 2
    back = CC.IRCode(r)
    @test isempty(differences(ir, back))
    @test execute(back, 5) == 5

    # A scope-only `enter` has no handler edge.
    scoped(x) = @with JL_SV_TEST => x begin; x + 1 end
    code, _ = only(Base.code_ircode(scoped, (Int,)))
    @test any(s -> s isa Core.EnterNode && s.catch_dest == 0, code.stmts.stmt)
    r = IR(code)
    enter = only(ops_of(r, K_JL_ENTER))
    @test length(edges(r, enter)) == 1
    @test length(operands(r, enter)) == 1          # the scope
    back = CC.IRCode(r)
    @test isempty(differences(code, back))
    @test execute(back, 3) == 4
end

@testset "constant bindings over the IR's worlds" begin
    @static if VERSION >= v"1.12-"
        # The binding changes within the IR's world range.
        @eval const jl_switching = jl_first_callee
        w1 = Base.get_world_counter()
        @eval const jl_switching = jl_second_callee
        w2 = Base.get_world_counter()
        ir = build_ir([
            (stmts = [(Expr(:call, GlobalRef(@__MODULE__, :jl_switching), Argument(2)), Int),
                      (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
        ], Any[Tuple{}, Int])
        the_callee(code) = (r = IR(code); callee(r, only(ops_of(r, K_JL_CALL))))
        @test the_callee(with_worlds(ir, w1, w2)) === nothing
        @test something(the_callee(with_worlds(ir, w2, w2))) === jl_second_callee
        @test something(the_callee(with_worlds(ir, w1, w1))) === jl_first_callee
    end
    # A global with a singleton type can still be unassigned.
    @eval global jl_typed_global::typeof(jl_first_callee)
    ir = build_ir([
        (stmts = [(Expr(:call, GlobalRef(@__MODULE__, :jl_typed_global), Argument(2)), Int),
                  (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    r = IR(current_worlds(ir))
    call = only(ops_of(r, K_JL_CALL))
    @test callee(r, call) === nothing
    @test !callee_is(r, call, jl_first_callee)
end

@testset "an IR assembled with Julia semantics" begin
    # Julia 1.11 cannot redefine a constant.
    @static if VERSION >= v"1.12-"
        @eval const jl_assembled = jl_first_callee
        w = Base.get_world_counter()
        @eval const jl_assembled = jl_second_callee
    else
        w = Base.get_world_counter()
    end
    ir = IR(JuliaInfo, (Core.Const(+), Int, Int); world = w)
    f, x, y = arguments(ir, ROOT)
    @test type(ir, f) === typeof(+) && lattice(ir, f) === Core.Const(+)
    @test lattice(ir, x) === Int
    b = Builder(ir)
    s = value!(b, K_JL_CALL, Literal(Base.add_int), x, y; type = Int)
    return!(b, s)
    verify(ir; profile = :single_exit)
    @test !removable(ir, only(ops_of(ir, K_RETURN))) && removable(ir, defining_op(ir, s))
    @static if VERSION >= v"1.12-"
        @test julia_info(ir).valid_worlds == CC.WorldRange(w, w)
        @test something(known_constant(ir, GlobalRef(@__MODULE__, :jl_assembled))) ===
              jl_first_callee
    end
    @test execute(CC.IRCode(ir), 2, 3) == 5
end

@testset "a phi on an enter's edge takes its token" begin
    # Adapt the nested-handler case so the second phi takes the enter's token.
    thr = (Expr(:call, Core.throw, ErrorException("a")), Union{})
    ir = build_ir([
        (stmts = [(Core.EnterNode(3), Any)], succs = [2, 3]),
        (stmts = [thr, (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(Expr(:pop_exception, SSAValue(1)), Nothing), (Core.EnterNode(5), Any)],
         succs = [4, 5]),
        (stmts = [(PhiNode(Int32[3], Any[SSAValue(5)]), Any), thr,
                  (ReturnNode(), Union{})], succs = Int[]),
        (stmts = [(Expr(:pop_exception, SSAValue(5)), Nothing),
                  (ReturnNode(Argument(2)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    ir.stmts.flag .= UInt32(0)
    entry_preds!(ir; handlers = [3, 5])
    CC.verify_ir(ir)
    r = IR(ir)
    @test isempty(verify(r; throw = false))
    enter = ops_of(r, K_JL_ENTER)[2]
    @test (only(arguments(r, edges(r, enter)[1]))) == only(results(r, enter))
    back = CC.IRCode(r)
    @test isempty(differences(ir, back))
    @test execute(back, 5) == 5

    # Both edges reach one block, but each must give the phi a distinct
    # predecessor. Julia enters the handler through a separate block,
    # so the handler edge cannot supply a value.
    function enter_to_one_block(handler_arg, scope...)
        ir = IR([Any])
        b = RegionIR.Builder(ir)
        cfg!(b, [Type[], Type[Int]]) do (b1, b2), cfg
            r2 = regions(ir, cfg)[2]
            en = RegionIR.add!(b1, K_JL_ENTER, scope...; types = (Any,),
                               edges = ((RegionIR.entry(r2), (Literal(1),)),
                                        (RegionIR.entry(r2), (handler_arg,))))
            RegionIR.add!(b2, RegionIR.K_JL_POP_EXCEPTION, RegionIR.Token(en);
                          types = (Nothing,))
            RegionIR.return!(b2, only(arguments(ir, r2)))
        end
        RegionIR.unreachable!(b)
        ir.ext = fresh_info(Any[Tuple{}])
        return ir
    end
    # Skip execution because this fixture returns with the handler installed.
    good = enter_to_one_block(Absent())
    verify(good)
    back = CC.IRCode(good)
    CC.verify_ir(back)
    # Block 1 supplies the handler edge, block 2 the normal edge via a jump,
    # and block 0 the virtual handler entry.
    @test sort(back.cfg.blocks[3].preds) == [0, 1, 2]
    @test only(filter(s -> s isa PhiNode, back.stmts.stmt)).edges == Int32[2]
    scopes = enter_to_one_block(Absent(), Literal(1), Literal(2))
    @test any(i -> occursin("scope", i.message), verify(scopes; throw = false))
    @test_throws ArgumentError CC.IRCode(scopes)
    bad = enter_to_one_block(Literal(2))
    @test any(i -> i.op == only(ops_of(bad, K_JL_ENTER)) && occursin("handler edge", i.message),
              verify(bad; throw = false))
    @test_throws ArgumentError CC.IRCode(bad)
    RegionIR.setlayer!(bad, JlOtherRules())
    @test isempty(verify(bad; throw = false))
end

@static if VERSION < v"1.12-"
@testset "assigning an expression to a global" begin
    global jl_assigned = 0
    ir = build_ir([
        (stmts = [(Expr(:(=), GlobalRef(@__MODULE__, :jl_assigned),
                        Expr(:call, GlobalRef(Base, :add_int), Argument(2), 1)), Any),
                  (ReturnNode(nothing), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    entry_preds!(ir)
    info = CC.MethodResultPure()
    ir.stmts.info[1] = info
    r = IR(ir)
    @test isempty(verify(r; throw = false))
    call = only(ops_of(r, K_JL_CALL))
    @test julia_info(r).info[call] === info
    assign = only(ops_of(r, RegionIR.codec_kind(:(=))))
    @test julia_info(r).info[assign] === CC.NoCallInfo()
    execute(CC.IRCode(r), 41)
    @test jl_assigned == 42
end
end

@testset "operations as Julia statements" begin
    # Round trips above cover ordinary statements. Export handles phics separately.
    statement = RegionIR.statement
    # `f` maps an upsilon's value and a phic's tokens.
    code, _ = only(Base.code_ircode(conditional_upsilon, (Int,)))
    ir = IR(code)
    ups = ops_of(ir, K_JL_UPSILON)
    phic = only(ops_of(ir, K_JL_PHIC))
    @test all(u -> statement(o -> (o,), ir, u) == Core.UpsilonNode((only(operands(ir, u)),)), ups)
    s = statement(o -> o isa RegionIR.Token ? o.op : o, ir, phic)
    @test s isa Core.PhiCNode && s.values == Any[o.op for o in operands(ir, phic)] &&
          Set(s.values) == Set(ups)
    @test_throws ArgumentError statement(ir, phic)
    f(x) = x > 0 ? x + 1 : Base.inferencebarrier(x)::Int
    ir = only(code_structured(f, Tuple{Int})).first
    x = arguments(ir, ROOT)[2]
    call = first(ops_of(ir, K_JL_CALL))
    s = statement(ir, call)
    @test s.head === :call && s.args[3] === x && !(s.args[1] isa RegionIR.Value)
    @test statement(o -> o isa Literal ? o : nothing, ir, call).args[2] == Literal(0)
    # Reject control flow before calling `f`.
    calls = Ref(0)
    count_f = o -> (calls[] += 1; o)
    for op in all_ops(ir)
        k = kind(ir, op)
        RegionIR.isterminator(k) || RegionIR.ownsregions(k) || continue
        @test_throws ArgumentError statement(count_f, ir, op)
    end
    @test calls[] == 0
    # Operations from other dialects have no Julia statement form.
    t = IR([Int])
    b = RegionIR.Builder(t)
    a = RegionIR.add!(b, K_TEST_ADD, arguments(t, ROOT)[1], Literal(1); types = (Int,))
    @test_throws ArgumentError statement(t, a)
    # Check `hasstatement` against `statement` for every imported operation.
    for (code, profile) in ((only(Base.code_ircode(conditional_upsilon, (Int,)))[1], :cfg),
                            (only(Base.code_ircode(f, (Int,)))[1], :exits))
        ir = RegionIR.structurize(code; profile)
        for op in all_ops(ir)
            k = kind(ir, op)
            gives = try
                statement(o -> o isa RegionIR.Token ? o.op : o, ir, op)
                true
            catch e
                e isa ArgumentError || rethrow()
                false
            end
            @test RegionIR.hasstatement(k) == gives
        end
    end
    @test !RegionIR.hasstatement(K_TEST_ADD) && !RegionIR.hasstatement(RegionIR.K_JL_CHECK_BOOL)
    @test !RegionIR.hasstatement(RegionIR.K_CELL) && RegionIR.hasstatement(K_JL_CALL)
end

@testset "source locations" begin
    code, _ = only(Base.code_ircode(conditional_upsilon, (Int,)))
    r = IR(code)
    op = first(ops_of(r, K_JL_UPSILON))
    stack = source_location(r, op)
    @test !isempty(stack)
    @test any(n -> endswith(string(n.file), "julia.jl"), stack)
    # Frames start with the outermost method.
    name(m) = m isa Core.MethodInstance ? m.def.name : m isa Method ? m.name : m
    code, _ = only(Base.code_ircode(jl_loc_outer, (Int,)))
    r = IR(code)
    leaf = only(op for op in all_ops(r) if kind(r, op) in (K_JL_INVOKE, K_JL_CALL) &&
                callee_is(r, op, jl_loc_leaf))
    stack = source_location(r, leaf)
    @test [name(f.method) for f in stack] == [:jl_loc_outer, :jl_loc_inner]
    @test [f.line for f in stack] == [JL_LOC_LINE + 2, JL_LOC_LINE + 1]
    @test all(f -> endswith(string(f.file), "julia.jl"), stack)
    @test stack[1] isa RegionIR.SourceLocation
    # The `cfg` added during import has no source location.
    @test source_location(r, first(ops(r, ROOT))) == RegionIR.SourceLocation[]
    # Hand-built IR can lack debug information, as in cuTile's tests.
    h = IR(Any[Int])
    local ret
    RegionIR.batch!(h) do
        RegionIR.setlayer!(h, RegionIR.JuliaInfo(Any[Int], Any[], Expr[], nothing, nothing))
        ret = RegionIR.return!(RegionIR.Builder(h), arguments(h, ROOT)[1])
    end
    @test source_location(h, ret) == RegionIR.SourceLocation[]
end

end

# Exercise constant, mutable, imported, deprecated and undefined bindings.
# A constant binding can itself refer to a mutable object.
module JLB
const K = 3
const KV = [1]
global G = 4
module Inner
export IK
const IK = 5
end
using .Inner
const OLD = 6
Base.@deprecate_binding OLDNAME OLD false
const Q = QuoteNode(13)
end

jl_positions(x::Int, c::Bool) = (c ? x : x + 1) * 2

# For each binding and operand position, compare `verify` with the running
# Julia version's verifier after export.
@testset "bindings in value positions, against Julia's verifier" begin
    bindings = [GlobalRef(JLB, :K), GlobalRef(JLB, :KV), GlobalRef(JLB, :IK),
                GlobalRef(JLB, :G), GlobalRef(JLB, :undefined_name), GlobalRef(Base, :pi),
                GlobalRef(Base, :identity), GlobalRef(Core, :Int),
                GlobalRef(Core.Intrinsics, :add_int), GlobalRef(Base, :add_int)]
    first_call(ir) = first(ops_of(ir, K_JL_CALL))
    function ins!(ir, k, os...; attributes = (;), type = Any)
        RegionIR.insert!(ir, RegionIR.after(first_call(ir)), k, os...; types = (type,), attributes)
    end
    positions = [
        "callee" => (ir, g) -> ins!(ir, K_JL_CALL, g, Literal(1)),
        "argument" => (ir, g) -> ins!(ir, K_JL_CALL, Literal(identity), g),
        "new" => (ir, g) -> ins!(ir, RegionIR.Kind(:julia, :new), Literal(Some{Any}), g),
        "pi" => (ir, g) -> ins!(ir, RegionIR.K_JL_PI, g; attributes = (; type = Any)),
        "value" => (ir, g) -> ins!(ir, RegionIR.K_JL_VALUE, g),
        "isdefined" => (ir, g) -> ins!(ir, RegionIR.K_JL_ISDEFINED, g),
        "throw_undef_if_not" => (ir, g) -> ins!(ir, RegionIR.K_JL_THROW_UNDEF_IF_NOT, g, Literal(true)),
        "assigned" => (ir, g) -> ins!(ir, RegionIR.K_JL_ASSIGN, GlobalRef(JLB, :G), g),
        "assigned to" => (ir, g) -> ins!(ir, RegionIR.K_JL_ASSIGN, g, Literal(1)),
        "cglobal's argument" => (ir, g) -> ins!(ir, K_JL_CALL, GlobalRef(Base, :cglobal), g),
        "checked" => (ir, g) -> ins!(ir, RegionIR.K_JL_CHECK_BOOL, g; type = Bool),
        "returned" => (ir, g) -> RegionIR.setoperand!(ir, RegionIR.Use(RegionIR.terminator(ir, ROOT), 1), g),
        "yielded" => (ir, g) -> RegionIR.setoperand!(ir,
            RegionIR.Use(RegionIR.terminator(ir, first(regions(ir, only(ops_of(ir, RegionIR.K_IF))))), 1), g),
    ]
    agree = refused = 0
    # Defer verification until both verifiers can inspect the edited IR.
    edited(edit!, x) = unchecked() do
        ir = only(code_structured(jl_positions, Tuple{Int, Bool}; profile = :exits)).first
        edit!(ir, x)
        ir
    end
    refuses(ir) = try CC.verify_ir(CC.IRCode(ir), false); false catch; true end
    for (where_, edit!) in positions
        # Skip positions Julia rejects even for a literal, such as assignment
        # on Julia 1.12 and later.
        refuses(edited(edit!, Literal(1))) && continue
        for g in bindings
        ir = edited(edit!, g)
        problems = [i.message for i in verify(ir; throw = false)]
        @test all(m -> occursin(string(g isa Literal ? g.value : g), m), problems)
        # Recommend a literal only when it safely replaces the read.
        @test all(m -> occursin("Literal(x)", m) == RegionIR.literal_repair(ir, g), problems)
        julia_refuses = refuses(ir)
        @test !isempty(problems) == julia_refuses
        !isempty(problems) == julia_refuses || @error "verify and Julia's verifier differ" where_ g problems
        agree += !isempty(problems) == julia_refuses
        refused += julia_refuses
        end
    end
    @info "bindings in value positions: $agree cases agree, $refused of them refused by Julia $VERSION"
    # `leave` requires an enter, even if all bindings are valid elsewhere.
    # Julia 1.11 and versions from 1.14 onward check its operands.
    ir = edited((ir, g) -> ins!(ir, RegionIR.K_JL_LEAVE, g; type = Nothing), GlobalRef(Core, :Int))
    @test all(g -> RegionIR.value_binding(g, RegionIR.julia_info(ir).valid_worlds), ir.bindings)
    checks_leave = VERSION < v"1.12-" || isdefined(CC, :value_position_globalref_from_lowering)
    @test any(i -> occursin("Core.Int", i.message), verify(ir; throw = false)) == checks_leave
    # An exemption must guard against missing operands.
    for k in (RegionIR.K_JL_ISDEFINED, RegionIR.K_JL_THROW_UNDEF_IF_NOT)
        ir = edited((ir, _) -> ins!(ir, k), nothing)
        @test verify(ir; throw = false) isa Vector
    end
    # Check unedited imports too.
    for (f, tt) in ((jl_positions, Tuple{Int, Bool}), (sum, Tuple{Vector{Int}}))
        @test isempty(verify(only(code_structured(f, tt; optimize_until = 3)).first; throw = false))
    end
end

# Compare `evaluated` with the operand effects before and after insertion.
jl_reads(x::Int) = x + JLB.K + JLB.OLDNAME
jl_reads_q() = JLB.Q

@testset "operands that are evaluated where they are used" begin
    ir = only(code_structured(jl_reads, Tuple{Int})).first
    x = arguments(ir, ROOT)[2]
    @test !RegionIR.evaluated(ir, x) && !RegionIR.evaluated(ir, RegionIR.Absent())
    @test !RegionIR.evaluated(ir, RegionIR.Token(RegionIR.terminator(ir, ROOT)))
    @test RegionIR.evaluated(ir, Literal(Expr(:static_parameter, 1)))
    @test !RegionIR.evaluated(ir, Literal(QuoteNode(Expr(:static_parameter, 1))))
    @test !RegionIR.evaluated(ir, Literal(1))
    # A deprecated binding can have a known value and still warn on access.
    @test something(RegionIR.known_constant(ir, GlobalRef(JLB, :OLDNAME))) === 6
    # A literal replacement must preserve both the object and a silent read.
    # Deprecation and quoting can each invalidate the substitution.
    q = only(code_structured(jl_reads_q, Tuple{})).first
    @test RegionIR.literal_repair(ir, GlobalRef(JLB, :K))
    @test !RegionIR.literal_repair(ir, GlobalRef(JLB, :OLDNAME))
    @test !RegionIR.literal_repair(q, GlobalRef(JLB, :Q))
    for (g, ev) in ((GlobalRef(JLB, :K), false), (GlobalRef(JLB, :G), true),
                    (GlobalRef(JLB, :OLDNAME), true), (GlobalRef(JLB, :undefined_name), true))
        @test RegionIR.evaluated(ir, g) == ev                  # before insertion
        v = unchecked() do
            RegionIR.insert!(ir, RegionIR.at_start(ROOT), RegionIR.K_JL_VALUE, g; types = (Any,))
        end
        @test RegionIR.evaluated(ir, g) == ev                  # after insertion
        @test RegionIR.effects(ir, v).speculatable == !ev
        unchecked(() -> RegionIR.erase!(ir, v))
    end
end

# Julia never observes a slot's value on a path where the slot is undefined.
# Fill absent transfer inputs with distinctive values of the right type.
# Check that empty loops, `@isdefined`, throwing reads and exception handlers
# still give the same outcomes. This is the property cuTile relies on when
# forwarding a value past a guard.
function absent_lastval(n)
    local j
    for i in 1:n
        j = i
    end
    return j
end
function absent_lastdef(n, c)
    local x
    for i in 1:n
        c && (x = string(i))
    end
    return @isdefined(x) ? x : "none"
end
absent_mustthrow(c) = (local y; c && (y = 5); y)
function absent_handler(c, d)
    local x
    try
        c && (x = "set")
        d && error("thrown")
        x = "after"
    catch
    end
    return @isdefined(x) ? x : "none"
end
absent_filler(@nospecialize(T)) = T === Int ? Literal(-987654321) :
    String <: T ? Literal("filler") : nothing
@testset "absent inputs may be filled" begin
    cases = [(absent_lastval, Tuple{Int}, [(-1,), (0,), (1,), (5,)]),
             (absent_lastdef, Tuple{Int, Bool}, [(n, c) for n in (-1, 0, 3) for c in (true, false)]),
             (absent_mustthrow, Tuple{Bool}, [(true,), (false,)]),
             (absent_handler, Tuple{Bool, Bool}, [(c, d) for c in (true, false) for d in (true, false)])]
    outcome(g, x) = try (:ok, g(x...)) catch e; (:throw, typeof(e)) end
    for (f, tt, inputs) in cases, profile in (:exits, :single_exit)
        ir = only(code_structured(f, tt; profile)).first
        filled = 0
        for tr in RegionIR.transfers(ir), (v, u) in RegionIR.bindings(ir, tr)
            u !== nothing && RegionIR.operand(ir, u) isa Absent || continue
            x = absent_filler(RegionIR.type(ir, v))
            x === nothing || (RegionIR.setoperand!(ir, u, x); filled += 1)
        end
        @test filled > 0 || f === absent_handler && profile === :exits
        verify(ir; profile)
        profile === :single_exit && RegionIR.expand_loops!(ir)
        g = rt_lower(CC.IRCode(ir))
        @test all(x -> isequal(outcome(g, x), outcome(f, x)), inputs)
    end
end
