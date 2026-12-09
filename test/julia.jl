# The Julia layer in `:cfg` form: import from `IRCode`, export back, and what survives.

using RegionIR: IR, ROOT, Literal, Absent, kind, ops, regions, operands, arguments,
                results, unpack, isvalue, isliteral, isbinding, istoken, literal,
                globalref, token, attributes, terminator, edges, target, walk, verify,
                lattice, known_constant, callee, source_location, julia_info, ImportError,
                structurize, code_structured, K_CFG, K_BR, K_CONDBR, K_RETURN, K_JL_CALL,
                K_JL_VALUE, K_JL_UPSILON, K_JL_PHIC, K_JL_ENTER, K_JL_PI, K_JL_INVOKE
using Core: SSAValue, GotoNode, GotoIfNot, ReturnNode, PhiNode, PiNode, Argument
using Base.ScopedValues

const JL = Base.JuliaSyntax

all_ops(ir) = (out = RegionIR.Op[]; walk(op -> push!(out, op), ir); out)
ops_of(ir, k) = filter(op -> kind(ir, op) == k, all_ops(ir))

# A phi as the set of its assigned inputs: export lists the edges in block order and
# leaves out unassigned ones.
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
Whether exporting the import of `a` gives back `a`, statement by statement: statements,
types, flags (but `IR_FLAG_UNUSED`, which import strips), call info, locations, the CFG,
and the function's metadata. Returns the differences.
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

# Whether import normalizes `code`: it drops unreachable blocks and places the statements
# Julia allows among a block's phis after them. Such code is not reproduced statement by
# statement.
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

# A value that is defined on only one path into a catch: the upsilon sits in one arm.
# a call inlined into the function: two frames, in different methods and lines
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

# (for the Julia layer's rule for branch conditions)
jl_anywhile(x, n::Int) = (i = 0; while i * i < n; i += 1; end; i)
struct JlOtherRules end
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
    # a call's parts by role: the callee, then the arguments
    @test RegionIR.operand(ir, call, :callee) == g
    @test operands(ir, call, :args) == [z, x]
    # a binding reference, or the binding partition Julia 1.14 resolves it to
    @test g isa GlobalRef ? g == GlobalRef(Base, :slt_int) : g isa Literal
    @test z isa Literal && z.value === 0
    @test x isa Value && x == arguments(ir, ROOT)[2]
    @test something(callee(ir, call)) === Base.slt_int
    @test known_constant(ir, z) == Some(0)
    @test known_constant(ir, x) === nothing
    # over the public spelling of operands, and the type each evaluates to
    @test known_constant(ir, z) == Some(0)
    @test known_constant(ir, GlobalRef(Base, :slt_int)) == Some(Base.slt_int)
    @test known_constant(ir, Literal(QuoteNode(:s))) == Some(:s)
    @test known_constant(ir, Literal(:(f(x)))) === nothing
    @test known_constant(ir, Absent()) === nothing
    @test RegionIR.operand_type(ir, z) === Int
    @test RegionIR.operand_type(ir, x) === RegionIR.type(ir, x)
    @test RegionIR.operand_type(ir, Literal(Int)) === Core.Typeof(Int)   # `Type{Int}` before 1.15
    @test RegionIR.operand_type(ir, Absent()) === Any
    @test RegionIR.defining_op(ir, x) === nothing
    @test RegionIR.defining_op(ir, only(results(ir, call))) == call
    @test RegionIR.defining_op(ir, z) === nothing
    # the lattice element is kept beside the widened type
    code = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Core, :tuple), 1, Argument(2)), Core.Const((1, 2))),
                  (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}, Core.Const(2)])
    entry_preds!(code)
    ir = IR(code)
    t = only(results(ir, only(ops_of(ir, K_JL_CALL))))
    @test RegionIR.type(ir, t) === Tuple{Int, Int}
    @test lattice(ir, t) === Core.Const((1, 2))
    @test known_constant(ir, t) == Some((1, 2))
    a = arguments(ir, ROOT)[2]
    @test RegionIR.type(ir, a) === Int && lattice(ir, a) === Core.Const(2)
    @test known_constant(ir, a) == Some(2)
    # a value of a singleton type is that instance, `nothing` too
    nir = IR(Any[Any, Union{Int, Nothing}])
    local p
    RegionIR.batch!(nir) do
        b = RegionIR.Builder(nir)
        p = RegionIR.value!(b, K_JL_PI, arguments(nir, ROOT)[2]; type = Nothing,
                            attributes = (; type = Nothing))
        RegionIR.return!(b, p)
    end
    nir.ext = fresh_info(Any[Any, Union{Int, Nothing}])
    @test lattice(nir, p) === Nothing && known_constant(nir, p) == Some(nothing)
    # a binding: over the IR's worlds the answer is fixed; without worlds of its own the
    # IR answers in the current world, so a constant defined later is known then
    m = Module()
    g = GlobalRef(m, :later)
    RegionIR.intern_binding!(nir, g)
    @test known_constant(nir, g) === nothing
    nir.ext.valid_worlds = nothing
    Core.eval(m, :(const later = 3))
    @test known_constant(nir, g) == Some(3)
    @test known_constant(nir, GlobalRef(m, :elsewhere)) === nothing
    @static if VERSION >= v"1.12-"
        # a range open at the top: a redefinition makes the binding not a constant over it
        Core.eval(m, :(const again = 1))
        h = GlobalRef(m, :again)
        RegionIR.intern_binding!(nir, h)
        nir.ext.valid_worlds = CC.WorldRange(Base.get_world_counter(), typemax(UInt))
        @test known_constant(nir, h) == Some(1)
        Core.eval(m, :(const again = 2))
        @test known_constant(nir, h) === nothing
        # other worlds, another answer: the one world after the redefinition
        w = Base.get_world_counter()
        nir.ext.valid_worlds = CC.WorldRange(w, w)
        @test known_constant(nir, h) == Some(2)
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

# a branch on a value inference cannot show to be a `Bool`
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
    # a check without its branch is exported as a branch of its own, which throws what
    # the branch threw; so is one whose result has another use, which reads the value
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

# the same inside a try, whose handler sees the `TypeError`
jl_trycheck(x) = try
    Base.inferencebarrier(x) ? 10 : 20
catch e
    e isa TypeError && e.func === :if ? -1 : -2
end

@testset "a check without its branch inside a try" begin
    ir = only(code_structured(jl_trycheck, Tuple{Any}; profile = :exits)).first
    back = CC.IRCode(ir)        # (untouched: the check is folded into its branch again)
    @test !any(s -> s isa PhiNode && s.values == Any[false, true], back.stmts.stmt)
    blk = only(ops_of(ir, RegionIR.K_BLOCK))
    RegionIR.replace!(ir, blk => (Literal(5),))
    @test isempty(verify(ir; throw = false))
    back = CC.IRCode(ir)
    CC.verify_ir(back)
    @test execute(back, true) == execute(back, false) == 5
    @test execute(back, 1) == -1
end

# What `core.if`, `core.condbr` and `scf.condition` assume of their condition, which none
# of them checks, is the Julia layer's rule: a `Bool` (a literal, or a value of that type,
# as `julia.check_bool` gives).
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
    # an `if` on what may not be a `Bool`, which `dce!` would erase, is refused
    @test notbool(problems(anyif(false)))
    # checked, it verifies, and the `if` may go while its check stays
    ir = anyif(true)
    verify(ir)
    @test RegionIR.dce!(ir) == (; ops = 1, slots = 0)
    chk = only(ops_of(ir, RegionIR.K_JL_CHECK_BOOL))
    @test any(contains("gives a Any"),
              problems(() -> RegionIR.settype!(ir, only(results(ir, chk)), Any), ir))
    # a consumer that converted the IR has its own rules for conditions
    ir = anyif(false)
    RegionIR.setlayer!(ir, JlOtherRules())
    @test isempty(problems(ir))
    # an imported branch, given back the condition it was checked for, or a global
    ir = only(code_structured(jl_anybranch, Tuple{Any}; profile = :cfg)).first
    br = only(ops_of(ir, K_CONDBR))
    x = arguments(ir, ROOT)[2]
    @test notbool(problems(() -> RegionIR.setoperand!(ir, RegionIR.Use(br, 1), x), ir))
    @test notbool(problems(() -> RegionIR.setoperand!(ir, RegionIR.Use(br, 1),
                                                      GlobalRef(Base, :jl_flag)), ir))
    RegionIR.setoperand!(ir, RegionIR.Use(br, 1), Literal(true))
    @test isempty(problems(ir))
    # the condition of an `scf.while`, which loop expansion turns into an `if`'s
    ir = only(code_structured(jl_anywhile, Tuple{Any, Int}; profile = :single_exit)).first
    cond = only(ops_of(ir, RegionIR.K_SCF_CONDITION))
    x = arguments(ir, ROOT)[2]
    @test notbool(problems(() -> RegionIR.setoperand!(ir, RegionIR.Use(cond, 1), x), ir))
    # a branch on a `Bool` phi with one input, which both lifts replace by the input: a
    # quoted `Bool`, a value that is never computed, or (kept) a binding partition, which
    # Julia reads where it is used (from 1.15 on)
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

@testset "normalization" begin
    # an unreachable block is dropped, its phi input with it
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

    # the first block's phis take their entry inputs from the cfg's operands, with and
    # without a loop back to it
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

    # IR that was not compacted yet can have a deleted statement before a block's phis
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
    # and so can a literal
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

    # a block that ends in a call that does not return, followed by a dead block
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
    # export cannot emit a `GotoIfNot` to the block it falls through to: one edge gets a
    # block of its own, whether or not the arguments differ; the condition still runs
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
        # a non-Bool condition still throws
        back.argtypes[2] = Any
        @test_throws TypeError rt_lower(back)(nothing)
    end
end

@testset "undefined phi inputs" begin
    # a phi with no input on one edge, and one with an unassigned input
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
    # the edge carries an `Any`, the phi is typed `Int`: kept as is, no `pi` added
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
    # a bare GlobalRef is a binding reference, a quoted one is data; so is an SSAValue
    # inside quoted data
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
    # none of them is a use
    @test !any(Base.Fix2(isa, Value), operands(r, call))
    back = CC.IRCode(r)
    @test back.stmts.stmt[1] == ir.stmts.stmt[1]
    t = execute(back)
    @test t[1] === Base.pi && t[2] == GlobalRef(Base, :pi) && t[3] == SSAValue(1)
    @test t[4] == Expr(:call, :f, SSAValue(1))
    @test known_constant(r, q) == Some(GlobalRef(Base, :pi))
    @test something(known_constant(r, g)) === Base.pi
    # a literal that is such an object without its quote (an edit can make one) is data
    # too: export quotes it, so Julia does not read the global or the value it names
    RegionIR.setoperand!(r, RegionIR.Use(call, 3), Literal(GlobalRef(@__MODULE__, :jl_never_defined)))
    RegionIR.setoperand!(r, RegionIR.Use(call, 4), Literal(SSAValue(1)))
    t = execute(CC.IRCode(r))
    @test t[2] == GlobalRef(@__MODULE__, :jl_never_defined) && t[3] == SSAValue(1)
    # ... where Julia evaluates a value: the arguments of a head that holds only data
    # (`meta`) stay as they were
    meta = Expr(:meta, :probe, GlobalRef(Base, :pi))
    ir = build_ir([(stmts = [(meta, Any), (ReturnNode(nothing), Any)], succs = Int[])], Any[Tuple{}])
    @test CC.IRCode(IR(current_worlds(ir))).stmts.stmt[1] == meta

    # a value hidden inside an unquoted expression has no codec
    ir = build_ir([
        (stmts = [(Expr(:call, GlobalRef(Core, :tuple), 1), Tuple),
                  (Expr(:call, GlobalRef(Core, :tuple), Expr(:foo, SSAValue(1))), Tuple),
                  (ReturnNode(SSAValue(2)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    err = try IR(ir) catch e; e end
    @test err isa ImportError && err.stmt == 2 && occursin("%1", err.message)
    # an unknown head is an error, not a guess
    ir = build_ir([
        (stmts = [(Expr(:mystery, 1), Any), (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}])
    err = try IR(ir) catch e; e end
    @test err isa ImportError && occursin("mystery", err.message)
    # a branch to a block that does not exist, also where its CFG lists it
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

@testset "exception handling" begin
    # an upsilon on one path only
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
    # an edit that leaves the arm with one of the upsilons unreachable: export leaves it
    # out of the phic too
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

    # a valueless upsilon (a variable undefined on that path), phics in two handlers,
    # and an `enter` whose region is entered with block arguments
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

    # an `enter` that only sets a scope has no handler edge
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
        # a binding that changes within the IR's worlds is not a constant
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
    # a binding only typed as a singleton may be unassigned: not a constant
    @eval global jl_typed_global::typeof(jl_first_callee)
    ir = build_ir([
        (stmts = [(Expr(:call, GlobalRef(@__MODULE__, :jl_typed_global), Argument(2)), Int),
                  (ReturnNode(SSAValue(1)), Any)], succs = Int[]),
    ], Any[Tuple{}, Int])
    r = IR(current_worlds(ir))
    @test callee(r, only(ops_of(r, K_JL_CALL))) === nothing
end

@testset "a phi on an enter's edge takes its token" begin
    # as the nested-handler fixture above, with the second phi taking the enter's token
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

    # both edges of an enter to one block: the phi still lists two distinct predecessors.
    # The handler edge cannot carry a value to Julia IR, where a handler is reached
    # through a block of its own.
    function enter_to_one_block(handler_arg)
        ir = IR([Any])
        b = RegionIR.Builder(ir)
        cfg!(b, [Type[], Type[Int]]) do (b1, b2), cfg
            r2 = regions(ir, cfg)[2]
            en = RegionIR.add!(b1, K_JL_ENTER; types = (Any,),
                               edges = ((RegionIR.entry(r2), (Literal(1),)),
                                        (RegionIR.entry(r2), (handler_arg,))))
            RegionIR.add!(b2, RegionIR.K_JL_POP_EXCEPTION, RegionIR.Token(en);
                          types = (Nothing,))
            RegionIR.return!(b2, only(arguments(ir, r2)))
        end
        RegionIR.unreachable!(b)
        ir.ext = fresh_info(Any[Tuple{}])
        verify(ir)
        return ir
    end
    # (not executed: the fixture returns with the handler still installed)
    back = CC.IRCode(enter_to_one_block(Absent()))
    CC.verify_ir(back)
    # the enter's block (1) on the handler edge, its jump block (2) on the normal edge,
    # and the virtual entry of a handler (0)
    @test sort(back.cfg.blocks[3].preds) == [0, 1, 2]
    @test only(filter(s -> s isa PhiNode, back.stmts.stmt)).edges == Int32[2]
    @test_throws ArgumentError CC.IRCode(enter_to_one_block(Literal(2)))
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
    # (export reads the operations through `statement`, but for phics: the round trip
    # above compares what it gives with the imported statements)
    statement = RegionIR.statement
    # an upsilon holds its value, a phic the tokens of its upsilons, each through `f`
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
    # control flow has no statement form, and `f` is not called for it
    calls = Ref(0)
    count_f = o -> (calls[] += 1; o)
    for op in all_ops(ir)
        k = kind(ir, op)
        RegionIR.isterminator(k) || RegionIR.ownsregions(k) || continue
        @test_throws ArgumentError statement(count_f, ir, op)
    end
    @test calls[] == 0
    # nor have the operations of other dialects
    t = IR([Int])
    b = RegionIR.Builder(t)
    a = RegionIR.add!(b, K_TEST_ADD, arguments(t, ROOT)[1], Literal(1); types = (Int,))
    @test_throws ArgumentError statement(t, a)
end

@testset "source locations" begin
    code, _ = only(Base.code_ircode(conditional_upsilon, (Int,)))
    r = IR(code)
    op = first(ops_of(r, K_JL_UPSILON))
    stack = source_location(r, op)
    @test !isempty(stack)
    @test any(n -> endswith(string(n.file), "julia.jl"), stack)
    # outermost first, each frame with its method
    name(m) = m isa Core.MethodInstance ? m.def.name : m isa Method ? m.name : m
    code, _ = only(Base.code_ircode(jl_loc_outer, (Int,)))
    r = IR(code)
    leaf = only(op for op in all_ops(r) if kind(r, op) in (K_JL_INVOKE, K_JL_CALL) &&
                something(callee(r, op), nothing) === jl_loc_leaf)
    stack = source_location(r, leaf)
    @test [name(f.method) for f in stack] == [:jl_loc_outer, :jl_loc_inner]
    @test [f.line for f in stack] == [JL_LOC_LINE + 2, JL_LOC_LINE + 1]
    @test all(f -> endswith(string(f.file), "julia.jl"), stack)
    @test stack[1] isa RegionIR.SourceLocation
    # what import adds has no location
    @test source_location(r, first(ops(r, ROOT))) == RegionIR.SourceLocation[]
    # nor has IR built by hand under a layer made without debug information (cuTile's tests)
    h = IR(Any[Int])
    local ret
    RegionIR.batch!(h) do
        RegionIR.setlayer!(h, RegionIR.JuliaInfo(Any[Int], Any[], Expr[], nothing, nothing))
        ret = RegionIR.return!(RegionIR.Builder(h), arguments(h, ROOT)[1])
    end
    @test source_location(h, ret) == RegionIR.SourceLocation[]
end

end

# Bindings an editor may put in a value position, for the differential test below: a
# constant, one holding a mutable object, a constant imported with `using`, a global that
# is not constant and a name that is not defined.
module JLB
const K = 3
const KV = [1]
global G = 4
module Inner
export IK
const IK = 5
end
using .Inner
end

jl_positions(x::Int, c::Bool) = (c ? x : x + 1) * 2

# `verify` reports a binding in a value position that Julia's own IR verifier refuses
# after export, by Julia's rule of the running version, and nothing else: the two agree
# on every binding in every position.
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
    # (IR that does not verify itself after each edit, which would refuse the edits this
    # is about)
    edited(edit!, x) = unchecked() do
        ir = only(code_structured(jl_positions, Tuple{Int, Bool}; profile = :exits)).first
        edit!(ir, x)
        ir
    end
    refuses(ir) = try CC.verify_ir(CC.IRCode(ir), false); false catch; true end
    for (where_, edit!) in positions
        # (a position Julia refuses whatever it holds, such as an assignment from 1.12 on,
        # says nothing about bindings)
        refuses(edited(edit!, Literal(1))) && continue
        for g in bindings
        ir = edited(edit!, g)
        problems = [i.message for i in verify(ir; throw = false)]
        @test all(m -> occursin(string(g isa Literal ? g.value : g), m), problems)
        julia_refuses = refuses(ir)
        @test !isempty(problems) == julia_refuses
        !isempty(problems) == julia_refuses || @error "verify and Julia's verifier differ" where_ g problems
        agree += !isempty(problems) == julia_refuses
        refused += julia_refuses
        end
    end
    @info "bindings in value positions: $agree cases agree, $refused of them refused by Julia $VERSION"
    # an operation without the operand an exemption looks at is not looked into
    for k in (RegionIR.K_JL_ISDEFINED, RegionIR.K_JL_THROW_UNDEF_IF_NOT)
        ir = edited((ir, _) -> ins!(ir, k), nothing)
        @test verify(ir; throw = false) isa Vector
    end
    # imported IR is accepted as it was
    for (f, tt) in ((jl_positions, Tuple{Int, Bool}), (sum, Tuple{Vector{Int}}))
        @test isempty(verify(only(code_structured(f, tt; optimize_until = 3)).first; throw = false))
    end
end
