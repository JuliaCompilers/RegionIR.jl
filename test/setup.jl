# The tests and fuzzer compare a Julia function with its compiled round trip
# through RegionIR. All backends import and export IRCode. CFG skips the lift.

const CC = Core.Compiler
using Core: Argument
import RegionIR
include("support.jl")

all_ops(ir) = (out = RegionIR.Op[]; RegionIR.walk(op -> push!(out, op), ir); out)

function callee_is(ir, op, f)
    c = RegionIR.callee(ir, op)
    return c !== nothing && something(c) === f
end

# Disable automatic verification while constructing deliberately invalid IR.
unchecked(f) = Base.ScopedValues.with(f, RegionIR.DEBUG => false)

# With debug checks enabled, an invalid edit throws after changing the IR.
# Collect the verifier's findings in either mode.
function problems_after(f, ir)
    try
        f()
    catch err
        err isa RegionIR.VerifierError || rethrow()
    end
    return [i.message for i in RegionIR.verify(ir; throw = false)]
end

# Each block pairs a list of (statement, type) entries in SSA order with its
# 1-based successor indices. Infer predecessors from these edges. The first
# argument type is the closure's self type.
function build_ir(blocks::Vector, argtypes::Vector)
    nstmts = sum(length(b.stmts) for b in blocks)
    # Julia 1.11 supports the bulk constructor but lacks the Instruction proxy.
    all_stmts = Vector{Any}(undef, nstmts)
    all_types = Vector{Any}(undef, nstmts)
    all_flags = fill(CC.IR_FLAGS_EFFECTS, nstmts)
    info = CC.CallInfo[CC.NoCallInfo() for _ in 1:nstmts]
    line = fill(Int32(0), nstmts * (VERSION >= v"1.12-" ? 3 : 1))
    ranges = UnitRange{Int}[]
    pos = 0
    for b in blocks
        start = pos + 1
        for (s, t) in b.stmts
            pos += 1
            all_stmts[pos] = s
            all_types[pos] = t
        end
        push!(ranges, start:pos)
    end
    stmts = CC.InstructionStream(all_stmts, all_types, info, line, all_flags)
    nb = length(blocks)
    preds = [Int[] for _ in 1:nb]
    for (i, b) in enumerate(blocks), s in b.succs
        push!(preds[s], i)
    end
    bbs = [CC.BasicBlock(CC.StmtRange(first(ranges[i]), last(ranges[i])),
                         preds[i], copy(blocks[i].succs)) for i in 1:nb]
    cfg = CC.CFG(bbs, Int[first(r) for r in ranges[2:end]])
    @static if VERSION >= v"1.12-"
        return CC.IRCode(stmts, cfg, CC.DebugInfoStream(line), argtypes, Expr[], CC.VarState[])
    else
        return CC.IRCode(stmts, cfg, Core.LineInfoNode[], argtypes, Expr[], CC.VarState[])
    end
end

# Julia gives entry and handler blocks a virtual predecessor 0. build_ir omits it.
function entry_preds!(ir; handlers = Int[])
    for b in [1; handlers]
        0 in ir.cfg.blocks[b].preds || push!(ir.cfg.blocks[b].preds, 0)
    end
    return ir
end

# `ir` with its valid worlds set to `w1:w2` (1.12 and later).
with_worlds(ir, w1, w2) = CC.IRCode(ir.stmts, ir.cfg, ir.debuginfo, ir.argtypes, ir.meta,
                                    ir.sptypes, CC.WorldRange(w1, w2))
current_worlds(ir) = @static VERSION >= v"1.12-" ?
    with_worlds(ir, Base.get_world_counter(), Base.get_world_counter()) : ir

# The Julia layer's data for an `IR` built by hand with these argument types.
function fresh_info(argtypes)
    code = current_worlds(build_ir([(stmts = [(Core.ReturnNode(nothing), Any)], succs = Int[])],
                                   argtypes))
    return RegionIR.julia_info(RegionIR.IR(code))
end

## Round-trip backends

abstract type Backend end

"""Verify the imported graph and export it directly."""
struct CFGBackend <: Backend end

"""
Lift to `:exits`, verify and export. The lift uses a multiplexer for irreducible
control flow (`:muxed`) and raises `LiftError` if it cannot structure the input.
`EXITS_OUTCOMES` counts inputs by outcome.
"""
struct ExitsBackend <: Backend end

"""
Run `form_ifelse!` after the `:exits` lift, as a C emitter might.
`IFELSE_CONVERTED` counts the replaced `break` operations.
"""
struct IfElseBackend <: Backend end

"""
Lift to `:single_exit` with promotion, verify, then expand the loops for export.
`SINGLE_OUTCOMES` counts inputs by outcome. `SINGLE_PROMOTED` counts promotions to
`scf.for` and `scf.while`.
"""
struct SingleBackend <: Backend end

const CFG = CFGBackend()
const EXITS = ExitsBackend()
const SINGLE = SingleBackend()
const IFELSE = IfElseBackend()
const BACKENDS = Backend[CFG, EXITS, SINGLE, IFELSE]

Base.nameof(::CFGBackend) = :cfg
Base.nameof(::ExitsBackend) = :exits
Base.nameof(::SingleBackend) = :single
Base.nameof(::IfElseBackend) = :ifelse

const EXITS_OUTCOMES = Dict{Symbol, Int}()
const SINGLE_OUTCOMES = Dict{Symbol, Int}()
const SINGLE_PROMOTED = Dict(:fors => 0, :whiles => 0)
const IFELSE_CONVERTED = Ref(0)
const EXITS_LAST = Ref(:none)       # the outcome of the latest round trip (either lift)

"""
    roundtrip(backend, ir::IRCode) -> IRCode

Take `ir` through `backend` and back.
"""
function roundtrip(::CFGBackend, ir::CC.IRCode)
    r = RegionIR.IR(ir)
    RegionIR.verify(r)
    return CC.IRCode(r)
end
# Compare the index maintained across lifts and passes with a fresh scan.
function check_kept_index(r)
    (r.useindex !== nothing) || error("the use index was dropped")
    isempty(RegionIR.check_useindex(r)) || error("the use index differs from a scan")
end
# Check that the Julia layer and the transfer API agree on where Absent is legal.
function transfer_inputs_agree(ir)
    listed = Set(u for tr in RegionIR.transfers(ir) for u in tr.inputs if u !== nothing)
    named = Set{RegionIR.Use}()
    RegionIR.walk(ir) do op
        for i in eachindex(RegionIR.all_words(ir, op))
            RegionIR.transfer_input(ir, op, i) && push!(named, RegionIR.Use(op, i))
        end
    end
    return !isempty(listed) && named == listed
end
# A lift should leave no unused slots in either pool.
function packed(ir)
    live = [RegionIR.Op(Int32(id)) for id in 1:RegionIR.nops(ir) if RegionIR.isalive(ir, RegionIR.Op(Int32(id)))]
    return length(ir.operands) == sum(op -> length(RegionIR.all_words(ir, op)), live) &&
           length(ir.results) == sum(op -> length(RegionIR.results(ir, op)), live)
end

# With warm=true, the lift must maintain an existing use index.
function lift_exits(ir::CC.IRCode; warm::Bool = false)
    r = RegionIR.IR(ir)
    warm && RegionIR.useindex!(r)
    st = RegionIR.lift!(r)
    outcome = st.muxes == 0 ? :accepted : :muxed
    EXITS_LAST[] = outcome
    return r, outcome
end
function roundtrip(::ExitsBackend, ir::CC.IRCode)
    r, outcome = lift_exits(ir)
    EXITS_OUTCOMES[outcome] = get(EXITS_OUTCOMES, outcome, 0) + 1
    RegionIR.verify(r; profile = :exits)
    return CC.IRCode(r)
end
function roundtrip(::IfElseBackend, ir::CC.IRCode)
    r, outcome = lift_exits(ir; warm = true)
    IFELSE_CONVERTED[] += RegionIR.form_ifelse!(r)
    check_kept_index(r)
    RegionIR.verify(r; profile = :exits)
    return CC.IRCode(r)
end
function roundtrip(::SingleBackend, ir::CC.IRCode)
    r = RegionIR.IR(ir)
    RegionIR.useindex!(r)
    st = RegionIR.lift!(r; profile = :single_exit)
    SINGLE_PROMOTED[:fors] += st.fors
    SINGLE_PROMOTED[:whiles] += st.whiles
    outcome = st.muxes == 0 ? :accepted : :muxed
    SINGLE_OUTCOMES[outcome] = get(SINGLE_OUTCOMES, outcome, 0) + 1
    EXITS_LAST[] = outcome
    RegionIR.verify(r; profile = :single_exit)
    RegionIR.expand_loops!(r)
    check_kept_index(r)
    return CC.IRCode(r)
end

"""Execute `ir` (as produced by a round trip) on `args`."""
function execute(ir::CC.IRCode, args...)
    return rt_lower(ir)(args...)
end

"""
    @roundtrip f(args...)
    @roundtrip backends f(args...)

Round-trip `f` at the types of `args` through each backend (all of `BACKENDS` by
default), run the result, and compare it with `f(args...)`. True if every backend
matches.
"""
macro roundtrip(args...)
    call_expr = args[end]
    backends = length(args) == 2 ? esc(args[1]) : :BACKENDS
    Meta.isexpr(call_expr, :call) ||
        error("@roundtrip expects a function call, got: $call_expr")
    f = call_expr.args[1]
    fargs = call_expr.args[2:end]
    quote
        let f = $(esc(f)), args = ($(map(esc, fargs)...),)
            expected = f(args...)
            argtypes = Tuple{map(typeof, args)...}
            all($backends) do backend
                ir, _ = only(Base.code_ircode(f, argtypes))
                execute(roundtrip(backend, ir), args...) == expected
            end
        end
    end
end

## Comparing executions

"""Compare exceptions by type and message across runs."""
rt_payload(@nospecialize(e)) = (typeof(e), sprint(showerror, e))

"""The payloads of the exceptions on the stack, outermost first."""
rt_stack() = Any[rt_payload(x.exception) for x in current_exceptions()]

"""
    rt_outcome(log, f, args...)

Record the result, side effects and changes to the caller's exception stack.

- `result` is `(:ok, value)` or `(:threw, payload, above)`. The latter includes
  the new stack entries, outermost first, ending with the thrown exception.
- `log` holds a copy of the side effects.
- `depth` is the change in stack depth on return, or -1 on a throw.
- `prior` records replacements relative to the old top and counts dropped entries.
  This catches both `rethrow(e)` and an extra pop.

Take a fresh baseline for each call. On Julia 1.11, returning from `finally`
after a throw can leave an exception on the stack across calls.
"""
function rt_outcome(log::Vector{Any}, f, args...)
    empty!(log)
    depth = -1
    held = rt_stack()
    before = length(held)
    changes(stack) = (Any[(i - before, stack[i]) for i in 1:min(before, length(stack))
                          if stack[i] != held[i]],
                      before - min(before, length(stack)))
    result, prior = try
        v = f(args...)
        stack = rt_stack()
        depth = length(stack) - before
        (:ok, v), changes(stack)
    catch e
        stack = rt_stack()
        (:threw, rt_payload(e), stack[before+1:end]), changes(stack)
    end
    return (; result, log = copy(log), depth, prior)
end

"""Run inside a catch to detect accidental changes to the caller's exception."""
function rt_outcome_in_catch(log::Vector{Any}, f, args...)
    try
        throw(ErrorException("the caller's exception"))
    catch
        return rt_outcome(log, f, args...)
    end
end

"""Verify and compile outside `rt_outcome` so a lowering failure fails the test."""
function rt_lower(ir::CC.IRCode)
    CC.verify_ir(ir)
    ir = CC.copy(ir)
    ir.argtypes[1] = Tuple{}
    @static if VERSION >= v"1.12-"
        ir.debuginfo.def = Symbol("unstructurized")
    end
    return Core.OpaqueClosure(ir)
end

"""Report mismatches between `f` and `oc` on each input, both directly and inside a catch."""
function rt_compare(log::Vector{Any}, f, oc, inputs)
    problems = String[]
    for args in inputs, run in (rt_outcome, rt_outcome_in_catch)
        expected = run(log, f, args...)
        got = run(log, oc, args...)
        isequal(expected, got) && continue
        where = run === rt_outcome ? "" : " (in a catch)"
        push!(problems, "$(nameof(f))$(args)$(where): expected $(expected), got $(got)")
    end
    return problems
end

"""
    rt_check(log, f, ir, inputs; backends=BACKENDS) -> Vector{String}

Round-trip `ir` (the code of `f`) through each backend and compare the result with `f`
on every input (`rt_compare`). Returns the mismatches, each prefixed with its backend.
"""
function rt_check(log::Vector{Any}, f, ir::CC.IRCode, inputs; backends = BACKENDS)
    problems = String[]
    for backend in backends
        oc = rt_lower(roundtrip(backend, ir))
        for p in rt_compare(log, f, oc, inputs)
            push!(problems, "$(nameof(backend)): $p")
        end
    end
    return problems
end
