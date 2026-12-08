# The execution harness: build IR by hand, run a function and a lowered copy of it on the
# same inputs, and compare what they do. A backend is a round trip from `IRCode` back to
# `IRCode` through one package: `LEGACY` through IRStructurizer 0.8's structured IR, `CFG`
# through RegionIR's import and export. The fuzzer's worker uses the same functions.

const CC = Core.Compiler
using Core: Argument
import IRStructurizer
import RegionIR

# Run `f`, in which the IRs made do not verify themselves after each edit (see
# `RegionIR.DEBUG`, which the test suite turns on): for fixtures that are malformed on
# purpose, and edits that leave an IR invalid for the verifier to find.
unchecked(f) = Base.ScopedValues.with(f, RegionIR.DEBUG => false)

# Make an edit that leaves `ir` invalid, and return what `verify` finds then (with the
# debug switch on, the edit itself throws a `VerifierError`, and the IR stays as it left it).
function problems_after(f, ir)
    try
        f()
    catch err
        err isa RegionIR.VerifierError || rethrow()
    end
    return [i.message for i in RegionIR.verify(ir; throw = false)]
end

# Build an IRCode from explicit blocks. Each block is `(stmts, succs)`:
#   stmts :: Vector of (stmt, type)  — SSA indices are assigned in this order
#   succs :: Vector{Int}             — successor block indices (1-based)
# Predecessors are derived from succs. `argtypes[1]` is the closure-self type.
function build_ir(blocks::Vector, argtypes::Vector)
    nstmts = sum(length(b.stmts) for b in blocks)
    # Build the InstructionStream from flat vectors via its bulk constructor.
    # The per-statement `Instruction` proxy with `inst[:field] = ...` only exists
    # on 1.12+, whereas the bulk constructor is shared across supported versions.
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

# `build_ir` leaves out the predecessor 0 that `compute_basic_blocks` gives the entry
# block and every handler block.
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

#=============================================================================
 Backends
=============================================================================#

abstract type Backend end

"""IRStructurizer 0.8: `IRCode` to `StructuredIRCode` and back."""
struct LegacyBackend <: Backend end

"""RegionIR: `IRCode` to an `IR` in `:cfg` form, verified, and back."""
struct CFGBackend <: Backend end

"""
RegionIR: `IRCode` to an `IR` lifted to the `:exits` profile, verified, and back.
Irreducible control flow gets a multiplexer first (`:muxed`); exception handling becomes
`try`s; what the lift cannot structure stays a `cfg` island (`:exceptions`).
`EXITS_OUTCOMES` counts how each input went.
"""
struct ExitsBackend <: Backend end

"""
RegionIR: the `:exits` round trip with `form_ifelse!` after the lift, as a C emitter
would run it. `IFELSE_CONVERTED` counts the `break`s replaced.
"""
struct IfElseBackend <: Backend end

"""
RegionIR: `IRCode` to an `IR` lifted to the `:single_exit` profile with its loops
promoted, verified, its `scf` loops expanded (`expand_loops!`), and back. Exception
handling becomes `try`s; what the lift cannot structure stays a `cfg` island
(`:exceptions`). `SINGLE_OUTCOMES` counts how each input went, and `SINGLE_PROMOTED` the
loops promoted to `scf.for` (`:fors`) and `scf.while` (`:whiles`).
"""
struct SingleBackend <: Backend end

const LEGACY = LegacyBackend()
const CFG = CFGBackend()
const EXITS = ExitsBackend()
const SINGLE = SingleBackend()
const IFELSE = IfElseBackend()
const BACKENDS = Backend[LEGACY, CFG, EXITS, SINGLE, IFELSE]

Base.nameof(::LegacyBackend) = :legacy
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
    roundtrip(backend, ir::IRCode; kwargs...) -> IRCode

Take `ir` through `backend` and back. `kwargs` are IRStructurizer's options
(`exceptions`, `promote`, `validate`), which the CFG backend does not need.
"""
roundtrip(::LegacyBackend, ir::CC.IRCode; kwargs...) =
    CC.IRCode(IRStructurizer.StructuredIRCode(CC.copy(ir); kwargs...))
function roundtrip(::CFGBackend, ir::CC.IRCode; kwargs...)
    r = RegionIR.IR(ir)
    RegionIR.verify(r)
    return CC.IRCode(r)
end
# The use index of `r`, which was built before the lifts and passes ran, agrees with a
# fresh scan.
function check_kept_index(r)
    (r.useindex !== nothing) || error("the use index was dropped")
    isempty(RegionIR.check_useindex(r)) || error("the use index differs from a scan")
end
# Whether the operand and result pools of `ir` hold only what its live operations use,
# as a lift leaves them.
function packed(ir)
    live = [RegionIR.Op(Int32(id)) for id in 1:RegionIR.nops(ir) if RegionIR.isalive(ir, RegionIR.Op(Int32(id)))]
    return length(ir.operands) == sum(op -> length(RegionIR.all_words(ir, op)), live) &&
           length(ir.results) == sum(op -> length(RegionIR.results(ir, op)), live)
end

# `ir` imported and lifted to `:exits`, and how the lift went; with `warm`, the use index
# is built before the lift.
function lift_exits(ir::CC.IRCode; warm::Bool = false)
    r = RegionIR.IR(ir)
    warm && RegionIR.useindex!(r)
    outcome = try
        st = RegionIR.lift!(r)
        st.muxes == 0 ? :accepted : :muxed
    catch err
        # (the lift may have changed `r` before it failed: the island is imported again)
        err isa RegionIR.LiftError && err.reason === :exceptions || rethrow()
        r = RegionIR.IR(ir)
        warm && RegionIR.useindex!(r)
        err.reason
    end
    EXITS_LAST[] = outcome
    return r, outcome
end
function roundtrip(::ExitsBackend, ir::CC.IRCode; kwargs...)
    r, outcome = lift_exits(ir)
    EXITS_OUTCOMES[outcome] = get(EXITS_OUTCOMES, outcome, 0) + 1
    RegionIR.verify(r; profile = :exits, islands = outcome in (:accepted, :muxed) ? :forbid : :allow)
    return CC.IRCode(r)
end
function roundtrip(::IfElseBackend, ir::CC.IRCode; kwargs...)
    r, outcome = lift_exits(ir; warm = true)
    IFELSE_CONVERTED[] += RegionIR.form_ifelse!(r)
    check_kept_index(r)
    RegionIR.verify(r; profile = :exits, islands = outcome in (:accepted, :muxed) ? :forbid : :allow)
    return CC.IRCode(r)
end
function roundtrip(::SingleBackend, ir::CC.IRCode; kwargs...)
    r = RegionIR.IR(ir)
    RegionIR.useindex!(r)
    outcome = try
        st = RegionIR.lift!(r; profile = :single_exit)
        SINGLE_PROMOTED[:fors] += st.fors
        SINGLE_PROMOTED[:whiles] += st.whiles
        st.muxes == 0 ? :accepted : :muxed
    catch err
        # (the lift may have changed `r` before it failed: the island is imported again)
        err isa RegionIR.LiftError && err.reason === :exceptions || rethrow()
        r = RegionIR.IR(ir)
        RegionIR.useindex!(r)
        err.reason
    end
    SINGLE_OUTCOMES[outcome] = get(SINGLE_OUTCOMES, outcome, 0) + 1
    EXITS_LAST[] = outcome
    RegionIR.verify(r; profile = :single_exit,
                    islands = outcome in (:accepted, :muxed) ? :forbid : :allow)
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

#=============================================================================
 Comparing executions: run a function and its round-tripped, lowered copy on the
 same inputs and compare what they do. `log` is the vector the test functions
 record their side effects in.
=============================================================================#

"""An exception, comparable across runs: its type and message."""
rt_payload(@nospecialize(e)) = (typeof(e), sprint(showerror, e))

"""The payloads of the exceptions on the stack, outermost first."""
rt_stack() = Any[rt_payload(x.exception) for x in current_exceptions()]

"""
    rt_outcome(log, f, args...)

What a call does: `(:ok, value)`, or `(:threw, payload, above)` with the exception
it threw and the ones it left on the exception stack above the caller's, outermost
first (the thrown one, after any it was handling when it threw); the entries it
made in `log`; how many exceptions it left on the stack after a normal return (-1
after a throw); and what changed in the part of the stack that was there before
the call (`prior`: each replaced entry, by its position from the top, and how many
were dropped; a `rethrow(e)` replaces the current exception, a pop too many drops
one). All of it is relative to the stack before the call: Julia 1.11 leaves the
exception on the stack when a `finally` returns after a throw, and leaked
exceptions stay there across calls.
"""
function rt_outcome(log::Vector{Any}, f, args...)
    empty!(log)
    depth = -1
    held = rt_stack()
    before = length(held)
    # What changed below `before`: replaced entries by their offset from the top
    # of that part, and the number of entries dropped.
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

"""`rt_outcome` for a call made while a catch is handling an exception: a pop that
also drops the caller's exception shows in the depth, or in the stack a throw
leaves."""
function rt_outcome_in_catch(log::Vector{Any}, f, args...)
    try
        throw(ErrorException("the caller's exception"))
    catch
        return rt_outcome(log, f, args...)
    end
end

"""Check `ir` with `verify_ir` and compile it. This runs outside `rt_outcome`, so a
lowering failure is a test error, never an outcome to compare."""
function rt_lower(ir::CC.IRCode)
    CC.verify_ir(ir)
    ir = CC.copy(ir)
    ir.argtypes[1] = Tuple{}
    @static if VERSION >= v"1.12-"
        ir.debuginfo.def = Symbol("unstructurized")
    end
    return Core.OpaqueClosure(ir)
end

"""Run `f` and the lowered closure `oc` on every input tuple, directly and from
inside a catch (`rt_outcome`, `rt_outcome_in_catch`); returns the mismatches."""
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
    rt_check(log, f, ir, inputs; backends=BACKENDS, kwargs...) -> Vector{String}

Round-trip `ir` (the code of `f`) through each backend and compare the result with `f`
on every input (`rt_compare`). `kwargs` go to the backends. Returns the mismatches,
each prefixed with its backend.
"""
function rt_check(log::Vector{Any}, f, ir::CC.IRCode, inputs; backends = BACKENDS, kwargs...)
    problems = String[]
    for backend in backends
        oc = rt_lower(roundtrip(backend, ir; kwargs...))
        for p in rt_compare(log, f, oc, inputs)
            push!(problems, "$(nameof(backend)): $p")
        end
    end
    return problems
end
