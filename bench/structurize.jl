# Size and cost of structurized output on a fixed corpus.
#
#     julia +1.13 --project=bench -e 'using Pkg; Pkg.instantiate()'    # once
#     julia +1.13 --project=bench bench/structurize.jl [--no-sweep] [--lift NAME]...
#
# For each lift and each function of the corpus it reports:
#
#   ops          operations in the structured output, control-flow operations included
#                and terminators excluded
#   extracts     `getfield` calls reading a result back out of a control-flow operation
#   exit_values  values carried by `yield`, `break` and `continue`
#   absent       exit-value slots filled with an undefined placeholder (`Undef` in
#                IRStructurizer); loop initializers are not counted
#   discrim      integer literals among the exit values: an upper bound on the
#                discriminators that encode which exit was taken
#   loops, whiles, fors
#                general loops, condition loops and counted loops in the output (the
#                last two only where a lift promotes)
#   ms           time to structurize, best of three runs after a warm-up
#
# For RegionIR's lifts a second table says where the values their transfers carry come
# from. Every edge argument of the imported CFG is a slot. The lift reports how many it
# carried by `continue`, `break` and `yield` (`branch`), as the operands of a loop
# entered from one forward edge (`init`), and by a `block` defining a block argument
# with one input (`retained`). Counted on the output instead: block arguments replaced
# by their one input (`aliased`, gone after the lift), and loop operands that are new
# values, results of the `block` just before the loop (`forwarded`, a label forwarding
# into a loop; a block argument the lift kept is an edge's slot). `repair` is what the output carries (transfers and loop operands) beyond the
# slots not aliased and the forwarded values: values that would exist only to repair
# scope. It must be 0 (the sweep sums its absolute value). `ms` includes the import
# from `IRCode`.
#
# The corpus is the three parser functions of PLAN.md section 1, the fixtures of
# `shapes.jl`, and a sweep of every method in a few Base modules that infers with concrete
# argument types (each signature once). Functions with exception handling are counted but
# not lifted. Counts depend on the Julia version: PLAN.md section 1 was measured on 1.13.4
# with IRStructurizer 0.8.1.

using Core: PhiNode, EnterNode

include(joinpath(@__DIR__, "shapes.jl"))

const JS = Base.JuliaSyntax

const NAMED = Any[
    ("JuliaSyntax.parse_call_chain", JS.parse_call_chain,
     Tuple{JS.ParseState, JS.ParseStreamPosition, Bool}),
    ("JuliaSyntax.parse_string", JS.parse_string, Tuple{JS.ParseState, Bool}),
    ("Base.tryparse_internal", Base.tryparse_internal,
     Tuple{Type{Int}, String, Int, Int, Int, Bool}),
    ("shapes.f1", f1, Tuple{Int, Bool}),
    ("shapes.f2", f2, Tuple{Vector{Int}, Int}),
    ("shapes.f3", f3, Tuple{Int, Int}),
]

const SWEEP_MODULES = (Base, Base.Sort, Base.Math, Base.Unicode, Base.Ryu, Base.JuliaSyntax)

const COLUMNS = (:ops, :extracts, :exit_values, :absent, :discrim, :loops, :whiles, :fors)


## lifts

# A lift is a pair of functions: `run` structurizes an `IRCode` (this is what is timed)
# and `count` returns a NamedTuple with the fields in `COLUMNS` for its output.

import IRStructurizer as Old

old_run(ir) = Old.StructuredIRCode(ir; validate=false, promote=false)
old_promote_run(ir) = Old.StructuredIRCode(ir; validate=false, promote=true)

function old_count(sci)
    cf = Set{Int}()     # SSA ids of control-flow operations, whose results are tuples
    for b in Old.eachblock(sci), inst in Old.instructions(b)
        inst[:stmt] isa Old.ControlFlowOp && push!(cf, inst.ssa_idx)
    end
    ops = extracts = exit_values = absent = discrim = loops = whiles = fors = 0
    for b in Old.eachblock(sci)
        tm = Old.terminator(b)
        if tm isa Union{Old.YieldOp, Old.BreakOp, Old.ContinueOp}
            for v in tm.values
                exit_values += 1
                v isa Old.Undef && (absent += 1)
                v isa Integer && (discrim += 1)
            end
        end
        for inst in Old.instructions(b)
            ops += 1
            st = inst[:stmt]
            st isa Old.LoopOp && (loops += 1)
            st isa Old.WhileOp && (whiles += 1)
            st isa Old.ForOp && (fors += 1)
            if st isa Expr && st.head === :call && length(st.args) == 3 &&
               st.args[1] === getfield && st.args[2] isa Core.SSAValue &&
               st.args[2].id in cf
                extracts += 1
            end
        end
    end
    return (; ops, extracts, exit_values, absent, discrim, loops, whiles, fors)
end

import RegionIR as New

function new_run(ir)
    r = New.IR(ir)
    cfg = first(New.ops(r, New.ROOT))
    slots = length(New.operands(r, cfg))
    args = New.Value[]
    for b in New.regions(r, cfg)
        append!(args, New.arguments(r, b))
        t = New.terminator(r, b)
        New.isexplicit(r, t) || continue
        slots += sum(e -> length(New.arguments(r, e)), New.edges(r, t); init = 0)
    end
    st = New.lift!(r)
    return r, st, slots, args
end

function new_count((ir, st, slots, args))
    ops = extracts = exit_values = absent = discrim = carried = forwarded = 0
    loops = whiles = fors = 0
    argset = Set(args)
    New.walk(ir) do op
        k = New.kind(ir, op)
        k == New.K_LOOP && (loops += 1)
        if k == New.K_YIELD || k == New.K_BREAK || k == New.K_CONTINUE
            vals = k == New.K_YIELD ? New.operands(ir, op) :
                   New.arguments(ir, only(New.edges(ir, op)))
            for o in vals
                exit_values += 1
                New.isabsent(o) && (absent += 1)
                New.isliteral(o) && New.literal(ir, o) isa Integer && (discrim += 1)
            end
        end
        if k == New.K_LOOP
            carried += length(New.operands(ir, op))
            prev = New.prev_op(ir, op)
            if prev !== nothing && New.kind(ir, prev) == New.K_BLOCK
                rs = New.results(ir, prev)
                forwarded += count(o -> New.isvalue(o) && New.value(o) in rs &&
                                        !(New.value(o) in argset), New.operands(ir, op))
            end
        end
        New.isterminator(k) && return
        ops += 1
        if k == New.K_JL_CALL && New.callee(ir, op) == Some(getfield)
            x = New.operands(ir, op)[2]
            if New.isvalue(x)
                d = New.def(ir, New.value(x))
                d isa New.ResultOf && New.ownsregions(New.kind(ir, d.op)) && (extracts += 1)
            end
        end
    end
    carried += exit_values
    aliased = count(a -> !New.isalive(ir, a), args)
    repair = carried - (slots - aliased) - forwarded
    return (; ops, extracts, exit_values, absent, discrim, loops, whiles, fors,
            branch = st.branch_slots, init = st.init_slots, forwarded, aliased,
            retained = st.retained, repair)
end

single_run(ir) = (r = New.IR(ir); New.lift!(r; profile = :single_exit, promote = false); r)
single_promote_run(ir) = (r = New.IR(ir); New.lift!(r; profile = :single_exit); r)

# The columns for single-exit output: multiplexers add values of their own, so the
# provenance table does not apply.
function single_count(ir)
    ops = extracts = exit_values = absent = discrim = loops = whiles = fors = 0
    New.walk(ir) do op
        k = New.kind(ir, op)
        k == New.K_LOOP && (loops += 1)
        k == New.K_SCF_WHILE && (whiles += 1)
        k == New.K_SCF_FOR && (fors += 1)
        if k == New.K_YIELD || k == New.K_BREAK || k == New.K_CONTINUE
            vals = k == New.K_YIELD ? New.operands(ir, op) :
                   New.arguments(ir, only(New.edges(ir, op)))
            for o in vals
                exit_values += 1
                New.isabsent(o) && (absent += 1)
                New.isliteral(o) && New.literal(ir, o) isa Integer && (discrim += 1)
            end
        end
        New.isterminator(k) && return
        ops += 1
        if k == New.K_JL_CALL && New.callee(ir, op) == Some(getfield)
            x = New.operands(ir, op)[2]
            if New.isvalue(x)
                d = New.def(ir, New.value(x))
                d isa New.ResultOf && New.ownsregions(New.kind(ir, d.op)) && (extracts += 1)
            end
        end
    end
    return (; ops, extracts, exit_values, absent, discrim, loops, whiles, fors)
end

const LIFTS = Dict{String, Tuple{Function, Function}}(
    "IRStructurizer-0.8" => (old_run, old_count),
    "IRStructurizer-0.8-promote" => (old_promote_run, old_count),
    "RegionIR-exits" => (new_run, new_count),
    "RegionIR-single" => (single_run, single_count),
    "RegionIR-single-promote" => (single_promote_run, single_count),
)

# the provenance columns, for lifts that report them
const PROVENANCE = (:branch, :init, :forwarded, :aliased, :retained, :repair)


## measurement

has_eh(ir) = any(s -> s isa EnterNode, ir.stmts.stmt)

function measure((run, count), ir)
    r = count(run(ir))              # also the warm-up
    t = minimum(1:3) do _
        @elapsed run(ir)
    end
    return (; r..., ms = 1e3t)
end

function ircode_stats(ir)
    phi_edges = sum(s -> s isa PhiNode ? length(s.edges) : 0, ir.stmts.stmt; init=0)
    return (; stmts = length(ir.stmts), phi_edges)
end

function report_named(lifts)
    println("## Named functions\n")
    hdr = ["function", "lift", "IRCode stmts", "phi edges", string.(COLUMNS)..., "ms"]
    println("| ", join(hdr, " | "), " |")
    println("|", join(["---"; fill("---:", length(hdr) - 1)], "|"), "|")
    prov = Any[]
    for (name, f, tt) in NAMED
        ir, _ = only(Base.code_ircode(f, tt))
        s = ircode_stats(ir)
        for lname in lifts
            cells = try
                r = measure(LIFTS[lname], ir)
                haskey(r, :repair) && push!(prov, (name, lname, r))
                [string.(getfield.(Ref(r), COLUMNS))..., string(round(r.ms; digits=2))]
            catch err
                [sprint(showerror, err)[1:min(end, 60)]; fill("", length(COLUMNS))]
            end
            println("| ", join([name, lname, string(s.stmts), string(s.phi_edges), cells...], " | "), " |")
        end
    end
    println()
    isempty(prov) && return
    println("### Where carried values come from\n")
    hdr = ["function", "lift", string.(PROVENANCE)...]
    println("| ", join(hdr, " | "), " |")
    println("|", join(["---"; "---"; fill("---:", length(PROVENANCE))], "|"), "|")
    for (name, lname, r) in prov
        println("| ", join([name, lname, (string(getfield(r, k)) for k in PROVENANCE)...], " | "), " |")
    end
    println()
end

function sweep_cases()
    cases = Any[]
    seen = Set{Any}()
    for m in SWEEP_MODULES, name in names(m; all=true)
        isdefined(m, name) || continue
        f = getfield(m, name)
        f isa Function || continue
        for meth in methods(f)
            sig = meth.sig
            sig isa DataType || continue
            all(isconcretetype, sig.parameters[2:end]) || continue
            sig in seen && continue
            push!(seen, sig)
            irs = try
                Base.code_ircode_by_type(sig)
            catch
                continue
            end
            for (ir, _) in irs
                push!(cases, (sig, ir))
            end
        end
    end
    return cases
end

function report_sweep(lifts)
    cases = sweep_cases()
    eh = count(c -> has_eh(c[2]), cases)
    noneh = filter(c -> !has_eh(c[2]), cases)
    println("## Sweep of ", join(string.(SWEEP_MODULES), ", "), "\n")
    println("$(length(cases)) distinct signatures; $eh with exception handling skipped. ",
            "Each row sums over the methods that lift succeeded on.\n")
    hdr = ["lift", "lifted", "failed", "IRCode stmts", "phi edges", string.(COLUMNS)..., "s"]
    println("| ", join(hdr, " | "), " |")
    println("|", join(["---"; fill("---:", length(hdr) - 1)], "|"), "|")
    provs = Any[]
    for lname in lifts
        run, count = LIFTS[lname]
        tot = Dict(k => 0 for k in COLUMNS)
        prov = Dict(k => 0 for k in PROVENANCE)
        has_prov = false
        lifted = failed = stmts = edges = 0
        t = 0.0
        for (_, ir) in noneh
            local r, dt
            try
                run(ir)                     # compile once, then time
                dt = @elapsed out = run(ir)
                r = count(out)
            catch
                failed += 1
                continue
            end
            lifted += 1
            t += dt
            s = ircode_stats(ir)
            stmts += s.stmts
            edges += s.phi_edges
            for k in COLUMNS
                tot[k] += getfield(r, k)
            end
            if haskey(r, :repair)
                has_prov = true
                for k in PROVENANCE
                    # a repair in one function must not cancel out in the sum
                    prov[k] += k === :repair ? abs(r.repair) : getfield(r, k)
                end
            end
        end
        has_prov && push!(provs, (lname, prov))
        println("| ", join([lname, string(lifted), string(failed), string(stmts),
                            string(edges), (string(tot[k]) for k in COLUMNS)...,
                            string(round(t; digits=2))], " | "), " |")
    end
    println()
    isempty(provs) && return
    println("| lift | ", join(string.(PROVENANCE), " | "), " |")
    println("|---|", join(fill("---:", length(PROVENANCE)), "|"), "|")
    for (lname, prov) in provs
        println("| ", lname, " | ", join((string(prov[k]) for k in PROVENANCE), " | "), " |")
    end
    println()
end

function main(args)
    lifts = String[]
    sweep = true
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--no-sweep"
            sweep = false
        elseif a == "--lift"
            i += 1
            push!(lifts, args[i])
        else
            error("unknown argument $a")
        end
        i += 1
    end
    isempty(lifts) && append!(lifts, sort!(collect(keys(LIFTS))))
    println("Julia $VERSION, IRStructurizer $(pkgversion(Old))\n")
    report_named(lifts)
    sweep && report_sweep(lifts)
end

main(ARGS)
