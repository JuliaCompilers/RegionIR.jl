# Size and cost of structurized output on a fixed corpus.
#
#     julia +1.13 --project=bench -e 'using Pkg; Pkg.instantiate()'    # once
#     julia +1.13 --project=bench bench/structurize.jl [--no-sweep] [--lift NAME]...
#
# Metrics for each function and lift
#
#   ops          all operations except terminators
#   extracts     getfield calls that extract control-flow results
#   exit_values  values carried by yield, break and continue
#   absent       undefined exit values (excludes loop initializers)
#   discrim      integer exit literals, an upper bound on exit discriminators
#   loops        general loops
#   whiles       promoted condition loops
#   fors         promoted counted loops
#   ms           best of three runs after warm-up, including import
#
# For :exits the second table compares the output to the lift's accounting.
# After merging equivalent block arguments, each remaining input slot is carried
# by a branch, initializes a loop, aliases its argument or is retained by a block.
# A label forwarding values to a loop and a try exporting protected values add
# operands of their own. `repair` counts operands left unaccounted for. It should
# be zero. The sweep sums absolute values.
#
# The corpus combines three parser functions, the fixtures in shapes.jl and
# inferred signatures from Base. Report exception handlers separately.

using Core: PhiNode

include(joinpath(@__DIR__, "shapes.jl"))
include(joinpath(@__DIR__, "corpus.jl"))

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

const COLUMNS = (:ops, :extracts, :exit_values, :absent, :discrim, :loops, :whiles, :fors)


## Lifts

# Time run(ir) and collect the output metrics in COLUMNS with count.

import RegionIR as R

function exits_run(ir)
    r = R.IR(ir)
    return r, R.lift!(r)
end

function exits_count((ir, st))
    counts = count_ops(ir)
    carried = counts.exit_values + counts.loop_inputs
    expected = st.branch_slots + st.init_slots + st.retained + st.forwarded + st.try_carries
    return (; counts..., branch = st.branch_slots, init = st.init_slots,
            st.forwarded, st.aliased, st.retained, st.try_carries, repair = carried - expected)
end

single_run(ir) = (r = R.IR(ir); R.lift!(r; profile = :single_exit, promote = false); r)
single_promote_run(ir) = (r = R.IR(ir); R.lift!(r; profile = :single_exit); r)

function count_ops(ir)
    ops = extracts = exit_values = loop_inputs = absent = discrim = loops = whiles = fors = 0
    R.walk(ir) do op
        k = R.kind(ir, op)
        if k == R.K_LOOP
            loops += 1
            loop_inputs += length(R.operands(ir, op))
        end
        k == R.K_SCF_WHILE && (whiles += 1)
        k == R.K_SCF_FOR && (fors += 1)
        if k == R.K_YIELD || k == R.K_BREAK || k == R.K_CONTINUE
            vals = k == R.K_YIELD ? R.operands(ir, op) :
                   R.arguments(ir, only(R.edges(ir, op)))
            for o in vals
                exit_values += 1
                o isa R.Absent && (absent += 1)
                o isa R.Literal && o.value isa Integer && (discrim += 1)
            end
        end
        R.isterminator(k) && return
        ops += 1
        k == R.K_JL_CALL || return
        f = R.callee(ir, op)
        f !== nothing && something(f) === getfield || return
        x = R.operands(ir, op)[2]
        x isa R.Value || return
        d = R.def(ir, x)
        d isa R.ResultOf && R.ownsregions(R.kind(ir, d.op)) && (extracts += 1)
    end
    return (; ops, extracts, exit_values, loop_inputs, absent, discrim, loops, whiles, fors)
end

const LIFTS = Dict{String, Tuple{Function, Function}}(
    "RegionIR-exits" => (exits_run, exits_count),
    "RegionIR-single" => (single_run, count_ops),
    "RegionIR-single-promote" => (single_promote_run, count_ops),
)

# the provenance columns, for lifts that report them
const PROVENANCE = (:branch, :init, :forwarded, :aliased, :retained, :try_carries, :repair)


## Measurement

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

function report_sweep(lifts)
    cases = sweep_cases()
    eh = filter(c -> has_eh(c[2]), cases)
    noneh = filter(c -> !has_eh(c[2]), cases)
    println("## Sweep of ", join(string.(SWEEP_MODULES), ", "), "\n")
    println("$(length(cases)) distinct signatures, $(length(eh)) with exception handling. ",
            "Each row sums over the methods that lift succeeded on.\n")
    println("### Without exception handling\n")
    sweep_table(lifts, noneh)
    println("### With exception handling\n")
    sweep_table(lifts, eh)
end

function sweep_table(lifts, cases)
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
        for (_, ir) in cases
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
                    # Count absolute differences so opposite errors cannot cancel.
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
    println("Julia $VERSION\n")
    report_named(lifts)
    sweep && report_sweep(lifts)
end

main(ARGS)
