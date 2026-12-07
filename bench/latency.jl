# Latency: the time to structurize in a fresh process, compilation included.
#
#     julia +1.13 --project=bench bench/latency.jl [--repeat N]
#
# Each row runs in a process of its own, which loads RegionIR (`load`), asks Julia for the
# `IRCode` (not timed), then structurizes it twice with `structurize`'s defaults for the
# profile: `first` is what a consumer waits for on its first function, `second` the
# steady state. The sweep rows structurize every function of the Base sweep without
# exception handling (`corpus.jl`) twice over, so `first` is a cold pass over many
# functions of different shapes and `second` a warm one; `lifted` counts the functions
# that did not end in a `LiftError`. With `--repeat N` each row is the best of `N`
# processes.

include(joinpath(@__DIR__, "corpus.jl"))

const JS = Base.JuliaSyntax

const NAMED = Dict(
    "parse_call_chain" => (JS.parse_call_chain, Tuple{JS.ParseState, JS.ParseStreamPosition, Bool}),
    "parse_string" => (JS.parse_string, Tuple{JS.ParseState, Bool}),
)

const CASES = [("parse_call_chain", :single_exit), ("parse_call_chain", :exits),
               ("parse_string", :single_exit), ("parse_string", :exits),
               ("sweep", :single_exit), ("sweep", :exits)]

function child(name, profile, load)
    run = code -> RegionIR.structurize(code; profile)
    if name == "sweep"
        codes = [ir for (_, ir) in sweep_cases() if !has_eh(ir)]
        nlifted = Ref(0)
        pass() = @elapsed for code in codes
            try
                run(code)
                nlifted[] += 1
            catch err
                err isa RegionIR.LiftError || rethrow()
            end
        end
        first, second = pass(), pass()
        lifted = "$(nlifted[] ÷ 2) of $(length(codes))"
    else
        f, tt = NAMED[name]
        code = only(Base.code_ircode(f, tt))[1]
        first = @elapsed run(code)
        second = @elapsed run(code)
        lifted = "1 of 1"
    end
    println("RESULT\t", lifted, "\t", load, "\t", first, "\t", second)
end

function main(args)
    repeat = 1
    i = 1
    while i <= length(args)
        if args[i] == "--repeat"
            repeat = parse(Int, args[i+1])
            i += 2
        else
            error("unknown argument $(args[i])")
        end
    end
    project = dirname(Base.active_project())
    println("Julia $VERSION; best of $repeat fresh process(es) per row\n")
    println("| function | profile | lifted | load s | first s | second s |")
    println("|---|---|---:|---:|---:|---:|")
    for (name, profile) in CASES
        best = fill(Inf, 3)
        lifted = ""
        for _ in 1:repeat
            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project $(@__FILE__) --child $name $profile`
            fields = split(only(filter(startswith("RESULT"), readlines(cmd))), '\t')
            lifted = fields[2]
            best = min.(best, parse.(Float64, fields[3:end]))
        end
        println("| ", join([name, ":$profile", lifted,
                            (string(round(t; digits = 3)) for t in best)...], " | "), " |")
    end
end

if get(ARGS, 1, "") == "--child"
    t0 = time()
    using RegionIR
    child(ARGS[2], Symbol(ARGS[3]), time() - t0)
else
    main(ARGS)
end
