# Differential fuzzing of a round-trip backend against Julia's own execution.
#
#     julia +1.12 --project=test test/fuzz/worker.jl START COUNT OUT [BACKEND]
#
# Generates the programs `fz_START` ... with the generator of the try/catch fuzzer
# (`gen.jl` in `ENV["FUZZDIR"]`, by default ~/Julia/tmp/irstructurizer-fuzz), takes each
# through BACKEND (`legacy`, `cfg`, `exits`, `single`, `extract` or `ifelse`, see
# test/setup.jl) at a few argument types and optimization stops, runs it, and appends one
# line per configuration to OUT: seed, argument type, `optimize_until`, `promote`,
# class, message. For `exits`, `single`, `extract` and `ifelse` the `promote` column
# holds how the lift went instead: `accepted`, `muxed` (irreducible, made reducible with
# a multiplexer first), or why the function stayed a `cfg` island (`exceptions`). The
# class is `pass`, `mismatch`, `reject` (the backend refused the input), `internal_*` (it
# failed), or `invalid` (the generated program does not compile).

using Test, Random
import IRStructurizer, RegionIR
using Core: SSAValue, ReturnNode, GotoIfNot, GotoNode, PhiNode, PiNode, Argument
using Base: code_ircode
include(joinpath(@__DIR__, "..", "setup.jl"))
const FUZZDIR = get(ENV, "FUZZDIR", joinpath(homedir(), "Julia", "tmp", "irstructurizer-fuzz"))
include(joinpath(FUZZDIR, "gen.jl"))

const INPUTS = [(x,) for x in (-3, 0, 1, 2, 5, 7)]
const EXTRA = [(Int, 3), (Int, 5), (Any, nothing), (Any, 3), (Any, 5)]

oneline(s) = replace(first(split(s, "\n")), '\t' => ' ')[1:min(end, 400)]

isreject(e) = e isa IRStructurizer.UnstructuredControlFlowError || e isa RegionIR.ImportError ||
              e isa RegionIR.LiftError

function run_config(backend, f, T, ou, promote)
    EXITS_LAST[] = :none
    ir = try
        ir, _ = only(code_ircode(f, Tuple{T}; optimize_until = ou))
        roundtrip(backend, ir; exceptions = :structured, promote)
    catch e
        isreject(e) && return (:reject, oneline(sprint(showerror, e)))
        return (:internal_structurize, oneline(sprint(showerror, e)))
    end
    oc = try
        rt_lower(ir)
    catch e
        return (:internal_lower, oneline(sprint(showerror, e)))
    end
    probs = try
        rt_compare(FZ_LOG, f, oc, INPUTS)
    catch e
        return (:internal_run, oneline(sprint(showerror, e)))
    end
    isempty(probs) ? (:pass, "") : (:mismatch, oneline(probs[1]))
end

function main(start, count, outfile, backend)
    # the CFG backend has no `promote` option: one configuration each
    promotes = backend isa LegacyBackend ? (true, false) : (true,)
    open(outfile, "a") do io
        for seed in start:start+count-1
            write(outfile * ".cur", string(seed))
            src = gen_program(seed)
            f = try
                Core.eval(Main, Meta.parse(src))
                Base.invokelatest(getfield, Main, Symbol("fz_$seed"))
            catch e
                println(io, "$seed\t-\t-\t-\tinvalid\t", oneline(sprint(showerror, e)))
                flush(io); continue
            end
            rng = Xoshiro(seed + 1_000_000)
            for (T, ou) in [(Int, nothing), rand(rng, EXTRA)], promote in promotes
                cls, msg = try
                    Base.invokelatest(run_config, backend, f, T, ou, promote)
                catch e
                    (:harness, oneline(sprint(showerror, e)))
                end
                col = backend isa Union{ExitsBackend, SingleBackend, ExtractBackend, IfElseBackend} ? EXITS_LAST[] : promote
                println(io, "$seed\t$T\t$ou\t$col\t$cls\t$msg")
                flush(io)
            end
        end
    end
end

const BACKEND = Dict("legacy" => LEGACY, "cfg" => CFG, "exits" => EXITS,
                    "single" => SINGLE, "extract" => EXTRACT, "ifelse" => IFELSE)[get(ARGS, 4, "cfg")]
# every IR made verifies itself after each edit, so that a failure names the edit
Base.ScopedValues.with(RegionIR.DEBUG => true) do
    main(parse(Int, ARGS[1]), parse(Int, ARGS[2]), ARGS[3], BACKEND)
end
