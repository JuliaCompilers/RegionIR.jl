# Differential fuzzing of a round-trip backend against Julia's own execution.
#
#     julia +1.12 --project=test test/fuzz/worker.jl START COUNT OUT [BACKEND]
#
# Generate COUNT try/catch programs starting at seed START. Run each through
# BACKEND (cfg, exits, single or ifelse) at several argument types and optimization
# stages. Append one row per run to OUT with seed, argument type, optimize_until,
# lift outcome, result class and message.
#
# The lift accepts the graph directly (accepted) or first makes it reducible
# (muxed). The cfg backend skips the lift (none). Result classes distinguish
# pass, mismatch, unsupported input (reject), backend failure (internal_*) and
# generated code that fails to compile (invalid).

using Test, Random
import RegionIR
using Core: SSAValue, ReturnNode, GotoIfNot, GotoNode, PhiNode, PiNode, Argument
using Base: code_ircode
include(joinpath(@__DIR__, "..", "setup.jl"))
include(joinpath(@__DIR__, "gen.jl"))

const INPUTS = [(x,) for x in (-3, 0, 1, 2, 5, 7)]
const EXTRA = [(Int, 3), (Int, 5), (Any, nothing), (Any, 3), (Any, 5)]

oneline(s) = replace(first(split(s, "\n")), '\t' => ' ')[1:min(end, 400)]

isreject(e) = e isa RegionIR.ImportError || e isa RegionIR.LiftError

function run_config(backend, f, T, ou)
    EXITS_LAST[] = :none
    ir = try
        ir, _ = only(code_ircode(f, Tuple{T}; optimize_until = ou))
        roundtrip(backend, ir)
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
            for (T, ou) in [(Int, nothing), rand(rng, EXTRA)]
                cls, msg = try
                    Base.invokelatest(run_config, backend, f, T, ou)
                catch e
                    (:harness, oneline(sprint(showerror, e)))
                end
                println(io, "$seed\t$T\t$ou\t$(EXITS_LAST[])\t$cls\t$msg")
                flush(io)
            end
        end
    end
end

const BACKEND = Dict("cfg" => CFG, "exits" => EXITS, "single" => SINGLE,
                    "ifelse" => IFELSE)[get(ARGS, 4, "cfg")]
# Verify after each edit to identify the first failure.
Base.ScopedValues.with(RegionIR.DEBUG => true) do
    main(parse(Int, ARGS[1]), parse(Int, ARGS[2]), ARGS[3], BACKEND)
end
