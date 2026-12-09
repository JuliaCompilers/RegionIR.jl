# Which of RegionIR's compiled code does loading other packages invalidate? Loading a
# package that adds methods (a `convert`, an `==`, a `getindex`) invalidates every
# compiled method instance whose inference rests on a call that the new method could now
# answer: such a call has an argument of an abstract or `Any` type, a conversion from
# `Any` to a concrete vector, or a union too large to split. The consumer then compiles it
# again on its first call (a cuTile kernel took a second longer to compile with
# StaticArrays loaded). This counts RegionIR's method instances lost, package by package,
# so that a new root shows up here first.
#
#     julia +1.13 --project=bench/invalidations bench/invalidations/invalidations.jl [--max N] [--min N] [PKG...]
#
# With `--max N` it exits with status 1 if more than N instances were lost in all, with
# `--min N` if fewer than N were: CI runs it with `--max 0` (the budget) and, in a process
# of its own, with `--min 1 CONTROL` (the check that it detects anything). The packages
# and Julia are pinned there (`Manifest-v1.13.toml`, Julia 1.13.4): another version of a
# package may add or remove a root, so a change of either is a deliberate rebaselining.
#
# RegionIR is loaded and exercised first (the lifts under both profiles, promotion, the
# passes, the verifier, export), so that code compiled at run time is exposed as well as
# the package image's. Then each package is loaded in turn (by default those of cuTile's
# test environment) and the method instances of RegionIR's that had code valid in the
# latest world before and have none after are counted and listed, with the invalidation
# log's entries for RegionIR (the method whose addition caused them, when the log names
# one). `CONTROL` stands for a positive control: a method of `Base.isempty` for
# `Vector{Any}`, more specific than the one RegionIR's code was compiled against, which
# must invalidate some of it.

using RegionIR
import RegionIR as R
const JS = Base.JuliaSyntax
const CC = Base.Compiler

const FUNCTIONS = Any[
    (JS.parse_call_chain, Tuple{JS.ParseState, JS.ParseStreamPosition, Bool}),
    (Base.tryparse_internal, Tuple{Type{Int}, String, Int, Int, Int, Bool}),
    (sum, Tuple{Vector{Float64}}),
    (sort!, Tuple{Vector{Int}}),
]

function workload()
    for (f, tt) in FUNCTIONS
        code = only(Base.code_ircode(f, tt))[1]
        for (profile, promote) in ((:exits, false), (:single_exit, false), (:single_exit, true))
            ir = R.structurize(code; profile, promote)
            R.transfers(ir)
            R.dce!(ir); R.cse!(ir); R.licm!(ir)
            R.verify(ir; profile)
            profile === :single_exit && R.expand_loops!(ir)
            CC.IRCode(ir)
            sprint(show, MIME"text/plain"(), ir)
        end
    end
end

ours(m::Method) = (mod = m.module; mod === RegionIR || parentmodule(mod) === RegionIR)
ours(@nospecialize(x)) = false

function live_specializations()
    out = Set{Core.MethodInstance}()
    Base.visit(Core.methodtable) do m
        ours(m) || return
        for mi in Base.specializations(m)
            ci = isdefined(mi, :cache) ? mi.cache : nothing
            while ci !== nothing
                if ci.max_world == typemax(UInt)
                    push!(out, mi)
                    break
                end
                ci = isdefined(ci, :next) ? ci.next : nothing
            end
        end
    end
    return out
end

const DEFAULT = [:CUDA, :NVTX, :NVML, :Microfloats, :StaticArrays, :DLFP8Types, :FFTW,
                 :GPUCompiler, :LinearAlgebra, :FileCheck, :ParallelTestRunner]

function load!(p::Symbol)
    if p === :CONTROL
        @eval Base.isempty(x::Vector{Any}) = length(x) == 0
    else
        @eval Main using $p
    end
end

# RegionIR's method instances among the log's entries, grouped by the cause the log
# gives after them (a method, or the binding or edge that changed).
function log_causes(log)
    causes = Pair{Any, Vector{Core.MethodInstance}}[]
    cur = Core.MethodInstance[]
    for (i, x) in enumerate(log)
        if x isa Core.CodeInstance
            x = x.def
        end
        if x isa Core.MethodInstance
            x.def isa Method && ours(x.def) && push!(cur, x)
        elseif x isa String
            isempty(cur) || push!(causes, (i > 1 ? log[i-1] : nothing) => cur)
            cur = Core.MethodInstance[]
        end
    end
    return causes
end

function main(pkgs)
    workload()
    println("Julia ", VERSION, ", RegionIR at ", pkgdir(RegionIR))
    total = 0
    for p in pkgs
        before = live_specializations()
        log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
        isdefined(Base, :StaticData) && Base.StaticData.debug_method_invalidation(true)
        try
            load!(p)
        finally
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            isdefined(Base, :StaticData) && Base.StaticData.debug_method_invalidation(false)
        end
        lost = sort!(collect(setdiff(before, live_specializations())); by = string)
        total += length(lost)
        println(rpad(string(p), 20), " lost ", length(lost), " of ", length(before))
        for mi in lost
            println("    ", mi)
        end
        for (cause, mis) in log_causes(log)
            println("  cause: ", cause)
            foreach(mi -> println("    ", mi), mis[1:min(end, 10)])
            length(mis) > 10 && println("    ... and ", length(mis) - 10, " more")
        end
    end
    println("total lost: ", total)
    return total
end

function parse_args(args)
    max = min = nothing
    pkgs = Symbol[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--max" || a == "--min"
            n = parse(Int, args[i + 1])
            a == "--max" ? (max = n) : (min = n)
            i += 2
        else
            push!(pkgs, Symbol(a))
            i += 1
        end
    end
    return (isempty(pkgs) ? DEFAULT : pkgs), max, min
end

let (pkgs, max, min) = parse_args(ARGS)
    total = main(pkgs)
    if max !== nothing && total > max
        println("FAIL: lost $total method instances of RegionIR, the budget is $max")
        exit(1)
    elseif min !== nothing && total < min
        println("FAIL: lost $total method instances of RegionIR, expected at least $min")
        exit(1)
    end
end
