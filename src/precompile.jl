# A workload run while the package image is generated, so that structurizing a first
# function compiles little of the importer, the lifts and the verifier (bench/latency.jl).

function workload_example(xs::Vector{Int}, n::Int)
    s = 0
    i = 1
    while i <= length(xs)
        x = xs[i]
        x < 0 && return -1
        if x > n
            s += x
        else
            s -= 1
        end
        i += 1
    end
    for k in 1:n
        s += k
    end
    return s
end

if ccall(:jl_generating_output, Cint, ()) == 1
    let code = first(only(Base.code_ircode(workload_example, (Vector{Int}, Int))))
        for profile in (:exits, :single_exit)
            ir = structurize(code; profile)
            sprint(show, MIME"text/plain"(), ir)
            transfers(ir)           # an emitter's first question (what each owner answers)
        end
    end
end
