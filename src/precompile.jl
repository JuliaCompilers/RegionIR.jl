# A workload run while the package image is generated, so that structurizing a first
# function and editing it compile little of the importer, the lifts, the verifier and the
# edit primitives (bench/latency.jl).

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

# The edits a pass makes first, which compile for 0.1-0.7 s each otherwise (a profile of
# first calls after `structurize`, 2026-12-08): an insertion, an operand, a replacement in
# place and by values, uses, a move, an erasure, dead code.
function workload_edits!(ir::IR)
    t = terminator(ir, ROOT)
    n = arguments(ir, ROOT)[3]
    add = GlobalRef(Core.Intrinsics, :add_int)
    x = insert!(ir, before(t), K_JL_CALL, add, n, Literal(1); types = (Int,))
    y = insert!(ir, before(t), K_JL_CALL, add, result(ir, x), Literal(1); types = (Int,))
    setoperand!(ir, Use(y, 3), n)
    replace_uses!(ir, result(ir, x) => n)
    replace!(ir, y, K_JL_CALL, add, n, n)
    users(ir, n)
    move!(ir, y, before(x))
    w = insert!(ir, before(t), K_JL_CALL, add, result(ir, y), Literal(1); types = (Int,))
    replace!(ir, y => (n,))
    erase!(ir, w)
    erase!(ir, x)
    dce!(ir)
    verify(ir)
end

if ccall(:jl_generating_output, Cint, ()) == 1
    let code = first(only(Base.code_ircode(workload_example, (Vector{Int}, Int))))
        for profile in (:exits, :single_exit)
            ir = structurize(code; profile)
            sprint(show, MIME"text/plain"(), ir)
            transfers(ir)           # an emitter's first question (what each owner answers)
            # what an MLIR or Tile IR emitter runs first (1.1 s on its first call otherwise)
            profile === :single_exit && exclusive_loops!(ir)
            workload_edits!(ir)
        end
    end
end
