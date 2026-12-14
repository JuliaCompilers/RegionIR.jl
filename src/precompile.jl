# Precompile common paths through import, lifting, verification and editing.
# Measure the first call with bench/latency.jl.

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
    # A runtime start makes `exclusive_loops!` peel this 64-bit range.
    for k in n:length(xs)
        s -= k
    end
    return s
end

# The single-exit lift carries both early returns through the loop results.
# See `f2` in bench/shapes.jl.
function workload_search(v::Vector{Int}, t::Int)
    a = t + 1
    b = 2t
    for i in eachindex(v)
        y = v[i]
        if y == t
            return y + a
        elseif y > b
            return y - b
        end
    end
    return a * b
end

# Exercise the editing operations a pass typically uses on its first run.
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
            transfers(ir)
            # MLIR and Tile IR expect exclusive upper bounds.
            profile === :single_exit && exclusive_loops!(ir)
            # Carry extra state through each loop, as cuTile does for tokens and
            # random number generation.
            loops = Op[]
            walk(op -> ir.op_kind[op.id] in (K_SCF_FOR, K_LOOP) && push!(loops, op), ir)
            for lp in loops
                add_loop_state!((rs, args) -> (_ -> (args[1][1],)), ir, lp, Int, Any[Literal(0)])
            end
            workload_edits!(ir)
        end
    end
    let code = first(only(Base.code_ircode(workload_search, (Vector{Int}, Int))))
        for profile in (:exits, :single_exit)
            ir = structurize(code; profile)
            profile === :single_exit && exclusive_loops!(ir)
        end
    end
end
