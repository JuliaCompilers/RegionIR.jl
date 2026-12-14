# gen_program(seed) generates Julia source for a try/catch function fz_<seed>(x).
using Random

const FZ_LOG = Any[]
rt_payload_(e) = (typeof(e), sprint(showerror, e))
@noinline fz_log(@nospecialize(v)) = (push!(FZ_LOG, v); nothing)
@noinline function fz_t(tag::Int, v::Int)
    push!(FZ_LOG, (tag, v))
    if mod(v + tag, 3) == 0
        e = tag % 3 == 0 ? ErrorException("t$tag") : tag % 3 == 1 ? DomainError(v) : ArgumentError("a$tag")
        push!(FZ_LOG, (:throw, tag))
        throw(e)
    end
    return mod(v, 5) + 1
end
@noinline fz_throw(tag::Int) = (push!(FZ_LOG, (:throw, tag)); throw(ErrorException("x$tag")))
using Base.ScopedValues
const FZ_SV = ScopedValue(0)
@noinline fz_sv() = FZ_SV[]

mutable struct G
    rng::Xoshiro
    depth::Int
    counters::Vector{String}   # loop counters in scope
    inloop::Bool
    incatch::Bool
    infinally::Bool
    nogoto::Bool
    nctr::Int
    ntag::Int
    nstmt::Int
    lines::Vector{String}
    ind::Int
end

emit(g, s) = push!(g.lines, "    "^g.ind * s)
r(g, p) = rand(g.rng) < p

function vexpr(g)
    c = rand(g.rng, 1:10)
    c <= 3 && return "x"
    c <= 5 && return "acc"
    c <= 7 && !isempty(g.counters) && return rand(g.rng, g.counters)
    c == 8 && r(g, 0.3) && return rand(g.rng, ("u1", "u2"))
    return string(rand(g.rng, 0:4))
end

function cond(g)
    c = rand(g.rng, 1:4)
    if c == 1
        return "x > $(rand(g.rng, -2:6))"
    elseif c == 2 && !isempty(g.counters)
        return "$(rand(g.rng, g.counters)) == $(rand(g.rng, 1:3))"
    else
        return "mod($(vexpr(g)), $(rand(g.rng, 2:3))) == $(rand(g.rng, 0:1))"
    end
end

newtag(g) = (g.ntag += 1)

function block(g, n=rand(g.rng, 1:3))
    g.ind += 1
    for _ in 1:n
        stmt(g)
    end
    g.ind -= 1
end

function with(f, g; kw...)
    saved = (g.inloop, g.incatch, g.infinally, g.nogoto, copy(g.counters))
    for (k, v) in kw
        setfield!(g, k, v)
    end
    g.depth += 1
    f()
    g.depth -= 1
    g.inloop, g.incatch, g.infinally, g.nogoto, g.counters = saved
end

function simple(g)
    c = rand(g.rng, 1:6)
    if c <= 2
        emit(g, "acc += fz_t($(newtag(g)), $(vexpr(g)))")
    elseif c == 3
        emit(g, "fz_log($(vexpr(g)))")
    elseif c == 4
        emit(g, "$(rand(g.rng, ("u1", "u2"))) = fz_t($(newtag(g)), $(vexpr(g)))")
    elseif c == 5
        emit(g, "if $(cond(g)); fz_throw($(newtag(g))); end")
    else
        emit(g, "acc += $(vexpr(g))")
    end
end

function jump(g)
    opts = String["return acc + $(rand(g.rng, 0:9))"]
    g.nogoto || push!(opts, "@goto fzdone")
    g.inloop && append!(opts, ["break", "continue"])
    g.incatch && push!(opts, "rethrow()")
    j = rand(g.rng, opts)
    emit(g, "if $(cond(g)); $j; end")
end

function trystmt(g)
    kind = rand(g.rng, (:catch, :catch, :catche, :finally, :catchfinally, :catchelse))
    fin = kind in (:finally, :catchfinally)
    emit(g, "try")
    with(() -> block(g), g; nogoto=g.nogoto || fin)
    if kind in (:catch, :catche, :catchfinally, :catchelse)
        named = kind == :catche || r(g, 0.3)
        emit(g, named ? "catch e" : "catch")
        g.ind += 1
        named && emit(g, "fz_log(typeof(e))")
        g.ind -= 1
        with(() -> block(g), g; incatch=true, nogoto=g.nogoto || fin)
    end
    if kind == :catchelse
        emit(g, "else")
        with(() -> block(g), g)
    end
    if kind in (:finally, :catchfinally)
        emit(g, "finally")
        with(() -> block(g), g; infinally=true, nogoto=true)
    end
    emit(g, "end")
end

function loopstmt(g)
    g.nctr += 1
    c = "i$(g.nctr)"
    n = rand(g.rng, 1:3)
    if r(g, 0.5)
        emit(g, "for $c in 1:$n")
    else
        emit(g, "$c = 0")
        emit(g, "while $c < $n")
        g.ind += 1; emit(g, "$c += 1"); g.ind -= 1
    end
    with(() -> block(g), g; inloop=true, incatch=false, counters=[g.counters; c])
    emit(g, "end")
end

function stmt(g)
    g.nstmt += 1
    if g.depth >= 4 || g.nstmt > 30
        r(g, 0.3) ? jump(g) : simple(g)
        return
    end
    c = rand(g.rng, 1:20)
    if c <= 5
        simple(g)
    elseif c <= 10
        trystmt(g)
    elseif c <= 12
        loopstmt(g)
    elseif c <= 15
        jump(g)
    elseif c <= 17
        emit(g, "if $(cond(g))")
        with(() -> block(g), g)
        if r(g, 0.5)
            emit(g, "else")
            with(() -> block(g), g)
        end
        emit(g, "end")
    elseif c == 18
        emit(g, "@with FZ_SV => $(vexpr(g)) begin")
        g.ind += 1; emit(g, "fz_log(fz_sv())"); g.ind -= 1
        with(() -> block(g), g)
        emit(g, "end")
    elseif c == 19 && g.incatch
        emit(g, "fz_log(length(current_exceptions()))")
    else
        simple(g)
    end
end

function gen_program(seed)
    g = G(Xoshiro(seed), 0, String[], false, false, false, false, 0, 0, 0, String[], 1)
    emit(g, "acc = 0")
    emit(g, "local u1, u2")
    g.ind -= 1
    block(g, rand(g.rng, 2:4))
    g.ind += 1
    emit(g, "@label fzdone")
    emit(g, r(g, 0.2) ? "return acc + u1" : "return acc")
    return "function fz_$(seed)(x)\n" * join(g.lines, "\n") * "\nend\n"
end
