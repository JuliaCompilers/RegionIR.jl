# Small fixtures for the shapes structurization has to handle; f2 is the search loop
# with two early returns that the plan's section 1 uses as its example.

@noinline g(x) = Base.inferencebarrier(x)::Int

# values defined in an arm, used after the join; the other arm diverges
function f1(x::Int, c::Bool)
    if c
        a = g(x); b = g(a)
    else
        throw(ArgumentError("no"))
    end
    return a + b
end

# search loop with early exits and values live across it
function f2(v::Vector{Int}, t::Int)
    a = g(t); b = g(a)
    for i in eachindex(v)
        y = g(v[i])
        if y == t
            return y + a
        elseif y > b
            return y - b
        end
    end
    return a * b
end

# short-circuit condition with a shared continuation
function f3(x::Int, y::Int)
    a = g(x); b = g(y)
    if a > 0 && b > 0
        r = g(a + b)
    else
        r = g(a - b)
    end
    return r + a
end
