# Cost of the IR's storage and editing.
#
#     julia +1.13 --project=bench bench/edit.jl
#
# For Julia functions of the structurize benchmark and for synthetic `test`-dialect IR of
# growing size it reports, separately:
#
#   import       `IR(code)` from `IRCode` (Julia functions only)
#   walk         a read-only walk over every operation and operand
#   index        attaching the use index (its first query)
#   rewrite      a greedy rewrite loop over a worklist, with edit checks on and off
#   bytes/op     the payload of the IR's columns and pools per operation, without and
#                with the use index (not the interning dictionaries, the objects literals
#                and attributes point to, or the Julia layer's tables)
#
# Times are the minimum of five runs, after a warm-up.

using RegionIR
using RegionIR: IR, Op, Value, Literal, Builder, value!, return!, walk, all_operands,
                isvalue, results, operands, kind, uses, nuses, replace_uses!, erase!,
                replace!, unpack, useindex!, drop_useindex!, CHECK_EDITS, K_TEST_ADD,
                K_TEST_MUL, K_JL_CALL, ROOT

const CC = Base.Compiler
const JS = Base.JuliaSyntax

const FUNCTIONS = Any[
    ("JuliaSyntax.parse_call_chain", JS.parse_call_chain,
     Tuple{JS.ParseState, JS.ParseStreamPosition, Bool}),
    ("JuliaSyntax.parse_string", JS.parse_string, Tuple{JS.ParseState, Bool}),
    ("Base.tryparse_internal", Base.tryparse_internal,
     Tuple{Type{Int}, String, Int, Int, Int, Bool}),
]

function best(f; n = 5)
    f()
    return minimum(1:n) do _
        @elapsed f()
    end
end

# The best time of `f(setup())` over five runs, not counting `setup`.
function best_on(f, setup; n = 5)
    f(setup())
    return minimum(1:n) do _
        x = setup()
        @elapsed f(x)
    end
end
ms(t) = round(1e3t; digits = 3)

# The payload of the IR's columns and pools: not the dictionaries that intern literals
# and bindings, the objects literals and attributes point to, the dominator cache, or the
# Julia layer's tables.
function core_bytes(ir::IR)
    n = 0
    for f in fieldnames(IR)
        f in (:ext, :useindex, :listeners, :literal_ids, :binding_ids) && continue
        x = getfield(ir, f)
        if x isa Vector{Vector{Value}} || x isa Vector{Vector{RegionIR.Region}}
            n += sizeof(x) + sum(sizeof, x; init = 0)
        elseif x isa Vector
            n += sizeof(x)
        end
    end
    return n
end
function index_bytes(ir::IR)
    idx = ir.useindex
    idx === nothing && return 0
    return sum(sizeof, (idx.next, idx.prev, idx.owner, idx.head, idx.count)) +
           sum(sizeof, values(idx.tokens); init = 0)
end

function read_walk(ir::IR)
    n = 0
    walk(ir) do op
        for o in all_operands(ir, op)
            isvalue(o) && (n += 1)
        end
    end
    return n
end

# Synthetic: a chain of `n` additions, every fifth adding a literal zero.
function synthetic(n)
    ir = IR([Int])
    x, = RegionIR.arguments(ir, ROOT)
    b = Builder(ir)
    v = x
    for i in 1:n
        v = value!(b, K_TEST_ADD, v, i % 5 == 0 ? Literal(0) : Literal(i); type = Int)
    end
    return!(b, v)
    return ir
end

# Greedy rewrite: `x + 0` becomes `x`, from a worklist, until nothing matches.
function fold_zeros!(ir::IR)
    work = Op[]
    walk(op -> push!(work, op), ir)
    n = 0
    while !isempty(work)
        op = pop!(work)
        RegionIR.isalive(ir, op) && kind(ir, op) == K_TEST_ADD || continue
        a, z = operands(ir, op)
        RegionIR.isliteral(z) && RegionIR.literal(ir, z) === 0 || continue
        res = only(results(ir, op))
        for u in uses(ir, res)
            push!(work, u.op)
        end
        replace_uses!(ir, res => unpack(ir, a))
        erase!(ir, op)
        n += 1
    end
    return n
end

# Julia IR: re-create every call (as a canonicalization that rebuilds operations does);
# the results keep their ids.
function rebuild_calls!(ir::IR)
    calls = Op[]
    walk(op -> kind(ir, op) == K_JL_CALL && push!(calls, op), ir)
    for op in calls
        replace!(ir, op, K_JL_CALL, (unpack(ir, o) for o in operands(ir, op))...)
    end
    return length(calls)
end

function row(name, nops, timp, twalk, tidx, trw_on, trw_off, nrw, b0, b1)
    println("| ", join([name, string(nops), timp, ms(twalk), ms(tidx), ms(trw_on), ms(trw_off),
                        string(nrw), string(round(b0 / nops; digits = 1)),
                        string(round((b0 + b1) / nops; digits = 1))], " | "), " |")
end

function main()
    println("Julia $VERSION\n")
    hdr = ["IR", "ops", "import ms", "walk ms", "index ms", "rewrite ms (checked)",
           "rewrite ms (unchecked)", "rewrites", "bytes/op", "bytes/op with index"]
    println("| ", join(hdr, " | "), " |")
    println("|", join(["---"; fill("---:", length(hdr) - 1)], "|"), "|")
    for (name, f, tt) in FUNCTIONS
        code, _ = only(Base.code_ircode(f, tt))
        timp = best(() -> IR(code))
        ir = IR(code)
        nops = RegionIR.nops(ir)
        twalk = best(() -> read_walk(ir))
        tidx = best(() -> (drop_useindex!(ir); useindex!(ir)))
        b0 = core_bytes(ir)
        b1 = index_bytes(ir)
        trw = Dict{Bool, Float64}()
        nrw = 0
        for checked in (true, false)
            CHECK_EDITS[] = checked
            trw[checked] = best_on(r -> (nrw = rebuild_calls!(r)),
                                   () -> (r = IR(code); useindex!(r); r))
        end
        CHECK_EDITS[] = true
        row(name, nops, string(ms(timp)), twalk, tidx, trw[true], trw[false], nrw, b0, b1)
    end
    for n in (1_000, 10_000, 100_000)
        ir = synthetic(n)
        nops = RegionIR.nops(ir)
        twalk = best(() -> read_walk(ir))
        tidx = best(() -> (drop_useindex!(ir); useindex!(ir)))
        b0 = core_bytes(ir)
        b1 = index_bytes(ir)
        trw = Dict{Bool, Float64}()
        nrw = 0
        for checked in (true, false)
            CHECK_EDITS[] = checked
            trw[checked] = best_on(r -> (nrw = fold_zeros!(r)),
                                   () -> (r = synthetic(n); useindex!(r); r))
        end
        CHECK_EDITS[] = true
        row("synthetic chain, n = $n", nops, "-", twalk, tidx, trw[true], trw[false], nrw, b0, b1)
    end
    println("\nThe rewrite runs on IR whose use index is already attached.")
end

main()
