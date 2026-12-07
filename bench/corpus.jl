# The Base sweep shared by the benchmarks: every method of a few Base modules that infers
# with concrete argument types, each signature once.

using Core: EnterNode

const SWEEP_MODULES = (Base, Base.Sort, Base.Math, Base.Unicode, Base.Ryu, Base.JuliaSyntax)

has_eh(ir) = any(s -> s isa EnterNode, ir.stmts.stmt)

function sweep_cases()
    cases = Any[]
    seen = Set{Any}()
    for m in SWEEP_MODULES, name in names(m; all=true)
        isdefined(m, name) || continue
        f = getfield(m, name)
        f isa Function || continue
        for meth in methods(f)
            sig = meth.sig
            sig isa DataType || continue
            all(isconcretetype, sig.parameters[2:end]) || continue
            sig in seen && continue
            push!(seen, sig)
            irs = try
                Base.code_ircode_by_type(sig)
            catch
                continue
            end
            for (ir, _) in irs
                push!(cases, (sig, ir))
            end
        end
    end
    return cases
end
