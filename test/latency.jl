# A package that is loaded later, or a user, defines a `show` method for a type
# of its own. That must not end compiled code of this package, which would be
# compiled again at its next call.

# In a new session, after the workload of `src/precompile.jl` has run: the number
# of specializations of this package's methods that have valid compiled code, and
# the methods of those that lose it when a `show` method for a type is defined.
# Code that was not valid before, as some is on Julia 1.12, does not count.
function ended_by_show()
    script = """
    using RegionIR
    code = first(only(Base.code_ircode(RegionIR.workload_example, (Vector{Int}, Int))))
    for profile in (:exits, :single_exit)
        ir = RegionIR.structurize(code; profile)
        profile === :single_exit && RegionIR.exclusive_loops!(ir)
        RegionIR.workload_edits!(ir)
    end
    ours(m) = m isa Method && Base.moduleroot(m.module) === RegionIR
    function visit_table(f, seen, table)
        table in seen && return
        push!(seen, table)
        Base.visit(m -> (ours(m) && f(m); true), table)
    end
    # Julia 1.11 has no `Core.methodtable`: there every function and every type
    # has a method table, which is reached from the names of the modules.
    function visit_module(f, seen, mod)
        for name in names(mod; all = true)
            isdefined(mod, name) || continue
            x = getfield(mod, name)
            if x isa Module
                x !== mod && parentmodule(x) === mod && visit_module(f, seen, x)
                continue
            end
            T = Base.unwrap_unionall(x isa Type ? x : typeof(x))
            T isa DataType && isdefined(T.name, :mt) && visit_table(f, seen, T.name.mt)
        end
    end
    function each_method(f)
        seen = Base.IdSet{Any}()
        if isdefined(Core, :methodtable)
            visit_table(f, seen, Core.methodtable)
        else
            visit_table(f, seen, Type.body.name.mt)
            visit_module(f, seen, RegionIR)
        end
    end
    function valid_code()
        world = Base.get_world_counter()
        valid = Set{Core.MethodInstance}()
        each_method() do m
            for instance in Base.specializations(m)
                code = isdefined(instance, :cache) ? instance.cache : nothing
                while code !== nothing
                    if code.owner === nothing && code.max_world >= world
                        push!(valid, instance)
                        break
                    end
                    code = isdefined(code, :next) ? code.next : nothing
                end
            end
        end
        return valid
    end
    before = valid_code()
    struct Shown end
    Base.show(io::IO, ::Type{Shown}) = print(io, "Shown")
    ended = setdiff(before, valid_code())
    println(length(before))
    foreach(println, sort!(unique!([string(instance.def.name) for instance in ended])))
    """
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    lines = split(readchomp(command), '\n'; keepempty = false)
    return parse(Int, first(lines)), lines[2:end]
end

@testset "a `show` method for a type ends no compiled code" begin
    scanned, ended = ended_by_show()
    @test scanned > 100
    @test ended == String[]
end
