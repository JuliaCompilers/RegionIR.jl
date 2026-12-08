using RegionIR: Kind, kindinfo, register_kind!, @k_str

# A kind's number is the same in every session: a hash of its qualified name.
@testset "kind numbers" begin
    @test RegionIR.kind_id(:core, :if) == 0xb7065e87
    @test RegionIR.kind_id(:julia, :call) == 0xd65650ec
    @test k"core.if" === Kind(:core, :if) === Kind(RegionIR.kind_id(:core, :if))
    # a kind of a dialect nobody registered is a constant too, but has no description
    k = k"nowhere.op"
    @test k === Kind(RegionIR.kind_id(:nowhere, :op))
    @test_throws ArgumentError kindinfo(k)
    @test_throws KeyError Kind(:nowhere, :op)
    @test sprint(show, k) == "<kind #$(k.id)>"
    # two names with the same number cannot both register (found by search)
    @test RegionIR.kind_id(:ext, :k479599) == RegionIR.kind_id(:ext, :k662382)
    register_kind!(:ext, :k479599; results = 1)
    @test_throws "kinds ext.k662382 and ext.k479599 have the same number" register_kind!(:ext, :k662382; results = 1)
    @test_throws KeyError Kind(:ext, :k662382)
    @test_throws ErrorException register_kind!(Symbol("a.b"), :c)
    @test RegionIR.lookup(RegionIR.NO_KIND) === nothing
    @test_throws ArgumentError kindinfo(RegionIR.NO_KIND)
end

# Probing in a small table: kinds that start at the same slot, the last one wrapping
# around, and a miss that has to cross them.
@testset "kind table probing" begin
    info(id) = (x = RegionIR.NO_KINDINFO; RegionIR.KindInfo(Kind(id), :t, Symbol(id),
                [getfield(x, f) for f in fieldnames(RegionIR.KindInfo)[4:end]]...))
    slots = fill(RegionIR.NO_KINDINFO, 8)
    for id in UInt32[7, 15, 23]             # all start at slot 8
        slots[RegionIR.find_slot(slots, Kind(id))] = info(id)
    end
    @test [x.kind.id for x in slots[[8, 1, 2]]] == [7, 15, 23]
    @test slots[RegionIR.find_slot(slots, Kind(UInt32(23)))].kind == Kind(UInt32(23))
    @test RegionIR.find_slot(slots, Kind(UInt32(31))) == 3
end

# Registering past the table's size grows it; every kind stays where lookups find it.
@testset "kind table growth" begin
    before = length(@atomic RegionIR.KINDS.slots)
    ks = [register_kind!(:grow, Symbol(:k, i); results = 1) for i in 1:before]
    @test length(@atomic RegionIR.KINDS.slots) > before
    @test all(i -> Kind(:grow, Symbol(:k, i)) === ks[i] && kindinfo(ks[i]).name === Symbol(:k, i),
              eachindex(ks))
    @test kindinfo(k"core.if").name === :if && Kind(:julia, :call) === k"julia.call"
end

# Packages that register dialects in `__init__` and use their kinds as constants compiled
# into their images, loaded in either order in fresh processes.
@testset "kinds of precompiled packages" begin
    mktempdir() do dir
        for (pkg, d) in (("KindClientA", :clienta), ("KindClientB", :clientb))
            mkpath(joinpath(dir, pkg, "src"))
            write(joinpath(dir, pkg, "src", "$pkg.jl"), """
                module $pkg
                using RegionIR
                const KX = RegionIR.@k_str("$d.x")
                const KINDS = (KX, RegionIR.@k_str("$d.y"))
                isx(k) = k == KX
                precompile(isx, (RegionIR.Kind,))
                __init__() = for n in (:x, :y)
                    RegionIR.register_kind!(:$d, n; operands = [:v], results = 1,
                                            removable = true)
                end
                end
                """)
        end
        script = """
            using RegionIR
            ids = [Base.identify_package(p) for p in ("KindClientA", "KindClientB")]
            cached = all(Base.isprecompiled, ids)
            for p in ARGS
                @eval using \$(Symbol(p))
            end
            A, B = KindClientA, KindClientB
            ok = A.KX == RegionIR.Kind(:clienta, :x) && B.KX == RegionIR.Kind(:clientb, :x) &&
                 A.isx(RegionIR.Kind(:clienta, :x)) && !A.isx(B.KX) &&
                 RegionIR.kindname(A.KINDS[2]) === :y && RegionIR.dialect(B.KINDS[1]) === :clientb
            loaded = all(id -> Base.pkgorigins[id].cachepath !== nothing, ids)
            println(cached && loaded, " ", ok)
            """
        env = copy(ENV)
        env["JULIA_LOAD_PATH"] = join([dirname(Base.active_project()), dir, "@stdlib"],
                                      Sys.iswindows() ? ';' : ':')
        delete!(env, "JULIA_PROJECT")
        run_order(order...) = readchomp(setenv(`$(Base.julia_cmd()) --startup-file=no
                                                -e $script $order`, env))
        run_order("KindClientA", "KindClientB")         # compiles both images
        @test run_order("KindClientA", "KindClientB") == "true true"
        @test run_order("KindClientB", "KindClientA") == "true true"
    end
end
