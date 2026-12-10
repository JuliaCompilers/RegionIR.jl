using Test
using RegionIR

# IRStructurizer 0.8 is the oracle the ported lifts are compared against.
import IRStructurizer

include("setup.jl")

# Every IR the tests make verifies itself after each edit (see `RegionIR.DEBUG`).
Base.ScopedValues.with(RegionIR.DEBUG => true) do
@testset "RegionIR" verbose=true begin
    @testset "oracle loads" begin
        @test pkgversion(IRStructurizer) >= v"0.8"
    end
    include("core.jl")
    include("kinds.jl")
    include("julia.jl")
    include("edit.jl")
    include("structurize.jl")
    include("scf.jl")
    include("single.jl")
    include("promote.jl")
    include("profiles.jl")
    include("tryop.jl")
    include("exceptions.jl")
    include("julialowering_exceptions.jl")
    include("ifelse.jl")
    include("acceptance.jl")
    include("dce.jl")
    include("rewrite.jl")
    include("motion.jl")
end
end

# the code of the README and the manual, run as a reader runs it: without `DEBUG`
include("docs.jl")

# a module of its own: the legacy files define globals and redefine names
include("legacy.jl")
