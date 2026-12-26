using Test
using RegionIR

include("setup.jl")

# Check the IR after every edit so failures point to the responsible edit.
Base.ScopedValues.with(RegionIR.DEBUG => true) do
@testset "RegionIR" verbose=true begin
    include("core.jl")
    include("kinds.jl")
    include("julia.jl")
    include("edit.jl")
    include("clone.jl")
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
    include("inline.jl")
    include("dce.jl")
    include("rewrite.jl")
    include("motion.jl")
    include("equiv.jl")
end
end

# Run the documentation examples with the package defaults.
include("docs.jl")

# Compiled code that a later `show` method must not end.
include("latency.jl")
