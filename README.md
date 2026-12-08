# RegionIR

A region-based intermediate representation for compilers that start from Julia's
`IRCode`, together with the structurizer that produces it. It succeeds
IRStructurizer.jl; the design is in `PLAN.md`.

`legacy/test` holds IRStructurizer's test suite as of v0.8.1. `test/legacy.jl` runs it
against the registered IRStructurizer package, taking each function through RegionIR as
well; each file is moved out of `legacy/` when it is ported.
