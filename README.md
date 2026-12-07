# RegionIR

A region-based intermediate representation for compilers that start from Julia's
`IRCode`, together with the structurizer that produces it. It succeeds
IRStructurizer.jl; the design is in `PLAN.md`.

`legacy/` holds IRStructurizer's sources, tests and documentation as of v0.8.1. They are
neither loaded nor tested; each is moved out of `legacy/` when it is ported.
